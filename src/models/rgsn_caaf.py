"""`RGSN-CAAFNet-2.5D` — khung `Fast-CAAF` và các biến thể ablation `A1..A5` (SPECS §20.4).

Tệp mới, chỉ import các khối đóng băng ở `v3.3-phase8-freeze`. Encoder, `ASPP` và decoder giữ nguyên của `ResUNetFamily`;
chỉ ba khối chú ý sau stem / RCM1 / RCM2 thay đổi:

- tầng 1 (`64×64`, 32 kênh): luôn là `SEBlock` — bỏ ma trận chú ý `4096 × 4096` của `PAM`;
- tầng 2 (`32×32`, 64 kênh) và tầng 3 (`16×16`, 128 kênh) theo `model.mid_attn`:
  `caaf` (`AAF` với `w` từ `AAC`; A1, A2, A3, A5), `se` (A3-SE), `spatial_gate` (`GatedAttentionFusion`; A4).

Đầu vào `(B, in_channels, 64, 64)`: 3 kênh CT `(z−1, z, z+1)`, thêm kênh tiên nghiệm `P` khi `in_channels = 4`.
`forward` trả dict như `ResUNetFamily` (`prob`, `logits`, `w`, `feats`); riêng `spatial_gate` có thêm
`gate = {"gate2": G₂, "gate3": G₃}` (detach) để ghi `mean` và `std_xy` vào `train_log.csv`.
"""
from __future__ import annotations

from typing import Any, Sequence

import torch
from torch import nn

from src.models.aac import AAC
from src.models.aaf import AAF
from src.models.attention import CAM, PAM
from src.models.blocks import SEBlock
from src.models.caaf_resunet import ResUNetFamily, family_kwargs

__all__ = ["MID_ATTN_MODES", "MODEL_NAME", "GatedAttentionFusion", "RGSNCAAFNet25D", "build_rgsn_model", "gate_stats"]

MODEL_NAME = "rgsn_caaf"
MID_ATTN_MODES = ("caaf", "se", "spatial_gate")


class GatedAttentionFusion(nn.Module):
    """Cổng không gian theo voxel có `GroupNorm` từng nhánh (A4).

    `Õ_PA`, `Õ_CA` là phần chú ý thuần của `PAM` / `CAM` (không `γ`, không cộng `X`), mỗi nhánh qua
    `GroupNorm(groups, C, affine=False)` nên biên độ hai nhánh bằng nhau và `G` đọc được trực tiếp:

        G = σ(Conv1×1(SiLU(GN(Conv3×3([GN(Õ_PA), GN(Õ_CA)])))))         (B, 1, H, W)
        Y = X + Conv3×3(G ⊙ GN(Õ_PA) + (1 − G) ⊙ GN(Õ_CA))

    Trọng số `Conv1×1` khởi tạo nhỏ (`std = 0,01`) và bias `0`, nên lúc đầu `G ≈ 0,5` ở mọi vị trí mà gradient vẫn tới
    được các lớp trước của cổng. `last_gate` giữ `G` của lần forward gần nhất (đã detach, không nằm trong `state_dict`).
    """

    def __init__(self, ch: int, pam_reduction: int = 8, groups: int = 8, hidden_ratio: float = 0.25, bias_init: float = 0.0):
        super().__init__()
        hidden = max(groups, int(round(ch * hidden_ratio)))
        if ch % groups or hidden % groups:
            raise ValueError(f"số kênh ({ch}, ẩn {hidden}) phải chia hết cho groups = {groups}")
        self.pam, self.cam = PAM(ch, pam_reduction), CAM(ch)
        del self.pam.gamma, self.cam.gamma          # chỉ dùng attention thuần; tham số thừa sẽ không bao giờ có gradient
        self.norm_pa = nn.GroupNorm(groups, ch, affine=False)
        self.norm_ca = nn.GroupNorm(groups, ch, affine=False)
        self.gate = nn.Sequential(
            nn.Conv2d(2 * ch, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(groups, hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1),
        )
        nn.init.normal_(self.gate[-1].weight, std=0.01)
        nn.init.constant_(self.gate[-1].bias, float(bias_init))
        self.out_conv = nn.Conv2d(ch, ch, kernel_size=3, padding=1)
        self.last_gate: torch.Tensor | None = None

    def pure_attention(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`(Õ_PA, Õ_CA)` cùng shape với `x`."""
        b, c, h, w = x.shape
        v = self.pam.value(x).reshape(b, c, h * w)
        o_pa = torch.bmm(v, self.pam.attention(x).to(v.dtype).transpose(1, 2)).reshape(b, c, h, w)
        o_ca = torch.bmm(self.cam.attention(x).to(x.dtype), x.reshape(b, c, h * w)).reshape(b, c, h, w)
        return o_pa, o_ca

    def forward(self, x: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
        o_pa, o_ca = self.pure_attention(x)
        o_pa, o_ca = self.norm_pa(o_pa), self.norm_ca(o_ca)
        g = torch.sigmoid(self.gate(torch.cat([o_pa, o_ca], dim=1)))
        self.last_gate = g.detach()
        return x + self.out_conv(g * o_pa + (1.0 - g) * o_ca)


class RGSNCAAFNet25D(ResUNetFamily):
    def __init__(self, in_ch: int = 4, channels: Sequence[int] = (32, 64, 128, 256), mid_attn: str = "caaf", *,
                 gate_groups: int = 8, gate_hidden_ratio: float = 0.25, gate_bias_init: float = 0.0, **kwargs: Any):
        if mid_attn not in MID_ATTN_MODES:
            raise ValueError(f"model.mid_attn phải thuộc {MID_ATTN_MODES}, nhận {mid_attn!r}")
        if int(in_ch) not in (3, 4):
            raise ValueError(f"model.in_channels phải là 3 (chỉ CT) hoặc 4 (CT + tiên nghiệm P), nhận {in_ch}")
        super().__init__(in_ch, channels, "se", **kwargs)
        self.mid_attn, self.in_channels = mid_attn, int(in_ch)
        c0, c1, c2, _ = self.channels
        red = int(kwargs.get("pam_reduction", 8))
        if mid_attn == "caaf":
            self.aac = AAC(c0, pool_size=int(kwargs.get("pool_size", 8)), qkv_bias=bool(kwargs.get("qkv_bias", False)))
            self.enc_attn2, self.enc_attn3 = AAF(c1, "adaptive", red), AAF(c2, "adaptive", red)
        elif mid_attn == "spatial_gate":
            self.enc_attn2, self.enc_attn3 = (
                GatedAttentionFusion(c, red, gate_groups, gate_hidden_ratio, gate_bias_init) for c in (c1, c2))
        assert isinstance(self.enc_attn1, SEBlock)

    def _fusion_weights(self, x1: torch.Tensor) -> torch.Tensor | None:
        return self.aac(x1) if self.mid_attn == "caaf" else None

    def forward(self, x: torch.Tensor, return_intermediates: bool = False) -> dict[str, Any]:
        out = super().forward(x, return_intermediates)
        if self.mid_attn == "spatial_gate":
            out["gate"] = {"gate2": self.enc_attn2.last_gate, "gate3": self.enc_attn3.last_gate}
        return out


def build_rgsn_model(cfg: dict) -> RGSNCAAFNet25D:
    """Dựng mô hình từ config `configs/rgsn/*.yaml` (`model.name = rgsn_caaf`)."""
    m = cfg["model"]
    if m["name"] != MODEL_NAME:
        raise ValueError(f"model.name phải là {MODEL_NAME!r}, nhận {m['name']!r}")
    kw = family_kwargs(cfg)
    kw.pop("static_weights")
    g = m["gate"]
    return RGSNCAAFNet25D(kw.pop("in_ch"), kw.pop("channels"), m["mid_attn"], gate_groups=int(g["groups"]),
                          gate_hidden_ratio=float(g["hidden_ratio"]), gate_bias_init=float(g["bias_init"]), **kw)


@torch.no_grad()
def gate_stats(out: dict[str, Any]) -> dict[str, float]:
    """`{gate2_mean, gate2_std_xy, gate3_mean, gate3_std_xy}`: trung bình batch của `mean` và độ lệch chuẩn không gian."""
    stats = {}
    for name, g in (out.get("gate") or {}).items():
        flat = g.float().flatten(1)
        stats[f"{name}_mean"] = float(flat.mean())
        stats[f"{name}_std_xy"] = float(flat.std(dim=1, unbiased=False).mean())
    return stats
