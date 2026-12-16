"""`SCPM-Net` 3D anchor-free cấu hình sâu từng khối qua YAML — SPECS §15.2, OPEN_ISSUES `Z1`, `Z5`.

Đầu vào `x [B, C_in, P, P, P]` (`P = 96`, `vol_hu` int16 chuẩn hóa theo `data.norm_mode`: z-score khối phổi hoặc cửa sổ [-1000, 400] → [0, 1]), `C_in = 1` hoặc `4` khi `coord_maps: true` (kênh 1–3 là tọa độ
tương đối theo hộp bao phổi, được `AvgPool3d` xuống từng tầng rồi ghép trước khối chú ý).

- Encoder 4 tầng `channels = [C1, C2, C3, C4]`, mỗi tầng `blocks_per_stage` × `ResBlock3D` (Conv3d 3³ + `GroupNorm(8, C)`
  + SiLU/ReLU, nhánh tắt 1³ khi đổi kênh), `MaxPool3d(2)` giữa các tầng: `P → P/2 → P/4 → P/8`; tùy chọn SE-3D cuối mỗi
  tầng (`se_3d`) và Dilated Fusion Block 3 nhánh `dilation ∈ {1, 2, 3}` cộng gộp ở đáy (`dilated_fusion`).
- Decoder: `ConvTranspose3d(k=2, s=2)` (hoặc `Upsample` trilinear + Conv3d) + skip → `F4 [B, C3, P/4³]` (bước lưới
  `R = 4 mm`); `two_level_head` giải mã thêm `F2 [B, C2, P/2³]` (`R = 2 mm`).
- Mỗi mức: 3 nhánh đầu `Conv3d 3³ → Norm → Act → Conv3d 1³` sinh `M_C` (logit; bias cuối `-2,19` → p ≈ 0,1),
  `M_R = softplus(r̂) + r_min` (mm, dương chặt — `Z1`), `M_O` (độ lệch tâm theo đơn vị `R`).

`forward` trả `{"levels": [{"stride", "logits", "prob", "radius", "offset"}, ...]}` theo thứ tự stride 4 rồi 2.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from src.detect.det_config import in_channels, level_strides


def make_norm(kind: str, c: int, groups: int = 8) -> nn.Module:
    if kind == "groupnorm":
        return nn.GroupNorm(int(groups), int(c))
    if kind == "batchnorm":
        return nn.BatchNorm3d(int(c))
    if kind == "instancenorm":
        return nn.InstanceNorm3d(int(c), affine=True)
    raise ValueError(f"norm không hỗ trợ: {kind}")


def make_act(kind: str) -> nn.Module:
    if kind == "silu":
        return nn.SiLU(inplace=True)
    if kind == "relu":
        return nn.ReLU(inplace=True)
    raise ValueError(f"act không hỗ trợ: {kind}")


class ConvNormAct(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 3, dilation: int = 1, norm: str = "groupnorm", groups: int = 8,
                 act: str = "silu"):
        super().__init__(nn.Conv3d(cin, cout, k, padding=dilation * (k // 2), dilation=dilation, bias=False),
                         make_norm(norm, cout, groups), make_act(act))


class ResBlock3D(nn.Module):
    """`act(norm(conv(act(norm(conv(x))))) + shortcut(x))`, shortcut 1³ + norm khi đổi số kênh."""

    def __init__(self, cin: int, cout: int, norm: str = "groupnorm", groups: int = 8, act: str = "silu"):
        super().__init__()
        self.conv1 = ConvNormAct(cin, cout, 3, 1, norm, groups, act)
        self.conv2 = nn.Conv3d(cout, cout, 3, padding=1, bias=False)
        self.norm2 = make_norm(norm, cout, groups)
        self.short = nn.Identity() if cin == cout else nn.Sequential(nn.Conv3d(cin, cout, 1, bias=False),
                                                                     make_norm(norm, cout, groups))
        self.act = make_act(act)

    def forward(self, x):
        return self.act(self.norm2(self.conv2(self.conv1(x))) + self.short(x))


class SE3D(nn.Module):
    """Squeeze-and-Excitation 3D (`reduction = 4`)."""

    def __init__(self, c: int, reduction: int = 4):
        super().__init__()
        hidden = max(1, int(c) // int(reduction))
        self.fc = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Conv3d(c, hidden, 1), nn.SiLU(inplace=True),
                                nn.Conv3d(hidden, c, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x)


class DilatedFusion(nn.Module):
    """Ba nhánh Conv3d 3³ với `dilation ∈ dilations` cộng gộp với đầu vào (đáy encoder, `[P]`)."""

    def __init__(self, c: int, dilations=(1, 2, 3), norm: str = "groupnorm", groups: int = 8, act: str = "silu"):
        super().__init__()
        self.branches = nn.ModuleList([ConvNormAct(c, c, 3, int(d), norm, groups, act) for d in dilations])

    def forward(self, x):
        out = x
        for b in self.branches:
            out = out + b(x)
        return out


class EncoderStage(nn.Module):
    def __init__(self, cin: int, cout: int, n_blocks: int, m: dict):
        super().__init__()
        nk = dict(norm=m["norm"], groups=int(m["gn_groups"]), act=m["act"])
        self.blocks = nn.Sequential(*[ResBlock3D(cin if i == 0 else cout, cout, **nk) for i in range(int(n_blocks))])
        self.coord = (nn.Sequential(nn.Conv3d(cout + 3, cout, 1, bias=False), make_norm(m["norm"], cout, nk["groups"]),
                                    make_act(m["act"])) if m["coord_maps"] else None)
        self.se = SE3D(cout, int(m["se_reduction"])) if m["se_3d"] else None

    def forward(self, x, coords=None):
        x = self.blocks(x)
        if self.coord is not None:
            x = self.coord(torch.cat([x, coords.to(x.dtype)], dim=1))
        if self.se is not None:
            x = self.se(x)
        return x


class UpBlock(nn.Module):
    """Phóng ×2 + ghép skip + ResBlock3D."""

    def __init__(self, cin: int, cskip: int, cout: int, m: dict):
        super().__init__()
        nk = dict(norm=m["norm"], groups=int(m["gn_groups"]), act=m["act"])
        if m["upsample"] == "transpose":
            self.up = nn.ConvTranspose3d(cin, cout, kernel_size=2, stride=2)
        else:
            self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
                                    ConvNormAct(cin, cout, 3, 1, **nk))
        self.fuse = ResBlock3D(cout + cskip, cout, **nk)

    def forward(self, x, skip):
        return self.fuse(torch.cat([self.up(x), skip], dim=1))


class DetHead(nn.Module):
    """3 nhánh độc lập `Conv3d 3³ → Norm → Act → Conv3d 1³` cho `M_C` (1), `M_R` (1), `M_O` (3)."""

    def __init__(self, c: int, m: dict):
        super().__init__()
        nk = dict(norm=m["norm"], groups=int(m["gn_groups"]), act=m["act"])

        def branch(out_ch):
            return nn.Sequential(ConvNormAct(c, c, 3, 1, **nk), nn.Conv3d(c, out_ch, 1))

        self.cls, self.radius, self.offset = branch(1), branch(1), branch(3)
        nn.init.normal_(self.cls[-1].weight, std=0.01)
        nn.init.constant_(self.cls[-1].bias, float(m["cls_bias_init"]))
        self.r_min = float(m["r_min_mm"])

    def forward(self, f):
        logits = self.cls(f)
        r = F.softplus(self.radius(f)) + self.r_min
        return logits, r, self.offset(f)


class SCPMNet(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        m = cfg["model"]
        self.m = m
        self.in_ch = in_channels(cfg)
        self.strides = level_strides(cfg)
        c1, c2, c3, c4 = (int(c) for c in m["channels"])
        nb = int(m["blocks_per_stage"])
        self.enc = nn.ModuleList([EncoderStage(1, c1, nb, m), EncoderStage(c1, c2, nb, m),
                                  EncoderStage(c2, c3, nb, m), EncoderStage(c3, c4, nb, m)])
        self.pool = nn.MaxPool3d(2)
        nk = dict(norm=m["norm"], groups=int(m["gn_groups"]), act=m["act"])
        self.fusion = DilatedFusion(c4, tuple(m["dilations"]), **nk) if m["dilated_fusion"] else None
        self.up4 = UpBlock(c4, c3, c3, m)
        self.head4 = DetHead(c3, m)
        if 2 in self.strides:
            self.up2 = UpBlock(c3, c2, c2, m)
            self.head2 = DetHead(c2, m)

    def forward(self, x):
        if x.dim() != 5 or x.shape[1] != self.in_ch:
            raise ValueError(f"cần đầu vào [B, {self.in_ch}, D, H, W], nhận {tuple(x.shape)}")
        img = x[:, :1]
        coords = x[:, 1:4] if self.in_ch == 4 else None
        feats = []
        h = img
        for i, stage in enumerate(self.enc):
            if i > 0:
                h = self.pool(h)
            ci = None
            if coords is not None:
                ci = coords if i == 0 else F.avg_pool3d(coords, kernel_size=2 ** i, stride=2 ** i)
            h = stage(h, ci)
            feats.append(h)
        bottom = self.fusion(feats[3]) if self.fusion is not None else feats[3]
        f4 = self.up4(bottom, feats[2])
        levels = [self._level(4, self.head4(f4))]
        if 2 in self.strides:
            f2 = self.up2(f4, feats[1])
            levels.append(self._level(2, self.head2(f2)))
        return {"levels": levels}

    @staticmethod
    def _level(stride: int, out) -> dict:
        logits, r, off = out
        return {"stride": stride, "logits": logits, "prob": torch.sigmoid(logits), "radius": r, "offset": off}


def build_model(cfg: dict) -> SCPMNet:
    if cfg["model"].get("name", "scpm_net") != "scpm_net":
        raise ValueError(f"model.name không hỗ trợ: {cfg['model'].get('name')}")
    return SCPMNet(cfg)


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


class DetExportWrapper(nn.Module):
    """Trả bộ phẳng `(prob_s4, radius_s4, offset_s4[, prob_s2, radius_s2, offset_s2])` cho ONNX (trục batch động)."""

    def __init__(self, model: SCPMNet):
        super().__init__()
        self.inner = model

    def forward(self, x):
        out = []
        for lv in self.inner(x)["levels"]:
            out += [lv["prob"], lv["radius"], lv["offset"]]
        return tuple(out)


def output_names(cfg: dict) -> list[str]:
    return [f"{k}_s{s}" for s in level_strides(cfg) for k in ("prob", "radius", "offset")]


def prior_prob(bias: float) -> float:
    return 1.0 / (1.0 + math.exp(-float(bias)))
