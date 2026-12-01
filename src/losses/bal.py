"""Boundary-Aware Loss — SPECS §4.2.5, [P] Eq. 14: `total = L_Dice + λ·L_boundary`.

`loss.name` ∈ {dice, dice+sobel, dice+laplacian, dice+hausdorff}; với `dice` thì `L_boundary = 0`.
Mọi phép tính ở **fp32** (tắt autocast cục bộ; `prob = sigmoid(logits.float())` khi có logits),
kể cả khi bật AMP ở forward của mô hình.

Hiệu chỉnh [F] P6-BUG1 (CP6-FIX-v2/v3, `docs/ISSUES/CP6_ISSUE_REPORT_2026-11-30.md`):
- `loss.bce_weight` (α, mặc định 0.0 nếu config thiếu khóa; `base.yaml` đặt 0.2): cộng thêm `α·BCEWithLogits`
  làm neo đạo hàm logit `∂/∂z = α(σ(z) − G)/HW` — không bị thừa số `σ(z)(1 − σ(z))` triệt tiêu ở vùng bão hòa,
  và vẫn đẩy đốm dương tính giả xuống khi `TP = 0` (nơi SoftDice và `d_PG` có đạo hàm ≈ 0).
- `loss.boundary_warmup_epochs` (mặc định 0 nếu thiếu khóa; `base.yaml` đặt 5): hệ số nhân biên
  `warmup_scale(epoch) = min(1, epoch / warmup)` do `train.py` truyền vào `forward(..., boundary_scale=...)`
  ở pha train; `validate` luôn dùng `boundary_scale = 1.0`.

    total, parts = criterion(model_out, {"mask": G, "dist": D_G}, boundary_scale=1.0)
    parts = {"dice", "boundary", "bce", "boundary_scale", "boundary_term", "bce_term", "total",
             "d_pg", "d_gp", "empty_pred_frac"}
    (3 khóa cuối NaN nếu không phải Hausdorff; `boundary`, `bce` là giá trị thô CHƯA nhân hệ số;
    `boundary_term = λ·boundary_scale·boundary`, `bce_term = bce_weight·bce` là phần đóng góp thực,
    nên `total = dice + boundary_term + bce_term`)
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import nn

from src.losses.dice import dice_loss
from src.losses.hausdorff_edt import HAUSDORFF_MODES, hausdorff_edt_loss
from src.losses.laplacian import LaplacianLoss
from src.losses.sobel import SobelLoss

__all__ = ["LOSS_NAMES", "BoundaryAwareLoss"]

LOSS_NAMES = ("dice", "dice+sobel", "dice+laplacian", "dice+hausdorff")


class BoundaryAwareLoss(nn.Module):
    def __init__(self, cfg: Mapping[str, Any]):
        super().__init__()
        lc = cfg["loss"]
        self.name = str(lc["name"])
        if self.name not in LOSS_NAMES:
            raise ValueError(f"loss.name phải thuộc {LOSS_NAMES}, nhận {self.name!r}")
        self.lam = float(lc["lambda"])
        self.dice_eps = float(lc["dice_eps"])
        self.hausdorff_mode = str(lc["hausdorff_mode"])
        if self.hausdorff_mode not in HAUSDORFF_MODES:
            raise ValueError(f"loss.hausdorff_mode phải thuộc {HAUSDORFF_MODES}, nhận {self.hausdorff_mode!r}")
        self.empty_value = float(lc["hausdorff_empty_value"])
        # [F] P6-BUG1 — `.get` để tương thích ngược với config rút gọn cũ (thiếu khóa → tắt)
        self.bce_weight = float(lc.get("bce_weight", 0.0))
        if not (self.bce_weight >= 0.0 and math.isfinite(self.bce_weight)):
            raise ValueError(f"loss.bce_weight phải là số hữu hạn >= 0, nhận {self.bce_weight!r}")
        self.boundary_warmup_epochs = int(lc.get("boundary_warmup_epochs", 0))
        if self.boundary_warmup_epochs < 0:
            raise ValueError(f"loss.boundary_warmup_epochs phải >= 0, nhận {self.boundary_warmup_epochs!r}")
        self.sobel = SobelLoss(float(lc["sobel_eps"])) if self.name == "dice+sobel" else None
        self.laplacian = LaplacianLoss() if self.name == "dice+laplacian" else None

    def warmup_scale(self, epoch: int) -> float:
        """Hệ số nhân biên ở epoch `epoch` (đánh số từ 1): `min(1, max(0, epoch / warmup))`.

        Với warmup = 5: epoch 1..5 → 0.2, 0.4, 0.6, 0.8, 1.0; epoch ≥ 5 → 1.0. Trả 1.0 nếu `loss.name == dice`
        (không có thành phần biên) hoặc warmup ≤ 0 (tắt).
        """
        if self.name == "dice" or self.boundary_warmup_epochs <= 0:
            return 1.0
        return min(1.0, max(0.0, float(epoch) / float(self.boundary_warmup_epochs)))

    @staticmethod
    def _prob(out: Any) -> torch.Tensor:
        if isinstance(out, Mapping):
            if out.get("logits") is not None:
                return torch.sigmoid(out["logits"].float())
            return out["prob"].float()
        return out.float()

    def forward(self, out: Any, batch: Mapping[str, torch.Tensor], *,
                boundary_scale: float = 1.0) -> tuple[torch.Tensor, dict[str, float]]:
        nan = float("nan")
        ref = batch["mask"]
        with torch.autocast(device_type=ref.device.type, enabled=False):
            prob = self._prob(out)
            mask = batch["mask"].float()
            l_dice = dice_loss(prob, mask, self.dice_eps)
            # BCE ở fp32: ưu tiên dạng logits (ổn định số, không bão hòa); nếu chỉ có prob thì kẹp tránh log(0)
            if isinstance(out, Mapping) and out.get("logits") is not None:
                l_bce = F.binary_cross_entropy_with_logits(out["logits"].float(), mask)
            else:
                l_bce = F.binary_cross_entropy(prob.clamp(1e-6, 1.0 - 1e-6), mask)
            extra = {"d_pg": nan, "d_gp": nan, "empty_pred_frac": nan}
            if self.name == "dice":
                boundary = torch.zeros((), device=prob.device, dtype=torch.float32)
            elif self.name == "dice+sobel":
                boundary = self.sobel(prob, mask)
            elif self.name == "dice+laplacian":
                boundary = self.laplacian(prob, mask)
            else:
                boundary, extra = hausdorff_edt_loss(
                    prob, mask, batch["dist"].float(), self.empty_value, self.hausdorff_mode
                )
            eff_lam = self.lam * float(boundary_scale)
            total = l_dice + eff_lam * boundary + (self.bce_weight * l_bce if self.bce_weight > 0.0 else 0.0)
        boundary_v, bce_v = float(boundary.detach().item()), float(l_bce.detach().item())
        parts = {
            "dice": float(l_dice.detach().item()),
            "boundary": boundary_v,
            "bce": bce_v,
            "boundary_scale": float(boundary_scale),
            # phần đóng góp thực vào `total` (đã nhân hệ số): total = dice + boundary_term + bce_term
            "boundary_term": eff_lam * boundary_v,
            "bce_term": self.bce_weight * bce_v,
            "total": float(total.detach().item()),
            **extra,
        }
        if not math.isfinite(parts["total"]):
            parts["nonfinite"] = 1.0
        return total, parts
