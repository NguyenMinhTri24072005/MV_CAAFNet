"""Hàm mất mát của `RGSN-CAAFNet-2.5D` — SPECS §20.4 (`A5`: nhãn mềm đa bác sĩ).

`loss.soft_target = false` (A1–A4) gọi thẳng `BoundaryAwareLoss` đã đóng băng. `true` (A5): `Dice` và `BCE` tính với đích
mềm `batch["target"]`, còn nhánh biên `Karimi Squared-EDT` vẫn tính với mặt nạ đồng thuận nhị phân `batch["mask"]`.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from src.losses import BoundaryAwareLoss, dice_loss, hausdorff_edt_loss

__all__ = ["RGSNLoss"]


class RGSNLoss(BoundaryAwareLoss):
    def __init__(self, cfg: Mapping[str, Any]):
        super().__init__(cfg)
        self.soft_target = bool(cfg["loss"]["soft_target"])
        if self.name != "dice+hausdorff":
            raise ValueError(f"RGSN chỉ dùng loss.name = dice+hausdorff (SPECS §20.4), nhận {self.name!r}")

    def forward(self, out: Mapping[str, Any], batch: Mapping[str, torch.Tensor], *,
                boundary_scale: float = 1.0) -> tuple[torch.Tensor, dict[str, float]]:
        """`batch["target"]` vắng mặt → đích là `mask` (vòng `validate` dùng chung thước đo nhị phân cho mọi cấu hình)."""
        if not self.soft_target or "target" not in batch:
            return super().forward(out, batch, boundary_scale=boundary_scale)
        with torch.autocast(device_type=batch["mask"].device.type, enabled=False):
            logits = out["logits"].float()
            prob, target = torch.sigmoid(logits), batch["target"].float()
            l_dice = dice_loss(prob, target, self.dice_eps)
            l_bce = F.binary_cross_entropy_with_logits(logits, target)
            boundary, extra = hausdorff_edt_loss(prob, batch["mask"].float(), batch["dist"].float(), self.empty_value,
                                                 self.hausdorff_mode)
            eff_lam = self.lam * float(boundary_scale)
            total = l_dice + eff_lam * boundary + self.bce_weight * l_bce
        parts = {"dice": float(l_dice.detach()), "boundary": float(boundary.detach()), "bce": float(l_bce.detach()),
                 "boundary_scale": float(boundary_scale), "total": float(total.detach()), **extra}
        parts["boundary_term"], parts["bce_term"] = eff_lam * parts["boundary"], self.bce_weight * parts["bce"]
        if not math.isfinite(parts["total"]):
            parts["nonfinite"] = 1.0
        return total, parts
