"""Gán nhãn động Top-K Center-Points Matching + OHEM và bộ hàm mất mát SCPM-Net — SPECS §15.3, OPEN_ISSUES `Z1`, `Z6`.

Phần NumPy (chạy Local, dùng trong `DataLoader` worker — không cần `torch`):
- `assign_targets`: trên lưới bước `R` của patch, với mỗi nốt thật `(c*, r*)` chọn đúng `K = 7` điểm lưới gần `c*` nhất
  trong bán kính `max(r*, √3·R)` (điểm gần 2 nốt thuộc về nốt gần hơn) → tập dương `P`; mọi điểm `∉ P` có
  `d(p, c*) ≤ max(r*, 1,5·R)` hoặc nằm trong vùng `annotations_excluded` (bán kính `max(r_ex, 1,5·R)`, `[A]` để luôn phủ ô
  lưới gần nhất của nốt loại trừ nhỏ) → tập bỏ qua `I`; còn lại là âm ứng viên `N_cand`. Nhãn: `1` dương, `0` âm ứng viên,
  `-1` bỏ qua; kèm mục tiêu độ lệch (đơn vị `R`), bán kính và tâm (mm, trong patch) tại điểm dương.
- `ohem_select_np`: giữ `N = min(|N_cand|, n·max(M, 1))` âm có loss phân loại lớn nhất (`n = 100`, `M = |P|`).

Phần `torch` (import khi có — Colab L4):
- `focal_loss_elements` (`α = 0,375, γ = 2`), trọng số Re-Focal (Eq. 16–17: `w = 4` cho điểm dương có `p < t = 0,9`).
- `siou_pp_loss`: `L_SIoU++` 3 miền (giống `src.detect.sphere`), **luôn `fp32` với autocast tắt** và đầu vào miền cắt nhau
  được thay giá trị an toàn ở miền khác để gradient không nhiễm `NaN`/`Inf`.
- `DetectionLoss`: `L = L_cls + 𝟙[|P| > 0]·(λ_r·L_radius + λ_o·L_offset + λ_s·L_SIoU++)` (Eq. 20), `L_cls` chuẩn hóa
  theo `max(|P|, 1)` của cả batch, `L_radius` = SmoothL1 (mm hoặc chuẩn hóa `r/R`), `L_offset` = chuẩn Euclid L2 trung bình
  trên `P`; cộng qua các mức đầu ra.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.detect.coords_3d import grid_centers

try:  # torch chỉ có trên Colab / môi trường huấn luyện
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover — Local không cài torch
    torch = None
    F = None

SQRT3 = math.sqrt(3.0)


# ---------------------------------------------------------------------------
# NumPy: gán nhãn & OHEM
# ---------------------------------------------------------------------------
def assign_targets(grid_shape, stride: float, nodules, ignored=None, top_k: int = 7, pos_grid_factor: float = SQRT3,
                   ignore_grid_factor: float = 1.5) -> dict[str, np.ndarray]:
    """Nhãn Top-K Center-Points Matching cho 1 patch ở 1 mức đầu ra.

    `nodules` `(M, 4)` = `(z, y, x, r)` mm trong hệ tọa độ patch (tâm voxel `i` tại `i`); `ignored` `(K, 4)` cùng hệ.
    Trả `label (G,G,G) int8`, `offset (3,G,G,G)` (đơn vị `R`), `radius (1,G,G,G)`, `center (3,G,G,G)` (mm), `nodule_id`.
    """
    gshape = tuple(int(g) for g in grid_shape)
    pts = grid_centers(gshape, stride).reshape(-1, 3)
    n = pts.shape[0]
    label = np.zeros(n, np.int8)
    offset = np.zeros((n, 3), np.float32)
    radius = np.zeros(n, np.float32)
    center = np.zeros((n, 3), np.float32)
    nid = np.full(n, -1, np.int32)
    nod = np.asarray(nodules, np.float64).reshape(-1, 4)
    R = float(stride)
    if len(nod):
        dist = np.sqrt(((pts[:, None, :] - nod[None, :, :3]) ** 2).sum(-1))          # (N, M)
        nearest = dist.argmin(axis=1)
        for m, (cz, cy, cx, r) in enumerate(nod):
            cand = np.flatnonzero((dist[:, m] <= max(r, pos_grid_factor * R)) & (nearest == m) & (label != 1))
            if not len(cand):                                                       # 2 nốt gần như trùng tâm
                free = np.flatnonzero(label != 1)
                cand = free[[int(np.argmin(dist[free, m]))]] if len(free) else cand
            order = cand[np.lexsort((cand, dist[cand, m]))][: int(top_k)]            # gần nhất, hòa → chỉ số nhỏ
            label[order] = 1
            nid[order] = m
            radius[order] = r
            center[order] = (cz, cy, cx)
            offset[order] = (np.array([cz, cy, cx]) - pts[order]) / R
        for m, (_, _, _, r) in enumerate(nod):
            near = dist[:, m] <= max(r, ignore_grid_factor * R)
            label[near & (label != 1)] = -1
    ign = np.asarray(ignored if ignored is not None else np.zeros((0, 4)), np.float64).reshape(-1, 4)
    for cz, cy, cx, r in ign:
        d = np.sqrt(((pts - (cz, cy, cx)) ** 2).sum(-1))
        label[(d <= max(r, ignore_grid_factor * R)) & (label != 1)] = -1
    G = gshape
    return {"label": label.reshape(G), "offset": offset.T.reshape((3,) + G), "radius": radius.reshape((1,) + G),
            "center": center.T.reshape((3,) + G), "nodule_id": nid.reshape(G)}


def ohem_count(n_neg_cand: int, n_pos: int, ratio: int = 100) -> int:
    """`N = min(|N_cand|, n·max(M, 1))`."""
    return int(min(int(n_neg_cand), int(ratio) * max(int(n_pos), 1)))


def ohem_select_np(label: np.ndarray, cls_loss: np.ndarray, ratio: int = 100) -> np.ndarray:
    """Mặt nạ các điểm âm được OHEM giữ lại (loss lớn nhất; hòa → chỉ số nhỏ hơn)."""
    lab = np.asarray(label).ravel()
    loss = np.asarray(cls_loss, np.float64).ravel()
    neg = np.flatnonzero(lab == 0)
    k = ohem_count(len(neg), int((lab == 1).sum()), ratio)
    keep = np.zeros(lab.shape, bool)
    if k > 0:
        order = neg[np.lexsort((neg, -loss[neg]))][:k]
        keep[order] = True
    return keep.reshape(np.asarray(label).shape)


# ---------------------------------------------------------------------------
# torch: loss
# ---------------------------------------------------------------------------
def _require_torch():
    if torch is None:
        raise ImportError("cần torch cho hàm mất mát (chạy trên Colab / môi trường huấn luyện)")


def focal_loss_elements(logits, target, alpha: float = 0.375, gamma: float = 2.0):
    """Focal loss từng phần tử (fp32): `α_t (1 − p_t)^γ · BCE`."""
    _require_torch()
    logits, target = logits.float(), target.float()
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p_t = p * target + (1 - p) * (1 - target)
    a_t = alpha * target + (1 - alpha) * (1 - target)
    return a_t * (1 - p_t).pow(gamma) * ce


def siou_pp_loss(pred_ctr, pred_r, gt_ctr, gt_r, eps: float = 1e-6, clamp: float = 1e-5):
    """`L_SIoU++` 3 miền (`Z1`) theo từng cặp cầu; tâm `(..., 3)`, bán kính `(...)` (mm). Luôn tính `fp32`."""
    _require_torch()
    with torch.autocast(device_type=pred_ctr.device.type, enabled=False):
        a, b = pred_ctr.float(), gt_ctr.float()
        ra, rb = pred_r.float(), gt_r.float()
        d = torch.sqrt(((a - b) ** 2).sum(-1) + eps ** 2)
        disjoint = d >= ra + rb
        nested = (~disjoint) & (d <= (ra - rb).abs())
        inter_m = ~(disjoint | nested)
        ds = torch.where(inter_m, d, torch.maximum(ra, rb).detach())   # giá trị an toàn (nằm giữa |ra−rb| và ra+rb)
        cos_a = ((ra ** 2 + ds ** 2 - rb ** 2) / (2 * ra * ds)).clamp(-1.0, 1.0)
        cos_b = ((rb ** 2 + ds ** 2 - ra ** 2) / (2 * rb * ds)).clamp(-1.0, 1.0)
        h1 = rb * (1 - cos_b)
        h2 = ra * (1 - cos_a)
        lens = math.pi * (ra * h2 ** 2 - h2 ** 3 / 3 + rb * h1 ** 2 - h1 ** 3 / 3)
        nested_v = 4.0 / 3.0 * math.pi * torch.minimum(ra, rb) ** 3
        inter = torch.where(disjoint, torch.zeros_like(d), torch.where(nested, nested_v, lens))
        union = 4.0 / 3.0 * math.pi * (ra ** 3 + rb ** 3) - inter
        s = inter / union.clamp_min(1e-12)
        cos_ab = ((ra ** 2 + rb ** 2 - ds ** 2) / (2 * ra * rb)).clamp(-1 + clamp, 1 - clamp)
        eta = torch.where(inter_m, torch.arccos(cos_ab) / math.pi, torch.zeros_like(d))
        rdr = d / (d + ra + rb)
        return torch.where(disjoint, rdr, 1.0 + rdr - s + eta)


def smooth_l1(x, y, beta: float):
    _require_torch()
    return F.smooth_l1_loss(x.float(), y.float(), reduction="none", beta=float(beta))


class DetectionLoss:
    """`L_total` (Eq. 20 + `Z1`, `Z6`) cộng qua các mức đầu ra. Gọi `loss(outputs, batch)` → `(total, parts)`.

    `batch` có `label_s{R}` `[B, G, G, G]` (int8), `offset_s{R}` `[B, 3, ...]`, `radius_s{R}` `[B, 1, ...]`,
    `center_s{R}` `[B, 3, ...]` (mm trong patch) cho mỗi stride `R` của mô hình.
    """

    def __init__(self, cfg: dict):
        _require_torch()
        lo, lb = cfg["loss"], cfg["labels"]
        self.mode = lo["cls_loss_mode"]
        self.alpha, self.gamma = float(lo["focal_alpha"]), float(lo["focal_gamma"])
        self.rf_w, self.rf_t = float(lo["refocal_weight"]), float(lo["refocal_thresh"])
        self.radius_mode, self.beta = lo["radius_mode"], float(lo["radius_beta"])
        self.l_r, self.l_o, self.l_s = float(lo["lambda_radius"]), float(lo["lambda_offset"]), float(lo["lambda_siou"])
        self.eps, self.clamp = float(lo["siou_eps"]), float(lo["siou_clamp"])
        self.ratio = int(lb["ohem_ratio"])

    def cls_weights(self, label, cls_elem, prob):
        """Trọng số từng điểm: dương 1 (Re-Focal: `w` nếu `p < t`), âm OHEM 1, còn lại 0 — `[B, N]`."""
        B = label.shape[0]
        lab = label.reshape(B, -1)
        le = cls_elem.detach().reshape(B, -1)
        w = torch.zeros_like(le)
        pos = lab == 1
        w[pos] = 1.0
        if self.mode == "refocal":
            hard = pos & (prob.detach().reshape(B, -1) < self.rf_t)
            w[hard] = self.rf_w
        for b in range(B):
            neg = lab[b] == 0
            k = ohem_count(int(neg.sum()), int(pos[b].sum()), self.ratio)
            if k > 0:
                scores = torch.where(neg, le[b], torch.full_like(le[b], -1.0))
                idx = torch.topk(scores, k, sorted=False).indices
                w[b, idx] = 1.0
        return w

    def __call__(self, outputs: dict, batch: dict) -> tuple[Any, dict[str, float]]:
        dev = outputs["levels"][0]["logits"].device
        total = torch.zeros((), device=dev)
        parts: dict[str, float] = {"cls": 0.0, "radius": 0.0, "offset": 0.0, "siou": 0.0, "n_pos": 0.0}
        with torch.autocast(device_type=dev.type, enabled=False):
            for lv in outputs["levels"]:
                R = int(lv["stride"])
                label = batch[f"label_s{R}"].to(dev).long()
                logits = lv["logits"].float()[:, 0]
                prob = torch.sigmoid(logits)
                cls_elem = focal_loss_elements(logits, (label == 1).float(), self.alpha, self.gamma)
                w = self.cls_weights(label, cls_elem, prob)
                n_pos = int((label == 1).sum())
                l_cls = (w * cls_elem.reshape(w.shape)).sum() / max(n_pos, 1)
                lv_total = l_cls
                l_r = l_o = l_s = torch.zeros((), device=dev)
                if n_pos > 0:
                    pos = label == 1                                                    # [B, G, G, G]
                    r_hat = lv["radius"].float()[:, 0][pos]
                    r_t = batch[f"radius_s{R}"].to(dev).float()[:, 0][pos]
                    if self.radius_mode == "normalized":
                        l_r = smooth_l1(r_hat / R, r_t / R, self.beta).mean()
                    else:
                        l_r = smooth_l1(r_hat, r_t, self.beta).mean()
                    o_hat = lv["offset"].float().permute(0, 2, 3, 4, 1)[pos]               # [P, 3]
                    o_t = batch[f"offset_s{R}"].to(dev).float().permute(0, 2, 3, 4, 1)[pos]
                    l_o = torch.sqrt(((o_hat - o_t) ** 2).sum(-1) + 1e-12).mean()
                    if self.l_s > 0:
                        g = torch.stack(torch.meshgrid(*[torch.arange(s, device=dev, dtype=torch.float32)
                                                         for s in label.shape[1:]], indexing="ij"), -1)
                        base = (g + 0.5) * R                                                # [G, G, G, 3]
                        base = base.unsqueeze(0).expand(label.shape[0], *base.shape)[pos]
                        c_hat = base + o_hat * R
                        c_t = batch[f"center_s{R}"].to(dev).float().permute(0, 2, 3, 4, 1)[pos]
                        l_s = siou_pp_loss(c_hat, r_hat, c_t, r_t, self.eps, self.clamp).mean()
                    lv_total = lv_total + self.l_r * l_r + self.l_o * l_o + self.l_s * l_s
                total = total + lv_total
                parts["cls"] += float(l_cls.detach())
                parts["radius"] += float(l_r.detach())
                parts["offset"] += float(l_o.detach())
                parts["siou"] += float(l_s.detach())
                parts["n_pos"] += float(n_pos)
        parts["total"] = float(total.detach())
        return total, parts
