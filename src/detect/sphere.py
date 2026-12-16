"""Hình học hai hình cầu (NumPy, không `torch`) — `SIoU` / `L_SIoU++` đã vá `Z1` và chỉ số cho 3D Sphere NMS (`Z10`).

Bài báo SCPM-Net (Eq. 2–15) chỉ có 2 nhánh (`d ≥ r_a + r_b` và phần còn lại) nên **bỏ sót miền lồng nhau**
(`d ≤ |r_a − r_b|`): Eq. 7–9 cho thể tích sai và `cos(φ_ab)` ở Eq. 6 vượt `[-1, 1]` → `arccos` ra `NaN`. Bản `[F]` ở đây
tách đủ 3 miền:
- rời nhau `d ≥ r_a + r_b`: `|S_a ∩ S_b| = 0`, `η = 0`, `L = RDR` (Eq. 15 nhánh 1);
- lồng nhau `d ≤ |r_a − r_b|`: `|S_a ∩ S_b| = 4/3·π·min(r_a, r_b)³`, `η = 0`, `L = 1 + RDR − SIoU`;
- cắt nhau thật sự: Eq. 4–9 (hai chỏm cầu), `η = arccos(clamp(cos φ_ab, −1 + δ, 1 − δ)) / π`, `L = 1 + RDR − SIoU + η`;
với `d = sqrt(|A − B|² + ε²)` (`ε = 1e-6`) và `RDR = d / (d + r_a + r_b)` (Eq. 12). Bản `torch` (cùng công thức, chạy
`fp32`) ở `src.detect.losses.siou_pp_loss`; bản NumPy này là tham chiếu cho kiểm thử và cho NMS.
"""
from __future__ import annotations

import numpy as np

SIOU_EPS = 1e-6
ARCCOS_CLAMP = 1e-5


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def center_distance(ca, cb, eps: float = SIOU_EPS) -> np.ndarray:
    d2 = np.sum((_arr(ca) - _arr(cb)) ** 2, axis=-1)
    return np.sqrt(d2 + float(eps) ** 2)


def regime(ra, rb, d) -> np.ndarray:
    """0 = rời nhau, 1 = lồng nhau, 2 = cắt nhau thật sự."""
    ra, rb, d = _arr(ra), _arr(rb), _arr(d)
    disjoint = d >= ra + rb
    nested = ~disjoint & (d <= np.abs(ra - rb))
    return np.where(disjoint, 0, np.where(nested, 1, 2))


def sphere_volume(r) -> np.ndarray:
    return 4.0 / 3.0 * np.pi * _arr(r) ** 3


def intersection_volume(ra, rb, d) -> np.ndarray:
    """`|S_a ∩ S_b|` theo 3 miền (Eq. 4–9 cho miền cắt nhau)."""
    ra, rb, d = np.broadcast_arrays(_arr(ra), _arr(rb), _arr(d))
    reg = regime(ra, rb, d)
    ds = np.where(reg == 2, d, np.maximum(ra, rb))         # giá trị an toàn ở miền không cắt (luôn nằm giữa 2 cận)
    cos_a = np.clip((ra ** 2 + ds ** 2 - rb ** 2) / (2 * ra * ds), -1.0, 1.0)
    cos_b = np.clip((rb ** 2 + ds ** 2 - ra ** 2) / (2 * rb * ds), -1.0, 1.0)
    h1 = rb * (1 - cos_b)
    h2 = ra * (1 - cos_a)
    lens = np.pi * ra * h2 ** 2 - np.pi * h2 ** 3 / 3 + np.pi * rb * h1 ** 2 - np.pi * h1 ** 3 / 3
    nested = sphere_volume(np.minimum(ra, rb))
    return np.where(reg == 0, 0.0, np.where(reg == 1, nested, lens))


def siou(ca, ra, cb, rb, eps: float = SIOU_EPS) -> np.ndarray:
    """Sphere IoU (Eq. 2, 10)."""
    ra, rb = _arr(ra), _arr(rb)
    d = center_distance(ca, cb, eps)
    inter = intersection_volume(ra, rb, d)
    union = sphere_volume(ra) + sphere_volume(rb) - inter
    return inter / np.maximum(union, 1e-12)


def angle_score(ra, rb, d, clamp: float = ARCCOS_CLAMP) -> np.ndarray:
    """`η` (Eq. 14, đã vá Z1): 0 ở miền rời / lồng nhau; `arccos(clamp(cos φ_ab)) / π` ở miền cắt nhau."""
    ra, rb, d = np.broadcast_arrays(_arr(ra), _arr(rb), _arr(d))
    reg = regime(ra, rb, d)
    cos_ab = np.clip((ra ** 2 + rb ** 2 - d ** 2) / (2 * ra * rb), -1 + clamp, 1 - clamp)
    return np.where(reg == 2, np.arccos(cos_ab) / np.pi, 0.0)


def siou_pp_loss(ca, ra, cb, rb, eps: float = SIOU_EPS, clamp: float = ARCCOS_CLAMP) -> np.ndarray:
    """`L_SIoU++` (Eq. 15) tách 3 miền — tham chiếu NumPy."""
    ra, rb = _arr(ra), _arr(rb)
    d = center_distance(ca, cb, eps)
    rdr = d / (d + ra + rb)
    s = siou(ca, ra, cb, rb, eps)
    eta = angle_score(ra, rb, d, clamp)
    return np.where(regime(ra, rb, d) == 0, rdr, 1.0 + rdr - s + eta)
