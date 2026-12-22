"""Lõi toán học dùng chung của `RGSN-CAAFNet-2.5D` — SPECS §20.3, §20.4.

Chỉ NumPy (không torch, không I/O) để lúc huấn luyện và `app/backend/caafseg` dùng **cùng một** phép lấy mẫu.

Quy ước tọa độ
--------------
- Tâm pixel `(i, j)` của lát gốc nằm ở `(i·sy, j·sx)` mm; tâm hộp `(cy, cx)` là chỉ số pixel **liên tục**.
- Hộp cạnh `L` mm được chia thành `size × size` ô bằng nhau; mẫu thứ `k` nằm ở **tâm ô**:
  `c − L/2 + (k + ½)·L/size`. Phép dán ngược dùng đúng quan hệ này nên không lệch nửa pixel.
- Nhánh không có `r̂` là phép cắt nguyên `size × size` pixel của `v1.0.0` (`ct_utils.crop_patch`, pixel `(cy, cx)` nằm ở
  `(size//2, size//2)`), trùng từng bit với patch huấn luyện cũ.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.data.ct_utils import HU_FLOOR, crop_patch, window_hu

GRID = 64
SCALE_ALPHA = 5.0                     # L = α·r̂ với α = 2,5 · 2 (SPECS §20.3 mục 1, Phép đo 1)
L_MIN_MM, L_MAX_MM = 24.0, 96.0
HU_WINDOW = (-1000.0, 400.0)
PRIOR_FLOOR = 0.10                    # p_floor (§20.3 mục 2)
FLOOR_Z_SCALE, FLOOR_Z_MARGIN_MM = 2.0, 4.0
FLOOR_XY_SCALE = 1.5
MAX_RATERS = 4                        # cụm R > 4 là cụm gộp lỗi, bị loại (§20.2)
# Mô hình nhiễu (§20.3 mục 3, Phép đo 2): cận trên đường kính 2·r_gt (mm) → μ_bin
RADIUS_NOISE_BINS = ((6.0, 0.037), (10.0, -0.007), (20.0, -0.039), (math.inf, -0.082))
RADIUS_NOISE_SIGMA, RADIUS_NOISE_TAIL_SIGMA, RADIUS_NOISE_TAIL_PROB = 0.12, 0.25, 0.05
CENTER_NOISE_BASE_MM, CENTER_NOISE_PER_MM = 0.45, 0.05


def _check_radius(r_hat: float) -> float:
    r = float(r_hat)
    if not (math.isfinite(r) and r > 0):
        raise ValueError(f"bán kính r̂ phải hữu hạn và > 0, nhận {r_hat!r}")
    return r


# ---------------------------------------------------------------------------
# Hộp cắt
# ---------------------------------------------------------------------------
def crop_side_mm(r_hat: float) -> float:
    """`L(r̂) = clip(5·r̂, 24, 96)` mm."""
    return float(min(max(SCALE_ALPHA * _check_radius(r_hat), L_MIN_MM), L_MAX_MM))


@dataclass(frozen=True)
class CropBox:
    """Hộp cắt trong mặt phẳng. `side_mm = None` → nhánh dự phòng: cắt cố định `size` pixel ở spacing gốc."""

    cy: float
    cx: float
    sy: float
    sx: float
    side_mm: float | None = None
    size: int = GRID

    def __post_init__(self):
        if not (self.sy > 0 and self.sx > 0):
            raise ValueError(f"spacing phải > 0, nhận {(self.sy, self.sx)}")
        if self.side_mm is not None and not self.side_mm > 0:
            raise ValueError(f"cạnh hộp phải > 0, nhận {self.side_mm}")
        if self.size <= 0 or self.size % 2:
            raise ValueError(f"size phải là số chẵn dương, nhận {self.size}")

    @property
    def fixed(self) -> bool:
        return self.side_mm is None

    @property
    def center_px(self) -> tuple[int, int]:
        """Tâm nguyên của nhánh dự phòng (làm tròn như `preprocess_lidc.extract_scan_patches`)."""
        return int(round(self.cy)), int(round(self.cx))

    def grid_px(self) -> tuple[np.ndarray, np.ndarray]:
        """Chỉ số pixel liên tục `(ys, xs)` của `size` mẫu theo mỗi trục."""
        k = np.arange(self.size, dtype=np.float64)
        if self.side_mm is None:
            iy, ix = self.center_px
            return iy - self.size // 2 + k, ix - self.size // 2 + k
        off = ((k + 0.5) / self.size - 0.5) * self.side_mm
        return self.cy + off / self.sy, self.cx + off / self.sx

    def shifted(self, dy: float, dx: float) -> "CropBox":
        """Cùng hộp trong hệ tọa độ đã dời gốc (ví dụ từ ảnh gốc sang khối con: `dy = −crop_y0`)."""
        return CropBox(self.cy + dy, self.cx + dx, self.sy, self.sx, self.side_mm, self.size)


def make_box(cy: float, cx: float, spacing_yx, r_hat: float | None = None, size: int = GRID) -> CropBox:
    """Có `r̂` → hộp chuẩn hóa tỷ lệ; `r̂ = None` → cắt cố định `size` pixel như `v1.0.0`."""
    side = None if r_hat is None else crop_side_mm(r_hat)
    return CropBox(float(cy), float(cx), float(spacing_yx[0]), float(spacing_yx[1]), side, int(size))


# ---------------------------------------------------------------------------
# Lấy mẫu
# ---------------------------------------------------------------------------
def bilinear_grid(img: np.ndarray, ys: np.ndarray, xs: np.ndarray, pad_value: float) -> np.ndarray:
    """Nội suy bilinear `img (..., H, W)` tại lưới tích `ys × xs`; pixel ngoài ảnh coi như bằng `pad_value`."""
    a = np.asarray(img)
    if a.ndim < 2:
        raise ValueError(f"cần ảnh ít nhất 2 chiều, nhận shape {a.shape}")
    h, w = a.shape[-2:]

    def axis(c: np.ndarray, n: int):
        c = np.asarray(c, dtype=np.float64)
        i0 = np.floor(c).astype(np.int64)
        idx = np.stack([i0, i0 + 1])
        frac = c - i0
        return np.clip(idx, 0, n - 1), (idx >= 0) & (idx < n), np.stack([1.0 - frac, frac])

    iy, vy, wy = axis(ys, h)
    ix, vx, wx = axis(xs, w)
    out = np.zeros((*a.shape[:-2], iy.shape[1], ix.shape[1]), dtype=np.float64)
    for p in range(2):
        rows = a[..., iy[p], :]
        for q in range(2):
            valid = vy[p][:, None] & vx[q][None, :]
            vals = np.where(valid, rows[..., ix[q]], float(pad_value))
            out += vals * (wy[p][:, None] * wx[q][None, :])
    return out


def stack_indices(z: int, nz: int) -> tuple[int, int, int]:
    """Ba lát gốc `(z−1, z, z+1)`, kẹp biên `clip(·, 0, Z−1)`."""
    if not 0 <= int(z) < int(nz):
        raise IndexError(f"lát z={z} ngoài khối (0..{int(nz) - 1})")
    return tuple(min(max(int(z) + d, 0), int(nz) - 1) for d in (-1, 0, 1))  # type: ignore[return-value]


def sample_stack(stack_hu: np.ndarray, box: CropBox, hu_window: tuple[float, float] = HU_WINDOW) -> np.ndarray:
    """`(C, H, W)` HU gốc → `float32 (C, size, size)` trong `[0, 1]` (cắt đáy −1000, đệm −1000, cửa sổ HU)."""
    s = np.asarray(stack_hu)
    if s.ndim != 3:
        raise ValueError(f"cần chồng lát (C, H, W), nhận shape {s.shape}")
    s = np.maximum(s, HU_FLOOR)
    if box.fixed:
        cy, cx = box.center_px
        hu = np.stack([crop_patch(sl.astype(np.float32), cy, cx, box.size, pad_value=HU_FLOOR) for sl in s])
    else:
        ys, xs = box.grid_px()
        hu = bilinear_grid(s, ys, xs, HU_FLOOR)
    return window_hu(hu, *hu_window)


def sample_slices(vol_hu: np.ndarray, z: int, box: CropBox, hu_window: tuple[float, float] = HU_WINDOW) -> np.ndarray:
    """Đầu vào 3 lát `(3, size, size)` của lát `z` lấy thẳng từ khối `(Z, Y, X)`."""
    return sample_stack(np.asarray(vol_hu)[list(stack_indices(z, len(vol_hu)))], box, hu_window)


def sample_mask(mask_yx: np.ndarray, box: CropBox) -> np.ndarray:
    """Mặt nạ nhị phân gốc → lưới `size × size` (`uint8`): bilinear rồi ngưỡng `≥ 0,5`."""
    m = (np.asarray(mask_yx) > 0).astype(np.float32)
    if box.fixed:
        return crop_patch(m, *box.center_px, box.size, pad_value=0.0).astype(np.uint8)
    return (bilinear_grid(m, *box.grid_px(), 0.0) >= 0.5).astype(np.uint8)


def sample_votes(votes_yx: np.ndarray, num_raters: int, box: CropBox) -> np.ndarray:
    """Bản đồ phiếu gốc → lưới `size × size`, vẫn là số nguyên `0..R`.

    Lấy mẫu từng mặt nạ mức `votes ≥ k` (`k = 1..R`) bằng `sample_mask` rồi cộng lại. Các mức lồng nhau và bilinear đơn
    điệu nên kết quả `≥ k` **khi và chỉ khi** mẫu của mức `k` bằng 1; mặt nạ đồng thuận trên lưới mạng vì vậy trùng đúng
    `sample_mask(votes ≥ ⌈R/2⌉)`, không lệch giữa nhãn mềm và nhãn nhị phân.
    """
    v = np.asarray(votes_yx)
    out = np.zeros((box.size, box.size), dtype=np.uint8)
    for k in range(1, int(num_raters) + 1):
        out += sample_mask(v >= k, box)
    return out


def paste_prob(prob: np.ndarray, box: CropBox, shape_yx: tuple[int, int]) -> np.ndarray:
    """Đưa bản đồ xác suất `(size, size)` về khung pixel gốc `(Y, X)` (`float32`, ngoài hộp = 0).

    Pixel gốc có tâm nằm trong hộp được nội suy bilinear từ lưới mạng; nửa ô sát mép hộp lấy giá trị mẫu ngoài cùng.
    """
    p = np.asarray(prob, dtype=np.float32)
    if p.shape != (box.size, box.size):
        raise ValueError(f"cần bản đồ {(box.size, box.size)}, nhận {p.shape}")
    h, w = (int(v) for v in shape_yx)
    out = np.zeros((h, w), dtype=np.float32)
    if box.side_mm is None:
        cy, cx = box.center_px
        y0, x0 = cy - box.size // 2, cx - box.size // 2
        ys, xs = np.arange(max(y0, 0), min(y0 + box.size, h)), np.arange(max(x0, 0), min(x0 + box.size, w))
        if len(ys) and len(xs):
            out[np.ix_(ys, xs)] = p[np.ix_(ys - y0, xs - x0)]
        return out
    half, cell, last = box.side_mm / 2.0, box.side_mm / box.size, box.size - 1

    def axis(n: int, c: float, s: float):
        d = (np.arange(n) - c) * s
        i = np.nonzero(np.abs(d) <= half)[0]
        return i, np.clip((d[i] + half) / cell - 0.5, 0.0, last)

    ys, gy = axis(h, box.cy, box.sy)
    xs, gx = axis(w, box.cx, box.sx)
    if len(ys) and len(xs):
        out[np.ix_(ys, xs)] = bilinear_grid(p, gy, gx, 0.0)
    return out


def roundtrip_mask(mask_yx: np.ndarray, box: CropBox) -> np.ndarray:
    """Mặt nạ gốc → lưới mạng (nhị phân) → khung gốc (`≥ 0,5`): trần đạt được của mô hình hoàn hảo (Phép đo 1)."""
    m = np.asarray(mask_yx)
    return (paste_prob(sample_mask(m, box), box, m.shape) >= 0.5).astype(np.uint8)


# ---------------------------------------------------------------------------
# Kênh tiên nghiệm Gauss 3D mềm có sàn
# ---------------------------------------------------------------------------
def max_half_extent_mm(r_hat: float) -> float:
    """Trần bán trục dọc `2,0·r̂ + 4,0` mm (§20.5 mục 1) — cũng là tầm dọc trục của sàn tiên nghiệm."""
    return FLOOR_Z_SCALE * _check_radius(r_hat) + FLOOR_Z_MARGIN_MM


def gaussian_prior(box: CropBox, r_hat: float | None, dz_mm: float) -> np.ndarray:
    """Kênh thứ 4 `float32 (size, size)`: Gauss 3D quanh tâm hộp, sàn `0,10` trong tầm; `r̂ = None` → toàn 0."""
    if r_hat is None:
        return np.zeros((box.size, box.size), dtype=np.float32)
    r = _check_radius(r_hat)
    ys, xs = box.grid_px()
    cy, cx = box.center_px if box.fixed else (box.cy, box.cx)
    d2 = (((ys - cy) * box.sy) ** 2)[:, None] + (((xs - cx) * box.sx) ** 2)[None, :]
    dz = float(dz_mm)
    gauss = np.exp(-(d2 + dz * dz) / (2.0 * r * r))
    in_range = (abs(dz) <= max_half_extent_mm(r)) & (np.sqrt(d2) <= FLOOR_XY_SCALE * r)
    return np.maximum(gauss, PRIOR_FLOOR * in_range).astype(np.float32)


# ---------------------------------------------------------------------------
# Nhãn đa bác sĩ
# ---------------------------------------------------------------------------
def consensus_votes(num_raters: int) -> int:
    """`⌈R/2⌉` — số phiếu tối thiểu của mặt nạ đồng thuận."""
    r = int(num_raters)
    if r < 1:
        raise ValueError(f"số bác sĩ phải ≥ 1, nhận {num_raters}")
    return (r + 1) // 2


def consensus_mask(votes: np.ndarray, num_raters: int) -> np.ndarray:
    return (np.asarray(votes) >= consensus_votes(num_raters)).astype(np.uint8)


def soft_target(votes: np.ndarray, num_raters: int) -> np.ndarray:
    """Đích mềm căn ngưỡng (§20.4, `A5`): `t > 0,5 ⟺ v ≥ ⌈R/2⌉`; `R ∈ {1, 2}` giữ nhãn nhị phân."""
    r = int(num_raters)
    if not 1 <= r <= MAX_RATERS:
        raise ValueError(f"num_raters phải thuộc 1..{MAX_RATERS} (cụm R > {MAX_RATERS} bị loại), nhận {num_raters}")
    v = np.asarray(votes)
    if v.size and (v.min() < 0 or v.max() > r):
        raise ValueError(f"số phiếu phải thuộc 0..{r}, nhận [{v.min()}, {v.max()}]")
    if r <= 2:
        return consensus_mask(v, r).astype(np.float32)
    lut = 0.5 + (np.arange(r + 1, dtype=np.float64) - consensus_votes(r) + 0.5) / (r + 1)
    lut[0], lut[r] = 0.0, 1.0
    return lut.astype(np.float32)[v.astype(np.int64)]


# ---------------------------------------------------------------------------
# Mô hình nhiễu (c, r) — sinh từ nhãn thật, không chạy Detector
# ---------------------------------------------------------------------------
def radius_noise_mu(r_gt: float) -> float:
    d = 2.0 * _check_radius(r_gt)
    return next(mu for hi, mu in RADIUS_NOISE_BINS if d <= hi)


def noisy_radius(r_gt: float, rng: np.random.Generator) -> float:
    """`log r̃ = log r_gt + ε`: 95% `N(μ_bin, 0,12²)`, 5% `N(0, 0,25²)`."""
    mu = radius_noise_mu(r_gt)
    if rng.random() < RADIUS_NOISE_TAIL_PROB:
        eps = rng.normal(0.0, RADIUS_NOISE_TAIL_SIGMA)
    else:
        eps = rng.normal(mu, RADIUS_NOISE_SIGMA)
    return float(r_gt) * math.exp(eps)


def center_noise_mm(r_gt: float, rng: np.random.Generator) -> np.ndarray:
    """Độ lệch tâm `(Δz, Δy, Δx)` mm, mỗi trục `N(0, (0,45 + 0,05·r_gt)²)`."""
    return rng.normal(0.0, CENTER_NOISE_BASE_MM + CENTER_NOISE_PER_MM * _check_radius(r_gt), size=3)
