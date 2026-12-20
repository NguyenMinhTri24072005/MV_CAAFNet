"""Một nguồn sự thật cho hình học 3D của Detector (SPECS §15.1, OPEN_ISSUES `Z3`, `Z4`, `Z8`).

Thuần Python/NumPy/SimpleITK/SciPy — **không import `torch`**: dùng chung cho tiền xử lý huấn luyện
(`src.detect.preprocess_3d`) và cho lõi phục vụ `app/backend/caafseg/detect.py` (Phase 16).

Chuỗi xử lý một CT (`preprocess_sitk_image`):
1. Ép hướng chuẩn **`LPS`** (`SimpleITK.DICOMOrient`, chỉ hoán vị / lật trục: tọa độ thế giới của mọi voxel giữ nguyên —
   cùng quy ước `caafseg.io.canonicalize`); trục mảng NumPy là `(Z, Y, X)`.
2. `floor_hu(-1000)` rồi resample đẳng hướng **`1 × 1 × 1 mm³`** `[P]` bằng `ResampleImageFilter` nội suy tuyến tính,
   giữ nguyên `Origin` (tâm voxel `[0, 0, 0]`) và `Direction`, giá trị đệm ngoài biên `-1000 HU`; kích thước mới
   `floor((n − 1)·s / 1 mm) + 1` mỗi trục nên mọi voxel mới nằm trong phạm vi ảnh gốc.
3. **Hộp bao 3D hai lá phổi (`Z4`)**: khí nội cơ thể `-1000 < HU < -320`, bỏ thành phần khí chạm mặt biên Y/X của ảnh
   (khí ngoài cơ thể, bàn chụp), đóng hình thái học 3D, lấy hộp bao + lề **`margin_mm = 20`** mỗi phía (kẹp trong ảnh);
   khí < `0,3 L` → lấy toàn khối và bật cờ `lung_crop_fallback`. **Không zero-out** mô mềm trong hộp.
4. **Lưu HU nguyên bản `int16`** (`Z3`, `PREPROC_VERSION = 2`, quyết định chủ dự án 2026-12-16): làm tròn `1 HU` sang
   `vol_hu: int16` — không cắt trần `+400 HU`, không lượng tử `uint8` — kèm `hu_mean`, `hu_std` (`float32`,
   `max(std, 1e-6)`) của toàn khối hộp phổi. Chuẩn hóa vào mạng lúc nạp bằng `normalize_volume` theo `data.norm_mode`:
   `"zscore"` `[P]` (SCPM-Net §3.5) hoặc `"window"` `[A]` (`clip [-1000, 400] → [0, 1]`, giữ độ mịn `1 HU`).

Bốn hệ tọa độ và phép biến đổi chính xác (`Z8`) — mọi chỉ số là chỉ số **liên tục theo tâm voxel ITK** (voxel `i` có tâm
tại `i`), thứ tự `(z, y, x)`:
- `world` — tọa độ thế giới LPS (mm), thứ tự `(x, y, z)` như `annotations.csv` / SimpleITK.
- `orig` — chỉ số voxel của khối gốc **đã ép LPS** (= `caafseg.io.Volume.hu`).
- `crop_1mm` — chỉ số voxel của khối `1 mm` đã cắt hộp phổi (= mm tính từ tâm voxel đầu của hộp, spacing 1 mm):
  `p_phys = O + D·(idx_orig ⊙ s_orig) = O + D·((idx_crop + crop_start) ⊙ s_1mm)` ⇒
  `idx_crop = idx_orig ⊙ s_orig / s_1mm − crop_start` (D và O triệt tiêu: sai số chỉ còn làm tròn dấu phẩy động).
- `grid` — ô lưới `i` (bước `R` mm) của bản đồ đầu ra trên cửa sổ bắt đầu tại `window_start` (trong `crop_1mm`):
  `c = window_start + (i + 0.5 + Δ)·R` (SPECS §15.2 `M_O`); ngược lại `i = floor((c − ws)/R)`, `Δ = (c − ws)/R − i − 0.5`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

PREPROC_VERSION = 2               # Z3 (2026-12-16): vol_hu int16 HU nguyên bản (v1 = uint8 cửa sổ, đã bỏ)
CANONICAL_ORIENTATION = "LPS"     # trục mảng X→L, Y→P, Z→S (direction đơn vị) — như caafseg.io
TARGET_SPACING_MM = 1.0           # [P] resample đẳng hướng 1×1×1 mm³
HU_FLOOR = -1000.0                # [A] floor_hu (đồng bộ configs/data.yaml common.hu_floor)
HU_WINDOW = (-1000.0, 400.0)      # [A] Z3: cửa sổ vật lý cố định (đồng bộ common.hu_window)
PAD_HU = -1000.0                  # [A] giá trị đệm ngoài biên khi resample
AIR_HU = (-1000.0, -320.0)        # [A] Z4: khí nội cơ thể (mở hai đầu)
MARGIN_MM = 20.0                  # [A] Z4: lề an toàn mỗi phía của hộp bao phổi
MIN_AIR_LITERS = 0.3              # [A] Z4: khí < 0,3 L → fallback toàn khối + cờ lung_crop_fallback
LUNG_DOWNSAMPLE = 2               # tách khí trên lưới thưa 2 mm cho nhanh (hộp vẫn tính ở lưới 1 mm)
LUNG_KEEP_FRAC = 0.1              # giữ mọi thành phần khí nội cơ thể có thể tích ≥ 10% thành phần lớn nhất
LUNG_CLOSING_ITERS = 2
# [A] Lưới an toàn ca FOV hẹp (2026-12-16, ca LUNA16 …147663): khối gốc đủ lớn mà hộp cắt quá hẹp → gần như chắc chắn
# đã mất phổi và bắt nhầm khoang khí bàn chụp. Dải hộp bình thường trên 953 ca NSCLC + LUNA16 thật luôn ≥ 194 × 246 mm
# (cao × rộng), nên ngưỡng 150 / 180 mm còn biên rộng; phantom nhỏ (< 220 mm) không bị ảnh hưởng.
LUNG_GUARD_MIN_EXTENT_MM = 220.0
LUNG_GUARD_MIN_CROP_H_MM = 150.0
LUNG_GUARD_MIN_CROP_W_MM = 180.0
_AXIAL_4CONN = np.array([[[0, 0, 0], [0, 0, 0], [0, 0, 0]],
                         [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
                         [[0, 0, 0], [0, 0, 0], [0, 0, 0]]], bool)   # liên thông 2D trong từng lát z, không nối giữa lát
# Phiên bản thuật toán hộp phổi (`Z4`, `Z8` — chẩn đoán CP-15 → Phase 16, 2026-12-20). Hai phiên bản cho hộp khác nhau
# trên cùng khối 1 mm, kéo theo `hu_mean`/`hu_std` (chuẩn hóa `zscore`) và lưới cửa sổ trượt khác nhau:
#   1 = commit `f35479e` (16/12, trước `41c3e17`): loại thành phần khí **3D** 6-liên thông chạm mặt biên Y/X, không có
#       lưới an toàn FOV hẹp. Toàn bộ `data/detect_3d/{luna16,nsclc}` của Phase 15 (huấn luyện/đánh giá bundle
#       `caafdet-luna16-scpm_baseline@1.0.0`) được tạo bằng phiên bản này — tái tạo trùng 100% `crop_zyx`, `air_liters`,
#       `hu_mean` của `scans.csv` (R01-081, R01-044, R01-094 + 4 scan LUNA16).
#   2 = commit `41c3e17` (hiện hành, mặc định của `preprocess_3d`): xóa khí chạm biên theo từng lát axial 2D + lưới an toàn.
# Đường phục vụ (`app/backend/caafseg/detect.py`) PHẢI dùng đúng phiên bản bundle được huấn luyện (`bundle.yaml`
# `preprocessing.lung_box_version`), nếu không đầu vào mạng lệch phân phối so với lúc huấn luyện.
LUNG_BOX_VERSION = 2
LUNG_BOX_VERSIONS = (1, 2)
PAD_HU_I16 = -1000                # đệm ngoài biên cửa sổ trượt (int16, = không khí)
NORM_MODES = ("zscore", "window")  # data.norm_mode: "zscore" [P] SCPM-Net §3.5 | "window" [A] [-1000, 400] → [0, 1]
HU_STD_MIN = 1e-6
NPZ_KEYS = ("vol_hu", "hu_mean", "hu_std", "orig_shape_zyx", "orig_spacing_zyx", "resampled_shape_zyx", "crop_zyx",
            "origin_xyz", "direction", "spacing_1mm")


# ---------------------------------------------------------------------------
# Hướng trục & resample
# ---------------------------------------------------------------------------
def orientation_code(img: sitk.Image) -> str:
    return sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(tuple(float(v) for v in img.GetDirection()))


def canonicalize_lps(img: sitk.Image) -> tuple[sitk.Image, str]:
    """Hoán vị / lật trục về `LPS` (tọa độ thế giới không đổi); trả `(ảnh, mã hướng gốc)` — như `caafseg.io`."""
    if img.GetDimension() != 3:
        raise ValueError(f"cần ảnh 3D, nhận {img.GetDimension()}D")
    code = orientation_code(img)
    out = img if code == CANONICAL_ORIENTATION else sitk.DICOMOrient(img, CANONICAL_ORIENTATION)
    return out, code


def floor_hu_image(img: sitk.Image, floor: float = HU_FLOOR) -> sitk.Image:
    """`max(HU, floor)` giữ nguyên kiểu điểm ảnh (vùng ngoài khung quét `-3024/-2048` → `-1000`)."""
    return sitk.Maximum(img, float(floor)) if img.GetPixelID() in (sitk.sitkFloat32, sitk.sitkFloat64) \
        else sitk.Clamp(img, img.GetPixelID(), int(floor), 32767)


def isotropic_size(size_xyz, spacing_xyz, target: float = TARGET_SPACING_MM) -> tuple[int, int, int]:
    """Số voxel mỗi trục sau resample: `floor((n − 1)·s / t) + 1` (voxel cuối không vượt tâm voxel cuối của ảnh gốc)."""
    return tuple(int(math.floor((int(n) - 1) * float(s) / float(target) + 1e-6)) + 1
                 for n, s in zip(size_xyz, spacing_xyz))  # type: ignore[return-value]


def resample_isotropic(img: sitk.Image, spacing_mm: float = TARGET_SPACING_MM, pad_value: float = PAD_HU,
                       interpolator: int = sitk.sitkLinear) -> sitk.Image:
    """Resample về spacing đẳng hướng, giữ `Origin` + `Direction` (tâm voxel `[0,0,0]` trùng nhau), ra `float32`."""
    f = sitk.ResampleImageFilter()
    f.SetOutputSpacing((float(spacing_mm),) * 3)
    f.SetSize([int(v) for v in isotropic_size(img.GetSize(), img.GetSpacing(), spacing_mm)])
    f.SetOutputOrigin(img.GetOrigin())
    f.SetOutputDirection(img.GetDirection())
    f.SetTransform(sitk.Transform())
    f.SetDefaultPixelValue(float(pad_value))
    f.SetInterpolator(interpolator)
    f.SetOutputPixelType(sitk.sitkFloat32 if interpolator != sitk.sitkNearestNeighbor else img.GetPixelID())
    return f.Execute(img)


# ---------------------------------------------------------------------------
# Hộp bao phổi (Z4) & cửa sổ HU (Z3)
# ---------------------------------------------------------------------------
@dataclass
class LungBox:
    crop_zyx: tuple[int, int, int, int, int, int]   # [z0, z1, y0, y1, x0, x1) trên lưới 1 mm (z1, y1, x1 loại trừ)
    fallback: bool                                  # True = không tách được khí phổi hợp lệ → lấy toàn khối
    air_liters: float
    air_bbox_zyx: tuple[int, ...] | None             # hộp bao khí trước khi cộng lề (None nếu fallback)
    n_components: int

    @property
    def start_zyx(self) -> np.ndarray:
        return np.array(self.crop_zyx[0::2], dtype=np.int64)

    @property
    def shape_zyx(self) -> tuple[int, int, int]:
        z0, z1, y0, y1, x0, x1 = self.crop_zyx
        return (z1 - z0, y1 - y0, x1 - x0)


def lung_bounding_box(hu_1mm: np.ndarray, spacing_mm: float = TARGET_SPACING_MM, margin_mm: float = MARGIN_MM,
                      air_hu: tuple[float, float] = AIR_HU, min_air_liters: float = MIN_AIR_LITERS,
                      downsample: int = LUNG_DOWNSAMPLE, keep_frac: float = LUNG_KEEP_FRAC,
                      closing_iters: int = LUNG_CLOSING_ITERS, version: int = LUNG_BOX_VERSION) -> LungBox:
    """Hộp bao 3D của khí nội cơ thể (hai lá phổi + khí quản) + lề an toàn — `Z4`.

    `version` (xem `LUNG_BOX_VERSION`): `2` (mặc định) như mô tả dưới; `1` = thuật toán của dữ liệu Phase 15 v1.0.0
    (`_lung_box_v1`, giữ nguyên văn để đường phục vụ tái lập đúng đầu vào lúc huấn luyện).

    1. Xóa khí chạm biên **theo từng lát axial** `z`: gán nhãn liên thông 2D (4-liên thông) trên `air[z]` và chỉ loại
       thành phần chạm `y = 0 / −1` hoặc `x = 0 / −1` **trên chính lát đó** (khí ngoài cơ thể, bàn chụp hở). Phổi /
       khí quản chạm biên ở vài lát (FOV hẹp) chỉ mất phần ở các lát đó, không mất cả lá phổi 3D như cách xóa theo
       thành phần 3D trước đây (14 ca LUNA16 rơi vào fallback, `air_liters < 0,22 L`).
    2. Gán nhãn 3D phần khí còn lại, giữ mọi thành phần có thể tích ≥ `keep_frac` × thành phần lớn nhất, đóng hình thái
       học 3D; khí chạm mặt Z được giữ (phổi thường bị cắt ngang ở lát đầu/cuối).
    3. Lưới an toàn: khối gốc cao ≥ 220 mm mà hộp cắt cao < 150 mm, hoặc rộng ≥ 220 mm mà hộp rộng < 180 mm → coi là
       bắt nhầm khoang khí bàn chụp → fallback toàn khối.
    Chỉ dùng đặc trưng ảnh (không nhìn nhãn); không đụng tới giá trị HU (chỉ trả tọa độ hộp).
    """
    vol = np.asarray(hu_1mm)
    if vol.ndim != 3:
        raise ValueError(f"cần khối 3D, nhận shape {vol.shape}")
    if int(version) not in LUNG_BOX_VERSIONS:
        raise ValueError(f"lung_box_version phải thuộc {LUNG_BOX_VERSIONS}, nhận {version!r}")
    if int(version) == 1:
        return _lung_box_v1(vol, spacing_mm, margin_mm, air_hu, min_air_liters, downsample, keep_frac, closing_iters)
    shape = vol.shape
    ds = max(1, int(downsample))
    small = vol[::ds, ::ds, ::ds]
    air = (small > air_hu[0]) & (small < air_hu[1])
    full = (0, shape[0], 0, shape[1], 0, shape[2])
    voxel_l = (ds * float(spacing_mm)) ** 3 / 1e6
    # (1) xóa khí chạm biên Y/X theo từng lát: một lần label với cấu trúc chỉ nối trong mặt phẳng axial
    lab2d, n2d = ndimage.label(air, structure=_AXIAL_4CONN)
    if n2d:
        border = np.unique(np.concatenate([lab2d[:, 0, :].ravel(), lab2d[:, -1, :].ravel(),
                                           lab2d[:, :, 0].ravel(), lab2d[:, :, -1].ravel()]))
        drop = np.zeros(n2d + 1, bool)
        drop[border] = True
        drop[0] = False
        air &= ~drop[lab2d]
    # (2) thành phần 3D của phần khí nội cơ thể còn lại
    lab, n = ndimage.label(air)
    if n == 0:
        return LungBox(full, True, 0.0, None, 0)
    counts = np.bincount(lab.ravel(), minlength=n + 1)
    counts[0] = 0
    keep = np.flatnonzero(counts >= keep_frac * counts.max())
    mask = np.isin(lab, keep)
    if closing_iters > 0:
        mask = ndimage.binary_closing(mask, structure=np.ones((3, 3, 3), bool), iterations=int(closing_iters))
    air_l = float(mask.sum()) * voxel_l
    if air_l < float(min_air_liters):
        return LungBox(full, True, air_l, None, int(len(keep)))
    idx = [np.flatnonzero(mask.any(axis=tuple(a for a in range(3) if a != ax))) for ax in range(3)]
    air_box = []
    for ax, ii in enumerate(idx):
        lo = int(ii[0]) * ds
        hi = min(shape[ax], int(ii[-1]) * ds + ds)       # loại trừ; ô thưa cuối phủ tới ds voxel
        air_box += [lo, hi]
    m = int(math.ceil(float(margin_mm) / float(spacing_mm)))
    crop = []
    for ax in range(3):
        crop += [max(0, air_box[2 * ax] - m), min(shape[ax], air_box[2 * ax + 1] + m)]
    # (3) lưới an toàn chống cắt nhầm vào khoang khí bàn chụp trên ca FOV hẹp
    sp = float(spacing_mm)
    h_mm, w_mm = shape[1] * sp, shape[2] * sp
    crop_h_mm, crop_w_mm = (crop[3] - crop[2]) * sp, (crop[5] - crop[4]) * sp
    if (h_mm >= LUNG_GUARD_MIN_EXTENT_MM and crop_h_mm < LUNG_GUARD_MIN_CROP_H_MM) or \
            (w_mm >= LUNG_GUARD_MIN_EXTENT_MM and crop_w_mm < LUNG_GUARD_MIN_CROP_W_MM):
        return LungBox(full, True, air_l, None, int(len(keep)))
    return LungBox(tuple(crop), False, air_l, tuple(air_box), int(len(keep)))  # type: ignore[arg-type]


def _lung_box_v1(vol: np.ndarray, spacing_mm: float, margin_mm: float, air_hu: tuple[float, float],
                 min_air_liters: float, downsample: int, keep_frac: float, closing_iters: int) -> LungBox:
    """Hộp phổi phiên bản 1 (nguyên văn `f35479e`): thành phần khí 6-liên thông **3D** chạm mặt biên Y hoặc X bị loại;
    khí chạm mặt Z được giữ; giữ thành phần ≥ `keep_frac` × lớn nhất, đóng hình thái học 3D, cộng lề. Không có lưới an
    toàn FOV hẹp. Chỉ dùng để tái lập dữ liệu / bundle Phase 15 v1.0.0 — không dùng cho dữ liệu mới."""
    shape = vol.shape
    ds = max(1, int(downsample))
    small = vol[::ds, ::ds, ::ds]
    air = (small > air_hu[0]) & (small < air_hu[1])
    lab, n = ndimage.label(air)
    full = (0, shape[0], 0, shape[1], 0, shape[2])
    voxel_l = (ds * float(spacing_mm)) ** 3 / 1e6
    if n == 0:
        return LungBox(full, True, 0.0, None, 0)
    border = np.unique(np.concatenate([lab[:, 0, :].ravel(), lab[:, -1, :].ravel(),
                                       lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    counts = np.bincount(lab.ravel(), minlength=n + 1)
    counts[0] = 0
    counts[border] = 0
    if counts.max() == 0:
        return LungBox(full, True, 0.0, None, 0)
    keep = np.flatnonzero(counts >= keep_frac * counts.max())
    mask = np.isin(lab, keep)
    if closing_iters > 0:
        mask = ndimage.binary_closing(mask, structure=np.ones((3, 3, 3), bool), iterations=int(closing_iters))
    air_l = float(mask.sum()) * voxel_l
    if air_l < float(min_air_liters):
        return LungBox(full, True, air_l, None, int(len(keep)))
    idx = [np.flatnonzero(mask.any(axis=tuple(a for a in range(3) if a != ax))) for ax in range(3)]
    air_box = []
    for ax, ii in enumerate(idx):
        lo = int(ii[0]) * ds
        hi = min(shape[ax], int(ii[-1]) * ds + ds)
        air_box += [lo, hi]
    m = int(math.ceil(float(margin_mm) / float(spacing_mm)))
    crop = []
    for ax in range(3):
        crop += [max(0, air_box[2 * ax] - m), min(shape[ax], air_box[2 * ax + 1] + m)]
    return LungBox(tuple(crop), False, air_l, tuple(air_box), int(len(keep)))  # type: ignore[arg-type]


def hu_to_int16(hu: np.ndarray) -> np.ndarray:
    """HU thực → `int16` làm tròn `1 HU` (`Z3`). Không cắt trần `+400`; chỉ kẹp trong dải biểu diễn `int16`."""
    x = np.rint(np.asarray(hu, dtype=np.float64))
    info = np.iinfo(np.int16)
    return np.clip(x, info.min, info.max).astype(np.int16)


def hu_stats(vol_hu: np.ndarray) -> tuple[np.float32, np.float32]:
    """`(hu_mean, hu_std)` `float32` trên toàn khối hộp phổi (tính ở `float64`), `std ≥ 1e-6`."""
    v = np.asarray(vol_hu, dtype=np.float64)
    if v.size == 0:
        return np.float32(0.0), np.float32(1.0)
    return np.float32(v.mean()), np.float32(max(float(v.std()), HU_STD_MIN))


def normalize_volume(vol_hu: np.ndarray, mode: str = "zscore", *, hu_mean: float | None = None,
                     hu_std: float | None = None, hu_window: tuple[float, float] = HU_WINDOW) -> np.ndarray:
    """Chuẩn hóa `vol_hu` (`int16` hoặc HU thực) → `float32` đầu vào mạng (dùng chung train / eval / export / app).

    - `"zscore"` (mặc định `[P]`, SCPM-Net §3.5): `(hu − hu_mean) / max(hu_std, 1e-6)` với `(hu_mean, hu_std)` của
      **toàn khối hộp phổi** (lưu trong `.npz`) — bắt buộc truyền, không tự tính trên mảnh cửa sổ.
    - `"window"` (đối chứng `[A]`): `(clip(hu, lo, hi) − lo) / (hi − lo) ∈ [0, 1]`, giữ nguyên độ mịn `1 HU`.
    """
    x = np.asarray(vol_hu, dtype=np.float32)
    if mode == "zscore":
        if hu_mean is None or hu_std is None:
            raise ValueError("norm_mode='zscore' cần hu_mean và hu_std của khối hộp phổi")
        return ((x - np.float32(hu_mean)) / np.float32(max(float(hu_std), HU_STD_MIN))).astype(np.float32)
    if mode == "window":
        lo, hi = float(hu_window[0]), float(hu_window[1])
        if not hi > lo:
            raise ValueError(f"cửa sổ HU không hợp lệ: {hu_window}")
        return ((np.clip(x, lo, hi) - np.float32(lo)) / np.float32(hi - lo)).astype(np.float32)
    raise ValueError(f"norm_mode phải thuộc {NORM_MODES}, nhận {mode!r}")


# ---------------------------------------------------------------------------
# Hình học & biến đổi tọa độ 4 tầng (Z8)
# ---------------------------------------------------------------------------
def _as_pts(p) -> np.ndarray:
    a = np.asarray(p, dtype=np.float64)
    if a.shape[-1] != 3:
        raise ValueError(f"tọa độ phải có 3 thành phần ở trục cuối, nhận shape {a.shape}")
    return a


def orig_voxel_to_crop1mm(zyx, orig_spacing_zyx, crop_start_zyx, spacing_1mm: float = TARGET_SPACING_MM) -> np.ndarray:
    """Chỉ số voxel khối gốc (đã LPS) → chỉ số `crop_1mm`: `idx ⊙ s_orig / s_1mm − crop_start`."""
    return (_as_pts(zyx) * np.asarray(orig_spacing_zyx, np.float64) / float(spacing_1mm)
            - np.asarray(crop_start_zyx, np.float64))


def crop1mm_to_orig_voxel(zyx, orig_spacing_zyx, crop_start_zyx, spacing_1mm: float = TARGET_SPACING_MM) -> np.ndarray:
    """Nghịch đảo của `orig_voxel_to_crop1mm`."""
    return ((_as_pts(zyx) + np.asarray(crop_start_zyx, np.float64)) * float(spacing_1mm)
            / np.asarray(orig_spacing_zyx, np.float64))


def world_to_crop1mm(xyz, origin_xyz, direction, crop_start_zyx, spacing_1mm: float = TARGET_SPACING_MM) -> np.ndarray:
    """Tọa độ thế giới LPS `(x, y, z)` mm → chỉ số `crop_1mm (z, y, x)` (đúng `TransformPhysicalPointToContinuousIndex`)."""
    d = np.asarray(direction, np.float64).reshape(3, 3)
    rel = _as_pts(xyz) - np.asarray(origin_xyz, np.float64)
    idx_xyz = np.linalg.solve(d, rel.reshape(-1, 3).T).T.reshape(rel.shape) / float(spacing_1mm)
    return idx_xyz[..., ::-1] - np.asarray(crop_start_zyx, np.float64)


def crop1mm_to_world(zyx, origin_xyz, direction, crop_start_zyx, spacing_1mm: float = TARGET_SPACING_MM) -> np.ndarray:
    """Nghịch đảo của `world_to_crop1mm` (đúng `TransformContinuousIndexToPhysicalPoint`)."""
    d = np.asarray(direction, np.float64).reshape(3, 3)
    idx_xyz = (_as_pts(zyx) + np.asarray(crop_start_zyx, np.float64))[..., ::-1] * float(spacing_1mm)
    return (d @ idx_xyz.reshape(-1, 3).T).T.reshape(idx_xyz.shape) + np.asarray(origin_xyz, np.float64)


def grid_to_crop1mm(grid_idx_zyx, offset_zyx, stride: float, window_start_zyx=(0, 0, 0)) -> np.ndarray:
    """Ô lưới `i` + độ lệch `Δ` (đơn vị bước lưới `R`) → tâm `crop_1mm`: `ws + (i + 0.5 + Δ)·R`."""
    return (np.asarray(window_start_zyx, np.float64)
            + (np.asarray(grid_idx_zyx, np.float64) + 0.5 + _as_pts(offset_zyx)) * float(stride))


def crop1mm_to_grid(zyx, stride: float, window_start_zyx=(0, 0, 0)) -> tuple[np.ndarray, np.ndarray]:
    """Nghịch đảo của `grid_to_crop1mm`: trả `(ô lưới nguyên, độ lệch Δ ∈ [-0.5, 0.5))`."""
    u = (_as_pts(zyx) - np.asarray(window_start_zyx, np.float64)) / float(stride)
    idx = np.floor(u)
    return idx.astype(np.int64), u - idx - 0.5


def grid_centers(grid_shape_zyx, stride: float) -> np.ndarray:
    """Tọa độ (mm, trong cửa sổ) của tâm mọi ô lưới: mảng `(Gz, Gy, Gx, 3)` = `(i + 0.5)·R`."""
    axes = [(np.arange(int(g), dtype=np.float64) + 0.5) * float(stride) for g in grid_shape_zyx]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)


def window_starts(length: int, patch: int = 96, stride: int = 64) -> list[int]:
    """Vị trí bắt đầu các cửa sổ trượt phủ kín `[0, length)`; cửa sổ cuối áp sát biên (hoặc `[0]` nếu khối nhỏ hơn patch)."""
    length, patch, stride = int(length), int(patch), int(stride)
    if stride <= 0 or patch <= 0:
        raise ValueError("patch và stride phải > 0")
    if length <= patch:
        return [0]
    starts = list(range(0, length - patch + 1, stride))
    if starts[-1] != length - patch:
        starts.append(length - patch)
    return starts


def sliding_window_grid(shape_zyx, patch: int = 96, stride: int = 64) -> list[tuple[int, int, int]]:
    zs, ys, xs = (window_starts(n, patch, stride) for n in shape_zyx)
    return [(z, y, x) for z in zs for y in ys for x in xs]


def extract_window(vol: np.ndarray, start_zyx, patch: int = 96, pad_value: float = PAD_HU_I16) -> np.ndarray:
    """Cắt cửa sổ `patch³` bắt đầu tại `start_zyx` (có thể âm / vượt biên) — phần ngoài khối đệm `pad_value`
    (mặc định `-1000 HU`; ép sang dtype của `vol`, ví dụ giá trị đã chuẩn hóa khi `vol` là `float32`). Kết quả luôn là
    bản sao (an toàn khi `vol` là `np.memmap` sẽ đóng ngay sau đó)."""
    out = np.full((patch,) * 3, pad_value, dtype=vol.dtype)
    src, dst = [], []
    for s, n in zip((int(v) for v in start_zyx), vol.shape):
        lo, hi = max(0, s), min(n, s + patch)
        if hi <= lo:
            return out
        src.append(slice(lo, hi))
        dst.append(slice(lo - s, hi - s))
    out[tuple(dst)] = vol[tuple(src)]
    return out


def coord_maps(start_zyx, crop_shape_zyx, patch: int = 96) -> np.ndarray:
    """3 kênh tọa độ tương đối `(z_rel, y_rel, x_rel) ∈ [0, 1]` theo hệ hộp bao phổi (`coord_maps: true`, `Z5`)."""
    chans = []
    for ax, (s, n) in enumerate(zip(start_zyx, crop_shape_zyx)):
        v = np.clip((np.arange(patch, dtype=np.float32) + float(s)) / max(float(n) - 1.0, 1.0), 0.0, 1.0)
        shape = [1, 1, 1]
        shape[ax] = patch
        chans.append(np.broadcast_to(v.reshape(shape), (patch,) * 3))
    return np.stack(chans).astype(np.float32)


@dataclass
class Geometry3D:
    """Hình học đủ để đi khứ hồi `world ↔ orig ↔ crop_1mm` (lưu cùng `vol_hu` trong `<scan_id>.npz`)."""

    orig_shape_zyx: tuple[int, int, int]
    orig_spacing_zyx: tuple[float, float, float]
    origin_xyz: tuple[float, float, float]
    direction: tuple[float, ...]
    resampled_shape_zyx: tuple[int, int, int]
    crop_zyx: tuple[int, int, int, int, int, int]
    spacing_1mm: float = TARGET_SPACING_MM
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def crop_start_zyx(self) -> np.ndarray:
        return np.array(self.crop_zyx[0::2], dtype=np.float64)

    @property
    def crop_shape_zyx(self) -> tuple[int, int, int]:
        z0, z1, y0, y1, x0, x1 = self.crop_zyx
        return (z1 - z0, y1 - y0, x1 - x0)

    def orig_to_crop(self, zyx) -> np.ndarray:
        return orig_voxel_to_crop1mm(zyx, self.orig_spacing_zyx, self.crop_start_zyx, self.spacing_1mm)

    def crop_to_orig(self, zyx) -> np.ndarray:
        return crop1mm_to_orig_voxel(zyx, self.orig_spacing_zyx, self.crop_start_zyx, self.spacing_1mm)

    def world_to_crop(self, xyz) -> np.ndarray:
        return world_to_crop1mm(xyz, self.origin_xyz, self.direction, self.crop_start_zyx, self.spacing_1mm)

    def crop_to_world(self, zyx) -> np.ndarray:
        return crop1mm_to_world(zyx, self.origin_xyz, self.direction, self.crop_start_zyx, self.spacing_1mm)

    def crop_to_orig_int(self, zyx) -> np.ndarray:
        """Chỉ số voxel nguyên `(z, y, x)` gần nhất trên khối gốc (kẹp trong ảnh) — tọa độ gửi sang `CAAF-ResUNet`."""
        idx = np.rint(self.crop_to_orig(zyx)).astype(np.int64)
        return np.clip(idx, 0, np.asarray(self.orig_shape_zyx) - 1)

    def to_npz_fields(self) -> dict[str, np.ndarray]:
        return {
            "orig_shape_zyx": np.asarray(self.orig_shape_zyx, np.int32),
            "orig_spacing_zyx": np.asarray(self.orig_spacing_zyx, np.float64),
            "resampled_shape_zyx": np.asarray(self.resampled_shape_zyx, np.int32),
            "crop_zyx": np.asarray(self.crop_zyx, np.int32),
            "origin_xyz": np.asarray(self.origin_xyz, np.float64),
            "direction": np.asarray(self.direction, np.float64),
            "spacing_1mm": np.asarray(self.spacing_1mm, np.float64),
        }

    @classmethod
    def from_npz(cls, data) -> "Geometry3D":
        return cls(
            orig_shape_zyx=tuple(int(v) for v in data["orig_shape_zyx"]),
            orig_spacing_zyx=tuple(float(v) for v in data["orig_spacing_zyx"]),
            origin_xyz=tuple(float(v) for v in data["origin_xyz"]),
            direction=tuple(float(v) for v in np.asarray(data["direction"]).ravel()),
            resampled_shape_zyx=tuple(int(v) for v in data["resampled_shape_zyx"]),
            crop_zyx=tuple(int(v) for v in data["crop_zyx"]),
            spacing_1mm=float(data["spacing_1mm"]) if "spacing_1mm" in data else TARGET_SPACING_MM,
        )


@dataclass
class Preprocessed3D:
    vol_hu: np.ndarray                 # (Z, Y, X) int16 HU nguyên bản trong hộp phổi, lưới 1 mm
    geometry: Geometry3D
    lung_box: LungBox
    orientation_in: str                # mã hướng trước khi ép LPS (ví dụ "RAS" cho ca nằm sấp LUNA16)
    hu_1mm: np.ndarray | None = None   # khối HU 1 mm đầy đủ (chỉ giữ khi keep_hu=True — kiểm thử / QC)
    hu_mean: np.float32 = np.float32(0.0)
    hu_std: np.float32 = np.float32(1.0)
    lung_box_version: int = LUNG_BOX_VERSION

    def npz_fields(self) -> dict[str, np.ndarray]:
        """Toàn bộ trường của `<scan_id>.npz` (`preproc_version = 2`)."""
        return {"vol_hu": self.vol_hu, "hu_mean": np.float32(self.hu_mean), "hu_std": np.float32(self.hu_std),
                **self.geometry.to_npz_fields(), "lung_crop_fallback": np.asarray(bool(self.lung_box.fallback)),
                "preproc_version": np.asarray(PREPROC_VERSION, np.int32),
                "lung_box_version": np.asarray(int(self.lung_box_version), np.int32)}


def preprocess_sitk_image(img: sitk.Image, *, spacing_mm: float = TARGET_SPACING_MM, hu_floor: float = HU_FLOOR,
                          pad_value: float = PAD_HU,
                          margin_mm: float = MARGIN_MM, air_hu: tuple[float, float] = AIR_HU,
                          min_air_liters: float = MIN_AIR_LITERS, keep_hu: bool = False,
                          lung_box_version: int = LUNG_BOX_VERSION) -> Preprocessed3D:
    """Chuỗi §15.1 bước 1–4 cho một ảnh CT HU: LPS → floor → resample 1 mm → hộp phổi + lề → `int16` HU + thống kê.

    Ảnh trung gian SimpleITK (khối floor, khối resample) được bỏ tham chiếu ngay khi xong việc để hạ đỉnh RAM khi
    phục vụ (`Z7`); không đổi giá trị nào."""
    can, code = canonicalize_lps(img)
    sx, sy, sz = can.GetSpacing()
    nx, ny, nz = can.GetSize()
    origin_xyz = tuple(float(v) for v in can.GetOrigin())
    direction = tuple(float(v) for v in can.GetDirection())
    floored = floor_hu_image(can, hu_floor)
    del can
    res = resample_isotropic(floored, spacing_mm, pad_value)
    del floored
    hu = sitk.GetArrayFromImage(res)                       # (Z, Y, X) float32
    del res
    box = lung_bounding_box(hu, spacing_mm, margin_mm, air_hu, min_air_liters, version=lung_box_version)
    z0, z1, y0, y1, x0, x1 = box.crop_zyx
    vol_hu = hu_to_int16(hu[z0:z1, y0:y1, x0:x1])
    hu_mean, hu_std = hu_stats(vol_hu)
    geom = Geometry3D(
        orig_shape_zyx=(int(nz), int(ny), int(nx)),
        orig_spacing_zyx=(float(sz), float(sy), float(sx)),
        origin_xyz=origin_xyz,
        direction=direction,
        resampled_shape_zyx=tuple(int(v) for v in hu.shape),
        crop_zyx=tuple(int(v) for v in box.crop_zyx),
        spacing_1mm=float(spacing_mm),
    )
    return Preprocessed3D(vol_hu=vol_hu, geometry=geom, lung_box=box, orientation_in=code,
                          hu_1mm=hu if keep_hu else None, hu_mean=hu_mean, hu_std=hu_std,
                          lung_box_version=int(lung_box_version))


def canonical_mask_index(mask_img: sitk.Image) -> np.ndarray:
    """Mảng mặt nạ `(Z, Y, X)` đã ép LPS (cùng phép hoán vị/lật với ảnh CT cùng hình học)."""
    can, _ = canonicalize_lps(mask_img)
    return sitk.GetArrayFromImage(can)


def distance_to_box_faces(zyx, r_mm, box_shape_zyx, spacing_1mm: float = TARGET_SPACING_MM,
                          open_faces=None) -> np.ndarray:
    """Khoảng cách (mm) từ tâm nốt (`crop_1mm`) tới mặt gần nhất của hộp phổi `[−0,5, n − 0,5]` mỗi trục.

    `open_faces` (6 bool theo thứ tự z0, z1, y0, y1, x0, x1): mặt trùng biên ảnh gốc (`True`) không phải do hộp bao cắt
    nên được bỏ qua — trả `inf` nếu mọi mặt đều mở. Dùng cho kiểm tra bắt buộc 2 của §15.1 (`≥ r* + 8 mm`).
    """
    p = _as_pts(zyx).reshape(-1, 3)
    n = np.asarray(box_shape_zyx, np.float64)
    lo = (p + 0.5) * spacing_1mm
    hi = (n - 0.5 - p) * spacing_1mm
    faces = np.stack([lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1], lo[:, 2], hi[:, 2]], axis=1)
    if open_faces is not None:
        faces = np.where(np.asarray(open_faces, bool)[None, :], np.inf, faces)
    return faces.min(axis=1)


def image_edge_faces(crop_zyx, resampled_shape_zyx) -> list[bool]:
    """6 cờ: mặt hộp nào trùng biên khối resample (không phải do hộp bao cắt)."""
    z0, z1, y0, y1, x0, x1 = (int(v) for v in crop_zyx)
    nz, ny, nx = (int(v) for v in resampled_shape_zyx)
    return [z0 == 0, z1 == nz, y0 == 0, y1 == ny, x0 == 0, x1 == nx]


# ---------------------------------------------------------------------------
# CT DICOM (lưới `preprocess_lidc.CTVolume`) → SimpleITK, và đường vào chung `preprocess_ct_3d`
# ---------------------------------------------------------------------------
def dicom_geometry(spacing_zyx, z_pos, ipp_xy, iop) -> tuple[tuple, tuple, tuple]:
    """`(spacing_xyz, origin_xyz, direction)` ITK của lưới CT DICOM (lát sắp theo z tăng dần): origin = IPP lát đầu,
    direction = `[cosin hàng, cosin cột, hướng chồng lát]`, spacing z = khoảng cách IPP đầu–cuối / (N − 1)."""
    iop = np.asarray(iop, np.float64)
    row, col = iop[:3], iop[3:]
    first = np.array([ipp_xy[0][0], ipp_xy[0][1], z_pos[0]], np.float64)
    if len(z_pos) > 1:
        last = np.array([ipp_xy[-1][0], ipp_xy[-1][1], z_pos[-1]], np.float64)
        normal = (last - first) / np.linalg.norm(last - first)
        sz = float(np.linalg.norm(last - first)) / (len(z_pos) - 1)
    else:
        normal, sz = np.cross(row, col), float(spacing_zyx[0])
    spacing = (float(spacing_zyx[2]), float(spacing_zyx[1]), sz)
    return spacing, tuple(float(v) for v in first), tuple(float(v) for v in np.stack([row, col, normal], axis=1).ravel())


def dicom_index_to_world(zyx, spacing_xyz, origin_xyz, direction) -> np.ndarray:
    """Chỉ số liên tục `(z, y, x)` trên lưới DICOM → tọa độ thế giới `(x, y, z)` mm (công thức ITK `O + D·(S ⊙ i)`)."""
    p = np.asarray(zyx, np.float64)
    idx = p.reshape(-1, 3)[:, ::-1]
    D = np.asarray(direction, np.float64).reshape(3, 3)
    w = np.asarray(origin_xyz, np.float64) + (idx * np.asarray(spacing_xyz, np.float64)) @ D.T
    return w.reshape(p.shape)


def ct_volume_to_sitk(vol_zyx: np.ndarray, spacing_zyx, z_pos, ipp_xy, iop) -> sitk.Image:
    """Dựng ảnh SimpleITK từ `preprocess_lidc.CTVolume` theo `dicom_geometry` (giả định lát đều — kiểm tra trước)."""
    img = sitk.GetImageFromArray(np.ascontiguousarray(vol_zyx))
    spacing, origin, direction = dicom_geometry(spacing_zyx, z_pos, ipp_xy, iop)
    img.SetSpacing(spacing)
    img.SetOrigin(origin)
    img.SetDirection(direction)
    return img


def slice_uniformity(z_pos, rel_tol: float = 0.1) -> tuple[bool, float]:
    """Lát có đều không: `max |Δz − median(Δz)| ≤ rel_tol · median(Δz)`; trả `(ok, độ lệch tối đa mm)`."""
    dz = np.diff(np.asarray(z_pos, np.float64))
    if len(dz) == 0:
        return True, 0.0
    dev = float(np.abs(dz - np.median(dz)).max())
    return bool(dev <= float(rel_tol) * float(np.median(dz))), dev


def preprocess_ct_3d(ct: Any, **kwargs) -> Preprocessed3D:
    """Đường vào chung của §15.1 cho một CT: nhận `SimpleITK.Image` (LUNA16 `.mhd`, app) hoặc đối tượng kiểu
    `preprocess_lidc.CTVolume` (có `vol_zyx`, `spacing_zyx`, `z_pos`, `ipp_xy`, `iop` — LIDC / NSCLC DICOM)."""
    if not isinstance(ct, sitk.Image):
        ct = ct_volume_to_sitk(ct.vol_zyx, ct.spacing_zyx, ct.z_pos, ct.ipp_xy, ct.iop)
    return preprocess_sitk_image(ct, **kwargs)


# ---------------------------------------------------------------------------
# Đọc `<scan_id>.npz` (preproc_version 2)
# ---------------------------------------------------------------------------
@dataclass
class ScanVolume:
    vol_hu: np.ndarray                 # (Z, Y, X) int16 HU
    hu_mean: float
    hu_std: float
    geometry: Geometry3D
    lung_crop_fallback: bool = False

    def normalized(self, mode: str = "zscore", hu_window: tuple[float, float] = HU_WINDOW) -> np.ndarray:
        return normalize_volume(self.vol_hu, mode, hu_mean=self.hu_mean, hu_std=self.hu_std, hu_window=hu_window)


def load_scan_npz(path, with_volume: bool = True) -> ScanVolume:
    """Nạp `<scan_id>.npz` của `preprocess_3d`. Tệp cũ `preproc_version 1` (`vol_u8`) bị từ chối — chạy lại tiền xử lý."""
    with np.load(path) as z:
        if "vol_hu" not in z.files:
            raise ValueError(f"{Path(path).name}: thiếu vol_hu (tệp preproc_version 1 uint8 đã bỏ — chạy lại "
                             "src.detect.preprocess_3d)")
        vol = np.asarray(z["vol_hu"]) if with_volume else np.zeros((0, 0, 0), np.int16)
        return ScanVolume(vol_hu=vol, hu_mean=float(z["hu_mean"]), hu_std=float(z["hu_std"]),
                          geometry=Geometry3D.from_npz(z),
                          lung_crop_fallback=bool(z["lung_crop_fallback"]) if "lung_crop_fallback" in z.files else False)


# ---------------------------------------------------------------------------
# Cache `.npy` không nén + `mmap` (tùy chọn, biến môi trường `DET_NPY_CACHE`) — tăng tốc đọc khi train / val / eval
# ---------------------------------------------------------------------------
# `<scan_id>.npz` nén → mỗi lần lấy 1 patch 96³ phải giải nén cả khối (~50–100 MB). Khi `DET_NPY_CACHE` trỏ tới một thư
# mục trên đĩa local (Colab: `/content/det_npy_cache`), `vol_hu` được giải nén 1 lần thành `<scan_id>.npy` (`int16`) +
# `<scan_id>.json` (metadata nhẹ: `hu_mean`, `hu_std`, `shape`, `geometry`) trong thư mục con riêng của từng `data_dir`
# (`<tên>_<băm đường dẫn>` → không lẫn `luna16` / `lidc` / `nsclc`), rồi đọc bằng `np.load(mmap_mode="r")` — chỉ trang
# đĩa chứa patch được đọc. Khóa mỗi scan = SHA-256 trong `manifest.json` của `data_dir` (+ kích thước tệp), thiếu thì
# `(size, mtime_ns)` của `.npz`: `.npz` đổi → khóa đổi → mục cache bị coi là cũ (đọc `.npz`) và được tạo lại ở lần
# `ensure_npy_cache` kế tiếp. Không đặt / rỗng → hành vi đọc `.npz` như cũ. Giá trị trả về trùng từng bit với `.npz`.
NPY_CACHE_ENV = "DET_NPY_CACHE"
NPY_CACHE_VERSION = 1
NPY_CACHE_MIN_FREE_GB = 25.0       # [A] luôn chừa ≥ 25 GB trống sau khi giải nén, không đủ → đọc .npz như cũ
NPY_CACHE_WORKERS = 4


def npy_cache_root() -> Path | None:
    """Thư mục gốc cache từ `DET_NPY_CACHE` (`None` nếu không đặt hoặc rỗng)."""
    v = os.environ.get(NPY_CACHE_ENV, "").strip()
    return Path(v) if v else None


def npy_cache_dir(data_dir, root=None) -> Path | None:
    """Thư mục con cache riêng của `data_dir`: `<root>/<tên data_dir>_<sha1(đường dẫn tuyệt đối)[:10]>`."""
    root = npy_cache_root() if root is None else Path(root)
    if root is None:
        return None
    d = Path(data_dir).resolve()
    return root / f"{d.name}_{hashlib.sha1(d.as_posix().encode('utf-8')).hexdigest()[:10]}"


def read_manifest_files(data_dir) -> dict[str, str] | None:
    """`{tên tệp: sha256}` từ `<data_dir>/manifest.json` (`None` nếu thiếu / hỏng)."""
    p = Path(data_dir) / "manifest.json"
    if not p.is_file():
        return None
    try:
        files = json.loads(p.read_text(encoding="utf-8")).get("files") or {}
    except (OSError, ValueError):
        return None
    return {str(k): str(v) for k, v in files.items()}


def npz_cache_key(npz_path, manifest_files: dict[str, str] | None = None) -> str:
    """Khóa cache 1 scan: `sha256:<SHA-256 trong manifest>:<size>` hoặc `stat:<size>:<mtime_ns>` khi manifest thiếu."""
    p = Path(npz_path)
    st = p.stat()
    h = (manifest_files or {}).get(p.name)
    return f"sha256:{h}:{st.st_size}" if h else f"stat:{st.st_size}:{st.st_mtime_ns}"


def _cache_paths(cache_dir: Path, scan_id: str) -> tuple[Path, Path]:
    return Path(cache_dir) / f"{scan_id}.npy", Path(cache_dir) / f"{scan_id}.json"


def read_cache_meta(cache_dir, scan_id: str, key: str) -> dict[str, Any] | None:
    """Metadata của mục cache nếu hợp lệ với `key` (và tệp `.npy` tồn tại), ngược lại `None`."""
    npy, meta = _cache_paths(Path(cache_dir), scan_id)
    try:
        m = json.loads(meta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if m.get("version") != NPY_CACHE_VERSION or m.get("key") != key or not npy.is_file():
        return None
    return m


def _atomic_write(path: Path, write: Callable[[Any], None]) -> None:
    """Ghi vào `<path>.<pid>.<thread>.tmp` rồi `os.replace` (không bao giờ để lại tệp ghi dở dưới tên thật)."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "wb") as fh:
            write(fh)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def build_npy_cache_entry(npz_path, cache_dir, key: str) -> dict[str, Any]:
    """Giải nén `vol_hu` của 1 `.npz` → `<scan_id>.npy` + `<scan_id>.json` (metadata ghi sau cùng = dấu "xong")."""
    npz = Path(npz_path)
    sid = npz.stem
    sc = load_scan_npz(npz)
    vol = np.ascontiguousarray(sc.vol_hu)
    g = sc.geometry
    meta = {"version": NPY_CACHE_VERSION, "key": key, "scan_id": sid, "shape": [int(v) for v in vol.shape],
            "dtype": str(vol.dtype), "hu_mean": float(sc.hu_mean), "hu_std": float(sc.hu_std),
            "lung_crop_fallback": bool(sc.lung_crop_fallback),
            "geometry": {"orig_shape_zyx": list(g.orig_shape_zyx), "orig_spacing_zyx": list(g.orig_spacing_zyx),
                         "origin_xyz": list(g.origin_xyz), "direction": list(g.direction),
                         "resampled_shape_zyx": list(g.resampled_shape_zyx), "crop_zyx": list(g.crop_zyx),
                         "spacing_1mm": float(g.spacing_1mm)}}
    npy, meta_path = _cache_paths(Path(cache_dir), sid)
    _atomic_write(npy, lambda fh: np.save(fh, vol, allow_pickle=False))
    _atomic_write(meta_path, lambda fh: fh.write(json.dumps(meta, ensure_ascii=False).encode("utf-8")))
    return meta


def _npz_volume_bytes(npz: Path) -> int:
    """Kích thước `vol_hu.npy` sau giải nén (đọc thư mục zip, không giải nén); lỗi → ước lượng thô 4 × tệp nén."""
    try:
        with zipfile.ZipFile(npz) as zf:
            return int(zf.getinfo("vol_hu.npy").file_size)
    except (OSError, KeyError, zipfile.BadZipFile):
        return 4 * npz.stat().st_size


def ensure_npy_cache(data_dir, scan_ids: Iterable[str], *, root=None, workers: int = NPY_CACHE_WORKERS,
                     min_free_gb: float = NPY_CACHE_MIN_FREE_GB, log: Callable[[str], None] = print) -> Path | None:
    """Bảo đảm mọi scan trong `scan_ids` có mục cache hợp lệ; trả thư mục cache, hoặc `None` (= đọc `.npz`) khi
    `DET_NPY_CACHE` không đặt, không tạo được thư mục, hoặc đĩa trống `< cần thêm + min_free_gb`. Scan lỗi khi giải nén
    chỉ bị cảnh báo (đường đọc tự rơi về `.npz` cho scan đó). Giải nén song song `workers` luồng, ghi atomic."""
    cache_dir = npy_cache_dir(data_dir, root)
    if cache_dir is None:
        return None
    data_dir = Path(data_dir)
    man = read_manifest_files(data_dir)
    todo, need = [], 0
    for sid in dict.fromkeys(str(s) for s in scan_ids):
        npz = data_dir / f"{sid}.npz"
        if not npz.is_file():
            continue                                # để đường đọc .npz báo lỗi thiếu tệp như cũ
        key = npz_cache_key(npz, man)
        if read_cache_meta(cache_dir, sid, key) is None:
            todo.append((npz, key))
            need += _npz_volume_bytes(npz)
    if not todo:
        return cache_dir
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(cache_dir).free
    except OSError as e:
        log(f"⚠ [npy_cache] không dùng được {cache_dir} ({e}) → đọc .npz như cũ")
        return None
    gib = 2 ** 30
    if free < need + float(min_free_gb) * gib:
        log(f"⚠ [npy_cache] đĩa còn {free / gib:.1f} GB < cần {need / gib:.1f} GB + {float(min_free_gb):.0f} GB dự "
            f"phòng ({cache_dir}) → đọc .npz như cũ")
        return None
    log(f"[npy_cache] giải nén {len(todo)} scan ({need / gib:.1f} GB, {int(workers)} luồng) → {cache_dir}")
    t0, done, failed = time.time(), 0, []
    step = max(1, len(todo) // 10)
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = {ex.submit(build_npy_cache_entry, npz, cache_dir, key): npz.stem for npz, key in todo}
        for f in as_completed(futs):
            try:
                f.result()
            except Exception as e:                  # noqa: BLE001 — scan lỗi vẫn đọc được qua .npz
                failed.append(futs[f])
                log(f"⚠ [npy_cache] {futs[f]}: {type(e).__name__}: {e} → scan này đọc .npz")
            done += 1
            if done % step == 0 or done == len(todo):
                log(f"[npy_cache] {done}/{len(todo)} scan ({time.time() - t0:.0f}s)")
    if failed:
        log(f"⚠ [npy_cache] {len(failed)} scan không tạo được cache")
    return cache_dir


def load_scan_cached(npz_path, cache_dir, manifest_files: dict[str, str] | None = None) -> ScanVolume | None:
    """`ScanVolume` từ cache (`vol_hu` là `np.memmap` chỉ đọc) nếu mục cache khớp khóa hiện tại của `.npz`, ngược lại
    `None`. Người gọi cắt / chuẩn hóa xong thì bỏ tham chiếu để đóng mmap (không giữ qua `fork`)."""
    npz = Path(npz_path)
    try:
        key = npz_cache_key(npz, manifest_files)
    except OSError:
        return None
    m = read_cache_meta(cache_dir, npz.stem, key)
    if m is None:
        return None
    try:
        vol = np.load(_cache_paths(Path(cache_dir), npz.stem)[0], mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError):
        return None
    if list(vol.shape) != list(m["shape"]) or str(vol.dtype) != m["dtype"]:
        return None
    return ScanVolume(vol_hu=vol, hu_mean=float(m["hu_mean"]), hu_std=float(m["hu_std"]),
                      geometry=Geometry3D.from_npz(m["geometry"]), lung_crop_fallback=bool(m["lung_crop_fallback"]))


def load_scan_volume(npz_path, cache_dir=None, manifest_files: dict[str, str] | None = None) -> ScanVolume:
    """Đọc 1 scan: cache `.npy` mmap nếu `cache_dir` có mục hợp lệ, ngược lại `load_scan_npz` (hành vi cũ)."""
    if cache_dir is not None:
        sc = load_scan_cached(npz_path, cache_dir, manifest_files)
        if sc is not None:
            return sc
    return load_scan_npz(npz_path)
