"""Số đo hình học của một mặt nạ 3D — một nguồn sự thật cho mọi mặt nạ (SPECS §11.3 `measure`, OPEN_ISSUES Y16).

- Gọi lại hàm đóng băng của `src.data.ct_utils`: `compute_nodule_diameters` (đường kính tương đương 3D / 2D lớn nhất)
  và `compute_patch_morphology` trên lát có diện tích lớn nhất (`mean_hu`, `min_hu`, `std_hu`, `solidity`).
- Mã mới: số lát, `z_range`, thể tích (mm³), thống kê HU 3D, trục dài (Feret lớn nhất trên mọi lát trục), trục ngắn
  (độ rộng lớn nhất vuông góc với trục dài trên cùng lát), chạm biên ảnh, số thành phần liên thông 3D.

Feret tính trên **góc pixel** (mỗi voxel là ô `[y-½, y+½] × [x-½, x+½]` nhân spacing riêng `sy`, `sx`), nên 1 pixel có
trục dài = đường chéo ô. Đây là số đo hình học tái lập được từ mặt nạ, KHÔNG phải phép đo đã kiểm định lâm sàng
(không thay RECIST / Fleischner / Lung-RADS).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage

from caafseg._ctutils import compute_nodule_diameters, compute_patch_morphology

MEASURE_VERSION = 1
CONNECTIVITY_3D = np.ones((3, 3, 3), dtype=bool)   # 26-liên thông


def _corner_points(mask_2d: np.ndarray, sy: float, sx: float) -> np.ndarray:
    ys, xs = np.nonzero(mask_2d)
    if len(ys) == 0:
        return np.zeros((0, 2))
    # chỉ cần pixel biên (đỉnh bao lồi luôn thuộc pixel biên)
    edge = mask_2d & ~ndimage.binary_erosion(mask_2d, border_value=0)
    ys, xs = np.nonzero(edge)
    offs = np.array([[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]])
    pts = (np.stack([ys, xs], 1)[:, None, :] + offs[None]).reshape(-1, 2)
    pts = np.unique(pts, axis=0)
    return pts * np.array([sy, sx])


def _hull(pts: np.ndarray) -> np.ndarray:
    if len(pts) < 3:
        return pts
    try:
        from scipy.spatial import ConvexHull

        return pts[ConvexHull(pts).vertices]
    except Exception:  # noqa: BLE001 — điểm thẳng hàng
        return pts


def feret_axes(mask_2d: np.ndarray, spacing_yx: tuple[float, float]) -> tuple[float, float]:
    """`(trục_dài, trục_ngắn)` mm của một lát: Feret lớn nhất và độ rộng vuông góc với nó."""
    m = np.asarray(mask_2d) > 0
    if not m.any():
        return 0.0, 0.0
    pts = _hull(_corner_points(m, float(spacing_yx[0]), float(spacing_yx[1])))
    diff = pts[:, None, :] - pts[None, :, :]
    d2 = (diff ** 2).sum(-1)
    i, j = np.unravel_index(int(np.argmax(d2)), d2.shape)
    long_axis = float(math.sqrt(d2[i, j]))
    if long_axis == 0:
        return 0.0, 0.0
    u = (pts[j] - pts[i]) / long_axis
    perp = np.array([-u[1], u[0]])
    proj = pts @ perp
    return long_axis, float(proj.max() - proj.min())


def count_components(mask_3d: np.ndarray) -> int:
    return int(ndimage.label(np.asarray(mask_3d) > 0, structure=CONNECTIVITY_3D)[1])


def measure(mask_3d: np.ndarray, hu_zyx: np.ndarray, spacing_zyx) -> dict[str, Any]:
    """Số đo của `mask_3d` (cùng lưới với `hu_zyx`, HU gốc). Mặt nạ rỗng → số đo 0 / NaN, `n_slices = 0`."""
    m = np.asarray(mask_3d) > 0
    hu = np.asarray(hu_zyx)
    if m.shape != hu.shape or m.ndim != 3:
        raise ValueError(f"mặt nạ {m.shape} và ảnh {hu.shape} phải cùng shape 3D")
    sz, sy, sx = (float(s) for s in spacing_zyx)
    areas = m.sum(axis=(1, 2))
    zs = np.nonzero(areas)[0]
    out: dict[str, Any] = {"measure_version": MEASURE_VERSION}
    if len(zs) == 0:
        nan = float("nan")
        out.update(n_slices=0, z_range=None, n_voxels=0, volume_mm3=0.0, diam_3d_mm=0.0, diam_2d_max_mm=0.0,
                   long_axis_mm=0.0, short_axis_mm=0.0, long_axis_z=None, max_area_z=None,
                   hu_mean=nan, hu_std=nan, hu_min=nan, hu_max=nan, hu_median=nan,
                   max_slice_mean_hu=nan, max_slice_min_hu=nan, max_slice_std_hu=nan, solidity_max_slice=nan,
                   n_components=0, touches_image_border=False)
        return out
    # đếm trên hộp bao mặt nạ: kết quả trùng khối đầy đủ, nhanh hơn nhiều (SLO lưu chỉnh sửa ≤ 2 s, SPECS §13.6)
    z0, z1 = int(zs[0]), int(zs[-1]) + 1
    flat = m[z0:z1].any(axis=0)
    ys, xs = np.nonzero(flat.any(axis=1))[0], np.nonzero(flat.any(axis=0))[0]
    box = (slice(z0, z1), slice(int(ys[0]), int(ys[-1]) + 1), slice(int(xs[0]), int(xs[-1]) + 1))
    crop = m[box]
    d3, d2 = compute_nodule_diameters(crop, (sz, sy, sx))
    z_max_area = int(np.argmax(areas))
    morph = compute_patch_morphology(hu[z_max_area], m[z_max_area])
    vals = hu[box][crop].astype(np.float64)
    best = (0.0, 0.0, int(zs[0]))
    for z in zs:
        la, sa = feret_axes(m[z], (sy, sx))
        if la > best[0]:
            best = (la, sa, int(z))
    touches = any(b.start == 0 or b.stop == n for b, n in zip(box, m.shape))
    n_vox = int(areas.sum())
    out.update(
        n_slices=int(len(zs)),
        z_range=[int(zs[0]), int(zs[-1])],
        n_voxels=n_vox,
        volume_mm3=float(n_vox * sz * sy * sx),
        diam_3d_mm=float(d3),
        diam_2d_max_mm=float(d2),
        long_axis_mm=best[0],
        short_axis_mm=best[1],
        long_axis_z=best[2],
        max_area_z=z_max_area,
        hu_mean=float(vals.mean()),
        hu_std=float(vals.std()),
        hu_min=float(vals.min()),
        hu_max=float(vals.max()),
        hu_median=float(np.median(vals)),
        max_slice_mean_hu=float(morph["mean_hu"]),
        max_slice_min_hu=float(morph["min_hu"]),
        max_slice_std_hu=float(morph["std_hu"]),
        solidity_max_slice=float(morph["solidity"]),
        n_components=count_components(crop),
        touches_image_border=touches,
    )
    return out
