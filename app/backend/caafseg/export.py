"""Xuất kết quả phân đoạn (SPECS §11.3 `export`, chặng A): mặt nạ NIfTI, JSON số đo, PNG chồng mặt nạ.

- NIfTI: mặt nạ `uint8 {0, 1}` lấy hình học bằng `CopyInformation(ct)` (`caafseg.nifti.mask_image`) nên cùng lưới voxel
  & affine với ảnh đã ép hướng (và chồng khít lên DICOM gốc khi mở trong 3D Slicer vì tọa độ thế giới không đổi). Ghi
  qua hàm ghi NIfTI duy nhất `caafseg.nifti.write_nifti` (header không định danh). DICOM-SEG thuộc `M1`.
- JSON: số đo + cờ + nguồn gốc mô hình; không tên tệp gốc, không tag định danh (Y14).
- PNG: lát có diện tích mặt nạ lớn nhất, cửa sổ phổi, viền mặt nạ màu đỏ; 1 pixel = 1 voxel (không nội suy).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from caafseg.io import Volume
from caafseg.nifti import ct_image, mask_image, write_nifti

DISCLAIMER = "Công cụ nghiên cứu, không phải thiết bị y tế, không dùng cho chẩn đoán."
WINDOWS = {"lung": (-600.0, 1500.0), "mediastinum": (40.0, 400.0)}   # (WL, WW)


def volume_ct_image(volume: Volume):
    return ct_image(volume.hu, volume.spacing_zyx, volume.origin_xyz, volume.direction)


def export_mask_nifti(volume: Volume, mask: np.ndarray, path: str | Path, ct=None) -> Path:
    """`ct` = ảnh CT SimpleITK dựng sẵn (tránh dựng lại khi xuất nhiều mặt nạ)."""
    return write_nifti(mask_image(mask, ct if ct is not None else volume_ct_image(volume)), path)


def export_ct_nifti(volume: Volume, path: str | Path) -> Path:
    return write_nifti(volume_ct_image(volume), path)


def _json_safe(obj: Any):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def result_json(result, volume: Volume) -> dict[str, Any]:
    d = result.to_dict()
    d.update({
        "disclaimer": DISCLAIMER,
        "origin": "ai",
        "ct": {"shape_zyx": list(volume.shape), "spacing_zyx_mm": list(volume.spacing_zyx),
               "origin_xyz_mm": list(volume.origin_xyz), "direction": list(volume.direction),
               "source_format": volume.meta.get("format")},
    })
    return _json_safe(d)


def export_json(result, volume: Volume, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result_json(result, volume), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def window_to_uint8(hu: np.ndarray, window: str | tuple[float, float] = "lung") -> np.ndarray:
    wl, ww = WINDOWS[window] if isinstance(window, str) else window
    lo, hi = wl - ww / 2.0, wl + ww / 2.0
    return (np.clip((np.asarray(hu, np.float32) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def overlay_rgb(hu_2d: np.ndarray, mask_2d: np.ndarray, window="lung", color=(255, 40, 40)) -> np.ndarray:
    g = window_to_uint8(hu_2d, window)
    rgb = np.stack([g, g, g], -1)
    m = np.asarray(mask_2d) > 0
    edge = m & ~ndimage.binary_erosion(m, border_value=0)
    rgb[m] = (0.7 * rgb[m] + 0.3 * np.array(color)).astype(np.uint8)
    rgb[edge] = color
    return rgb


def export_png(volume: Volume, mask: np.ndarray, path: str | Path, z: int | None = None, window="lung") -> Path:
    from PIL import Image

    m = np.asarray(mask) > 0
    if z is None:
        z = int(np.argmax(m.sum(axis=(1, 2)))) if m.any() else volume.shape[0] // 2
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay_rgb(volume.hu[z], m[z], window)).save(path)
    return path


def export_all(result, volume: Volume, out_dir: str | Path, stem: str = "seg") -> dict[str, Path]:
    out_dir = Path(out_dir)
    return {
        "nifti": export_mask_nifti(volume, result.mask, out_dir / f"{stem}.nii.gz"),
        "json": export_json(result, volume, out_dir / f"{stem}.json"),
        "png": export_png(volume, result.mask, out_dir / f"{stem}.png"),
    }
