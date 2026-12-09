"""Cắt patch cho mô hình đúng như lúc huấn luyện (SPECS §11.3 `preprocess`, §11.4, OPEN_ISSUES Y1).

Chuỗi huấn luyện (đóng băng): `preprocess_lidc.extract_scan_patches` → `floor_hu(vol)` → `crop_patch(vol[z], cy, cx, 64,
pad_value=-1000)` → `np.rint` → `int16` (interim `patches_hu.npy`) → `pack_h5.write_split_h5` → `window_hu(hu, -1000, 400)`
→ `float32 (N, 1, 64, 64)`. Module này gọi lại đúng các hàm đó của `src.data.ct_utils` theo cùng thứ tự nên patch
phục vụ trùng **từng bit** với `image` trong `.h5` (golden test §11.4). Tâm `(cy, cx)` cố định cho mọi lát (`center_mode: 3d`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from caafseg._ctutils import crop_patch, floor_hu, window_hu

SUPPORTED_PREPROC_VERSIONS = (1,)


@dataclass(frozen=True)
class Preprocessing:
    patch_size: int = 64
    hu_floor: float = -1000.0
    hu_window: tuple[float, float] = (-1000.0, 400.0)
    pad_value_hu: float = -1000.0
    resample_mm: float | None = None
    center_mode: str = "3d"
    preproc_version: int = 1

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Preprocessing":
        """Từ khối `preprocessing` của `bundle.yaml` (hoặc khối `common` của `configs/data.yaml`)."""
        prep = cls(
            patch_size=int(d.get("patch_size", 64)),
            hu_floor=float(d.get("hu_floor", -1000)),
            hu_window=tuple(float(v) for v in d.get("hu_window", (-1000, 400))),  # type: ignore[arg-type]
            pad_value_hu=float(d.get("pad_value_hu", -1000)),
            resample_mm=None if d.get("resample_mm") is None else float(d["resample_mm"]),
            center_mode=str(d.get("center_mode", "3d")).lower(),
            preproc_version=int(d.get("preproc_version", 1)),
        )
        prep.validate()
        return prep

    def validate(self) -> None:
        if self.preproc_version not in SUPPORTED_PREPROC_VERSIONS:
            raise ValueError(f"preproc_version {self.preproc_version} không được hỗ trợ (hỗ trợ {SUPPORTED_PREPROC_VERSIONS})")
        if self.resample_mm is not None:
            raise ValueError("preproc_version 1 chỉ hỗ trợ resample_mm = null (spacing gốc)")
        if self.center_mode != "3d":
            raise ValueError("preproc_version 1 chỉ hỗ trợ center_mode = 3d")
        if self.patch_size <= 0 or self.patch_size % 2:
            raise ValueError(f"patch_size phải là số chẵn dương, nhận {self.patch_size}")
        if len(self.hu_window) != 2 or not self.hu_window[1] > self.hu_window[0]:
            raise ValueError(f"hu_window không hợp lệ: {self.hu_window}")


def crop_patches_hu(hu_zyx: np.ndarray, zs: Iterable[int], cy: int, cx: int, prep: Preprocessing) -> np.ndarray:
    """Patch HU `int16 (N, S, S)` quanh `(cy, cx)` trên các lát `zs` — tương đương `patches_hu.npy` lúc huấn luyện."""
    zs = [int(z) for z in zs]
    size = prep.patch_size
    out = np.empty((len(zs), size, size), dtype=np.int16)
    for i, z in enumerate(zs):
        if not 0 <= z < hu_zyx.shape[0]:
            raise IndexError(f"lát z={z} ngoài khối (0..{hu_zyx.shape[0] - 1})")
        sl = floor_hu(hu_zyx[z], prep.hu_floor)  # floor theo từng lát = floor cả khối rồi lấy lát (phép theo phần tử)
        patch = crop_patch(sl, int(cy), int(cx), size, pad_value=prep.pad_value_hu)
        out[i] = np.clip(np.rint(patch), -32768, 32767).astype(np.int16)
    return out


def to_model_input(patches_hu: np.ndarray, prep: Preprocessing) -> np.ndarray:
    """`window_hu` như `pack_h5` → `float32 (N, 1, S, S)` trong `[0, 1]`."""
    lo, hi = prep.hu_window
    return window_hu(patches_hu, lo, hi)[:, None].astype(np.float32, copy=False)


def make_model_input(hu_zyx: np.ndarray, zs: Iterable[int], cy: int, cx: int, prep: Preprocessing) -> np.ndarray:
    return to_model_input(crop_patches_hu(hu_zyx, zs, cy, cx, prep), prep)


def patch_window(cy: int, cx: int, size: int, shape_yx: tuple[int, int]) -> tuple[slice, slice, slice, slice]:
    """Ánh xạ patch ↔ ảnh: `(img_y, img_x, patch_y, patch_x)` — phần patch nằm trong ảnh (giống `crop_patch`)."""
    h, w = shape_yx
    y0, x0 = int(cy) - size // 2, int(cx) - size // 2
    sy0, sy1 = max(y0, 0), min(y0 + size, h)
    sx0, sx1 = max(x0, 0), min(x0 + size, w)
    if not (sy0 < sy1 and sx0 < sx1):
        raise ValueError("patch nằm hoàn toàn ngoài ảnh")
    return slice(sy0, sy1), slice(sx0, sx1), slice(sy0 - y0, sy1 - y0), slice(sx0 - x0, sx1 - x0)
