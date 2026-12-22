"""Cắt patch cho mô hình đúng như lúc huấn luyện (SPECS §11.3 `preprocess`, §11.4, OPEN_ISSUES Y1).

Chuỗi huấn luyện (đóng băng): `preprocess_lidc.extract_scan_patches` → `floor_hu(vol)` → `crop_patch(vol[z], cy, cx, 64,
pad_value=-1000)` → `np.rint` → `int16` (interim `patches_hu.npy`) → `pack_h5.write_split_h5` → `window_hu(hu, -1000, 400)`
→ `float32 (N, 1, 64, 64)`. Module này gọi lại đúng các hàm đó của `src.data.ct_utils` theo cùng thứ tự nên patch
phục vụ trùng **từng bit** với `image` trong `.h5` (golden test §11.4). Tâm `(cy, cx)` cố định cho mọi lát (`center_mode: 3d`).

`interface_version: 2` (`RGSN-CAAFNet-2.5D`, SPECS §20.3) dùng `Preprocessing25D` + `make_model_input_25d`: chồng 3 lát
`(z−1, z, z+1)`, hộp `L(r̂)` và kênh tiên nghiệm lấy từ `src.rgsn.sampling_25d` — cùng module với lúc huấn luyện. Module đó chỉ
được import khi thực sự có bundle v2, nên bundle v1 không phụ thuộc vào nó.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from caafseg._ctutils import crop_patch, floor_hu, import_src, window_hu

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


def sampling_25d():
    """`src.rgsn.sampling_25d` (thuần NumPy), import lười."""
    return import_src("src.rgsn.sampling_25d")


@dataclass(frozen=True)
class Preprocessing25D(Preprocessing):
    """Tiền xử lý của bundle `interface_version: 2`: chuẩn hóa tỷ lệ theo r̂ (`scale_norm`) và kênh Gauss (`prior`)."""

    preproc_version: int = 2
    in_channels: int = 3
    scale_norm: bool = False
    prior: bool = False

    @classmethod
    def from_meta(cls, meta: dict[str, Any]) -> "Preprocessing25D":
        """Từ cả `bundle.yaml`; hằng số hình học khác `sampling_25d` → từ chối thay vì âm thầm cắt sai."""
        s = sampling_25d()
        d, sn, pr = meta["preprocessing"], meta.get("scale_norm") or {}, meta.get("prior") or {}
        expected = {"scale_norm": (sn, {"alpha": s.SCALE_ALPHA, "l_min_mm": s.L_MIN_MM, "l_max_mm": s.L_MAX_MM, "grid": s.GRID}),
                    "prior": (pr, {"floor": s.PRIOR_FLOOR, "floor_z_scale": s.FLOOR_Z_SCALE,
                                   "floor_z_margin_mm": s.FLOOR_Z_MARGIN_MM, "floor_xy_scale": s.FLOOR_XY_SCALE})}
        for name, (block, const) in expected.items():
            if not isinstance(block.get("enabled"), bool):
                raise ValueError(f"interface_version 2 cần {name}.enabled (true / false)")
            bad = {k: block.get(k) for k, v in const.items() if block["enabled"] and not math.isclose(float(block.get(k, "nan")), v)}
            if bad:
                raise ValueError(f"{name} khai báo {bad}, phiên bản này chỉ hỗ trợ {const}")
        prep = cls(patch_size=int(d["patch_size"]), hu_floor=float(d["hu_floor"]),
                   hu_window=tuple(float(v) for v in d["hu_window"]),  # type: ignore[arg-type]
                   pad_value_hu=float(d["pad_value_hu"]),
                   resample_mm=None if d.get("resample_mm") is None else float(d["resample_mm"]),
                   center_mode=str(d.get("center_mode", "3d")).lower(), preproc_version=int(d.get("preproc_version", -1)),
                   in_channels=int((meta["interface"] or {}).get("in_channels", -1)), scale_norm=sn["enabled"],
                   prior=pr["enabled"])
        prep.validate()
        return prep

    def validate(self) -> None:
        s = sampling_25d()
        if self.preproc_version != 2:
            raise ValueError(f"interface_version 2 cần preproc_version 2, nhận {self.preproc_version}")
        if self.in_channels not in (3, 4) or (self.prior and self.in_channels != 4):
            raise ValueError(f"in_channels = {self.in_channels} không hợp lệ (3, hoặc 4 khi có kênh tiên nghiệm)")
        same = (self.patch_size == s.GRID and self.hu_window == s.HU_WINDOW and self.resample_mm is None
                and self.hu_floor == self.pad_value_hu == s.HU_FLOOR and self.center_mode == "3d")
        if not same:
            raise ValueError("khối preprocessing khác hằng số của src.rgsn.sampling_25d")


def make_model_input_25d(hu_zyx: np.ndarray, zs: Iterable[int], cy: float, cx: float, spacing_zyx, z0: int,
                         radius_mm: float | None, prep: Preprocessing25D):
    """`(float32 (N, C, 64, 64), hộp cắt)`: kênh CT của lát `z` và, khi `in_channels = 4`, kênh Gauss với
    `Δz = (z − z0)·s_z` mm. Không có `radius_mm` → cắt `64×64` px gốc và `P = 0`."""
    s = sampling_25d()
    sz, sy, sx = (float(v) for v in spacing_zyx)
    box = s.make_box(cy, cx, (sy, sx), radius_mm if prep.scale_norm else None, prep.patch_size)
    r_prior = radius_mm if prep.prior else None
    out = []
    for z in zs:
        x = s.sample_slices(hu_zyx, int(z), box, prep.hu_window)
        if prep.in_channels == 4:
            x = np.concatenate([x, s.gaussian_prior(box, r_prior, (int(z) - int(z0)) * sz)[None]])
        out.append(x)
    return np.stack(out).astype(np.float32, copy=False), box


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
