"""Cầu nối tới `src.data.ct_utils` (đóng băng ở `v3.3-phase8-freeze`) — một nguồn sự thật cho tiền xử lý (SPECS §11–14.0.1, Y1).

Backend không viết lại `floor_hu` / `window_hu` / `crop_patch` / `compute_nodule_diameters` / `compute_patch_morphology`
mà import thẳng từ gốc repo. Thứ tự tìm gốc repo:
1. `src` đã import được (pytest `pythonpath = ["../.."]`, hoặc image backend chép `src/__init__.py`,
   `src/data/__init__.py`, `src/data/ct_utils.py` — SPECS §12.1);
2. biến môi trường `CAAFSEG_REPO_ROOT`;
3. đi ngược từ thư mục của tệp này tới thư mục đầu tiên có `src/data/ct_utils.py`.
`src.data.ct_utils` chỉ phụ thuộc numpy + scipy (không torch).
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path


def find_repo_root() -> Path | None:
    env = os.environ.get("CAAFSEG_REPO_ROOT")
    cands = [Path(env)] if env else []
    cands += list(Path(__file__).resolve().parents)
    for c in cands:
        if (c / "src" / "data" / "ct_utils.py").is_file():
            return c
    return None


def import_src(name: str):
    """Import một module thuần NumPy của gốc repo (`src.data.ct_utils`, `src.detect.coords_3d`, `src.detect.froc`…)
    theo cùng thứ tự tìm gốc repo như trên — một nguồn sự thật, không chép công thức sang backend."""
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name not in (name, "src") and not name.startswith(f"{exc.name}."):
            raise                                   # lỗi import bên trong module (thiếu phụ thuộc) — không che đi
        root = find_repo_root()
        if root is None:
            raise ModuleNotFoundError(
                f"không tìm thấy {name} — đặt CAAFSEG_REPO_ROOT tới gốc repo MV_CAAFNet"
            ) from None
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        return importlib.import_module(name)


def _import_ct_utils():
    return import_src("src.data.ct_utils")


ct_utils = _import_ct_utils()
floor_hu = ct_utils.floor_hu
window_hu = ct_utils.window_hu
crop_patch = ct_utils.crop_patch
compute_nodule_diameters = ct_utils.compute_nodule_diameters
compute_patch_morphology = ct_utils.compute_patch_morphology

__all__ = ["ct_utils", "find_repo_root", "import_src", "floor_hu", "window_hu", "crop_patch", "compute_nodule_diameters",
           "compute_patch_morphology"]
