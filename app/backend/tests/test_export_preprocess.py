"""`caafseg.export` (NIfTI cùng hình học, JSON, PNG) và `caafseg.preprocess` (gọi đúng `src.data.ct_utils`)."""
from __future__ import annotations

import json

import numpy as np
import pytest
import SimpleITK as sitk
from conftest import make_volume, sphere_volume, write_dicom_series

from caafseg._ctutils import crop_patch, floor_hu, window_hu
from caafseg.export import export_all, export_ct_nifti
from caafseg.io import read_volume
from caafseg.preprocess import Preprocessing, crop_patches_hu, make_model_input, patch_window
from caafseg.segment import segment


def test_preprocess_equals_ct_utils_chain():
    rng = np.random.default_rng(1)
    hu = rng.integers(-3024, 3000, size=(5, 70, 50)).astype(np.int16)
    prep = Preprocessing()
    x = make_model_input(hu, [0, 2, 4], 10, 45, prep)     # patch chạm biên → pad -1000
    flo = floor_hu(hu, -1000)
    ref = np.stack([np.rint(crop_patch(flo[z], 10, 45, 64, pad_value=-1000)).astype(np.int16) for z in (0, 2, 4)])
    assert np.array_equal(crop_patches_hu(hu, [0, 2, 4], 10, 45, prep), ref)
    assert x.dtype == np.float32 and x.shape == (3, 1, 64, 64)
    assert np.array_equal(x, window_hu(ref, -1000, 400)[:, None].astype(np.float32))
    assert x.min() >= 0 and x.max() <= 1


def test_patch_window_maps_back():
    iy, ix, py, px = patch_window(10, 45, 64, (70, 50))
    assert (iy.start, iy.stop, ix.start, ix.stop) == (0, 42, 13, 50)
    assert (py.start, py.stop, px.start, px.stop) == (22, 64, 0, 37)


def test_crop_out_of_range_slice():
    with pytest.raises(IndexError):
        crop_patches_hu(np.zeros((2, 8, 8), np.int16), [2], 4, 4, Preprocessing())


def test_export_nifti_geometry_matches_ct(tmp_path, bundle):
    hu, gt = sphere_volume()
    write_dicom_series(tmp_path / "ct", hu, spacing_zyx=(1.0, 0.7, 0.7), iop=(-1, 0, 0, 0, -1, 0))
    vol = read_volume(tmp_path / "ct")
    res = segment(vol, (20, 47, 47), bundle)
    out = export_all(res, vol, tmp_path / "out", stem="s001")
    ct = sitk.ReadImage(str(export_ct_nifti(vol, tmp_path / "out" / "ct.nii.gz")))
    m = sitk.ReadImage(str(out["nifti"]))
    assert m.GetSize() == ct.GetSize()
    assert np.allclose(m.GetOrigin(), ct.GetOrigin(), atol=1e-3)
    assert np.allclose(m.GetDirection(), ct.GetDirection(), atol=1e-5)
    assert np.allclose(m.GetSpacing(), ct.GetSpacing(), atol=1e-5)
    arr = sitk.GetArrayFromImage(m)
    assert arr.dtype == np.uint8 and set(np.unique(arr)) <= {0, 1} and np.array_equal(arr, res.mask)
    # mặt nạ đặt lên DICOM gốc (hướng nằm sấp) vẫn trúng nốt: tọa độ thế giới của tâm khớp
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(tmp_path / "ct")))
    raw = reader.Execute()
    zc, yc, xc = np.argwhere(res.mask).mean(0)
    idx = raw.TransformPhysicalPointToContinuousIndex(m.TransformContinuousIndexToPhysicalPoint((xc, yc, zc)))
    assert np.allclose((idx[2], idx[1], idx[0]), np.argwhere(gt).mean(0), atol=0.6)
    d = json.loads(out["json"].read_text(encoding="utf-8"))
    assert d["origin"] == "ai" and d["model"] == "caafseg-test-threshold@0.0.1" and "disclaimer" in d
    assert "BI_MAT" not in out["json"].read_text(encoding="utf-8")
    from PIL import Image

    png = np.asarray(Image.open(out["png"]))
    assert png.shape == (*vol.shape[1:], 3) and (png[..., 0] == 255).any()


def test_export_json_nan_to_null(tmp_path, bundle):
    hu, _ = sphere_volume()
    vol = make_volume(hu)
    res = segment(vol, (20, 48, 48), bundle)
    res.measurements["solidity_max_slice"] = float("nan")
    out = export_all(res, vol, tmp_path)
    assert json.loads(out["json"].read_text(encoding="utf-8"))["measurements"]["solidity_max_slice"] is None
