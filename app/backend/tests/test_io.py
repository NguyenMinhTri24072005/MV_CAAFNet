"""`caafseg.io` trên DICOM tổng hợp: HU, ép hướng giữ tọa độ thế giới, từ chối ảnh không hợp lệ, zip an toàn, không PHI."""
from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest
import SimpleITK as sitk
from conftest import write_dicom_series, zip_dir

from caafseg.io import Volume, VolumeError, read_volume, safe_extract_zip, write_image


def _vol(shape=(6, 20, 24), seed=0):
    rng = np.random.default_rng(seed)
    v = rng.integers(-1000, 400, size=shape).astype(np.int16)
    v[:, 0, 0] = -1000
    return v


def test_dicom_dir_identity(tmp_path):
    hu = _vol()
    write_dicom_series(tmp_path / "ct", hu, spacing_zyx=(1.25, 0.7, 0.8))
    v = read_volume(tmp_path / "ct")
    assert v.hu.dtype == np.int16 and np.array_equal(v.hu, hu)
    assert v.spacing_zyx == pytest.approx((1.25, 0.7, 0.8))
    assert v.direction == pytest.approx((1, 0, 0, 0, 1, 0, 0, 0, 1))
    assert v.origin_xyz == pytest.approx((-100.0, -120.0, -50.0))
    assert v.meta["original_orientation"] == "LPS" and v.meta["modality"] == "CT"


def test_no_phi_in_meta(tmp_path):
    write_dicom_series(tmp_path / "ct", _vol())
    v = read_volume(zip_dir(tmp_path / "ct", tmp_path / "ct.zip"))
    text = json.dumps(v.meta, ensure_ascii=False)
    for phi in ("BI_MAT", "PHI-123456", "20200101", "BENH VIEN", "BN_0", "ct.zip", str(tmp_path)):
        assert phi not in text
    assert v.meta["format"] == "dicom_zip"


def test_prone_flipped_to_canonical_keeps_world(tmp_path):
    hu = _vol()
    write_dicom_series(tmp_path / "ct", hu, iop=(-1, 0, 0, 0, -1, 0))
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(tmp_path / "ct")))
    raw = reader.Execute()                                   # đọc thô (chưa ép hướng)
    v = read_volume(tmp_path / "ct")
    assert v.meta["original_orientation"] != "LPS"
    assert v.direction == pytest.approx((1, 0, 0, 0, 1, 0, 0, 0, 1))
    assert np.array_equal(v.hu, hu[:, ::-1, ::-1])           # lật Y, X
    # cùng một voxel vật lý → cùng tọa độ thế giới
    for zyx in [(0, 0, 0), (3, 5, 7), (5, 19, 23)]:
        z, y, x = zyx
        w_raw = raw.TransformIndexToPhysicalPoint((x, y, z))
        w_new = v.index_to_world((z, hu.shape[1] - 1 - y, hu.shape[2] - 1 - x))
        assert np.allclose(w_raw, w_new, atol=1e-4)


def test_reject_oblique(tmp_path):
    a = np.deg2rad(10)
    write_dicom_series(tmp_path / "ct", _vol(), iop=(np.cos(a), np.sin(a), 0, -np.sin(a), np.cos(a), 0))
    with pytest.raises(VolumeError, match="xiên"):
        read_volume(tmp_path / "ct")


def test_small_obliquity_accepted(tmp_path):
    a = np.deg2rad(2)
    write_dicom_series(tmp_path / "ct", _vol(), iop=(np.cos(a), np.sin(a), 0, -np.sin(a), np.cos(a), 0))
    assert read_volume(tmp_path / "ct").shape == (6, 20, 24)


def test_reject_non_axial(tmp_path):
    write_dicom_series(tmp_path / "ct", _vol(), iop=(1, 0, 0, 0, 0, -1))   # coronal
    with pytest.raises(VolumeError, match="axial"):
        read_volume(tmp_path / "ct")


def test_reject_non_ct(tmp_path):
    write_dicom_series(tmp_path / "mr", _vol(), modality="MR")
    with pytest.raises(VolumeError, match="Modality = CT"):
        read_volume(tmp_path / "mr")


def test_reject_irregular_slices(tmp_path):
    write_dicom_series(tmp_path / "ct", _vol(), z_positions=[0, 1.25, 2.5, 5.0, 6.25, 7.5])
    with pytest.raises(VolumeError, match="không đều"):
        read_volume(tmp_path / "ct")


def test_reject_no_air(tmp_path):
    hu = np.full((6, 20, 24), 40, np.int16)
    write_dicom_series(tmp_path / "ct", hu)
    with pytest.raises(VolumeError, match="không giống CT"):
        read_volume(tmp_path / "ct")


def test_picks_largest_ct_series(tmp_path):
    big, small = _vol((8, 20, 24), 1), _vol((4, 20, 24), 2)
    write_dicom_series(tmp_path / "study" / "a", small)
    write_dicom_series(tmp_path / "study" / "b", big)
    v = read_volume(tmp_path / "study")
    assert np.array_equal(v.hu, big) and v.meta["n_series_found"] == 2


def test_zip_slip_rejected(tmp_path):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("../../evil.dcm", b"x")
    with pytest.raises(VolumeError, match="không an toàn"):
        safe_extract_zip(z, tmp_path / "out")


def test_zip_bomb_ratio_rejected(tmp_path):
    z = tmp_path / "bomb.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("a.dcm", b"\0" * (5 * 1024 * 1024))
    with pytest.raises(VolumeError, match="tỷ lệ nén"):
        safe_extract_zip(z, tmp_path / "out")
    with pytest.raises(VolumeError, match="mục"):
        safe_extract_zip(z, tmp_path / "out2", max_entries=0)


def test_nifti_and_mhd_roundtrip(tmp_path):
    hu = _vol()
    write_dicom_series(tmp_path / "ct", hu, iop=(-1, 0, 0, 0, -1, 0))
    v = read_volume(tmp_path / "ct")
    for name in ("ct.nii.gz", "ct.mhd"):
        write_image(v.to_sitk(), tmp_path / name)
        w = read_volume(tmp_path / name)
        assert np.array_equal(w.hu, v.hu), name
        assert w.spacing_zyx == pytest.approx(v.spacing_zyx, abs=1e-5)
        assert w.origin_xyz == pytest.approx(v.origin_xyz, abs=1e-3)
        assert w.direction == pytest.approx(v.direction, abs=1e-5)


def test_nifti_in_ras_is_canonicalized(tmp_path):
    hu = _vol()
    img = sitk.GetImageFromArray(hu)
    img.SetDirection((-1, 0, 0, 0, -1, 0, 0, 0, 1))
    img.SetSpacing((0.7, 0.7, 1.25))
    sitk.WriteImage(img, str(tmp_path / "ras.nii.gz"))
    v = read_volume(tmp_path / "ras.nii.gz")
    assert v.direction == pytest.approx((1, 0, 0, 0, 1, 0, 0, 0, 1))
    assert np.array_equal(v.hu, hu[:, ::-1, ::-1])


def test_unsupported_format(tmp_path):
    p = tmp_path / "a.png"
    p.write_bytes(b"x")
    with pytest.raises(VolumeError, match="không hỗ trợ"):
        read_volume(p)


def test_to_sitk_shape_check():
    v = Volume(hu=np.zeros((3, 4, 5), np.int16), spacing_zyx=(1, 1, 1), origin_xyz=(0, 0, 0),
               direction=(1, 0, 0, 0, 1, 0, 0, 0, 1))
    with pytest.raises(ValueError):
        v.to_sitk(np.zeros((3, 4, 4)))
