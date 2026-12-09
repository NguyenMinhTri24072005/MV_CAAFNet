"""Golden §11.4 (3): cùng một ca NSCLC ở 3 định dạng (DICOM zip, NIfTI, MHD chuyển từ DICOM) → cùng mảng HU & hướng."""
from __future__ import annotations

import zipfile

import numpy as np
import pytest
import SimpleITK as sitk
from golden_cases import nsclc_cases

from caafseg.io import read_volume


def test_three_formats_same_volume(tmp_path):
    cases = nsclc_cases(1)
    if not cases:
        pytest.skip("thiếu dữ liệu NSCLC ở Local")
    ct_dir = cases[0]["path"]
    zpath = tmp_path / "ca.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as zf:   # không nén để test nhanh
        for p in sorted(ct_dir.glob("*.dcm")):
            zf.write(p, f"series/{p.name}")
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(ct_dir)))
    img = reader.Execute()                       # chuyển thẳng từ DICOM bằng SimpleITK (không qua caafseg)
    sitk.WriteImage(img, str(tmp_path / "ca.nii.gz"), useCompression=True)
    sitk.WriteImage(img, str(tmp_path / "ca.mhd"))
    vols = {name: read_volume(tmp_path / name) for name in ("ca.zip", "ca.nii.gz", "ca.mhd")}
    ref = vols["ca.zip"]
    assert ref.meta["format"] == "dicom_zip" and ref.meta["modality"] == "CT"
    assert np.array_equal(ref.hu, read_volume(ct_dir).hu)   # thư mục DICOM gốc
    for name, v in vols.items():
        assert v.shape == ref.shape and np.array_equal(v.hu, ref.hu), name
        assert v.direction == pytest.approx(ref.direction, abs=1e-5), name
        assert v.spacing_zyx == pytest.approx(ref.spacing_zyx, abs=1e-4), name
        assert v.origin_xyz == pytest.approx(ref.origin_xyz, abs=1e-3), name
        assert v.meta["original_orientation"] == ref.meta["original_orientation"], name
