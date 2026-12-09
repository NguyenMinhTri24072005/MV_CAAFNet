"""Golden §11.4 (1): patch do `caafseg` sinh từ ảnh gốc trùng TỪNG BIT với `image` trong `.h5` huấn luyện / kiểm định.

5 ca NSCLC (DICOM gốc) + 5 ca LUNA16 (`.mhd` gốc), tâm = trọng tâm 3D của mặt nạ thật. Bỏ qua nếu thiếu dữ liệu Local.
"""
from __future__ import annotations

import numpy as np
import pytest
from golden_cases import N_CASES, luna16_cases, nsclc_cases

from caafseg.io import read_volume
from caafseg.preprocess import Preprocessing, make_model_input

CASES = {"nsclc": nsclc_cases, "luna16": luna16_cases}


@pytest.mark.parametrize("dataset", sorted(CASES))
def test_patches_bit_identical(dataset):
    cases = CASES[dataset]()
    if not cases:
        pytest.skip(f"thiếu dữ liệu {dataset} ở Local (data/processed + ảnh gốc)")
    assert len(cases) == N_CASES, f"chỉ tìm được {len(cases)} ca {dataset}"
    prep = Preprocessing()
    for c in cases:
        vol = read_volume(c["path"])
        assert vol.meta["original_orientation"] == "LPS"
        x = make_model_input(vol.hu, c["zs"], c["cy"], c["cx"], prep)
        assert x.dtype == c["image"].dtype and x.shape == c["image"].shape, c["case"]
        assert np.array_equal(x, c["image"]), f"{c['case']}: max|Δ| = {np.abs(x - c['image']).max()}"
