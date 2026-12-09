"""`caafseg.measure` trên hình tổng hợp có số đo biết trước (spacing đẳng hướng và không đẳng hướng)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from conftest import sphere_volume

from caafseg._ctutils import compute_nodule_diameters
from caafseg.measure import MEASURE_VERSION, feret_axes, measure


def test_empty_mask():
    m = measure(np.zeros((4, 8, 8), np.uint8), np.zeros((4, 8, 8), np.int16), (1, 1, 1))
    assert m["n_slices"] == 0 and m["volume_mm3"] == 0.0 and m["z_range"] is None and m["n_components"] == 0
    assert m["measure_version"] == MEASURE_VERSION


@pytest.mark.parametrize("spacing", [(1.0, 1.0, 1.0), (1.25, 0.7, 0.7)])
def test_sphere_matches_ct_utils(spacing):
    hu, gt = sphere_volume(spacing_zyx=spacing, radii_mm=(6.0,))
    m = measure(gt, hu, spacing)
    d3, d2 = compute_nodule_diameters(gt, spacing)
    assert m["diam_3d_mm"] == pytest.approx(d3) and m["diam_2d_max_mm"] == pytest.approx(d2)
    assert m["volume_mm3"] == pytest.approx(gt.sum() * np.prod(spacing))
    assert m["volume_mm3"] == pytest.approx(4 / 3 * math.pi * 6 ** 3, rel=0.12)
    assert 11.0 < m["long_axis_mm"] < 14.0 and 10.0 < m["short_axis_mm"] <= m["long_axis_mm"]
    assert m["hu_mean"] == 0.0 and m["hu_std"] == 0.0 and m["hu_median"] == 0.0
    assert m["n_components"] == 1 and m["touches_image_border"] is False
    assert m["n_slices"] == m["z_range"][1] - m["z_range"][0] + 1


def test_feret_rectangle_anisotropic():
    m = np.zeros((20, 20), bool)
    m[5:7, 3:13] = True                    # 2 × 10 px
    la, sa = feret_axes(m, (1.0, 1.0))
    assert la == pytest.approx(math.hypot(10, 2)) and sa == pytest.approx(2 * 2 * 10 / math.hypot(10, 2), rel=1e-6)  # bề rộng ⟂ đường chéo = 2ab/d
    la2, _ = feret_axes(m, (2.0, 0.5))     # 4 mm × 5 mm
    assert la2 == pytest.approx(math.hypot(5, 4))


def test_feret_single_pixel_is_diagonal():
    m = np.zeros((5, 5), bool)
    m[2, 2] = True
    la, sa = feret_axes(m, (0.6, 0.8))
    assert la == pytest.approx(1.0) and sa == pytest.approx(2 * 0.6 * 0.8 / 1.0)


def test_ellipse_axes():
    yy, xx = np.mgrid[:80, :80]
    m = (((yy - 40) / 8.0) ** 2 + ((xx - 40) / 20.0) ** 2) <= 1
    la, sa = feret_axes(m, (1.0, 1.0))
    assert la == pytest.approx(41, abs=1.5) and sa == pytest.approx(17, abs=1.5)


def test_hu_stats_components_and_border():
    mask = np.zeros((3, 10, 10), np.uint8)
    mask[1, 0:2, 0:2] = 1                  # chạm biên ảnh
    mask[1, 6:8, 6:8] = 1
    hu = np.arange(300, dtype=np.int16).reshape(3, 10, 10)
    m = measure(mask, hu, (2.0, 0.5, 0.5))
    vals = hu[mask > 0].astype(float)
    assert m["n_components"] == 2 and m["touches_image_border"] is True
    assert m["hu_mean"] == pytest.approx(vals.mean()) and m["hu_max"] == vals.max() and m["hu_median"] == np.median(vals)
    assert m["max_area_z"] == 1 and m["z_range"] == [1, 1]


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        measure(np.zeros((2, 4, 4)), np.zeros((2, 4, 5)), (1, 1, 1))
