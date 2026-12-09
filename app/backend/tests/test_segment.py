"""`caafseg.segment` trên khối cầu tổng hợp + mô hình ONNX "ngưỡng cường độ" (kết quả biết trước)."""
from __future__ import annotations

import numpy as np
import pytest
from conftest import make_volume, sphere_volume

from caafseg.measure import measure
from caafseg.preprocess import Preprocessing
from caafseg.segment import SegmentError, SegmentOptions, keep_component, segment


def test_click_center_recovers_sphere(bundle):
    hu, gt = sphere_volume()
    vol = make_volume(hu)
    res = segment(vol, (20, 48, 48), bundle)
    assert np.array_equal(res.mask, gt)
    assert res.z_range == [int(np.nonzero(gt.any((1, 2)))[0][0]), int(np.nonzero(gt.any((1, 2)))[0][-1])]
    assert res.flags == []
    assert res.model == "caafseg-test-threshold@0.0.1"
    assert res.measurements["mean_prob"] > 0.99
    assert res.measurements["volume_mm3"] == pytest.approx(gt.sum() * 1.0 * 0.7 * 0.7)
    assert set(res.to_dict()) >= {"model", "click_zyx", "z_range", "measurements", "flags"}


def test_click_on_empty_raises(bundle):
    hu, _ = sphere_volume()
    with pytest.raises(SegmentError, match="không thấy nốt"):
        segment(make_volume(hu), (20, 48, 5), bundle)   # patch 64 px quanh x = 5 không chạm khối cầu (bán kính ~9 px)


def test_click_outside_volume_raises(bundle):
    hu, _ = sphere_volume()
    with pytest.raises(SegmentError, match="ngoài khối"):
        segment(make_volume(hu), (50, 48, 48), bundle)


def test_offcenter_click_recentered_and_same_mask(bundle):
    hu, gt = sphere_volume()
    vol = make_volume(hu)
    res = segment(vol, (20, 53, 44), bundle)            # click lệch nhưng vẫn trong nốt
    assert np.array_equal(res.mask, gt)
    assert res.center_yx == (48, 48)                    # định tâm lại về trọng tâm


def test_propagation_stops_at_empty_and_batch_independent(bundle, monkeypatch):
    hu, gt = sphere_volume()
    vol = make_volume(hu)
    seq = segment(vol, (20, 48, 48), (bundle.model.predict, bundle.prep, 0.5))
    nz = np.nonzero(gt.any((1, 2)))[0]
    # dừng sau đúng 1 lát rỗng mỗi phía: dự đoán = dải nốt ± 1 lát
    for b in (1, 3, 8, 64):
        pr = _CountingPredict(bundle.model.predict, b)
        res = segment(vol, (20, 48, 48), (pr, bundle.prep, 0.5))
        assert np.array_equal(res.mask, seq.mask)
        assert np.array_equal(res.prob_patches, seq.prob_patches)
    assert res.zs == list(range(nz[0], nz[-1] + 1))


class _CountingPredict:
    """Bọc predict, ép lô tối đa `b` patch để kiểm tra kết quả không phụ thuộc cỡ lô."""

    def __init__(self, fn, b):
        self.fn, self.b, self.calls = fn, b, 0

    def __call__(self, x):
        out = []
        for i in range(0, len(x), self.b):
            self.calls += 1
            out.append(self.fn(x[i:i + self.b])[0])
        return np.concatenate(out), None


def test_user_z_range(bundle):
    hu, gt = sphere_volume()
    res = segment(make_volume(hu), (20, 48, 48), bundle, SegmentOptions(z_range=(18, 22)))
    assert res.zs == list(range(18, 23))
    assert np.array_equal(res.mask[18:23], gt[18:23]) and not res.mask[:18].any() and not res.mask[23:].any()
    with pytest.raises(SegmentError, match="z_range"):
        segment(make_volume(hu), (20, 48, 48), bundle, SegmentOptions(z_range=(21, 25)))


def test_max_half_extent_flag(bundle):
    hu, gt = sphere_volume(radii_mm=(12.0,), shape=(40, 96, 96), spacing_zyx=(1.0, 0.5, 0.5))
    res = segment(make_volume(hu, (1.0, 0.5, 0.5)), (20, 48, 48), bundle, SegmentOptions(max_half_extent_mm=5.0))
    assert "max_half_extent_reached" in res.flags
    assert res.zs == list(range(15, 26))
    res2 = segment(make_volume(hu, (1.0, 0.5, 0.5)), (20, 48, 48), bundle)
    assert "max_half_extent_reached" not in res2.flags and np.array_equal(res2.mask, gt)


def test_touches_patch_border_flag(bundle):
    # bán kính 25 mm ở 0,7 mm/px ≈ 36 px > nửa patch (32 px) → mặt nạ chạm biên patch, đường kính > 30 mm
    hu, _ = sphere_volume(shape=(60, 128, 128), centers=((30, 64, 64),), radii_mm=(25.0,))
    res = segment(make_volume(hu), (30, 64, 64), bundle)
    assert "touches_patch_border" in res.flags
    assert "out_of_domain:diameter" in res.flags


def test_domain_flags_spacing_and_thickness(bundle):
    hu, _ = sphere_volume(spacing_zyx=(3.0, 1.2, 1.2), radii_mm=(8.0,))
    res = segment(make_volume(hu, (3.0, 1.2, 1.2)), (20, 48, 48), bundle)
    assert "out_of_domain:spacing" in res.flags and "out_of_domain:slice_thickness" in res.flags


def test_keeps_component_of_click(bundle):
    hu, _ = sphere_volume(centers=((20, 48, 40), (20, 48, 62)), radii_mm=(4.0, 4.0))
    vol = make_volume(hu)
    _, left = sphere_volume(centers=((20, 48, 40),), radii_mm=(4.0,))
    res = segment(vol, (20, 48, 40), bundle, SegmentOptions(recenter_iters=0))
    assert np.array_equal(res.mask, left)
    assert res.measurements["n_components"] == 1


def test_keep_component_nearest_when_click_outside():
    m = np.zeros((5, 20, 20), np.uint8)
    m[2, 2:4, 2:4] = 1
    m[2, 15:17, 15:17] = 1
    out = keep_component(m, (2, 12, 12), (1.0, 1.0, 1.0))
    assert out[2, 15, 15] == 1 and out[2, 2, 2] == 0


def test_measurements_match_measure(bundle):
    hu, gt = sphere_volume()
    vol = make_volume(hu)
    res = segment(vol, (20, 48, 48), bundle)
    ref = measure(gt, hu, vol.spacing_zyx)
    for k, v in ref.items():
        assert res.measurements[k] == (pytest.approx(v, nan_ok=True) if isinstance(v, float) else v), k


def test_tuple_model_and_threshold_override(bundle):
    hu, _ = sphere_volume()
    prep = Preprocessing()
    res = segment(make_volume(hu), (20, 48, 48), (bundle.model.predict, prep, 0.5), SegmentOptions(threshold=0.9))
    assert res.info["threshold"] == 0.9
    assert res.model is None
