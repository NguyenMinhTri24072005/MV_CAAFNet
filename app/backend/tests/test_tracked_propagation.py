"""Kiểm soát lan truyền dọc trục z (SPECS §20.5): tương thích ngược, chặn mạch máu, không cắt cụt nốt thuôn dọc."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from conftest import make_volume, sphere_volume

from caafseg.segment import SegmentError, SegmentOptions, segment

SPACING = (1.0, 0.7, 0.7)
TRACK = SegmentOptions(tracked_propagation=True)


def ellipsoid_volume(half_mm=(14.0, 4.0, 4.0), shape=(60, 96, 96), center=(30, 48, 48), drift_mm_per_slice=0.0):
    """Nốt thuôn dọc trục z; `drift` làm trục nốt nghiêng dần theo x."""
    zz, yy, xx = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    dz = (zz - center[0]) * SPACING[0]
    dx = (xx - center[2]) * SPACING[2] - (zz - center[0]) * drift_mm_per_slice
    d = (dz / half_mm[0]) ** 2 + ((yy - center[1]) * SPACING[1] / half_mm[1]) ** 2 + (dx / half_mm[2]) ** 2
    gt = (d <= 1.0).astype(np.uint8)
    hu = np.where(gt > 0, 0, -800).astype(np.int16)
    hu[0, :2, :2] = -1000
    return hu, gt


def add_vessel(hu: np.ndarray, y=48, x=72, half_px=2) -> np.ndarray:
    """Mạch máu thẳng đứng suốt khối, nằm trong khung 64×64 nhưng tách khỏi nốt."""
    out = hu.copy()
    out[:, y - half_px:y + half_px + 1, x - half_px:x + half_px + 1] = 0
    return out


def z_span(mask):
    zs = np.nonzero(mask.any(axis=(1, 2)))[0]
    return int(zs[0]), int(zs[-1])


# --- tương thích ngược ------------------------------------------------------
@pytest.mark.parametrize("click", [(20, 48, 48), (20, 53, 44)])
def test_default_options_are_bit_exact_with_v1(bundle, click):
    """Không khai báo gì (bundle v1.0.0) = tắt hẳn: giống lời gọi cũ, kể cả khi truyền thêm `radius_mm`."""
    hu, _ = sphere_volume()
    vol = make_volume(add_vessel(hu))
    ref = segment(vol, click, bundle)
    off = SegmentOptions(tracked_propagation=False, adaptive_extent=False)
    for opts in (SegmentOptions(), SegmentOptions(radius_mm=6.0), off, replace(off, radius_mm=2.0, centroid_jump_factor=0.1)):
        res = segment(vol, click, bundle, opts)
        assert np.array_equal(res.mask, ref.mask) and np.array_equal(res.prob_patches, ref.prob_patches)
        assert (res.zs, res.flags, res.center_yx, res.info, res.n_patches) == (
            ref.zs, ref.flags, ref.center_yx, ref.info, ref.n_patches)
    assert set(ref.info) == {"threshold", "stop_after_empty", "max_half_extent_mm", "recenter_iters", "user_z_range"}


@pytest.mark.parametrize("nested", [False, True])
def test_bundle_can_enable_and_options_override(bundle, nested):
    hu, _ = sphere_volume(shape=(60, 96, 96), centers=((30, 48, 48),))
    vol = make_volume(add_vessel(hu))
    flags = {"tracked_propagation": True, "adaptive_extent": True}
    post = bundle.meta["postprocessing"]
    try:
        bundle.meta["postprocessing"] = {**post, "propagation": flags} if nested else {**post, **flags}
        on = segment(vol, (30, 48, 48), bundle, SegmentOptions(radius_mm=6.0))
        assert on.info["propagation"]["tracked"] and on.info["max_half_extent_mm"] == 16.0
        assert "max_half_extent_reached" not in on.flags
        off = segment(vol, (30, 48, 48), bundle, SegmentOptions(tracked_propagation=False, adaptive_extent=False))
        assert "propagation" not in off.info and "max_half_extent_reached" in off.flags
    finally:
        bundle.meta["postprocessing"] = post


# --- chặn lan quá đà --------------------------------------------------------
@pytest.mark.parametrize("radius", [None, 6.0])
def test_tracking_stops_runaway_vessel_at_patch_edge(bundle, radius):
    hu, gt = sphere_volume(shape=(60, 96, 96), centers=((30, 48, 48),))
    vol = make_volume(add_vessel(hu))
    old = segment(vol, (30, 48, 48), bundle)
    assert "max_half_extent_reached" in old.flags and len(old.zs) == 41      # mạch máu giữ vòng lặp chạy tới trần 20 mm
    new = segment(vol, (30, 48, 48), bundle, replace(TRACK, radius_mm=radius))
    assert "max_half_extent_reached" not in new.flags
    assert (new.zs[0], new.zs[-1]) == z_span(gt)
    assert np.array_equal(new.mask, gt)


def test_tracking_rejects_vessel_that_touches_nodule(bundle):
    """Mạch máu dính vào nốt rồi chạy tiếp: thành phần kế chồng lấp nhưng trọng tâm nhảy xa nên bị loại."""
    hu, gt = sphere_volume(shape=(60, 96, 96), centers=((30, 48, 48),))
    top = z_span(gt)[1]
    hu[top + 1:, 46:51, 48:80] = 0             # tấm mỏng bắt đầu ngay trên đỉnh nốt, trọng tâm lệch ~11 mm
    vol = make_volume(hu)
    assert segment(vol, (30, 48, 48), bundle).z_range[1] > top + 10
    assert np.array_equal(segment(vol, (30, 48, 48), bundle, TRACK).mask, gt)


# --- không cắt cụt nốt thật --------------------------------------------------
@pytest.mark.parametrize("drift", [0.0, 0.5])
@pytest.mark.parametrize("radius", [None, 5.5])
def test_elongated_nodule_is_not_truncated(bundle, drift, radius):
    hu, gt = ellipsoid_volume(drift_mm_per_slice=drift)
    opts = SegmentOptions(tracked_propagation=True, adaptive_extent=True, radius_mm=radius)
    res = segment(make_volume(hu), (30, 48, 48), bundle, opts)
    assert np.array_equal(res.mask, gt) and "max_half_extent_reached" not in res.flags


def test_adaptive_extent_formula_and_fallback(bundle):
    hu, _ = ellipsoid_volume(half_mm=(25.0, 5.0, 5.0))
    vol = make_volume(hu)
    on = SegmentOptions(adaptive_extent=True)
    with_r = segment(vol, (30, 48, 48), bundle, replace(on, radius_mm=3.0))
    assert with_r.zs == list(range(20, 41)) and "max_half_extent_reached" in with_r.flags     # 2·3 + 4 = 10 mm
    no_r = segment(vol, (30, 48, 48), bundle, on)
    assert no_r.zs == list(range(10, 51)) and no_r.info["max_half_extent_mm"] == 20.0


def test_jump_factor_controls_allowed_shift(bundle):
    """Nốt lệch hẳn 3 mm giữa hai lát (vẫn chồng lấp): δ nhỏ thì dừng, δ lớn thì đi tiếp."""
    hu = np.full((40, 96, 96), -800, np.int16)
    hu[0, :2, :2] = -1000
    yy, xx = np.meshgrid(np.arange(96), np.arange(96), indexing="ij")
    disk = lambda cx: ((yy - 48) ** 2 + (xx - cx) ** 2) * 0.49 <= 25.0       # noqa: E731 — đĩa bán kính 5 mm
    hu[18:21, disk(48)] = 0
    hu[21:24, disk(52)] = 0                                                  # lệch 4 px = 2,8 mm
    vol = make_volume(hu)
    for factor, last in ((0.5, 20), (0.75, 23)):
        res = segment(vol, (19, 48, 48), bundle, replace(TRACK, radius_mm=5.0, centroid_jump_factor=factor))
        assert res.z_range == [18, last]


def test_seed_component_is_the_clicked_one(bundle):
    hu, _ = sphere_volume(centers=((20, 48, 38), (20, 48, 62)), radii_mm=(4.0, 5.0))
    _, left = sphere_volume(centers=((20, 48, 38),), radii_mm=(4.0,))
    for click in ((20, 48, 38), (20, 48, 47)):                               # trong nốt trái, và ở khe nhưng gần nốt trái
        assert np.array_equal(segment(make_volume(hu), click, bundle, TRACK).mask, left)


def test_stop_after_empty_two_bridges_one_gap(bundle):
    hu, gt = sphere_volume()
    hu[23] = -800                                                             # một lát mất tín hiệu giữa nốt
    vol = make_volume(hu)
    one = segment(vol, (20, 48, 48), bundle, TRACK)
    two = segment(vol, (20, 48, 48), bundle, replace(TRACK, stop_after_empty=2, keep_largest_near_click=False))
    assert one.zs[-1] == 22 and two.zs[-1] == z_span(gt)[1] and 23 not in two.zs


def test_result_does_not_depend_on_batch_size(bundle):
    from test_segment import _CountingPredict

    hu, _ = ellipsoid_volume(drift_mm_per_slice=0.4)
    vol = make_volume(add_vessel(hu, x=74))
    ref = segment(vol, (30, 50, 46), bundle, TRACK)
    for b in (1, 3, 8):
        res = segment(vol, (30, 50, 46), (_CountingPredict(bundle.model.predict, b), bundle.prep, 0.5), TRACK)
        assert np.array_equal(res.mask, ref.mask) and res.zs == ref.zs


@pytest.mark.parametrize("bad", [dict(radius_mm=0.0), dict(radius_mm=float("nan")),
                                 dict(tracked_propagation=True, centroid_jump_factor=0.0)])
def test_invalid_options_raise(bundle, bad):
    hu, _ = sphere_volume()
    with pytest.raises(SegmentError):
        segment(make_volume(hu), (20, 48, 48), bundle, SegmentOptions(**bad))
