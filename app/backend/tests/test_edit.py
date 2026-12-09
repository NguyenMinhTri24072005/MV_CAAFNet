"""caafseg.edit — RLE theo lát, áp bản chỉnh sửa, provenance ai → ai_edited, revision / 409 (SPECS §11.3 `edit`, Phụ lục C)."""
from __future__ import annotations

import numpy as np
import pytest

from caafseg.edit import (EditError, RevisionConflict, SegRecord, ai_vs_edited, apply_patch, apply_slices,
                          mask_to_slices, new_manual_record, rle_decode, rle_encode, slices_to_mask)
from caafseg.measure import measure
from conftest import sphere_volume

SP = (1.25, 0.7, 0.8)


def test_rle_doc_example_and_roundtrip():
    m = np.array([[0, 1, 1], [0, 0, 1]], np.uint8)
    assert rle_encode(m) == [1, 2, 2, 1]
    assert rle_encode(np.ones((2, 2))) == [0, 4]
    assert rle_encode(np.zeros((2, 2))) == [4]
    rng = np.random.default_rng(0)
    for _ in range(50):
        shape = tuple(int(v) for v in rng.integers(1, 40, 2))
        m = (rng.random(shape) < rng.random()).astype(np.uint8)
        counts = rle_encode(m)
        assert sum(counts) == m.size
        assert np.array_equal(rle_decode(counts, shape), m)


@pytest.mark.parametrize("counts", [[1, 2], [1, -1, 6], ["a"], [[1]], [7]])
def test_rle_decode_rejects_bad(counts):
    with pytest.raises(EditError):
        rle_decode(counts, (2, 3))


def test_mask_slices_roundtrip_and_z_checks():
    _, m = sphere_volume(shape=(12, 30, 30), centers=((6, 15, 15),), radii_mm=(3.0,), spacing_zyx=(1, 1, 1))
    sl = mask_to_slices(m)
    assert set(sl) == {z for z in range(12) if m[z].any()}
    assert np.array_equal(slices_to_mask(sl, m.shape), m)
    assert np.array_equal(slices_to_mask({str(k): v for k, v in sl.items()}, m.shape), m)   # khóa JSON là chuỗi
    for bad in ({12: [900]}, {-1: [900]}, {"x": [900]}):
        with pytest.raises(EditError):
            slices_to_mask(bad, m.shape)
    with pytest.raises(EditError):
        apply_slices(m, {0: [899]})                                                          # tổng sai


def test_apply_slices_replace_and_delete():
    m = np.zeros((3, 2, 2), np.uint8)
    m[0] = 1
    out = apply_slices(m, {0: None, 2: [0, 4]})
    assert not out[0].any() and out[2].all() and m[0].all()            # không sửa đầu vào


def test_ai_vs_edited():
    a = np.zeros((2, 4, 4), np.uint8)
    a[0, :2] = 1
    b = a.copy()
    b[0, 0] = 0
    r = ai_vs_edited(a, b)
    assert r["dice_3d"] == pytest.approx(2 * 4 / (8 + 4))
    assert r["volume_change_pct"] == pytest.approx(-50.0)


def _ai_record(m, hu):
    return SegRecord(sid="s001", origin="ai", model="caafseg-x@1.0.0", click_zyx=[20, 48, 48], z_range=[14, 26],
                     measurements={**measure(m, hu, SP), "mean_prob": 0.97}, flags=["touches_patch_border"])


def test_patch_ai_to_ai_edited_keeps_raw_and_recomputes():
    hu, m = sphere_volume(spacing_zyx=SP)
    rec = _ai_record(m, hu)
    zs = sorted(mask_to_slices(m))
    new, mask, raw = apply_patch(rec, m, None, base_revision=1, slices={zs[0]: None, zs[-1]: None}, hu=hu, spacing=SP)
    assert new.origin == "ai_edited" and new.has_ai_raw and new.revision == 2 and new.edited_at
    assert np.array_equal(raw, m) and not mask[zs[0]].any() and not mask[zs[-1]].any()
    assert new.measurements == {k: v for k, v in measure(mask, hu, SP).items()}          # số đo tính lại, bỏ mean_prob
    assert new.ai_vs_edited == ai_vs_edited(m, mask) and new.ai_vs_edited["volume_change_pct"] < 0
    assert new.model == rec.model and new.flags == rec.flags
    assert rec.origin == "ai" and rec.revision == 1                                       # bản cũ không đổi
    # lần sửa thứ hai: giữ ai_raw gốc, revision 3
    new2, mask2, raw2 = apply_patch(new, mask, raw, 2, {zs[1]: None}, hu, SP)
    assert new2.revision == 3 and np.array_equal(raw2, m)
    assert new2.ai_vs_edited == ai_vs_edited(m, mask2)


def test_patch_stale_revision_conflict():
    hu, m = sphere_volume(spacing_zyx=SP)
    rec = _ai_record(m, hu)
    new, mask, raw = apply_patch(rec, m, None, 1, {20: None}, hu, SP)
    with pytest.raises(RevisionConflict) as ei:
        apply_patch(new, mask, raw, 1, {21: None}, hu, SP)
    assert ei.value.current == 2 and ei.value.base == 1


def test_patch_note_and_empty_rejected():
    hu, m = sphere_volume(spacing_zyx=SP)
    rec = _ai_record(m, hu)
    new, *_ = apply_patch(rec, m, None, 1, {}, hu, SP, note="  ghi chú  ")
    assert new.note == "ghi chú" and new.origin == "ai"                  # chỉ đổi ghi chú → vẫn là ai
    assert new.measurements["mean_prob"] == 0.97
    kept, *_ = apply_patch(new, m, None, 2, {}, hu, SP)
    assert kept.note == "ghi chú"
    cleared, *_ = apply_patch(new, m, None, 2, {}, hu, SP, note=None)
    assert cleared.note is None
    with pytest.raises(EditError):
        apply_patch(rec, m, None, 1, {}, hu, SP, note="x" * 501)
    with pytest.raises(EditError):
        apply_patch(rec, m, None, 1, {z: None for z in range(m.shape[0])}, hu, SP)


def test_manual_record_has_no_model():
    hu, m = sphere_volume(spacing_zyx=SP)
    rec, mask = new_manual_record("s002", mask_to_slices(m), m.shape, hu, SP, note="vẽ tay")
    assert rec.origin == "manual" and rec.model is None and rec.source == "app" and rec.revision == 1
    assert np.array_equal(mask, m) and rec.measurements["n_voxels"] == int(m.sum())
    assert rec.z_range == rec.measurements["z_range"]
    with pytest.raises(EditError):
        SegRecord(sid="s003", origin="manual", model="x@1.0.0")
    with pytest.raises(EditError):
        new_manual_record("s004", {}, m.shape, hu, SP)
    with pytest.raises(EditError):
        SegRecord(sid="../x", origin="manual")
