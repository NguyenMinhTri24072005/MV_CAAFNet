"""Gói demo CT + ground truth + AI (`caafseg.eval.demo_package`) trên khối cầu tổng hợp + bundle ONNX thử."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from caafseg.eval.demo_package import build_demo_package, build_parser, pick_cases
from caafseg.package import read_package
from conftest import make_volume, sphere_volume


def test_demo_package_gt_and_ai_roundtrip(tmp_path, bundle):
    hu, gt = sphere_volume()
    vol = make_volume(hu)
    r = build_demo_package(vol, gt, tmp_path / "demo_X.zip", "R01-999", bundle)
    assert r.path.is_file() and r.warnings == [] and r.ai_error is None
    assert r.dice_3d is not None and r.dice_3d > 0.8            # bundle ngưỡng HU tìm lại đúng khối cầu
    pkg = read_package(r.path, tmp_path)
    assert pkg.warnings == []
    assert np.array_equal(pkg.volume.hu, hu)
    gt_seg, ai_seg = pkg.segments
    assert (gt_seg.record.sid, gt_seg.record.origin, gt_seg.record.source) == ("s001", "manual", "external_import")
    assert gt_seg.record.model is None and "R01-999" in gt_seg.record.note
    assert np.array_equal(gt_seg.mask, gt)                       # GT giữ nguyên từng voxel
    assert (ai_seg.record.sid, ai_seg.record.origin) == ("s002", "ai")
    assert ai_seg.record.model == bundle.label and ai_seg.record.click_zyx == [20, 48, 48]
    assert ai_seg.mask.any()
    assert gt_seg.record.measurements["volume_mm3"] == pytest.approx(r.gt_volume_mm3)


def test_demo_package_without_ai(tmp_path):
    hu, gt = sphere_volume()
    r = build_demo_package(make_volume(hu), gt, tmp_path / "demo_gt.zip", "R01-999", bundle=None)
    pkg = read_package(r.path, tmp_path)
    assert [s.record.sid for s in pkg.segments] == ["s001"] and r.dice_3d is None
    assert np.array_equal(pkg.segments[0].mask, gt)


def test_demo_package_rejects_mismatched_gt(tmp_path):
    hu, gt = sphere_volume()
    with pytest.raises(ValueError, match="khác lưới"):
        build_demo_package(make_volume(hu), gt[:-1], tmp_path / "x.zip", "R01-999")


def test_pick_cases():
    sel = pd.DataFrame({"patient_id": ["A", "B", "C", "D", "E"], "diameter_2d_mm": [30.0, 10.0, 20.0, 5.0, 25.0]})
    assert list(pick_cases(sel, None, 3)["patient_id"]) == ["D", "C", "A"]      # nhỏ nhất, giữa, lớn nhất
    assert list(pick_cases(sel, None, 99)["patient_id"]) == ["D", "B", "C", "E", "A"]
    assert list(pick_cases(sel, ["E", "B"], 3)["patient_id"]) == ["E", "B"]       # giữ thứ tự người dùng
    with pytest.raises(SystemExit, match="Z"):
        pick_cases(sel, ["Z"], 3)


def test_parser_defaults_outside_git():
    a = build_parser().parse_args(["--raw-dir", "x"])
    assert a.out_dir.replace("\\", "/").endswith("data/demo_packages") and a.n == 3 and not a.no_ai
