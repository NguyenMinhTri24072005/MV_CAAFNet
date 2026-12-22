"""`src.rgsn.eval_internal_click` (SPECS §20.6): cắt khối không đổi kết quả, chọn δ chỉ từ val, resume theo scan."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from conftest import REPO_ROOT, sphere_volume
from test_tracked_propagation import add_vessel

from caafseg.eval.click_eval import compare_masks
from caafseg.io import Volume
from caafseg.segment import segment
from src.rgsn import eval_internal_click as E
from src.rgsn import preprocess_25d as P

SPACING = (1.0, 0.7, 0.7)


def make_scan(vessel=True, shape=(70, 260, 260), center=(35, 60, 190), r=6.0):
    hu, gt = sphere_volume(shape=shape, centers=(center,), radii_mm=(r,))
    if vessel:
        hu = add_vessel(hu, y=center[1], x=center[2] + 24)
    zs = np.nonzero(gt.any(axis=(1, 2)))[0]
    votes = gt[zs[0]:zs[-1] + 1] * 4
    return P.Scan(hu, SPACING, [P.Nodule(0, "Nodule 1", 4, int(zs[0]), votes, 2 * r, 2 * r, 2 * r)]), gt


def test_cropped_eval_equals_full_volume(bundle):
    scan, gt = make_scan()
    vol = Volume(scan.hu, SPACING, (0.0, 0.0, 0.0), (1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0), {})
    rows = E.run_nodule(E.CachedModel(bundle), scan, scan.nodules[0], "x_s00_n00", E.variants_for([0.5, 1.0]), 2024, 2)
    assert len(rows) == 1 + 2 + 2 * 2
    for r in rows:
        v = E.Variant(r["variant"], r["mode"], r["delta"])
        res = segment(vol, (r["click_z"], r["click_y"], r["click_x"]), bundle, E.options_for(v, r["radius_mm"]))
        full = compare_masks(res.mask, gt, SPACING)
        assert {k: r[k] for k in full} == pytest.approx(full, nan_ok=True)
        assert r["hit_ceiling"] == ("max_half_extent_reached" in res.flags)
    assert rows[0]["hit_ceiling"] == 1 and all(r["hit_ceiling"] == 0 and r["dice_3d"] == 1 for r in rows[1:])


def test_radius_draws_are_per_nodule_and_reproducible(bundle):
    scan, _ = make_scan(vessel=False)
    vs = E.variants_for([0.5])
    run = lambda nid: [r["radius_mm"] for r in E.run_nodule(E.CachedModel(bundle), scan, scan.nodules[0], nid, vs, 2024, 3)  # noqa: E731
                       if r["mode"] == "radius"]
    assert run("a") == run("a") != run("b") and len(set(run("a"))) == 3


def test_failure_counts_as_zero_dice(bundle):
    scan, _ = make_scan(vessel=False)
    scan.hu[:] = -800                                       # mô hình không thấy nốt
    rows = E.run_nodule(E.CachedModel(bundle), scan, scan.nodules[0], "a", E.variants_for([0.5]), 2024, 1)
    assert all(r["failure"] == 1 and r["dice_3d"] == 0 and "không thấy nốt" in r["error"] for r in rows)


def fake_rows(dice: dict[str, float], patients=("p1", "p2", "p3"), dataset="luna16", split="val"):
    out = []
    for key, d in dice.items():
        name, mode, delta = (key.split("|") + ["none", None])[:3] if "|" in key else (key, "none", None)
        for i, p in enumerate(patients):
            out.append({**{m: 0.1 for m in E.METRICS}, "dataset": dataset, "split": split, "patient_id": p,
                        "nodule_id": f"{p}_s00_n00", "variant": name, "mode": mode,
                        "delta": None if delta is None else float(delta), "repeat": 0, "dice_3d": d + 0.01 * i})
    return out


def test_patient_aggregation_order():
    """Lần rút → nốt → bệnh nhân: nốt có nhiều lần rút không nặng hơn, bệnh nhân nhiều nốt không nặng hơn."""
    def row(p, n, d):
        return {**{m: 0.0 for m in E.METRICS}, "patient_id": p, "nodule_id": n, "dice_3d": d}
    rows = [row("a", "a1", 0.2), row("a", "a1", 0.4), row("a", "a2", 0.9), row("b", "b1", 0.5)]
    assert E.patient_table(rows)["dice_3d"].to_dict() == pytest.approx({"a": 0.6, "b": 0.5})


def test_select_delta_uses_both_modes_and_prefers_smaller_on_tie():
    base = {"A0": 0.7, "A0+stop|click|0.5": 0.80, "A0+stop|click|0.75": 0.78, "A0+stop|click|1": 0.70,
            "A0+stop|radius|0.5": 0.74, "A0+stop|radius|0.75": 0.78, "A0+stop|radius|1": 0.79}
    assert E.select_delta(fake_rows(base))[0] == 0.75
    tie = {k: 0.8 for k in base}
    assert E.select_delta(fake_rows(tie))[0] == 0.5


def test_test_splits_only_see_locked_delta(monkeypatch, tmp_path):
    """Hai tập test chỉ chạy `A0` và `A0+stop` với δ đã khóa từ val; bệnh nhân của mô hình được tách bảng riêng."""
    class FakeBundle:
        meta, id, label, digest, threshold = {"train_dataset": "luna16"}, "x-luna16-y", "x@1.0.0", "d" * 64, 0.5

    calls = []

    def fake_run(bundle, ds, split, variants, st):
        keys = [v.key for v in variants]
        calls.append((ds, split, keys))
        dice = {k: 0.9 if k.endswith("|0.75") else 0.8 for k in keys}
        pats = ("LIDC-IDRI-0001", "LIDC-IDRI-0002", "LIDC-IDRI-0003")
        return fake_rows(dice, pats, ds, split), {"n_scans": 3, "errors": [], "excluded_r_gt_4": []}

    monkeypatch.setattr(E, "run_split", fake_run)
    (tmp_path / "luna16.json").write_text(json.dumps({
        "mode": "patient", "train": ["LIDC-IDRI-0001_s00_n00_z001"], "val": [], "test": []}), "utf-8")
    st = E.Settings({}, Path("i"), tmp_path, tmp_path / "c")
    out = E.run_eval(FakeBundle(), st, tmp_path / "rep", n_boot=50)
    assert out["locked_delta"] == 0.75 and [c[:2] for c in calls] == [("luna16", "val"), ("luna16", "test"), ("lidc", "test")]
    for _, _, keys in calls[1:]:
        assert keys == ["A0", "A0+stop|click|0.75", "A0+stop|radius|0.75"]
    assert out["splits"]["lidc_test"]["n_patients_in_model_train_val"] == 1
    assert out["splits"]["lidc_test_unseen"]["summary"]["A0"]["n_patients"] == 2
    md = (tmp_path / "rep" / f"{E.STEM}.md").read_text("utf-8")
    assert "δ = 0.75" in md and "chạy thử" not in md

    monkeypatch.setattr(E, "run_split", lambda *a: ([], {"n_scans": 1, "errors": [{"e": 1}], "excluded_r_gt_4": []}))
    with pytest.raises(RuntimeError, match="chưa được khóa δ"):
        E.run_eval(FakeBundle(), st, tmp_path / "rep2")


def test_run_split_resumes_and_skips_merged_clusters(bundle, monkeypatch, tmp_path):
    scan, _ = make_scan(vessel=False)
    (tmp_path / "luna16.json").write_text(json.dumps({"mode": "patient", "train": [], "test": [], "val": [
        "P1_s00_n00_z035", "P2_s00_n00_z035"]}), "utf-8")
    reads = []
    seg = [{"seg_rel_path": f"r{i}", "nodule_key": "Nodule 1", "nodule_num": 1} for i in range(5)]
    jobs = [{"series_uid": "1", "patient_id": "P1", "scan_idx": 0, "split": "val", "wanted": {0: {35}}, "seg_rows": seg[:4]},
            {"series_uid": "2", "patient_id": "P2", "scan_idx": 0, "split": "val", "wanted": {0: {35}}, "seg_rows": seg}]
    monkeypatch.setattr(P, "build_jobs", lambda *a, **k: [dict(j) for j in jobs])
    monkeypatch.setattr(P, "read_scan", lambda job: reads.append(job["patient_id"]) or scan)
    monkeypatch.setattr(P, "check_against_split", lambda job, scan: None)
    st = E.Settings({"luna16": Path("a"), "lidc": Path("b")}, Path("i"), tmp_path, tmp_path / "cache", radius_repeats=2)
    first, info = E.run_split(bundle, "luna16", "val", E.variants_for([0.5]), st)
    assert reads == ["P1"] and [e["nodule_id"] for e in info["excluded_r_gt_4"]] == ["P2_s00_n00"]     # R = 5 không mở CT
    again, _ = E.run_split(bundle, "luna16", "val", E.variants_for([0.5]), st)
    assert reads == ["P1"] and again == json.loads(json.dumps(first))
    E.run_split(bundle, "luna16", "val", E.variants_for([0.75]), st)                                   # đổi biến thể → chạy lại
    assert reads == ["P1", "P1"]


def test_script_never_mentions_external_data_paths():
    flags = {a for act in E.build_parser()._actions for a in act.option_strings}
    assert not [f for f in flags if "nsclc" in f]
    assert (E.VAL, *E.TESTS) == (("luna16", "val"), ("luna16", "test"), ("lidc", "test"))
    assert (REPO_ROOT / "src" / "rgsn" / "eval_internal_click.py").is_file()
