"""Công cụ báo cáo nội bộ 18B.5, 19.2 / 19B.3, 20.2 trên dữ liệu giả lập biết trước đáp án. 0 torch."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tools import report_bcbic as B
from tools import report_detect_ablation as D
from tools import report_rgsn_internal as R


# ---------------------------------------------------------------------------
# 18B.5
# ---------------------------------------------------------------------------
def bcbic_run(root: Path, name: str, ids: list[str], dice) -> None:
    ev = root / "luna16" / name / "eval_test_last"
    ev.mkdir(parents=True)
    dice = np.asarray(dice, float)
    pd.DataFrame({"patch_id": ids, "patient_id": [i.split("_")[0] for i in ids], "dice": dice}).to_csv(ev / "per_patch_metrics.csv", index=False)
    m = {k: {"mean": 100 * dice.mean(), "std": 100 * dice.std(ddof=1)} for k in ("dice", "iou", "sensitivity")}
    (ev / "results.json").write_text(json.dumps({"epoch": 100, "n": len(ids), "metrics": m,
                                                 "summary": {"pred_gt_ratio": 1.0, "dice_lt_50": 0, "n_patients": 2}}))
    (ev.parent / "commit.txt").write_text("abc")


@pytest.fixture
def bcbic(tmp_path):
    ids = [f"{p}_s00_n0{n}_z010_c{c}" for p, n in (("P1", 0), ("P1", 1), ("P2", 0)) for c in range(2)]
    bcbic_run(tmp_path, "caaf_dice_s42__bcbic-rand", ids, [0.9, 0.8, 1.0, 1.0, 0.7, 0.9])
    bcbic_run(tmp_path, "pcam_dice_s42__bcbic-rand", ids, [0.8, 0.8, 0.9, 1.0, 0.7, 0.8])
    bcbic_run(tmp_path, "caaf_dice_s42__bcbic-pat", [*ids[:4], "P9_s00_n00_z001_c0", "P9_s00_n00_z001_c1"], [0.8, 0.6, 0.9, 0.9, 0.5, 0.5])
    bcbic_run(tmp_path, "caaf_dice_s42", [i[:-3] for i in ids[::2]], [0.7, 0.8, 0.6])
    return tmp_path


def test_source_slice():
    assert B.source_slice("LIDC-IDRI-0001_s00_n01_z077_c10") == "LIDC-IDRI-0001_s00_n01_z077"


def test_bcbic_units_and_delta_leak(bcbic):
    data = B.collect(bcbic)
    row = next(r for r in data["rows"] if r["config"] == "caaf_dice")
    u = row["bcbic_rand"]["units"]
    assert [u[k]["n"] for k in B.UNITS] == [6, 3, 2]
    assert u["slice"]["mean"] == pytest.approx(100 * np.mean([0.85, 1.0, 0.8]))
    assert u["patient"]["mean"] == pytest.approx(100 * np.mean([0.925, 0.8]))
    assert row["leak"]["delta"]["patch"] == pytest.approx(100 * (5.3 - 4.2) / 6)
    common = row["leak"]["common_test"]                   # chỉ 4 mẫu có trong cả hai tập test, gom thành 2 lát / 1 bệnh nhân
    assert common["n_patches"] == 4 and common["slice"]["n_units"] == 2 and common["patient"]["n_units"] == 1
    assert common["slice"]["mean_diff"] == pytest.approx(100 * np.mean([0.15, 0.1]))
    aac = data["aac_vs_pcam_bcbic_rand"]["slice"]
    assert [(t["a"], t["b"], t["n_units"]) for t in aac] == [("caaf_dice", "pcam_dice", 3)]
    assert data["summary"]["n_configs"] == {"patient": 1, "slice": 0, "bcbic_pat": 1, "bcbic_rand": 2}


def test_bcbic_cli(bcbic, tmp_path):
    assert {a.dest for a in B.build_parser()._actions} - {"help"} == {"exp_root", "out_dir", "ckpt"}
    out = tmp_path / "rep"
    assert B.main(["--exp-root", str(bcbic), "--out-dir", str(out)]) == 0
    md = (out / "compare_bcbic.md").read_text(encoding="utf-8")
    assert all(f"**W{i}.**" in md for i in range(1, 8)) and "lát gốc" in md
    js = json.loads((out / "stats" / "bcbic_summary.json").read_text(encoding="utf-8"))
    assert set(js["assumptions"]) == {f"W{i}" for i in range(1, 8)} and len(js["rows"]) == 11
    assert B.main(["--exp-root", str(tmp_path / "none"), "--out-dir", str(out)]) == 1


def test_bcbic_reading_follows_the_numbers():
    def s(rand, pat, base=-5.0):
        g = {"bcbic_rand": {"mean": rand}, "bcbic_pat": {"mean": pat}, "patient": {"mean": base}, "slice": None}
        return {"gap_paper": g, "delta_leak": {"patch": {"mean": rand - pat}}}
    assert "vượt mức bài báo" in B.reading(s(8, -2)) and "tiến gần mức bài báo" in B.reading(s(-1, -5))
    assert "nằm ngoài giao thức dữ liệu" in B.reading(s(-6, -7))


# ---------------------------------------------------------------------------
# 19.2 / 19B.3
# ---------------------------------------------------------------------------
@pytest.fixture
def detect(tmp_path):
    """2 scan: A có 1 nốt r = 2 mm, B không có nốt nào. Ứng viên trúng cách tâm 2,5 mm: trúng theo luật dự án, trượt theo luật LUNA16."""
    from src.detect import froc

    for ds, splits in (("luna16", ("val", "test")), ("nsclc", ("test",))):
        d = tmp_path / "data" / ds
        d.mkdir(parents=True)
        pd.DataFrame({"scan_id": ["A"], "patient_id": ["PA"], "z": [50.0], "y": [50.0], "x": [50.0], "r_mm": [2.0]}).to_csv(d / "targets.csv", index=False)
        pd.DataFrame({"scan_id": ["B"], "patient_id": ["PB"], "z": [10.0], "y": [10.0], "x": [10.0], "r_mm": [5.0]}).to_csv(d / "ignored.csv", index=False)
        pd.DataFrame({"scan_id": ["A", "B"], "patient_id": ["PA", "PB"]}).to_csv(d / "scans.csv", index=False)
        (tmp_path / "splits").mkdir(exist_ok=True)
        (tmp_path / "splits" / f"detect_{ds}.json").write_text(json.dumps({s: ["A", "B"] for s in splits}))
        cands = pd.DataFrame([["A", 1, 52.5, 50, 50, 2, 0.9], ["A", 2, 50, 52.9, 50, 2, 0.8], ["B", 1, 10, 10, 10, 3, 0.95]],
                             columns=["scan_id", "rank", "z", "y", "x", "r_mm", "score"])
        for _, run, _ in D.DETECTORS:
            for s in splits:
                ev = tmp_path / "exp" / run / f"eval_det_{ds}_{s}_best"
                ev.mkdir(parents=True)
                cands.to_csv(ev / "candidates.csv", index=False)
                truth = D.load_truth(tmp_path / "data", tmp_path / "splits", ds, s)
                (ev / "results.json").write_text("{}")
                ps, _ = D.load_run(ev.parent, ev.name, truth)
                m = {k: v for k, v in froc.summarize(ps, n_boot=0).items() if not k.startswith("_")}
                (ev / "results.json").write_text(json.dumps({"metrics": m, "params": {"sw_stride": 64}, "epoch": 1}, default=float))
    return tmp_path


def run_detect_report(root: Path) -> int:
    return D.main(["--exp-root", str(root / "exp"), "--data-dir", str(root / "data"), "--splits-dir", str(root / "splits"),
                   "--out-dir", str(root / "out"), "--n-boot", "50"])


def test_detect_ablation_two_rules(detect):
    assert run_detect_report(detect) == 0
    js = json.loads((detect / "out" / "ablation_scpm.json").read_text(encoding="utf-8"))
    r = js["datasets"]["luna16_test"]["runs"]["D0"]["rules"]
    assert r["project"]["n_detected"] == 1 and r["luna16"]["n_detected"] == 0            # d = 2,5 mm > r = 2 mm
    assert r["project"]["n_scans"] == 2 and r["project"]["duplicates_as_fp"] and not r["luna16"]["duplicates_as_fp"]
    md = (detect / "out" / "ablation_scpm.md").read_text(encoding="utf-8")
    assert "xây dựng dựa trên" in md and "tái lập đầy đủ" not in md and "Table 5" in md


def test_detect_ablation_rejects_inconsistent_source(detect):
    p = detect / "exp" / "scpm_official_s42" / "eval_det_nsclc_test_best" / "results.json"
    d = json.loads(p.read_text())
    d["metrics"]["cpm"] += 1e-6
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="lệch results.json"):
        run_detect_report(detect)


def test_paper_tables_have_three_sensitivities():
    assert all(len(v) == 3 and v == tuple(sorted(v)) for _, _, v, _ in D.PAPER_TABLES)
    assert np.mean(D.PAPER_T5["sens"]) == pytest.approx(D.PAPER_T5["cpm"], abs=0.05)


# ---------------------------------------------------------------------------
# 20.2
# ---------------------------------------------------------------------------
def test_rgsn_nodule_scores_pool_slices():
    df = pd.DataFrame({"nodule_id": ["a", "a", "b"], "patient_id": ["P", "P", "Q"], "tp_native": [8, 2, 0], "fp_native": [2, 0, 0], "fn_native": [0, 4, 0]})
    g = R.nodule_scores(df)
    assert g.loc["a", "dice"] == pytest.approx(20 / 26) and g.loc["b", "dice"] == 1.0


def test_rgsn_tests_label_units():
    rng = np.random.default_rng(0)
    pid = pd.Series([f"P{i // 2}" for i in range(20)], index=[f"n{i:02d}" for i in range(20)])

    def ev(shift):
        n = pd.Series(np.clip(0.8 + shift + rng.normal(0, 0.03, 20), 0, 1), index=pid.index)
        return {"_nodule": n, "_patient": n.groupby(pid).mean()}
    runs = {"A1": {f"{s}_click": ev(0) for s in ("val", "test")}}
    runs |= {k: {f"{s}_{m}": ev(d) for s in ("val", "test") for m in ("guided", "click")} for k, d in (("A2", 0.02), ("A3", 0.05))}
    out = R.tests(runs)
    assert len(out) == 2 * 2 * 2 * 3 and {(t["unit_of_analysis"], t["n_units"]) for t in out} == {("nodule", 20), ("patient", 10)}
    assert all(t["holm_family_size"] == 3 for t in out)
