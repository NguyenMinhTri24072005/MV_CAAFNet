"""Đánh giá ghép nối `Detector → CAAF-ResUNet` (SPECS §17.1–17.3, `caafseg.eval.e2e_eval`) — 0 torch, chạy < 30 s CPU.

- Hàm thuần chọn điểm khởi tạo (`Auto Top-1`, `Assisted Top-K`), biên `d ≤ max(r_gt, 3 mm)`, Miss = Dice 0.
- Bootstrap theo BN tất định (`seed 2024`) và tái tính từ CSV / JSON đầu ra sai số `< 1e-12`.
- Phân rã §17.2 với `click_eval.json` giả; 3 cổng thăng hạng §17.3; `ORT_PROVIDER`; `E2E_EVAL_RESUME`.
- Chạy thật đầu–cuối: CT tổng hợp (1 scan LUNA16 `.mhd` thật + 2 BN kiểu NSCLC có mặt nạ GT) + 2 bundle ONNX tổng hợp.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import pytest

from conftest import write_registry, write_test_bundle
from detect_helpers import chest_phantom, detect_registry_entry, make_volume, write_detect_registry, write_detector_bundle

pytest.importorskip("onnx")

from caafseg.eval import e2e_eval as E  # noqa: E402

PROTOS = ["auto_top1", "assisted_top3", "assisted_top5"]
GT = (10.0, 20.0, 30.0, 4.0)                  # khối u GT (x, y, z, r) mm


def cand(x, y, z, score, r=4.0):
    return [x, y, z, r, score]


def fake_seg(dice: float = 0.8):
    """`seg_fn` giả: ghi lại điểm click, trả chỉ số mặt nạ cố định."""
    calls: list[tuple[int, int, int]] = []

    def fn(click):
        calls.append(tuple(click))
        return {"dice_3d": dice, "iou_3d": dice / (2 - dice), "rel_volume_err": 0.1, "abs_rel_volume_err": 0.1,
                "diam_2d_err_mm": -0.5, "abs_diam_2d_err_mm": 0.5, "failure": 0.0}, 0.25
    return fn, calls


def score_case(cands, zyx, gt=GT, min_score=0.0, seg=None, pid="P1"):
    seg_fn, calls = seg or fake_seg()
    rows = E.score_case_tier2({"dataset": "nsclc", "case_id": pid, "patient_id": pid}, np.asarray(cands, float), zyx,
                              gt, PROTOS, seg_fn, min_score, 1.5)
    return {r["protocol"]: r for r in rows}, calls


# ---------------------------------------------------------------------------
# Chọn điểm khởi tạo (Z12)
# ---------------------------------------------------------------------------
def test_top1_miss_top2_hit():
    cands = [cand(60, 60, 60, 0.9), cand(11, 20, 30, 0.8), cand(80, 80, 80, 0.7)]
    zyx = [(1, 1, 1), (30, 20, 11), (5, 5, 5)]
    rows, calls = score_case(cands, zyx)
    a = rows["auto_top1"]
    assert a["miss"] == 1.0 and a["hit"] == 0.0 and a["dice_3d"] == 0.0 and a["seed_rank"] is None
    assert np.isnan(a["rel_volume_err"]) and a["seconds_segment"] == 0.0 and a["seconds_total"] == 1.5
    for p in ("assisted_top3", "assisted_top5"):
        r = rows[p]
        assert r["hit"] == 1.0 and r["seed_rank"] == 2 and r["dice_3d"] == 0.8
        assert (r["seed_z"], r["seed_y"], r["seed_x"]) == (30, 20, 11) and r["seed_score"] == 0.8
        assert r["seed_dist_mm"] == pytest.approx(1.0) and r["seconds_total"] == pytest.approx(1.75)
    assert calls == [(30, 20, 11)]                      # cùng ứng viên → segment đúng 1 lần cho 2 giao thức


def test_all_topk_miss_counts_zero_in_overall_mean():
    far = [cand(100 + i, 100, 100, 0.9 - i / 100) for i in range(6)]
    rows_miss, calls = score_case(far, [(i, i, i) for i in range(6)], pid="P1")
    assert calls == [] and all(r["miss"] == 1.0 and r["dice_3d"] == 0.0 for r in rows_miss.values())
    rows_hit, _ = score_case([cand(10, 20, 30, 0.9)], [(30, 20, 10)], pid="P2")
    s = E.summarize_tier2([*rows_miss.values(), *rows_hit.values()], PROTOS, n_boot=50, seed=2024)
    for p in PROTOS:
        assert s[p]["n_patients"] == 2 and s[p]["n_hit"] == 1
        assert s[p]["miss_rate"]["mean"] == 0.5
        assert s[p]["dice_3d_all"]["mean"] == pytest.approx(0.4)      # (0 + 0,8) / 2
        assert s[p]["dice_3d_hit"]["mean"] == pytest.approx(0.8) and s[p]["dice_3d_hit"]["n"] == 1
        assert s[p]["rel_volume_err"]["n"] == 1                       # ca trượt không có mặt nạ → bỏ khỏi sai số


def test_top5_hit_only_at_rank5():
    cands = [cand(100 + i, 0, 0, 0.9 - i / 10) for i in range(4)] + [cand(10, 20, 30, 0.4)]
    rows, _ = score_case(cands, [(i, i, i) for i in range(5)])
    assert rows["auto_top1"]["miss"] == 1 and rows["assisted_top3"]["miss"] == 1
    assert rows["assisted_top5"]["hit"] == 1 and rows["assisted_top5"]["seed_rank"] == 5


def test_multiple_hits_choose_highest_score():
    raw = [{"world_xyz": [11, 20, 30], "diameter_mm": 8, "score": 0.5, "zyx": [0, 0, 0]},
           {"world_xyz": [10, 21, 30], "diameter_mm": 8, "score": 0.95, "zyx": [0, 0, 0]},
           {"world_xyz": [90, 90, 90], "diameter_mm": 8, "score": 0.99, "zyx": [0, 0, 0]}]
    arr = E.candidate_array(raw)
    assert list(arr[:, 4]) == [0.99, 0.95, 0.5]                     # sắp giảm theo score
    sel = E.select_seed(arr, GT, 5)
    assert sel["hit"] and sel["index"] == 1 and sel["n_hits"] == 2 and arr[sel["index"], 4] == 0.95
    tie = np.array([cand(10, 20, 31, 0.7), cand(10, 20, 30, 0.7)])
    assert E.select_seed(tie, GT, 3)["index"] == 0                  # hòa score → hạng nhỏ hơn


@pytest.mark.parametrize("r_gt, d, hit", [(2.0, 3.0, True), (2.0, 3.0 + 1e-6, False), (2.0, 2.5, True),
                                          (5.0, 5.0, True), (5.0, 5.0 + 1e-6, False), (5.0, 4.0, True)])
def test_hit_boundary_max_rgt_3mm(r_gt, d, hit):
    gt = (0.0, 0.0, 0.0, r_gt)
    sel = E.select_seed(np.array([cand(d, 0.0, 0.0, 0.9)]), gt, 1)
    assert sel["hit"] is hit
    # cùng quy tắc với src.detect.froc.hit_matrix (Tầng 1)
    assert bool(E.froc.hit_matrix(np.array([cand(d, 0, 0, 0.9)]), np.array([gt]), E.HIT_MIN_MM)[0, 0]) is hit


def test_ui_suggestions_threshold_and_limit():
    arr = np.array([cand(i, 0, 0, 1 - i / 20) for i in range(15)])
    s = E.ui_suggestions(arr, 0.5)
    assert len(s) == 10 and s[:, 4].min() >= 0.5
    assert len(E.ui_suggestions(arr, 0.9)) == 3
    rows, _ = score_case([cand(10, 20, 30, 0.3)], [(30, 20, 10)], min_score=0.36)
    assert all(r["miss"] == 1 and r["n_suggestions"] == 0 for r in rows.values())   # dưới ngưỡng gợi ý → không hiện


def test_protocol_names_validation():
    assert E.protocol_names([5, 3, 3]) == PROTOS
    with pytest.raises(ValueError):
        E.protocol_names([0])
    with pytest.raises(ValueError):
        E.protocol_names([11])


# ---------------------------------------------------------------------------
# Bootstrap tất định & tái tính
# ---------------------------------------------------------------------------
def synthetic_rows(n=12, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        hit = rng.random() < 0.7
        far = [cand(100, 100, 100, 0.95)]
        near = [cand(10, 20, 30, 0.9)] if hit else []
        rs, _ = score_case(far + near, [(0, 0, 0), (30, 20, 10)][: 1 + len(near)], pid=f"P{i:02d}",
                           seg=fake_seg(float(rng.uniform(0.3, 0.95))))
        rows += rs.values()
    return rows


def test_bootstrap_deterministic_and_recomputable(tmp_path):
    from src.external_report import bootstrap_mean_ci

    rows = synthetic_rows()
    a = E.summarize_tier2(rows, PROTOS, n_boot=500, seed=2024)
    b = E.summarize_tier2(rows, PROTOS, n_boot=500, seed=2024)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    c = E.summarize_tier2(rows, PROTOS, n_boot=500, seed=7)
    assert c["assisted_top3"]["dice_3d_all"]["ci95"] != a["assisted_top3"]["dice_3d_all"]["ci95"]
    pd.DataFrame(rows).to_csv(tmp_path / "cases.csv", index=False)
    df = pd.read_csv(tmp_path / "cases.csv", dtype={"patient_id": str})
    for p in PROTOS:
        sub = df[df["protocol"] == p].sort_values("patient_id")
        v = sub["dice_3d"].to_numpy()
        assert abs(v.mean() - a[p]["dice_3d_all"]["mean"]) < 1e-12
        lo, hi = bootstrap_mean_ci(v, n_boot=500, seed=2024)
        assert abs(lo - a[p]["dice_3d_all"]["ci95"][0]) < 1e-12 and abs(hi - a[p]["dice_3d_all"]["ci95"][1]) < 1e-12
        hv = sub.loc[sub["hit"] > 0.5, "dice_3d"].to_numpy()
        if p == "auto_top1":                         # ứng viên FP luôn đứng hạng 1 → Auto Top-1 trượt toàn bộ
            assert len(hv) == 0 and a[p]["dice_3d_hit"]["mean"] is None and a[p]["miss_rate"]["mean"] == 1.0
        else:
            assert len(hv) > 0 and abs(hv.mean() - a[p]["dice_3d_hit"]["mean"]) < 1e-12
        assert abs(sub["miss"].mean() - a[p]["miss_rate"]["mean"]) < 1e-12


# ---------------------------------------------------------------------------
# Phân rã 3 nguồn sai số (§17.2)
# ---------------------------------------------------------------------------
def fake_click_eval():
    summ = {j: {"dice_3d": {"mean": m, "ci95": [m - 0.05, m + 0.05], "median": m, "n": 4}}
            for j, m in (("0", 0.70), ("3", 0.69), ("6", 0.68))}
    runs = [{"patient_id": f"P{i}", "jitter_px": 0, "dice_3d": d} for i, d in enumerate([0.9, 0.8, 0.6, 0.5])]
    return {"meta": {"model": "caafseg-x@1.0.0"}, "summary": summ}, runs


def test_decomposition_sums_to_one_minus_dice():
    ce, runs = fake_click_eval()
    tier2 = {"auto_top1": {"n_patients": 4, "n_hit": 2, "dice_3d_all": {"mean": 0.3}, "dice_3d_hit": {"mean": 0.6}},
             "assisted_top5": {"n_patients": 4, "n_hit": 3, "dice_3d_all": {"mean": 0.45}, "dice_3d_hit": {"mean": 0.6}}}
    hits = {"auto_top1": ["P0", "P1"], "assisted_top5": ["P0", "P1", "P2"]}
    d = E.decompose_errors(tier2, ce, runs, hits, ["auto_top1", "assisted_top5"])
    assert d["available"] and d["paired"] and d["click_dice_3d"] == {"0": 0.70, "3": 0.69, "6": 0.68}
    a = d["protocols"]["auto_top1"]
    assert a["click_j0_hit"] == pytest.approx(0.85)                  # click tâm thật trên đúng P0, P1
    c = a["components"]
    assert c["miss"] == pytest.approx(0.3) and c["auto_centering"] == pytest.approx(0.25)
    assert c["segmentor"] == pytest.approx(0.30) and c["cohort"] == pytest.approx(-0.15)
    for p in d["protocols"].values():
        assert p["sum"] == pytest.approx(p["one_minus_dice_all"], abs=1e-12)
    unpaired = E.decompose_errors(tier2, ce, None, hits, ["auto_top1"])
    assert not unpaired["paired"] and unpaired["protocols"]["auto_top1"]["components"]["cohort"] == 0.0
    assert E.decompose_errors(tier2, None)["available"] is False      # không có click_eval.json → không lỗi


def test_load_click_eval_missing_file_is_none(tmp_path):
    assert E.load_click_eval(tmp_path / "khong_co.json") == (None, None)
    ce, runs = fake_click_eval()
    (tmp_path / "click_eval.json").write_text(json.dumps(ce), encoding="utf-8")
    pd.DataFrame(runs).to_csv(tmp_path / "click_eval_runs.csv", index=False)
    got, got_runs = E.load_click_eval(tmp_path / "click_eval.json")
    assert got == ce and len(got_runs) == 4 and got_runs[0]["patient_id"] == "P0"


# ---------------------------------------------------------------------------
# Cổng thăng hạng (§17.3)
# ---------------------------------------------------------------------------
def make_report(gt_shift=0.0, fp_extra=0, recall5=0.9, dice_shift=0.0, n=30):
    rng = np.random.default_rng(1)
    pp1, dice = {}, {}
    for i in range(n):
        pid = f"L{i:03d}"
        gts = [float(np.clip(rng.uniform(0.3, 1.0) + gt_shift, 0, 1)) if rng.random() < 0.85 else None for _ in range(2)]
        fps = list(rng.uniform(0.05, 0.6, size=3 + fp_extra))
        pp1[pid] = {"gt_scores": gts, "fp_scores": [float(f) for f in fps], "n_scans": 1}
    rng2 = np.random.default_rng(2)
    for i in range(n):
        dice[f"N{i:03d}"] = float(np.clip(rng2.uniform(0.4, 0.9) + dice_shift, 0, 1))
    return {"meta": {"n_boot": 300, "seed": 2024}, "tier1": {"luna16": {"cpm": None}, "nsclc": {"recall@5": recall5}},
            "per_patient": {"tier1": {"luna16": pp1}, "tier2": {"nsclc": {"assisted_top5": dice}}}}


OPS_OK = {"parity_passed": True, "peak_rss_mb": 1893.1, "has_model_card": True, "sha256_ok": True}


def test_gates_all_pass_identical_reports():
    base = make_report()
    g = E.check_promotion_gates(make_report(gt_shift=0.02), base, **OPS_OK)
    assert g["passed"] and g["gate1"]["passed"] and g["gate2"]["passed"] and g["gate3"]["passed"]
    assert g["gate1"]["delta_cpm"] > 0 and g["criteria"]["locked"] and g["seed"] == 2024 and g["n_boot"] == 300
    same = E.check_promotion_gates(base, base, **OPS_OK)                # ΔCPM = 0 nhưng ci_low = 0 > −0,01
    assert same["gate1"]["passed"] and same["gate1"]["delta_cpm"] == 0.0 and same["gate2"]["delta_dice_3d"] == 0.0


def test_gate1_fails_on_cpm_drop():
    g = E.check_promotion_gates(make_report(gt_shift=-0.6, fp_extra=6), make_report(), **OPS_OK)
    assert not g["gate1"]["passed"] and g["gate1"]["delta_cpm"] < 0 and g["gate1"]["ci95"][0] <= -0.01
    assert not g["passed"] and g["gate2"]["passed"] and g["gate3"]["passed"]


def test_gate2_fails_on_recall5_or_dice():
    base = make_report()
    r = E.check_promotion_gates(make_report(recall5=0.85), base, **OPS_OK)
    assert not r["gate2"]["passed"] and not r["gate2"]["recall5_ok"] and r["gate2"]["dice_ok"]
    d = E.check_promotion_gates(make_report(dice_shift=-0.05), base, **OPS_OK)
    assert not d["gate2"]["passed"] and d["gate2"]["recall5_ok"] and not d["gate2"]["dice_ok"]
    assert d["gate2"]["ci95"][0] <= -0.01
    small = E.check_promotion_gates(make_report(dice_shift=-0.004), base, **OPS_OK)   # giảm < 1 điểm % → vẫn đạt
    assert small["gate2"]["passed"]


@pytest.mark.parametrize("over", [{"peak_rss_mb": 2252.9}, {"parity_passed": False}, {"has_model_card": False},
                                  {"sha256_ok": False}, {"peak_rss_mb": float("nan")}])
def test_gate3_fails(over):
    base = make_report()
    g = E.check_promotion_gates(base, base, **{**OPS_OK, **over})
    assert not g["gate3"]["passed"] and not g["passed"] and g["gate1"]["passed"] and g["gate2"]["passed"]
    assert E.check_promotion_gates(base, base, **{**OPS_OK, "peak_rss_mb": 2252.8})["gate3"]["passed"]


def test_gates_missing_data_fail_closed():
    g = E.check_promotion_gates({"meta": {}}, make_report(), **OPS_OK)
    assert not g["gate1"]["passed"] and not g["gate2"]["passed"] and "reason" in g["gate1"]


# ---------------------------------------------------------------------------
# ORT_PROVIDER
# ---------------------------------------------------------------------------
def test_ort_provider_resolution(monkeypatch, caplog):
    from caafseg import runtime as rt

    monkeypatch.delenv("ORT_PROVIDER", raising=False)
    assert rt.resolve_providers(available=["CUDAExecutionProvider", "CPUExecutionProvider"]) == ["CPUExecutionProvider"]
    monkeypatch.setenv("ORT_PROVIDER", "cuda")
    assert rt.resolve_providers(available=["CUDAExecutionProvider", "CPUExecutionProvider"]) == \
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
    with caplog.at_level(logging.WARNING, logger="caafseg.runtime"):
        assert rt.resolve_providers(available=["CPUExecutionProvider"]) == ["CPUExecutionProvider"]
    assert "rơi về CPU" in caplog.text
    monkeypatch.setenv("ORT_PROVIDER", "tpu")
    assert rt.resolve_providers(available=["CUDAExecutionProvider"]) == ["CPUExecutionProvider"]
    monkeypatch.setenv("ORT_PROVIDER", "CPU")
    assert rt.resolve_providers(use_cuda=True, available=["CUDAExecutionProvider"]) == ["CPUExecutionProvider"]
    assert rt.provider_label(["CUDAExecutionProvider", "CPUExecutionProvider"]) == "cuda"


def test_ort_provider_cuda_falls_back_to_cpu_sessions(monkeypatch, tmp_path):
    import onnxruntime as ort

    from caafseg.detect import load_detector_bundle
    from caafseg.runtime import OnnxModel

    monkeypatch.setenv("ORT_PROVIDER", "cuda")
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    seg = OnnxModel(write_test_bundle(tmp_path / "m") / "model.onnx")
    det = load_detector_bundle(write_detector_bundle(tmp_path / "m"))
    for s in (seg, det.session):
        assert s.providers == ["CPUExecutionProvider"] and s.ort_provider == "cpu"


# ---------------------------------------------------------------------------
# Chạy thật đầu–cuối (CT + bundle tổng hợp) & E2E_EVAL_RESUME
# ---------------------------------------------------------------------------
LUNA_UID = "1.2.3.4.5"
LUNA_ORIGIN = (-60.0, -40.0, -200.0)          # (x, y, z) mm
LUNA_CENTER = (40.0, 64.0, 70.0)              # (z, y, x) mm từ voxel 0, spacing 1 mm


def write_luna16(root):
    import SimpleITK as sitk

    img = sitk.GetImageFromArray(chest_phantom(centers_mm=(LUNA_CENTER,)))
    img.SetOrigin(LUNA_ORIGIN)
    (root / "subset0").mkdir(parents=True)
    sitk.WriteImage(img, str(root / "subset0" / f"{LUNA_UID}.mhd"))
    z, y, x = LUNA_CENTER
    world = (LUNA_ORIGIN[0] + x, LUNA_ORIGIN[1] + y, LUNA_ORIGIN[2] + z)
    pd.DataFrame([{"seriesuid": LUNA_UID, "coordX": world[0], "coordY": world[1], "coordZ": world[2],
                   "diameter_mm": 8.0}]).to_csv(root / "annotations.csv", index=False)
    exc = root / "evaluationScript" / "annotations"
    exc.mkdir(parents=True)
    pd.DataFrame([{"seriesuid": LUNA_UID, "coordX": world[0] + 30, "coordY": world[1], "coordZ": world[2],
                   "diameter_mm": -1.0}]).to_csv(exc / "annotations_excluded.csv", index=False)
    splits = root / "detect_luna16.json"
    splits.write_text(json.dumps({"train": [], "val": [], "test": [LUNA_UID]}), encoding="utf-8")
    return splits, world


def nsclc_spec(pid, center, counter):
    hu = chest_phantom(centers_mm=(center,))
    vol = make_volume(hu)
    zz, yy, xx = np.meshgrid(*[np.arange(n) for n in hu.shape], indexing="ij")
    gt = (((zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2) <= 16).astype(np.uint8)

    def load():
        counter[pid] = counter.get(pid, 0) + 1
        return vol, E.gt_sphere_from_mask(vol, gt).reshape(1, 4), np.zeros((0, 4)), gt
    return E.CaseSpec("nsclc", pid, pid, load)


@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    from caafseg.bundle import bundle_digest

    tmp = tmp_path_factory.mktemp("e2e")
    store = tmp / "models"
    d = write_test_bundle(store)
    write_registry(store, [{"id": "caafseg-test-threshold", "version": "0.0.1", "uri": "file://caafseg-test-threshold/0.0.1",
                            "sha256": bundle_digest(d), "stage": "production"}])
    write_detect_registry(store / "registry_detect.yaml", [detect_registry_entry(write_detector_bundle(store))])
    splits, world = write_luna16(tmp / "LUNA16")
    counter: dict[str, int] = {}
    specs = {"luna16": E.luna16_cases(tmp / "LUNA16", splits),
             "nsclc": [nsclc_spec("R01-001", (40.0, 64.0, 70.0), counter), nsclc_spec("R01-002", (30.0, 50.0, 60.0), counter)]}
    ce, runs = fake_click_eval()
    (tmp / "click_eval.json").write_text(json.dumps(ce), encoding="utf-8")
    mp = pytest.MonkeyPatch()
    mp.setenv("E2E_EVAL_RESUME", "1")
    mp.delenv("E2E_EVAL_TAG", raising=False)
    mp.delenv("ORT_PROVIDER", raising=False)
    try:
        rep = E.run_e2e_eval(model_store=store, n_boot=200, seed=2024, out_dir=tmp / "out", cases_override=specs,
                             click_eval_path=tmp / "click_eval.json")
    finally:
        mp.undo()
    return {"tmp": tmp, "store": store, "specs": specs, "counter": counter, "report": rep, "world": world}


def test_e2e_real_run_outputs(e2e):
    rep, out = e2e["report"], e2e["tmp"] / "out"
    tag = rep["meta"]["tag"]
    assert tag == "baseline_v0.0.1" and rep["meta"]["detector"]["ort_provider"] == "cpu"
    for f in rep["meta"]["files"]:
        assert (out / f).is_file(), f
    assert {"e2e_baseline_v0.0.1_luna16_candidates.csv", "e2e_baseline_v0.0.1_nsclc_cases.csv"} <= set(rep["meta"]["files"])
    t1 = rep["tier1"]
    assert t1["luna16"]["n_scans"] == 1 and t1["luna16"]["n_nodules"] == 1 and t1["nsclc"]["n_nodules"] == 2
    for ds in ("luna16", "nsclc"):
        assert t1[ds]["recall@1"] == 1.0 and t1[ds]["center_error_mm"]["mean"] < 1.5
        assert t1[ds]["ort_provider"] == "cpu" and t1[ds]["seconds_detect"]["p95"] > 0
        assert set(t1[ds]["sens_at_fps"]) == {str(f) for f in E.FROC_FPS}
    assert rep["tier2"]["luna16"]["available"] is False
    t2 = rep["tier2"]["nsclc"]["protocols"]
    assert list(t2) == PROTOS
    for p in PROTOS:
        assert t2[p]["n_hit"] == 2 and t2[p]["miss_rate"]["mean"] == 0.0 and t2[p]["dice_3d_all"]["mean"] > 0.9
    dec = rep["decomposition"]
    assert dec["available"] and all(abs(v["sum"] - v["one_minus_dice_all"]) < 1e-12 for v in dec["protocols"].values())
    assert rep["promotion_criteria"]["locked"] and rep["promotion_gates"]["evaluated"] is False
    md = (out / f"e2e_{tag}.md").read_text(encoding="utf-8")
    assert "Tầng 1" in md and "`assisted_top5`" in md and "khóa cứng" in md
    # vùng loại trừ (diameter < 0 → 10 mm) đọc đúng từ annotations_excluded.csv
    case = e2e["specs"]["luna16"][0]
    _, gts, ign, mask = case.load()
    assert mask is None and np.allclose(gts[0], [*e2e["world"], 4.0]) and ign[0, 3] == 5.0


def test_e2e_csv_recompute_matches_json(e2e):
    from src.external_report import bootstrap_mean_ci

    rep, out = e2e["report"], e2e["tmp"] / "out"
    tag = rep["meta"]["tag"]
    cases = pd.read_csv(out / f"e2e_{tag}_nsclc_cases.csv", dtype={"patient_id": str})
    for p in PROTOS:
        sub = cases[cases["protocol"] == p].sort_values("patient_id")
        blk = rep["tier2"]["nsclc"]["protocols"][p]["dice_3d_all"]
        assert abs(sub["dice_3d"].mean() - blk["mean"]) < 1e-12
        lo, hi = bootstrap_mean_ci(sub["dice_3d"].to_numpy(), n_boot=200, seed=2024)
        assert abs(lo - blk["ci95"][0]) < 1e-12 and abs(hi - blk["ci95"][1]) < 1e-12
        pp = rep["per_patient"]["tier2"]["nsclc"][p]
        assert all(abs(pp[r.patient_id] - r.dice_3d) < 1e-12 for r in sub.itertuples())
    for ds in ("luna16", "nsclc"):
        nod = pd.read_csv(out / f"e2e_{tag}_{ds}_nodules.csv")
        cand_csv = pd.read_csv(out / f"e2e_{tag}_{ds}_candidates.csv")
        g = nod["score"].fillna(-np.inf).to_numpy()
        f = cand_csv.loc[cand_csv["status"] == "FP", "score"].to_numpy()
        n_scans = rep["tier1"][ds]["n_scans"]
        assert abs(E.froc.cpm(g, f, n_scans)[0] - rep["tier1"][ds]["cpm"]) < 1e-12
        assert abs(E.cpm_from_per_patient(rep["per_patient"]["tier1"][ds]) - rep["tier1"][ds]["cpm"]) < 1e-12


def test_e2e_resume_skips_cached_cases(e2e, monkeypatch):
    counter, before = e2e["counter"], dict(e2e["counter"])
    assert before == {"R01-001": 1, "R01-002": 1}
    monkeypatch.setenv("E2E_EVAL_RESUME", "1")
    rep = E.run_e2e_eval(model_store=e2e["store"], n_boot=200, seed=2024, out_dir=e2e["tmp"] / "out",
                         cases_override={"nsclc": e2e["specs"]["nsclc"]}, click_eval_path=None)
    assert counter == before and rep["meta"]["n_cached_cases"] == 2      # không đọc / chạy lại ca đã cache
    assert rep["tier2"]["nsclc"]["protocols"]["assisted_top5"]["dice_3d_all"]["mean"] == \
        e2e["report"]["tier2"]["nsclc"]["protocols"]["assisted_top5"]["dice_3d_all"]["mean"]
    assert rep["decomposition"]["available"] is False                    # click_eval_path=None → không lỗi
    rep2 = E.run_e2e_eval(model_store=e2e["store"], n_boot=50, seed=2024, out_dir=e2e["tmp"] / "out", min_score=0.6,
                          cases_override={"nsclc": e2e["specs"]["nsclc"][:1]}, click_eval_path=None)
    assert counter["R01-001"] == 2 and rep2["meta"]["n_cached_cases"] == 0   # đổi tham số chấm → khóa cache khác
    monkeypatch.setenv("E2E_EVAL_RESUME", "0")
    E.run_e2e_eval(model_store=e2e["store"], n_boot=50, seed=2024, out_dir=e2e["tmp"] / "out",
                   cases_override={"nsclc": e2e["specs"]["nsclc"][1:]}, click_eval_path=None)
    assert counter["R01-002"] == 2                                       # tắt resume → chạy lại


def test_cli_has_exactly_12_flags():
    flags = [a.option_strings[0] for a in E.build_parser()._actions if a.option_strings and a.dest != "help"]
    assert flags == ["--luna16-dir", "--nsclc-dir", "--splits", "--selected", "--model-store", "--detect-model",
                     "--seg-model", "--top-k", "--min-score", "--n-boot", "--seed", "--out-dir"]
    a = E.build_parser().parse_args([])
    assert a.top_k == [3, 5] and a.n_boot == 10000 and a.seed == 2024 and a.min_score is None
