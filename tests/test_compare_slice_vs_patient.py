"""Test `tools/compare_slice_vs_patient.py` (Phase 18.4) — Local, 0 torch, dữ liệu tổng hợp + đối chiếu số thật nếu có."""
from __future__ import annotations

import ast
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "compare_slice_vs_patient.py"


@pytest.fixture(scope="module")
def cmp():
    spec = importlib.util.spec_from_file_location("compare_slice_vs_patient", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pid(patient: str, nod: int, z: int) -> str:
    return f"{patient}_s00_n{nod:02d}_z{z:03d}"


def _write_eval(run_dir: Path, dice_by_patch: dict[str, float], commit: str = "93ea34b7abc") -> None:
    ev = run_dir / "eval_test_last"
    ev.mkdir(parents=True)
    ids = sorted(dice_by_patch)
    d = np.array([dice_by_patch[i] for i in ids])
    pd.DataFrame({"patch_id": ids, "patient_id": [i.split("_")[0] for i in ids], "dice": d}).to_csv(
        ev / "per_patch_metrics.csv", index=False)
    res = {
        "n": len(ids), "epoch": 100,
        "metrics": {k: {"mean": 100 * float(d.mean()) + off, "std": 100 * float(d.std(ddof=1)), "n": len(ids)}
                    for k, off in (("dice", 0.0), ("iou", -5.0), ("sensitivity", 1.0), ("specificity", 15.0))},
        "summary": {"dice_global": 100 * float(d.mean()) + 2, "dice_patient_mean": 100 * float(d.mean()),
                    "n_patients": 3, "pred_gt_ratio": 0.95, "dice_lt_50": int((d < 0.5).sum()), "empty_pred": 0},
    }
    (ev / "results.json").write_text(json.dumps(res), encoding="utf-8")
    (run_dir / "commit.txt").write_text(commit + "\n", encoding="utf-8")


@pytest.fixture()
def synth(tmp_path):
    """LUNA16: 2 cấu hình đủ 2 cách chia + 1 cấu hình chỉ có theo bệnh nhân; LIDC trống."""
    exp, data = tmp_path / "experiments", tmp_path / "data"
    # split: test theo BN = nốt P9/n01 (z 1..4); test theo lát = P9/n01 z1..2 (chung) + P1/n01 z3 (nốt có trong train)
    test_pat = [_pid("P9", 1, z) for z in (1, 2, 3, 4)]
    test_slice = [_pid("P9", 1, 1), _pid("P9", 1, 2), _pid("P1", 1, 3)]
    splits = {
        "patient": {"train": [_pid("P1", 1, z) for z in (1, 2, 3)], "val": [_pid("P5", 1, 1)], "test": test_pat,
                    "stats": {"test": {"n_patients": 1}, "patient_overlap": {"train_test": 0}}},
        "slice": {"train": [_pid("P1", 1, 1), _pid("P1", 1, 2), _pid("P9", 1, 3)], "val": [_pid("P9", 1, 4)],
                  "test": test_slice, "stats": {"test": {"n_patients": 2}, "patient_overlap": {"train_test": 2}}},
    }
    for m, d in (("patient", "splits"), ("slice", "splits_s1_slice")):
        (data / d).mkdir(parents=True)
        (data / d / "luna16.json").write_text(json.dumps(splits[m]), encoding="utf-8")
    vals = {
        ("baseline_resunetpp", "patient"): dict(zip(test_pat, (0.80, 0.70, 0.90, 0.60))),
        ("baseline_resunetpp", "slice"): dict(zip(test_slice, (0.90, 0.80, 0.95))),
        ("caaf_hausdorff", "patient"): dict(zip(test_pat, (0.75, 0.75, 0.85, 0.65))),
        ("caaf_hausdorff", "slice"): dict(zip(test_slice, (0.80, 0.80, 0.90))),
        ("pa_resunet", "patient"): dict(zip(test_pat, (0.70, 0.70, 0.70, 0.70))),
    }
    for (cfg, m), dv in vals.items():
        name = f"{cfg}_s42" + ("__s1-slice" if m == "slice" else "")
        _write_eval(exp / "luna16" / name, dv)
    # run seed phụ cho mốc nhiễu + run khác hậu tố không được lẫn vào bảng
    _write_eval(exp / "luna16" / "caaf_hausdorff_s7", dict(zip(test_pat, (0.70, 0.70, 0.80, 0.60))))
    _write_eval(exp / "luna16" / "caaf_hausdorff_s42__s3-lam-0.2", dict(zip(test_pat, (0.1, 0.1, 0.1, 0.1))))
    return exp, data, vals


def test_collect_columns_and_deltas(cmp, synth):
    exp, data, vals = synth
    out = cmp.collect(exp, data, "last", 42)
    rows = {r["config"]: r for r in out["luna16"]["rows"]}
    assert list(rows) == ["baseline_resunetpp", "pa_resunet", "caaf_hausdorff"]   # theo CONFIG_ORDER
    b = rows["baseline_resunetpp"]
    assert b["patient"]["dice"] == pytest.approx(100 * np.mean([0.8, 0.7, 0.9, 0.6]))
    assert b["slice"]["dice"] == pytest.approx(100 * np.mean([0.9, 0.8, 0.95]))
    assert b["inflation"] == pytest.approx(b["slice"]["dice"] - b["patient"]["dice"])
    assert b["paper"]["dice"] == 83.89 and b["gap_slice_paper"] == pytest.approx(b["slice"]["dice"] - 83.89)
    assert b["slice"]["commit"] == "93ea34b"
    assert rows["caaf_hausdorff"]["paper"] == {"dice": 90.88, "dice_std": 6.16}
    pa = rows["pa_resunet"]
    assert pa["slice"] is None and pa["inflation"] is None and pa["common"] is None
    assert out["lidc"]["rows"] == [] and out["lidc"]["leak"] is None
    sm = out["luna16"]["summary"]
    assert sm["n_configs"] == 3 and sm["n_with_slice"] == 2
    assert set(sm["rank"]["patient"]) == {"baseline_resunetpp", "caaf_hausdorff"}


def test_paired_common_nodule_level(cmp, synth):
    exp, data, _ = synth
    c = {r["config"]: r for r in cmp.collect(exp, data)["luna16"]["rows"]}["baseline_resunetpp"]["common"]
    # chung: P9/n01 z1, z2 → BN (0.80, 0.70), lát (0.90, 0.80); 1 nốt
    assert c["n_patches"] == 2 and c["n_nodules"] == 1
    assert c["dice_patient"] == pytest.approx(75.0) and c["dice_slice"] == pytest.approx(85.0)
    assert c["delta_patch"] == pytest.approx(10.0) and c["delta_nodule"] == pytest.approx(10.0)
    assert c["wilcoxon_p_nodule"] is None   # < 5 nốt → không kiểm định


def test_leak_stats(cmp, synth):
    _, data, _ = synth
    lk = cmp.leak_stats(data, "luna16")
    assert lk["patient"]["test_patch_nodule_in_train_frac"] == 0.0
    # test theo lát: P9/n01 (2 patch, nốt có z3 trong train) + P1/n01 (có trong train) → 3/3
    assert lk["slice"]["test_patch_nodule_in_train_frac"] == 1.0
    assert lk["common_test"] == {"n_patches": 2, "n_nodules": 1}
    assert lk["slice"]["n_test_patients"] == 2 and lk["patient"]["n_test_nodules"] == 1


def test_seed_variance_and_suffix_filter(cmp, synth):
    exp, data, _ = synth
    out = cmp.collect(exp, data)
    sv = out["luna16"]["seed_variance"]
    assert sv["seeds"] == [7, 42] and sv["n"] == 2
    assert sv["std"] == pytest.approx(np.std([100 * np.mean([0.7, 0.7, 0.8, 0.6]), 100 * np.mean([0.75, 0.75, 0.85, 0.65])], ddof=1))
    # run `__s3-lam-0.2` không lọt vào bảng
    assert all(r["patient"]["run"] != "caaf_hausdorff_s42__s3-lam-0.2" for r in out["luna16"]["rows"])


def test_markdown_column_order_and_dash(cmp, synth):
    exp, data, _ = synth
    md = cmp.render_markdown(cmp.collect(exp, data), "last", 42, None)
    # SPECS §18.4: Theo lát | Theo bệnh nhân | Bài báo gốc
    assert "| Cấu hình | Theo lát | Theo bệnh nhân | Bài báo gốc |" in md
    assert "— (chưa có run)" in md
    assert "chưa có run theo lát" in md   # LIDC trống
    assert "không đưa lên ứng dụng, không chấm NSCLC" in md


def test_main_writes_outputs_exact_numbers(cmp, synth, tmp_path):
    exp, data, _ = synth
    out = tmp_path / "reports"
    assert cmp.main(["--exp-root", str(exp), "--data-root", str(data), "--out-dir", str(out)]) == 0
    assert (out / "compare_slice_vs_patient.md").exists()
    assert (out / "figures" / "slice_vs_patient_dice.png").stat().st_size > 10_000
    st = json.loads((out / "stats" / "compare_slice_vs_patient.json").read_text(encoding="utf-8"))
    for r in st["luna16"]["rows"]:
        for m in ("patient", "slice"):
            if r[m] is None:
                continue
            src = json.loads((exp / "luna16" / r[m]["run"] / "eval_test_last" / "results.json").read_text())
            assert r[m]["dice"] == src["metrics"]["dice"]["mean"]   # khớp tuyệt đối
            assert r[m]["dice_global"] == src["summary"]["dice_global"]


def test_cli_flags_and_no_torch(cmp):
    flags = {a for act in cmp.build_parser()._actions for a in act.option_strings if a.startswith("--")} - {"--help"}
    assert flags == {"--exp-root", "--data-root", "--out-dir", "--ckpt"}
    tree = ast.parse(TOOL.read_text(encoding="utf-8"))
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not any(m and m.split(".")[0] == "torch" for m in mods)


@pytest.mark.skipif(not (ROOT / "reports" / "stats" / "compare_slice_vs_patient.json").exists()
                    or not (ROOT / "experiments" / "luna16").is_dir(), reason="Chưa có báo cáo/run thật ở máy này")
def test_real_report_matches_results_json():
    """CP-18 mục 18.4: mọi số trong báo cáo khớp `< 1e-12` tệp `results.json` nguồn."""
    st = json.loads((ROOT / "reports" / "stats" / "compare_slice_vs_patient.json").read_text(encoding="utf-8"))
    ckpt, n = st["ckpt"], 0
    for ds in ("luna16", "lidc"):
        for r in st[ds]["rows"]:
            for m in ("patient", "slice"):
                if r[m] is None:
                    continue
                src = ROOT / "experiments" / ds / r[m]["run"] / f"eval_test_{ckpt}" / "results.json"
                if not src.exists():
                    continue
                res = json.loads(src.read_text(encoding="utf-8"))
                for k in ("dice", "iou", "sensitivity", "specificity"):
                    assert abs(r[m][k] - res["metrics"][k]["mean"]) < 1e-12
                assert abs(r[m]["dice_std"] - res["metrics"]["dice"]["std"]) < 1e-12
                for k in ("dice_global", "dice_patient_mean", "pred_gt_ratio"):
                    assert abs(r[m][k] - res["summary"][k]) < 1e-12
                n += 1
            if r["inflation"] is not None:
                assert math.isclose(r["inflation"], r["slice"]["dice"] - r["patient"]["dice"], abs_tol=1e-12)
    assert n > 0
