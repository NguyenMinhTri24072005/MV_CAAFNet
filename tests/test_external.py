"""Kiểm thử Phase 10 — kiểm định ngoại viện NSCLC-Radiogenomics (SPECS §10, Phụ lục C dòng P10). Không cần torch.

- `preprocess_nsclc` trên CT + SEG DICOM tổng hợp: ánh xạ frame → lát (frame ghi lệch thứ tự, tên tệp CT ngược z),
  mặt nạ không bị cắt cụt, `patch_id` đúng mẫu, `diameter_mm` = khảo sát, kiểm tra SHA-256 niêm phong,
  `splits/nsclc.json` toàn bộ ở `test`, `pack_h5` chạy được với `train`/`val` rỗng.
- `evaluate_external` từ chối ghi vào `eval_test_*` / `eval_val_*`, loại run `__s1-slice`, không có cờ `--threshold`.
- `external_report`: Dice theo bệnh nhân, bootstrap tất định theo `boot_seed`, Wilcoxon ghép cặp theo bệnh nhân, Holm.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import evaluate_external, external_report  # noqa: E402
from src.data import pack_h5, preprocess_nsclc  # noqa: E402
from src.data.ct_utils import crop_patch  # noqa: E402
from src.utils import load_config  # noqa: E402
from test_data import DZ, ORIGIN, PS, write_ct, write_seg  # noqa: E402 — không qua gói `tests` (Colab có gói `tests` khác trong site-packages)

DATA_CFG = ROOT / "configs" / "data.yaml"
ZN, HN, WN = 10, 80, 80

# (patient, ct_uid, seg_uid, [(z, cy, cx, r), ...], kernel, manufacturer, thickness, contrast)
CASES = [
    ("R01-901", "1.2.826.0.1.3680043.10.1", "1.2.826.0.1.3680043.10.2",
     [(3, 40, 40, 5), (4, 40, 41, 7), (5, 41, 40, 6), (6, 40, 40, 3)], "LUNG", "GE MEDICAL SYSTEMS", 1.25, "OMNI"),
    ("R01-902", "1.2.826.0.1.3680043.20.1", "1.2.826.0.1.3680043.20.2",
     [(2, 28, 52, 4), (3, 29, 52, 5), (4, 30, 51, 4)], "B45f", "SIEMENS", 2.5, None),
]


def _disk(cy: float, cx: float, r: float) -> np.ndarray:
    yy, xx = np.mgrid[:HN, :WN]
    return ((yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2).astype(np.uint8)


def _mask3d(spec) -> np.ndarray:
    m = np.zeros((ZN, HN, WN), np.uint8)
    for z, cy, cx, r in spec:
        m[z] |= _disk(cy, cx, r)
    return m


@pytest.fixture(scope="module")
def nsclc(tmp_path_factory):
    """Thư mục raw NSCLC tổng hợp (CT/, SEG/, nsclc_selected.csv) + chạy preprocess_nsclc → data/interim/nsclc."""
    base = tmp_path_factory.mktemp("nsclc")
    raw = base / "raw"
    rows, masks = [], {}
    rng = np.random.default_rng(7)
    for pid, ct_uid, seg_uid, spec, kernel, maker, thick, contrast in CASES:
        m = _mask3d(spec)
        vol = rng.integers(-900, -700, (ZN, HN, WN)).astype(np.int16)
        vol[m > 0] = 40
        sops = write_ct(raw / "CT" / f"{pid}__{ct_uid}", pid, ct_uid, vol)
        frames = [(sops[z], (ORIGIN[0], ORIGIN[1], ORIGIN[2] + z * DZ), m[z]) for z in range(ZN) if m[z].any()]
        frames = frames[::-1]  # frame SEG ghi ngược thứ tự lát → phải ánh xạ theo SOP/z, không theo chỉ số frame
        frames.append((sops[0], (ORIGIN[0], ORIGIN[1], ORIGIN[2]), np.zeros((HN, WN), np.uint8)))  # frame rỗng
        write_seg(raw / "SEG" / f"{pid}__{seg_uid}" / "seg.dcm", pid, ct_uid, "Tumor", frames)
        max_area = int(m.sum(axis=(1, 2)).max())
        rows.append({
            "patient_id": pid, "seg_uid": seg_uid, "seg_desc": "ePAD Generated DSO", "n_segments": 1,
            "ref_ct_uid": ct_uid, "n_slices": int((m.sum(axis=(1, 2)) > 0).sum()), "max_area_px": max_area,
            "fit_margin_px": 10, "spacing_y_mm": PS, "spacing_x_mm": PS,
            "diameter_2d_mm": round(2.0 * np.sqrt(max_area * PS * PS / np.pi), 2), "seg_file": "", "error": "",
            "ct_manufacturer": maker, "ct_thickness_mm": thick, "ct_slice_spacing_mm": thick, "ct_regular_3d": True,
            "ct_kernel": kernel, "ct_contrast": contrast,
        })
        masks[pid] = m
    selected = raw / "nsclc_selected.csv"
    pd.DataFrame(rows).to_csv(selected, index=False, encoding="utf-8-sig")
    out = base / "data" / "interim" / "nsclc"
    rc = preprocess_nsclc.main(["--raw-dir", str(raw), "--out-dir", str(out), "--config", str(DATA_CFG),
                                "--workers", "1"])
    return {"raw": raw, "out": out, "selected": selected, "masks": masks, "rc": rc, "base": base}


def _meta(out: Path) -> pd.DataFrame:
    return pd.read_csv(out / "patches.csv", dtype={"patch_id": str, "patient_id": str, "series_uid": str})


# ---------------------------------------------------------------------------
# preprocess_nsclc
# ---------------------------------------------------------------------------
class TestPreprocessNsclc:
    def test_all_checks_pass_and_summary(self, nsclc):
        assert nsclc["rc"] == 0
        summ = json.loads((nsclc["out"] / "preprocess_summary.json").read_text(encoding="utf-8"))
        assert summ["dataset"] == "nsclc" and summ["checks"]["all_ok"] is True
        assert summ["n_patches"] == sum(len(c[3]) for c in CASES) and summ["n_patients"] == len(CASES)
        assert summ["checks"]["1_count_patients_errors"]["n_errors"] == 0
        assert (nsclc["out"] / "errors.csv").read_text(encoding="utf-8").strip() == "series_uid,patient_id,stage,error"

    def test_seal_check(self, nsclc, tmp_path):
        summ = json.loads((nsclc["out"] / "preprocess_summary.json").read_text(encoding="utf-8"))
        assert summ["selected_sha256"] == preprocess_nsclc.sha256_file(nsclc["selected"])
        assert summ["sealed"] is False  # danh sách tổng hợp ≠ danh sách đã niêm phong
        spec = (ROOT / "docs" / "PLANNING" / "SPECS.md").read_text(encoding="utf-8")
        assert preprocess_nsclc.SEALED_SELECTED_SHA256 in spec
        f = tmp_path / "x.csv"
        f.write_bytes(b"abc")
        seal = preprocess_nsclc.check_seal(f)
        assert seal["selected_sha256"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        assert seal["sealed"] is False

    def test_patch_id_pattern_and_frame_to_slice_mapping(self, nsclc):
        meta = _meta(nsclc["out"])
        for pid, _, _, spec, *_ in CASES:
            sub = meta[meta["patient_id"] == pid]
            assert all(re.fullmatch(rf"{re.escape(pid)}_s00_n00_z\d{{3}}", p) for p in sub["patch_id"])
            assert sorted(sub["z"].tolist()) == sorted(z for z, *_ in spec)  # đúng lát CT dù frame ghi ngược
            assert set(sub["scan_idx"]) == {0} and set(sub["nodule_idx"]) == {0} and set(sub["n_readers"]) == {1}
        assert meta["patch_id"].is_monotonic_increasing and meta["patch_id"].is_unique

    def test_masks_not_truncated_and_match_original(self, nsclc):
        meta = _meta(nsclc["out"])
        masks = np.load(nsclc["out"] / "masks.npy")
        hu = np.load(nsclc["out"] / "patches_hu.npy")
        for i, row in meta.iterrows():
            m3 = nsclc["masks"][row["patient_id"]]
            z = int(row["z"])
            assert int(masks[i].sum()) == int(m3[z].sum()) == int(row["area_nodule_px"]) == int(row["area_union_px"])
            np.testing.assert_array_equal(masks[i], crop_patch(m3[z], int(row["cy"]), int(row["cx"]), 64, pad_value=0))
            assert (hu[i][masks[i] > 0] == 40).all()  # mặt nạ nằm đúng trên khối u, không lệch vị trí
        assert hu.min() >= -1000

    def test_center_is_fixed_3d_centroid(self, nsclc):
        from scipy import ndimage

        meta = _meta(nsclc["out"])
        for pid, m3 in nsclc["masks"].items():
            _, cy, cx = ndimage.center_of_mass(m3 > 0)
            sub = meta[meta["patient_id"] == pid]
            assert set(sub["cy"]) == {int(round(cy))} and set(sub["cx"]) == {int(round(cx))}

    def test_columns_diameter_and_ct_strata(self, nsclc):
        meta = _meta(nsclc["out"])
        sel = preprocess_nsclc.load_selected(nsclc["selected"]).set_index("patient_id")
        for pid, sub in meta.groupby("patient_id"):
            assert np.allclose(sub["diameter_mm"], sel.at[pid, "diameter_2d_mm"])  # = khảo sát
            assert abs(sub["diameter_2d_mm"].iloc[0] - sel.at[pid, "diameter_2d_mm"]) <= 0.01  # đo lại khớp
        for col in ("ct_kernel", "ct_manufacturer", "ct_thickness_mm", "ct_contrast", "seg_uid", "diameter_3d_mm"):
            assert col in meta.columns
        assert meta.loc[meta["patient_id"] == "R01-902", "ct_contrast"].isna().all()  # trống = không rõ

    def test_splits_all_in_test(self, nsclc):
        splits_path = preprocess_nsclc.default_splits_path(nsclc["out"])
        assert splits_path == (nsclc["base"] / "data" / "splits" / "nsclc.json").resolve()
        s = json.loads(splits_path.read_text(encoding="utf-8"))
        assert s["train"] == [] and s["val"] == [] and s["dropped"] == []
        assert s["test"] == sorted(_meta(nsclc["out"])["patch_id"])
        assert isinstance(s["seed"], int)

    def test_pack_h5_with_empty_train_val(self, nsclc, tmp_path):
        h5py = pytest.importorskip("h5py")
        cfg = load_config(DATA_CFG)
        manifest = pack_h5.pack(nsclc["out"], preprocess_nsclc.default_splits_path(nsclc["out"]), tmp_path / "nsclc", cfg)
        n = sum(len(c[3]) for c in CASES)
        assert manifest["dataset"] == "nsclc"
        assert {k: v["n"] for k, v in manifest["files"].items() if k.endswith(".h5")} == {"train.h5": 0, "val.h5": 0,
                                                                                         "test.h5": n}
        assert pack_h5.verify_manifest(tmp_path / "nsclc") == {}
        with h5py.File(tmp_path / "nsclc" / "test.h5", "r") as h5:
            assert h5["image"].shape == (n, 1, 64, 64) and h5["dist"].shape == (n, 1, 64, 64)
            assert int(h5["mask"][...].sum()) == int(_meta(nsclc["out"])["area_union_px"].sum())

    def test_resume_skips_done(self, nsclc):
        rc = preprocess_nsclc.main(["--raw-dir", str(nsclc["raw"]), "--out-dir", str(nsclc["out"]),
                                    "--config", str(DATA_CFG), "--workers", "1"])
        summ = json.loads((nsclc["out"] / "preprocess_summary.json").read_text(encoding="utf-8"))
        assert rc == 0 and summ["n_skipped_done"] == len(CASES) and summ["n_processed"] == 0

    def test_missing_seg_goes_to_errors_and_fails_check(self, nsclc, tmp_path):
        sel = preprocess_nsclc.load_selected(nsclc["selected"])
        sel.loc[0, "seg_uid"] = "1.2.3.khong.ton.tai"
        bad = tmp_path / "bad_selected.csv"
        sel.to_csv(bad, index=False, encoding="utf-8-sig")
        out = tmp_path / "data" / "interim" / "nsclc"
        rc = preprocess_nsclc.main(["--raw-dir", str(nsclc["raw"]), "--selected", str(bad), "--out-dir", str(out),
                                    "--config", str(DATA_CFG), "--workers", "1"])
        assert rc == 1
        err = pd.read_csv(out / "errors.csv")
        assert len(err) == 1 and err["stage"].iloc[0] == "read_seg"
        summ = json.loads((out / "preprocess_summary.json").read_text(encoding="utf-8"))
        assert summ["checks"]["1_count_patients_errors"]["ok"] is False

    def test_limit_and_qc_cases(self, nsclc, tmp_path):
        out = tmp_path / "data" / "interim" / "nsclc"
        rc = preprocess_nsclc.main(["--raw-dir", str(nsclc["raw"]), "--out-dir", str(out), "--config", str(DATA_CFG),
                                    "--workers", "1", "--limit", "1"])
        summ = json.loads((out / "preprocess_summary.json").read_text(encoding="utf-8"))
        assert rc == 0 and summ["n_cases_used"] == 1 and summ["n_patients"] == 1
        assert set(_meta(out)["patient_id"]) == {"R01-901"}  # N ca đầu theo patient_id
        sel = preprocess_nsclc.load_selected(nsclc["selected"])
        picks = preprocess_nsclc.pick_qc_cases(sel, n=12)
        assert set(picks) == set(sel["patient_id"]) and len(picks) == len(set(picks))  # ít ca hơn n → lấy hết
        assert sorted(p.name for p in (nsclc["out"] / "qc").glob("*.png")) == ["qc_nsclc_01.png"]

    def test_independence_check(self, nsclc, tmp_path):
        sel = preprocess_nsclc.load_selected(nsclc["selected"])
        idx = tmp_path / "ct_scans.csv"
        pd.DataFrame({"patient_id": ["LIDC-IDRI-0001", "R01-902"],
                      "series_uid": ["1.2.3", CASES[0][1]]}).to_csv(idx, index=False)
        res = preprocess_nsclc.independence_check(sel, idx)
        assert res["ok"] is False and res["series_overlap"] == [CASES[0][1]] and res["patient_overlap"] == ["R01-902"]
        assert preprocess_nsclc.independence_check(sel, None)["ok"] is None


# ---------------------------------------------------------------------------
# evaluate_external (không cần torch cho các kiểm tra dưới đây)
# ---------------------------------------------------------------------------
class TestEvaluateExternal:
    def test_no_threshold_flag(self):
        parser = evaluate_external.build_parser()
        flags = {s for a in parser._actions for s in a.option_strings}
        assert "--threshold" not in flags
        assert {"--run-dir", "--data-dir", "--ext-dataset", "--ckpt", "--batch-size", "--save-preds",
                "--no-save-preds"} <= flags
        with pytest.raises(SystemExit):
            parser.parse_args(["--run-dir", "x", "--threshold", "0.3"])

    @pytest.mark.parametrize("name", ["eval_test_last", "eval_test_best", "eval_val_last", "eval_val_best",
                                      "eval_nsclc_last", "khac"])
    def test_refuses_internal_eval_dirs(self, name, tmp_path):
        with pytest.raises(ValueError):
            evaluate_external.assert_external_target(tmp_path / name)

    def test_accepts_external_dir(self, tmp_path):
        name = evaluate_external.ext_eval_dir_name("nsclc", "last")
        assert name == "eval_ext-nsclc_last"
        assert evaluate_external.assert_external_target(tmp_path / name) == tmp_path / name

    def test_refuses_s1_slice_run_before_loading_anything(self, tmp_path):
        with pytest.raises(ValueError, match="s1-slice"):
            evaluate_external.evaluate_external(tmp_path / "luna16" / "caaf_hausdorff_s42__s1-slice", tmp_path)

    def test_unknown_ext_dataset(self, tmp_path):
        with pytest.raises(ValueError):
            evaluate_external.evaluate_external(tmp_path / "run", tmp_path, ext_dataset="luna16")

    def test_manifest_required_and_checked(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            evaluate_external.read_manifest(tmp_path, "nsclc")
        (tmp_path / "nsclc").mkdir()
        (tmp_path / "nsclc" / "manifest.json").write_text(json.dumps(
            {"dataset": "luna16", "files": {"test.h5": {"n": 5, "sha256": "x"}}}), encoding="utf-8")
        with pytest.raises(ValueError):
            evaluate_external.read_manifest(tmp_path, "nsclc")
        (tmp_path / "nsclc" / "manifest.json").write_text(json.dumps(
            {"dataset": "nsclc", "git_commit": "abc", "files": {"test.h5": {"n": 5, "sha256": "x"}}}), encoding="utf-8")
        assert evaluate_external.read_manifest(tmp_path, "nsclc") == {"data_sha256": "x", "data_n": 5,
                                                                      "data_git_commit": "abc"}


# ---------------------------------------------------------------------------
# external_report
# ---------------------------------------------------------------------------
def _per_patch(dice_by_patient: dict[str, list[float]]) -> pd.DataFrame:
    rows = []
    for pid, vals in dice_by_patient.items():
        for k, d in enumerate(vals):
            rows.append({"patch_id": f"{pid}_s00_n00_z{k:03d}", "patient_id": pid, "dice": d, "iou": d / (2 - d),
                         "sensitivity": d, "miss_rate": 1 - d, "specificity": 1.0, "tp": 10, "fp": 1, "fn": 1,
                         "tn": 4084, "gt_area": 11 + k, "pred_area": 11, "w1": 0.5, "w2": 0.5})
    return pd.DataFrame(rows)


def _write_eval(run_dir: Path, sub: str, df: pd.DataFrame) -> None:
    d = run_dir / sub
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "per_patch_metrics.csv", index=False)
    pct = lambda s: {"mean": float(100 * s.mean()), "std": float(100 * s.std(ddof=1))}  # noqa: E731
    (d / "results.json").write_text(json.dumps({
        "n": len(df), "metrics": {k: pct(df[k]) for k in ("dice", "iou", "sensitivity", "miss_rate", "specificity")},
        "summary": {"dice_global": 90.0, "pred_gt_ratio": 0.95, "empty_pred_pct": 0.0}}), encoding="utf-8")


class TestExternalReport:
    def test_patient_level_dice(self):
        df = _per_patch({"A": [1.0, 0.8], "B": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]})
        s = external_report.patient_scores(df)
        assert s.to_dict() == pytest.approx({"A": 0.9, "B": 0.5})
        assert s.mean() == pytest.approx(0.7)
        assert df["dice"].mean() == pytest.approx(4.8 / 8)  # theo patch (0,6) ≠ theo bệnh nhân (0,7)

    def test_bootstrap_deterministic(self):
        v = np.random.default_rng(1).uniform(50, 100, 66)
        a = external_report.bootstrap_mean_ci(v, 2000, 2024)
        assert a == external_report.bootstrap_mean_ci(v, 2000, 2024)
        assert a != external_report.bootstrap_mean_ci(v, 2000, 7)
        assert a[0] < v.mean() < a[1]
        assert external_report.bootstrap_mean_ci([], 100, 1) == (None, None)

    def test_holm(self):
        adj = external_report.holm([0.01, 0.04, 0.03, None])
        assert adj[3] is None
        assert adj[:3] == pytest.approx([0.03, 0.06, 0.06])
        assert external_report.holm([0.6, 0.7]) == pytest.approx([1.0, 1.0])

    def test_patient_paired_wilcoxon(self):
        rng = np.random.default_rng(3)
        pids = [f"P{i:02d}" for i in range(30)]
        b = pd.Series(rng.uniform(0.4, 0.8, 30), index=pids)
        a = b + rng.uniform(0.02, 0.08, 30)
        r = external_report.patient_paired_test(a, b, n_boot=500, seed=1)
        assert r["unit_of_analysis"] == "patient" and r["n_patients"] == 30 and r["n_a_better"] == 30
        assert r["wilcoxon_p"] < 1e-5 and r["p"] < 1e-5 and r["mean_diff"] > 0
        assert r["diff_ci95"][0] > 0
        with pytest.raises(ValueError):
            external_report.patient_paired_test(a.iloc[:-1], b)

    def test_generate_end_to_end(self, tmp_path):
        rng = np.random.default_rng(5)
        pids = [f"R01-{i:03d}" for i in range(1, 21)]
        sel = pd.DataFrame({"patient_id": pids, "seg_uid": pids, "ref_ct_uid": pids, "n_slices": 3,
                            "diameter_2d_mm": np.linspace(10.5, 29.5, 20), "ct_kernel": ["LUNG", "BONE"] * 10,
                            "ct_manufacturer": "GE", "ct_thickness_mm": [1.25, 2.5] * 10,
                            "ct_contrast": ["x", None] * 10})
        sel_path = tmp_path / "nsclc_selected.csv"
        sel.to_csv(sel_path, index=False, encoding="utf-8-sig")
        exp = tmp_path / "experiments"
        base = {p: rng.uniform(0.3, 0.8) for p in pids}
        for ds in ("luna16", "lidc"):
            for cfg, gain in (("baseline_resunetpp", 0.0), ("caaf_hausdorff", 0.05)):
                run = exp / ds / f"{cfg}_s42"
                _write_eval(run, "eval_ext-nsclc_last",
                            _per_patch({p: list(np.clip(base[p] + gain + rng.normal(0, 0.01, 3), 0, 1)) for p in pids}))
                _write_eval(run, "eval_test_last", _per_patch({f"L{i}": [0.85, 0.8] for i in range(5)}))
        (exp / "luna16" / "caaf_hausdorff_s42__s1-slice" / "eval_ext-nsclc_last").mkdir(parents=True)
        out = external_report.generate(exp, "nsclc", "last", 42, sel_path, 1000, 2024, tmp_path / "rep",
                                       data_dir=tmp_path / "khong_co", figures=False)
        assert out["n_runs"] == 4 and len(out["missing_main"]) == 12
        summary = json.loads((tmp_path / "rep" / "stats" / "summary.json").read_text(encoding="utf-8"))
        h1 = [c for c in summary["comparisons"] if c["group"] == "H1"]
        assert len(h1) == 2 and all(c["n_patients"] == 20 and c["holm_family_size"] == 2 for c in h1)
        assert all(c["wilcoxon_p_holm"] >= c["wilcoxon_p"] for c in h1)
        assert all(c["mean_diff"] > 0 for c in h1)
        assert any("skipped" in c for c in summary["comparisons"] if c["group"] == "secondary")
        files = sorted(p.name for p in (tmp_path / "rep" / "stats").glob("H1__*.json"))
        assert files == ["H1__lidc-caaf_hausdorff_s42__vs__lidc-baseline_resunetpp_s42_dice.json",
                         "H1__luna16-caaf_hausdorff_s42__vs__luna16-baseline_resunetpp_s42_dice.json"]
        table = (tmp_path / "rep" / "nsclc_table.md").read_text(encoding="utf-8")
        item = external_report.collect(exp, "nsclc", "last")[("luna16", "caaf_hausdorff_s42")]
        want = 100 * item["patient"].mean()
        assert f"{want:.2f} [" in table and "Hạn chế" in table and "s1-slice" not in table.split("## 5.")[0]
        assert (tmp_path / "rep" / "nsclc_strata.md").read_text(encoding="utf-8").count("## ") == 4
        again = external_report.generate(exp, "nsclc", "last", 42, sel_path, 1000, 2024, tmp_path / "rep2",
                                         data_dir=tmp_path / "khong_co", figures=True)
        assert again["n_comparisons"] == out["n_comparisons"]
        assert sorted(Path(f).name for f in again["figures"]) == ["dice_vs_diameter_nsclc_last_s42.png",
                                                                  "dotplot_patient_dice_nsclc_last_s42.png"]
        assert (tmp_path / "rep2" / "stats" / "summary.json").read_text(encoding="utf-8") == \
            (tmp_path / "rep" / "stats" / "summary.json").read_text(encoding="utf-8")  # tất định

    def test_rejects_patient_set_mismatch(self, tmp_path):
        sel = pd.DataFrame({"patient_id": ["A", "B"], "seg_uid": ["a", "b"], "ref_ct_uid": ["a", "b"], "n_slices": 3,
                            "diameter_2d_mm": [12.0, 18.0]})
        sel.to_csv(tmp_path / "sel.csv", index=False)
        _write_eval(tmp_path / "exp" / "luna16" / "caaf_hausdorff_s42", "eval_ext-nsclc_last", _per_patch({"A": [0.9]}))
        with pytest.raises(ValueError, match="tập bệnh nhân"):
            external_report.generate(tmp_path / "exp", "nsclc", "last", 42, tmp_path / "sel.csv", 100, 1,
                                     tmp_path / "rep", figures=False)
