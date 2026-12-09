"""`caafseg.eval.click_eval`: mô phỏng click tất định, chỉ số so mặt nạ, tổng hợp theo BN, chạy đầu-cuối trên ca tổng hợp."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from conftest import make_volume, sphere_volume

from caafseg.eval import click_eval as ce


def test_parser_has_9_args():
    acts = [a for a in ce.build_parser()._actions if a.option_strings and a.dest != "help"]
    assert [a.option_strings[0] for a in acts] == ["--raw-dir", "--selected", "--model-store", "--model", "--jitter-px",
                                                   "--repeats", "--seed", "--n-boot", "--out-dir"]


def test_gt_click_and_jitter():
    _, gt = sphere_volume()
    assert ce.gt_click(gt) == (20, 48, 48)
    a = ce.jitter_click((20, 48, 48), 6, 2024, 3, 1, gt.shape)
    assert a == ce.jitter_click((20, 48, 48), 6, 2024, 3, 1, gt.shape)          # tất định
    assert a != ce.jitter_click((20, 48, 48), 6, 2024, 3, 2, gt.shape)
    assert a[0] == 20 and abs(a[1] - 48) <= 6 and abs(a[2] - 48) <= 6
    assert ce.jitter_click((20, 48, 48), 0, 2024, 3, 1, gt.shape) == (20, 48, 48)
    assert ce.jitter_click((20, 0, 95), 6, 1, 0, 0, gt.shape)[1:] >= (0, 0)
    with pytest.raises(ValueError):
        ce.gt_click(np.zeros((2, 3, 3)))


def test_compare_masks():
    g = np.zeros((6, 10, 10), np.uint8)
    g[2:4, 2:6, 2:6] = 1
    p = g.copy()
    p[4, 2:6, 2:6] = 1                                     # thêm 1 lát dương tính giả
    m = ce.compare_masks(p, g, (1, 1, 1))
    assert m["dice_3d"] == pytest.approx(2 * 32 / (48 + 32)) and m["iou_3d"] == pytest.approx(32 / 48)
    assert m["rel_volume_err"] == pytest.approx(0.5) and m["fp_slices"] == 1 and m["has_fp_slice"] == 1
    assert m["z_min_err"] == 0 and m["z_max_err"] == 1 and m["failure"] == 0 and m["diam_2d_err_mm"] == 0
    f = ce.compare_masks(None, g, (1, 1, 1))
    assert f["failure"] == 1 and f["dice_3d"] == 0 and np.isnan(f["rel_volume_err"])


def test_summarize_patient_level_and_ci():
    runs = [{"patient_id": p, "jitter_px": 3, **{m: v for m in ce.METRICS}}
            for p, vals in (("A", [1.0, 0.0]), ("B", [0.5, 0.5])) for v in vals]
    s = ce.summarize(runs, n_boot=200, seed=1)["3"]
    assert s["n_patients"] == 2 and s["n_runs"] == 4
    assert s["dice_3d"]["mean"] == pytest.approx(0.5)               # trung bình theo BN (0,5 và 0,5)
    lo, hi = s["dice_3d"]["ci95"]
    assert lo == pytest.approx(0.5) and hi == pytest.approx(0.5)
    assert ce.summarize(runs, 200, 1) == ce.summarize(runs, 200, 1)


def test_run_click_eval_end_to_end(tmp_path, model_store, monkeypatch):
    hu, gt = sphere_volume()
    sel = tmp_path / "raw" / "nsclc_selected.csv"
    sel.parent.mkdir()
    pd.DataFrame({"patient_id": ["R01-900", "R01-901"], "seg_uid": ["1.2", "1.3"], "ref_ct_uid": ["9.1", "9.2"],
                  "n_slices": [9, 9], "diameter_2d_mm": [12.0, 12.0]}).to_csv(sel, index=False)

    def fake_load(raw, row):
        if row["patient_id"] == "R01-901":
            raise ValueError("ca hỏng")
        return make_volume(hu), gt

    monkeypatch.setattr(ce, "load_case", fake_load)
    out = ce.run_click_eval(tmp_path / "raw", None, model_store, None, [0, 3], repeats=2, seed=2024, n_boot=100,
                            out_dir=tmp_path / "rep")
    s = out["summary"]
    assert s["0"]["n_runs"] == 1 and s["3"]["n_runs"] == 2
    assert s["0"]["dice_3d"]["mean"] == pytest.approx(1.0) and s["3"]["failure"]["mean"] == 0
    assert out["meta"]["errors"] == [{"patient_id": "R01-901", "error": "ValueError: ca hỏng"}]
    assert out["meta"]["phase10"]["dice_patient_mean"] == 60.0
    md = (tmp_path / "rep" / "click_eval.md").read_text(encoding="utf-8")
    assert "jitter 0 px" in md and "jitter 3 px" in md and "R01-901" in md
    assert json.loads((tmp_path / "rep" / "click_eval.json").read_text(encoding="utf-8"))["meta"]["n_patients"] == 1
    runs = pd.read_csv(tmp_path / "rep" / "click_eval_runs.csv")
    assert len(runs) == 3 and set(runs["jitter_px"]) == {0, 3}


def test_load_case_real_nsclc_matches_h5_mask():
    """Ca NSCLC thật: hai đường đọc cùng lưới, GT từ SEG cắt tại tâm patch trùng `mask` trong test.h5."""
    import h5py
    from conftest import REPO_ROOT
    from golden_cases import nsclc_cases

    from caafseg._ctutils import crop_patch
    from src.data.preprocess_nsclc import load_selected

    cases = nsclc_cases(1)
    raw = REPO_ROOT / "data" / "NSCLC-Radiogenomics"
    if not cases or not (raw / "nsclc_selected.csv").is_file():
        pytest.skip("thiếu dữ liệu NSCLC ở Local")
    c = cases[0]
    row = load_selected(raw / "nsclc_selected.csv").set_index("patient_id").loc[c["case"]].to_dict()
    row["patient_id"] = c["case"]
    vol, gt = ce.load_case(raw, row)
    with h5py.File(REPO_ROOT / "data" / "processed" / "nsclc" / "test.h5", "r") as f:
        pids = [p.decode() for p in f["patch_id"][:]]
        ref = np.stack([f["mask"][pids.index(p)] for p in c["patch_ids"]])[:, 0]
    got = np.stack([crop_patch(gt[z], c["cy"], c["cx"], 64, pad_value=0) for z in c["zs"]])
    assert np.array_equal(got.astype(bool), ref.astype(bool))
    assert ce.gt_click(gt)[0] in c["zs"]
