"""Golden §11.4 (2): ONNX của bundle trên patch do `caafseg` cắt từ ảnh gốc khớp `preds.npz` của PyTorch.

`|prob_onnx − prob_preds| ≤ 1e-3` (`preds.npz` lưu fp16) và `pred_bin` trùng ≥ 99,99% pixel. Dùng mọi bundle trong
`CAAFSEG_MODEL_STORE` (mặc định `<repo>/models`) có `source_run` trỏ tới một run Local có `eval_ext-nsclc_<ckpt>/preds.npz`
(ca NSCLC) và — với bundle huấn luyện trên LUNA16 — `eval_test_<ckpt>/preds.npz` (ca LUNA16). Bỏ qua nếu chưa có bundle
(bundle xuất trên Colab bằng `notebooks/13_colab_export_bundle.ipynb`, cần torch).
"""
from __future__ import annotations

import numpy as np
import pytest
from conftest import REPO_ROOT
from golden_cases import find_bundles, luna16_cases, nsclc_cases

from caafseg.bundle import load_bundle
from caafseg.io import read_volume
from caafseg.preprocess import make_model_input

BUNDLES = find_bundles()


def _preds(run_dir, eval_name):
    p = run_dir / eval_name / "preds.npz"
    if not p.is_file():
        return None
    z = np.load(p)
    return {str(pid): i for i, pid in enumerate(z["patch_id"])}, z["prob"], z["pred_bin"]


@pytest.mark.skipif(not BUNDLES, reason="chưa có model bundle Local (models/<id>/<version>/)")
@pytest.mark.parametrize("bundle_dir", BUNDLES, ids=[f"{p.parent.name}@{p.name}" for p in BUNDLES])
def test_onnx_matches_torch_preds(bundle_dir):
    b = load_bundle(bundle_dir)
    run_dir = REPO_ROOT / b.meta["source_run"]
    ckpt = b.meta["ckpt"]
    jobs = [("nsclc", f"eval_ext-nsclc_{ckpt}", nsclc_cases)]
    if b.meta["train_dataset"] == "luna16":
        jobs.append(("luna16", f"eval_test_{ckpt}", luna16_cases))
    checked = 0
    for ds, eval_name, cases_fn in jobs:
        preds = _preds(run_dir, eval_name)
        cases = cases_fn()
        if preds is None or not cases:
            continue
        idx, prob_ref, bin_ref = preds
        for c in cases:
            x = make_model_input(read_volume(c["path"]).hu, c["zs"], c["cy"], c["cx"], b.prep)
            prob, _ = b.model.predict(x)
            rows = [idx[p] for p in c["patch_ids"]]
            ref = prob_ref[rows].astype(np.float32)
            assert np.abs(prob - ref).max() <= 1e-3, f"{c['case']}: max|Δprob| = {np.abs(prob - ref).max():.2e}"
            agree = ((prob >= b.threshold).astype(np.uint8) == bin_ref[rows]).mean()
            assert agree >= 0.9999, f"{c['case']}: pred_bin trùng {agree:.6f}"
            checked += 1
    if not checked:
        pytest.skip(f"{b.label}: thiếu preds.npz hoặc dữ liệu Local cho run {b.meta['source_run']}")
