"""`src.export_bundle` (SPECS §11.2): hàm không cần torch chạy Local; xuất ONNX + parity thật cần torch/onnx/onnxruntime
(tự bỏ qua ở Local, chạy trên Colab). Bundle ghi ra phải được `caafseg.bundle` (app/backend) nạp và kiểm toàn vẹn.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "app" / "backend"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from src import export_bundle as eb  # noqa: E402


def test_parser_8_args_and_defaults():
    p = eb.build_parser()
    flags = [a.option_strings[0] for a in p._actions if a.option_strings and a.dest != "help"]
    assert flags == ["--run-dir", "--ckpt", "--version", "--bundle-id", "--out-dir", "--opset", "--parity-data",
                     "--parity-n"]
    a = p.parse_args(["--run-dir", "x", "--version", "1.0.0"])
    assert (a.ckpt, a.out_dir, a.opset, a.parity_data, a.parity_n) == (
        "last", "models", 17, "data/processed/nsclc/test.h5", 256)


def test_config_stem_and_bundle_id(tmp_path):
    run = tmp_path / "caaf_hausdorff_s42__imp-karimi-aug-cos"
    run.mkdir()
    assert eb.config_stem(run) == "caaf_hausdorff"
    (run / "overrides.json").write_text(json.dumps({"config": "configs/baseline_resunetpp.yaml"}), encoding="utf-8")
    assert eb.config_stem(run) == "baseline_resunetpp"
    assert eb.default_bundle_id("lidc", "caaf_hausdorff") == "caafseg-lidc-caaf_hausdorff"
    assert eb.ID_RE.match("caafseg-lidc-caaf_hausdorff") and not eb.ID_RE.match("Caaf Seg")


def test_parity_gate():
    a = np.random.default_rng(0).random((4, 1, 8, 8), dtype=np.float32)
    assert eb.PARITY_MAX_ABS == 1e-3 and eb.PARITY_MIN_AGREE == 0.9999
    s = eb.parity_stats(a, a + 5e-5)
    assert s["max_abs_diff"] == pytest.approx(5e-5, rel=1e-3) and eb.parity_ok(s)
    far = np.where(a < 0.5, a * 0.9, 0.55 + a * 0.4).astype(np.float32)   # cách ngưỡng 0,5 → nhị phân không đổi
    assert eb.parity_ok(eb.parity_stats(far, far + 1.1e-4))        # ca caaf_laplacian thực đo (Y20) nay đạt
    assert eb.parity_ok(eb.parity_stats(far, far + 9e-4))
    s = eb.parity_stats(far, far + 2e-3)
    assert s["bin_agree"] == 1.0 and not eb.parity_ok(s)           # vượt ngưỡng xác suất dù mặt nạ trùng
    flip = a.copy()
    flip[:, :, :1, :1] = np.where(flip[:, :, :1, :1] >= 0.5, 0.0, 1.0)   # lật nhị phân 4/256 pixel
    s = eb.parity_stats(a, flip, 0.5)
    assert s["bin_agree"] == pytest.approx(1 - 4 / 256) and not eb.parity_ok(s)
    assert not eb.parity_ok({**eb.parity_stats(a, a), "bin_agree": 0.999})
    with pytest.raises(ValueError):
        eb.parity_stats(a, a[:2])


def test_preprocessing_block_from_data_yaml():
    b = eb.preprocessing_block()
    assert b["preproc_version"] == 1 and b["patch_size"] == 64 and b["hu_window"] == [-1000, 400]
    assert b["hu_floor"] == -1000 and b["pad_value_hu"] == -1000 and b["resample_mm"] is None and b["center_mode"] == "3d"


def test_collect_eval_and_domain(tmp_path):
    run = tmp_path / "run"
    for name, ds in (("eval_test_last", "luna16"), ("eval_ext-nsclc_last", "nsclc"), ("eval_test_best", "luna16")):
        (run / name).mkdir(parents=True)
        (run / name / "results.json").write_text(json.dumps(
            {"dataset": ds, "split": "test", "metrics": {"dice": {"mean": 80.0}},
             "summary": {"dice_patient_mean": 70.0, "dice_global": 75.0, "n_patients": 66}}), encoding="utf-8")
    metrics, dirs = eb.collect_eval(run, "last")
    assert sorted(metrics) == ["eval_ext-nsclc_last", "eval_test_last"] and len(dirs) == 2
    assert metrics["eval_ext-nsclc_last"]["dice_patient_mean"] == 70.0
    (tmp_path / "nsclc").mkdir()
    (tmp_path / "nsclc" / "patches.csv").write_text("spacing_x,spacing_y\n0.6,0.6\n0.9,0.9\n", encoding="utf-8")
    dom = eb.domain_block(tmp_path / "nsclc" / "test.h5")
    assert dom["spacing_yx_mm"] == [0.6, 0.9] and dom["diameter_mm"] == [0.0, 30.0]
    assert eb.domain_block(None)["spacing_yx_mm"] is None


def test_written_bundle_loads_in_caafseg(tmp_path):
    pytest.importorskip("SimpleITK")
    from caafseg.bundle import bundle_digest, load_bundle, verify_bundle

    run = tmp_path / "experiments" / "luna16" / "baseline_resunetpp_s42"
    (run / "eval_test_last").mkdir(parents=True)
    (run / "eval_test_last" / "results.json").write_text(json.dumps({"dataset": "luna16", "summary": {}}), encoding="utf-8")
    (run / "config_resolved.yaml").write_text("dataset: luna16\n", encoding="utf-8")
    cfg = {"dataset": "luna16", "seed": 42, "model": {"name": "resunetpp"}, "aaf": {"mode": "adaptive"},
           "loss": {"name": "dice"}, "eval": {"threshold": 0.5}}
    bdir = tmp_path / "bundle"
    bdir.mkdir()
    (bdir / "model.onnx").write_bytes(b"onnx-gia")              # chỉ kiểm toàn vẹn, không chạy
    (bdir / "weights.pt").write_bytes(b"pt-gia")
    metrics, dirs = eb.collect_eval(run, "last")
    meta = eb.build_bundle_meta(bundle_id="caafseg-luna16-baseline_resunetpp", version="0.1.0", run_dir=run, ckpt="last",
                                cfg=cfg, git_commit="a" * 40, opset=17, parity={"passed": True}, latency_ms=None,
                                metrics=metrics, domain=eb.domain_block(None), preprocessing=eb.preprocessing_block())
    digest = eb.write_bundle_files(bdir, meta, run, dirs)
    assert verify_bundle(bdir) == {}
    b = load_bundle(bdir, expected_sha256=digest)
    assert b.digest == digest == bundle_digest(bdir) and b.label == "caafseg-luna16-baseline_resunetpp@0.1.0"
    sums = (bdir / "SHA256SUMS").read_text(encoding="utf-8").split("\n")
    assert [ln.split("  ")[1] for ln in sums if ln] == sorted(
        ["bundle.yaml", "config_resolved.yaml", "eval/eval_test_last/results.json", "model.onnx", "weights.pt"])
    line = eb.registry_line(meta, digest)
    entry = yaml.safe_load(line)[0]
    assert entry == {"id": "caafseg-luna16-baseline_resunetpp", "version": "0.1.0",
                     "uri": "file://caafseg-luna16-baseline_resunetpp/0.1.0", "sha256": digest, "stage": "candidate"}


def test_export_rejects_bad_version(tmp_path):
    with pytest.raises(ValueError, match="semver"):
        eb.export_bundle(tmp_path, "1.0")
    assert eb.main(["--run-dir", str(tmp_path), "--version", "v1"]) == 1


def test_export_end_to_end_with_torch(tmp_path):
    """Run giả (trọng số khởi tạo ngẫu nhiên) → bundle ONNX qua cổng parity; cần torch + onnx + onnxruntime (Colab)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    h5py = pytest.importorskip("h5py")
    from src.models import build_model
    from src.utils import load_config

    cfg = load_config(ROOT / "configs" / "baseline_resunetpp.yaml")
    cfg["dataset"] = "luna16"
    run = tmp_path / "luna16" / "baseline_resunetpp_s42"
    run.mkdir(parents=True)
    (run / "config_resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    torch.manual_seed(0)
    torch.save({"model": build_model(cfg).state_dict(), "epoch": 1}, run / "last.pt")
    data = tmp_path / "nsclc" / "test.h5"
    data.parent.mkdir()
    with h5py.File(data, "w") as f:
        f["image"] = np.random.default_rng(0).random((12, 1, 64, 64), dtype=np.float32)
    res = eb.export_bundle(run, "0.0.1", out_dir=tmp_path / "models", parity_data=data, parity_n=12)
    assert res["parity"]["passed"] and res["parity"]["max_abs_diff"] <= eb.PARITY_MAX_ABS
    from caafseg.bundle import load_bundle

    b = load_bundle(res["bundle_dir"], expected_sha256=res["sha256"])
    p, w = b.model.predict(np.random.default_rng(1).random((3, 1, 64, 64), dtype=np.float32))
    assert p.shape == (3, 64, 64) and w.shape == (3, 2)
    with pytest.raises(FileExistsError):
        eb.export_bundle(run, "0.0.1", out_dir=tmp_path / "models", parity_data=data, parity_n=4)
