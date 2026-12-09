"""Bundle & registry: bundle do `src.export_bundle` ghi được `caafseg.bundle` nạp; phát hiện sửa đổi; từ chối phiên bản lạ."""
from __future__ import annotations

import numpy as np
import pytest
import yaml
from conftest import bundle_meta, write_registry, write_test_bundle

from caafseg.bundle import (
    BundleError,
    bundle_digest,
    load_bundle,
    load_model,
    resolve_model,
    validate_registry,
    verify_bundle,
)
from caafseg.runtime import OnnxModel


def test_roundtrip_with_export_helpers(tmp_path):
    d = write_test_bundle(tmp_path)
    b = load_bundle(d)
    assert b.label == "caafseg-test-threshold@0.0.1" and b.threshold == 0.5
    assert b.prep.patch_size == 64 and b.prep.hu_window == (-1000.0, 400.0)
    assert b.meta["interface"]["interface_version"] == 1 and b.max_batch == 8
    assert b.digest == bundle_digest(d)


def test_tamper_detected(tmp_path):
    d = write_test_bundle(tmp_path)
    with open(d / "model.onnx", "ab") as fh:
        fh.write(b"\0")
    assert verify_bundle(d) == {"model.onnx": "SHA-256 không khớp"}
    with pytest.raises(BundleError, match="không toàn vẹn"):
        load_bundle(d)


def test_extra_and_missing_files(tmp_path):
    d = write_test_bundle(tmp_path)
    (d / "lạ.txt").write_text("x", encoding="utf-8")
    assert "lạ.txt" in verify_bundle(d)
    (d / "lạ.txt").unlink()
    (d / "bundle.yaml").unlink()
    assert verify_bundle(d)["bundle.yaml"] == "thiếu tệp"


def test_registry_sha_mismatch(tmp_path):
    d = write_test_bundle(tmp_path)
    with pytest.raises(BundleError, match="khác registry"):
        load_bundle(d, expected_sha256="0" * 64)


@pytest.mark.parametrize("block,key,val,msg", [
    ("interface", "interface_version", 2, "interface_version"),
    ("preprocessing", "preproc_version", 9, "preproc_version"),
    ("preprocessing", "resample_mm", 1.0, "resample_mm"),
    ("preprocessing", "center_mode", "2d", "center_mode"),
])
def test_unsupported_versions_rejected(tmp_path, block, key, val, msg):
    meta = bundle_meta()
    meta[block][key] = val
    d = write_test_bundle(tmp_path, meta=meta)
    with pytest.raises(BundleError, match=msg):
        load_bundle(d)


def test_bad_semver_rejected(tmp_path):
    d = write_test_bundle(tmp_path, version="1.0", meta=bundle_meta(version="1.0"))
    with pytest.raises(BundleError, match="semver"):
        load_bundle(d)


def test_registry_validation():
    ok = {"id": "a", "version": "1.0.0", "uri": "file://a/1.0.0", "sha256": "a" * 64, "stage": "production"}
    assert validate_registry([ok], require_production=True) == []
    assert validate_registry([ok, {**ok, "version": "1.0.1"}])          # 2 production
    assert validate_registry([{**ok, "stage": "beta"}])
    assert validate_registry([{**ok, "uri": "s3://x"}])
    assert validate_registry([{**ok, "stage": "candidate"}], require_production=True)
    assert validate_registry([ok, ok])                                    # trùng id@version


def test_resolve_production_and_explicit(model_store, tmp_path):
    b = load_model(model_store)
    assert b.label == "caafseg-test-threshold@0.0.1"
    assert load_model(model_store, "caafseg-test-threshold@0.0.1").digest == b.digest
    path, sha = resolve_model(model_store, str(b.path))
    assert path == b.path and sha is None
    with pytest.raises(BundleError, match="id@version"):
        resolve_model(model_store, "khong-co-version")


def test_no_production_raises(tmp_path):
    d = write_test_bundle(tmp_path)
    write_registry(tmp_path, [{"id": "caafseg-test-threshold", "version": "0.0.1", "uri": "file://caafseg-test-threshold/0.0.1",
                               "sha256": bundle_digest(d), "stage": "candidate"}])
    with pytest.raises(BundleError, match="production"):
        load_model(tmp_path)


def test_file_uri_absolute(tmp_path):
    d = write_test_bundle(tmp_path / "store")
    write_registry(tmp_path, [{"id": "x", "version": "0.0.1", "uri": d.resolve().as_uri(), "sha256": bundle_digest(d),
                               "stage": "production"}])
    assert load_model(tmp_path).path.resolve() == d.resolve()


def test_runtime_batches_and_env(tmp_path, monkeypatch, bundle):
    x = np.random.default_rng(0).random((19, 1, 64, 64), dtype=np.float32)
    p_all, w = bundle.model.predict(x)
    assert p_all.shape == (19, 64, 64) and w.shape == (19, 2) and np.allclose(w, [0.3, 0.7])
    monkeypatch.setenv("MAX_BATCH", "3")
    m3 = OnnxModel(bundle.path / "model.onnx", max_batch=8)
    p3, _ = m3.predict(x)
    assert m3.max_batch == 3 and m3.n_runs == 7 and np.array_equal(p3, p_all)
    monkeypatch.setenv("ORT_NUM_THREADS", "1")
    assert OnnxModel(bundle.path / "model.onnx").num_threads == 1
    with pytest.raises(ValueError):
        bundle.model.predict(x[:, 0])


def test_bundle_yaml_has_required_blocks(tmp_path):
    meta = yaml.safe_load((write_test_bundle(tmp_path) / "bundle.yaml").read_text(encoding="utf-8"))
    for k in ("id", "version", "created", "git_commit", "source_run", "ckpt", "train_dataset", "license",
              "intended_use", "disclaimer", "interface", "preprocessing", "postprocessing", "metrics", "domain", "runtime"):
        assert k in meta, k
    assert meta["preprocessing"]["preproc_version"] == 1 and "orientation" in meta["preprocessing"]
