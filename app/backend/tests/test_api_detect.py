"""SPECS §16.2 — REST API Detector (tương thích ngược):
`GET /info` (`detector_available`, `detector_model`), `GET /models` (`detectors` tách khỏi `bundles`),
`POST /studies/{id}/detect` (200 + gia hạn TTL, 503 khi không có Detector / đang bận, 400/404 sai `model`, log JSON không
PHI), `POST .../segmentations` với `seed_source` / `detector_model` và round-trip `export-package → import-package`
(kể cả gói cũ chưa có 2 trường), `POST /admin/reload-detect-registry` (tráo thành công, giữ bundle cũ khi bundle mới sai
SHA-256, 401/403). Dùng Detector ONNX tổng hợp của `detect_helpers` (nốt +400 HU, r = 4 mm)."""
from __future__ import annotations

import hashlib
import io
import json
import secrets
import zipfile

import numpy as np
import pytest

from conftest import API, upload, write_ct_nifti, write_dicom_series, zip_dir
from detect_helpers import (DET_ID, chest_phantom, detect_registry_entry, write_detect_registry,
                            write_detector_bundle)

pytest.importorskip("onnx")

CENTER = (40, 64, 70)
DET_LABEL = f"{DET_ID}@0.0.1"
TOKEN = secrets.token_hex(16)                                    # sinh lúc chạy, không mã hóa cứng


@pytest.fixture
def det_store(model_store):
    """MODEL_STORE của conftest (bundle phân đoạn tổng hợp) + Detector tổng hợp + `registry_detect.yaml` (production)."""
    d = write_detector_bundle(model_store)
    write_detect_registry(model_store / "registry_detect.yaml", [detect_registry_entry(d)])
    return model_store


@pytest.fixture
def det_client(det_store, api_factory):
    return api_factory(admin_token=TOKEN)


@pytest.fixture
def phantom_ct(tmp_path):
    hu = chest_phantom(centers_mm=(CENTER,))
    return write_ct_nifti(tmp_path / "phantom.nii.gz", hu, spacing_zyx=(1.0, 1.0, 1.0), origin=(-60.0, -70.0, -80.0))


def _study(client, path):
    return upload(client, path)["study_id"]


# ---------------------------------------------------------------------------
# info / models
# ---------------------------------------------------------------------------
def test_info_and_models_expose_detector(det_client):
    info = det_client.get(f"{API}/info").json()
    assert info["detector_available"] is True and info["detector_model"] == DET_LABEL
    assert info["model_ready"] is True and info["model"] == "caafseg-test-threshold@0.0.1"   # phân đoạn không đổi
    m = det_client.get(f"{API}/models").json()
    assert [b["label"] for b in m["bundles"]] == ["caafseg-test-threshold@0.0.1"]
    assert m["default_detector"] == DET_LABEL
    (d,) = m["detectors"]
    assert d == {"id": DET_ID, "version": "0.0.1", "label": DET_LABEL, "stage": "production", "sha256": d["sha256"],
                 "task": "detect", "is_default": True, "loaded": True}


def test_no_detector_graceful_degradation(api_factory, model_store, tmp_path, phantom_ct):
    """Không có registry_detect.yaml (MODEL_STORE tạm + DETECT_REGISTRY_PATH trỏ tệp không tồn tại): app vẫn khởi động,
    /readyz xanh, phân đoạn click chạy, /detect → 503 detector_unavailable."""
    c = api_factory(detect_registry_path=tmp_path / "khong_co" / "registry_detect.yaml")
    assert c.get("/readyz").status_code == 200
    info = c.get(f"{API}/info").json()
    assert info["detector_available"] is False and info["detector_model"] is None
    assert c.get(f"{API}/models").json()["detectors"] == []
    st = _study(c, phantom_ct)
    r = c.post(f"{API}/studies/{st}/detect")
    assert r.status_code == 503 and r.json()["error"]["code"] == "detector_unavailable"
    r = c.post(f"{API}/studies/{st}/segmentations", json={"click": dict(zip("zyx", CENTER))})
    assert r.status_code == 201 and r.json()["seed_source"] == "manual_click"


def test_detector_disabled_by_setting(det_store, api_factory, phantom_ct):
    c = api_factory(load_detector_on_startup=False)
    assert c.get(f"{API}/info").json()["detector_available"] is False
    st = _study(c, phantom_ct)
    assert c.post(f"{API}/studies/{st}/detect", json={}).status_code == 503


# ---------------------------------------------------------------------------
# POST /detect
# ---------------------------------------------------------------------------
def test_detect_returns_candidates_and_extends_ttl(det_client, phantom_ct):
    store = det_client.app.state.store
    now = [1_000_000.0]
    store.clock = lambda: now[0]
    st = _study(det_client, phantom_ct)
    exp0 = store.expires_at(store.get(st))
    now[0] += 600
    r = det_client.post(f"{API}/studies/{st}/detect")          # body tùy chọn
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == {"detector_model", "elapsed_s", "candidates", "flags", "min_score", "n_windows", "ran_on"}
    assert body["ran_on"] == "local"
    assert body["detector_model"] == DET_LABEL and body["min_score"] == 0.5 and body["n_windows"] == 4
    assert body["flags"] == [] and body["elapsed_s"] >= 0
    (c,) = body["candidates"]
    assert set(c) == {"cid", "zyx", "score", "diameter_mm"}
    assert c["cid"] == 1 and c["zyx"] == list(CENTER) and c["diameter_mm"] == pytest.approx(8.0)
    assert 0.5 <= c["score"] <= 1.0
    assert "X-Session-Expires-At" in r.headers
    assert store.expires_at(store.get(st)) > exp0                # TTL trượt đã gia hạn
    # detect không tạo / sửa phân đoạn nào (Z11)
    assert det_client.get(f"{API}/studies/{st}/segmentations").json()["segmentations"] == []


def test_detect_params_and_validation(det_client, phantom_ct):
    st = _study(det_client, phantom_ct)
    r = det_client.post(f"{API}/studies/{st}/detect", json={"min_score": 0.999, "max_candidates": 3})
    assert r.status_code == 200 and r.json()["candidates"] == [] and r.json()["min_score"] == 0.999
    r = det_client.post(f"{API}/studies/{st}/detect", json={"model": DET_LABEL, "max_candidates": 1})
    assert r.status_code == 200 and len(r.json()["candidates"]) == 1
    for bad in ({"max_candidates": 0}, {"max_candidates": 101}, {"min_score": 1.5}, {"khong_co": 1}):
        assert det_client.post(f"{API}/studies/{st}/detect", json=bad).status_code == 400, bad
    r = det_client.post(f"{API}/studies/{st}/detect", json={"model": "caafdet-khong-co@9.9.9"})
    assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"
    r = det_client.post(f"{API}/studies/{st}/detect", json={"model": "../../etc/passwd"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_model"
    assert det_client.post(f"{API}/studies/khong-co/detect").status_code == 404


def test_detect_busy_returns_503(det_client, phantom_ct):
    st = _study(det_client, phantom_ct)
    svc = det_client.app.state.detector
    with svc.running():
        r = det_client.post(f"{API}/studies/{st}/detect")
    assert r.status_code == 503 and r.json()["error"]["code"] == "detector_busy"
    assert r.headers.get("Retry-After") == "30"
    assert det_client.post(f"{API}/studies/{st}/detect").status_code == 200


def test_detect_logs_json_without_phi(det_client, tmp_path, log_lines):
    hu = chest_phantom(shape=(48, 128, 128), centers_mm=((24.0, 64.0, 70.0),))
    zp = zip_dir(write_dicom_series(tmp_path / "NGUYEN_VAN_A_1960" / "CT", hu, spacing_zyx=(1.0, 1.0, 1.0)),
                 tmp_path / "up.zip")
    with open(zp, "rb") as f:
        r = det_client.post(f"{API}/studies", files={"files": ("NGUYEN_VAN_A_1960_PHI-123456.zip", f)})
    assert r.status_code == 201, r.text
    st = r.json()["study_id"]
    r = det_client.post(f"{API}/studies/{st}/detect")
    assert r.status_code == 200 and len(r.json()["candidates"]) == 1
    recs = [json.loads(line) for line in log_lines.getvalue().splitlines() if line.strip()]
    det = [x for x in recs if x.get("event") == "detect"]
    assert len(det) == 1
    d = det[0]
    assert d["model"] == DET_LABEL and d["study"] == st[:8] and d["n_candidates"] == 1
    assert {"detect_s", "n_windows", "preprocess_s", "infer_s"} <= set(d["timings"])
    assert not ({"zyx", "candidates", "world_xyz"} & set(d))
    req = [x for x in recs if x.get("event") == "request" and x.get("route", "").endswith("/detect")]
    assert req and req[-1]["route"] == "/api/v1/studies/{study_id}/detect" and req[-1]["status"] == 200
    text = log_lines.getvalue()
    for secret in ("NGUYEN", "PHI-123456", "1960", "BI_MAT", "BENH", "20200101", "TESTCO", st):
        assert secret not in text, secret


def test_detect_progress_in_log(det_client, phantom_ct, log_lines):
    """Notebook 21 hiện phần trăm quét từ các dòng này: bắt đầu → 0% → … → 100% → xong, không quá 11 dòng tiến độ."""
    st = _study(det_client, phantom_ct)
    log_lines.truncate(0), log_lines.seek(0)
    n = det_client.post(f"{API}/studies/{st}/detect", json={}).json()["n_windows"]
    recs = [json.loads(line) for line in log_lines.getvalue().splitlines() if line.strip()]
    rows = [r for r in recs if str(r.get("event", "")).startswith("detect")]
    assert [rows[0]["event"], rows[-1]["event"]] == ["detect_started", "detect"]
    prog = [(r["done"], r["total"]) for r in rows[1:-1]]
    assert prog[0] == (0, n) and prog[-1] == (n, n) and prog == sorted(prog) and len(prog) <= 11


def test_detect_metrics(det_client, phantom_ct):
    st = _study(det_client, phantom_ct)
    det_client.post(f"{API}/studies/{st}/detect")
    text = det_client.get("/metrics").text
    assert f'caafseg_detector_info{{model_id="{DET_ID}",model_version="0.0.1"}} 1.0' in text
    assert f'caafseg_detections_total{{model_id="{DET_ID}",model_version="0.0.1",outcome="ok"}} 1.0' in text
    assert "caafseg_detect_seconds_count" in text


# ---------------------------------------------------------------------------
# seed_source / detector_model (Z11) + gói kết quả
# ---------------------------------------------------------------------------
def test_segmentation_seed_source_and_validation(det_client, phantom_ct):
    st = _study(det_client, phantom_ct)
    url = f"{API}/studies/{st}/segmentations"
    click = dict(zip("zyx", CENTER))
    r = det_client.post(url, json={"click": click})
    assert r.status_code == 201 and r.json()["seed_source"] == "manual_click" and r.json()["detector_model"] is None
    r = det_client.post(url, json={"click": click, "seed_source": "auto_detect", "detector_model": DET_LABEL})
    assert r.status_code == 201
    assert r.json()["seed_source"] == "auto_detect" and r.json()["detector_model"] == DET_LABEL
    r = det_client.post(url, json={"click": click, "seed_source": "auto_detect"})   # bỏ trống → Detector đang phục vụ
    assert r.status_code == 201 and r.json()["detector_model"] == DET_LABEL
    for bad in ({"seed_source": "manual_click", "detector_model": DET_LABEL},
                {"seed_source": "auto_detect", "detector_model": "khong hop le"},
                {"seed_source": "tu_dong"}):
        assert det_client.post(url, json={"click": click, **bad}).status_code == 400, bad
    r = det_client.post(f"{url}/manual", json={"slices": {"40": [128 * 64, 128 * 64]}})
    assert r.status_code == 201 and r.json()["seed_source"] is None and r.json()["detector_model"] is None
    lst = det_client.get(url).json()["segmentations"]
    assert [(s["sid"], s["seed_source"]) for s in lst] == [("s001", "manual_click"), ("s002", "auto_detect"),
                                                          ("s003", "auto_detect"), ("s004", None)]


def test_auto_detect_flow_and_package_roundtrip(det_client, phantom_ct):
    """detect → chọn ứng viên #1 → segment `auto_detect` → sửa (ai_edited giữ nguồn) → export-package → DELETE →
    import-package: `seed_source` + `detector_model` bảo toàn trong `package.json` và bản ghi đọc lại."""
    st = _study(det_client, phantom_ct)
    cand = det_client.post(f"{API}/studies/{st}/detect").json()
    z, y, x = cand["candidates"][0]["zyx"]
    url = f"{API}/studies/{st}/segmentations"
    r = det_client.post(url, json={"click": {"z": z, "y": y, "x": x}, "seed_source": "auto_detect",
                                   "detector_model": cand["detector_model"]})
    assert r.status_code == 201, r.text
    seg = r.json()
    assert seg["click_zyx"] == [z, y, x]
    assert det_client.post(url, json={"click": {"z": z, "y": y, "x": x}}).status_code == 201
    from caafseg.edit import rle_encode

    m = np.zeros((128, 128), np.uint8)
    m[60:68, 66:74] = 1
    r = det_client.patch(f"{url}/{seg['sid']}", json={"base_revision": 1, "slices": {str(z): rle_encode(m)}})
    assert r.status_code == 200 and r.json()["origin"] == "ai_edited"
    assert r.json()["seed_source"] == "auto_detect" and r.json()["detector_model"] == DET_LABEL
    data = det_client.get(f"{API}/studies/{st}/export-package").content
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        man = json.loads(zf.read("package.json"))
    entries = {e["sid"]: e for e in man["segmentations"]}
    assert entries["s001"]["seed_source"] == "auto_detect" and entries["s001"]["detector_model"] == DET_LABEL
    assert entries["s002"]["seed_source"] == "manual_click" and entries["s002"]["detector_model"] is None
    assert det_client.delete(f"{API}/studies/{st}").status_code == 204
    r = det_client.post(f"{API}/studies/import-package", files={"file": ("goi.zip", data)})
    assert r.status_code == 201, r.text
    back = {s["sid"]: s for s in r.json()["segmentations"]}
    assert back["s001"]["seed_source"] == "auto_detect" and back["s001"]["detector_model"] == DET_LABEL
    assert back["s001"]["origin"] == "ai_edited" and back["s001"]["provenance_verified"] is False
    assert back["s002"]["seed_source"] == "manual_click" and back["s002"]["detector_model"] is None


def test_old_package_without_seed_fields_still_imports(det_client, phantom_ct):
    """Gói xuất trước Phase 16 (không có `seed_source` / `detector_model` trong package.json) vẫn nạp được; mặt nạ AI
    nhận `manual_click`."""

    st = _study(det_client, phantom_ct)
    url = f"{API}/studies/{st}/segmentations"
    assert det_client.post(url, json={"click": dict(zip("zyx", CENTER))}).status_code == 201
    data = det_client.get(f"{API}/studies/{st}/export-package").content
    src = zipfile.ZipFile(io.BytesIO(data))
    man = json.loads(src.read("package.json"))
    for e in man["segmentations"]:
        e.pop("seed_source")
        e.pop("detector_model")
    man_bytes = json.dumps(man, ensure_ascii=False, indent=2).encode("utf-8")
    sums = src.read("SHA256SUMS").decode("ascii").splitlines()
    sums = [(hashlib.sha256(man_bytes).hexdigest() + "  package.json") if ln.endswith("  package.json") else ln
            for ln in sums]
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as zf:
        for info in src.infolist():
            if info.filename == "package.json":
                zf.writestr(info, man_bytes, compress_type=zipfile.ZIP_DEFLATED)
            elif info.filename == "SHA256SUMS":
                zf.writestr(info, ("\n".join(sums) + "\n").encode("ascii"), compress_type=zipfile.ZIP_DEFLATED)
            else:
                zf.writestr(info, src.read(info.filename), compress_type=info.compress_type)
    r = det_client.post(f"{API}/studies/import-package", files={"file": ("goi_cu.zip", out.getvalue())})
    assert r.status_code == 201, r.text
    (s,) = r.json()["segmentations"]
    assert s["origin"] == "ai" and s["seed_source"] == "manual_click" and s["detector_model"] is None


# ---------------------------------------------------------------------------
# POST /admin/reload-detect-registry
# ---------------------------------------------------------------------------
def test_reload_requires_admin_token(det_store, api_factory):
    c = api_factory()                                              # ADMIN_TOKEN không đặt
    r = c.post(f"{API}/admin/reload-detect-registry")
    assert r.status_code == 403 and r.json()["error"]["code"] == "admin_disabled"
    c2 = api_factory(admin_token=TOKEN)
    for hdr in ({}, {"Authorization": "Bearer sai-token"}, {"Authorization": TOKEN}):
        r = c2.post(f"{API}/admin/reload-detect-registry", headers=hdr)
        assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized", hdr


def test_reload_swaps_and_keeps_old_on_bad_sha(det_client, det_store, phantom_ct):
    auth = {"Authorization": f"Bearer {TOKEN}"}
    reg = det_store / "registry_detect.yaml"
    old_dir = det_store / DET_ID / "0.0.1"
    # (1) không đổi registry → nạp lại cùng bundle (vẫn kiểm SHA-256 + tự kiểm)
    r = det_client.post(f"{API}/admin/reload-detect-registry", headers=auth)
    assert r.status_code == 200 and r.json() == {"swapped": True, "detector_model": DET_LABEL,
                                                 "previous_model": DET_LABEL, "error": None}
    # (2) bundle mới 0.0.2 hợp lệ → tráo
    new_dir = write_detector_bundle(det_store, version="0.0.2")
    write_detect_registry(reg, [detect_registry_entry(old_dir, "archived"), detect_registry_entry(new_dir)])
    r = det_client.post(f"{API}/admin/reload-detect-registry", headers=auth)
    assert r.json()["swapped"] is True and r.json()["detector_model"] == f"{DET_ID}@0.0.2"
    assert det_client.get(f"{API}/info").json()["detector_model"] == f"{DET_ID}@0.0.2"
    m = det_client.get(f"{API}/models").json()
    assert {d["label"]: d["is_default"] for d in m["detectors"]} == {DET_LABEL: False, f"{DET_ID}@0.0.2": True}
    # (3) bundle 0.0.3 bị sửa một byte sau khi niêm phong → SHA-256 sai → giữ 0.0.2
    bad_dir = write_detector_bundle(det_store, version="0.0.3")
    entry = detect_registry_entry(bad_dir)
    with open(bad_dir / "model.onnx", "ab") as fh:
        fh.write(b"\0")
    write_detect_registry(reg, [detect_registry_entry(new_dir, "archived"), entry])
    r = det_client.post(f"{API}/admin/reload-detect-registry", headers=auth)
    assert r.status_code == 200
    assert r.json() == {"swapped": False, "detector_model": f"{DET_ID}@0.0.2", "previous_model": f"{DET_ID}@0.0.2",
                        "error": "DetectorError"}
    assert det_client.get(f"{API}/info").json()["detector_model"] == f"{DET_ID}@0.0.2"
    # (4) registry hỏng (2 production) → giữ 0.0.2; detect vẫn chạy bằng bundle cũ
    write_detect_registry(reg, [detect_registry_entry(new_dir), detect_registry_entry(old_dir)])
    assert det_client.post(f"{API}/admin/reload-detect-registry", headers=auth).json()["swapped"] is False
    st = _study(det_client, phantom_ct)
    r = det_client.post(f"{API}/studies/{st}/detect")
    assert r.status_code == 200 and r.json()["detector_model"] == f"{DET_ID}@0.0.2"
    assert r.json()["candidates"][0]["zyx"] == list(CENTER)
