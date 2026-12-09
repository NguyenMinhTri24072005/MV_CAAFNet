"""API — giới hạn & an toàn (`12.1`, SPECS §12.2, §13.5; OPEN_ISSUES Y13, Y14, Y18): giới hạn tải lên `413`, zip-slip /
zip bomb, TTL trượt, `MAX_SESSIONS`, dọn phiên khi khởi động, log JSON không PHI / không tên tệp gốc / không ghi chú."""
from __future__ import annotations

import io
import json
import zipfile

import numpy as np

from conftest import API, sphere_volume, upload, write_ct_nifti, write_dicom_series, zip_dir


def test_upload_size_limit(api_factory, ct_case, tmp_path):
    path, _, _ = ct_case
    c = api_factory(max_upload_mb=0.01)                           # ~10 KiB (+1 MiB overhead multipart)
    big = tmp_path / "big.nii"
    big.write_bytes(b"\x00" * (2 * 1024 ** 2))
    r = upload(c, big, expect=413)
    assert r["error"]["code"] == "too_large"
    # vượt giới hạn tệp nhưng không vượt ngưỡng thân request → bị chặn khi chép từng byte
    mid = tmp_path / "mid.nii"
    mid.write_bytes(b"\x00" * (200 * 1024))
    assert upload(c, mid, expect=413)["error"]["code"] == "too_large"
    assert c.app.state.store.count() == 0


def test_slice_limit(api_factory, tmp_path):
    c = api_factory(max_slices=10)
    hu, _ = sphere_volume(shape=(12, 64, 64), centers=((6, 32, 32),))
    r = upload(c, write_ct_nifti(tmp_path / "a.nii.gz", hu), expect=413)
    assert r["error"]["code"] == "too_large"                       # từ header NIfTI, trước khi giải nén


def test_zip_slip_and_bomb(client, tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../../evil.dcm", b"x" * 10)
    r = client.post(f"{API}/studies", files={"files": ("x.zip", buf.getvalue())})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_image"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("a.dcm", b"\x00" * (40 * 1024 ** 2))
    r = client.post(f"{API}/studies", files={"files": ("x.zip", buf.getvalue())})
    assert r.status_code == 413 and r.json()["error"]["code"] == "too_large"
    assert not any((tmp_path / "sessions" / "_uploads").iterdir())          # thư mục tải lên tạm đã xóa


def test_sliding_ttl_and_expiry(client, ct_case, tmp_path):
    path, _, _ = ct_case
    store = client.app.state.store
    now = [1_000_000.0]
    store.clock = lambda: now[0]
    sid = upload(client, path)["study_id"]
    exp0 = client.get(f"{API}/studies/{sid}").json()["expires_at"]
    now[0] += 50 * 60                                             # 50 phút
    r = client.get(f"{API}/studies/{sid}/slices/3")               # hoạt động → gia hạn
    assert r.status_code == 200 and r.headers["x-session-expires-at"] > exp0
    now[0] += 50 * 60                                             # 100 phút kể từ tạo, 50 phút từ lần cuối
    assert client.get(f"{API}/studies/{sid}").status_code == 200
    now[0] += 61 * 60
    assert client.get(f"{API}/studies/{sid}").status_code == 404
    assert not (tmp_path / "sessions" / sid).exists()
    assert store.count() == 0


def test_max_sessions(api_factory, ct_case):
    path, _, _ = ct_case
    c = api_factory(max_sessions=2)
    a = upload(c, path)["study_id"]
    upload(c, path)
    r = upload(c, path, expect=503)
    assert r["error"]["code"] == "too_many_sessions"
    c.delete(f"{API}/studies/{a}")
    upload(c, path)


def test_startup_cleanup_only_owned_dirs(api_factory, tmp_path):
    root = tmp_path / "sessions"
    (root / ("ab" * 16)).mkdir(parents=True)
    (root / "_uploads" / "x").mkdir(parents=True)
    (root / "khong_phai_phien").mkdir()
    (root / "ghi_chu.txt").write_text("giữ", encoding="utf-8")
    api_factory()
    assert not (root / ("ab" * 16)).exists() and not (root / "_uploads" / "x").exists()
    assert (root / "khong_phai_phien").is_dir() and (root / "ghi_chu.txt").is_file()


def test_logs_are_json_without_phi(client, tmp_path, log_lines):
    hu, mask = sphere_volume(shape=(16, 72, 72), centers=((8, 36, 36),))
    zp = zip_dir(write_dicom_series(tmp_path / "NGUYEN_VAN_A_1960" / "CT", hu), tmp_path / "up.zip")
    r = client.post(f"{API}/studies", files={"files": ("NGUYEN_VAN_A_1960_PHI-123456.zip", open(zp, "rb"))},
                    headers={"X-Request-ID": "req-abc-123"})
    assert r.status_code == 201 and r.headers["x-request-id"] == "req-abc-123"
    st = r.json()["study_id"]
    note = "BN Trần Thị B, sinh 01/02/1950"
    from caafseg.edit import rle_encode

    client.post(f"{API}/studies/{st}/segmentations/manual",
                json={"slices": {"8": rle_encode(mask[8])}, "note": note})
    client.patch(f"{API}/studies/{st}/segmentations/s001", json={"base_revision": 1, "note": note + " (sửa)"})
    client.post(f"{API}/studies/{st}/segmentations/manual", json={"slices": {"8": [1]}, "note": note})   # lỗi 400
    client.post(f"{API}/studies/{st}/segmentations", json={"click": {"z": 8, "y": 36, "x": 36}})
    client.get(f"{API}/studies/{st}/export-package")
    text = log_lines.getvalue()
    lines = [json.loads(line) for line in text.splitlines() if line.strip()]
    assert lines and all({"ts", "level", "request_id", "msg"} <= set(d) for d in lines)
    req = [d for d in lines if d.get("event") == "request"]
    assert any(d["request_id"] == "req-abc-123" and d["route"] == "/api/v1/studies" and d["status"] == 201
               for d in req)
    assert any(d["route"] == "/api/v1/studies/{study_id}/segmentations/{sid}" for d in req)   # mẫu, không phải id
    for secret in ("NGUYEN", "PHI-123456", "1960", "BI_MAT", "BENH", "20200101", "Trần", "1950", "TESTCO",
                   "B30f", st):
        assert secret not in text, secret
    # thông điệp lỗi trả về cũng không lặp lại ghi chú
    r = client.post(f"{API}/studies/{st}/segmentations/manual", json={"slices": {"8": [1]}, "note": note})
    assert note not in r.text and "1950" not in r.text


def test_cors_only_configured_origin(api_factory):
    c = api_factory(cors_origins="http://localhost:3000")
    ok = c.options(f"{API}/info", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
    bad = c.get(f"{API}/info", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in bad.headers
