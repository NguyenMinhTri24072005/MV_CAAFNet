"""API luồng cơ bản (SPECS §12.2, `12.1`): health/info/models/metrics, tải ảnh 3 định dạng, lát PNG + HU, segment AI,
xuất lẻ, xóa phiên, hợp đồng OpenAPI."""
from __future__ import annotations

import io

import numpy as np
import pytest
import SimpleITK as sitk

from caafseg.edit import slices_to_mask
from conftest import API, upload, write_dicom_series, zip_dir


def test_health_info_models_metrics(client):
    assert client.get("/healthz").json() == {"status": "ok", "model": None}
    r = client.get("/readyz")
    assert r.status_code == 200 and r.json()["model"] == "caafseg-test-threshold@0.0.1"
    info = client.get(f"{API}/info").json()
    assert info["model"] == "caafseg-test-threshold@0.0.1" and info["model_ready"]
    assert "không dùng cho chẩn đoán" in info["disclaimer"]
    assert info["measure_version"] == 1 and info["package_schema_version"] == 1
    assert info["limits"]["max_slices"] == 1500 and info["limits"]["note_max_chars"] == 500
    assert info["model_card"]["threshold"] == 0.5
    models = client.get(f"{API}/models").json()
    assert models["default"] == "caafseg-test-threshold@0.0.1"
    assert models["bundles"][0]["stage"] == "production" and models["bundles"][0]["loaded"]
    assert "uri" not in models["bundles"][0]                          # không lộ đường dẫn máy chủ
    r = client.get("/metrics")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    text = r.text
    assert 'caafseg_http_requests_total{method="GET",route="/api/v1/info",status="200"} 1.0' in text
    assert 'caafseg_model_info{model_id="caafseg-test-threshold",model_version="0.0.1"} 1.0' in text
    assert "caafseg_active_sessions" in text


def test_not_ready_without_model(api_factory, tmp_path):
    c = api_factory(model_store=tmp_path / "empty", registry_path=tmp_path / "none.yaml")
    assert c.get("/healthz").status_code == 200
    assert c.get("/readyz").status_code == 503
    assert c.get(f"{API}/info").json()["model_ready"] is False


def test_openapi_contract(client):
    spec = client.get(f"{API}/openapi.json").json()
    paths = spec["paths"]
    want = {
        "/healthz": {"get"}, "/readyz": {"get"}, "/metrics": {"get"}, f"{API}/info": {"get"}, f"{API}/models": {"get"},
        f"{API}/studies": {"post"}, f"{API}/studies/import-package": {"post"},
        f"{API}/studies/{{study_id}}": {"get", "delete"},
        f"{API}/studies/{{study_id}}/slices/{{z}}": {"get"}, f"{API}/studies/{{study_id}}/slices/{{z}}/hu": {"get"},
        f"{API}/studies/{{study_id}}/segmentations": {"get", "post"},
        f"{API}/studies/{{study_id}}/segmentations/manual": {"post"},
        f"{API}/studies/{{study_id}}/segmentations/import": {"post"},
        f"{API}/studies/{{study_id}}/segmentations/{{sid}}": {"get", "patch", "delete"},
        f"{API}/studies/{{study_id}}/segmentations/{{sid}}/export": {"get"},
        f"{API}/studies/{{study_id}}/export-package": {"get"},
    }
    for p, methods in want.items():
        assert p in paths, p
        assert methods <= set(paths[p]), (p, set(paths[p]))
    assert "/api/v1/admin/reload-registry" not in paths                # tác vụ vận hành, ẩn khỏi hợp đồng (20.3)
    for name in ("SegmentRequest", "PatchRequest", "ManualRequest", "SegmentationDetail", "StudyCreated",
                 "Measurements", "ErrorResponse"):
        assert name in spec["components"]["schemas"], name


def test_openapi_json_up_to_date():
    from caafseg_api.openapi_export import OUT, render

    assert OUT.is_file(), "chưa xuất openapi.json — chạy: uv run python -m caafseg_api.openapi_export"
    assert OUT.read_text(encoding="utf-8") == render(), \
        "openapi.json lệch schema — chạy lại: uv run python -m caafseg_api.openapi_export"


def test_upload_nifti_slices_hu(client, ct_case):
    path, hu, _ = ct_case
    st = upload(client, path)
    assert st["kind"] == "ct" and st["shape_zyx"] == list(hu.shape)
    assert st["spacing_zyx_mm"] == pytest.approx([1.0, 0.7, 0.7], abs=1e-6)
    assert st["origin_xyz_mm"] == pytest.approx([-20.0, -30.0, -40.0]) and st["source_format"] == "nifti"
    assert st["segmentations"] == [] and st["warnings"] == [] and st["session_ttl_min"] == 60
    sid = st["study_id"]
    r = client.get(f"{API}/studies/{sid}/slices/20?window=lung")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert r.headers["x-session-expires-at"].endswith("Z")
    from PIL import Image

    img = Image.open(io.BytesIO(r.content))
    assert img.mode == "L" and img.size == (hu.shape[2], hu.shape[1])          # 1 pixel = 1 voxel
    arr = np.asarray(img)
    assert arr[48, 48] > arr[10, 10]                                          # mô mềm sáng hơn nhu mô phổi
    r2 = client.get(f"{API}/studies/{sid}/slices/20", params={"window": "custom", "wl": 0, "ww": 2})
    assert np.asarray(Image.open(io.BytesIO(r2.content)))[48, 48] == 127
    assert client.get(f"{API}/studies/{sid}/slices/20?window=custom").status_code == 400
    r = client.get(f"{API}/studies/{sid}/slices/20/hu")
    assert r.headers["x-slice-shape"] == f"{hu.shape[1]},{hu.shape[2]}" and r.headers["x-dtype"] == "int16-le"
    assert np.array_equal(np.frombuffer(r.content, "<i2").reshape(hu.shape[1:]), hu[20])
    assert client.get(f"{API}/studies/{sid}/slices/{hu.shape[0]}").status_code == 404
    assert client.get(f"{API}/studies/{sid}/slices/-1/hu").status_code == 404
    info = client.get(f"{API}/studies/{sid}").json()
    assert info["study_id"] == sid and info["kind"] == "ct"


def test_upload_dicom_zip_and_mhd(client, tmp_path):
    from conftest import sphere_volume

    hu, _ = sphere_volume(shape=(12, 64, 64), centers=((6, 32, 32),))
    zp = zip_dir(write_dicom_series(tmp_path / "BN_NGUYEN" / "series", hu, spacing_zyx=(1.25, 0.7, 0.7)),
                 tmp_path / "x.zip")
    st = upload(client, zp, name="NGUYEN_VAN_A.zip")
    assert st["source_format"] == "dicom_zip" and st["shape_zyx"] == [12, 64, 64]
    r = client.get(f"{API}/studies/{st['study_id']}/slices/3/hu")
    assert np.array_equal(np.frombuffer(r.content, "<i2").reshape(64, 64), hu[3])
    # MHD + RAW (2 tệp, tên dữ liệu tùy ý) và MHA (1 tệp)
    img = sitk.GetImageFromArray(hu)
    img.SetSpacing((0.7, 0.7, 1.25))
    sitk.WriteImage(img, str(tmp_path / "case.mhd"))
    with open(tmp_path / "case.mhd", "rb") as h, open(tmp_path / "case.raw", "rb") as d:
        r = client.post(f"{API}/studies", files=[("files", ("a.mhd", h)), ("files", ("b.raw", d))])
    assert r.status_code == 201, r.text
    assert r.json()["source_format"] == "mhd" and r.json()["shape_zyx"] == [12, 64, 64]
    sitk.WriteImage(img, str(tmp_path / "case.mha"))
    st = upload(client, tmp_path / "case.mha", name="x.mha")
    assert st["spacing_zyx_mm"] == pytest.approx([1.25, 0.7, 0.7])


def test_upload_rejects(client, tmp_path):
    (tmp_path / "x.txt").write_bytes(b"hello world, not an image" * 20)
    assert upload(client, tmp_path / "x.txt", "x.nii.gz", expect=415)["error"]["code"] == "unsupported_format"
    (tmp_path / "h.mhd").write_text("ObjectType = Image\nNDims = 3\nDimSize = 4 4 4\nElementType = MET_SHORT\n"
                                    "ElementDataFile = upload.raw\n")
    assert upload(client, tmp_path / "h.mhd", "h.mhd", expect=400)["error"]["code"] == "missing_data_file"
    (tmp_path / "l.mhd").write_text("ObjectType = Image\nNDims = 3\nDimSize = 4 4 4\nElementType = MET_SHORT\n"
                                    "ElementDataFile = LIST\n")
    with open(tmp_path / "l.mhd", "rb") as h, open(tmp_path / "x.txt", "rb") as d:
        r = client.post(f"{API}/studies", files=[("files", ("a.mhd", h)), ("files", ("b.raw", d))])
    assert r.status_code == 400
    with open(tmp_path / "x.txt", "rb") as a, open(tmp_path / "x.txt", "rb") as b:
        assert client.post(f"{API}/studies", files=[("files", ("a", a)), ("files", ("b", b))]).status_code == 415
    # NIfTI 2D / không phải CT (không có vùng khí)
    flat = np.zeros((5, 32, 32), np.int16) + 40
    from conftest import write_ct_nifti

    assert upload(client, write_ct_nifti(tmp_path / "soft.nii.gz", flat), expect=400)["error"]["code"] == "invalid_image"
    assert client.post(f"{API}/studies").status_code == 400


def test_segment_and_exports(client, ct_case, tmp_path):
    path, hu, mask = ct_case
    sid = upload(client, path)["study_id"]
    r = client.post(f"{API}/studies/{sid}/segmentations", json={"click": {"z": 20, "y": 48, "x": 48}})
    assert r.status_code == 201, r.text
    d = r.json()
    assert d["sid"] == "s001" and d["origin"] == "ai" and d["source"] == "app" and d["revision"] == 1
    assert d["model"] == "caafseg-test-threshold@0.0.1" and d["click_zyx"] == [20, 48, 48]
    assert d["provenance_verified"] and not d["has_ai_raw"] and d["layer"] == "mask"
    assert d["seconds"] >= 0 and d["n_patches"] > 0 and d["shape_yx"] == [96, 96]
    got = slices_to_mask(d["slices"], hu.shape)
    assert np.array_equal(got, mask)
    assert d["measurements"]["n_voxels"] == int(mask.sum()) and 0.9 < d["measurements"]["mean_prob"] <= 1
    assert d["measurements"]["volume_mm3"] == pytest.approx(mask.sum() * 1.0 * 0.7 * 0.7, rel=1e-4)
    # z_range người dùng đặt + model chỉ định
    r = client.post(f"{API}/studies/{sid}/segmentations",
                    json={"click": {"z": 20, "y": 48, "x": 48}, "z_range": [18, 22],
                          "model": "caafseg-test-threshold@0.0.1"})
    assert r.status_code == 201 and r.json()["sid"] == "s002" and r.json()["z_range"] == [18, 22]
    # lỗi
    bad = {"click": {"z": 20, "y": 5, "x": 5}}
    r = client.post(f"{API}/studies/{sid}/segmentations", json=bad)
    assert r.status_code == 422 and r.json()["error"]["code"] == "no_nodule"
    r = client.post(f"{API}/studies/{sid}/segmentations", json={"click": {"z": 99, "y": 48, "x": 48}})
    assert r.status_code == 400 and r.json()["error"]["code"] == "click_out_of_bounds"
    r = client.post(f"{API}/studies/{sid}/segmentations", json={"click": {"z": 20, "y": 48}})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_request"
    for spec, code in (("../../etc@1.0.0", 400), ("caafseg-khac@1.0.0", 404), ("/abs/path", 400)):
        r = client.post(f"{API}/studies/{sid}/segmentations", json={"click": {"z": 20, "y": 48, "x": 48},
                                                                    "model": spec})
        assert r.status_code == code, spec
    m = client.get("/metrics").text
    assert 'caafseg_segmentations_total{model_id="caafseg-test-threshold",model_version="0.0.1",outcome="ok"} 2.0' in m
    assert "caafseg_inference_seconds_count" in m
    # xuất lẻ
    r = client.get(f"{API}/studies/{sid}/segmentations/s001/export?format=nifti")
    assert r.status_code == 200 and "caafseg_" in r.headers["content-disposition"]
    (tmp_path / "out.nii.gz").write_bytes(r.content)
    img = sitk.ReadImage(str(tmp_path / "out.nii.gz"))
    ref = sitk.ReadImage(str(path))
    assert img.GetSize() == ref.GetSize() and np.allclose(img.GetOrigin(), ref.GetOrigin())
    assert np.allclose(img.GetSpacing(), ref.GetSpacing()) and np.array_equal(sitk.GetArrayFromImage(img), mask)
    j = client.get(f"{API}/studies/{sid}/segmentations/s001/export?format=json").json()
    assert j["origin"] == "ai" and "disclaimer" in j and j["ct"]["shape_zyx"] == list(hu.shape)
    r = client.get(f"{API}/studies/{sid}/segmentations/s001/export?format=png")
    assert r.headers["content-type"] == "image/png" and "_z20.png" in r.headers["content-disposition"]
    assert not list((tmp_path / "sessions" / sid / "tmp").glob("*.nii.gz"))      # tệp tạm đã xóa sau khi tải


def test_binary_responses_content_length_matches_body(client, ct_case):
    """Hồi quy: chép nguyên header của `Response()` tạm làm `content-length: 0` → uvicorn trả thân rỗng (TestClient không
    cắt thân nên phải so header với độ dài thân)."""
    sid = upload(client, ct_case[0])["study_id"]
    seg = client.post(f"{API}/studies/{sid}/segmentations", json={"click": {"z": 20, "y": 48, "x": 48}}).json()["sid"]
    urls = [f"{API}/studies/{sid}/slices/20?window=lung", f"{API}/studies/{sid}/slices/20/hu",
            f"{API}/studies/{sid}/export-package",
            *(f"{API}/studies/{sid}/segmentations/{seg}/export?format={f}" for f in ("nifti", "json", "png"))]
    for url in urls:
        r = client.get(url)
        assert r.status_code == 200, url
        assert len(r.content) > 0 and int(r.headers["content-length"]) == len(r.content), url
        assert r.headers["x-session-expires-at"], url


def test_delete_study_removes_data(client, ct_case, tmp_path):
    path, _, _ = ct_case
    sid = upload(client, path)["study_id"]
    client.post(f"{API}/studies/{sid}/segmentations", json={"click": {"z": 20, "y": 48, "x": 48}})
    d = tmp_path / "sessions" / sid
    assert (d / "hu.npy").is_file() and list((d / "segs").iterdir())
    assert client.delete(f"{API}/studies/{sid}").status_code == 204
    assert not d.exists()
    for url in (f"{API}/studies/{sid}", f"{API}/studies/{sid}/slices/0", f"{API}/studies/{sid}/segmentations"):
        r = client.get(url)
        assert r.status_code == 404 and r.json()["error"]["code"] == "study_not_found"
    assert client.delete(f"{API}/studies/{sid}").status_code == 404
    assert client.get(f"{API}/studies/..%2F..%2Fetc").status_code == 404
