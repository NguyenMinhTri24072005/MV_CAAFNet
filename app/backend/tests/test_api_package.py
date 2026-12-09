"""API gói kết quả CT + SEG (`12.6`, SPECS §12.2): `export-package` → xóa phiên → mở lại bằng `POST /studies` (tự
nhận diện) hoặc `import-package` → mọi thứ khớp 100%; `segmentations/import` mặt nạ NIfTI rời; gói hỏng → 4xx."""
from __future__ import annotations

import io
import json
import re
import zipfile

import numpy as np
import pytest

from caafseg.edit import rle_encode, slices_to_mask
from conftest import API, upload


def _build_session(client, path, mask):
    st = upload(client, path)["study_id"]
    url = f"{API}/studies/{st}/segmentations"
    ai = client.post(url, json={"click": {"z": 20, "y": 48, "x": 48}}).json()
    zs = sorted(int(z) for z in ai["slices"])
    client.patch(f"{url}/{ai['sid']}", json={"base_revision": 1, "slices": {str(zs[0]): None},
                                             "note": "tổn thương thùy trên phải"})
    manual = mask[20].copy()
    manual[:] = 0
    manual[10:14, 10:16] = 1
    client.post(f"{url}/manual", json={"slices": {"5": rle_encode(manual)}, "note": "vùng khác"})
    client.post(url, json={"click": {"z": 20, "y": 48, "x": 48}, "z_range": [19, 21]})
    return st


def _state(client, st):
    url = f"{API}/studies/{st}/segmentations"
    out = {}
    for s in client.get(url).json()["segmentations"]:
        d = client.get(f"{url}/{s['sid']}").json()
        raw = client.get(f"{url}/{s['sid']}?layer=ai_raw").json() if d["has_ai_raw"] else None
        out[s["sid"]] = (d, raw)
    return out


def test_export_delete_reopen_roundtrip(client, ct_case, tmp_path):
    path, hu, mask = ct_case
    st = _build_session(client, path, mask)
    before = _state(client, st)
    r = client.get(f"{API}/studies/{st}/export-package")
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    fname = re.search(r'filename="([^"]+)"', r.headers["content-disposition"]).group(1)
    assert re.fullmatch(rf"caafseg_study_{st[:8]}_\d{{8}}-\d{{4}}\.zip", fname)
    pkg = tmp_path / fname
    pkg.write_bytes(r.content)
    assert not list((tmp_path / "sessions" / st / "tmp").glob("*.zip"))       # tệp gói tạm đã xóa
    assert client.delete(f"{API}/studies/{st}").status_code == 204

    for how in ("auto", "endpoint"):
        with open(pkg, "rb") as f:
            if how == "auto":
                r = client.post(f"{API}/studies", files={"files": ("bat_ky.zip", f)})
            else:
                r = client.post(f"{API}/studies/import-package", files={"file": ("x.zip", f)})
        assert r.status_code == 201, r.text
        new = r.json()
        assert new["kind"] == "package" and new["warnings"] == [] and new["study_id"] != st
        assert new["shape_zyx"] == list(hu.shape)
        hu_back = client.get(f"{API}/studies/{new['study_id']}/slices/20/hu").content
        assert np.array_equal(np.frombuffer(hu_back, "<i2").reshape(96, 96), hu[20])
        after = _state(client, new["study_id"])
        assert set(after) == set(before) == {"s001", "s002", "s003"}
        for sid, (a, a_raw) in before.items():
            b, b_raw = after[sid]
            assert np.array_equal(slices_to_mask(b["slices"], hu.shape), slices_to_mask(a["slices"], hu.shape))
            if a_raw:
                assert np.array_equal(slices_to_mask(b_raw["slices"], hu.shape),
                                      slices_to_mask(a_raw["slices"], hu.shape))
            for k in ("origin", "source", "model", "click_zyx", "z_range", "revision", "created_at", "edited_at",
                      "note", "flags", "ai_vs_edited", "has_ai_raw"):
                assert b[k] == a[k], (sid, k)
            for k, v in a["measurements"].items():
                assert (b["measurements"][k] is None if v is None
                        else b["measurements"][k] == pytest.approx(v, rel=1e-6)), (sid, k)
            assert a["provenance_verified"] and not b["provenance_verified"]
        # tiếp tục làm việc: sid mới không trùng, PATCH từ revision đã khôi phục
        url = f"{API}/studies/{new['study_id']}/segmentations"
        nxt = client.post(url, json={"click": {"z": 20, "y": 48, "x": 48}}).json()
        assert nxt["sid"] == "s004"
        assert client.patch(f"{url}/s001", json={"base_revision": before["s001"][0]["revision"],
                                                 "note": "mở lại"}).status_code == 200


def test_export_package_filters(client, ct_case, tmp_path):
    path, hu, mask = ct_case
    st = _build_session(client, path, mask)
    r = client.get(f"{API}/studies/{st}/export-package", params={"sids": "s001,s003", "include_ai_raw": "false"})
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        names = set(zf.namelist())
        manifest = json.loads(zf.read("package.json"))
    assert names == {"package.json", "SHA256SUMS", "ct.nii.gz", "segmentations/s001.nii.gz",
                     "segmentations/s003.nii.gz"}
    assert [s["sid"] for s in manifest["segmentations"]] == ["s001", "s003"]
    r = client.get(f"{API}/studies/{st}/export-package", params={"sids": "s009"})
    assert r.status_code == 404


def test_import_package_rejects(client, ct_case, tmp_path):
    path, hu, mask = ct_case
    st = _build_session(client, path, mask)
    data = client.get(f"{API}/studies/{st}/export-package").content
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        entries = {n: zf.read(n) for n in zf.namelist()}

    def post(blob, name="p.zip", endpoint="studies"):
        url = f"{API}/studies" if endpoint == "studies" else f"{API}/studies/import-package"
        return client.post(url, files={"files" if endpoint == "studies" else "file": (name, blob)})

    def rezip(mod):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for n, v in {**entries, **mod}.items():
                zf.writestr(n, v)
        return buf.getvalue()

    ct = bytearray(entries["ct.nii.gz"])
    ct[100] ^= 1
    r = post(rezip({"ct.nii.gz": bytes(ct)}))
    assert r.status_code == 422 and r.json()["error"]["code"] == "checksum_mismatch"
    r = post(rezip({"../evil.txt": b"x"}))
    assert r.status_code == 400 and r.json()["error"]["code"] == "unsafe_path"
    r = post(rezip({"extra.txt": b"x"}))
    assert r.status_code == 400 and r.json()["error"]["code"] == "unexpected_entry"
    # zip CT thường gửi tới import-package → 400
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("a.dcm", b"x")
    assert post(buf.getvalue(), endpoint="import").json()["error"]["code"] == "not_a_package"
    assert len(client.get("/metrics").text) > 0
    # các lần từ chối không để lại phiên rác
    assert client.app.state.store.count() == 1


def test_segmentation_import_nifti(client, ct_case, tmp_path):
    path, hu, mask = ct_case
    st = upload(client, path)["study_id"]
    ai = client.post(f"{API}/studies/{st}/segmentations", json={"click": {"z": 20, "y": 48, "x": 48}}).json()
    nii = client.get(f"{API}/studies/{st}/segmentations/{ai['sid']}/export?format=nifti").content
    with io.BytesIO(nii) as f:
        r = client.post(f"{API}/studies/{st}/segmentations/import", files={"file": ("BN_x_slicer.nii.gz", f)},
                        data={"note": "sửa trong 3D Slicer"})
    assert r.status_code == 201, r.text
    d = r.json()
    assert d["origin"] == "manual" and d["source"] == "external_import" and d["model"] is None
    assert not d["provenance_verified"] and d["note"] == "sửa trong 3D Slicer"
    assert np.array_equal(slices_to_mask(d["slices"], hu.shape), mask)
    # mặt nạ lệch hình học (CT khác origin) → 422
    from conftest import write_ct_nifti

    other = write_ct_nifti(tmp_path / "o.nii.gz", hu, origin=(0.0, 0.0, 0.0))
    st2 = upload(client, other)["study_id"]
    with io.BytesIO(nii) as f:
        r = client.post(f"{API}/studies/{st2}/segmentations/import", files={"file": ("m.nii.gz", f)})
    assert r.status_code == 422 and r.json()["error"]["code"] == "geometry_mismatch"
    with io.BytesIO(b"\x1f\x8b" + b"x" * 100) as f:
        r = client.post(f"{API}/studies/{st}/segmentations/import", files={"file": ("m.nii.gz", f)})
    assert r.status_code == 422
