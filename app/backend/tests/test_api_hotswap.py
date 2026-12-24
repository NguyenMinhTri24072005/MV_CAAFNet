"""Phase 20.3 (SPECS §20.6): thay nóng và khôi phục cặp mô hình qua `POST /admin/reload-registry` và
`POST /admin/reload-detect-registry`, dùng bundle ONNX tổng hợp (`interface_version` 1 và 2). Diễn tập với bundle thật:
`tools/rehearse_hotswap.py`."""
from __future__ import annotations

import secrets
import threading

import pytest

from caafseg.bundle import bundle_digest
from conftest import API, upload, write_ct_nifti, write_registry
from detect_helpers import DET_ID, chest_phantom, detect_registry_entry, write_detect_registry, write_detector_bundle
from test_bundle_v2 import V2_ID, write_v2

pytest.importorskip("onnx")

V1, V2 = "caafseg-test-threshold@0.0.1", f"{V2_ID}@2.0.0"
D1, D2 = f"{DET_ID}@0.0.1", f"{DET_ID}@0.0.2"
TOKEN = secrets.token_hex(16)
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def entry(d, stage="production"):
    bid, ver = d.parent.name, d.name
    return {"id": bid, "version": ver, "uri": f"file://{bid}/{ver}", "sha256": bundle_digest(d), "stage": stage}


@pytest.fixture
def pair(model_store, api_factory):
    """Hai thế hệ bundle trong cùng MODEL_STORE; `point(v)` ghi registry sao cho thế hệ `v` là production."""
    seg = {1: model_store / "caafseg-test-threshold" / "0.0.1", 2: write_v2(model_store)}
    det = {1: write_detector_bundle(model_store), 2: write_detector_bundle(model_store, version="0.0.2")}

    def point(v):
        write_registry(model_store, [entry(d, "production" if k == v else "archived") for k, d in seg.items()])
        write_detect_registry(model_store / "registry_detect.yaml",
                              [detect_registry_entry(d, "production" if k == v else "archived") for k, d in det.items()])

    point(1)
    return api_factory(admin_token=TOKEN), point, seg, det


def reload_pair(c):
    a, b = (c.post(f"{API}/admin/{p}", headers=AUTH) for p in ("reload-registry", "reload-detect-registry"))
    assert a.status_code == b.status_code == 200
    return a.json(), b.json()


def serving(c):
    i = c.get(f"{API}/info").json()
    return i["model"], i["model_card"]["interface_version"], i["detector_model"]


@pytest.fixture
def phantom(tmp_path):
    hu = chest_phantom(centers_mm=((40, 64, 70),))
    return write_ct_nifti(tmp_path / "p.nii.gz", hu, spacing_zyx=(1.0, 1.0, 1.0), origin=(-60.0, -70.0, -80.0))


def detect_then_segment(c, study):
    d = c.post(f"{API}/studies/{study}/detect").json()
    z, y, x = d["candidates"][0]["zyx"]
    r = c.post(f"{API}/studies/{study}/segmentations",
               json={"click": {"z": z, "y": y, "x": x}, "seed_source": "auto_detect", "detector_model": d["detector_model"]})
    assert r.status_code == 201, r.text
    return d["detector_model"], r.json()


def test_reload_registry_requires_admin_token(model_store, api_factory):
    url = f"{API}/admin/reload-registry"
    assert api_factory().post(url).status_code == 403
    c = api_factory(admin_token=TOKEN)
    for hdr in ({}, {"Authorization": "Bearer sai"}):
        assert c.post(url, headers=hdr).status_code == 401


def test_hotswap_bad_bundle_and_rollback(pair, phantom, model_store):
    c, point, seg, det = pair
    study = upload(c, phantom)["study_id"]
    assert serving(c) == (V1, 1, D1)
    assert detect_then_segment(c, study)[0] == D1
    point(2)
    assert serving(c) == (V1, 1, D1)                                    # đổi registry chưa đủ: chỉ tráo khi gọi reload
    a, b = reload_pair(c)
    assert a == {"swapped": True, "model": V2, "previous_model": V1, "interface_version": 2, "error": None}
    assert b["swapped"] is True and serving(c) == (V2, 2, D2)
    assert c.get("/readyz").status_code == 200
    det_label, js = detect_then_segment(c, study)                       # ca mở từ trước vẫn dùng được sau khi tráo
    assert det_label == D2 and js["model"] == V2 and js["detector_model"] == D2
    metrics = c.get("/metrics").text
    assert f'caafseg_model_info{{model_id="{V2_ID}",model_version="2.0.0"}} 1.0' in metrics
    assert 'caafseg_model_info{model_id="caafseg-test-threshold",model_version="0.0.1"} 0.0' in metrics

    # bundle hỏng một byte sau khi niêm phong → từ chối, giữ nguyên cặp đang sống
    bad_seg, bad_det = write_v2(model_store / "hong"), write_detector_bundle(model_store, version="0.0.3")
    es, ed = {**entry(bad_seg), "uri": bad_seg.resolve().as_uri()}, detect_registry_entry(bad_det)
    for d in (bad_seg, bad_det):
        with open(d / "model.onnx", "ab") as fh:
            fh.write(b"\0")
    write_registry(model_store, [es])
    write_detect_registry(model_store / "registry_detect.yaml", [ed])
    a, b = reload_pair(c)
    assert (a["swapped"], a["model"], a["error"]) == (False, V2, "BundleError")
    assert (b["swapped"], b["detector_model"], b["error"]) == (False, D2, "DetectorError")
    assert serving(c) == (V2, 2, D2) and c.get("/readyz").status_code == 200
    assert detect_then_segment(c, study)[0] == D2

    # registry không có / có hai production → cũng giữ bundle cũ
    write_registry(model_store, [entry(seg[1]), entry(seg[2])])
    assert c.post(f"{API}/admin/reload-registry", headers=AUTH).json()["swapped"] is False
    (model_store / "registry.yaml").unlink()
    assert c.post(f"{API}/admin/reload-registry", headers=AUTH).json()["swapped"] is False
    assert serving(c)[0] == V2

    point(1)
    reload_pair(c)
    assert serving(c) == (V1, 1, D1) and detect_then_segment(c, study)[0] == D1
    r = c.post(f"{API}/studies/{study}/segmentations", json={"click": {"z": 40, "y": 64, "x": 70}, "model": V2})
    assert r.status_code == 201                                         # bản archived vẫn chọn được theo id@version
    point(2)
    reload_pair(c)
    assert serving(c) == (V2, 2, D2)


def test_no_request_dropped_while_swapping(pair, phantom):
    """Phân đoạn liên tục trong lúc tráo qua lại: mọi request đều 201."""
    c, point, _, _ = pair
    study = upload(c, phantom)["study_id"]
    codes, stop = [], threading.Event()

    def hammer():
        while not stop.is_set():
            codes.append(c.post(f"{API}/studies/{study}/segmentations",
                                json={"click": {"z": 40, "y": 64, "x": 70}}).status_code)

    th = threading.Thread(target=hammer)
    th.start()
    try:
        for v in (2, 1, 2, 1):
            point(v)
            assert reload_pair(c)[0]["swapped"] is True
    finally:
        stop.set()
        th.join()
    assert codes and set(codes) == {201}
