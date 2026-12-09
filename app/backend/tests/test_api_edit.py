"""API chỉnh sửa & vẽ tay (`12.5`, SPECS §12.2): manual, list/get, PATCH với `base_revision` + `409`, provenance
`ai → ai_edited` giữ `ai_raw`, `layer=ai_raw`, xóa lát bằng `null`, ghi chú, xóa phân đoạn."""
from __future__ import annotations

import numpy as np
import pytest

from caafseg.edit import ai_vs_edited, mask_to_slices, rle_encode, slices_to_mask
from caafseg.measure import measure
from conftest import API, upload

SP = (1.0, 0.7, 0.7)


@pytest.fixture
def study(client, ct_case):
    path, hu, mask = ct_case
    sid = upload(client, path)["study_id"]
    return sid, hu, mask


def _seg_url(study_id, sid=""):
    return f"{API}/studies/{study_id}/segmentations" + (f"/{sid}" if sid else "")


def test_manual_create_list_get(client, study):
    st, hu, mask = study
    sl = {str(z): c for z, c in mask_to_slices(mask).items()}
    r = client.post(_seg_url(st) + "/manual", json={"slices": sl, "note": "vẽ tay nốt"})
    assert r.status_code == 201, r.text
    d = r.json()
    assert d["origin"] == "manual" and d["model"] is None and d["source"] == "app" and d["revision"] == 1
    assert d["note"] == "vẽ tay nốt" and d["z_range"] == d["measurements"]["z_range"]
    assert d["measurements"]["n_voxels"] == int(mask.sum()) and d["measurements"].get("mean_prob") is None
    ref = measure(mask, hu, SP)
    assert d["measurements"]["long_axis_mm"] == pytest.approx(ref["long_axis_mm"])
    lst = client.get(_seg_url(st)).json()
    assert [s["sid"] for s in lst["segmentations"]] == [d["sid"]] and "slices" not in lst["segmentations"][0]
    got = client.get(_seg_url(st, d["sid"])).json()
    assert np.array_equal(slices_to_mask(got["slices"], hu.shape), mask)
    r = client.get(_seg_url(st, d["sid"]) + "?layer=ai_raw")
    assert r.status_code == 404 and r.json()["error"]["code"] == "layer_not_found"
    # sai dạng
    for body in ({"slices": {}}, {"slices": {"0": [5]}}, {"slices": {"999": [96 * 96]}}, {"slices": sl, "x": 1},
                 {"slices": sl, "note": "a" * 501}):
        r = client.post(_seg_url(st) + "/manual", json=body)
        assert r.status_code == 400, body


def test_patch_ai_to_ai_edited_and_conflict(client, study):
    st, hu, mask = study
    ai = client.post(_seg_url(st), json={"click": {"z": 20, "y": 48, "x": 48}}).json()
    sid = ai["sid"]
    zs = sorted(int(z) for z in ai["slices"])
    # thêm một vùng tô tay trên lát giữa + xóa lát đầu
    z_mid = zs[len(zs) // 2]
    new_slice = mask[z_mid].copy()
    new_slice[40:44, 60:70] = 1
    body = {"base_revision": 1, "slices": {str(zs[0]): None, str(z_mid): rle_encode(new_slice)},
            "note": "đã sửa viền"}
    r = client.patch(_seg_url(st, sid), json=body)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["origin"] == "ai_edited" and d["revision"] == 2 and d["has_ai_raw"] and d["edited_at"]
    assert d["model"] == ai["model"] and d["note"] == "đã sửa viền"
    edited = mask.copy()
    edited[zs[0]] = 0
    edited[z_mid] = new_slice
    got = slices_to_mask(d["slices"], hu.shape)
    assert np.array_equal(got, edited)
    assert d["measurements"]["n_voxels"] == int(edited.sum())                 # số đo server tính lại
    assert d["measurements"]["n_components"] == measure(edited, hu, SP)["n_components"]
    assert d["ai_vs_edited"] == pytest.approx(ai_vs_edited(mask, edited))
    raw = client.get(_seg_url(st, sid) + "?layer=ai_raw").json()
    assert raw["layer"] == "ai_raw" and np.array_equal(slices_to_mask(raw["slices"], hu.shape), mask)
    # tab thứ hai còn giữ revision 1 → 409, dữ liệu không đổi
    r = client.patch(_seg_url(st, sid), json={"base_revision": 1, "slices": {str(zs[1]): None}})
    assert r.status_code == 409 and r.json()["error"]["code"] == "revision_conflict"
    assert client.get(_seg_url(st, sid)).json()["revision"] == 2
    # lần sửa tiếp: ai_raw vẫn là bản AI gốc; không gửi note → giữ ghi chú
    r = client.patch(_seg_url(st, sid), json={"base_revision": 2, "slices": {str(zs[-1]): None}})
    d3 = r.json()
    assert d3["revision"] == 3 and d3["note"] == "đã sửa viền"
    raw = client.get(_seg_url(st, sid) + "?layer=ai_raw").json()
    assert np.array_equal(slices_to_mask(raw["slices"], hu.shape), mask)
    # note = null → xóa ghi chú
    assert client.patch(_seg_url(st, sid), json={"base_revision": 3, "note": None}).json()["note"] is None
    # xóa hết lát → 400 (dùng DELETE)
    r = client.patch(_seg_url(st, sid), json={"base_revision": 4, "slices": {str(z): None for z in range(40)}})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_edit"
    r = client.patch(_seg_url(st, sid), json={"base_revision": 4, "slices": {"40": None}})
    assert r.status_code == 400


def test_delete_segmentation_and_bad_sid(client, study):
    st, hu, mask = study
    a = client.post(_seg_url(st), json={"click": {"z": 20, "y": 48, "x": 48}}).json()["sid"]
    b = client.post(_seg_url(st) + "/manual", json={"slices": {"20": rle_encode(mask[20])}}).json()["sid"]
    assert (a, b) == ("s001", "s002")
    assert client.delete(_seg_url(st, a)).status_code == 204
    assert [s["sid"] for s in client.get(_seg_url(st)).json()["segmentations"]] == ["s002"]
    assert client.get(_seg_url(st, a)).status_code == 404
    assert client.delete(_seg_url(st, a)).status_code == 404
    c = client.post(_seg_url(st) + "/manual", json={"slices": {"20": rle_encode(mask[20])}}).json()["sid"]
    assert c == "s003"                                                         # sid không dùng lại
    for bad in ("..%2Fhu", "s001.json", "a" * 33):
        assert client.get(_seg_url(st, bad)).status_code == 404
