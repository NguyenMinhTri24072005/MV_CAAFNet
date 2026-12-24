"""SPECS §21.6 — laptop quản lý mọi thứ, máy GPU chỉ chạy hai mô hình.

Dịch vụ mô hình (`create_worker_app`) chạy thật trên một cổng nội bộ; backend gọi sang bằng HTTP như lúc dùng Colab. Kiểm: kết
quả giống hệt chạy tại chỗ, ảnh chỉ gửi một lần và không kèm thông tin định danh, xóa ca là xóa bên kia, sai khóa / tắt máy / khác
mô hình / mất ảnh giữa chừng đều tự chạy tại chỗ hoặc gửi lại mà người dùng không gặp lỗi."""
from __future__ import annotations

import json
import secrets
import socket
import threading
import time
import zlib

import numpy as np
import pytest

from conftest import API, upload, write_ct_nifti
from detect_helpers import chest_phantom, detect_registry_entry, write_detect_registry, write_detector_bundle

pytest.importorskip("onnx")
import uvicorn  # noqa: E402

from caafseg_api import remote_protocol as rp  # noqa: E402
from caafseg_api.services import compute as cp  # noqa: E402
from caafseg_api.worker import WorkerSettings, create_worker_app  # noqa: E402

KEY = secrets.token_hex(24)                                      # sinh lúc chạy, không mã hóa cứng
CENTER = (40, 64, 70)


class Worker:
    """uvicorn thật trong một luồng, đếm từng yêu cầu nhận được."""

    def __init__(self, store, port: int | None = None, **settings):
        self.calls: list[tuple[str, str]] = []
        self.bodies: list[bytes] = []
        inner = create_worker_app(WorkerSettings(model_store=store, worker_key=KEY, **settings))
        self.cache = inner.state.cache

        async def app(scope, receive, send):
            if scope["type"] == "http":
                self.calls.append((scope["method"], scope["path"]))

                async def spy():
                    m = await receive()
                    if scope["path"].endswith(("/volumes", "/detect", "/segment")):
                        self.bodies.append(m.get("body", b""))
                    return m

                return await inner(scope, spy, send)
            return await inner(scope, receive, send)

        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", port or 0))
        self.port = self.sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.server = uvicorn.Server(uvicorn.Config(app, log_level="error", timeout_graceful_shutdown=1))
        self.thread = threading.Thread(target=self.server.run, kwargs={"sockets": [self.sock]}, daemon=True)
        self.thread.start()
        wait_for(lambda: self.server.started)

    def count(self, method: str, end: str) -> int:
        return sum(m == method and p.endswith(end) for m, p in self.calls)

    def stop(self):
        self.server.should_exit = True
        self.thread.join(10)
        self.sock.close()


def wait_for(cond, timeout=20.0):
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "quá thời gian chờ"
        time.sleep(0.02)


@pytest.fixture
def det_store(model_store):
    write_detect_registry(model_store / "registry_detect.yaml", [detect_registry_entry(write_detector_bundle(model_store))])
    return model_store


@pytest.fixture
def worker(det_store):
    w = Worker(det_store)
    yield w
    w.stop()


@pytest.fixture
def ct(tmp_path):
    return write_ct_nifti(tmp_path / "ct.nii.gz", chest_phantom(centers_mm=(CENTER,)), spacing_zyx=(1.0, 1.0, 1.0),
                          origin=(-60.0, -70.0, -80.0))


def ready(client, sid: str):
    """Đợi ảnh của ca gửi xong sang máy GPU."""
    wait_for(lambda: (e := client.app.state.compute._sent.get(sid)) is not None and e.vid is not None)


def detect_and_segment(client, sid: str) -> tuple[dict, dict]:
    d = client.post(f"{API}/studies/{sid}/detect", json={})
    assert d.status_code == 200, d.text
    c = d.json()["candidates"][0]
    click = c.get("click") or dict(zip("zyx", c["zyx"]))
    s = client.post(f"{API}/studies/{sid}/segmentations", json={"click": click, "seed_source": "auto_detect"})
    assert s.status_code == 201, s.text
    return d.json(), s.json()


def without_time(obj: dict, *keys: str) -> dict:
    return {k: v for k, v in obj.items() if k not in ("elapsed_s", "seconds", "ran_on", "created_at", "updated_at", *keys)}


# ---- giao thức ----------------------------------------------------------------
def test_slab_and_mask_round_trip_exactly():
    rng = np.random.default_rng(0)
    hu = rng.integers(-32768, 32768, (3, 17, 23), dtype=np.int16)                # cả giá trị làm tràn số khi lấy hiệu
    assert np.array_equal(rp.unpack_slab(rp.pack_slab(hu), hu.shape), hu)
    ranges = rp.slab_ranges(304, rp.slab_slices((304, 512, 512)))
    assert ranges[0] == (0, 16) and ranges[-1][1] == 304 and rp.slab_slices((10, 4096, 4096)) == 1
    mask = np.zeros((9, 20, 31), np.uint8)
    assert not rp.unpack_mask(rp.pack_mask(mask), mask.shape).any()
    mask[2:5, 3:14, 7:30] = rng.integers(0, 2, (3, 11, 23))
    assert np.array_equal(rp.unpack_mask(json.loads(json.dumps(rp.pack_mask(mask))), mask.shape), mask)


def test_protocol_rejects_bad_data():
    good = rp.pack_slab(np.zeros((2, 8, 8), np.int16))
    for bad in (b"khong phai zlib", good[:-3], zlib.compress(b"\0" * 10), zlib.compress(b"\0" * 10_000_000)):
        with pytest.raises(ValueError):
            rp.unpack_slab(bad, (2, 8, 8))
    packed = rp.pack_mask(np.ones((2, 8, 8), np.uint8))
    for change in ({"bbox": [[0, 3], [0, 8], [0, 8]]}, {"shape": [2, 8, 9]}, {"data": ""}):
        with pytest.raises(ValueError):
            rp.unpack_mask({**packed, **change}, (2, 8, 8))


# ---- chạy từ xa ----------------------------------------------------------------
def test_remote_result_equals_local(det_store, api_factory, worker, ct):
    local, remote = api_factory(), api_factory(remote_model_url=worker.url, remote_model_key=KEY)
    assert local.get(f"{API}/info").json()["compute"] == "local"
    assert remote.get(f"{API}/info").json()["compute"] == "remote"
    a, b = upload(local, ct)["study_id"], upload(remote, ct)["study_id"]
    ready(remote, b)
    (d0, s0), (d1, s1) = detect_and_segment(local, a), detect_and_segment(remote, b)
    assert (d0["ran_on"], d1["ran_on"]) == ("local", "remote")
    assert d0["candidates"] and without_time(d0) == without_time(d1)
    assert s0["slices"] and without_time(s0) == without_time(s1)
    assert worker.count("POST", "/detect") == worker.count("POST", "/segment") == 1
    miss = {"click": {"z": 0, "y": 56, "x": 56}}                                # không có nốt: cùng mã lỗi như tại chỗ
    codes = [c.post(f"{API}/studies/{s}/segmentations", json=miss) for c, s in ((local, a), (remote, b))]
    assert [r.status_code for r in codes] == [422, 422] and codes[0].json()["error"] == codes[1].json()["error"]


def test_ct_sent_once_without_identity_and_removed(det_store, api_factory, worker, ct):
    c = api_factory(remote_model_url=worker.url, remote_model_key=KEY)
    sid = upload(c, ct)["study_id"]
    ready(c, sid)
    for _ in range(2):
        detect_and_segment(c, sid)
    assert worker.count("POST", "/volumes") == 1
    sent = b"".join(worker.bodies).decode()
    assert sid not in sent and sid[:8] not in sent and "ct.nii" not in sent
    assert set(json.loads(worker.bodies[0])) == {"shape_zyx", "spacing_zyx", "origin_xyz", "direction", "slab", "slice_thickness_mm"}
    assert len(worker.cache) == 1
    assert c.delete(f"{API}/studies/{sid}").status_code == 204
    wait_for(lambda: len(worker.cache) == 0)


def test_expired_study_removed_from_worker(det_store, api_factory, worker, ct):
    c = api_factory(remote_model_url=worker.url, remote_model_key=KEY)
    sid = upload(c, ct)["study_id"]
    ready(c, sid)
    store = c.app.state.store
    store.clock = lambda: time.time() + store.ttl_s + 60
    assert store.purge_expired() == [sid]
    wait_for(lambda: len(worker.cache) == 0)


def test_worker_restart_resends_ct(det_store, api_factory, ct):
    w = Worker(det_store)
    c = api_factory(remote_model_url=w.url, remote_model_key=KEY)
    sid = upload(c, ct)["study_id"]
    ready(c, sid)
    w.stop()
    w2 = Worker(det_store, port=w.port)                                          # cùng link, RAM trống như Colab vừa bật lại
    try:
        d, s = detect_and_segment(c, sid)
        assert d["ran_on"] == "remote" and s["slices"] and w2.count("POST", "/volumes") == 1
    finally:
        w2.stop()


# ---- máy GPU hỏng: tự chạy tại chỗ ----------------------------------------------
def test_worker_off_falls_back_and_recovers(det_store, api_factory, ct, monkeypatch):
    monkeypatch.setattr(cp, "STATUS_AGE_S", 0.0)
    w = Worker(det_store)
    c = api_factory(remote_model_url=w.url, remote_model_key=KEY)
    sid = upload(c, ct)["study_id"]
    ready(c, sid)
    w.stop()
    d, s = detect_and_segment(c, sid)
    assert d["ran_on"] == "local" and d["candidates"] and s["slices"]
    assert c.get(f"{API}/info").json()["compute"] == "remote_down"
    assert c.get("/readyz").status_code == 200
    w2 = Worker(det_store, port=w.port)
    try:
        assert c.get(f"{API}/info").json()["compute"] == "remote"
        assert detect_and_segment(c, sid)[0]["ran_on"] == "remote"
    finally:
        w2.stop()


def test_worker_dies_while_scanning(det_store, api_factory, worker, ct, monkeypatch):
    """Đứt giữa lượt quét: phần còn lại chạy tại chỗ, người dùng vẫn nhận đủ kết quả."""
    c = api_factory(remote_model_url=worker.url, remote_model_key=KEY)
    sid = upload(c, ct)["study_id"]
    ready(c, sid)
    real = cp._Http.events

    def cut(self, path, body, timeout):
        yield next(real(self, path, body, timeout))
        raise cp.RemoteUnavailable("đứt")

    monkeypatch.setattr(cp._Http, "events", cut)
    d = c.post(f"{API}/studies/{sid}/detect").json()
    assert d["ran_on"] == "local" and d["candidates"]


def test_wrong_key_or_other_model_uses_local(det_store, api_factory, worker, ct, monkeypatch):
    c = api_factory(remote_model_url=worker.url, remote_model_key=secrets.token_hex(24))
    assert c.get(f"{API}/info").json()["compute"] == "remote_down"
    sid = upload(c, ct)["study_id"]
    assert detect_and_segment(c, sid)[0]["ran_on"] == "local" and len(worker.cache) == 0
    c = api_factory(remote_model_url=worker.url, remote_model_key=KEY)
    sid = upload(c, ct)["study_id"]
    ready(c, sid)
    c.app.state.detector.default.digest = "0" * 64                               # laptop đã đổi mô hình, Colab thì chưa
    assert c.post(f"{API}/studies/{sid}/detect").json()["ran_on"] == "local"


def test_slow_network_gives_up_and_scans_locally(det_store, api_factory, worker, ct, monkeypatch):
    monkeypatch.setattr(cp, "UPLOAD_LIMIT_S", -1.0)
    c = api_factory(remote_model_url=worker.url, remote_model_key=KEY)
    d, s = detect_and_segment(c, upload(c, ct)["study_id"])
    assert d["ran_on"] == "local" and s["slices"]
    wait_for(lambda: len(worker.cache) == 0)


# ---- dịch vụ mô hình -------------------------------------------------------------
def test_worker_needs_key_everywhere(worker):
    import http.client

    for method, path in (("GET", "/info"), ("POST", "/volumes"), ("PUT", "/volumes/x/parts/0"), ("DELETE", "/volumes/x"),
                         ("POST", "/volumes/x/detect"), ("POST", "/volumes/x/segment")):
        for headers in ({}, {"Authorization": "Bearer sai"}, {"Authorization": f"Basic {KEY}"}):
            conn = http.client.HTTPConnection("127.0.0.1", worker.port, timeout=5)
            conn.request(method, rp.PREFIX + path, headers=headers)
            assert conn.getresponse().status == 401, (method, path)
            conn.close()


def test_worker_limits_memory(det_store):
    w = Worker(det_store, worker_max_mb=1)
    try:
        api = cp._Http(w.url, KEY)
        body = {"shape_zyx": (10, 200, 200), "spacing_zyx": (1, 1, 1), "origin_xyz": (0, 0, 0), "direction": [1, 0, 0, 0, 1, 0, 0, 0, 1],
                "slab": 4}
        first = api.call("POST", "/volumes", body)["volume_id"]                  # 0,8 MB, ca thứ hai đẩy ca thứ nhất ra
        api.call("POST", "/volumes", body)
        assert len(w.cache) == 1
        for method, path, data, code in (
                ("PUT", f"/volumes/{first}/parts/0", b"x", "volume_not_found"),
                ("POST", "/volumes", {**body, "shape_zyx": (20, 200, 200)}, "too_large"),
                ("POST", "/volumes", {**body, "shape_zyx": (9999, 8, 8)}, "too_large")):
            with pytest.raises(cp.RemoteRefused) as exc:
                api.call(method, path, data)
            assert exc.value.code == code
        vid = api.call("POST", "/volumes", body)["volume_id"]
        for data, code in ((b"x" * 400_000, "too_large"), (b"hong", "invalid_part")):
            with pytest.raises(cp.RemoteRefused) as exc:
                api.call("PUT", f"/volumes/{vid}/parts/0", data)
            assert exc.value.code == code
        with pytest.raises(cp.RemoteRefused) as exc:
            list(api.events(f"/volumes/{vid}/detect", {"model": "a@1.0.0", "sha256": ""}, 5))
        assert exc.value.code == "volume_incomplete"
    finally:
        w.stop()


def test_settings_reject_weak_key_and_bad_url(det_store, api_factory):
    with pytest.raises(RuntimeError, match="WORKER_KEY"):
        create_worker_app(WorkerSettings(model_store=det_store, worker_key="ngan"))
    for url, key in (("https://a.example", "ngan"), ("ftp://a.example", KEY), ("https://u:p@a.example", KEY), ("a.example", KEY)):
        with pytest.raises(ValueError):
            cp.ComputeService(url, key)
    assert not cp.ComputeService("", None).remote


def test_tunnel_error_page_and_redirect_are_not_answers():
    """Trang lỗi của đường hầm và chuyển hướng: coi như không có máy GPU, không gửi khóa đi nơi khác."""
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen = []

    class Page(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.path)
            redirect = self.path.endswith("/chuyen")
            self.send_response(302 if redirect else 404)
            if redirect:
                self.send_header("Location", "/noi-khac")
            self.end_headers()
            self.wfile.write(b"<html>ERR_NGROK_3200</html>")

        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Page)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        api = cp._Http(f"http://127.0.0.1:{srv.server_port}", KEY)
        for path in ("/info", "/chuyen"):
            with pytest.raises(cp.RemoteUnavailable):
                api.call("GET", path)
        assert seen == [f"{rp.PREFIX}/info", f"{rp.PREFIX}/chuyen"]
    finally:
        srv.shutdown()
