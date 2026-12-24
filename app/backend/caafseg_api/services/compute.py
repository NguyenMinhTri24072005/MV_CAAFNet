"""Chọn nơi chạy hai mô hình: ngay tại backend này, hoặc mượn GPU của dịch vụ mô hình trên Colab (SPECS §21.6).

`REMOTE_MODEL_URL` trống (mặc định) → luôn chạy tại chỗ. Khi có `REMOTE_MODEL_URL` + `REMOTE_MODEL_KEY`:
- mở ca là gửi ảnh CT sang máy GPU ở luồng nền, mỗi ca một lần; xóa ca hoặc ca hết hạn thì xóa cả bên đó;
- quét và phân đoạn chạy bên đó; tài khoản, ca, mặt nạ và chỉnh sửa vẫn chỉ nằm ở backend này;
- máy GPU tắt, mất mạng, sai khóa hoặc khác mô hình → chạy bằng mô hình tại chỗ và ghi log `remote_fallback`, người dùng
  không gặp lỗi. Lỗi thuộc về yêu cầu (không thấy nốt tại điểm click, ngưỡng sai) được trả về như khi chạy tại chỗ.
"""
from __future__ import annotations

import http.client
import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Literal, cast
from urllib.parse import urlsplit

import numpy as np

from caafseg.detect import DetectCandidate, DetectResult, detect
from caafseg.segment import SegmentError, SegmentOptions, SegmentResult, segment
from caafseg_api.observability import get_logger
from caafseg_api.remote_protocol import (MIN_KEY_CHARS, PREFIX, PROTOCOL_VERSION, pack_slab, slab_ranges, slab_slices,
                                         unpack_mask)
from caafseg_api.services.sessions import Study

RanOn = Literal["local", "remote"]
Status = Literal["local", "remote", "remote_down"]
Progress = Callable[[int, int], None]

CONNECT_TIMEOUT_S = 8.0
SEGMENT_TIMEOUT_S = 25.0
EVENT_TIMEOUT_S = 30.0              # máy GPU gửi một dòng ít nhất mỗi 5 s khi đang quét
PART_TIMEOUT_S = 60.0
UPLOAD_LIMIT_S = 240.0              # mạng quá chậm: quét tại chỗ nhanh hơn là đợi gửi tiếp
UPLOAD_WORKERS = 4
PART_TRIES = 3
STATUS_AGE_S = 20.0
STATUS_WAIT_S = 3.0


class RemoteUnavailable(Exception):
    """Không dùng được máy GPU cho lượt này → chạy tại chỗ. Thông điệp ngắn, dùng cho log."""


class RemoteRefused(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(f"{status} {code}")
        self.status, self.code, self.message = status, code, message


class _Http:
    """Client HTTP nhỏ trên thư viện chuẩn: giữ lại kết nối rảnh, không đi theo chuyển hướng (khóa không lọt sang máy khác)."""

    def __init__(self, url: str, key: str):
        u = urlsplit(url.strip().rstrip("/"))
        if u.scheme not in ("http", "https") or not u.hostname or u.query or u.fragment or u.username:
            raise ValueError("REMOTE_MODEL_URL cần dạng https://<tên miền>")
        if len(key) < MIN_KEY_CHARS or not key.isascii():
            raise ValueError(f"REMOTE_MODEL_KEY cần ít nhất {MIN_KEY_CHARS} ký tự ASCII")
        self._cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        self._host, self._port, self._base = u.hostname, u.port, u.path
        # ngrok-skip-browser-warning: bỏ trang cảnh báo của ngrok miễn phí
        self._headers = {"Authorization": f"Bearer {key}", "User-Agent": "caafseg", "ngrok-skip-browser-warning": "1"}
        self._idle: list[http.client.HTTPConnection] = []
        self._lock = threading.Lock()

    def _connection(self, timeout: float) -> tuple[http.client.HTTPConnection, bool]:
        with self._lock:
            conn = self._idle.pop() if self._idle else None
        if conn is not None and conn.sock is not None:
            conn.sock.settimeout(timeout)
            return conn, True
        conn = self._cls(self._host, self._port, timeout=min(timeout, CONNECT_TIMEOUT_S))
        conn.connect()
        cast(socket.socket, conn.sock).settimeout(timeout)
        return conn, False

    def _release(self, conn: http.client.HTTPConnection) -> None:
        with self._lock:
            if len(self._idle) < UPLOAD_WORKERS and conn.sock is not None:
                self._idle.append(conn)
                return
        conn.close()

    def _open(self, method: str, path: str, body: bytes | None, ctype: str,
              timeout: float) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        headers = {**self._headers, "Content-Type": ctype} if body is not None else self._headers
        while True:
            try:
                conn, reused = self._connection(timeout)
            except OSError as exc:
                raise RemoteUnavailable(f"không kết nối được ({type(exc).__name__})") from exc
            try:
                conn.request(method, self._base + PREFIX + path, body=body, headers=headers)
                resp = conn.getresponse()
            except (OSError, http.client.HTTPException) as exc:
                conn.close()
                if reused and not isinstance(exc, TimeoutError):
                    continue                              # kết nối rảnh đã bị phía kia đóng: thử lại bằng kết nối mới
                raise RemoteUnavailable(f"mất kết nối ({type(exc).__name__})") from exc
            if resp.status >= 300:
                self._raise(conn, resp)
            return conn, resp

    def _raise(self, conn: http.client.HTTPConnection, resp: http.client.HTTPResponse) -> None:
        try:
            err = json.loads(resp.read(64 * 1024))["error"]
            code, message = str(err["code"]), str(err["message"])
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
            # trang lỗi của đường hầm (Colab đã tắt, hết hạn mức), không phải câu trả lời của dịch vụ mô hình
            raise RemoteUnavailable(f"đường hầm trả HTTP {resp.status}") from None
        finally:
            conn.close()
        raise RemoteRefused(resp.status, code, message)

    def call(self, method: str, path: str, body: Any = None, timeout: float = CONNECT_TIMEOUT_S) -> Any:
        raw = isinstance(body, bytes)
        data = body if raw or body is None else json.dumps(body).encode()
        conn, resp = self._open(method, path, data, "application/octet-stream" if raw else "application/json", timeout)
        try:
            out = resp.read()
            value = json.loads(out) if out else None
        except (OSError, http.client.HTTPException, ValueError) as exc:
            conn.close()
            raise RemoteUnavailable(f"trả lời không trọn vẹn ({type(exc).__name__})") from exc
        self._release(conn)
        return value

    def events(self, path: str, body: Any, timeout: float) -> Iterator[dict[str, Any]]:
        conn, resp = self._open("POST", path, json.dumps(body).encode(), "application/json", timeout)
        try:
            while line := resp.readline():
                if line.startswith(b"data: "):
                    yield json.loads(line[6:])
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise RemoteUnavailable(f"mất kết nối khi đang quét ({type(exc).__name__})") from exc
        finally:
            conn.close()


@dataclass
class _Sent:
    """Khối CT của một ca trên máy GPU."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    vid: str | None = None
    dropped: bool = False


class ComputeService:
    def __init__(self, url: str | None = None, key: str | None = None):
        self._http = _Http(url, key or "") if url else None
        self._sent: dict[str, _Sent] = {}
        self._lock = threading.Lock()
        self._status: Status | None = None
        self._checked = 0.0
        self._check_lock = threading.Lock()
        self._check_done = threading.Event()

    @property
    def remote(self) -> bool:
        return self._http is not None

    # ---- tình trạng máy GPU ---------------------------------------------
    def status(self) -> Status:
        """Tình trạng để hiện trên giao diện; hỏi lại máy GPU nhiều nhất mỗi `STATUS_AGE_S` giây."""
        if self._http is None:
            return "local"
        if self._status is None or time.monotonic() - self._checked > STATUS_AGE_S:
            if self._check_lock.acquire(blocking=False):
                self._check_done.clear()
                threading.Thread(target=self._check, name="hoi-gpu", daemon=True).start()
            self._check_done.wait(STATUS_WAIT_S)           # mất mạng thì tra tên miền có thể treo lâu, không bắt trang web đợi
        return self._status or "remote_down"

    def _check(self) -> None:
        assert self._http is not None
        try:
            info = self._http.call("GET", "/info", timeout=5.0)
            if info.get("protocol") != PROTOCOL_VERSION:
                raise RemoteUnavailable("phiên bản giao thức khác với laptop")
            if not info.get("detector") or not info.get("segmentor"):
                raise RemoteUnavailable("máy GPU chưa nạp đủ mô hình")
            self._mark(True)
        except (RemoteUnavailable, RemoteRefused) as exc:
            self._mark(False, str(exc))
        finally:
            self._check_lock.release()
            self._check_done.set()

    def _mark(self, ok: bool, reason: str = "") -> None:
        status: Status = "remote" if ok else "remote_down"
        if status != self._status:
            log = get_logger()
            if ok:
                log.info("đã nối với máy GPU", extra={"event": "remote_up"})
            else:
                log.warning("không dùng được máy GPU", extra={"event": "remote_down", "reason": reason})
        self._status, self._checked = status, time.monotonic()

    # ---- gửi và xóa ảnh CT ----------------------------------------------
    def _entry(self, study: Study) -> _Sent:
        with self._lock:
            return self._sent.setdefault(study.id, _Sent())

    def prepare(self, study: Study) -> None:
        """Gửi trước ảnh CT ở luồng nền, để lúc bấm quét không phải đợi."""
        if self._http is None:
            return
        entry = self._entry(study)

        def job() -> None:
            try:
                self._ensure(study, entry)
            except (RemoteUnavailable, RemoteRefused, OSError, ValueError) as exc:
                self._mark(False, str(exc))

        threading.Thread(target=job, name="gui-ct", daemon=True).start()

    def forget(self, study_id: str) -> None:
        """Ca bị xóa hoặc hết hạn: xóa luôn khối CT trên máy GPU (máy đó cũng tự bỏ khi quá hạn hoặc khi tắt)."""
        with self._lock:
            entry = self._sent.pop(study_id, None)
        if entry is None:
            return
        entry.dropped = True                               # lượt gửi đang chạy dừng lại ở phần kế tiếp

        def job() -> None:
            with entry.lock:
                vid, entry.vid = entry.vid, None
            self._drop(vid)

        threading.Thread(target=job, name="xoa-ct", daemon=True).start()

    def _drop(self, vid: str | None) -> None:
        if vid is None or self._http is None:
            return
        try:
            self._http.call("DELETE", f"/volumes/{vid}")
        except (RemoteUnavailable, RemoteRefused) as exc:
            get_logger().warning("chưa xóa được khối CT trên máy GPU",
                                 extra={"event": "remote_drop_failed", "reason": str(exc)})

    def _ensure(self, study: Study, entry: _Sent) -> str:
        with entry.lock:
            if entry.dropped:
                raise RemoteUnavailable("ca đã bị xóa")
            if entry.vid is None:
                self._upload(study, entry)
            return cast(str, entry.vid)

    def _upload(self, study: Study, entry: _Sent) -> None:
        assert self._http is not None
        api, vol, t0 = self._http, study.volume(), time.monotonic()
        slab = slab_slices(vol.shape)
        parts = slab_ranges(vol.shape[0], slab)
        thickness = vol.meta.get("slice_thickness_mm")
        vid = api.call("POST", "/volumes", {
            "shape_zyx": vol.shape, "spacing_zyx": vol.spacing_zyx, "origin_xyz": vol.origin_xyz,
            "direction": vol.direction, "slab": slab, "slice_thickness_mm": float(thickness) if thickness else None,
        }, timeout=20.0)["volume_id"]
        stop = threading.Event()

        def send(k: int) -> int:
            data = pack_slab(vol.hu[slice(*parts[k])])
            for attempt in range(PART_TRIES):
                if stop.is_set() or entry.dropped:
                    raise RemoteUnavailable("đã dừng gửi ảnh CT")
                if time.monotonic() - t0 > UPLOAD_LIMIT_S:
                    raise RemoteUnavailable("mạng quá chậm để gửi ảnh CT")
                try:
                    api.call("PUT", f"/volumes/{vid}/parts/{k}", data, timeout=PART_TIMEOUT_S)
                    return len(data)
                except RemoteUnavailable:
                    if attempt == PART_TRIES - 1:
                        raise
                    stop.wait(1.0 + attempt)
            raise AssertionError

        pool = ThreadPoolExecutor(UPLOAD_WORKERS, thread_name_prefix="gui-ct")
        try:
            sent = sum(pool.map(send, range(len(parts))))
        except BaseException:
            stop.set()                                     # không đợi các phần đang gửi dở: người dùng cần kết quả
            threading.Thread(target=self._drop, args=(vid,), name="xoa-ct", daemon=True).start()
            raise
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        entry.vid = vid
        seconds = time.monotonic() - t0
        self._mark(True)
        get_logger().info("đã gửi ảnh CT sang máy GPU", extra={
            "event": "remote_upload", "study": study.id[:8],
            "timings": {"upload_s": round(seconds, 2), "megabytes": round(sent / 1e6, 1)}})

    # ---- hai mô hình ------------------------------------------------------
    def _fallback(self, what: str, study: Study, exc: Exception) -> None:
        self._mark(False, str(exc))
        get_logger().warning("chuyển về mô hình tại chỗ", extra={"event": "remote_fallback", "task": what,
                                                                 "study": study.id[:8], "reason": str(exc)})

    def detect(self, study: Study, bundle: Any, min_score: float | None, max_candidates: int | None,
               on_progress: Progress | None = None) -> tuple[DetectResult, RanOn]:
        if self._http is not None:
            t0 = time.perf_counter()
            try:
                res = self._remote_detect(study, bundle, min_score, max_candidates, on_progress)
                res.elapsed_s = round(time.perf_counter() - t0, 3)       # thời gian người dùng phải đợi, gồm cả gửi ảnh
                return res, "remote"
            except (RemoteUnavailable, RemoteRefused) as exc:
                self._fallback("detect", study, exc)
        return detect(study.volume(), bundle, min_score=min_score, max_candidates=max_candidates, on_progress=on_progress), "local"

    def _remote_detect(self, study: Study, bundle: Any, min_score: float | None, max_candidates: int | None,
                       on_progress: Progress | None) -> DetectResult:
        assert self._http is not None
        entry = self._entry(study)
        body = {"model": bundle.label, "sha256": bundle.digest, "min_score": min_score, "max_candidates": max_candidates}
        for attempt in range(2):
            vid = self._ensure(study, entry)
            try:
                for e in self._http.events(f"/volumes/{vid}/detect", body, EVENT_TIMEOUT_S):
                    if e["event"] == "progress" and on_progress is not None:
                        on_progress(int(e["done"]), int(e["total"]))
                    elif e["event"] == "error":
                        if e["code"] == "invalid_request":
                            raise ValueError(e["message"])
                        raise RemoteRefused(int(e["status"]), str(e["code"]), str(e["message"]))
                    elif e["event"] == "result":
                        self._mark(True)
                        r = e["result"]
                        return DetectResult(**{**r, "candidates": [DetectCandidate(**c) for c in r["candidates"]]})
                raise RemoteUnavailable("máy GPU ngắt giữa chừng")
            except RemoteRefused as exc:
                if not self._lost(entry, vid, exc) or attempt:
                    raise
        raise AssertionError

    def _lost(self, entry: _Sent, vid: str, exc: RemoteRefused) -> bool:
        """Máy GPU không còn khối này (vừa khởi động lại, hoặc quá hạn) → True, cần gửi lại."""
        if exc.code not in ("volume_not_found", "volume_incomplete"):
            return False
        with entry.lock:
            if entry.vid == vid:
                entry.vid = None
        return True

    def segment(self, study: Study, click_zyx: tuple[int, int, int], bundle: Any, options: SegmentOptions) -> tuple[SegmentResult, RanOn]:
        """Chỉ dùng máy GPU khi ảnh đã ở sẵn bên đó; chưa gửi xong thì chạy tại chỗ (vài giây) thay vì bắt người dùng đợi."""
        entry = self._sent.get(study.id)
        vid = entry.vid if entry is not None and not entry.lock.locked() else None
        if self._http is not None and entry is not None and vid is not None:
            t0 = time.perf_counter()
            try:
                r = self._http.call("POST", f"/volumes/{vid}/segment", {
                    "model": bundle.label, "sha256": bundle.digest, "click_zyx": click_zyx, "z_range": options.z_range,
                    "radius_mm": options.radius_mm}, timeout=SEGMENT_TIMEOUT_S)
                res = SegmentResult(
                    mask=unpack_mask(r["mask"], study.shape), zs=r["zs"], center_yx=tuple(r["center_yx"]),
                    prob_patches=np.zeros((0, 0, 0), np.float32), measurements=r["measurements"], flags=r["flags"],
                    click_zyx=tuple(r["click_zyx"]), z_range=r["z_range"], model=r["model"],
                    seconds=time.perf_counter() - t0, n_patches=r["n_patches"], info=r["info"])
                self._mark(True)
                return res, "remote"
            except RemoteRefused as exc:
                if exc.code == "no_nodule":
                    raise SegmentError(exc.message) from exc
                if self._lost(entry, vid, exc):
                    self.prepare(study)
                self._fallback("segment", study, exc)
            except (RemoteUnavailable, ValueError, KeyError, TypeError) as exc:
                self._fallback("segment", study, exc)
        return segment(study.volume(), click_zyx, bundle, options), "local"
