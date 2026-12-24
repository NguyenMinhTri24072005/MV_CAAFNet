"""Dịch vụ mô hình chạy trên máy có GPU (Colab, notebook 22), chỉ phục vụ backend trên laptop (SPECS §21.6).

    WORKER_KEY=... uvicorn --factory caafseg_api.worker:create_worker_app --host 127.0.0.1 --port 8000

Ở đây không có tài khoản, nhật ký truy cập, phân đoạn đã lưu hay ghi chú: tất cả nằm trên laptop. Khối CT chỉ ở trong RAM và
mất khi laptop xóa ca, khi quá hạn hoặc khi tắt máy ảo. Mọi đường dẫn trừ `/healthz` cần `Authorization: Bearer <WORKER_KEY>`.
Yêu cầu nêu đúng `model` và mã băm bundle của laptop; khác thì từ chối (`409 model_mismatch`), nên kết quả không bao giờ đến từ
một mô hình khác với mô hình đang ghi trên giao diện.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import queue
import secrets
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from typing import Annotated, Any, Iterator

import numpy as np
from fastapi import Depends, FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from caafseg.detect import detect
from caafseg.io import Volume
from caafseg.segment import SegmentError, SegmentOptions, segment
from caafseg_api import __version__
from caafseg_api.errors import ApiError, install_handlers
from caafseg_api.observability import get_logger, setup_logging
from caafseg_api.remote_protocol import (MAX_SLAB_BYTES, MIN_KEY_CHARS, PREFIX, PROTOCOL_VERSION, pack_mask,
                                         slab_ranges, unpack_slab)
from caafseg_api.services.detector import DetectorService
from caafseg_api.services.models import ModelService
from caafseg_api.settings import Settings

HEARTBEAT_S = 5.0


class WorkerSettings(Settings):
    worker_key: SecretStr = Field(description="Khóa dùng chung với laptop (REMOTE_MODEL_KEY)")
    worker_max_mb: float = Field(default=3072, gt=0, description="Tổng dung lượng khối CT giữ trong RAM")
    worker_ttl_min: float = Field(default=90, gt=0, description="Bỏ khối CT không dùng tới sau số phút này")


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=(), allow_inf_nan=False)


class VolumeIn(_Body):
    shape_zyx: tuple[int, int, int]
    spacing_zyx: tuple[float, float, float]
    origin_xyz: tuple[float, float, float]
    direction: Annotated[list[float], Field(min_length=9, max_length=9)]
    slice_thickness_mm: float | None = None
    slab: int = Field(ge=1)


class DetectIn(_Body):
    model: str
    sha256: str
    min_score: float | None = None
    max_candidates: int | None = None


class SegmentIn(_Body):
    model: str
    sha256: str
    click_zyx: tuple[int, int, int]
    z_range: tuple[int, int] | None = None
    radius_mm: float | None = None


@dataclass
class Held:
    volume: Volume
    ranges: list[tuple[int, int]]
    missing: set[int]
    used: float = field(default_factory=time.monotonic)


class VolumeCache:
    """Khối CT trong RAM: bỏ ca lâu không dùng nhất khi vượt trần dung lượng hoặc quá hạn."""

    def __init__(self, max_bytes: int, ttl_s: float):
        self.max_bytes, self.ttl_s = max_bytes, ttl_s
        self._items: dict[str, Held] = {}
        self._lock = threading.Lock()

    def add(self, body: VolumeIn, max_slices: int, max_inplane: int) -> tuple[str, Held]:
        nz, ny, nx = body.shape_zyx
        if not (1 <= nz <= max_slices and 1 <= ny <= max_inplane and 1 <= nx <= max_inplane):
            raise ApiError(413, "too_large", "khối CT vượt giới hạn")
        size = 2 * nz * ny * nx
        if size > self.max_bytes or 2 * body.slab * ny * nx > max(MAX_SLAB_BYTES, 2 * ny * nx):
            raise ApiError(413, "too_large", "khối CT vượt giới hạn")
        if min(body.spacing_zyx) <= 0:
            raise ApiError(400, "invalid_request", "spacing phải dương")
        self.purge()
        with self._lock:
            while self._items and size + sum(h.volume.hu.nbytes for h in self._items.values()) > self.max_bytes:
                self._items.pop(min(self._items, key=lambda k: self._items[k].used))
            meta = {} if body.slice_thickness_mm is None else {"slice_thickness_mm": body.slice_thickness_mm}
            vol = Volume(hu=np.zeros((nz, ny, nx), np.int16), spacing_zyx=body.spacing_zyx, origin_xyz=body.origin_xyz,
                         direction=tuple(body.direction), meta=meta)
            ranges = slab_ranges(nz, body.slab)
            held = Held(vol, ranges, set(range(len(ranges))))
            vid = secrets.token_hex(16)
            self._items[vid] = held
        return vid, held

    def get(self, vid: str, complete: bool = True) -> Held:
        with self._lock:
            held = self._items.get(vid)
            if held is None:
                raise ApiError(404, "volume_not_found", "khối CT không còn trên máy GPU")
            held.used = time.monotonic()
            if complete and held.missing:
                raise ApiError(409, "volume_incomplete", f"khối CT còn thiếu {len(held.missing)} phần")
        return held

    def drop(self, vid: str) -> None:
        with self._lock:
            self._items.pop(vid, None)

    def purge(self) -> None:
        old = time.monotonic() - self.ttl_s
        with self._lock:
            for vid in [k for k, h in self._items.items() if h.used < old]:
                del self._items[vid]

    def __len__(self) -> int:
        return len(self._items)


def _pick(svc: Any, body: DetectIn | SegmentIn) -> Any:
    """Bundle đúng `id@version` và đúng mã băm mà laptop đang dùng."""
    bundle = svc.default if svc.default is not None and svc.default.label == body.model else svc.get(body.model)
    if not hmac.compare_digest(str(bundle.digest), body.sha256):
        raise ApiError(409, "model_mismatch", f"{body.model} trên máy GPU khác bản trên laptop")
    return bundle


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def create_worker_app(settings: WorkerSettings | None = None) -> FastAPI:
    settings = settings or WorkerSettings()                                    # type: ignore[call-arg]
    key = settings.worker_key.get_secret_value().strip()
    if len(key) < MIN_KEY_CHARS:
        raise RuntimeError(f"WORKER_KEY cần ít nhất {MIN_KEY_CHARS} ký tự")
    setup_logging(settings.log_level)
    log = get_logger()
    models = ModelService(settings.model_store, settings.registry_path, settings.model_override)
    detector = DetectorService(settings.model_store, settings.detect_registry_path)
    cache = VolumeCache(int(settings.worker_max_mb * 1024 ** 2), settings.worker_ttl_min * 60)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await asyncio.to_thread(models.load_default)
        await asyncio.to_thread(detector.load_default)

        async def purge_loop() -> None:
            while True:
                await asyncio.sleep(settings.purge_interval_s)
                cache.purge()

        task = asyncio.create_task(purge_loop())
        try:
            yield
        finally:
            task.cancel()

    def authorize(request: Request) -> None:
        sent = request.headers.get("authorization", "").encode("utf-8", "replace")
        if not hmac.compare_digest(sent, f"Bearer {key}".encode()):
            raise ApiError(401, "bad_worker_key", "sai khóa của dịch vụ mô hình")

    app = FastAPI(title="caafseg worker", version=__version__, openapi_url=None, docs_url=None, redoc_url=None, lifespan=lifespan)
    app.state.models, app.state.detector, app.state.cache = models, detector, cache
    install_handlers(app)
    guard = [Depends(authorize)]

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get(f"{PREFIX}/info", dependencies=guard)
    def info() -> dict[str, Any]:
        seg, det = models.default, detector.default
        return {"protocol": PROTOCOL_VERSION, "app_version": __version__, "volumes": len(cache),
                "segmentor": {"label": seg.label, "sha256": seg.digest, "provider": seg.model.ort_provider} if seg else None,
                "detector": {"label": det.label, "sha256": det.digest, "provider": det.session.ort_provider} if det else None}

    @app.post(f"{PREFIX}/volumes", status_code=201, dependencies=guard)
    def add_volume(body: VolumeIn) -> dict[str, Any]:
        vid, held = cache.add(body, settings.max_slices, settings.max_inplane)
        return {"volume_id": vid, "parts": len(held.ranges)}

    @app.put(f"{PREFIX}/volumes/{{vid}}/parts/{{part}}", status_code=204, dependencies=guard)
    async def put_part(request: Request, vid: str, part: int) -> Response:
        held = cache.get(vid, complete=False)
        if not 0 <= part < len(held.ranges):
            raise ApiError(404, "part_not_found", "không có phần này")
        a, b = held.ranges[part]
        shape = (b - a, *held.volume.shape[1:])
        cap = 2 * int(np.prod(shape)) + 64 * 1024                              # zlib có thể nở rất ít khi dữ liệu là nhiễu
        buf = bytearray()
        async for chunk in request.stream():
            buf += chunk
            if len(buf) > cap:
                raise ApiError(413, "too_large", "phần dữ liệu lớn hơn khai báo")
        try:
            held.volume.hu[a:b] = await asyncio.to_thread(unpack_slab, bytes(buf), shape)
        except ValueError as exc:
            raise ApiError(400, "invalid_part", str(exc)) from exc
        if part in held.missing:
            held.missing.discard(part)
            if not held.missing:
                log.info("đã nhận đủ ảnh CT", extra={"event": "volume_ready", "study": vid[:8]})
        return Response(status_code=204)

    @app.delete(f"{PREFIX}/volumes/{{vid}}", status_code=204, dependencies=guard)
    def drop_volume(vid: str) -> Response:
        cache.drop(vid)
        return Response(status_code=204)

    @app.post(f"{PREFIX}/volumes/{{vid}}/detect", dependencies=guard)
    def run_detect(vid: str, body: DetectIn) -> StreamingResponse:
        """Trả luồng sự kiện: `progress`, `alive` (giữ đường hầm không bị ngắt), rồi đúng một `result` hoặc `error`."""
        held, bundle = cache.get(vid), _pick(detector, body)
        events: queue.Queue[dict[str, Any]] = queue.Queue()
        who = {"study": vid[:8], "model": bundle.label}

        def job() -> None:
            try:
                with detector.running():
                    log.info("bắt đầu quét", extra={"event": "detect_started", **who})
                    res = detect(held.volume, bundle, min_score=body.min_score, max_candidates=body.max_candidates,
                                 on_progress=lambda done, total: events.put({"event": "progress", "done": done, "total": total}))
                log.info("detect", extra={"event": "detect", **who, "n_candidates": len(res.candidates), "flags": list(res.flags),
                                          "timings": {"detect_s": res.elapsed_s, "n_windows": res.n_windows, **res.timings}})
                events.put({"event": "result", "result": asdict(res)})
            except ApiError as exc:
                events.put({"event": "error", "status": exc.status, "code": exc.code, "message": exc.message})
            except ValueError as exc:
                events.put({"event": "error", "status": 400, "code": "invalid_request", "message": str(exc)})
            except Exception as exc:                                           # laptop cần biết để tự chạy tại chỗ
                log.error("quét lỗi", extra={"event": "worker_failed", "exc_type": type(exc).__name__, **who})
                events.put({"event": "error", "status": 500, "code": "worker_failed", "message": type(exc).__name__})

        threading.Thread(target=job, name="detect", daemon=True).start()

        def stream() -> Iterator[str]:
            while True:
                try:
                    e = events.get(timeout=HEARTBEAT_S)
                except queue.Empty:
                    e = {"event": "alive"}
                yield _sse(e)
                if e["event"] in ("result", "error"):
                    return

        # text/event-stream: cloudflared và ngrok chuyển ngay từng dòng, không gom lại
        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})

    @app.post(f"{PREFIX}/volumes/{{vid}}/segment", dependencies=guard)
    def run_segment(vid: str, body: SegmentIn) -> Response:
        held, bundle = cache.get(vid), _pick(models, body)
        try:
            res = segment(held.volume, body.click_zyx, bundle, SegmentOptions(z_range=body.z_range, radius_mm=body.radius_mm))
        except SegmentError as exc:
            raise ApiError(422, "no_nodule", str(exc)) from exc
        log.info("segment", extra={"event": "segment", "study": vid[:8], "model": bundle.label,
                                   "timings": {"segment_s": round(res.seconds, 3), "n_patches": res.n_patches}})
        out = {**res.to_dict(), "zs": [int(z) for z in res.zs], "mask": pack_mask(res.mask)}
        return Response(json.dumps(out, ensure_ascii=False), media_type="application/json")

    @app.get("/readyz")
    def readyz() -> JSONResponse:
        ok = models.default is not None and detector.default is not None
        return JSONResponse({"status": "ready" if ok else "not_ready"}, status_code=200 if ok else 503)

    return app
