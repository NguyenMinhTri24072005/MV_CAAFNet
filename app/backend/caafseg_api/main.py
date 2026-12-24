"""Ứng dụng FastAPI (SPECS §12.1–12.2). `create_app(settings)` cho test; `app` cho uvicorn (`--workers 1`).

Middleware (ngoài → trong): CORS (chỉ origin cấu hình) → giới hạn dung lượng thân request (`413` trước khi parse
multipart: chặn theo `Content-Length` và đếm từng byte khi không có header) → `request_id` + log JSON + chỉ số Prometheus
→ cổng đăng nhập và nhật ký truy cập (`AuthGate`, chỉ khi `AUTH_ENABLED`, SPECS §21.4).
Khi khởi động: xóa thư mục phiên còn sót, nạp + tự kiểm bundle mặc định, nạp Detector 3D `production` nếu có
(`registry_detect.yaml`; không có → chế độ chỉ phân đoạn, `Z9`), chạy vòng dọn phiên hết hạn định kỳ.
"""
from __future__ import annotations

import asyncio
import re
import secrets
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from caafseg_api import API_PREFIX, __version__
from caafseg_api.auth_gate import AuthGate
from caafseg_api.errors import error_body, install_handlers
from caafseg_api.observability import Metrics, get_logger, request_id_var, setup_logging
from caafseg_api.routers import admin, auth as auth_router, detect, health, meta, segmentations, studies
from caafseg_api.services.auth import SYSTEM_USER, AuthService
from caafseg_api.services.compute import ComputeService
from caafseg_api.services.detector import DetectorService
from caafseg_api.services.models import ModelService
from caafseg_api.services.sessions import SessionStore
from caafseg_api.settings import Settings

REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9-]{1,64}$")
MULTIPART_OVERHEAD = 1024 ** 2          # phần đầu / ranh giới multipart ngoài dữ liệu tệp


class _TooLarge(Exception):
    pass


class BodySizeLimit:
    """Trả `413` khi thân request vượt `MAX_UPLOAD_MB` (+ 1 MiB overhead multipart), trước khi lưu tệp tạm."""

    def __init__(self, app: ASGIApp, max_bytes: int):
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        cl = headers.get(b"content-length")
        if cl is not None and cl.isdigit() and int(cl) > self.max_bytes:
            await self._reject(send)
            return
        seen = 0
        started = False

        async def limited_receive() -> Message:
            nonlocal seen
            msg = await receive()
            if msg["type"] == "http.request":
                seen += len(msg.get("body", b""))
                if seen > self.max_bytes:
                    raise _TooLarge
            return msg

        async def tracking_send(msg: Message) -> None:
            nonlocal started
            if msg["type"] == "http.response.start":
                started = True
            await send(msg)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _TooLarge:
            if not started:
                await self._reject(send)

    @staticmethod
    async def _reject(send: Send) -> None:
        import json

        body = json.dumps(error_body("too_large", "thân request vượt giới hạn MAX_UPLOAD_MB"),
                          ensure_ascii=False).encode()
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


class RequestContext:
    """`request_id` (nhận từ `X-Request-ID` nếu hợp lệ) + log JSON mỗi request + chỉ số Prometheus theo mẫu đường dẫn."""

    def __init__(self, app: ASGIApp, metrics: Metrics):
        self.app, self.metrics = app, metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        rid = headers.get(b"x-request-id", b"").decode("latin-1")
        rid = rid if REQUEST_ID_RE.match(rid) else secrets.token_hex(8)
        token = request_id_var.set(rid)
        t0 = time.perf_counter()
        status = {"code": 500}

        async def send_wrapper(msg: Message) -> None:
            if msg["type"] == "http.response.start":
                status["code"] = msg["status"]
                msg.setdefault("headers", [])
                msg["headers"] = list(msg["headers"]) + [(b"x-request-id", rid.encode())]
            await send(msg)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            dt = time.perf_counter() - t0
            route = getattr(scope.get("route"), "path", None) or "unmatched"
            method = scope.get("method", "-")
            self.metrics.requests.labels(method, route, str(status["code"])).inc()
            self.metrics.latency.labels(method, route).observe(dt)
            get_logger().info("request", extra={"method": method, "route": route, "status": status["code"],
                                                "duration_ms": round(dt * 1000, 1), "event": "request"})
            request_id_var.reset(token)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    setup_logging(settings.log_level)
    metrics = Metrics()
    store = SessionStore(settings.session_dir, settings.session_ttl_min * 60, settings.max_sessions)
    models = ModelService(settings.model_store, settings.registry_path, settings.model_override)
    detector = DetectorService(settings.model_store, settings.detect_registry_path)
    remote_key = settings.remote_model_key.get_secret_value().strip() if settings.remote_model_key else None
    compute = ComputeService(settings.remote_model_url, remote_key)
    if compute.remote:
        store.on_remove = compute.forget

    auth: AuthService | None = None
    if settings.auth_enabled:
        auth = AuthService(settings.auth_dir, settings.auth_idle_min * 60, settings.auth_max_hours * 3600,
                           retention_days=settings.audit_retention_days)

    def log_expired(study) -> None:
        assert auth is not None
        owner = auth.get_user(study.owner) if study.owner is not None else None
        try:
            auth.record(SYSTEM_USER, "expire", study=study.id, detail=f"ca của {owner.username}" if owner else None)
        except Exception as exc:                                    # vòng dọn phiên không được dừng vì nhật ký
            get_logger().error("không ghi được nhật ký truy cập", extra={"event": "audit_failed",
                                                                         "exc_type": type(exc).__name__})

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if auth is not None:
            await asyncio.to_thread(auth.open)
            if not auth.has_active_admin():
                auth.close()
                raise RuntimeError("AUTH_ENABLED bật nhưng chưa có tài khoản quản trị. "
                                   "Chạy: uv run python -m caafseg_api.users ensure-admin")
            store.on_expire = log_expired
        n = store.startup_cleanup()
        if auth is not None:
            auth.purge()
            auth.record(SYSTEM_USER, "startup", detail=f"xóa {n} thư mục phiên còn sót")
        get_logger().info("khởi động", extra={"event": "startup", "n_segments": n})
        if settings.load_model_on_startup:
            b = await asyncio.to_thread(models.load_default)
            if b is not None:
                metrics.model_info.labels(b.id, b.version).set(1)
        if settings.load_detector_on_startup:
            d = await asyncio.to_thread(detector.load_default)
            if d is not None:
                metrics.detector_info.labels(d.id, d.version).set(1)
        if compute.remote:
            get_logger().info("mô hình chạy trên máy GPU, dự phòng tại chỗ", extra={"event": "remote_enabled"})
            asyncio.get_running_loop().run_in_executor(None, compute.status)

        async def purge_loop():
            while True:
                await asyncio.sleep(settings.purge_interval_s)
                await asyncio.to_thread(store.purge_expired)
                if auth is not None:
                    await asyncio.to_thread(auth.purge)
                metrics.sessions.set(store.count())

        task = asyncio.create_task(purge_loop())
        try:
            yield
        finally:
            task.cancel()
            if auth is not None:
                auth.close()

    app = FastAPI(
        title="caafseg API",
        version=__version__,
        description=("Phân đoạn & chỉnh sửa mặt nạ nốt phổi trên CT (CAAF-ResUNet, ONNX Runtime CPU). "
                     "**Công cụ nghiên cứu, không phải thiết bị y tế, không dùng cho chẩn đoán.** "
                     "Số đo là số đo hình học tái lập được từ mặt nạ, không phải phép đo đã kiểm định lâm sàng."),
        openapi_url=f"{API_PREFIX}/openapi.json", docs_url=f"{API_PREFIX}/docs", redoc_url=None,
        lifespan=lifespan,
    )
    app.state.settings, app.state.store, app.state.models, app.state.metrics = settings, store, models, metrics
    app.state.detector, app.state.auth, app.state.compute = detector, auth, compute
    install_handlers(app)
    for r in (health.router, meta.router, studies.router, segmentations.router, detect.router, admin.router,
              auth_router.router):
        app.include_router(r)
    if auth is not None:
        token = settings.admin_token.get_secret_value() if settings.admin_token else None
        app.add_middleware(AuthGate, auth=auth, admin_token=token)
    app.add_middleware(RequestContext, metrics=metrics)
    app.add_middleware(BodySizeLimit, max_bytes=settings.max_upload_bytes + MULTIPART_OVERHEAD)
    if settings.cors_origin_list:
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origin_list, allow_credentials=False,
                           allow_methods=["GET", "POST", "PATCH", "DELETE"], allow_headers=["*"],
                           expose_headers=["X-Request-ID", "X-Session-Expires-At", "X-Slice-Shape", "X-Dtype",
                                           "X-Spacing-YX", "Content-Disposition"])
    return app


def __getattr__(name: str):
    # `uvicorn caafseg_api.main:app` — tạo app lười để import module (test, xuất OpenAPI) không đọc biến môi trường.
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
