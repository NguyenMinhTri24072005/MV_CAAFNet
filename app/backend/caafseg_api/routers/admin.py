"""Tác vụ quản trị (SPECS §12.2, §16.2) — cần `ADMIN_TOKEN` (header `Authorization: Bearer <token>`),
hoặc phiên đăng nhập của quản trị viên khi `AUTH_ENABLED` bật (§21.4).

- `POST /api/v1/admin/reload-detect-registry`: đọc lại `registry_detect.yaml`, kiểm `SHA256SUMS` + mã băm registry và tự
  kiểm 1 cửa sổ `96³` giả trên bundle Detector `production` mới rồi mới tráo phiên ONNX; lỗi → giữ nguyên bundle đang
  chạy (`swapped: false`). Dùng cho thay nóng Detector ở Phase 18.3 (không build lại image).
- `POST /api/v1/admin/reload-registry` (Phase 20.3): như trên cho bundle phân đoạn mặc định của `registry.yaml`. Là tác vụ
  vận hành, giao diện web không gọi, nên để `include_in_schema=False`: `openapi.json` và kiểu sinh cho frontend giữ nguyên.
`ADMIN_TOKEN` không đặt → `403 admin_disabled`; thiếu / sai token → `401 unauthorized` (so sánh hằng thời gian).
"""
from __future__ import annotations

import asyncio
import secrets
from typing import Annotated, Any

from fastapi import APIRouter, Header, Request

from caafseg_api import API_PREFIX
from caafseg_api.errors import ApiError
from caafseg_api.routers.common import detector_of, metrics_of, models_of, settings_of
from caafseg_api.schemas import ErrorResponse, ReloadDetectResponse, ReloadModelResponse

router = APIRouter(prefix=f"{API_PREFIX}/admin", tags=["admin"])
ERR: dict[int | str, dict[str, Any]] = {c: {"model": ErrorResponse} for c in (401, 403)}


def require_admin(request: Request, authorization: str | None) -> None:
    user = getattr(request.state, "user", None)
    if user is not None and user.is_admin and not authorization:
        return                                  # quản trị viên đã đăng nhập (§21.4)
    token = settings_of(request).admin_token
    expected = token.get_secret_value() if token is not None else ""
    if not expected:
        raise ApiError(403, "admin_disabled", "tác vụ quản trị bị tắt (chưa đặt ADMIN_TOKEN)")
    scheme, _, given = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not secrets.compare_digest(given.strip().encode(), expected.encode()):
        raise ApiError(401, "unauthorized", "thiếu hoặc sai ADMIN_TOKEN", headers={"WWW-Authenticate": "Bearer"})


@router.post("/reload-detect-registry", response_model=ReloadDetectResponse, responses=ERR,
             summary="Đọc lại registry_detect.yaml, kiểm SHA-256 + tự kiểm 1 cửa sổ 96³ rồi tráo Detector "
                     "(lỗi → giữ bundle cũ)")
async def reload_detect_registry(
        request: Request,
        authorization: Annotated[str | None, Header(description="Bearer <ADMIN_TOKEN>")] = None) -> ReloadDetectResponse:
    require_admin(request, authorization)
    svc = detector_of(request)
    old = svc.default
    out = await asyncio.to_thread(svc.reload)
    if out["swapped"]:
        gauge = metrics_of(request).detector_info
        if old is not None:
            gauge.labels(old.id, old.version).set(0)
        new = svc.default
        if new is not None:
            gauge.labels(new.id, new.version).set(1)
    return ReloadDetectResponse(**out)


@router.post("/reload-registry", response_model=ReloadModelResponse, responses=ERR, include_in_schema=False)
async def reload_registry(
        request: Request,
        authorization: Annotated[str | None, Header(description="Bearer <ADMIN_TOKEN>")] = None) -> ReloadModelResponse:
    require_admin(request, authorization)
    svc = models_of(request)
    old = svc.default
    out = await asyncio.to_thread(svc.reload)
    if out["swapped"]:
        gauge = metrics_of(request).model_info
        if old is not None:
            gauge.labels(old.id, old.version).set(0)
        new = svc.default
        if new is not None:
            gauge.labels(new.id, new.version).set(1)
    return ReloadModelResponse(**out)
