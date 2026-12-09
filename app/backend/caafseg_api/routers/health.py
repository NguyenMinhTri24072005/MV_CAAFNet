"""`/healthz`, `/readyz`, `/metrics` (SPECS §12.2, §13.6)."""
from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from caafseg_api.routers.common import metrics_of, models_of, store_of
from caafseg_api.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/healthz", response_model=HealthResponse, summary="Tiến trình còn sống")
def healthz() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get("/readyz", response_model=HealthResponse, summary="Sẵn sàng: bundle mặc định đã nạp và tự kiểm 1 patch",
            responses={503: {"model": HealthResponse}})
def readyz(request: Request):
    b = models_of(request).default
    if b is None:
        return JSONResponse(HealthResponse(status="not_ready").model_dump(), status_code=503)
    return HealthResponse(status="ready", model=b.label)


@router.get("/metrics", summary="Chỉ số Prometheus", response_class=Response)
def metrics(request: Request) -> Response:
    m = metrics_of(request)
    m.sessions.set(store_of(request).count())
    return Response(generate_latest(m.registry), media_type=CONTENT_TYPE_LATEST)
