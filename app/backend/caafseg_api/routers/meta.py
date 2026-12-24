"""`GET /api/v1/info`, `GET /api/v1/models` (SPECS §12.2)."""
from __future__ import annotations

from fastapi import APIRouter, Request

import caafseg
from caafseg.export import DISCLAIMER
from caafseg.measure import MEASURE_VERSION
from caafseg.package import PACKAGE_SCHEMA_VERSION
from caafseg_api import API_PREFIX, __version__
from caafseg_api.routers.common import compute_of, detector_of, models_of, settings_of
from caafseg_api.schemas import DetectorEntry, InfoResponse, Limits, ModelEntry, ModelsResponse

router = APIRouter(prefix=API_PREFIX, tags=["meta"])


def _model_card(bundle) -> dict | None:
    if bundle is None:
        return None
    m = bundle.meta
    keep = ("id", "version", "training", "metrics", "domain", "intended_use", "limitations")
    card = {k: m[k] for k in keep if k in m}
    card["threshold"] = bundle.threshold
    card["interface_version"] = bundle.interface_version
    return card


@router.get("/info", response_model=InfoResponse, summary="Phiên bản, mô hình đang dùng, cảnh báo mục đích sử dụng")
def info(request: Request) -> InfoResponse:
    s, models, det = settings_of(request), models_of(request), detector_of(request)
    b = models.default
    return InfoResponse(
        detector_available=det.available, detector_model=det.label, compute=compute_of(request).status(),
        app_version=__version__, caafseg_version=caafseg.__version__, model=b.label if b else None,
        model_ready=b is not None, model_card=_model_card(b), disclaimer=DISCLAIMER,
        measure_version=MEASURE_VERSION, package_schema_version=PACKAGE_SCHEMA_VERSION,
        limits=Limits(max_upload_mb=s.max_upload_mb, max_slices=s.max_slices, max_inplane=s.max_inplane,
                      session_ttl_min=s.session_ttl_min, max_sessions=s.max_sessions))


@router.get("/models", response_model=ModelsResponse,
            summary="Bundle phân đoạn (registry.yaml) và Detector 3D (registry_detect.yaml) cùng stage")
def models(request: Request) -> ModelsResponse:
    svc = models_of(request)
    default = svc.default.label if svc.default else None
    loaded = set(svc._cache)
    out = []
    for e in svc.entries():
        label = f"{e.get('id')}@{e.get('version')}"
        out.append(ModelEntry(id=str(e.get("id")), version=str(e.get("version")), label=label,
                              stage=str(e.get("stage")), sha256=str(e.get("sha256")), is_default=label == default,
                              loaded=label in loaded))
    det = detector_of(request)
    det_default, det_loaded = det.label, det.loaded_labels()
    detectors = []
    for e in det.entries():
        label = f"{e.get('id')}@{e.get('version')}"
        detectors.append(DetectorEntry(id=str(e.get("id")), version=str(e.get("version")), label=label,
                                       stage=str(e.get("stage")), sha256=str(e.get("sha256")),
                                       is_default=label == det_default, loaded=label in det_loaded))
    return ModelsResponse(default=default, bundles=out, default_detector=det_default, detectors=detectors)
