"""Tiện ích dùng chung của các router: truy cập trạng thái app, đổi bản ghi → schema, tạo ca từ tệp tải lên."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from fastapi import Request, Response, UploadFile

from caafseg.edit import SegRecord, mask_to_slices
from caafseg.package import PackageLimits, read_package
from caafseg.segment import domain_flags
from caafseg_api.errors import ApiError, map_errors
from caafseg_api.observability import Metrics, get_logger
from caafseg_api.schemas import SegmentationDetail, SegmentationSummary, StudyCreated, StudyInfo
from caafseg_api.services.compute import ComputeService
from caafseg_api.services.detector import DetectorService
from caafseg_api.services.models import ModelService
from caafseg_api.services.sessions import SessionStore, Study, iso
from caafseg_api.services.uploads import read_staged_volume, stage
from caafseg_api.settings import Settings

EXPIRES_HEADER = "X-Session-Expires-At"


def settings_of(request: Request) -> Settings:
    return request.app.state.settings


def store_of(request: Request) -> SessionStore:
    return request.app.state.store


def models_of(request: Request) -> ModelService:
    return request.app.state.models


def metrics_of(request: Request) -> Metrics:
    return request.app.state.metrics


def detector_of(request: Request) -> DetectorService:
    return request.app.state.detector


def compute_of(request: Request) -> ComputeService:
    return request.app.state.compute


def current_user_id(request: Request) -> int | None:
    """Id người đang đăng nhập; None khi đăng nhập tắt (`AuthGate` đã chặn yêu cầu chưa đăng nhập)."""
    u = getattr(request.state, "user", None)
    if u is None and request.app.state.auth is not None:
        raise ApiError(401, "not_authenticated", "cần đăng nhập")
    return u.id if u is not None else None


def get_study(request: Request, response: Response | None, study_id: str) -> Study:
    """Lấy ca + gia hạn TTL (trượt) + đặt header hết hạn."""
    store = store_of(request)
    study = store.get(study_id, current_user_id(request))
    if response is not None:
        response.headers[EXPIRES_HEADER] = iso(store.expires_at(study))
    return study


def session_headers(response: Response) -> dict[str, str]:
    """Chỉ chép header phiên từ `Response()` tạm sang response thật. KHÔNG chép cả `resp.headers`: `Response()` rỗng có
    `content-length: 0`, uvicorn sẽ cắt thân trả về thành 0 byte (TestClient không cắt nên test cũ không thấy)."""
    v = response.headers.get(EXPIRES_HEADER)
    return {EXPIRES_HEADER: v} if v else {}


def study_info(study: Study, store: SessionStore) -> dict:
    i = study.info
    return StudyInfo(study_id=study.id, kind=i["kind"], shape_zyx=i["shape_zyx"], spacing_zyx_mm=i["spacing_zyx_mm"],
                     origin_xyz_mm=i["origin_xyz_mm"], direction=i["direction"], source_format=i.get("source_format"),
                     domain_warnings=i.get("domain_warnings") or [], created_at=i["created_at"],
                     expires_at=iso(store.expires_at(study)), session_ttl_min=store.ttl_s / 60.0).model_dump()


def seg_summary(rec: SegRecord) -> SegmentationSummary:
    return SegmentationSummary.model_validate(rec.to_dict())


def seg_detail(rec: SegRecord, mask: np.ndarray, layer: str = "mask", **extra) -> SegmentationDetail:
    d = rec.to_dict()
    d.update(layer=layer, shape_yx=list(mask.shape[1:]),
             slices={str(z): c for z, c in mask_to_slices(mask).items()}, **extra)
    return SegmentationDetail.model_validate(d)


def domain_warnings(models: ModelService, volume) -> list[str]:
    b = models.default
    if b is None:
        return []
    dom = {k: v for k, v in b.domain.items() if k != "diameter_mm"}
    return domain_flags(volume, {}, dom)


def create_from_upload(request: Request, files: list[UploadFile], force_package: bool = False) -> StudyCreated:
    """Chép tệp → nhận diện (CT mới hay gói kết quả) → đọc → tạo ca. Tên tệp gốc không được dùng ở đâu cả."""
    settings, store, models = settings_of(request), store_of(request), models_of(request)
    log = get_logger()
    owner = current_user_id(request)
    store.check_capacity()
    work = store.upload_dir()
    try:
        with map_errors():
            staged = stage(files, work, settings)
            if force_package and staged.kind != "package":
                raise ApiError(400, "not_a_package", "tệp không phải gói kết quả (.zip có package.json ở gốc)")
            if staged.kind == "package":
                limits = PackageLimits(max_slices=settings.max_slices, max_inplane=settings.max_inplane,
                                       max_total_bytes=settings.max_extract_bytes,
                                       max_segments=settings.max_segments)
                imp = read_package(staged.path, work, limits)
                vol = imp.volume
                src = imp.manifest.get("ct", {}).get("source_format")
                vol.meta["source_format"] = src
                study = store.create(vol, "package", domain_warnings(models, vol), owner)
                for seg in imp.segments:
                    study.save_seg(seg.record, seg.mask, seg.ai_raw)
                n = max([int(s.record.sid[1:]) for s in imp.segments
                         if s.record.sid[:1] == "s" and s.record.sid[1:].isdigit()] or [0])
                study.info["next_sid"] = n + 1
                study.save_info()
                warnings = list(imp.warnings)
                segs = [seg_summary(s.record) for s in imp.segments]
            else:
                vol = read_staged_volume(staged, settings)
                study = store.create(vol, "ct", domain_warnings(models, vol), owner)
                warnings, segs = [], []
        log.info("tạo ca", extra={"event": "study_created", "kind": study.info["kind"], "study": study.id[:8],
                                  "n_segments": len(segs)})
        metrics_of(request).sessions.set(store.count())
        request.state.audit_study = study.id
        compute_of(request).prepare(study)
        return StudyCreated(**study_info(study, store), segmentations=segs, warnings=warnings)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def save_upload_capped(upload: UploadFile, dest: Path, max_bytes: int) -> Path:
    from caafseg_api.services.uploads import copy_capped

    copy_capped(upload, dest, max_bytes)
    return dest
