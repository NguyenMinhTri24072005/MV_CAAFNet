"""Ca chụp: tải lên (CT mới hoặc gói kết quả), lát PNG / HU, gói kết quả, xóa phiên (SPECS §12.2)."""
from __future__ import annotations

import io
import secrets
from typing import Annotated, Any, Literal

import numpy as np
from fastapi import APIRouter, File, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from caafseg.export import WINDOWS, window_to_uint8
from caafseg.package import PackageSegment, package_filename, write_package
from caafseg_api import API_PREFIX, __version__
from caafseg_api.errors import ApiError
from caafseg_api.observability import get_logger
from caafseg_api.routers.common import create_from_upload, get_study, metrics_of, session_headers, store_of, study_info
from caafseg_api.schemas import ErrorResponse, StudyCreated, StudyInfo

router = APIRouter(prefix=API_PREFIX, tags=["studies"])
ERR: dict[int | str, dict[str, Any]] = {c: {"model": ErrorResponse} for c in (400, 404, 413, 415, 422, 503)}


@router.post("/studies", response_model=StudyCreated, status_code=201, responses=ERR,
             summary="Tải ảnh CT (DICOM .zip / NIfTI / .mha / .mhd + .raw) hoặc gói kết quả (tự nhận diện)")
def create_study(request: Request,
                 files: Annotated[list[UploadFile], File(description="1 tệp, hoặc 2 tệp .mhd + .raw")]) -> StudyCreated:
    return create_from_upload(request, files)


@router.post("/studies/import-package", response_model=StudyCreated, status_code=201, responses=ERR,
             summary="Nạp lại gói kết quả CT + SEG (.zip, 6 bước kiểm tra)")
def import_package(request: Request, file: Annotated[UploadFile, File(description="Gói kết quả .zip")]) -> StudyCreated:
    return create_from_upload(request, [file], force_package=True)


@router.get("/studies/{study_id}", response_model=StudyInfo, responses=ERR,
            summary="Thông tin ca + thời điểm hết hạn phiên (đồng thời gia hạn TTL)")
def get_study_info(request: Request, response: Response, study_id: str) -> dict:
    study = get_study(request, response, study_id)
    return study_info(study, store_of(request))


@router.delete("/studies/{study_id}", status_code=204, responses=ERR, summary="Xóa ngay phiên và mọi dữ liệu")
def delete_study(request: Request, study_id: str) -> Response:
    store = store_of(request)
    get_study(request, None, study_id)
    store.delete(study_id)
    metrics_of(request).sessions.set(store.count())
    get_logger().info("xóa ca", extra={"event": "study_deleted", "study": study_id[:8]})
    return Response(status_code=204)


def _slice(request: Request, response: Response | None, study_id: str, z: int):
    study = get_study(request, response, study_id)
    nz = study.shape[0]
    if not 0 <= z < nz:
        raise ApiError(404, "slice_not_found", f"lát z={z} ngoài khối [0, {nz - 1}]")
    return study, np.asarray(study.hu[z])


@router.get("/studies/{study_id}/slices/{z}", response_class=Response, responses={**ERR, 200: {
    "content": {"image/png": {}}, "description": "PNG xám 8 bit, 1 pixel = 1 voxel (không nội suy)"}},
    summary="Ảnh lát PNG theo cửa sổ")
def slice_png(request: Request, study_id: str, z: int,
              window: Literal["lung", "mediastinum", "custom"] = "lung",
              wl: Annotated[float | None, Query(description="Mức cửa sổ (HU) khi window=custom")] = None,
              ww: Annotated[float | None, Query(gt=0, description="Độ rộng cửa sổ (HU) khi window=custom")] = None
              ) -> Response:
    from PIL import Image

    if window == "custom":
        if wl is None or ww is None:
            raise ApiError(400, "invalid_window", "window=custom cần wl và ww")
        win = (wl, ww)
    else:
        win = WINDOWS[window]
    headers: dict[str, str] = {}
    resp = Response()
    study, hu = _slice(request, resp, study_id, z)
    buf = io.BytesIO()
    Image.fromarray(window_to_uint8(hu, win), mode="L").save(buf, format="PNG", compress_level=1)
    headers.update(session_headers(resp))
    headers["Cache-Control"] = "no-store"
    return Response(buf.getvalue(), media_type="image/png", headers=headers)


@router.get("/studies/{study_id}/slices/{z}/hu", response_class=Response, responses={**ERR, 200: {
    "content": {"application/octet-stream": {}},
    "description": "Mảng HU int16 little-endian hàng-ưu-tiên (Y, X); kích thước ở header X-Slice-Shape"}},
    summary="Mảng HU int16 của lát")
def slice_hu(request: Request, study_id: str, z: int) -> Response:
    resp = Response()
    study, hu = _slice(request, resp, study_id, z)
    headers = session_headers(resp)
    headers.update({"X-Slice-Shape": f"{hu.shape[0]},{hu.shape[1]}", "X-Dtype": "int16-le",
                    "X-Spacing-YX": f"{study.spacing[1]},{study.spacing[2]}", "Cache-Control": "no-store"})
    return Response(np.ascontiguousarray(hu, dtype="<i2").tobytes(), media_type="application/octet-stream",
                    headers=headers)


@router.get("/studies/{study_id}/export-package", response_class=FileResponse, responses={**ERR, 200: {
    "content": {"application/zip": {}}, "description": "Gói kết quả CT + SEG (package_schema_version 1)"}},
    summary="Tải gói kết quả .zip của cả ca (stream từ tệp tạm)")
def export_package(request: Request, study_id: str,
                   sids: Annotated[str | None, Query(description="Lọc phân đoạn, ví dụ s001,s003")] = None,
                   include_ai_raw: bool = True) -> FileResponse:
    resp = Response()
    study = get_study(request, resp, study_id)
    with study.lock:
        all_sids = study.sids()
        chosen = all_sids if not sids else [s.strip() for s in sids.split(",") if s.strip()]
        missing = [s for s in chosen if s not in all_sids]
        if missing:
            raise ApiError(404, "segmentation_not_found", f"không có phân đoạn: {', '.join(missing[:10])}")
        segs = []
        for sid in chosen:
            rec = study.load_record(sid)
            raw = study.load_mask(sid, "ai_raw") if (rec.has_ai_raw and include_ai_raw) else None
            segs.append(PackageSegment(rec, study.load_mask(sid), raw))
        info = study.info
        name = package_filename(study.id)
        out = study.tmp_dir / f"{name}.{secrets.token_hex(6)}.zip"
        write_package(out, study.hu, info["spacing_zyx_mm"], info["origin_xyz_mm"], info["direction"], segs,
                      app_version=__version__, source_format=info.get("source_format"),
                      domain_warnings=info.get("domain_warnings"), include_ai_raw=include_ai_raw,
                      workdir=study.tmp_dir)
    get_logger().info("xuất gói", extra={"event": "package_exported", "study": study.id[:8],
                                         "n_segments": len(segs)})
    return FileResponse(out, media_type="application/zip", filename=name, headers=session_headers(resp),
                        background=BackgroundTask(lambda: out.unlink(missing_ok=True)))
