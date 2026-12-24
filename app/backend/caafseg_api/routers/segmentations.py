"""Phân đoạn: segment AI, vẽ tay, liệt kê / xem, chỉnh sửa (`revision` + `409`), xóa, nạp mặt nạ NIfTI ngoài, xuất lẻ
(SPECS §12.2; OPEN_ISSUES Y15–Y18). Ghi chú `note` không bao giờ được ghi log."""
from __future__ import annotations

import json
import secrets
from typing import Annotated, Any, Literal

from fastapi import APIRouter, File, Form, Request, Response, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from caafseg.edit import DETECTOR_MODEL_RE, apply_patch, check_note, new_ai_record, new_manual_record
from caafseg.export import DISCLAIMER, export_mask_nifti, overlay_rgb
from caafseg.package import PackageLimits, read_external_mask
from caafseg.segment import SegmentError, SegmentOptions
from caafseg_api import API_PREFIX
from caafseg_api.errors import ApiError, map_errors
from caafseg_api.observability import get_logger
from caafseg_api.routers.common import (compute_of, detector_of, get_study, metrics_of, models_of, seg_detail, seg_summary,
                                        session_headers, settings_of, study_info, store_of)
from caafseg_api.schemas import (ErrorResponse, ManualRequest, PatchRequest, SegmentationDetail, SegmentationList,
                                 SegmentRequest)
from caafseg_api.services.uploads import copy_capped

router = APIRouter(prefix=f"{API_PREFIX}/studies/{{study_id}}/segmentations", tags=["segmentations"])
ERR: dict[int | str, dict[str, Any]] = {c: {"model": ErrorResponse} for c in (400, 404, 409, 413, 415, 422, 503)}


@router.post("", response_model=SegmentationDetail, status_code=201, responses=ERR,
             summary="Segment AI từ một điểm click → mặt nạ 3D (origin: ai); `seed_source` truy vết nguồn điểm click")
def create_ai(request: Request, response: Response, study_id: str, body: SegmentRequest) -> SegmentationDetail:
    study = get_study(request, response, study_id)
    if body.seed_source == "manual_click" and body.detector_model is not None:
        raise ApiError(400, "invalid_request", "detector_model chỉ đi kèm seed_source = auto_detect")
    detector_model = body.detector_model
    if detector_model is not None and not DETECTOR_MODEL_RE.match(detector_model):
        raise ApiError(400, "invalid_request", "detector_model cần dạng id@version")
    if body.seed_source == "auto_detect" and detector_model is None:
        detector_model = detector_of(request).label          # gợi ý đến từ Detector đang phục vụ
    bundle = models_of(request).get(body.model)
    nz, ny, nx = study.shape
    c = body.click
    if not (c.z < nz and c.y < ny and c.x < nx):
        raise ApiError(400, "click_out_of_bounds", f"điểm click {(c.z, c.y, c.x)} nằm ngoài khối {(nz, ny, nx)}")
    m = metrics_of(request)
    radius = study.detected_radius((c.z, c.y, c.x), body.detector_model) if body.seed_source == "auto_detect" else None
    get_logger().info("bắt đầu phân đoạn", extra={"event": "segment_started", "study": study.id[:8], "model": bundle.label})
    try:
        res, ran_on = compute_of(request).segment(study, (c.z, c.y, c.x), bundle,
                                                  SegmentOptions(z_range=body.z_range, radius_mm=radius))
    except SegmentError as exc:
        m.segmentations.labels(bundle.id, bundle.version, "no_nodule").inc()
        raise ApiError(422, "no_nodule", str(exc)) from exc
    m.inference.labels(bundle.id, bundle.version).observe(res.seconds)
    m.segmentations.labels(bundle.id, bundle.version, "ok").inc()
    with map_errors(), study.lock:
        rec = new_ai_record(study.next_sid(), res, seed_source=body.seed_source, detector_model=detector_model)
        study.save_seg(rec, res.mask)
    get_logger().info("segment", extra={"event": "segment", "model": bundle.label, "study": study.id[:8],
                                        "sid": rec.sid, "seed_source": rec.seed_source,
                                        "has_radius": radius is not None, "ran_on": ran_on,
                                        "timings": {"segment_s": round(res.seconds, 3), "n_patches": res.n_patches}})
    return seg_detail(rec, res.mask, seconds=round(res.seconds, 3), n_patches=res.n_patches)


@router.post("/manual", response_model=SegmentationDetail, status_code=201, responses=ERR,
             summary="Tạo phân đoạn vẽ tay (origin: manual, không gọi AI)")
def create_manual(request: Request, response: Response, study_id: str, body: ManualRequest) -> SegmentationDetail:
    study = get_study(request, response, study_id)
    with map_errors(), study.lock:
        rec, mask = new_manual_record(study.next_sid(), body.slices, study.shape, study.hu, study.spacing,
                                      note=body.note)
        study.save_seg(rec, mask)
    get_logger().info("tạo phân đoạn vẽ tay", extra={"event": "manual_created", "study": study.id[:8], "sid": rec.sid})
    return seg_detail(rec, mask)


@router.get("", response_model=SegmentationList, responses=ERR, summary="Danh sách phân đoạn trong phiên")
def list_segs(request: Request, response: Response, study_id: str) -> SegmentationList:
    study = get_study(request, response, study_id)
    with study.lock:
        return SegmentationList(study_id=study.id, segmentations=[seg_summary(study.load_record(s))
                                                                  for s in study.sids()])


@router.get("/{sid}", response_model=SegmentationDetail, responses=ERR,
            summary="Mặt nạ RLE + provenance + số đo (`layer=ai_raw`: bản AI gốc của mặt nạ ai_edited)")
def get_seg(request: Request, response: Response, study_id: str, sid: str,
            layer: Literal["mask", "ai_raw"] = "mask") -> SegmentationDetail:
    study = get_study(request, response, study_id)
    with study.lock:
        rec = study.load_record(sid)
        return seg_detail(rec, study.load_mask(sid, layer), layer=layer)


@router.patch("/{sid}", response_model=SegmentationDetail, responses=ERR,
              summary="Lưu chỉnh sửa (thay / xóa lát) với khóa lạc quan `base_revision` (lệch → 409)")
def patch_seg(request: Request, response: Response, study_id: str, sid: str, body: PatchRequest) -> SegmentationDetail:
    study = get_study(request, response, study_id)
    with map_errors(), study.lock:
        rec = study.load_record(sid)
        raw = study.load_mask(sid, "ai_raw") if rec.has_ai_raw else None
        note = body.note if "note" in body.model_fields_set else ...
        new, mask, raw = apply_patch(rec, study.load_mask(sid), raw, body.base_revision, body.slices,
                                     study.hu, study.spacing, note=note)
        study.save_seg(new, mask, raw if (raw is not None and not rec.has_ai_raw) else None)
    get_logger().info("lưu chỉnh sửa", extra={"event": "seg_patched", "study": study.id[:8], "sid": sid})
    return seg_detail(new, mask)


@router.delete("/{sid}", status_code=204, responses=ERR, summary="Xóa một phân đoạn khỏi phiên")
def delete_seg(request: Request, study_id: str, sid: str) -> Response:
    resp = Response(status_code=204)
    study = get_study(request, resp, study_id)
    with study.lock:
        study.delete_seg(sid)
    return resp


@router.post("/import", response_model=SegmentationDetail, status_code=201, responses=ERR,
             summary="Nạp mặt nạ .nii / .nii.gz từ phần mềm ngoài (origin: manual, source: external_import)")
def import_mask(request: Request, response: Response, study_id: str,
                file: Annotated[UploadFile, File(description="Mặt nạ NIfTI cùng hình học với ca đang mở")],
                note: Annotated[str | None, Form(max_length=500)] = None) -> SegmentationDetail:
    settings = settings_of(request)
    study = get_study(request, response, study_id)
    work = store_of(request).upload_dir()
    try:
        with map_errors():
            check_note(note)
            p = work / "mask.bin"
            copy_capped(file, p, settings.max_upload_bytes)
            limits = PackageLimits(max_slices=settings.max_slices, max_inplane=settings.max_inplane,
                                   max_total_bytes=settings.max_extract_bytes)
            mask = read_external_mask(p, study.volume(), work, limits)
            with study.lock:
                from caafseg.edit import mask_to_slices

                rec, mask = new_manual_record(study.next_sid(), mask_to_slices(mask), study.shape, study.hu,
                                              study.spacing, note=note, source="external_import")
                rec.provenance_verified = False
                study.save_seg(rec, mask)
    finally:
        import shutil

        shutil.rmtree(work, ignore_errors=True)
    get_logger().info("nạp mặt nạ ngoài", extra={"event": "mask_imported", "study": study.id[:8], "sid": rec.sid})
    return seg_detail(rec, mask)


@router.get("/{sid}/export", responses={**ERR, 200: {"content": {
    "application/gzip": {}, "application/json": {}, "image/png": {}}}},
    response_class=Response, summary="Tải kết quả lẻ của một phân đoạn (NIfTI / JSON / PNG)")
def export_seg(request: Request, study_id: str, sid: str,
               format: Literal["nifti", "json", "png"] = "nifti") -> Response:  # noqa: A002
    resp = Response()
    study = get_study(request, resp, study_id)
    headers = session_headers(resp)
    short = study.id[:8]
    with study.lock:
        rec = study.load_record(sid)
        mask = study.load_mask(sid)
        if format == "json":
            d = seg_summary(rec).model_dump(mode="json")
            d.update(disclaimer=DISCLAIMER, ct={k: v for k, v in study_info(study, store_of(request)).items()
                                                if k in ("shape_zyx", "spacing_zyx_mm", "origin_xyz_mm", "direction",
                                                         "source_format")})
            headers["Content-Disposition"] = f'attachment; filename="caafseg_{short}_{sid}.json"'
            return Response(json.dumps(d, ensure_ascii=False, indent=2), media_type="application/json",
                            headers=headers)
        if format == "png":
            import io

            from PIL import Image

            z = rec.measurements.get("max_area_z")
            z = int(z) if z is not None else int(mask.sum(axis=(1, 2)).argmax())
            buf = io.BytesIO()
            Image.fromarray(overlay_rgb(study.hu[z], mask[z])).save(buf, format="PNG")
            headers["Content-Disposition"] = f'attachment; filename="caafseg_{short}_{sid}_z{z}.png"'
            return Response(buf.getvalue(), media_type="image/png", headers=headers)
        out = study.tmp_dir / f"{sid}_{secrets.token_hex(6)}.nii.gz"
        export_mask_nifti(study.volume(), mask, out)
    return FileResponse(out, media_type="application/gzip", filename=f"caafseg_{short}_{sid}.nii.gz", headers=headers,
                        background=BackgroundTask(lambda: out.unlink(missing_ok=True)))
