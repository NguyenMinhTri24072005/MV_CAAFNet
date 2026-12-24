"""`POST /api/v1/studies/{study_id}/detect` — phát hiện nốt tự động toàn khối trên ca đang mở (SPECS §16.2; OPEN_ISSUES
`Z7`, `Z9`, `Z11`).

Chỉ chạy Detector, trả danh sách gợi ý Top-K để bác sĩ duyệt; **không tạo / sửa phân đoạn nào** (bước "Phân đoạn điểm
này" là `POST .../segmentations` với `seed_source: "auto_detect"`). Vị trí và bán kính của các ứng viên được giữ trong
thư mục phiên (`last_detect.json`) để bước phân đoạn tự tra bán kính (SPECS §20.5), không đổi schema API. Chưa nạp Detector → `503 detector_unavailable`;
đang có lượt khác chạy → `503 detector_busy` + `Retry-After`. Gia hạn TTL phiên trước và sau khi chạy (CPU có thể mất
vài phút). Log JSON chỉ ghi mẫu đường dẫn, `model`, 8 ký tự đầu `study_id`, thời gian, số ứng viên và cờ — không tọa độ,
không dữ liệu ảnh / tag DICOM.
"""
from __future__ import annotations

from typing import Annotated, Any, Callable

from fastapi import APIRouter, Body, Request, Response

from caafseg.detect import detect
from caafseg_api import API_PREFIX
from caafseg_api.errors import ApiError
from caafseg_api.observability import get_logger
from caafseg_api.routers.common import detector_of, get_study, metrics_of
from caafseg_api.schemas import DetectCandidateOut, DetectRequest, DetectResponse, ErrorResponse

router = APIRouter(prefix=API_PREFIX, tags=["detect"])
ERR: dict[int | str, dict[str, Any]] = {c: {"model": ErrorResponse} for c in (400, 404, 503)}


def progress_logger(who: dict[str, Any]) -> Callable[[int, int], None]:
    """Ghi tiến độ quét vào log, nhiều nhất một dòng cho mỗi 10%."""
    last = -1

    def report(done: int, total: int) -> None:
        nonlocal last
        step = 10 * done // max(total, 1)
        if step > last:
            last = step
            get_logger().info("đang quét", extra={"event": "detect_progress", "done": done, "total": total, **who})

    return report


@router.post("/studies/{study_id}/detect", response_model=DetectResponse, responses=ERR,
             summary="Quét gợi ý nốt (Detector 3D, CPU) trên toàn khối — trả Top-K ứng viên (z, y, x) để bác sĩ duyệt")
def run_detect(request: Request, response: Response, study_id: str,
               body: Annotated[DetectRequest | None, Body()] = None) -> DetectResponse:
    body = body or DetectRequest()
    study = get_study(request, response, study_id)
    svc = detector_of(request)
    bundle = svc.get(body.model)
    m = metrics_of(request)
    who = {"study": study.id[:8], "model": bundle.label}
    with svc.running():
        get_logger().info("bắt đầu quét", extra={"event": "detect_started", **who})
        try:
            res = detect(study.volume(), bundle, min_score=body.min_score, max_candidates=body.max_candidates,
                         on_progress=progress_logger(who))
        except ValueError as exc:
            m.detections.labels(bundle.id, bundle.version, "error").inc()
            raise ApiError(400, "invalid_request", str(exc)) from exc
    get_study(request, response, study_id)          # gia hạn TTL lần nữa sau lượt chạy dài
    study.save_last_detect(res.model, [{"z": c.zyx[0], "y": c.zyx[1], "x": c.zyx[2], "radius_mm": c.diameter_mm / 2.0}
                                       for c in res.candidates])
    m.detect_seconds.labels(bundle.id, bundle.version).observe(res.elapsed_s)
    m.detections.labels(bundle.id, bundle.version, "ok" if res.candidates else "empty").inc()
    get_logger().info("detect", extra={"event": "detect", "model": res.model, "study": study.id[:8],
                                       "n_candidates": len(res.candidates), "flags": list(res.flags),
                                       "timings": {"detect_s": res.elapsed_s, "n_windows": res.n_windows,
                                                   **res.timings}})
    return DetectResponse(detector_model=res.model, elapsed_s=res.elapsed_s,
                          candidates=[DetectCandidateOut(**c.to_dict()) for c in res.candidates],
                          flags=res.flags, min_score=res.min_score, n_windows=res.n_windows)
