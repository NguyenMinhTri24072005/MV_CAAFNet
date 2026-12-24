"""Log JSON không PHI + chỉ số Prometheus (SPECS §13.5, §13.6; OPEN_ISSUES Y14).

Log chỉ ghi: `request_id`, phương thức, **mẫu đường dẫn** (`/api/v1/studies/{study_id}/...`, không query), mã trạng
thái, thời gian, `model_id@version`, thời gian từng bước, mã lỗi. Không bao giờ ghi tên tệp tải lên, nội dung ghi chú,
thông điệp ngoại lệ chưa kiểm soát hay tag DICOM.
"""
from __future__ import annotations

import contextvars
import json
import logging
import sys
import time
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

LOGGER_NAME = "caafseg_api"
request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")
# Chỉ các khóa này (truyền qua `extra=`) được ghi ra log JSON — chặn rò rỉ ngẫu nhiên.
ALLOWED_FIELDS = ("method", "route", "status", "duration_ms", "code", "model", "timings", "study", "sid",
                  "n_segments", "kind", "exc_type", "event", "seed_source", "n_candidates", "flags", "has_radius", "done", "total", "ran_on", "task", "reason")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", None) or request_id_var.get(),
            "msg": record.getMessage(),
        }
        for k in ALLOWED_FIELDS:
            if hasattr(record, k):
                out[k] = getattr(record, k)
        return json.dumps(out, ensure_ascii=False, default=str)


def get_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)


def setup_logging(level: str = "INFO") -> logging.Logger:
    log = get_logger()
    log.setLevel(level.upper())
    if not any(getattr(h, "_caafseg", False) for h in log.handlers):
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(JsonFormatter())
        h._caafseg = True  # type: ignore[attr-defined]
        log.addHandler(h)
    log.propagate = False
    return log


class Metrics:
    """Bộ chỉ số riêng cho mỗi app (registry riêng → test tạo nhiều app không đụng nhau)."""

    def __init__(self):
        self.registry = CollectorRegistry()
        self.requests = Counter("caafseg_http_requests_total", "Số request HTTP",
                                ["method", "route", "status"], registry=self.registry)
        self.latency = Histogram("caafseg_http_request_duration_seconds", "Độ trễ request HTTP",
                                 ["method", "route"], registry=self.registry,
                                 buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300))
        self.inference = Histogram("caafseg_inference_seconds", "Thời gian segment (suy luận + hậu xử lý)",
                                   ["model_id", "model_version"], registry=self.registry,
                                   buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120))
        self.segmentations = Counter("caafseg_segmentations_total", "Số lần segment theo kết quả",
                                     ["model_id", "model_version", "outcome"], registry=self.registry)
        self.sessions = Gauge("caafseg_active_sessions", "Số phiên đang mở", registry=self.registry)
        self.model_info = Gauge("caafseg_model_info", "Bundle đang phục vụ (giá trị 1)",
                                ["model_id", "model_version"], registry=self.registry)
        # Phase 16: Detector 3D (Z7 — CPU chậm, bucket tới 10 phút)
        self.detect_seconds = Histogram("caafseg_detect_seconds", "Thời gian phát hiện nốt toàn khối (tiền xử lý + "
                                        "cửa sổ trượt + NMS)", ["model_id", "model_version"], registry=self.registry,
                                        buckets=(1, 5, 10, 30, 60, 120, 180, 240, 300, 360, 600))
        self.detections = Counter("caafseg_detections_total", "Số lần phát hiện theo kết quả",
                                  ["model_id", "model_version", "outcome"], registry=self.registry)
        self.detector_info = Gauge("caafseg_detector_info", "Detector đang phục vụ (giá trị 1)",
                                   ["model_id", "model_version"], registry=self.registry)
