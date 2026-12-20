"""Nạp & phục vụ Detector 3D cho API (SPECS §16.1–16.2; OPEN_ISSUES `Z7`, `Z9`).

- Registry riêng `registry_detect.yaml` (`DETECT_REGISTRY_PATH`, mặc định `MODEL_STORE/registry_detect.yaml` rồi
  `app/models/registry_detect.yaml`) — không đụng `registry.yaml` của bundle phân đoạn.
- **Graceful degradation (`Z9`)**: registry không có / rỗng / không có `production` / bundle thiếu tệp, sai SHA-256 hoặc
  không qua tự kiểm → `available = False`, ứng dụng vẫn khởi động và phục vụ phân đoạn click bình thường;
  `POST .../detect` trả `503 detector_unavailable`.
- Request có thể chọn `model: "id@version"` — chỉ mục **có trong registry_detect.yaml** (không nhận đường dẫn).
- **Một lượt phát hiện tại một thời điểm** (`Z7`): hai lượt song song nhân đôi RAM khối 1 mm + Conv3D tạm và vượt trần
  2,2 GB; lượt thứ hai nhận ngay `503 detector_busy` kèm `Retry-After`.
- `reload()` (`POST /api/v1/admin/reload-detect-registry`): đọc lại registry, nạp bundle `production` mới (kiểm SHA-256 +
  tự kiểm 1 cửa sổ `96³` giả) rồi mới tráo; lỗi → giữ nguyên bundle đang chạy.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from caafseg.bundle import BundleError
from caafseg.detect import (SPEC_RE, DetectorBundle, DetectorError, default_detect_registry_path, find_entry,
                            load_detect_registry, load_registry_entry, production_entry, self_test)
from caafseg_api.errors import ApiError
from caafseg_api.observability import get_logger

LOAD_ERRORS = (BundleError, OSError, ValueError, RuntimeError)
BUSY_RETRY_AFTER_S = 30


class DetectorService:
    def __init__(self, model_store: Path, registry_path: Path | None = None):
        self.store = Path(model_store)
        self.registry_path = Path(registry_path) if registry_path else default_detect_registry_path(self.store)
        self.default: DetectorBundle | None = None
        self.error: str | None = None
        self._cache: dict[str, DetectorBundle] = {}
        self._lock = threading.Lock()            # bảo vệ default / cache
        self._run_lock = threading.Lock()        # một lượt detect tại một thời điểm (Z7)

    # ---- registry ------------------------------------------------------
    def entries(self) -> list[dict[str, Any]]:
        """Mục registry hợp lệ (lỗi đọc / lược đồ → `[]`, ứng dụng vẫn chạy)."""
        try:
            return load_detect_registry(self.registry_path)
        except DetectorError:
            return []

    @property
    def available(self) -> bool:
        return self.default is not None

    @property
    def label(self) -> str | None:
        return self.default.label if self.default else None

    def loaded_labels(self) -> set[str]:
        with self._lock:
            return set(self._cache)

    def _load_checked(self, entry: dict[str, Any]) -> DetectorBundle:
        b = load_registry_entry(entry, self.store)
        self_test(b)
        return b

    # ---- nạp / tráo ----------------------------------------------------
    def load_default(self) -> DetectorBundle | None:
        """Nạp Detector `production`; mọi lỗi → `available = False` (không làm hỏng khởi động)."""
        log = get_logger()
        try:
            entry = production_entry(load_detect_registry(self.registry_path))
            if entry is None:
                raise DetectorError("registry_detect.yaml không có / rỗng / chưa có bundle production")
            b = self._load_checked(entry)
            with self._lock:
                self.default = b
                self._cache = {b.label: b}
                self.error = None
            log.info("đã nạp detector", extra={"model": b.label, "event": "detector_loaded"})
        except LOAD_ERRORS as exc:
            with self._lock:
                self.default = None
                self.error = type(exc).__name__
            log.warning("không có detector — chạy chế độ chỉ phân đoạn",
                        extra={"exc_type": type(exc).__name__, "event": "detector_unavailable"})
        return self.default

    def reload(self) -> dict[str, Any]:
        """Đọc lại registry, nạp + tự kiểm bundle production mới rồi tráo; lỗi → giữ bundle cũ."""
        log = get_logger()
        previous = self.label
        try:
            entry = production_entry(load_detect_registry(self.registry_path))
            if entry is None:
                raise DetectorError("registry_detect.yaml chưa có bundle production")
            b = self._load_checked(entry)
        except LOAD_ERRORS as exc:
            log.error("tráo detector thất bại — giữ bundle cũ",
                      extra={"exc_type": type(exc).__name__, "model": previous, "event": "detector_reload_failed"})
            return {"swapped": False, "detector_model": previous, "previous_model": previous,
                    "error": type(exc).__name__}
        with self._lock:
            old = self.default
            self.default = b
            self._cache = {b.label: b}
            self.error = None
        if old is not None and old is not b:
            old.close()
        log.info("đã tráo detector", extra={"model": b.label, "event": "detector_reloaded"})
        return {"swapped": True, "detector_model": b.label, "previous_model": previous, "error": None}

    # ---- dùng trong request -------------------------------------------
    def get(self, spec: str | None) -> DetectorBundle:
        if spec is None:
            b = self.default
            if b is None:
                raise ApiError(503, "detector_unavailable",
                               "chưa có Detector nào được nạp — chỉ dùng được phân đoạn bằng click (xem /api/v1/info)")
            return b
        if not SPEC_RE.match(spec):
            raise ApiError(400, "invalid_model", "model cần dạng id@version (semver)")
        if self.default is None:
            raise ApiError(503, "detector_unavailable", "chưa có Detector nào được nạp")
        with self._lock:
            if spec in self._cache:
                return self._cache[spec]
        entry = find_entry(self.entries(), spec)
        if entry is None:
            raise ApiError(404, "model_not_found", f"không có {spec} trong registry_detect.yaml")
        try:
            b = self._load_checked(entry)
        except LOAD_ERRORS as exc:
            raise ApiError(503, "detector_unavailable", f"không nạp được {spec}") from exc
        with self._lock:
            self._cache[spec] = b
        return b

    @contextmanager
    def running(self) -> Iterator[None]:
        if not self._run_lock.acquire(blocking=False):
            raise ApiError(503, "detector_busy", "Detector đang xử lý một ca khác — thử lại sau",
                           headers={"Retry-After": str(BUSY_RETRY_AFTER_S)})
        try:
            yield
        finally:
            self._run_lock.release()
