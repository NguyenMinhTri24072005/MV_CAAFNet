"""Nạp bundle mô hình cho API (SPECS §11.1, §12.2; OPEN_ISSUES Y7, Y10).

- Bundle phục vụ mặc định = `MODEL_OVERRIDE` (`id@version`) hoặc bundle `production` duy nhất trong `registry.yaml`;
  nạp + kiểm SHA-256 + **tự kiểm 1 patch** khi khởi động (`/readyz` chỉ `200` khi đạt).
- `reload()` (`POST /api/v1/admin/reload-registry`, Phase 20.3): đọc lại registry, nạp bundle mặc định mới (kiểm SHA-256 +
  tự kiểm) rồi mới tráo; lỗi → giữ nguyên bundle đang chạy. Request đang chạy dở giữ tham chiếu bundle cũ tới khi xong.
- Request có thể chọn `model: "id@version"` — chỉ chấp nhận mục **có trong registry** (không nhận đường dẫn thư mục từ
  client); bundle nạp một lần rồi dùng lại (phiên ONNX dùng chung, một tiến trình).
"""
from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any

import numpy as np

from caafseg.bundle import (ID_RE, SEMVER_RE, Bundle, BundleError, default_registry_path, load_bundle,
                            load_registry, uri_to_path)
from caafseg_api.errors import ApiError
from caafseg_api.observability import get_logger

SPEC_RE = re.compile(r"^(?P<id>[a-z0-9][a-z0-9_.-]{0,127})@(?P<version>\d+\.\d+\.\d+)$")


class ModelService:
    def __init__(self, model_store: Path, registry_path: Path | None = None, override: str | None = None):
        self.store = Path(model_store)
        self.registry_path = Path(registry_path) if registry_path else default_registry_path(self.store)
        self.override = override
        self.default: Bundle | None = None
        self.error: str | None = None
        self._cache: dict[str, Bundle] = {}
        self._lock = threading.Lock()

    def entries(self) -> list[dict[str, Any]]:
        if not self.registry_path or not Path(self.registry_path).is_file():
            return []
        try:
            return load_registry(self.registry_path)
        except (BundleError, OSError, ValueError):
            return []

    def _entry(self, bid: str, version: str) -> dict[str, Any] | None:
        for e in self.entries():
            if e.get("id") == bid and str(e.get("version")) == version:
                return e
        return None

    def _load(self, entry: dict[str, Any]) -> Bundle:
        label = f"{entry['id']}@{entry['version']}"
        with self._lock:
            if label in self._cache:
                return self._cache[label]
        b = self._load_checked(entry)
        with self._lock:
            self._cache[label] = b
        return b

    def _load_checked(self, entry: dict[str, Any]) -> Bundle:
        """Nạp mới (không qua cache): kiểm `SHA256SUMS` + mã băm registry + tự kiểm 1 patch."""
        path = uri_to_path(str(entry["uri"]), self.store)
        if not path.is_dir():
            raise BundleError(f"không tìm thấy thư mục bundle {entry['id']}@{entry['version']} trong MODEL_STORE")
        b = load_bundle(path, verify=True, expected_sha256=str(entry["sha256"]))
        self_test(b)
        return b

    def _default_entry(self) -> dict[str, Any]:
        """Mục registry của bundle mặc định: `MODEL_OVERRIDE` nếu đặt, ngược lại bản `production` duy nhất."""
        if self.override:
            m = SPEC_RE.match(self.override)
            if not m:
                raise BundleError("MODEL_OVERRIDE cần dạng id@version")
            entry = self._entry(m["id"], m["version"])
            if entry is None:
                raise BundleError("MODEL_OVERRIDE không có trong registry")
            return entry
        prod = [e for e in self.entries() if e.get("stage") == "production"]
        if len(prod) != 1:
            raise BundleError(f"registry cần đúng một bundle production (có {len(prod)})")
        return prod[0]

    def load_default(self) -> Bundle | None:
        """Nạp bundle mặc định; lỗi → ghi `self.error` (ứng dụng vẫn chạy, `/readyz` = 503)."""
        log = get_logger()
        try:
            self.default = self._load(self._default_entry())
            self.error = None
            log.info("đã nạp bundle", extra={"model": self.default.label, "event": "model_loaded"})
        except (BundleError, OSError, ValueError, RuntimeError) as exc:
            self.default = None
            self.error = type(exc).__name__
            log.error("không nạp được bundle mặc định", extra={"exc_type": type(exc).__name__,
                                                                "event": "model_load_failed"})
        return self.default

    def reload(self) -> dict[str, Any]:
        """Đọc lại registry, nạp + tự kiểm bundle mặc định mới rồi tráo; lỗi → giữ bundle cũ."""
        log = get_logger()
        old = self.default
        previous = old.label if old else None
        try:
            b = self._load_checked(self._default_entry())
        except (BundleError, OSError, ValueError, RuntimeError) as exc:
            log.error("tráo bundle phân đoạn thất bại — giữ bundle cũ",
                      extra={"exc_type": type(exc).__name__, "model": previous, "event": "model_reload_failed"})
            return {"swapped": False, "model": previous, "previous_model": previous,
                    "interface_version": old.interface_version if old else None, "error": type(exc).__name__}
        with self._lock:
            self.default = b
            self._cache = {b.label: b}
            self.error = None
        log.info("đã tráo bundle phân đoạn", extra={"model": b.label, "event": "model_reloaded"})
        return {"swapped": True, "model": b.label, "previous_model": previous,
                "interface_version": b.interface_version, "error": None}

    def get(self, spec: str | None) -> Bundle:
        if spec is None:
            if self.default is None:
                raise ApiError(503, "model_unavailable", "chưa có bundle mô hình nào được nạp (xem /readyz)")
            return self.default
        m = SPEC_RE.match(spec)
        if not m or not ID_RE.match(m["id"]) or not SEMVER_RE.match(m["version"]):
            raise ApiError(400, "invalid_model", "model cần dạng id@version (semver)")
        entry = self._entry(m["id"], m["version"])
        if entry is None:
            raise ApiError(404, "model_not_found", f"không có {spec} trong registry")
        try:
            return self._load(entry)
        except (BundleError, OSError, ValueError, RuntimeError) as exc:
            raise ApiError(503, "model_unavailable", f"không nạp được {spec}") from exc


def self_test(bundle: Bundle) -> None:
    """Tự kiểm 1 patch: chạy ONNX trên patch toàn khí, kiểm shape và giá trị trong [0, 1]."""
    s = bundle.prep.patch_size
    prob, _ = bundle.model.predict(np.zeros((1, bundle.in_channels, s, s), np.float32))
    prob = np.asarray(prob)
    if prob.size != s * s or not np.isfinite(prob).all() or prob.min() < 0 or prob.max() > 1:
        raise BundleError("bundle không qua tự kiểm 1 patch")
