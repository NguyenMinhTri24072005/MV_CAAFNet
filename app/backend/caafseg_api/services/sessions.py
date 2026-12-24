"""Phiên tạm trên đĩa (SPECS §12.2; OPEN_ISSUES Y13, Y18).

Mỗi ca (`study_id` = 32 ký tự hex ngẫu nhiên) là một thư mục `<SESSION_DIR>/<study_id>/`:

    study.json            hình học + định dạng nguồn + cảnh báo miền + bộ đếm sid (không PHI)
    hu.npy                khối HU int16 (Z, Y, X), mở bằng memory-map
    segs/<sid>.json       bản ghi provenance + số đo (`caafseg.edit.SegRecord`)
    segs/<sid>.npz        mặt nạ lưu gọn theo hộp bao (`bbox`, `crop`)
    segs/<sid>_ai_raw.npz bản AI gốc của mặt nạ `ai_edited`
    last_detect.json      ứng viên của lượt quét gần nhất (z, y, x, radius_mm) để phân đoạn từ gợi ý biết bán kính
    tmp/                  tệp xuất / gói tạm (xóa ngay sau khi tải xong)

TTL **trượt**: mỗi request vào ca gia hạn `SESSION_TTL_MIN`; ca hết hạn bị xóa cả thư mục (lần truy cập kế tiếp hoặc
vòng dọn định kỳ). `MAX_SESSIONS` giới hạn số ca đồng thời. Khi khởi động: xóa mọi thư mục phiên còn sót (chỉ các thư mục
có tên đúng mẫu `study_id` và `_uploads`, không đụng tới tệp khác trong `SESSION_DIR`). Một tiến trình duy nhất
(`uvicorn --workers 1`) nên trạng thái phiên giữ trong bộ nhớ + khóa luồng.
"""
from __future__ import annotations

import gc
import json
import math
import re
import secrets
import shutil
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from caafseg.edit import SID_RE, SegRecord
from caafseg.io import Volume
from caafseg_api.errors import ApiError

STUDY_ID_RE = re.compile(r"^[0-9a-f]{32}$")
UPLOADS_DIR = "_uploads"
LAST_DETECT = "last_detect.json"
MATCH_VOXELS = 2.0        # điểm click của giao diện có thể bị làm tròn; xa hơn thì coi như bác sĩ đã đổi vị trí


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _remove_tree(study: "Study") -> bool:
    """Bỏ memory-map rồi xóa thư mục ca (Windows không xóa được tệp đang map). Trả True nếu đã xóa hết."""
    study._hu = None
    gc.collect()
    shutil.rmtree(study.dir, ignore_errors=True)
    return not study.dir.exists()


def save_mask(path: Path, mask: np.ndarray) -> None:
    m = np.asarray(mask) > 0
    if m.any():
        idx = [np.flatnonzero(m.any(axis=tuple(a for a in range(3) if a != k))) for k in range(3)]
        bbox = np.array([[i[0], i[-1] + 1] for i in idx], dtype=np.int64)
        crop = m[bbox[0, 0]:bbox[0, 1], bbox[1, 0]:bbox[1, 1], bbox[2, 0]:bbox[2, 1]]
    else:
        bbox = np.zeros((3, 2), np.int64)
        crop = np.zeros((0, 0, 0), bool)
    tmp = path.with_name(path.name + ".part.npz")
    np.savez(tmp, shape=np.array(m.shape, np.int64), bbox=bbox, crop=np.packbits(crop, axis=None),
             crop_shape=np.array(crop.shape, np.int64))
    tmp.replace(path)


def load_mask(path: Path) -> np.ndarray:
    with np.load(path) as f:
        shape, bbox, cshape = tuple(f["shape"]), f["bbox"], tuple(f["crop_shape"])
        n = int(np.prod(cshape))
        crop = np.unpackbits(f["crop"], count=n).reshape(cshape) if n else np.zeros(cshape, np.uint8)
    out = np.zeros(shape, np.uint8)
    out[bbox[0, 0]:bbox[0, 1], bbox[1, 0]:bbox[1, 1], bbox[2, 0]:bbox[2, 1]] = crop
    return out


@dataclass
class Study:
    id: str
    dir: Path
    last_access: float
    owner: int | None = None          # id tài khoản đã tải ca lên; None = chạy không đăng nhập
    lock: threading.RLock = field(default_factory=threading.RLock)
    _info: dict[str, Any] | None = None
    _hu: np.ndarray | None = None

    # ---- ảnh -------------------------------------------------------------
    @property
    def info(self) -> dict[str, Any]:
        if self._info is None:
            self._info = json.loads((self.dir / "study.json").read_text(encoding="utf-8"))
        return self._info

    def save_info(self) -> None:
        tmp = self.dir / "study.json.part"
        tmp.write_text(json.dumps(self.info, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.dir / "study.json")

    @property
    def hu(self) -> np.ndarray:
        if self._hu is None:
            self._hu = np.load(self.dir / "hu.npy", mmap_mode="r")
        return self._hu

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(int(v) for v in self.info["shape_zyx"])  # type: ignore[return-value]

    @property
    def spacing(self) -> tuple[float, float, float]:
        return tuple(float(v) for v in self.info["spacing_zyx_mm"])  # type: ignore[return-value]

    def volume(self) -> Volume:
        i = self.info
        return Volume(hu=self.hu, spacing_zyx=self.spacing, origin_xyz=tuple(i["origin_xyz_mm"]),
                      direction=tuple(i["direction"]), meta=dict(i.get("meta") or {}))

    # ---- gợi ý của Detector -------------------------------------------------
    def save_last_detect(self, detector_model: str, candidates: list[dict[str, Any]]) -> None:
        """Ghi đè (atomic) danh sách ứng viên của lượt quét gần nhất; mỗi mục `{z, y, x, radius_mm}`, theo score giảm dần."""
        with self.lock:
            tmp = self.dir / f"{LAST_DETECT}.part"
            tmp.write_text(json.dumps({"detector_model": detector_model, "candidates": candidates}), encoding="utf-8")
            tmp.replace(self.dir / LAST_DETECT)

    def detected_radius(self, click_zyx: tuple[int, int, int], detector_model: str | None = None) -> float | None:
        """Bán kính (mm) của ứng viên trùng điểm click, hoặc gần nhất trong `MATCH_VOXELS` voxel; None nếu không có.

        `detector_model` khác Detector của lượt quét đã lưu → None (bán kính đó thuộc một danh sách gợi ý khác).
        """
        with self.lock:
            try:
                data = json.loads((self.dir / LAST_DETECT).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
        if detector_model is not None and detector_model != data["detector_model"]:
            return None
        best = min(((math.dist(click_zyx, (c["z"], c["y"], c["x"])), i) for i, c in enumerate(data["candidates"])),
                   default=(math.inf, -1))
        if best[0] > MATCH_VOXELS:
            return None
        r = float(data["candidates"][best[1]]["radius_mm"])
        return r if math.isfinite(r) and r > 0 else None

    # ---- phân đoạn -------------------------------------------------------
    @property
    def seg_dir(self) -> Path:
        return self.dir / "segs"

    @property
    def tmp_dir(self) -> Path:
        d = self.dir / "tmp"
        d.mkdir(exist_ok=True)
        return d

    def next_sid(self) -> str:
        with self.lock:
            n = int(self.info.get("next_sid", 1))
            while (self.seg_dir / f"s{n:03d}.json").exists():
                n += 1
            self.info["next_sid"] = n + 1
            self.save_info()
            return f"s{n:03d}"

    def sids(self) -> list[str]:
        return sorted(p.stem for p in self.seg_dir.glob("*.json"))

    @staticmethod
    def check_sid(sid: str) -> str:
        """`sid` đi vào đường dẫn tệp → bắt buộc khớp `^[A-Za-z0-9_-]{1,32}$` (chống path traversal)."""
        if not SID_RE.match(sid or ""):
            raise ApiError(404, "segmentation_not_found", "mã phân đoạn không hợp lệ")
        return sid

    def has_seg(self, sid: str) -> bool:
        return (self.seg_dir / f"{self.check_sid(sid)}.json").is_file()

    def load_record(self, sid: str) -> SegRecord:
        p = self.seg_dir / f"{self.check_sid(sid)}.json"
        if not p.is_file():
            raise ApiError(404, "segmentation_not_found", f"không có phân đoạn {sid} trong ca này")
        return SegRecord.from_dict(json.loads(p.read_text(encoding="utf-8")))

    def load_mask(self, sid: str, layer: str = "mask") -> np.ndarray:
        self.check_sid(sid)
        name = f"{sid}.npz" if layer == "mask" else f"{sid}_ai_raw.npz"
        p = self.seg_dir / name
        if not p.is_file():
            raise ApiError(404, "layer_not_found", f"phân đoạn {sid} không có lớp {layer}")
        return load_mask(p)

    def save_seg(self, rec: SegRecord, mask: np.ndarray, ai_raw: np.ndarray | None = None) -> None:
        self.check_sid(rec.sid)
        self.seg_dir.mkdir(exist_ok=True)
        save_mask(self.seg_dir / f"{rec.sid}.npz", mask)
        if ai_raw is not None:
            save_mask(self.seg_dir / f"{rec.sid}_ai_raw.npz", ai_raw)
        tmp = self.seg_dir / f"{rec.sid}.json.part"
        tmp.write_text(json.dumps(rec.to_dict(), ensure_ascii=False, allow_nan=True), encoding="utf-8")
        tmp.replace(self.seg_dir / f"{rec.sid}.json")

    def delete_seg(self, sid: str) -> None:
        if not self.has_seg(sid):
            raise ApiError(404, "segmentation_not_found", f"không có phân đoạn {sid} trong ca này")
        for name in (f"{sid}.json", f"{sid}.npz", f"{sid}_ai_raw.npz"):
            (self.seg_dir / name).unlink(missing_ok=True)


class SessionStore:
    def __init__(self, root: Path, ttl_s: float, max_sessions: int, clock: Callable[[], float] = time.time):
        self.root = Path(root)
        self.ttl_s = float(ttl_s)
        self.max_sessions = int(max_sessions)
        self.clock = clock
        self._studies: dict[str, Study] = {}
        self._lock = threading.Lock()
        self.on_expire: Callable[[Study], None] | None = None      # nhật ký truy cập ghi lượt tự xóa (§21.4)
        self.on_remove: Callable[[str], None] | None = None        # mọi lượt xóa ca: bỏ bản trên máy GPU (§21.6)
        self._graveyard: list[Path] = []     # thư mục chưa xóa được (tệp còn mở) — thử lại ở vòng dọn sau

    # ---- vòng đời -----------------------------------------------------------
    def startup_cleanup(self) -> int:
        """Xóa thư mục phiên còn sót từ lần chạy trước (chỉ tên đúng mẫu)."""
        self.root.mkdir(parents=True, exist_ok=True)
        n = 0
        for p in self.root.iterdir():
            if p.is_dir() and (STUDY_ID_RE.match(p.name) or p.name == UPLOADS_DIR):
                shutil.rmtree(p, ignore_errors=True)
                n += 1
        with self._lock:
            self._studies.clear()
        return n

    def upload_dir(self) -> Path:
        d = self.root / UPLOADS_DIR / secrets.token_hex(8)
        d.mkdir(parents=True)
        return d

    def expires_at(self, study: Study) -> float:
        return study.last_access + self.ttl_s

    def purge_expired(self) -> list[str]:
        now = self.clock()
        with self._lock:
            dead = [s for s in self._studies.values() if now > s.last_access + self.ttl_s]
            for s in dead:
                self._studies.pop(s.id, None)
        for s in dead:
            with s.lock:
                if not _remove_tree(s):
                    self._graveyard.append(s.dir)
            if self.on_remove is not None:
                self.on_remove(s.id)
            if self.on_expire is not None:
                self.on_expire(s)
        for d in list(self._graveyard):
            shutil.rmtree(d, ignore_errors=True)
            if not d.exists():
                self._graveyard.remove(d)
        return [s.id for s in dead]

    def count(self) -> int:
        with self._lock:
            return len(self._studies)

    # ---- tạo / lấy / xóa -----------------------------------------------------
    def check_capacity(self) -> None:
        self.purge_expired()
        if self.count() >= self.max_sessions:
            raise ApiError(503, "too_many_sessions",
                           f"đã đạt {self.max_sessions} phiên đồng thời (MAX_SESSIONS) — thử lại sau hoặc đóng một ca",
                           headers={"Retry-After": "60"})

    def create(self, volume: Volume, kind: str, domain_warnings: list[str], owner: int | None = None) -> Study:
        self.purge_expired()
        with self._lock:
            if len(self._studies) >= self.max_sessions:
                raise ApiError(503, "too_many_sessions",
                               f"đã đạt {self.max_sessions} phiên đồng thời (MAX_SESSIONS)",
                               headers={"Retry-After": "60"})
            sid = secrets.token_hex(16)
            study = Study(id=sid, dir=self.root / sid, last_access=self.clock(), owner=owner)
            self._studies[sid] = study
        try:
            (study.dir / "segs").mkdir(parents=True)
            np.save(study.dir / "hu.npy", np.ascontiguousarray(volume.hu, dtype=np.int16))
            meta = {k: v for k, v in (volume.meta or {}).items() if isinstance(v, (str, int, float, bool, type(None)))}
            study._info = {
                "study_id": sid, "kind": kind, "created_at": iso(self.clock()),
                "shape_zyx": list(volume.shape), "spacing_zyx_mm": [float(v) for v in volume.spacing_zyx],
                "origin_xyz_mm": [float(v) for v in volume.origin_xyz], "direction": [float(v) for v in volume.direction],
                "source_format": meta.get("source_format") or meta.get("format"),
                "domain_warnings": list(domain_warnings), "meta": meta, "next_sid": 1,
            }
            study.save_info()
        except Exception:
            self.delete(sid)
            raise
        return study

    def get(self, study_id: str, owner: int | None = None) -> Study:
        """`owner` = id người đang đăng nhập: ca của người khác trả đúng lỗi như ca không tồn tại và không được gia hạn."""
        if not STUDY_ID_RE.match(study_id or ""):
            raise ApiError(404, "study_not_found", "không có ca này (sai mã hoặc phiên đã hết hạn)")
        self.purge_expired()
        with self._lock:
            study = self._studies.get(study_id)
            if study is None or (owner is not None and study.owner != owner):
                raise ApiError(404, "study_not_found", "không có ca này (sai mã hoặc phiên đã hết hạn)")
            study.last_access = self.clock()          # TTL trượt
        return study

    def delete(self, study_id: str) -> bool:
        with self._lock:
            study = self._studies.pop(study_id, None)
        if study is None:
            return False
        with study.lock:
            if not _remove_tree(study):
                self._graveyard.append(study.dir)
        if self.on_remove is not None:
            self.on_remove(study_id)
        return True
