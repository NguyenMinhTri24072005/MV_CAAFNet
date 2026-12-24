"""Chỉnh sửa / vẽ tay mặt nạ (SPECS §11.3 `edit`, §12.2, OPEN_ISSUES Y16, Y17, Y18).

**RLE theo lát** (hàng-ưu-tiên trên lưới `(Y, X)` của một lát): danh sách số nguyên không âm `counts` là độ dài các
đoạn chạy **xen kẽ 0 / 1, bắt đầu bằng 0** (đoạn đầu có thể dài 0); tổng = `Y·X`. Ví dụ lát 2×3
`[[0, 1, 1], [0, 0, 1]]` → phẳng `0 1 1 0 0 1` → `[1, 2, 2, 1]`. Mặt nạ 3D gửi / nhận dạng `{z: counts}` chỉ với các
lát không rỗng; trong `PATCH`, `null` = xóa mặt nạ của lát đó.

**Provenance** (`SegRecord`): `origin ∈ {ai, ai_edited, manual}`, `source ∈ {app, external_import}`, `model`
(`id@version`, `None` với `manual`), `revision` tăng 1 mỗi lần lưu (khóa lạc quan: `base_revision` lệch →
`RevisionConflict` → HTTP `409`). Mặt nạ `ai` sửa lần đầu → giữ bản `ai_raw`, đổi `origin` thành `ai_edited`,
`ai_vs_edited = {dice_3d, volume_change_pct}` (tính lại mỗi lần lưu). Số đo luôn tính lại bằng `caafseg.measure`.
Truy vết điểm khởi tạo (Phase 16, `Z11`): mặt nạ AI có `seed_source ∈ {manual_click, auto_detect}` (mặc định
`manual_click` — mọi mặt nạ AI trước Phase 16 đều từ click tay) và `detector_model` (`id@version`, chỉ với
`auto_detect`); mặt nạ `manual` có cả hai = `None`. Hai trường giữ nguyên khi `ai` → `ai_edited`.
Ghi chú `note` ≤ 500 ký tự, không bao giờ ghi log (Y14). Mặt nạ chỉnh tay là chú thích của người dùng, không phải nhãn
chuẩn (Y16).
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping

import numpy as np

from caafseg.measure import MEASURE_VERSION, measure

ORIGINS = ("ai", "ai_edited", "manual")
SOURCES = ("app", "external_import")
SEED_SOURCES = ("manual_click", "auto_detect")
DEFAULT_SEED_SOURCE = "manual_click"
DETECTOR_MODEL_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,127}@\d+\.\d+\.\d+$")
SID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
NOTE_MAX_CHARS = 500


class EditError(ValueError):
    """Bản chỉnh sửa sai dạng (HTTP 400)."""


class RevisionConflict(EditError):
    """`base_revision` khác `revision` hiện tại (HTTP 409)."""

    def __init__(self, current: int, base: int):
        super().__init__(f"xung đột revision: bản trên server là {current}, bản chỉnh sửa dựa trên {base}")
        self.current, self.base = current, base


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# RLE
# ---------------------------------------------------------------------------
def rle_encode(mask_2d: np.ndarray) -> list[int]:
    flat = (np.asarray(mask_2d) > 0).ravel().astype(np.int8)
    if flat.size == 0:
        return []
    change = np.flatnonzero(np.diff(flat)) + 1
    bounds = np.concatenate([[0], change, [flat.size]])
    runs = np.diff(bounds).tolist()
    return ([0] + runs) if flat[0] == 1 else runs


def rle_decode(counts, shape_yx: tuple[int, int]) -> np.ndarray:
    ny, nx = (int(v) for v in shape_yx)
    try:
        c = np.asarray(list(counts), dtype=np.int64)
    except (TypeError, ValueError) as exc:
        raise EditError("RLE phải là danh sách số nguyên") from exc
    if c.ndim != 1 or (c < 0).any():
        raise EditError("RLE phải là danh sách số nguyên không âm")
    if int(c.sum()) != ny * nx:
        raise EditError(f"RLE có tổng {int(c.sum())} ≠ {ny}×{nx} = {ny * nx} voxel của lát")
    vals = np.arange(len(c)) % 2
    return np.repeat(vals, c).astype(np.uint8).reshape(ny, nx)


def mask_to_slices(mask_3d: np.ndarray) -> dict[int, list[int]]:
    m = np.asarray(mask_3d) > 0
    return {int(z): rle_encode(m[z]) for z in np.flatnonzero(m.any(axis=(1, 2)))}


def slices_to_mask(slices: Mapping[Any, Any], shape_zyx: tuple[int, int, int]) -> np.ndarray:
    out = np.zeros(shape_zyx, np.uint8)
    for z, counts in _checked_items(slices, shape_zyx[0]):
        if counts is None:
            raise EditError("null chỉ dùng trong PATCH (xóa lát)")
        out[z] = rle_decode(counts, shape_zyx[1:])
    return out


def _checked_items(slices: Mapping[Any, Any], nz: int):
    for zk, counts in slices.items():
        try:
            z = int(zk)
        except (TypeError, ValueError) as exc:
            raise EditError(f"chỉ số lát {zk!r} không phải số nguyên") from exc
        if not 0 <= z < nz:
            raise EditError(f"lát z={z} ngoài khối [0, {nz - 1}]")
        yield z, counts


def apply_slices(mask_3d: np.ndarray, slices: Mapping[Any, Any]) -> np.ndarray:
    """Bản sao `mask_3d` với các lát được thay toàn bộ (`counts`) hoặc xóa (`None`)."""
    out = (np.asarray(mask_3d) > 0).astype(np.uint8)
    for z, counts in _checked_items(slices, out.shape[0]):
        out[z] = 0 if counts is None else rle_decode(counts, out.shape[1:])
    return out


# ---------------------------------------------------------------------------
# So sánh AI ↔ đã sửa
# ---------------------------------------------------------------------------
def ai_vs_edited(ai_raw: np.ndarray, edited: np.ndarray) -> dict[str, float]:
    a, b = np.asarray(ai_raw) > 0, np.asarray(edited) > 0
    na, nb = int(np.count_nonzero(a)), int(np.count_nonzero(b))
    inter = int(np.count_nonzero(a & b))
    dice = 1.0 if na + nb == 0 else 2.0 * inter / (na + nb)
    change = float("nan") if na == 0 else 100.0 * (nb - na) / na
    return {"dice_3d": round(dice, 6), "volume_change_pct": round(change, 4) if math.isfinite(change) else change}


# ---------------------------------------------------------------------------
# Bản ghi phân đoạn
# ---------------------------------------------------------------------------
def check_note(note: str | None) -> str | None:
    if note is None:
        return None
    if not isinstance(note, str):
        raise EditError("ghi chú phải là chuỗi")
    note = note.strip()
    if len(note) > NOTE_MAX_CHARS:
        raise EditError(f"ghi chú dài {len(note)} ký tự (> {NOTE_MAX_CHARS})")
    return note or None


@dataclass
class SegRecord:
    sid: str
    origin: str
    source: str = "app"
    model: str | None = None
    click_zyx: list[int] | None = None
    z_range: list[int] | None = None
    revision: int = 1
    created_at: str = field(default_factory=utc_now)
    edited_at: str | None = None
    measure_version: int = MEASURE_VERSION
    measurements: dict[str, Any] = field(default_factory=dict)
    ai_vs_edited: dict[str, float] | None = None
    flags: list[str] = field(default_factory=list)
    note: str | None = None
    has_ai_raw: bool = False
    provenance_verified: bool = True     # False khi nạp từ gói / tệp ngoài (tự khai báo, Y17)
    seed_source: str | None = None       # Z11: manual_click | auto_detect (mặt nạ AI); None với manual
    detector_model: str | None = None    # Z11: Detector id@version (chỉ khi seed_source = auto_detect)

    def __post_init__(self):
        if not SID_RE.match(self.sid):
            raise EditError(f"sid {self.sid!r} không hợp lệ")
        if self.origin not in ORIGINS:
            raise EditError(f"origin {self.origin!r} không thuộc {ORIGINS}")
        if self.source not in SOURCES:
            raise EditError(f"source {self.source!r} không thuộc {SOURCES}")
        if self.origin == "manual" and self.model is not None:
            raise EditError("phân đoạn manual không có model")
        if self.origin == "manual":
            if self.seed_source is not None or self.detector_model is not None:
                raise EditError("phân đoạn manual không có seed_source / detector_model")
        else:
            self.seed_source = self.seed_source or DEFAULT_SEED_SOURCE     # bản ghi / gói cũ chưa có trường này
            if self.seed_source not in SEED_SOURCES:
                raise EditError(f"seed_source {self.seed_source!r} không thuộc {SEED_SOURCES}")
            if self.detector_model is not None:
                if self.seed_source != "auto_detect":
                    raise EditError("detector_model chỉ đi kèm seed_source = auto_detect")
                if not DETECTOR_MODEL_RE.match(str(self.detector_model)):
                    raise EditError("detector_model cần dạng id@version")
        self.note = check_note(self.note)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SegRecord":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}  # type: ignore[attr-defined]
        return cls(**known)


def _measure(mask, hu, spacing, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    meas = measure(mask, hu, spacing)
    if extra:
        meas.update(extra)
    return meas


def new_ai_record(sid: str, result, seed_source: str = DEFAULT_SEED_SOURCE,
                  detector_model: str | None = None) -> SegRecord:
    """Bản ghi `origin = "ai"` từ `caafseg.segment.SegmentResult` (dùng lại số đo của segment) kèm nguồn điểm click."""
    return SegRecord(sid=sid, origin="ai", source="app", model=result.model, click_zyx=list(result.click_zyx),
                     z_range=result.z_range, measurements=dict(result.measurements), flags=list(result.flags),
                     seed_source=seed_source, detector_model=detector_model)


def new_manual_record(sid: str, slices: Mapping[Any, Any], shape_zyx, hu, spacing, note: str | None = None,
                      source: str = "app") -> tuple[SegRecord, np.ndarray]:
    mask = slices_to_mask(slices, tuple(shape_zyx))
    if not mask.any():
        raise EditError("phân đoạn vẽ tay cần ít nhất 1 lát không rỗng")
    meas = _measure(mask, hu, spacing)
    rec = SegRecord(sid=sid, origin="manual", source=source, model=None, z_range=meas["z_range"],
                    measurements=meas, note=note)
    return rec, mask


def apply_patch(rec: SegRecord, mask: np.ndarray, ai_raw: np.ndarray | None, base_revision: int,
                slices: Mapping[Any, Any], hu, spacing, note: Any = ..., ) -> tuple[SegRecord, np.ndarray, np.ndarray | None]:
    """Áp một bản chỉnh sửa. `note=...` (mặc định) = giữ nguyên ghi chú; `None` = xóa ghi chú.

    Trả `(bản ghi mới, mặt nạ mới, ai_raw)`; không sửa đối tượng đầu vào."""
    if int(base_revision) != int(rec.revision):
        raise RevisionConflict(rec.revision, int(base_revision))
    new_mask = apply_slices(mask, slices)
    if not new_mask.any():
        raise EditError("mặt nạ sau chỉnh sửa rỗng — xóa cả phân đoạn bằng DELETE")
    d = rec.to_dict()
    raw = ai_raw
    if rec.origin == "ai" and slices:
        raw = (np.asarray(mask) > 0).astype(np.uint8)     # bản AI gốc trước lần sửa đầu
        d["origin"] = "ai_edited"
        d["has_ai_raw"] = True
    extra = {}
    if d["origin"] == "ai" and "mean_prob" in rec.measurements:
        extra["mean_prob"] = rec.measurements["mean_prob"]
    d["measurements"] = _measure(new_mask, hu, spacing, extra)
    d["measure_version"] = MEASURE_VERSION
    d["z_range"] = d["measurements"]["z_range"] if d["origin"] != "ai" else rec.z_range
    if raw is not None:
        d["ai_vs_edited"] = ai_vs_edited(raw, new_mask)
    if note is not ...:
        d["note"] = check_note(note)
    d["revision"] = rec.revision + 1
    d["edited_at"] = utc_now()
    return SegRecord.from_dict(d), new_mask, raw
