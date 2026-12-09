"""Schema Pydantic v2 của REST API (SPECS §12.2) — nguồn của `openapi.json` cho client TypeScript (§12.3).

Mặt nạ trao đổi dạng **RLE theo lát** (`caafseg.edit`): `slices = {"<z>": [n0, n1, n0, n1, ...]}` — độ dài các đoạn
chạy xen kẽ 0/1 bắt đầu bằng 0, hàng-ưu-tiên trên lưới `(Y, X)` của lát, tổng = `Y·X`; chỉ gửi lát không rỗng.
"""
from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from caafseg.edit import NOTE_MAX_CHARS

Rle = list[int]
Origin = Literal["ai", "ai_edited", "manual"]
Source = Literal["app", "external_import"]


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _finite(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


# ---------------------------------------------------------------------------
# Lỗi / thông tin chung
# ---------------------------------------------------------------------------
class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail
    request_id: str | None = None


class Limits(BaseModel):
    max_upload_mb: float
    max_slices: int
    max_inplane: int
    session_ttl_min: float
    max_sessions: int
    note_max_chars: int = NOTE_MAX_CHARS


class InfoResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    app_version: str
    caafseg_version: str
    model: str | None = Field(description="Bundle phục vụ mặc định `id@version` (None nếu chưa nạp)")
    model_ready: bool
    model_card: dict[str, Any] | None = None
    disclaimer: str
    measure_version: int
    package_schema_version: int
    limits: Limits


class ModelEntry(BaseModel):
    id: str
    version: str
    label: str
    stage: str
    sha256: str
    is_default: bool
    loaded: bool


class ModelsResponse(BaseModel):
    default: str | None
    bundles: list[ModelEntry]


class HealthResponse(BaseModel):
    status: str
    model: str | None = None


# ---------------------------------------------------------------------------
# Ca chụp (study)
# ---------------------------------------------------------------------------
class StudyInfo(BaseModel):
    study_id: str
    kind: Literal["ct", "package"]
    shape_zyx: list[int]
    spacing_zyx_mm: list[float]
    origin_xyz_mm: list[float]
    direction: list[float]
    source_format: str | None = None
    domain_warnings: list[str] = Field(default_factory=list)
    created_at: str
    expires_at: str = Field(description="Hết hạn nếu không có request nào trước thời điểm này (TTL trượt, UTC)")
    session_ttl_min: float


class Measurements(BaseModel):
    """Số đo hình học tái lập được từ mặt nạ (`caafseg.measure`, `measure_version: 1`) — không phải số đo đã kiểm định
    lâm sàng (Y16). `NaN` trả về `null`."""
    model_config = ConfigDict(extra="allow")
    measure_version: int
    n_slices: int
    z_range: list[int] | None = None
    n_voxels: int
    volume_mm3: float
    diam_3d_mm: float
    diam_2d_max_mm: float
    long_axis_mm: float
    short_axis_mm: float
    long_axis_z: int | None = None
    max_area_z: int | None = None
    hu_mean: float | None = None
    hu_std: float | None = None
    hu_min: float | None = None
    hu_max: float | None = None
    hu_median: float | None = None
    max_slice_mean_hu: float | None = None
    max_slice_min_hu: float | None = None
    max_slice_std_hu: float | None = None
    solidity_max_slice: float | None = None
    n_components: int
    touches_image_border: bool
    mean_prob: float | None = Field(default=None, description="Xác suất trung bình trong mặt nạ (chỉ mặt nạ AI)")

    @field_validator("*", mode="before")
    @classmethod
    def _nan_to_none(cls, v):
        return _finite(v)


class AiVsEdited(BaseModel):
    dice_3d: float | None = None
    volume_change_pct: float | None = None

    @field_validator("*", mode="before")
    @classmethod
    def _nan_to_none(cls, v):
        return _finite(v)


class SegmentationSummary(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    sid: str
    origin: Origin
    source: Source
    model: str | None = Field(description="`id@version` của bundle (None với manual)")
    click_zyx: list[int] | None = None
    z_range: list[int] | None = None
    revision: int
    created_at: str
    edited_at: str | None = None
    measure_version: int
    measurements: Measurements
    ai_vs_edited: AiVsEdited | None = None
    flags: list[str]
    note: str | None = None
    has_ai_raw: bool
    provenance_verified: bool = Field(description="False = nguồn gốc do gói / tệp ngoài tự khai báo, chưa xác thực (Y17)")


class SegmentationDetail(SegmentationSummary):
    layer: Literal["mask", "ai_raw"] = "mask"
    shape_yx: list[int]
    slices: dict[str, Rle] = Field(description="RLE theo lát {z: counts}, chỉ lát không rỗng")
    seconds: float | None = Field(default=None, description="Thời gian segment (chỉ với POST segment)")
    n_patches: int | None = None


class SegmentationList(BaseModel):
    study_id: str
    segmentations: list[SegmentationSummary]


class StudyCreated(StudyInfo):
    segmentations: list[SegmentationSummary] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list,
                                description="Cảnh báo khi nạp gói, ví dụ `measurement_mismatch:<sid>`")


# ---------------------------------------------------------------------------
# Body request
# ---------------------------------------------------------------------------
class Click(_In):
    z: int = Field(ge=0)
    y: int = Field(ge=0)
    x: int = Field(ge=0)


class SegmentRequest(_In):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    click: Click
    z_range: tuple[int, int] | None = Field(default=None, description="Dải lát [lo, hi] (gồm cả hai đầu) tự đặt")
    model: str | None = Field(default=None, description="`id@version` trong registry; mặc định bundle production")


class ManualRequest(_In):
    slices: dict[int, Rle] = Field(description="RLE theo lát; ≥ 1 lát không rỗng")
    note: str | None = Field(default=None, max_length=NOTE_MAX_CHARS,
                             description="Ghi chú tự do — KHÔNG nhập tên, mã bệnh nhân, ngày sinh (Y14)")


class PatchRequest(_In):
    base_revision: int = Field(ge=1, description="`revision` mà bản chỉnh sửa dựa trên; lệch → 409")
    slices: dict[int, Rle | None] = Field(default_factory=dict,
                                          description="Lát thay toàn bộ (RLE) hoặc xóa (`null`); chỉ các lát đã đổi")
    note: str | None = Field(default=None, max_length=NOTE_MAX_CHARS,
                             description="Có trường này = đặt lại ghi chú (`null` = xóa); không có = giữ nguyên")
