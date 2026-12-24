"""Schema Pydantic v2 của REST API (SPECS §12.2) — nguồn của `openapi.json` cho client TypeScript (§12.3).

Mặt nạ trao đổi dạng **RLE theo lát** (`caafseg.edit`): `slices = {"<z>": [n0, n1, n0, n1, ...]}` — độ dài các đoạn
chạy xen kẽ 0/1 bắt đầu bằng 0, hàng-ưu-tiên trên lưới `(Y, X)` của lát, tổng = `Y·X`; chỉ gửi lát không rỗng.
"""
from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from caafseg.edit import NOTE_MAX_CHARS

Rle = list[int]
Origin = Literal["ai", "ai_edited", "manual"]
Source = Literal["app", "external_import"]
SeedSource = Literal["manual_click", "auto_detect"]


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
    detector_available: bool = Field(default=False, description="Đã nạp Detector 3D production (Z9); False = chỉ "
                                                                "phân đoạn bằng click")
    detector_model: str | None = Field(default=None, description="Detector đang phục vụ `id@version` (None nếu chưa "
                                                                 "nạp)")
    compute: Literal["local", "remote", "remote_down"] = Field(
        default="local", description="Nơi chạy mô hình: tại chỗ / máy GPU / máy GPU chưa sẵn sàng nên tạm chạy tại chỗ")


class ModelEntry(BaseModel):
    id: str
    version: str
    label: str
    stage: str
    sha256: str
    is_default: bool
    loaded: bool


class DetectorEntry(BaseModel):
    id: str
    version: str
    label: str
    stage: str
    sha256: str
    task: Literal["detect"] = "detect"
    is_default: bool
    loaded: bool


class ModelsResponse(BaseModel):
    default: str | None
    bundles: list[ModelEntry]
    default_detector: str | None = Field(default=None, description="Detector production đang phục vụ (Z9)")
    detectors: list[DetectorEntry] = Field(default_factory=list,
                                           description="Bundle Detector 3D trong registry_detect.yaml (tách riêng)")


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
    seed_source: SeedSource | None = Field(default=None, description="Nguồn điểm khởi tạo của mặt nạ AI (Z11): "
                                           "`manual_click` (bác sĩ tự chấm) | `auto_detect` (gợi ý Detector); None với "
                                           "manual")
    detector_model: str | None = Field(default=None, description="Detector `id@version` sinh gợi ý (chỉ khi "
                                       "seed_source = auto_detect)")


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
    seed_source: SeedSource = Field(default="manual_click", description="Nguồn điểm click (Z11): `manual_click` "
                                    "(mặc định) hoặc `auto_detect` (bấm \"Phân đoạn điểm này\" trên một gợi ý)")
    detector_model: str | None = Field(default=None, max_length=200,
                                       description="Detector `id@version` sinh gợi ý; chỉ dùng với auto_detect "
                                                   "(bỏ trống = Detector đang phục vụ)")


class DetectRequest(_In):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    model: str | None = Field(default=None, description="Detector `id@version` trong registry_detect.yaml; mặc định "
                                                        "bundle production")
    min_score: float | None = Field(default=None, ge=0.0, le=1.0,
                                    description="Ngưỡng score tối thiểu (mặc định default_score_thresh của bundle)")
    max_candidates: int = Field(default=10, ge=1, le=100, description="Số ứng viên tối đa (Top-K theo score)")


class DetectCandidateOut(BaseModel):
    cid: int = Field(description="Thứ hạng 1..K theo score giảm dần")
    zyx: list[int] = Field(min_length=3, max_length=3, description="Voxel nguyên (z, y, x) trên khối CT đang mở")
    score: float
    diameter_mm: float = Field(description="Đường kính ước lượng = 2 × bán kính cầu dự đoán (mm)")


class DetectResponse(BaseModel):
    detector_model: str
    elapsed_s: float
    candidates: list[DetectCandidateOut]
    flags: list[str] = Field(description="`lung_crop_fallback`, `out_of_domain:*` — cảnh báo, không chặn")
    min_score: float = Field(description="Ngưỡng score đã áp dụng")
    n_windows: int = Field(description="Số cửa sổ 96³ đã chạy")
    ran_on: Literal["local", "remote"] = Field(default="local", description="Nơi đã chạy lượt quét này: tại chỗ / máy GPU")


class ReloadModelResponse(BaseModel):
    """Trả về của `POST /admin/reload-registry` (endpoint nội bộ, không nằm trong `openapi.json`)."""

    swapped: bool
    model: str | None
    previous_model: str | None
    interface_version: int | None = None
    error: str | None = None


class ReloadDetectResponse(BaseModel):
    swapped: bool = Field(description="True = đã tráo sang bundle production mới; False = giữ bundle cũ")
    detector_model: str | None
    previous_model: str | None
    error: str | None = Field(default=None, description="Loại lỗi khi không tráo được (không kèm chi tiết)")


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


# ---------------------------------------------------------------------------
# Đăng nhập, tài khoản, nhật ký truy cập (SPECS §21.4)
# ---------------------------------------------------------------------------
Role = Literal["doctor", "admin"]


class LoginRequest(_In):
    username: str = Field(min_length=1, max_length=64)
    password: SecretStr = Field(min_length=1, max_length=256)


class PasswordChangeRequest(_In):
    current_password: SecretStr = Field(min_length=1, max_length=256)
    new_password: SecretStr = Field(min_length=1, max_length=256)


class UserCreateRequest(_In):
    username: str = Field(min_length=1, max_length=64)
    password: SecretStr = Field(min_length=1, max_length=256)
    role: Role = "doctor"


class UserPatchRequest(_In):
    active: bool | None = None
    password: SecretStr | None = Field(default=None, min_length=1, max_length=256)


class UserOut(BaseModel):
    username: str
    role: Role
    active: bool
    created_at: str
    last_login_at: str | None


class UserList(BaseModel):
    users: list[UserOut]


class MeResponse(BaseModel):
    auth_enabled: bool = Field(description="False = máy chủ chạy không cần đăng nhập")
    user: UserOut | None


class AuditEntry(BaseModel):
    id: int
    ts: str
    actor: str
    action: str
    study: str | None = Field(description="8 ký tự đầu của mã ca")
    result: str = Field(description="ok | denied | error")
    status: int | None
    ip: str | None
    request_id: str | None
    detail: str | None


class AuditList(BaseModel):
    entries: list[AuditEntry]
