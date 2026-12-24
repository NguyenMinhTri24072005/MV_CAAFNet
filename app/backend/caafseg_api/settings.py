"""Cấu hình qua biến môi trường (pydantic-settings, SPECS §13.1): `MODEL_STORE`, `REGISTRY_PATH`, `MODEL_OVERRIDE`,
`MAX_UPLOAD_MB`, `SESSION_TTL_MIN`, `CORS_ORIGINS`, `ADMIN_TOKEN`, `LOG_LEVEL`, cộng `SESSION_DIR`, `MAX_SESSIONS`,
`MAX_SLICES`, `MAX_INPLANE`, `MAX_EXTRACT_MB`, `AUTH_*` / `AUDIT_RETENTION_DAYS` / `COOKIE_SECURE` (§21.4), `DETECT_REGISTRY_PATH` (Phase 16, `Z9`), `REMOTE_MODEL_URL` / `REMOTE_MODEL_KEY` (§21.6). `ORT_NUM_THREADS` / `MAX_BATCH` do
`caafseg.runtime` đọc trực tiếp; `DET_MAX_BATCH` do `caafseg.detect` đọc."""
from __future__ import annotations

import tempfile
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="", case_sensitive=False, extra="ignore", protected_namespaces=())

    model_store: Path = Field(default=REPO_ROOT / "models", description="Thư mục chứa bundle <id>/<version>/")
    registry_path: Path | None = Field(default=None, description="registry.yaml (mặc định: MODEL_STORE hoặc app/models)")
    model_override: str | None = Field(default=None, description="Ép bundle phục vụ mặc định `id@version`")
    load_model_on_startup: bool = True
    detect_registry_path: Path | None = Field(
        default=None, description="registry_detect.yaml của Detector 3D (mặc định: MODEL_STORE hoặc app/models; Z9)")
    load_detector_on_startup: bool = True

    # Mượn GPU của dịch vụ mô hình trên Colab (SPECS §21.6); trống = chạy mô hình ngay tại đây
    remote_model_url: str | None = Field(default=None, description="Link của dịch vụ mô hình (notebook 22)")
    remote_model_key: SecretStr | None = Field(default=None, description="Khóa dùng chung với dịch vụ mô hình")

    max_upload_mb: float = Field(default=1024, gt=0)
    max_extract_mb: float = Field(default=3072, gt=0, description="Tổng dung lượng giải nén tối đa của zip tải lên")
    max_slices: int = Field(default=1500, ge=3)
    max_inplane: int = Field(default=2048, ge=64)
    max_segments: int = Field(default=100, ge=1)

    session_dir: Path = Field(default=Path(tempfile.gettempdir()) / "caafseg_sessions",
                              description="Thư mục phiên trên đĩa (không tmpfs, Y13)")
    session_ttl_min: float = Field(default=60, gt=0)
    max_sessions: int = Field(default=8, ge=1)
    purge_interval_s: float = Field(default=60, gt=0)

    cors_origins: str = Field(default="", description="Danh sách origin, phân tách bằng dấu phẩy")
    admin_token: SecretStr | None = None

    # Đăng nhập (SPECS §21.4): mặc định tắt để chạy trên chính laptop như cũ; start_lan.bat và notebook 21 luôn bật
    auth_enabled: bool = False
    auth_dir: Path = Field(default=REPO_ROOT / "data" / "auth", description="Thư mục auth.db (tài khoản, nhật ký)")
    auth_idle_min: float = Field(default=60, gt=0, description="Đăng xuất khi không dùng (phút)")
    auth_max_hours: float = Field(default=12, gt=0, description="Tuổi tối đa của một phiên đăng nhập (giờ)")
    audit_retention_days: float = Field(default=365, gt=0, description="Số ngày giữ nhật ký truy cập")
    cookie_secure: bool = Field(default=False, description="Chỉ bật khi người dùng mở ứng dụng bằng HTTPS")
    log_level: str = "INFO"

    @field_validator("registry_path", "detect_registry_path", "remote_model_url", mode="before")
    @classmethod
    def _empty_path_is_none(cls, v):
        # compose truyền `${VAR:-}` = chuỗi rỗng khi không đặt → coi như không đặt (dùng đường dẫn mặc định)
        return None if isinstance(v, str) and not v.strip() else v

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 ** 2)

    @property
    def max_extract_bytes(self) -> int:
        return int(self.max_extract_mb * 1024 ** 2)

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]
