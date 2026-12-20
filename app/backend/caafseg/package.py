"""Gói kết quả CT + SEG (`package_schema_version: 1`, SPECS §11.3 `package`, §12.2; OPEN_ISSUES Y13–Y17).

Cấu trúc `.zip`:

    package.json                       # mô tả gói (schema `PackageManifest`), ZIP_DEFLATED
    SHA256SUMS                         # "<sha256>  <tệp>" cho mọi tệp còn lại, sắp theo tên, ZIP_DEFLATED
    ct.nii.gz                          # CT int16 HU gốc đã ép hướng, ZIP_STORED (đã gzip, không nén hai lần)
    segmentations/<sid>.nii.gz         # mặt nạ uint8 {0,1}, CopyInformation(ct), ZIP_STORED
    segmentations/<sid>_ai_raw.nii.gz  # chỉ với origin = ai_edited: bản AI gốc

**Ghi** (`write_package`): mọi NIfTI qua `caafseg.nifti.write_nifti`; gói ghi ra tệp trên đĩa (thư mục phiên) rồi API
stream về client — không dựng trong RAM (Y13). Không tag DICOM, không tên tệp gốc (Y14).

**Đọc** (`read_package`) — 6 bước kiểm tra:
1. chỉ đúng danh sách mục cho phép (`sid` khớp `^[A-Za-z0-9_-]{1,32}$`); đường dẫn tuyệt đối, `..`, symlink, mục lạ →
   `400`;
2. tổng dung lượng giải nén, tỷ lệ nén, số mục; với mỗi `.nii.gz` đọc header 348 byte sau giải nén và từ chối kích
   thước vượt giới hạn **trước khi** giải nén dữ liệu, rồi giải nén có trần = kích thước khai báo → `413`;
3. `package.json` ≤ 1 MB, schema Pydantic (`extra = forbid`), `package_schema_version` được hỗ trợ → `422`;
4. đối chiếu `SHA256SUMS` cho mọi mục → `422`;
5. mặt nạ khớp hình học với `ct.nii.gz` (`shape` tuyệt đối, spacing/origin ≤ 1e-3 mm, direction ≤ 1e-5), giá trị
   `{0, 1}` hoặc nhãn đơn `{0, N}` (nhiều nhãn → từ chối) → `422`;
6. **tính lại mọi số đo** bằng `measure`; lệch tương đối > 1e-3 hoặc khác `measure_version` → cảnh báo
   `measurement_mismatch:<sid>` (không từ chối), luôn dùng số tính lại; `ai_vs_edited` tính lại từ `_ai_raw` nếu có.

Nguồn gốc (`origin`, `model`, ghi chú) đọc từ gói là **tự khai báo, chưa xác thực** (`provenance_verified = False`,
Y17): `SHA256SUMS` chỉ phát hiện tệp hỏng, không chống sửa có chủ đích (ký số gói thuộc `M9`).

Phase 16 (`Z11`, mở rộng tương thích ngược, vẫn `package_schema_version: 1`): mỗi mục phân đoạn ghi thêm `seed_source`
(`manual_click` | `auto_detect`, `null` với manual) và `detector_model` (`id@version` | `null`). Gói cũ không có hai
trường này vẫn đọc được: mặt nạ AI nhận `seed_source = manual_click` (mọi mặt nạ AI trước Phase 16 đều từ click tay).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import stat
import tempfile
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast

import numpy as np
import SimpleITK as sitk
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from caafseg.edit import NOTE_MAX_CHARS, SID_RE, EditError, SegRecord, ai_vs_edited, utc_now
from caafseg.export import DISCLAIMER
from caafseg.io import CANONICAL_ORIENTATION, Volume, VolumeError, orientation_code, volume_from_sitk
from caafseg.measure import MEASURE_VERSION, measure
from caafseg.nifti import (NiftiError, NiftiLimits, binary_mask_array, ct_image, decompress_nifti_capped,
                           geometry_mismatch, mask_image, write_nifti)

PACKAGE_SCHEMA_VERSION = 1
SUPPORTED_SCHEMA_VERSIONS = (1,)
MANIFEST_NAME = "package.json"
SUMS_NAME = "SHA256SUMS"
CT_NAME = "ct.nii.gz"
SEG_DIR = "segmentations"
_SEG_ENTRY_RE = re.compile(r"^segmentations/([A-Za-z0-9_-]{1,32}?)(_ai_raw)?\.nii\.gz$")
MEAS_RTOL = 1e-3
NUMERIC_KEYS_SKIP = {"mean_prob"}   # đầu ra mô hình, không tính lại được từ mặt nạ


class PackageError(ValueError):
    """Gói không qua kiểm tra; thông điệp không chứa PHI. `status`: 400 sai dạng, 413 vượt giới hạn, 422 toàn vẹn /
    schema / hình học."""

    def __init__(self, message: str, status: int = 422, code: str = "invalid_package"):
        super().__init__(message)
        self.status, self.code = status, code


@dataclass(frozen=True)
class PackageLimits:
    max_slices: int = 1500
    max_inplane: int = 2048
    max_total_bytes: int = 4 * 1024 ** 3      # tổng giải nén các mục zip
    max_ratio: float = 200.0                  # tỷ lệ nén zip tổng (mục .nii.gz STORED ≈ 1)
    max_segments: int = 100
    manifest_max_bytes: int = 1024 ** 2
    sums_max_bytes: int = 64 * 1024

    def nifti(self) -> NiftiLimits:
        return NiftiLimits(self.max_slices, self.max_inplane, self.max_total_bytes)


# ---------------------------------------------------------------------------
# Schema package.json (Pydantic v2)
# ---------------------------------------------------------------------------
class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CtInfo(_Strict):
    file: Literal["ct.nii.gz"]
    dtype: Literal["int16"]
    shape_zyx: list[int] = Field(min_length=3, max_length=3)
    spacing_zyx_mm: list[float] = Field(min_length=3, max_length=3)
    origin_xyz_mm: list[float] = Field(min_length=3, max_length=3)
    direction: list[float] = Field(min_length=9, max_length=9)
    source_format: str | None = Field(default=None, max_length=32)
    domain_warnings: list[str] = Field(default_factory=list, max_length=32)


class SegEntry(_Strict):
    sid: str = Field(pattern=SID_RE.pattern)
    file: str
    ai_raw_file: str | None = None
    origin: Literal["ai", "ai_edited", "manual"]
    source: Literal["app", "external_import"] = "app"
    model: str | None = Field(default=None, max_length=200)
    click_zyx: list[int] | None = Field(default=None, min_length=3, max_length=3)
    z_range: list[int] | None = Field(default=None, min_length=2, max_length=2)
    revision: int = Field(ge=1)
    created_at: str = Field(max_length=40)
    edited_at: str | None = Field(default=None, max_length=40)
    measure_version: int | None = None
    measurements: dict[str, Any] = Field(default_factory=dict)
    ai_vs_edited: dict[str, float | None] | None = None
    flags: list[str] = Field(default_factory=list, max_length=64)
    note: str | None = Field(default=None, max_length=NOTE_MAX_CHARS)
    seed_source: Literal["manual_click", "auto_detect"] | None = None       # Z11 (Phase 16); thiếu = gói cũ
    detector_model: str | None = Field(default=None, max_length=200)


class PackageManifest(_Strict):
    package_schema_version: Literal[1]
    app_version: str = Field(max_length=40)
    measure_version: int
    created_at: str = Field(max_length=40)
    disclaimer: str = Field(max_length=500)
    ct: CtInfo
    segmentations: list[SegEntry] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Tiện ích
# ---------------------------------------------------------------------------
@dataclass
class PackageSegment:
    record: SegRecord
    mask: np.ndarray                          # uint8 (Z, Y, X)
    ai_raw: np.ndarray | None = None


@dataclass
class ImportedPackage:
    volume: Volume
    segments: list[PackageSegment]
    warnings: list[str] = field(default_factory=list)
    manifest: dict[str, Any] = field(default_factory=dict)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _json_safe(obj: Any):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def package_filename(study_id: str, now: datetime | None = None) -> str:
    """`caafseg_study_<study_id rút gọn>_<YYYYMMDD-HHMM>.zip` (thời điểm xuất, UTC) — không tên tệp gốc / mã BN."""
    now = now or datetime.now(timezone.utc)
    short = re.sub(r"[^A-Za-z0-9]", "", study_id)[:8] or "study"
    return f"caafseg_study_{short}_{now.strftime('%Y%m%d-%H%M')}.zip"


def is_package_zip(path: str | Path) -> bool:
    """Zip có `package.json` ở gốc → gói kết quả (POST /studies tự nhận diện)."""
    try:
        with zipfile.ZipFile(path) as zf:
            return any(i.filename == MANIFEST_NAME for i in zf.infolist())
    except (zipfile.BadZipFile, OSError):
        return False


# ---------------------------------------------------------------------------
# Ghi gói
# ---------------------------------------------------------------------------
def write_package(out_zip: str | Path, hu: np.ndarray, spacing_zyx, origin_xyz, direction,
                  segments: list[PackageSegment], *, app_version: str, source_format: str | None = None,
                  domain_warnings: list[str] | None = None, include_ai_raw: bool = True,
                  workdir: str | Path | None = None) -> Path:
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="pkg_", dir=workdir or out_zip.parent))
    try:
        ct = ct_image(hu, spacing_zyx, origin_xyz, direction)
        files: dict[str, Path] = {CT_NAME: write_nifti(ct, tmp / CT_NAME)}
        entries = []
        for seg in segments:
            r = seg.record
            fname = f"{SEG_DIR}/{r.sid}.nii.gz"
            files[fname] = write_nifti(mask_image(seg.mask, ct), tmp / fname)
            raw_name = None
            if include_ai_raw and seg.ai_raw is not None and r.origin == "ai_edited":
                raw_name = f"{SEG_DIR}/{r.sid}_ai_raw.nii.gz"
                files[raw_name] = write_nifti(mask_image(seg.ai_raw, ct), tmp / raw_name)
            entries.append(_json_safe({
                "sid": r.sid, "file": fname, "ai_raw_file": raw_name, "origin": r.origin, "source": r.source,
                "model": r.model, "click_zyx": r.click_zyx, "z_range": r.z_range, "revision": r.revision,
                "created_at": r.created_at, "edited_at": r.edited_at, "measure_version": r.measure_version,
                "measurements": r.measurements, "ai_vs_edited": r.ai_vs_edited, "flags": list(r.flags),
                "note": r.note, "seed_source": r.seed_source, "detector_model": r.detector_model,
            }))
        sz, sy, sx = (float(v) for v in spacing_zyx)
        manifest = {
            "package_schema_version": PACKAGE_SCHEMA_VERSION, "app_version": app_version,
            "measure_version": MEASURE_VERSION, "created_at": utc_now(), "disclaimer": DISCLAIMER,
            "ct": {"file": CT_NAME, "dtype": "int16", "shape_zyx": [int(v) for v in np.shape(hu)],
                   "spacing_zyx_mm": [sz, sy, sx], "origin_xyz_mm": [float(v) for v in origin_xyz],
                   "direction": [float(v) for v in direction], "source_format": source_format,
                   "domain_warnings": list(domain_warnings or [])},
            "segmentations": entries,
        }
        PackageManifest.model_validate(manifest)          # tự kiểm schema trước khi ghi
        mpath = tmp / MANIFEST_NAME
        mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        files[MANIFEST_NAME] = mpath
        sums = "".join(f"{_sha256_file(files[n])}  {n}\n" for n in sorted(files))
        partial = out_zip.with_name(out_zip.name + ".part")
        with zipfile.ZipFile(partial, "w") as zf:
            zf.writestr(zipfile.ZipInfo(MANIFEST_NAME, (1980, 1, 1, 0, 0, 0)), mpath.read_bytes(),
                        compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr(zipfile.ZipInfo(SUMS_NAME, (1980, 1, 1, 0, 0, 0)), sums.encode("ascii"),
                        compress_type=zipfile.ZIP_DEFLATED)
            for name in sorted(n for n in files if n.endswith(".nii.gz")):
                zf.write(files[name], name, compress_type=zipfile.ZIP_STORED)
        partial.replace(out_zip)
        return out_zip
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Đọc gói — 6 bước
# ---------------------------------------------------------------------------
def _is_unsafe(info: zipfile.ZipInfo) -> bool:
    name = info.filename
    parts = PurePosixPath(name.replace("\\", "/")).parts
    if "\\" in name or name.startswith("/") or (len(name) > 1 and name[1] == ":") or ".." in parts:
        return True
    return ((info.external_attr >> 16) & 0o170000) == stat.S_IFLNK


def _step1_entries(zf: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    infos, seen = [], set()
    for info in zf.infolist():
        if _is_unsafe(info):
            raise PackageError("gói chứa đường dẫn không an toàn (tuyệt đối, '..', '\\' hoặc symlink)", 400,
                               "unsafe_path")
        if info.is_dir():
            if info.filename != f"{SEG_DIR}/":
                raise PackageError("gói chứa thư mục ngoài danh sách cho phép", 400, "unexpected_entry")
            continue
        name = info.filename
        if name in seen:
            raise PackageError("gói chứa mục trùng tên", 400, "unexpected_entry")
        seen.add(name)
        if name not in (MANIFEST_NAME, SUMS_NAME, CT_NAME) and not _SEG_ENTRY_RE.match(name):
            raise PackageError("gói chứa mục ngoài danh sách cho phép (package.json, SHA256SUMS, ct.nii.gz, "
                               "segmentations/<sid>[_ai_raw].nii.gz)", 400, "unexpected_entry")
        infos.append(info)
    for required in (MANIFEST_NAME, SUMS_NAME, CT_NAME):
        if required not in seen:
            raise PackageError(f"gói thiếu {required}", 422, "missing_entry")
    return infos


def _step2_limits(infos: list[zipfile.ZipInfo], limits: PackageLimits) -> None:
    if len(infos) > 3 + 2 * limits.max_segments:
        raise PackageError(f"gói có {len(infos)} mục (> {3 + 2 * limits.max_segments})", 413, "too_large")
    total = sum(i.file_size for i in infos)
    if total > limits.max_total_bytes:
        raise PackageError(f"gói giải nén {total / 1024 ** 3:.2f} GiB vượt giới hạn", 413, "too_large")
    packed = sum(i.compress_size for i in infos)
    if packed and total / packed > limits.max_ratio:
        raise PackageError(f"tỷ lệ nén gói {total / packed:.0f}× vượt giới hạn (nghi zip bomb)", 413, "zip_bomb")
    for i in infos:     # mục nhỏ (JSON) nén cao là bình thường → chỉ xét mục > 1 MiB
        if i.file_size > 1024 ** 2 and i.compress_size and i.file_size / i.compress_size > limits.max_ratio:
            raise PackageError("một mục của gói có tỷ lệ nén bất thường (nghi zip bomb)", 413, "zip_bomb")


def _read_small(zf: zipfile.ZipFile, info: zipfile.ZipInfo, cap: int, what: str) -> bytes:
    if info.file_size > cap:
        raise PackageError(f"{what} lớn hơn {cap // 1024} KiB", 422, "invalid_manifest")
    with zf.open(info) as f:
        data = f.read(cap + 1)
    if len(data) > cap:
        raise PackageError(f"{what} lớn hơn {cap // 1024} KiB", 422, "invalid_manifest")
    return data


def _extract_entry(zf: zipfile.ZipFile, info: zipfile.ZipInfo, dest: Path) -> tuple[Path, str]:
    """Chép mục zip ra `dest` (trần = kích thước khai báo) và trả SHA-256 của bytes nén gzip."""
    h = hashlib.sha256()
    n = 0
    with zf.open(info) as src, open(dest, "wb") as out:
        for block in iter(lambda: src.read(1 << 20), b""):
            n += len(block)
            if n > info.file_size:
                raise PackageError("mục zip giải nén vượt kích thước khai báo", 413, "zip_bomb")
            h.update(block)
            out.write(block)
    return dest, h.hexdigest()


def _canonical(img: sitk.Image) -> sitk.Image:
    if orientation_code(img.GetDirection()) != CANONICAL_ORIENTATION:
        img = sitk.DICOMOrient(img, CANONICAL_ORIENTATION)
    return img


def read_nifti_checked(path: Path, workdir: Path, limits: PackageLimits) -> sitk.Image:
    """`.nii.gz` đã chép ra đĩa → kiểm header (giới hạn) → giải nén có trần → SimpleITK."""
    raw = workdir / (path.name.replace(".nii.gz", "") + ".raw.nii")
    try:
        with open(path, "rb") as f:
            gz = f.read(2) == b"\x1f\x8b"
            f.seek(0)
            decompress_nifti_capped(f, raw, limits.nifti(), gzipped=gz)
        try:
            return sitk.ReadImage(str(raw))
        except RuntimeError as exc:
            raise NiftiError("SimpleITK không đọc được NIfTI", 422, "invalid_nifti") from exc
    except NiftiError as exc:
        raise PackageError(str(exc), exc.status, exc.code) from exc
    finally:
        raw.unlink(missing_ok=True)


def mask_from_image(img: sitk.Image, ct_ref: sitk.Image, what: str = "mặt nạ") -> np.ndarray:
    """Ép hướng mặt nạ về LPS (tọa độ thế giới không đổi), kiểm hình học với CT, nhị phân hóa (bước 5)."""
    try:
        img = _canonical(img)
    except RuntimeError as exc:
        raise PackageError(f"{what}: không ép được hướng", 422, "geometry_mismatch") from exc
    why = geometry_mismatch(img, ct_ref)
    if why:
        raise PackageError(f"{what} lệch hình học với CT: {why}", 422, "geometry_mismatch")
    try:
        return binary_mask_array(img)
    except NiftiError as exc:
        raise PackageError(f"{what}: {exc}", exc.status, exc.code) from exc


def _num_mismatch(a: Any, b: Any) -> bool:
    if isinstance(b, bool) or isinstance(a, bool):
        return a != b
    if isinstance(b, (int, float)) or isinstance(a, (int, float)):
        fa = float("nan") if a is None else float(a)
        fb = float("nan") if b is None else float(b)
        if math.isnan(fa) and math.isnan(fb):
            return False
        if math.isnan(fa) != math.isnan(fb):
            return True
        return abs(fa - fb) > MEAS_RTOL * max(abs(fb), 1e-9)
    if isinstance(b, (list, tuple)) or isinstance(a, (list, tuple)):
        if a is None or b is None or len(a) != len(b):
            return a != b
        return any(_num_mismatch(x, y) for x, y in zip(a, b))
    return a != b


def compare_measurements(declared: dict[str, Any], recomputed: dict[str, Any],
                         declared_version: int | None) -> list[str]:
    """Khóa có số đo khai báo lệch số tính lại (rỗng = khớp). Khác `measure_version` → `["measure_version"]`."""
    if declared_version is not None and int(declared_version) != MEASURE_VERSION:
        return ["measure_version"]
    return sorted(k for k, v in declared.items()
                  if k in recomputed and k not in NUMERIC_KEYS_SKIP and k != "measure_version"
                  and _num_mismatch(v, recomputed[k]))


def read_package(zip_path: str | Path, workdir: str | Path, limits: PackageLimits | None = None) -> ImportedPackage:
    limits = limits or PackageLimits()
    work = Path(tempfile.mkdtemp(prefix="imp_", dir=workdir))
    try:
        try:
            zf = zipfile.ZipFile(zip_path)
        except (zipfile.BadZipFile, OSError) as exc:
            raise PackageError("tệp không phải zip hợp lệ", 400, "invalid_zip") from exc
        with zf:
            infos = _step1_entries(zf)                                       # (1)
            _step2_limits(infos, limits)                                     # (2) zip
            by_name = {i.filename: i for i in infos}
            raw_manifest = _read_small(zf, by_name[MANIFEST_NAME], limits.manifest_max_bytes, "package.json")
            raw_sums = _read_small(zf, by_name[SUMS_NAME], limits.sums_max_bytes, "SHA256SUMS")
            local: dict[str, Path] = {}
            digests: dict[str, str] = {}
            for k, name in enumerate(sorted(n for n in by_name if n.endswith(".nii.gz"))):
                p, digest = _extract_entry(zf, by_name[name], work / f"e{k:04d}.nii.gz")
                local[name], digests[name] = p, digest
        digests[MANIFEST_NAME] = hashlib.sha256(raw_manifest).hexdigest()

        # (2) header từng .nii.gz trước khi giải nén dữ liệu (đọc ở dưới), (3) schema
        try:
            data = json.loads(raw_manifest.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PackageError("package.json không phải JSON UTF-8 hợp lệ", 422, "invalid_manifest") from exc
        if not isinstance(data, dict):
            raise PackageError("package.json phải là object", 422, "invalid_manifest")
        ver = data.get("package_schema_version")
        if ver not in SUPPORTED_SCHEMA_VERSIONS:
            raise PackageError(f"package_schema_version {ver!r} không được hỗ trợ (hỗ trợ "
                               f"{list(SUPPORTED_SCHEMA_VERSIONS)})", 422, "unsupported_schema_version")
        try:
            manifest = PackageManifest.model_validate(data)
        except ValidationError as exc:
            locs = sorted({".".join(str(p) for p in e["loc"]) for e in exc.errors()})[:5]
            raise PackageError(f"package.json sai schema tại: {', '.join(locs)}", 422, "invalid_manifest") from exc
        if len(manifest.segmentations) > limits.max_segments:
            raise PackageError("gói có quá nhiều phân đoạn", 413, "too_large")
        referenced = {CT_NAME}
        sids = set()
        for s in manifest.segmentations:
            if s.sid in sids:
                raise PackageError("package.json có sid trùng", 422, "invalid_manifest")
            sids.add(s.sid)
            if s.file != f"{SEG_DIR}/{s.sid}.nii.gz":
                raise PackageError(f"phân đoạn {s.sid}: tên tệp không khớp sid", 422, "invalid_manifest")
            if s.ai_raw_file is not None:
                if s.ai_raw_file != f"{SEG_DIR}/{s.sid}_ai_raw.nii.gz" or s.origin != "ai_edited":
                    raise PackageError(f"phân đoạn {s.sid}: ai_raw_file chỉ hợp lệ với origin ai_edited",
                                       422, "invalid_manifest")
                referenced.add(s.ai_raw_file)
            if s.origin == "manual" and s.model is not None:
                raise PackageError(f"phân đoạn {s.sid}: manual không có model", 422, "invalid_manifest")
            referenced.add(s.file)
        if set(local) != referenced:
            raise PackageError("danh sách tệp NIfTI trong gói không khớp package.json", 422, "invalid_manifest")

        # (4) SHA256SUMS
        try:
            sums_text = raw_sums.decode("ascii")
        except UnicodeDecodeError as exc:
            raise PackageError("SHA256SUMS không phải ASCII", 422, "checksum_mismatch") from exc
        declared: dict[str, str] = {}
        for line in sums_text.splitlines():
            if not line.strip():
                continue
            m = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line.strip())
            if not m:
                raise PackageError("SHA256SUMS sai định dạng", 422, "checksum_mismatch")
            declared[m.group(2)] = m.group(1)
        if set(declared) != set(digests):
            raise PackageError("SHA256SUMS không liệt kê đúng các tệp trong gói", 422, "checksum_mismatch")
        bad = sorted(n for n in digests if declared[n] != digests[n])
        if bad:
            raise PackageError(f"sai SHA-256: {', '.join(bad)}", 422, "checksum_mismatch")

        # (2) + (5) CT & mặt nạ
        ct_img = read_nifti_checked(local[CT_NAME], work, limits)
        if ct_img.GetPixelID() != sitk.sitkInt16:
            raise PackageError("ct.nii.gz phải là int16", 422, "invalid_ct")
        try:
            volume = volume_from_sitk(ct_img, "package", {"source_format": manifest.ct.source_format})
        except VolumeError as exc:
            raise PackageError(f"ct.nii.gz không hợp lệ: {exc}", 422, "invalid_ct") from exc
        if list(volume.shape) != list(manifest.ct.shape_zyx):
            raise PackageError("ct.nii.gz khác shape_zyx khai báo", 422, "geometry_mismatch")
        ct_ref = _geometry_only(volume)
        segments: list[PackageSegment] = []
        warnings: list[str] = []
        for s in manifest.segmentations:
            mask = mask_from_image(read_nifti_checked(local[s.file], work, limits), ct_ref, f"mặt nạ {s.sid}")
            if not mask.any():
                raise PackageError(f"mặt nạ {s.sid} rỗng", 422, "invalid_mask")
            raw = None
            if s.ai_raw_file:
                raw = mask_from_image(read_nifti_checked(local[s.ai_raw_file], work, limits), ct_ref,
                                      f"ai_raw {s.sid}")
            # (6) tính lại số đo
            meas = measure(mask, volume.hu, volume.spacing_zyx)
            if s.origin == "ai" and "mean_prob" in s.measurements:
                meas["mean_prob"] = s.measurements["mean_prob"]
            flags = [f for f in s.flags if f != "measurement_mismatch"]
            if compare_measurements(s.measurements, meas, s.measure_version):
                warnings.append(f"measurement_mismatch:{s.sid}")
                flags.append("measurement_mismatch")
            ave = ai_vs_edited(raw, mask) if raw is not None else cast("dict[str, float] | None", s.ai_vs_edited)
            try:
                rec = SegRecord(sid=s.sid, origin=s.origin, source=s.source, model=s.model,
                                click_zyx=s.click_zyx, z_range=meas["z_range"] if s.origin != "ai" else s.z_range,
                                revision=s.revision, created_at=s.created_at, edited_at=s.edited_at,
                                measure_version=MEASURE_VERSION, measurements=meas, ai_vs_edited=ave, flags=flags,
                                note=s.note, has_ai_raw=raw is not None, provenance_verified=False,
                                seed_source=s.seed_source, detector_model=s.detector_model)
            except EditError as exc:
                raise PackageError(f"phân đoạn {s.sid}: {exc}", 422, "invalid_manifest") from exc
            segments.append(PackageSegment(rec, mask, raw))
        return ImportedPackage(volume=volume, segments=segments, warnings=warnings,
                               manifest=manifest.model_dump())
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _geometry_only(volume: Volume) -> sitk.Image:
    """Ảnh 1 kênh rỗng cùng size + hình học với CT (để `geometry_mismatch`, không chép mảng HU)."""
    img = sitk.Image([int(v) for v in reversed(volume.shape)], sitk.sitkUInt8)
    sz, sy, sx = volume.spacing_zyx
    img.SetSpacing((float(sx), float(sy), float(sz)))
    img.SetOrigin(tuple(float(v) for v in volume.origin_xyz))
    img.SetDirection(tuple(float(v) for v in volume.direction))
    return img


def read_external_mask(path: str | Path, volume: Volume, workdir: str | Path,
                       limits: PackageLimits | None = None) -> np.ndarray:
    """Mặt nạ `.nii` / `.nii.gz` rời (vd. từ 3D Slicer) cho ca đang mở: kiểm header, ép hướng, khớp hình học (bước 5)."""
    limits = limits or PackageLimits()
    work = Path(tempfile.mkdtemp(prefix="msk_", dir=workdir))
    try:
        img = read_nifti_checked(Path(path), work, limits)
        if img.GetDimension() != 3:
            raise PackageError("mặt nạ phải là ảnh 3D", 422, "invalid_mask")
        mask = mask_from_image(img, _geometry_only(volume))
        if not mask.any():
            raise PackageError("mặt nạ rỗng", 422, "invalid_mask")
        return mask
    finally:
        shutil.rmtree(work, ignore_errors=True)
