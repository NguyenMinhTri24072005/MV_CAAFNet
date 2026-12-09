"""Nhận tệp tải lên an toàn (SPECS §12.2, §13.5; OPEN_ISSUES Y13, Y14).

- Chép từng `UploadFile` ra thư mục tạm với **trần dung lượng** (`MAX_UPLOAD_MB`, đếm từng byte), đặt lại tên cố định
  (`upload.zip`, `upload.nii.gz`, ...) — **tên tệp gốc không bao giờ được lưu hay ghi log** (thường chứa tên / mã BN).
- Nhận diện định dạng **theo nội dung** (magic bytes), không theo đuôi tệp: zip `PK\\x03\\x04` (DICOM `.zip`, hoặc gói kết
  quả nếu có `package.json` ở gốc), gzip `\\x1f\\x8b` (NIfTI nén), header NIfTI-1 348 byte, header MetaImage dạng văn bản
  (`.mha` một tệp, hoặc `.mhd` + tệp dữ liệu — đúng 2 tệp; dòng `ElementDataFile` được viết lại, cấm LIST / mẫu `%`).
- Kiểm kích thước **trước khi** đọc dữ liệu: header NIfTI (`caafseg.nifti`), `DimSize` của MetaImage, số mục / dung
  lượng / tỷ lệ nén zip (`caafseg.io.safe_extract_zip`).
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path

import SimpleITK as sitk
from fastapi import UploadFile

from caafseg.io import Volume, VolumeError, read_dicom_dir, safe_extract_zip, volume_from_sitk
from caafseg.nifti import NiftiLimits, read_nifti_file
from caafseg.package import is_package_zip
from caafseg_api.errors import ApiError
from caafseg_api.settings import Settings

CHUNK = 1 << 20


@dataclass
class StagedUpload:
    kind: str           # dicom_zip | package | nifti | mha | mhd
    path: Path
    workdir: Path


def copy_capped(upload: UploadFile, dest: Path, remaining: int) -> int:
    n = 0
    with open(dest, "wb") as out:
        while True:
            block = upload.file.read(CHUNK)
            if not block:
                return n
            n += len(block)
            if n > remaining:
                raise ApiError(413, "too_large", "tệp tải lên vượt giới hạn MAX_UPLOAD_MB")
            out.write(block)


def _head(path: Path, n: int = 4096) -> bytes:
    with open(path, "rb") as f:
        return f.read(n)


def _is_nifti1(head: bytes) -> bool:
    if len(head) < 348:
        return False
    return (struct.unpack("<i", head[:4])[0] == 348 or struct.unpack(">i", head[:4])[0] == 348) \
        and head[344:348] == b"n+1\x00"


def _mhd_header(head: bytes) -> dict[str, str] | None:
    try:
        text = head.decode("ascii")
    except UnicodeDecodeError:
        text = head.split(b"\x00", 1)[0].decode("latin-1", errors="replace")
    if not re.match(r"\s*(ObjectType|NDims)\s*=", text):
        return None
    out = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
            if k.strip() == "ElementDataFile":
                break
    return out


def sniff(path: Path) -> str:
    head = _head(path)
    if head[:4] in (b"PK\x03\x04", b"PK\x05\x06"):
        return "zip"
    if head[:2] == b"\x1f\x8b":
        return "gzip"
    if _is_nifti1(head):
        return "nifti"
    if _mhd_header(head) is not None:
        return "mhd_header"
    return "unknown"


def stage(files: list[UploadFile], workdir: Path, settings: Settings) -> StagedUpload:
    if not files:
        raise ApiError(400, "no_file", "cần ít nhất một tệp")
    if len(files) > 2:
        raise ApiError(400, "too_many_files", "chỉ nhận 1 tệp (.zip / .nii / .nii.gz / .mha) hoặc 2 tệp (.mhd + .raw)")
    remaining = settings.max_upload_bytes
    paths = []
    for k, f in enumerate(files):
        p = workdir / f"in{k}"
        remaining -= copy_capped(f, p, remaining)
        paths.append(p)
    kinds = [sniff(p) for p in paths]
    if len(paths) == 1:
        p, kind = paths[0], kinds[0]
        if kind == "zip":
            target = p.rename(workdir / "upload.zip")
            return StagedUpload("package" if is_package_zip(target) else "dicom_zip", target, workdir)
        if kind == "gzip":
            return StagedUpload("nifti", p.rename(workdir / "upload.nii.gz"), workdir)
        if kind == "nifti":
            return StagedUpload("nifti", p.rename(workdir / "upload.nii"), workdir)
        if kind == "mhd_header":
            hdr = _mhd_header(_head(p)) or {}
            if hdr.get("ElementDataFile", "").upper() != "LOCAL":
                raise ApiError(400, "missing_data_file", "tệp .mhd cần gửi kèm tệp dữ liệu (.raw / .zraw)")
            return StagedUpload("mha", p.rename(workdir / "upload.mha"), workdir)
        raise ApiError(415, "unsupported_format",
                       "định dạng không hỗ trợ — cần DICOM .zip, NIfTI .nii/.nii.gz, MetaImage .mha hoặc .mhd + .raw")
    # 2 tệp: đúng một header MetaImage + một tệp dữ liệu
    if sorted(kinds).count("mhd_header") != 1:
        raise ApiError(415, "unsupported_format", "2 tệp chỉ hợp lệ với cặp MetaImage .mhd + .raw")
    hi = kinds.index("mhd_header")
    header, data = paths[hi], paths[1 - hi]
    text = header.read_bytes()
    if len(text) > 64 * 1024:
        raise ApiError(400, "invalid_header", "header .mhd quá lớn")
    lines = text.decode("latin-1").splitlines()
    out_lines, found = [], False
    for line in lines:
        if line.split("=", 1)[0].strip() == "ElementDataFile":
            value = line.split("=", 1)[1].strip() if "=" in line else ""
            if value.upper() in ("LIST", "LOCAL") or "%" in value or not value:
                raise ApiError(400, "invalid_header", "ElementDataFile của .mhd phải là một tệp dữ liệu duy nhất")
            line, found = "ElementDataFile = upload.raw", True
        out_lines.append(line)
    if not found:
        raise ApiError(400, "invalid_header", ".mhd thiếu ElementDataFile")
    (workdir / "upload.mhd").write_text("\n".join(out_lines) + "\n", encoding="latin-1")
    data.rename(workdir / "upload.raw")
    header.unlink()
    return StagedUpload("mhd", workdir / "upload.mhd", workdir)


def _check_dims(nz: int, ny: int, nx: int, settings: Settings) -> None:
    if nz > settings.max_slices:
        raise ApiError(413, "too_many_slices", f"ảnh có {nz} lát (> {settings.max_slices})")
    if max(ny, nx) > settings.max_inplane:
        raise ApiError(413, "too_large", f"lát {ny}×{nx} vượt giới hạn {settings.max_inplane}")


def _mhd_dims(path: Path) -> tuple[int, int, int]:
    hdr = _mhd_header(_head(path, 64 * 1024)) or {}
    try:
        dims = [int(v) for v in hdr.get("DimSize", "").split()]
    except ValueError as exc:
        raise ApiError(400, "invalid_header", "DimSize của MetaImage không hợp lệ") from exc
    if len(dims) != 3 or min(dims) < 1:
        raise ApiError(400, "invalid_header", "MetaImage phải là ảnh 3D")
    return dims[2], dims[1], dims[0]


def read_staged_volume(st: StagedUpload, settings: Settings) -> Volume:
    """Đọc ảnh CT đã chép (không phải gói) → `Volume` ở hướng chuẩn; kiểm giới hạn số lát / kích thước."""
    try:
        if st.kind == "dicom_zip":
            dcm = st.workdir / "dicom"
            dcm.mkdir()
            safe_extract_zip(st.path, dcm, max_entries=settings.max_slices * 2 + 16,
                             max_total_bytes=settings.max_extract_bytes)
            st.path.unlink(missing_ok=True)
            vol = read_dicom_dir(dcm)
            vol.meta["format"] = "dicom_zip"
        elif st.kind == "nifti":
            img = read_nifti_file(st.path, st.workdir,
                                  NiftiLimits(settings.max_slices, settings.max_inplane, settings.max_extract_bytes))
            vol = volume_from_sitk(img, "nifti", {"modality": None})
        elif st.kind in ("mha", "mhd"):
            _check_dims(*_mhd_dims(st.path), settings)
            vol = volume_from_sitk(sitk.ReadImage(str(st.path)), "mhd", {"modality": None})
        else:  # pragma: no cover
            raise ApiError(415, "unsupported_format", "định dạng không hỗ trợ")
    except RuntimeError as exc:          # SimpleITK
        raise ApiError(400, "unreadable_image", "không đọc được ảnh (tệp hỏng hoặc header sai)") from exc
    except VolumeError:
        raise
    _check_dims(*vol.shape, settings)
    return vol
