"""Ghi / đọc NIfTI an toàn — **một hàm ghi NIfTI duy nhất** cho mọi tệp (SPECS §11.3 `package`, OPEN_ISSUES Y14, Y15).

- `ct_image(volume)`: CT dựng **mới** từ mảng `int16 (Z, Y, X)` rồi đặt `spacing`, `origin`, `direction` (không chép
  metadata DICOM nào).
- `mask_image(mask, ct)`: mặt nạ `uint8 {0, 1}` lấy hình học bằng `CopyInformation(ct)` → lưới voxel và affine trùng
  tuyệt đối với CT.
- `write_nifti(img, path)`: xóa mọi khóa metadata của ảnh, đặt trường văn bản header về giá trị cố định không định danh
  (`descrip` = `HEADER_DESCRIP`, `aux_file` / `intent_name` rỗng, không extension) rồi ghi bằng SimpleITK — SimpleITK tự
  đổi LPS ↔ RAS, `qform` và `sform` cùng một affine.
- `precheck_nifti_header(...)`: đọc 348 byte header (sau giải nén gzip) và từ chối kích thước vượt giới hạn **trước khi**
  giải nén phần dữ liệu; `decompress_nifti_capped(...)` giải nén có trần = kích thước khai báo (chống gzip bomb lồng).
- `geometry_mismatch(a, b)`: so hình học với dung sai `spacing`/`origin` ≤ 1e-3 mm, `direction` ≤ 1e-5 (header NIfTI lưu
  số thực 32 bit).
"""
from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
import SimpleITK as sitk

HEADER_DESCRIP = "caafseg research tool - not for diagnosis"   # ASCII, ≤ 80 byte, không định danh
NIFTI1_HEADER_SIZE = 348
GEOM_TOL_MM = 1e-3
DIRECTION_TOL = 1e-5
# bitpix hợp lệ theo datatype NIfTI-1 (chỉ ảnh vô hướng)
_DATATYPE_BITPIX = {2: 8, 4: 16, 8: 32, 16: 32, 64: 64, 256: 8, 512: 16, 768: 32, 1024: 64, 1280: 64}


class NiftiError(ValueError):
    """Tệp NIfTI không hợp lệ; `status` gợi ý mã HTTP (413 = vượt giới hạn kích thước, 422 = sai dạng)."""

    def __init__(self, message: str, status: int = 422, code: str = "invalid_nifti"):
        super().__init__(message)
        self.status, self.code = status, code


# ---------------------------------------------------------------------------
# Ghi
# ---------------------------------------------------------------------------
def ct_image(hu_zyx: np.ndarray, spacing_zyx, origin_xyz, direction) -> sitk.Image:
    """CT `int16` dựng mới từ mảng (không metadata) + hình học."""
    img = sitk.GetImageFromArray(np.ascontiguousarray(np.asarray(hu_zyx, dtype=np.int16)))
    sz, sy, sx = (float(v) for v in spacing_zyx)
    img.SetSpacing((sx, sy, sz))
    img.SetOrigin(tuple(float(v) for v in origin_xyz))
    img.SetDirection(tuple(float(v) for v in direction))
    return img


def mask_image(mask_zyx: np.ndarray, ct: sitk.Image) -> sitk.Image:
    """Mặt nạ `uint8 {0, 1}` cùng hình học với `ct` (`CopyInformation`)."""
    m = (np.asarray(mask_zyx) > 0).astype(np.uint8)
    size_zyx = tuple(reversed(ct.GetSize()))
    if m.shape != size_zyx:
        raise ValueError(f"mặt nạ {m.shape} khác kích thước CT {size_zyx}")
    img = sitk.GetImageFromArray(np.ascontiguousarray(m))
    img.CopyInformation(ct)
    return img


def write_nifti(img: sitk.Image, path: str | Path) -> Path:
    """**Hàm ghi NIfTI duy nhất** của dự án (CT, mặt nạ, gói kết quả, xuất lẻ)."""
    path = Path(path)
    name = path.name.lower()
    if not name.endswith((".nii", ".nii.gz")):
        raise ValueError("write_nifti chỉ ghi .nii / .nii.gz")
    for key in list(img.GetMetaDataKeys()):
        img.EraseMetaData(key)
    img.SetMetaData("ITK_FileNotes", HEADER_DESCRIP)   # → trường `descrip` của header
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(path), useCompression=name.endswith(".gz"))
    return path


# ---------------------------------------------------------------------------
# Đọc có kiểm tra
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class NiftiLimits:
    max_slices: int = 1500
    max_inplane: int = 2048
    max_bytes: int = 4 * 1024 ** 3


@dataclass(frozen=True)
class NiftiHeaderInfo:
    dims_xyz: tuple[int, int, int]
    datatype: int
    bitpix: int
    vox_offset: int
    file_bytes: int                      # vox_offset + dữ liệu


def parse_nifti1_header(raw: bytes) -> NiftiHeaderInfo:
    if len(raw) < NIFTI1_HEADER_SIZE:
        raise NiftiError("header NIfTI quá ngắn", 422, "invalid_nifti")
    for endian in ("<", ">"):
        if struct.unpack(endian + "i", raw[:4])[0] == NIFTI1_HEADER_SIZE:
            break
    else:
        raise NiftiError("không phải NIfTI-1 (sizeof_hdr ≠ 348; NIfTI-2 không hỗ trợ)", 422, "invalid_nifti")
    if raw[344:347] not in (b"n+1", b"ni1"):
        raise NiftiError("magic NIfTI-1 không hợp lệ", 422, "invalid_nifti")
    dim = struct.unpack(endian + "8h", raw[40:56])
    datatype, bitpix = struct.unpack(endian + "hh", raw[70:74])
    vox_offset = struct.unpack(endian + "f", raw[108:112])[0]
    ndim = int(dim[0])
    if not 2 <= ndim <= 4 or any(int(d) < 1 for d in dim[1:ndim + 1]):
        raise NiftiError(f"số chiều NIfTI không hợp lệ ({ndim})", 422, "invalid_nifti")
    if ndim == 4 and int(dim[4]) != 1:
        raise NiftiError("NIfTI 4D (nhiều khung) không hỗ trợ", 422, "invalid_nifti")
    if _DATATYPE_BITPIX.get(int(datatype)) != int(bitpix):
        raise NiftiError(f"datatype NIfTI {datatype} / bitpix {bitpix} không hỗ trợ", 422, "invalid_nifti")
    dims = (int(dim[1]), int(dim[2]), int(dim[3]) if ndim >= 3 else 1)
    vox = int(vox_offset) if raw[344:347] == b"n+1" else 0
    if vox < NIFTI1_HEADER_SIZE and raw[344:347] == b"n+1":
        raise NiftiError("vox_offset NIfTI không hợp lệ", 422, "invalid_nifti")
    data = dims[0] * dims[1] * dims[2] * int(bitpix) // 8
    return NiftiHeaderInfo(dims, int(datatype), int(bitpix), vox, vox + data)


def check_limits(info: NiftiHeaderInfo, limits: NiftiLimits) -> None:
    nx, ny, nz = info.dims_xyz
    if nz > limits.max_slices:
        raise NiftiError(f"NIfTI có {nz} lát (> {limits.max_slices})", 413, "too_large")
    if max(nx, ny) > limits.max_inplane:
        raise NiftiError(f"NIfTI có lát {nx}×{ny} (> {limits.max_inplane})", 413, "too_large")
    if info.file_bytes > limits.max_bytes:
        raise NiftiError(f"NIfTI khai báo {info.file_bytes / 1024 ** 2:.0f} MiB vượt giới hạn", 413, "too_large")


def _copy_capped(src: BinaryIO, dst: BinaryIO, cap: int) -> int:
    n = 0
    while True:
        block = src.read(1 << 20)
        if not block:
            return n
        n += len(block)
        if n > cap:
            raise NiftiError("NIfTI giải nén vượt kích thước khai báo trong header (nghi gzip bomb)", 413, "too_large")
        dst.write(block)


def decompress_nifti_capped(src: BinaryIO, out_path: str | Path, limits: NiftiLimits,
                            gzipped: bool) -> NiftiHeaderInfo:
    """Đọc header (sau giải nén) → kiểm giới hạn → ghi `.nii` thô ra `out_path` với trần = kích thước khai báo."""
    stream: BinaryIO = gzip.GzipFile(fileobj=src, mode="rb") if gzipped else src  # type: ignore[assignment]
    try:
        head = stream.read(NIFTI1_HEADER_SIZE)
        info = parse_nifti1_header(head)
        if info.vox_offset == 0:
            raise NiftiError("NIfTI tách đôi .hdr/.img không hỗ trợ", 422, "invalid_nifti")
        check_limits(info, limits)
        with open(out_path, "wb") as dst:
            dst.write(head)
            n = _copy_capped(stream, dst, info.file_bytes - len(head))
        if n + len(head) < info.file_bytes:
            raise NiftiError("NIfTI bị cắt cụt (ít dữ liệu hơn header khai báo)", 422, "invalid_nifti")
        return info
    except (OSError, EOFError, gzip.BadGzipFile) as exc:
        raise NiftiError("tệp gzip / NIfTI hỏng", 422, "invalid_nifti") from exc
    finally:
        if gzipped:
            stream.close()


def read_nifti_file(path: str | Path, workdir: str | Path, limits: NiftiLimits) -> sitk.Image:
    """Đọc một `.nii` / `.nii.gz` trên đĩa có kiểm header trước khi giải nén."""
    path, workdir = Path(path), Path(workdir)
    with open(path, "rb") as f:
        gz = f.read(2) == b"\x1f\x8b"
        f.seek(0)
        raw = workdir / "checked.nii"
        decompress_nifti_capped(f, raw, limits, gzipped=gz)
    try:
        return sitk.ReadImage(str(raw))
    except RuntimeError as exc:
        raise NiftiError("SimpleITK không đọc được NIfTI", 422, "invalid_nifti") from exc
    finally:
        raw.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Hình học
# ---------------------------------------------------------------------------
def geometry_mismatch(img: sitk.Image, ref: sitk.Image) -> str | None:
    """Lý do lệch hình học (None = khớp): `shape` tuyệt đối, spacing/origin ≤ 1e-3 mm, direction ≤ 1e-5."""
    if tuple(img.GetSize()) != tuple(ref.GetSize()):
        return f"shape {tuple(reversed(img.GetSize()))} ≠ CT {tuple(reversed(ref.GetSize()))}"
    if np.abs(np.subtract(img.GetSpacing(), ref.GetSpacing())).max() > GEOM_TOL_MM:
        return "spacing lệch CT > 1e-3 mm"
    if np.abs(np.subtract(img.GetOrigin(), ref.GetOrigin())).max() > GEOM_TOL_MM:
        return "origin lệch CT > 1e-3 mm"
    if np.abs(np.subtract(img.GetDirection(), ref.GetDirection())).max() > DIRECTION_TOL:
        return "direction lệch CT > 1e-5"
    return None


def binary_mask_array(img: sitk.Image) -> np.ndarray:
    """Mảng `uint8 {0, 1}` từ ảnh mặt nạ: chấp nhận `{0, 1}` hoặc nhãn đơn `{0, N}`; nhiều nhãn khác 0 → lỗi."""
    if img.GetNumberOfComponentsPerPixel() != 1:
        raise NiftiError("mặt nạ phải là ảnh 1 kênh", 422, "invalid_mask")
    arr = sitk.GetArrayViewFromImage(img)
    if np.issubdtype(arr.dtype, np.floating):
        if not np.isfinite(arr).all() or (arr != np.rint(arr)).any():
            raise NiftiError("mặt nạ chứa giá trị không nguyên", 422, "invalid_mask")
    labels = np.unique(arr)
    nonzero = labels[labels != 0]
    if len(nonzero) > 1:
        raise NiftiError(f"mặt nạ có {len(nonzero)} nhãn khác 0 — hãy xuất từng segment thành một tệp riêng",
                         422, "multi_label_mask")
    return (np.asarray(arr) != 0).astype(np.uint8)
