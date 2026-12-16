"""Đọc ảnh CT → `Volume` ở hướng trục chuẩn của dữ liệu huấn luyện (SPECS §11.3 `io`, OPEN_ISSUES Y4, Y8, Y14, Y15).

Định dạng: thư mục DICOM, DICOM series trong `.zip`, NIfTI (`.nii`, `.nii.gz`), MetaImage (`.mhd` + `.raw`, `.mha`).

Hướng chuẩn = hướng của dữ liệu huấn luyện: LUNA16 `.mhd` hướng đơn vị / LIDC DICOM `IOP = [1,0,0,0,1,0]` đọc theo z tăng
dần, tức trục mảng `(Z, Y, X)` chạy theo `(S, P, L)` trong hệ LPS (direction = ma trận đơn vị). Ép hướng chỉ là
**hoán vị / lật trục** (`SimpleITK.DICOMOrient(img, "LPS")`), cập nhật `direction` + `origin` nên tọa độ thế giới (mm)
của mọi voxel không đổi (ca nằm sấp `P1-BUG2` cũng được lật về hướng chuẩn). Từ chối: ảnh xiên > 5°, lát không theo
trục S–I (không phải ảnh trục), không phải CT (DICOM `Modality ≠ CT`, hoặc không có vùng khí), không phải khối 3D đều lát.

`Volume.hu` giữ **HU gốc** (đã áp rescale slope/intercept, làm tròn về `int16`, chưa floor, chưa cửa sổ). `Volume.meta`
chỉ chứa thông tin kỹ thuật không định danh (định dạng, hãng máy, kernel, độ dày lát, hướng gốc) — không tên tệp gốc,
không PatientID / StudyInstanceUID / ngày chụp hay tag định danh nào (Y14).
"""
from __future__ import annotations

import math
import os
import shutil
import stat
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import SimpleITK as sitk

CANONICAL_ORIENTATION = "LPS"        # trục mảng X→L, Y→P, Z→S (direction đơn vị)
MAX_OBLIQUE_DEG = 5.0
MIN_SLICES = 3
SLICE_GAP_RTOL = 0.01                # khoảng cách lát lệch trung vị > 1% (+ 0,01 mm) → không đều lát
AIR_HU_MAX_P1 = -500.0               # phân vị 1% của CT luôn là khí (< -500 HU)
# Giới hạn zip (chống zip bomb / zip-slip; API có thể đặt chặt hơn, SPECS §12.2)
ZIP_MAX_ENTRIES = 5000
ZIP_MAX_TOTAL_BYTES = 3 * 1024 ** 3
ZIP_MAX_RATIO = 200.0
DICOM_SUFFIXES = {".dcm", ".ima", ""}
NIFTI_SUFFIXES = (".nii", ".nii.gz")
MHD_SUFFIXES = (".mhd", ".mha")


class VolumeError(ValueError):
    """Ảnh không hợp lệ cho mô hình; thông điệp không chứa PHI (không tên tệp, không tag định danh)."""


class ZipLimitError(VolumeError):
    """Zip vượt giới hạn số mục / dung lượng giải nén / tỷ lệ nén (nghi zip bomb) — API trả `413`."""


class UnsupportedFormatError(VolumeError):
    """Định dạng tệp không hỗ trợ — API trả `415`."""


@dataclass
class Volume:
    hu: np.ndarray                                   # int16 (Z, Y, X), hướng chuẩn LPS
    spacing_zyx: tuple[float, float, float]
    origin_xyz: tuple[float, float, float]           # tọa độ thế giới (LPS, mm) của voxel (0, 0, 0)
    direction: tuple[float, ...]                     # 9 cosin hướng (theo cột x, y, z của ITK) sau khi ép hướng
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(int(s) for s in self.hu.shape)  # type: ignore[return-value]

    def to_sitk(self, array: np.ndarray | None = None) -> sitk.Image:
        """Ảnh SimpleITK cùng hình học (mảng mặc định = `hu`); dựng mới từ mảng, không chép metadata nào."""
        arr = self.hu if array is None else np.asarray(array)
        if arr.shape != self.hu.shape:
            raise ValueError(f"mảng {arr.shape} khác kích thước khối {self.hu.shape}")
        img = sitk.GetImageFromArray(np.ascontiguousarray(arr))
        sz, sy, sx = self.spacing_zyx
        img.SetSpacing((float(sx), float(sy), float(sz)))
        img.SetOrigin(tuple(float(v) for v in self.origin_xyz))
        img.SetDirection(tuple(float(v) for v in self.direction))
        return img

    def index_to_world(self, zyx) -> tuple[float, float, float]:
        z, y, x = (float(v) for v in zyx)
        return tuple(self.to_sitk_geometry().TransformContinuousIndexToPhysicalPoint((x, y, z)))  # type: ignore[return-value]

    def to_sitk_geometry(self) -> sitk.Image:
        img = sitk.Image(1, 1, 1, sitk.sitkUInt8)
        sz, sy, sx = self.spacing_zyx
        img.SetSpacing((float(sx), float(sy), float(sz)))
        img.SetOrigin(tuple(float(v) for v in self.origin_xyz))
        img.SetDirection(tuple(float(v) for v in self.direction))
        return img


# ---------------------------------------------------------------------------
# Hướng trục
# ---------------------------------------------------------------------------
def axis_obliquity_deg(direction) -> list[float]:
    """Góc lệch (độ) của từng trục ảnh so với trục tọa độ gần nhất."""
    d = np.asarray(direction, dtype=np.float64).reshape(3, 3)
    out = []
    for k in range(3):
        col = d[:, k] / max(np.linalg.norm(d[:, k]), 1e-12)
        out.append(float(np.degrees(np.arccos(np.clip(np.abs(col).max(), -1.0, 1.0)))))
    return out


def check_orientation(direction) -> None:
    d = np.asarray(direction, dtype=np.float64).reshape(3, 3)
    ang = axis_obliquity_deg(d)
    if max(ang) > MAX_OBLIQUE_DEG:
        raise VolumeError(f"ảnh xiên {max(ang):.1f}° > {MAX_OBLIQUE_DEG}° so với trục tọa độ — không hỗ trợ")
    dominant = [int(np.abs(d[:, k]).argmax()) for k in range(3)]
    if sorted(dominant) != [0, 1, 2]:
        raise VolumeError("ma trận hướng suy biến (hai trục ảnh cùng hướng)")
    if dominant[2] != 2:
        raise VolumeError("lát cắt không theo trục S–I (không phải ảnh trục / axial) — không hỗ trợ")


def orientation_code(direction) -> str:
    return sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(tuple(float(v) for v in direction))


def canonicalize(img: sitk.Image) -> tuple[sitk.Image, str]:
    """Kiểm tra hướng rồi hoán vị / lật về `LPS` (tọa độ thế giới không đổi); trả `(ảnh, mã hướng gốc)`."""
    if img.GetDimension() != 3:
        raise VolumeError(f"cần ảnh 3D, nhận {img.GetDimension()}D")
    if img.GetNumberOfComponentsPerPixel() != 1:
        raise VolumeError("cần ảnh xám 1 kênh")
    check_orientation(img.GetDirection())
    code = orientation_code(img.GetDirection())
    out = img if code == CANONICAL_ORIENTATION else sitk.DICOMOrient(img, CANONICAL_ORIENTATION)
    return out, code


def _to_int16_hu(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if np.issubdtype(a.dtype, np.floating):
        a = np.rint(a)
    return np.clip(a, -32768, 32767).astype(np.int16)


def volume_from_sitk(img: sitk.Image, fmt: str, meta: dict[str, Any] | None = None) -> Volume:
    """Ép hướng, đổi HU về `int16`, kiểm tra tối thiểu (≥ 3 lát, giống CT) → `Volume`."""
    out, code = canonicalize(img)
    hu = _to_int16_hu(sitk.GetArrayFromImage(out))
    if hu.shape[0] < MIN_SLICES:
        raise VolumeError(f"chỉ có {hu.shape[0]} lát (< {MIN_SLICES}) — cần khối 3D")
    sample = hu[:: max(1, hu.shape[0] // 16), ::4, ::4]
    if float(np.percentile(sample, 1)) > AIR_HU_MAX_P1:
        raise VolumeError("ảnh không giống CT theo HU (không có vùng khí < -500 HU)")
    sx, sy, sz = (float(v) for v in out.GetSpacing())
    ox, oy, oz = (float(v) for v in out.GetOrigin())
    info = {"format": fmt, "original_orientation": code, "n_slices": int(hu.shape[0]), **(meta or {})}
    return Volume(hu=hu, spacing_zyx=(sz, sy, sx), origin_xyz=(ox, oy, oz),
                  direction=tuple(float(v) for v in out.GetDirection()), meta=info)


# ---------------------------------------------------------------------------
# DICOM
# ---------------------------------------------------------------------------
def _safe_str(v: Any, n: int = 64) -> str | None:
    if v is None:
        return None
    if isinstance(v, (list, tuple)) or v.__class__.__name__ == "MultiValue":
        v = "\\".join(str(x) for x in v)
    s = str(v).strip()
    return s[:n] if s else None


def _header(path: str):
    import pydicom

    return pydicom.dcmread(path, stop_before_pixels=True, force=True)


def find_dicom_series(root: str | Path) -> list[dict[str, Any]]:
    """Mọi series DICOM trong cây thư mục (GDCM sắp lát theo vị trí); mỗi phần tử `{files, modality}`."""
    found = []
    for dirpath, _, filenames in os.walk(root):
        if not filenames:
            continue
        for sid in sitk.ImageSeriesReader.GetGDCMSeriesIDs(dirpath) or ():
            files = list(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(dirpath, sid))
            if not files:
                continue
            try:
                modality = _safe_str(getattr(_header(files[0]), "Modality", None))
            except Exception:  # noqa: BLE001
                modality = None
            found.append({"files": files, "modality": modality})
    return found


def check_uniform_slices(files: list[str]) -> dict[str, Any]:
    """Vị trí lát dọc pháp tuyến phải tăng đều (không trùng, không hổng); trả thông tin kỹ thuật không định danh."""
    pos, iop, thick = [], None, None
    first = None
    for f in files:
        ds = _header(f)
        if first is None:
            first = ds
        if not hasattr(ds, "ImagePositionPatient") or not hasattr(ds, "ImageOrientationPatient"):
            raise VolumeError("DICOM thiếu ImagePositionPatient / ImageOrientationPatient")
        o = np.asarray([float(v) for v in ds.ImageOrientationPatient])
        if iop is None:
            iop = o
        elif not np.allclose(o, iop, atol=1e-4):
            raise VolumeError("các lát trong series có hướng khác nhau")
        normal = np.cross(iop[:3], iop[3:])
        pos.append(float(np.dot(normal, [float(v) for v in ds.ImagePositionPatient])))
    pos_arr = np.sort(np.asarray(pos))
    gaps = np.diff(pos_arr)
    if len(gaps) == 0 or (gaps <= 1e-3).any():
        raise VolumeError("series có lát trùng vị trí hoặc chỉ 1 lát")
    med = float(np.median(gaps))
    if np.abs(gaps - med).max() > SLICE_GAP_RTOL * med + 0.01:
        raise VolumeError("khoảng cách lát không đều (thiếu lát hoặc ghép nhiều khối) — không hỗ trợ")
    thick = getattr(first, "SliceThickness", None)
    return {
        "modality": _safe_str(getattr(first, "Modality", None)),
        "manufacturer": _safe_str(getattr(first, "Manufacturer", None)),
        "convolution_kernel": _safe_str(getattr(first, "ConvolutionKernel", None)),
        "slice_thickness_mm": float(thick) if thick not in (None, "") else None,
        "slice_spacing_mm": round(med, 4),
    }


def read_dicom_dir(root: str | Path) -> Volume:
    """Chọn series CT có nhiều lát nhất trong cây thư mục rồi đọc bằng `ImageSeriesReader` (áp rescale → HU)."""
    series = find_dicom_series(root)
    if not series:
        raise VolumeError("không tìm thấy DICOM series nào")
    ct = [s for s in series if (s["modality"] or "").upper() == "CT"]
    if not ct:
        raise VolumeError("không có series DICOM nào có Modality = CT")
    best = max(ct, key=lambda s: len(s["files"]))
    info = check_uniform_slices(best["files"])
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(best["files"])
    img = reader.Execute()
    info["n_series_found"] = len(series)
    return volume_from_sitk(img, "dicom", info)


def _is_unsafe_member(info: zipfile.ZipInfo) -> bool:
    name = info.filename.replace("\\", "/")
    parts = PurePosixPath(name).parts
    if name.startswith("/") or (len(name) > 1 and name[1] == ":") or ".." in parts:
        return True
    mode = (info.external_attr >> 16) & 0o170000
    return mode == stat.S_IFLNK


def safe_extract_zip(zip_path: str | Path, dest: str | Path, max_entries: int = ZIP_MAX_ENTRIES,
                     max_total_bytes: int = ZIP_MAX_TOTAL_BYTES, max_ratio: float = ZIP_MAX_RATIO) -> int:
    """Giải nén có kiểm tra: không đường dẫn tuyệt đối / `..` / symlink, giới hạn số mục, tổng dung lượng và tỷ lệ nén;
    mỗi mục được chép có trần = kích thước khai báo. Trả số tệp đã giải nén."""
    dest = Path(dest)
    with zipfile.ZipFile(zip_path) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        if len(infos) > max_entries:
            raise ZipLimitError(f"zip có {len(infos)} mục (> {max_entries})")
        total = sum(i.file_size for i in infos)
        if total > max_total_bytes:
            raise ZipLimitError(f"zip giải nén {total / 1024 ** 3:.2f} GiB vượt giới hạn {max_total_bytes / 1024 ** 3:.2f} GiB")
        packed = sum(i.compress_size for i in infos)
        if packed and total / packed > max_ratio:
            raise ZipLimitError(f"tỷ lệ nén zip {total / packed:.0f}× vượt giới hạn {max_ratio:.0f}× (nghi zip bomb)")
        for k, info in enumerate(infos):
            if _is_unsafe_member(info):
                raise VolumeError("zip chứa đường dẫn không an toàn (tuyệt đối, '..' hoặc symlink)")
            # Tên tệp / thư mục gốc có thể chứa PHI → bỏ hết, đặt lại tên theo chỉ số trong một thư mục phẳng
            # (GDCM vẫn tách series theo SeriesInstanceUID trong header)
            target = dest / f"f{k:06d}.dcm"
            target.parent.mkdir(parents=True, exist_ok=True)
            written = 0
            with zf.open(info) as src, open(target, "wb") as out:
                while True:
                    block = src.read(1 << 20)
                    if not block:
                        break
                    written += len(block)
                    if written > info.file_size:
                        raise ZipLimitError("mục zip giải nén vượt kích thước khai báo")
                    out.write(block)
    return len(infos)


def read_dicom_zip(path: str | Path, workdir: str | Path | None = None) -> Volume:
    tmp = Path(tempfile.mkdtemp(prefix="caafseg_zip_", dir=workdir))
    try:
        safe_extract_zip(path, tmp)
        vol = read_dicom_dir(tmp)
        vol.meta["format"] = "dicom_zip"
        return vol
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# NIfTI / MetaImage & điểm vào chung
# ---------------------------------------------------------------------------
def read_image_file(path: str | Path, fmt: str) -> Volume:
    img = sitk.ReadImage(str(path))
    return volume_from_sitk(img, fmt, {"modality": None})


def detect_format(path: str | Path) -> str:
    p = Path(path)
    name = p.name.lower()
    if p.is_dir():
        return "dicom"
    if name.endswith(".zip"):
        return "dicom_zip"
    if name.endswith(NIFTI_SUFFIXES):
        return "nifti"
    if name.endswith(MHD_SUFFIXES):
        return "mhd"
    raise UnsupportedFormatError("định dạng không hỗ trợ (cần thư mục DICOM, .zip DICOM, .nii/.nii.gz, .mhd/.mha)")


def read_volume(path: str | Path, workdir: str | Path | None = None) -> Volume:
    """Điểm vào chung: tự nhận định dạng theo đuôi tệp / thư mục."""
    fmt = detect_format(path)
    if fmt == "dicom":
        return read_dicom_dir(path)
    if fmt == "dicom_zip":
        return read_dicom_zip(path, workdir)
    return read_image_file(path, fmt)


def write_image(img: sitk.Image, path: str | Path) -> Path:
    """Ghi ảnh bằng SimpleITK. NIfTI luôn đi qua hàm ghi NIfTI duy nhất `caafseg.nifti.write_nifti` (Y14, Y15);
    MHD / MHA ghi thẳng (chỉ dùng cho test & công cụ nội bộ)."""
    path = Path(path)
    if path.name.lower().endswith(NIFTI_SUFFIXES):
        from caafseg.nifti import write_nifti

        return write_nifti(img, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(path), useCompression=path.name.lower().endswith(".gz"))
    return path


def world_distance_mm(a_zyx, b_zyx, spacing_zyx) -> float:
    return float(math.sqrt(sum(((float(a) - float(b)) * float(s)) ** 2 for a, b, s in zip(a_zyx, b_zyx, spacing_zyx))))
