"""caafseg.package — gói kết quả CT + SEG: round-trip trùng từng bit, hình học NIfTI (nibabel), không định danh, và
từ chối gói hỏng / độc hại theo 6 bước kiểm tra (SPECS §11.3 `package`, Phụ lục C; OPEN_ISSUES Y13–Y17)."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import stat
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from caafseg.edit import SegRecord, apply_patch, mask_to_slices, new_manual_record
from caafseg.io import read_dicom_dir
from caafseg.measure import measure
from caafseg.nifti import HEADER_DESCRIP, ct_image, mask_image, write_nifti
from caafseg.package import (PackageError, PackageSegment, is_package_zip, package_filename, read_external_mask,
                             read_package, write_package)
from conftest import sphere_volume, write_dicom_series

PHI = [b"BI_MAT", b"BENH_NHAN", b"PHI-123456", b"20200101", b"BENH VIEN", b"TESTCO", b"B30f"]


@pytest.fixture
def dicom_volume(tmp_path):
    hu, m = sphere_volume(shape=(24, 72, 80), centers=((12, 36, 40),), radii_mm=(5.0,), spacing_zyx=(1.25, 0.7, 0.7))
    vol = read_dicom_dir(write_dicom_series(tmp_path / "dcm", hu, spacing_zyx=(1.25, 0.7, 0.7)))
    return vol, (np.asarray(vol.hu) >= -300).astype(np.uint8)


def _segments(vol, m):
    sp = vol.spacing_zyx
    ai = SegRecord(sid="s001", origin="ai", model="caafseg-x@1.0.0", click_zyx=[12, 36, 40], z_range=[8, 16],
                   measurements={**measure(m, vol.hu, sp), "mean_prob": 0.93}, flags=["touches_patch_border"])
    zs = sorted(mask_to_slices(m))
    edited, em, raw = apply_patch(ai, m, None, 1, {zs[0]: None}, vol.hu, sp, note="tổn thương thùy trên phải")
    manual, mm = new_manual_record("s003", {zs[len(zs) // 2]: mask_to_slices(m)[zs[len(zs) // 2]]}, m.shape,
                                   vol.hu, sp, note=None)
    ai2 = SegRecord(sid="s002", origin="ai", model="caafseg-x@1.0.0", click_zyx=[12, 36, 40], z_range=[8, 16],
                    measurements={**measure(m, vol.hu, sp), "mean_prob": 0.91})
    return [PackageSegment(edited, em, raw), PackageSegment(ai2, m.copy()), PackageSegment(manual, mm)]


def _write(tmp_path, vol, segs, **kw) -> Path:
    return write_package(tmp_path / "pkg.zip", vol.hu, vol.spacing_zyx, vol.origin_xyz, vol.direction, segs,
                         app_version="0.1.0", source_format="dicom", **kw)


@pytest.fixture
def package(tmp_path, dicom_volume):
    vol, m = dicom_volume
    segs = _segments(vol, m)
    return _write(tmp_path, vol, segs), vol, segs


# ---------------------------------------------------------------------------
# Ghi + round-trip
# ---------------------------------------------------------------------------
def test_layout_and_compression(package):
    path, _, _ = package
    assert is_package_zip(path)
    with zipfile.ZipFile(path) as zf:
        infos = {i.filename: i for i in zf.infolist()}
        sums = zf.read("SHA256SUMS").decode()
        names = set(infos)
        assert names == {"package.json", "SHA256SUMS", "ct.nii.gz", "segmentations/s001.nii.gz",
                         "segmentations/s001_ai_raw.nii.gz", "segmentations/s002.nii.gz", "segmentations/s003.nii.gz"}
        for n, i in infos.items():
            want = zipfile.ZIP_STORED if n.endswith(".nii.gz") else zipfile.ZIP_DEFLATED
            assert i.compress_type == want, n
        for line in sums.splitlines():
            digest, name = line.split("  ")
            assert hashlib.sha256(zf.read(name)).hexdigest() == digest
        assert sorted(line.split("  ")[1] for line in sums.splitlines()) == sorted(names - {"SHA256SUMS"})
        manifest = json.loads(zf.read("package.json"))
    assert manifest["package_schema_version"] == 1 and "không dùng cho chẩn đoán" in manifest["disclaimer"]
    assert manifest["segmentations"][1]["ai_raw_file"] is None
    assert package_filename("0123456789abcdef", None).startswith("caafseg_study_01234567_")


def test_roundtrip_bit_identical(tmp_path, package):
    path, vol, segs = package
    imp = read_package(path, tmp_path)
    assert imp.warnings == []
    assert np.array_equal(imp.volume.hu, vol.hu) and imp.volume.hu.dtype == np.int16
    assert np.allclose(imp.volume.spacing_zyx, vol.spacing_zyx, atol=1e-6)
    assert np.allclose(imp.volume.origin_xyz, vol.origin_xyz, atol=1e-4)
    assert np.allclose(imp.volume.direction, vol.direction, atol=1e-7)
    assert [s.record.sid for s in imp.segments] == ["s001", "s002", "s003"]
    for src, got in zip(segs, imp.segments):
        a, b = src.record, got.record
        assert np.array_equal(got.mask, src.mask)
        assert (got.ai_raw is None) == (src.ai_raw is None)
        if src.ai_raw is not None:
            assert np.array_equal(got.ai_raw, src.ai_raw)
        for k in ("origin", "source", "model", "click_zyx", "z_range", "revision", "created_at", "edited_at", "note",
                  "flags", "ai_vs_edited", "has_ai_raw"):
            assert getattr(b, k) == getattr(a, k), k
        assert set(b.measurements) == set(a.measurements)
        for k, v in a.measurements.items():
            assert b.measurements[k] == pytest.approx(v, rel=1e-6, nan_ok=True), k
        assert b.provenance_verified is False and a.provenance_verified is True
    assert imp.segments[0].record.note == "tổn thương thùy trên phải"
    assert imp.segments[2].record.model is None


def test_nifti_geometry_with_nibabel(tmp_path, package):
    nib = pytest.importorskip("nibabel")
    path, vol, _ = package
    with zipfile.ZipFile(path) as zf:
        zf.extractall(tmp_path / "x")
    ct = nib.load(tmp_path / "x" / "ct.nii.gz")
    for name in ("s001", "s001_ai_raw", "s002", "s003"):
        mk = nib.load(tmp_path / "x" / "segmentations" / f"{name}.nii.gz")
        assert np.array_equal(mk.affine, ct.affine) and mk.shape == ct.shape
        assert mk.get_data_dtype() == np.uint8
    hdr = ct.header
    assert np.allclose(hdr.get_qform(), hdr.get_sform(), atol=1e-4)
    assert int(hdr["qform_code"]) > 0 and int(hdr["sform_code"]) > 0
    # voxel mốc: nibabel (RAS) ↔ SimpleITK (LPS)
    img = sitk.ReadImage(str(tmp_path / "x" / "ct.nii.gz"))
    for ijk in [(0, 0, 0), (79, 71, 23), (40, 36, 12)]:
        ras = ct.affine @ np.array([*ijk, 1.0])
        lps = img.TransformIndexToPhysicalPoint(ijk)
        assert np.allclose(ras[:3], [-lps[0], -lps[1], lps[2]], atol=1e-4)
        assert np.allclose(lps, vol.index_to_world((ijk[2], ijk[1], ijk[0])), atol=1e-3)
    # dữ liệu nibabel (i, j, k) = (X, Y, Z) của mảng (Z, Y, X)
    assert np.array_equal(np.asarray(ct.dataobj).transpose(2, 1, 0), vol.hu)


def test_no_identifying_strings(tmp_path, package):
    nib = pytest.importorskip("nibabel")
    path, _, _ = package
    with zipfile.ZipFile(path) as zf:
        blobs = {n: zf.read(n) for n in zf.namelist()}
    for name, data in blobs.items():
        raw = gzip.decompress(data) if name.endswith(".gz") else data
        for s in PHI:
            assert s not in raw, (name, s)
        if name.endswith(".nii.gz"):
            assert raw[148:228].rstrip(b"\x00") == HEADER_DESCRIP.encode()       # descrip
            assert raw[228:252].strip(b"\x00") == b""                            # aux_file
            assert raw[328:344].strip(b"\x00") == b""                            # intent_name
            assert raw[348:352] in (b"\x00\x00\x00\x00", b"")                     # không extension
    manifest = json.loads(blobs["package.json"])
    text = json.dumps(manifest)
    for key in ("PatientID", "PatientName", "StudyDate", "InstitutionName", "StudyInstanceUID", "Manufacturer"):
        assert key not in text


# ---------------------------------------------------------------------------
# Từ chối
# ---------------------------------------------------------------------------
def _rezip(src: Path, dst: Path, edit=None, add=None, drop=(), resum=True, infos_override=None) -> Path:
    """Chép gói với các mục bị sửa (`edit: name → bytes`), thêm (`add`), bỏ (`drop`); `resum` tính lại SHA256SUMS."""
    with zipfile.ZipFile(src) as zf:
        data = {n: zf.read(n) for n in zf.namelist() if n not in drop}
    data.update(edit or {})
    data.update(add or {})
    if resum:
        data["SHA256SUMS"] = "".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n"
                                     for k, v in sorted(data.items()) if k != "SHA256SUMS").encode()
    with zipfile.ZipFile(dst, "w") as zf:
        for n, v in data.items():
            zf.writestr(n, v, compress_type=zipfile.ZIP_STORED if n.endswith(".gz") else zipfile.ZIP_DEFLATED)
        for info, v in (infos_override or []):
            zf.writestr(info, v)
    return dst


def _reject(tmp_path, path, status, code):
    with pytest.raises(PackageError) as ei:
        read_package(path, tmp_path)
    assert (ei.value.status, ei.value.code) == (status, code), str(ei.value)
    return ei.value


def _manifest(path):
    with zipfile.ZipFile(path) as zf:
        return json.loads(zf.read("package.json"))


def _mask_bytes(tmp_path, arr, spacing, origin, direction) -> bytes:
    p = tmp_path / "m.nii.gz"
    img = sitk.GetImageFromArray(np.ascontiguousarray(arr))
    img.SetSpacing(tuple(float(v) for v in spacing))
    img.SetOrigin(tuple(float(v) for v in origin))
    img.SetDirection(tuple(float(v) for v in direction))
    write_nifti(img, p)
    return p.read_bytes()


def test_reject_one_byte_changed(tmp_path, package):
    path, _, _ = package
    with zipfile.ZipFile(path) as zf:
        ct = bytearray(zf.read("ct.nii.gz"))
    ct[len(ct) // 2] ^= 0xFF
    _reject(tmp_path, _rezip(path, tmp_path / "b.zip", edit={"ct.nii.gz": bytes(ct)}, resum=False), 422,
            "checksum_mismatch")
    m = _manifest(path)
    m["segmentations"][0]["note"] = "sửa"
    _reject(tmp_path, _rezip(path, tmp_path / "c.zip", edit={"package.json": json.dumps(m).encode()}, resum=False),
            422, "checksum_mismatch")


@pytest.mark.parametrize("what", ["shape", "spacing", "origin", "direction"])
def test_reject_mask_geometry(tmp_path, package, what):
    path, vol, segs = package
    sz, sy, sx = vol.spacing_zyx
    spacing, origin, direction = [sx, sy, sz], list(vol.origin_xyz), list(vol.direction)
    arr = segs[1].mask
    if what == "shape":
        arr = arr[:, :, :-1]
    elif what == "spacing":
        spacing[0] += 0.01
    elif what == "origin":
        origin[2] += 0.5
    else:
        a = np.radians(1.0)
        direction = [np.cos(a), -np.sin(a), 0, np.sin(a), np.cos(a), 0, 0, 0, 1]
    b = _mask_bytes(tmp_path, arr, spacing, origin, direction)
    e = _reject(tmp_path, _rezip(path, tmp_path / "g.zip", edit={"segmentations/s002.nii.gz": b}), 422,
                "geometry_mismatch")
    assert what in str(e)


def test_mask_labels(tmp_path, package):
    path, vol, segs = package
    sz, sy, sx = vol.spacing_zyx
    geo = ([sx, sy, sz], vol.origin_xyz, vol.direction)
    single = segs[1].mask.astype(np.uint8) * 7
    imp = read_package(_rezip(path, tmp_path / "s.zip",
                              edit={"segmentations/s002.nii.gz": _mask_bytes(tmp_path, single, *geo)}), tmp_path)
    assert np.array_equal(imp.segments[1].mask, segs[1].mask)          # nhãn đơn {0, N} → {0, 1}
    multi = single.copy()
    z = int(np.flatnonzero(multi.any(axis=(1, 2)))[0])
    multi[z][multi[z] > 0] = 3
    _reject(tmp_path, _rezip(path, tmp_path / "m.zip",
                             edit={"segmentations/s002.nii.gz": _mask_bytes(tmp_path, multi, *geo)}), 422,
            "multi_label_mask")


def test_reject_schema(tmp_path, package):
    path, _, _ = package
    m = _manifest(path)
    m["package_schema_version"] = 2
    _reject(tmp_path, _rezip(path, tmp_path / "v.zip", edit={"package.json": json.dumps(m).encode()}), 422,
            "unsupported_schema_version")
    m = _manifest(path)
    m["PatientID"] = "x"
    _reject(tmp_path, _rezip(path, tmp_path / "k.zip", edit={"package.json": json.dumps(m).encode()}), 422,
            "invalid_manifest")
    m = _manifest(path)
    m["segmentations"][2]["model"] = "caafseg-x@1.0.0"                     # manual có model
    _reject(tmp_path, _rezip(path, tmp_path / "mm.zip", edit={"package.json": json.dumps(m).encode()}), 422,
            "invalid_manifest")
    m = _manifest(path)
    m["segmentations"] = m["segmentations"][:2]                            # s003 thừa trong zip
    _reject(tmp_path, _rezip(path, tmp_path / "x.zip", edit={"package.json": json.dumps(m).encode()}), 422,
            "invalid_manifest")
    big = json.dumps({**_manifest(path), "pad": np.random.default_rng(0).bytes(600_000).hex()}).encode()
    _reject(tmp_path, _rezip(path, tmp_path / "big.zip", edit={"package.json": big}), 422, "invalid_manifest")
    _reject(tmp_path, _rezip(path, tmp_path / "nj.zip", edit={"package.json": b"\xff{"}), 422, "invalid_manifest")


@pytest.mark.parametrize("name,code", [
    ("notes.txt", "unexpected_entry"), ("segmentations/s001.nii", "unexpected_entry"),
    ("segmentations/a b.nii.gz", "unexpected_entry"), ("../ct.nii.gz", "unsafe_path"),
    ("/etc/ct.nii.gz", "unsafe_path"), ("segmentations/../../x.nii.gz", "unsafe_path"),
    ("C:/x/ct.nii.gz", "unsafe_path"), ("..\\ct.nii.gz", "unsafe_path")])
def test_reject_entries(tmp_path, package, name, code):
    path, _, _ = package
    info = zipfile.ZipInfo(name)
    _reject(tmp_path, _rezip(path, tmp_path / "e.zip", resum=False, infos_override=[(info, b"x")]), 400, code)


def test_reject_symlink_and_missing(tmp_path, package):
    path, _, _ = package
    info = zipfile.ZipInfo("segmentations/s009.nii.gz")
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    _reject(tmp_path, _rezip(path, tmp_path / "l.zip", resum=False, infos_override=[(info, b"/etc/passwd")]), 400,
            "unsafe_path")
    _reject(tmp_path, _rezip(path, tmp_path / "d.zip", drop=("ct.nii.gz",)), 422, "missing_entry")
    (tmp_path / "nz.zip").write_bytes(b"not a zip")
    _reject(tmp_path, tmp_path / "nz.zip", 400, "invalid_zip")


def test_reject_zip_bomb(tmp_path, package):
    path, _, _ = package
    with zipfile.ZipFile(path) as zf:
        data = {n: zf.read(n) for n in zf.namelist()}
    with zipfile.ZipFile(tmp_path / "bomb.zip", "w") as zf:
        for n, v in data.items():
            if n == "ct.nii.gz":
                v = v + b"\x00" * (30 * 1024 ** 2)                   # nén DEFLATE ~ 1000× → nghi zip bomb
                zf.writestr(n, v, compress_type=zipfile.ZIP_DEFLATED)
            else:
                zf.writestr(n, v)
    _reject(tmp_path, tmp_path / "bomb.zip", 413, "zip_bomb")


def _nifti_header(dims, datatype=2, bitpix=8) -> bytes:
    h = bytearray(352)
    struct.pack_into("<i", h, 0, 348)
    struct.pack_into("<8h", h, 40, 3, *dims, 1, 1, 1, 1)
    struct.pack_into("<hh", h, 70, datatype, bitpix)
    struct.pack_into("<8f", h, 76, 1, 1, 1, 1, 1, 1, 1, 1)
    struct.pack_into("<f", h, 108, 352.0)
    h[344:348] = b"n+1\x00"
    return bytes(h)


def test_reject_nested_gzip_bomb(tmp_path, package):
    path, _, _ = package
    # header khai 2000 lát → từ chối trước khi giải nén dữ liệu
    huge = gzip.compress(_nifti_header((64, 64, 2000)))
    _reject(tmp_path, _rezip(path, tmp_path / "h.zip", edit={"segmentations/s002.nii.gz": huge}), 413, "too_large")
    # header khai 8×8×8 nhưng luồng gzip chứa 20 MiB → cắt ở trần khai báo
    liar = gzip.compress(_nifti_header((8, 8, 8)) + b"\x00" * (20 * 1024 ** 2))
    _reject(tmp_path, _rezip(path, tmp_path / "g.zip", edit={"segmentations/s002.nii.gz": liar}), 413, "too_large")
    # NIfTI-2 / không phải NIfTI
    _reject(tmp_path, _rezip(path, tmp_path / "n.zip", edit={"segmentations/s002.nii.gz": gzip.compress(b"x" * 400)}),
            422, "invalid_nifti")


def test_measurement_mismatch_warns_and_recomputes(tmp_path, package):
    path, _, segs = package
    m = _manifest(path)
    m["segmentations"][1]["measurements"]["volume_mm3"] *= 1.01
    imp = read_package(_rezip(path, tmp_path / "t.zip", edit={"package.json": json.dumps(m).encode()}), tmp_path)
    assert imp.warnings == ["measurement_mismatch:s002"]
    rec = imp.segments[1].record
    assert "measurement_mismatch" in rec.flags
    assert rec.measurements["volume_mm3"] == pytest.approx(segs[1].record.measurements["volume_mm3"])
    m = _manifest(path)
    m["segmentations"][2]["measure_version"] = 99
    imp = read_package(_rezip(path, tmp_path / "u.zip", edit={"package.json": json.dumps(m).encode()}), tmp_path)
    assert imp.warnings == ["measurement_mismatch:s003"]
    # ai_vs_edited khai báo sai → luôn tính lại từ _ai_raw
    m = _manifest(path)
    m["segmentations"][0]["ai_vs_edited"] = {"dice_3d": 1.0, "volume_change_pct": 0.0}
    imp = read_package(_rezip(path, tmp_path / "w.zip", edit={"package.json": json.dumps(m).encode()}), tmp_path)
    assert imp.segments[0].record.ai_vs_edited == segs[0].record.ai_vs_edited


def test_include_ai_raw_false(tmp_path, dicom_volume):
    vol, m = dicom_volume
    path = _write(tmp_path, vol, _segments(vol, m), include_ai_raw=False)
    with zipfile.ZipFile(path) as zf:
        assert "segmentations/s001_ai_raw.nii.gz" not in zf.namelist()
    imp = read_package(path, tmp_path)
    s = imp.segments[0]
    assert s.record.origin == "ai_edited" and s.ai_raw is None and not s.record.has_ai_raw
    assert s.record.ai_vs_edited is not None                                # giữ giá trị khai báo


# ---------------------------------------------------------------------------
# Mặt nạ NIfTI rời (segmentations/import)
# ---------------------------------------------------------------------------
def test_external_mask_any_orientation(tmp_path, dicom_volume):
    vol, m = dicom_volume
    ct = ct_image(vol.hu, vol.spacing_zyx, vol.origin_xyz, vol.direction)
    img = mask_image(m, ct)
    write_nifti(img, tmp_path / "a.nii.gz")
    assert np.array_equal(read_external_mask(tmp_path / "a.nii.gz", vol, tmp_path), m)
    # phần mềm ngoài lưu theo hướng khác (vd. RAS / lật trục) — tọa độ thế giới như nhau → vẫn khớp
    flipped = sitk.DICOMOrient(img, "RAI")
    sitk.WriteImage(flipped, str(tmp_path / "b.nii"))
    assert np.array_equal(read_external_mask(tmp_path / "b.nii", vol, tmp_path), m)
    # sai origin / rỗng → từ chối
    bad = mask_image(m, ct)
    bad.SetOrigin(tuple(np.add(vol.origin_xyz, (0, 0, 2.0))))
    write_nifti(bad, tmp_path / "c.nii.gz")
    with pytest.raises(PackageError) as ei:
        read_external_mask(tmp_path / "c.nii.gz", vol, tmp_path)
    assert ei.value.code == "geometry_mismatch"
    write_nifti(mask_image(np.zeros_like(m), ct), tmp_path / "d.nii.gz")
    with pytest.raises(PackageError):
        read_external_mask(tmp_path / "d.nii.gz", vol, tmp_path)
