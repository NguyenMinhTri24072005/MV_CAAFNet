"""Tiền xử lý thể tích 3D cho Detector `SCPM-Net` — SPECS §15.1 (v3.12), OPEN_ISSUES `Z2`, `Z3`, `Z4`, `Z8`.

Mỗi scan → `<out-dir>/<scan_id>.npz` (nén, `preproc_version = 2`) gồm `vol_hu` (**`int16` HU nguyên bản** `1 HU`, sau
`floor_hu(-1000)`, lưới `1 mm³`, đã cắt hộp bao 2 lá phổi + lề 20 mm, không zero-out mô mềm, không cắt trần `+400 HU`),
`hu_mean`, `hu_std` (`float32`, thống kê toàn khối phổi cho `norm_mode = zscore`), `lung_crop_fallback` và hình học
`orig_shape_zyx`, `orig_spacing_zyx`, `resampled_shape_zyx`, `crop_zyx` (`[z0, z1, y0, y1, x0, x1]`), `origin_xyz`,
`direction`, `spacing_1mm` để khứ hồi tọa độ (`src.detect.coords_3d`). `scan_id` = `series_uid` (LUNA16 / LIDC) hoặc
`PatientID` (NSCLC, 1 CT/BN). Ba thư mục `data/detect_3d/{luna16,lidc,nsclc}/` **độc lập hoàn toàn** (mỗi thư mục tự chứa
mọi `.npz` của nó — không tham chiếu chéo).

- `luna16` (888 scan): `.mhd` đọc bằng SimpleITK (`<raw>/<mhd_rel_path>` từ `data/index/luna16_scans.csv`); nhãn dương từ
  `annotations.csv` (1.186 nốt, `r* = d/2`), vùng bỏ qua từ `annotations_excluded.csv` (`diameter < 0 → 10 mm` như
  `noduleCADEvaluationLUNA16.py`). Split `detect_luna16.json` (`Z2`): khóa 100% BN `val`/`test` của `luna16.json`; BN
  `train` của `luna16.json` thuộc `val`/`test` của `lidc.json` bị đưa sang đúng `val`/`test` đó (0 trùng với CAAF-ResUNet
  LIDC); BN `val`/`test` của `lidc.json` chưa gán → giữ nguyên; phần còn lại (scan âm tính) chia theo `patient_id`
  (seed 42, tỷ lệ BN của `luna16.json`). Danh sách được khóa bằng `content_sha256` + `manifest.json`.
- `lidc` (1.018 scan): đọc DICOM gốc qua `data/index/ct_scans.csv` bằng hàm đã đóng băng của `preprocess_lidc` (kể cả ca
  nằm sấp `P1-BUG2`); scan lát không đều → `errors.csv` (`nonuniform_slices`), scan có lát trùng tọa độ z bị hàm đóng
  băng chặn → `errors.csv` (`read_ct`); cả hai là lỗi DICOM gốc, được loại khỏi split (`excluded_raw_defects`). Nhãn:
  gom SEG hợp lệ của `seg_index.csv` (loại `label_anomaly`, `P1-BUG1`) theo `nodule_key`, mặt nạ đồng thuận `≥ 50%` bác sĩ; cụm `≥ 3` bác sĩ → `targets.csv`,
  cụm `1–2` bác sĩ → `ignored.csv`; tâm = trọng tâm mặt nạ (tọa độ thế giới), `r* = d_2D/2`. Split `detect_lidc.json`
  (`Z2`): khóa 100% BN `val`/`test` của `lidc.json` và `luna16.json` khỏi `train`.
- `nsclc` (66 ca, chỉ `test`): CT DICOM + SEG khối u người vẽ (gọi lại hàm đọc đã đóng băng của `preprocess_lidc`, như
  `preprocess_nsclc`); tâm 3D = trọng tâm mặt nạ, `r* = d_2D / 2` (đường kính hình tròn cùng diện tích lát lớn nhất).

Đầu ra cạnh các `.npz`: `meta/<scan_id>.json` (đánh dấu xong → resume), `scans.csv`, `targets.csv`, `ignored.csv`,
`errors.csv`, `preprocess_3d_summary.json` (4 kiểm tra bắt buộc §15.1, mã thoát 1 nếu trượt khi chạy đủ), `manifest.json`
(SHA-256 mọi tệp) và ảnh QC 3 mặt cắt trực giao ở `--qc-dir` (mặc định `reports/detect/qc/`). Đọc / ghi tệp được thử lại
tối đa 2 lần (nghỉ 1,5 s) khi gặp `OSError` tạm thời của Google Drive FUSE (notebook `02_colab_preprocess_detect`).

    uv run python -m src.detect.preprocess_3d --dataset luna16 --raw-dir D:/.../LUNA16 --out-dir data/detect_3d/luna16 \
        [--splits data/splits/detect_luna16.json] [--config configs/detect/preprocess_3d.yaml] [--workers 2] [--limit 3] \
        [--qc-dir reports/detect/qc]
    uv run python -m src.detect.preprocess_3d --dataset lidc --raw-dir D:/.../LIDC-IDRI --out-dir data/detect_3d/lidc
    uv run python -m src.detect.preprocess_3d --dataset nsclc --raw-dir data/NSCLC-Radiogenomics --out-dir data/detect_3d/nsclc
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage

from src.detect import coords_3d as c3
from src.utils import load_config

DATASETS = ("luna16", "lidc", "nsclc")
DEFAULT_CONFIG = "configs/detect/preprocess_3d.yaml"
META_DIR = "meta"
SPLITS = ("train", "val", "test")
TARGET_COLUMNS = [
    "dataset", "scan_id", "patient_id", "split", "nodule_idx", "z", "y", "x", "r_mm", "diameter_mm",
    "world_x", "world_y", "world_z", "orig_z", "orig_y", "orig_x", "dist_box_mm", "dist_box_all_mm", "margin_ok",
    "roundtrip_err_mm", "world_err_mm", "shell_soft_frac", "n_readers", "nodule_key",
]
IGNORED_COLUMNS = ["dataset", "scan_id", "patient_id", "split", "z", "y", "x", "r_mm", "diameter_mm",
                   "world_x", "world_y", "world_z", "n_readers", "nodule_key", "reason"]
SCAN_COLUMNS = [
    "dataset", "scan_id", "patient_id", "split", "orientation_in", "lung_crop_fallback", "air_liters",
    "z0", "z1", "y0", "y1", "x0", "x1", "crop_d", "crop_h", "crop_w", "orig_d", "orig_h", "orig_w",
    "spacing_z", "spacing_y", "spacing_x", "hu_mean", "hu_std", "n_targets", "n_ignored", "npz_mb", "seconds",
]
ID_DTYPES = {"scan_id": str, "patient_id": str, "split": str, "dataset": str}
SHELL_INNER_MM, SHELL_OUTER_MM = 2.0, 6.0     # vỏ cầu quanh nốt để ước lượng "dính thành ngực" cho QC
SOFT_TISSUE_HU = -500.0
THICK_SLICE_MM = 2.5                           # QC: luôn có ca lát dày (LIDC)
IO_RETRIES, IO_RETRY_SLEEP_S = 2, 1.5           # Drive FUSE: thử lại tối đa 2 lần, nghỉ 1,5 s
_PERMANENT_OS_ERRORS = (FileNotFoundError, IsADirectoryError, NotADirectoryError, PermissionError)


# ---------------------------------------------------------------------------
# Tiện ích
# ---------------------------------------------------------------------------
def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def with_retry(fn, *args, retries: int = IO_RETRIES, sleep_s: float = IO_RETRY_SLEEP_S,
               exc: tuple[type[BaseException], ...] = (OSError,), **kwargs):
    """Gọi `fn(*args, **kwargs)`, thử lại tối đa `retries` lần (nghỉ `sleep_s` giây) khi gặp lỗi I/O tạm thời (`OSError`
    của Google Drive FUSE). Lỗi vĩnh viễn (`FileNotFoundError`, `PermissionError`, ...) ném ra ngay."""
    for attempt in range(int(retries) + 1):
        try:
            return fn(*args, **kwargs)
        except _PERMANENT_OS_ERRORS:
            raise
        except exc:
            if attempt >= int(retries):
                raise
            time.sleep(float(sleep_s))
    raise AssertionError("không tới được")   # pragma: no cover


def geometry_kwargs(cfg: dict) -> dict[str, Any]:
    g = cfg["geometry"]
    return {"spacing_mm": float(g["spacing_mm"]), "hu_floor": float(g["hu_floor"]), "pad_value": float(g["pad_value_hu"]),
            "margin_mm": float(g["margin_mm"]), "air_hu": tuple(float(v) for v in g["air_hu"]),
            "min_air_liters": float(g["min_air_liters"])}


def shell_soft_fraction(vol_hu: np.ndarray, center_zyx, r_mm: float) -> float:
    """Tỷ lệ voxel mô mềm (`HU > -500`) trong vỏ cầu `[r + 2, r + 6] mm` quanh nốt — chỉ số "sát màng phổi" cho QC."""
    c = np.asarray(center_zyx, np.float64)
    ro = float(r_mm) + SHELL_OUTER_MM
    lo = np.maximum(np.floor(c - ro).astype(int), 0)
    hi = np.minimum(np.ceil(c + ro).astype(int) + 1, vol_hu.shape)
    if np.any(hi <= lo):
        return float("nan")
    sub = vol_hu[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    zz, yy, xx = np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij")
    d = np.sqrt((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2)
    shell = (d >= float(r_mm) + SHELL_INNER_MM) & (d <= ro)
    if not shell.any():
        return float("nan")
    return float((np.asarray(sub[shell], np.float32) > SOFT_TISSUE_HU).mean())


def _target_row(dataset, scan_id, patient_id, k, crop, r, diam, world, orig, geom: c3.Geometry3D, vol_hu,
                min_margin, rt_err, world_err) -> dict[str, Any]:
    open_faces = c3.image_edge_faces(geom.crop_zyx, geom.resampled_shape_zyx)
    shape = geom.crop_shape_zyx
    d_cut = float(c3.distance_to_box_faces(crop, r, shape, geom.spacing_1mm, open_faces)[0])
    d_all = float(c3.distance_to_box_faces(crop, r, shape, geom.spacing_1mm)[0])
    return {
        "dataset": dataset, "scan_id": scan_id, "patient_id": patient_id, "split": "", "nodule_idx": int(k),
        "z": float(crop[0]), "y": float(crop[1]), "x": float(crop[2]), "r_mm": float(r), "diameter_mm": float(diam),
        "world_x": float(world[0]), "world_y": float(world[1]), "world_z": float(world[2]),
        "orig_z": float(orig[0]), "orig_y": float(orig[1]), "orig_x": float(orig[2]),
        "dist_box_mm": round(d_cut, 4) if math.isfinite(d_cut) else 1e9, "dist_box_all_mm": round(d_all, 4),
        "margin_ok": bool(d_cut >= float(r) + float(min_margin)),
        "roundtrip_err_mm": float(rt_err), "world_err_mm": float(world_err),
        "shell_soft_frac": round(shell_soft_fraction(vol_hu, crop, r), 4),
    }


def scan_fields(scan_id: str, pre: c3.Preprocessed3D, npz: Path) -> dict[str, Any]:
    """Các cột hình học / thống kê HU của `scans.csv`."""
    geom = pre.geometry
    z0, z1, y0, y1, x0, x1 = geom.crop_zyx
    od, oh, ow = geom.orig_shape_zyx
    sz, sy, sx = geom.orig_spacing_zyx
    return {"scan_id": scan_id, "z0": z0, "z1": z1, "y0": y0, "y1": y1, "x0": x0, "x1": x1,
            "crop_d": z1 - z0, "crop_h": y1 - y0, "crop_w": x1 - x0, "orig_d": od, "orig_h": oh, "orig_w": ow,
            "spacing_z": sz, "spacing_y": sy, "spacing_x": sx, "hu_mean": round(float(pre.hu_mean), 4),
            "hu_std": round(float(pre.hu_std), 4), "npz_mb": round(Path(npz).stat().st_size / 2 ** 20, 3),
            "orientation_in": pre.orientation_in, "lung_crop_fallback": bool(pre.lung_box.fallback),
            "air_liters": round(pre.lung_box.air_liters, 4)}


def save_scan(out_dir: Path, scan_id: str, pre: c3.Preprocessed3D, meta: dict) -> dict:
    """Ghi `<scan_id>.npz` (atomic, nén) rồi `meta/<scan_id>.json` (tệp đánh dấu xong cho resume)."""
    from src.data.ct_utils import save_json_atomic, save_npz_atomic

    npz = out_dir / f"{scan_id}.npz"
    with_retry(save_npz_atomic, npz, compress=True, **pre.npz_fields())
    meta = {**meta, "scan": {**meta.get("scan", {}), **scan_fields(scan_id, pre, npz)}}
    with_retry(save_json_atomic, out_dir / META_DIR / f"{scan_id}.json", meta)   # ghi sau .npz = tệp đánh dấu xong
    return meta


# ---------------------------------------------------------------------------
# LUNA16
# ---------------------------------------------------------------------------
def read_luna_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"seriesuid": str})
    need = {"seriesuid", "coordX", "coordY", "coordZ", "diameter_mm"}
    if need - set(df.columns):
        raise KeyError(f"{Path(path).name} thiếu cột {sorted(need - set(df.columns))}")
    return df


def resolve_raw_file(raw_dir: Path, rel: str, fallbacks: tuple[str, ...] = ()) -> Path:
    for cand in (rel, *fallbacks):
        p = raw_dir / cand
        if p.is_file():
            return p
    raise FileNotFoundError(f"không thấy {rel} trong {raw_dir}")


def process_luna16_scan(job: dict) -> dict:
    """Một scan LUNA16: `.mhd` → `.npz` + nhãn `crop_1mm` của nốt dương / vùng bỏ qua (kèm sai số khứ hồi)."""
    t0 = time.time()
    out_dir = Path(job["out_dir"])
    img = with_retry(sitk.ReadImage, str(Path(job["raw_dir"]) / job["mhd_rel_path"]), exc=(OSError, RuntimeError))
    pre = c3.preprocess_ct_3d(img, **job["geom_kwargs"])
    geom = pre.geometry
    can, _ = c3.canonicalize_lps(img)                 # ảnh gốc đã LPS: đường độc lập qua ITK để kiểm khứ hồi
    sp = np.asarray(geom.orig_spacing_zyx)
    targets, ignored = [], []
    for k, a in enumerate(job["annotations"]):
        world = np.array([a["coordX"], a["coordY"], a["coordZ"]], np.float64)
        orig = np.asarray(can.TransformPhysicalPointToContinuousIndex(tuple(world)))[::-1]
        crop = geom.orig_to_crop(orig)
        rt_err = float(np.abs((geom.crop_to_orig(crop) - orig) * sp).max())
        w_err = max(float(np.abs(geom.world_to_crop(world) - crop).max() * geom.spacing_1mm),
                    float(np.abs(geom.crop_to_world(crop) - world).max()))
        d = float(a["diameter_mm"])
        targets.append(_target_row("luna16", job["scan_id"], job["patient_id"], k, crop, d / 2.0, d, world, orig, geom,
                                   pre.vol_hu, job["min_margin_mm"], rt_err, w_err))
    for a in job["excluded"]:
        world = np.array([a["coordX"], a["coordY"], a["coordZ"]], np.float64)
        d = float(a["diameter_mm"])
        d = d if d > 0 else float(job["excluded_default_diameter_mm"])
        crop = geom.world_to_crop(world)
        ignored.append({"dataset": "luna16", "scan_id": job["scan_id"], "patient_id": job["patient_id"], "split": "",
                        "z": float(crop[0]), "y": float(crop[1]), "x": float(crop[2]), "r_mm": d / 2.0,
                        "diameter_mm": float(a["diameter_mm"]), "world_x": float(world[0]),
                        "world_y": float(world[1]), "world_z": float(world[2]), "reason": "luna16_excluded"})
    meta = {"dataset": "luna16", "scan_id": job["scan_id"], "patient_id": job["patient_id"], "targets": targets,
            "ignored": ignored, "scan": {"seconds": round(time.time() - t0, 2)}}
    return save_scan(out_dir, job["scan_id"], pre, meta)


# ---------------------------------------------------------------------------
# NSCLC
# ---------------------------------------------------------------------------
# Hình học DICOM → ITK nằm ở `coords_3d` (dùng chung với app); giữ tên cũ để tương thích.
dicom_geometry = c3.dicom_geometry
dicom_index_to_world = c3.dicom_index_to_world
ct_volume_to_sitk = c3.ct_volume_to_sitk


def process_nsclc_case(job: dict) -> dict:
    """Một ca NSCLC: CT + SEG khối u → `.npz` + 1 nhãn dương (trọng tâm 3D, `r* = d_2D / 2`)."""
    from src.data.ct_utils import StageError, compute_nodule_diameters
    from src.data.preprocess_lidc import lidc_reader_slices, read_ct_series, read_seg_frames
    from src.data.preprocess_nsclc import find_seg_file

    t0 = time.time()
    raw = Path(job["raw_dir"])
    row = job["case"]
    pid, ct_uid = str(row["patient_id"]), str(row["ref_ct_uid"])
    ct = with_retry(read_ct_series, raw / "CT" / f"{pid}__{ct_uid}")
    slices = lidc_reader_slices(with_retry(read_seg_frames, find_seg_file(raw, row)), ct)
    if not slices:
        raise StageError("seg_map", "mặt nạ rỗng sau khi ánh xạ lên lưới CT")
    cmask = np.zeros(ct.vol_zyx.shape, dtype=np.uint8)
    for k, m in slices.items():
        cmask[k] = m
    img = ct_volume_to_sitk(ct.vol_zyx, ct.spacing_zyx, ct.z_pos, ct.ipp_xy, ct.iop)
    mimg = sitk.GetImageFromArray(cmask)
    mimg.CopyInformation(img)
    pre = c3.preprocess_ct_3d(img, **job["geom_kwargs"])
    geom = pre.geometry
    mask = c3.canonical_mask_index(mimg) > 0
    orig = np.asarray(ndimage.center_of_mass(mask), np.float64)
    _, d2 = compute_nodule_diameters(mask, geom.orig_spacing_zyx)
    crop = geom.orig_to_crop(orig)
    sp = np.asarray(geom.orig_spacing_zyx)
    rt_err = float(np.abs((geom.crop_to_orig(crop) - orig) * sp).max())
    can, _ = c3.canonicalize_lps(img)
    world = np.asarray(can.TransformContinuousIndexToPhysicalPoint(tuple(orig[::-1])))
    w_err = max(float(np.abs(geom.world_to_crop(world) - crop).max() * geom.spacing_1mm),
                float(np.abs(geom.crop_to_world(crop) - world).max()))
    target = _target_row("nsclc", pid, pid, 0, crop, d2 / 2.0, d2, world, orig, geom, pre.vol_hu,
                         job["min_margin_mm"], rt_err, w_err)
    meta = {"dataset": "nsclc", "scan_id": pid, "patient_id": pid, "series_uid": ct_uid, "targets": [target],
            "ignored": [], "scan": {"seconds": round(time.time() - t0, 2)}}
    return save_scan(Path(job["out_dir"]), pid, pre, meta)


# ---------------------------------------------------------------------------
# LIDC-IDRI (1.018 scan: tái dùng `.npz` LUNA16 + scan bổ sung đọc từ DICOM)
# ---------------------------------------------------------------------------
def parse_iop(value) -> np.ndarray:
    """Cột `iop` của `ct_scans.csv` (`"1 0 0 0 1 0"`) → mảng (6,)."""
    if isinstance(value, str):
        return np.array([float(v) for v in value.replace(",", " ").split()], np.float64)
    return np.asarray(value, np.float64).ravel()


def effective_seg_iop(seg_iop, ct_iop) -> np.ndarray:
    """IOP dùng để đặt frame SEG vào không gian thế giới: IOP của CT nếu SEG khớp CT, hoặc nếu rơi đúng ca lỗi dcmqi của
    scan nằm sấp `P1-BUG2` (SEG ghi `1 0 0 0 1 0` cho CT `-1 0 0 0 -1 0`, điểm ảnh vẫn trên lưới CT — như
    `preprocess_lidc.lidc_reader_slices`); khác thì `StageError("seg_geometry")`."""
    from src.data.ct_utils import StageError
    from src.data.preprocess_lidc import PRONE_CT_IOP, PRONE_SEG_IOP

    seg_iop, ct_iop = np.asarray(seg_iop, np.float64), np.asarray(ct_iop, np.float64)
    prone_bug = np.allclose(seg_iop, PRONE_SEG_IOP, atol=1e-3) and np.allclose(ct_iop, PRONE_CT_IOP, atol=1e-3)
    if not np.allclose(seg_iop, ct_iop, atol=1e-3) and not prone_bug:
        raise StageError("seg_geometry", f"IOP SEG {seg_iop.tolist()} khác CT {ct_iop.tolist()}")
    return ct_iop


def seg_world_clusters(seg_rows: list[dict], segs: dict, ct_iop, ct_pixel_spacing=None, clevel: float = 0.5,
                       min_readers: int = 3) -> list[dict]:
    """Nhãn LIDC chỉ từ các tệp SEG (không cần điểm ảnh CT): gom theo `nodule_key` (`preprocess_lidc.group_clusters`),
    mỗi bác sĩ tối đa 1 phiếu/voxel trên từng lát (khóa = `z` của `ImagePositionPatient`, các frame cùng lát được OR),
    mặt nạ đồng thuận `votes ≥ consensus_threshold(R, clevel)` (`≥ 50%`). Tâm = trung bình tọa độ thế giới các voxel
    đồng thuận (= trọng tâm mặt nạ trên lưới đều), `d_2D` = đường kính hình tròn cùng diện tích lát lớn nhất.

    `segs[seg_rel_path]` = `SegFrames`. Trả mỗi cụm: `nodule_idx, nodule_key, n_readers, consensus_thresh, n_voxels,
    world (x, y, z), diameter_2d_mm, status` với `status ∈ {target, few_readers, empty_consensus}` (cụm `≥ min_readers`
    có đồng thuận rỗng → lấy hợp các bác sĩ làm vùng bỏ qua)."""
    from src.data.ct_utils import StageError
    from src.data.preprocess_lidc import consensus_threshold, group_clusters

    ct_iop = parse_iop(ct_iop)
    out = []
    for cl in group_clusters(seg_rows):
        readers: list[dict[str, np.ndarray]] = []
        planes: dict[str, tuple] = {}
        for r in cl["rows"]:
            seg = segs[r["seg_rel_path"]]
            iop = effective_seg_iop(seg.iop, ct_iop)
            ps = tuple(float(v) for v in seg.pixel_spacing)
            if ct_pixel_spacing is not None and not np.allclose(ps, ct_pixel_spacing, rtol=1e-3, atol=1e-4):
                raise StageError("seg_geometry", f"PixelSpacing SEG {ps} khác CT {tuple(ct_pixel_spacing)}")
            slices: dict[str, np.ndarray] = {}
            for i, frame in enumerate(seg.arr):
                if not frame.any():
                    continue
                if np.isnan(seg.ipps[i]).any():
                    raise StageError("seg_map", f"{r['seg_rel_path']}: frame {i} thiếu ImagePositionPatient")
                key = f"z{seg.ipps[i, 2]:.2f}"
                slices[key] = slices[key] | frame if key in slices else frame.copy()
                planes.setdefault(key, (np.asarray(seg.ipps[i], np.float64), ps, iop))
            readers.append(slices)
        n = len(readers)

        def consensus(thresh: int):
            pts, max_area, n_vox = [], 0.0, 0
            for key in sorted(planes):
                votes = sum(rd[key].astype(np.uint8) for rd in readers if key in rd)
                m = np.asarray(votes) >= thresh
                if not m.any():
                    continue
                ipp, ps_, iop_ = planes[key]
                rr, cc = np.nonzero(m)
                pts.append(ipp[None, :] + np.outer(cc * ps_[1], iop_[:3]) + np.outer(rr * ps_[0], iop_[3:]))
                max_area = max(max_area, float(m.sum()) * ps_[0] * ps_[1])
                n_vox += int(m.sum())
            return pts, max_area, n_vox

        thresh = consensus_threshold(n, clevel)
        pts, max_area, n_vox = consensus(thresh)
        status = "target" if n >= int(min_readers) else "few_readers"
        if not pts:
            if not planes:
                raise StageError("seg_map", f"cụm {cl['nodule_key']}: mọi tệp SEG đều rỗng")
            status = "empty_consensus"
            pts, max_area, n_vox = consensus(1)
        world = np.concatenate(pts).mean(axis=0)
        out.append({"nodule_idx": int(cl["nodule_idx"]), "nodule_key": str(cl["nodule_key"]), "n_readers": n,
                    "consensus_thresh": int(thresh), "n_voxels": int(n_vox), "world": world,
                    "diameter_2d_mm": 2.0 * math.sqrt(max_area / math.pi), "status": status})
    return out


def _lidc_label_rows(job: dict, clusters: list[dict], geom: c3.Geometry3D, vol_hu, can) -> tuple[list, list]:
    """Cụm → dòng `targets` / `ignored` (`crop_1mm`). `can` = ảnh gốc đã LPS (đường ITK độc lập cho kiểm tra khứ hồi);
    `None` → khứ hồi qua `Geometry3D`."""
    sp = np.asarray(geom.orig_spacing_zyx)
    targets, ignored = [], []
    for cl in clusters:
        world = np.asarray(cl["world"], np.float64)
        d = float(cl["diameter_2d_mm"])
        if cl["status"] == "target":
            if can is not None:
                orig = np.asarray(can.TransformPhysicalPointToContinuousIndex(tuple(world)))[::-1]
                crop = geom.orig_to_crop(orig)
            else:
                crop = geom.world_to_crop(world)
                orig = geom.crop_to_orig(crop)
            rt_err = float(np.abs((geom.crop_to_orig(geom.orig_to_crop(orig)) - orig) * sp).max())
            w_err = max(float(np.abs(geom.world_to_crop(world) - crop).max() * geom.spacing_1mm),
                        float(np.abs(geom.crop_to_world(crop) - world).max()))
            row = _target_row("lidc", job["scan_id"], job["patient_id"], cl["nodule_idx"], crop, d / 2.0, d, world,
                              orig, geom, vol_hu, job["min_margin_mm"], rt_err, w_err)
            targets.append({**row, "n_readers": int(cl["n_readers"]), "nodule_key": cl["nodule_key"]})
        else:
            crop = geom.world_to_crop(world)
            ignored.append({"dataset": "lidc", "scan_id": job["scan_id"], "patient_id": job["patient_id"], "split": "",
                            "z": float(crop[0]), "y": float(crop[1]), "x": float(crop[2]), "r_mm": d / 2.0,
                            "diameter_mm": d, "world_x": float(world[0]), "world_y": float(world[1]),
                            "world_z": float(world[2]), "n_readers": int(cl["n_readers"]),
                            "nodule_key": cl["nodule_key"], "reason": cl["status"]})
    return targets, ignored


def process_lidc_scan(job: dict) -> dict:
    """Một scan LIDC: nhãn từ SEG (đồng thuận `≥ 50%`, `≥ 3` bác sĩ → dương, `1–2` → bỏ qua) + thể tích đọc DICOM bằng hàm
    đã đóng băng của `preprocess_lidc` (kiểm hình học SEG ↔ CT kể cả `P1-BUG2`), loại scan lát không đều, rồi
    `preprocess_ct_3d` → `<out_dir>/<series_uid>.npz` (độc lập, không tham chiếu thư mục khác)."""
    from src.data.ct_utils import StageError
    from src.data.preprocess_lidc import lidc_reader_slices, read_ct_series, read_seg_frames

    t0 = time.time()
    raw, out_dir = Path(job["raw_dir"]), Path(job["out_dir"])
    segs = {r["seg_rel_path"]: with_retry(read_seg_frames, raw / r["seg_rel_path"]) for r in job["seg_rows"]}
    clusters = seg_world_clusters(job["seg_rows"], segs, job["ct_iop"], job["ct_pixel_spacing"], job["clevel"],
                                  job["min_readers"])
    meta: dict[str, Any] = {"dataset": "lidc", "scan_id": job["scan_id"], "patient_id": job["patient_id"],
                            "series_uid": job["series_uid"],
                            "clusters": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in c.items()}
                                         for c in clusters]}
    ct = with_retry(read_ct_series, raw / job["ct_rel_dir"])
    ok, dev = c3.slice_uniformity(ct.z_pos, float(job["nonuniform_rel_tol"]))
    if not ok:
        raise StageError("nonuniform_slices", f"lát không đều: lệch tối đa {dev:.3f} mm so với Δz trung vị "
                                              f"{float(np.median(np.diff(ct.z_pos))):.3f} mm")
    for seg in segs.values():   # kiểm hình học SEG ↔ CT bằng hàm đã đóng băng (kích thước, PixelSpacing, IOP, góc lát)
        lidc_reader_slices(seg, ct)
    img = c3.ct_volume_to_sitk(ct.vol_zyx, ct.spacing_zyx, ct.z_pos, ct.ipp_xy, ct.iop)
    del ct
    pre = c3.preprocess_ct_3d(img, **job["geom_kwargs"])
    can, _ = c3.canonicalize_lps(img)
    targets, ignored = _lidc_label_rows(job, clusters, pre.geometry, pre.vol_hu, can)
    meta.update(targets=targets, ignored=ignored, scan={"seconds": round(time.time() - t0, 2)})
    return save_scan(out_dir, job["scan_id"], pre, meta)


# ---------------------------------------------------------------------------
# Chia tập (Z2) & kiểm tra rò rỉ
# ---------------------------------------------------------------------------
def _patient_of(patch_id: str) -> str:
    return str(patch_id).split("_s", 1)[0]


def split_patients(split: dict) -> dict[str, set[str]]:
    """`patients` của tệp split Phase 5 (hoặc suy từ `patch_id` nếu không có)."""
    pats = split.get("patients")
    if isinstance(pats, dict) and pats:
        return {k: set(map(str, pats.get(k, []))) for k in SPLITS}
    return {k: {_patient_of(p) for p in split.get(k, [])} for k in SPLITS}


def split_series(split: dict, patches_csv: str | Path | None) -> dict[str, set[str]] | None:
    """`series_uid` theo split (đọc `patches.csv` Phase 5 để ánh xạ `patch_id → series_uid`); None nếu thiếu tệp."""
    if patches_csv is None or not Path(patches_csv).is_file():
        return None
    df = pd.read_csv(patches_csv, usecols=["patch_id", "series_uid"], dtype=str)
    m = dict(zip(df["patch_id"], df["series_uid"]))
    return {k: {m[p] for p in split.get(k, []) if p in m} for k in SPLITS}


def build_detect_splits(scans: pd.DataFrame, luna_split: dict, lidc_split: dict | None, seed: int = 42,
                        primary: str = "luna16") -> dict:
    """Split của Detector theo `patient_id` (Z2). `scans` cần cột `series_uid`, `patient_id`, `n_annotations`.

    `primary` = bộ dữ liệu của Detector (`luna16` → `detect_luna16.json`, `lidc` → `detect_lidc.json`), `guard` = bộ còn
    lại. Thứ tự ưu tiên: (1) BN `val`/`test` của split Phase 5 của `primary` giữ nguyên; (2) BN `train` của `primary` →
    `train`, trừ BN thuộc `val`/`test` của `guard` (đưa sang đúng tập đó); (3) BN `val`/`test` của `guard` còn lại → giữ
    nguyên; (4) phần còn lại (scan âm tính / BN ngoài Phase 5) chia ngẫu nhiên seed `seed` theo tỷ lệ BN của `primary`.
    Như vậy 100% BN `val`/`test` của cả `luna16.json` lẫn `lidc.json` nằm ngoài `train`.
    """
    if primary not in ("luna16", "lidc"):
        raise ValueError(f"primary phải là luna16 | lidc, nhận {primary!r}")
    empty = {k: set() for k in SPLITS}
    luna = split_patients(luna_split) if luna_split else empty
    lidc = split_patients(lidc_split) if lidc_split else empty
    prim, guard = (luna, lidc) if primary == "luna16" else (lidc, luna)
    gname = "lidc" if primary == "luna16" else "luna16"
    patients = sorted(set(scans["patient_id"].astype(str)))
    reason: dict[str, str] = {}
    assign: dict[str, str] = {}
    for p in patients:
        if p in prim["val"] or p in prim["test"]:
            s = "val" if p in prim["val"] else "test"
            assign[p], reason[p] = s, f"{primary}_{s}"
        elif p in prim["train"]:
            if p in guard["val"] or p in guard["test"]:
                s = "val" if p in guard["val"] else "test"
                assign[p], reason[p] = s, f"{gname}_{s}_guard"
            else:
                assign[p], reason[p] = "train", f"{primary}_train"
        elif p in guard["val"] or p in guard["test"]:
            s = "val" if p in guard["val"] else "test"
            assign[p], reason[p] = s, f"{gname}_{s}"
    rest = [p for p in patients if p not in assign]
    n_ref = {k: len(prim[k]) for k in SPLITS}
    tot = max(sum(n_ref.values()), 1)
    rng = np.random.default_rng(int(seed))
    order = list(rng.permutation(len(rest)))
    shuffled = [rest[i] for i in order]
    n_val = int(round(len(rest) * n_ref["val"] / tot))
    n_test = int(round(len(rest) * n_ref["test"] / tot))
    for i, p in enumerate(shuffled):
        s = "val" if i < n_val else ("test" if i < n_val + n_test else "train")
        assign[p], reason[p] = s, f"random_seed{int(seed)}"
    out: dict[str, Any] = {k: [] for k in SPLITS}
    stats: dict[str, Any] = {}
    df = scans.assign(patient_id=scans["patient_id"].astype(str), split=scans["patient_id"].astype(str).map(assign))
    for k in SPLITS:
        sub = df[df["split"] == k]
        out[k] = sorted(sub["series_uid"].astype(str))
        stats[k] = {"n_patients": int(sub["patient_id"].nunique()), "n_scans": int(len(sub)),
                    "n_positive_scans": int((sub["n_annotations"] > 0).sum()),
                    "n_nodules": int(sub["n_annotations"].sum())}
    patients_by = {k: sorted(p for p, s in assign.items() if s == k) for k in SPLITS}
    reasons = {r: int(sum(1 for v in reason.values() if v == r)) for r in sorted(set(reason.values()))}
    return {**out, "patients": patients_by, "assignment": dict(sorted(reason.items())), "stats": stats,
            "assignment_counts": reasons, "seed": int(seed), "primary": primary}


def content_sha256(split: dict) -> str:
    """SHA-256 của nội dung khóa (danh sách scan + BN theo split), không phụ thuộc thời điểm tạo."""
    payload = {k: split[k] for k in SPLITS}
    payload["patients"] = {k: split["patients"][k] for k in SPLITS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def leakage_report(detect_split: dict, detect_series_of: dict[str, str], others: dict[str, dict]) -> dict[str, Any]:
    """0 trùng `patient_id` / `series_uid` giữa `train` của Detector với `val`/`test` của từng nguồn trong `others`.

    `others[name] = {"patients": {"val": set, "test": set}, "series": {"val": set, "test": set} | None}`.
    """
    train_p = set(detect_split["patients"]["train"])
    train_s = {s for s in detect_split["train"]} | {s for s, p in detect_series_of.items() if p in train_p}
    rep: dict[str, Any] = {}
    ok = True
    for name, src in others.items():
        held_p = set().union(*(src["patients"].get(k, set()) for k in ("val", "test")))
        pat = sorted(train_p & held_p)
        ser_src = src.get("series")
        if ser_src is None:
            ser, checked = [], False
        else:
            ser, checked = sorted(train_s & set().union(*(ser_src.get(k, set()) for k in ("val", "test")))), True
        rep[name] = {"patient_overlap": pat, "series_overlap": ser, "series_checked": checked,
                     "n_heldout_patients": len(held_p)}
        ok = ok and not pat and not ser
    rep["ok"] = ok
    return rep


def restrict_split_to_scans(split: dict, index: pd.DataFrame, kept_scan_ids, errors: pd.DataFrame) -> dict | None:
    """Bỏ khỏi split các `scan_id` không có `.npz` (scan bị loại khi tiền xử lý), để `train_det` / `eval_det` không gặp
    `FileNotFoundError`. Trả `None` nếu không có gì để bỏ; ngược lại trả split mới (chỉ phần nội dung, không `created` /
    `rule` / `sources` / `content_sha256`) với `patients`, `assignment`, `stats`, `assignment_counts` tính lại và:
    `excluded_raw_defects` = scan bị loại vì lỗi DICOM gốc (lát không đều, lát trùng tọa độ z), `excluded_other` = scan
    bị loại vì lỗi khác (khi đó kiểm tra 1 đã trượt). Thứ tự gán BN của các scan còn lại giữ nguyên (gán trên toàn bộ
    chỉ mục trước khi chạy), nên lọc lại không làm đổi split của scan nào khác."""
    kept = {str(s) for s in kept_scan_ids}
    drop = sorted({str(s) for k in SPLITS for s in split[k]} - kept)
    if not drop:
        return None
    idx = index.assign(series_uid=index["series_uid"].astype(str), patient_id=index["patient_id"].astype(str))
    idx = idx.drop_duplicates("series_uid").set_index("series_uid")
    is_nonu, is_dup = raw_defect_masks(errors)
    err_of: dict[str, dict] = {}
    if len(errors) and "series_uid" in errors.columns:
        for i, r in errors.assign(series_uid=errors["series_uid"].astype(str)).iterrows():
            err_of[r["series_uid"]] = {"stage": str(r.get("stage", "")), "error": str(r.get("error", "")),
                                       "raw_defect": ("nonuniform_slices" if bool(is_nonu.loc[i]) else
                                                      "duplicate_z" if bool(is_dup.loc[i]) else None)}
    split_of_scan = {s: k for k in SPLITS for s in split[k]}
    new: dict[str, Any] = {k: v for k, v in split.items()
                           if k not in ("dataset", "created", "rule", "sources", "content_sha256",
                                        "excluded_raw_defects", "excluded_other")}
    for k in SPLITS:
        new[k] = [s for s in split[k] if s in kept]
    pats = {k: set(idx.loc[new[k], "patient_id"]) for k in SPLITS}
    new["patients"] = {k: [p for p in split["patients"][k] if p in pats[k]] for k in SPLITS}
    keep_p = set().union(*pats.values())
    assignment = {p: r for p, r in split.get("assignment", {}).items() if p in keep_p}
    new["assignment"] = assignment
    new["assignment_counts"] = {r: sum(1 for v in assignment.values() if v == r) for r in sorted(set(assignment.values()))}
    stats: dict[str, Any] = {}
    for k in SPLITS:
        sub_ = idx.loc[new[k]]
        n_ann = sub_["n_annotations"] if "n_annotations" in sub_.columns else pd.Series(0, index=sub_.index)
        stats[k] = {"n_patients": int(sub_["patient_id"].nunique()), "n_scans": int(len(sub_)),
                    "n_positive_scans": int((n_ann > 0).sum()), "n_nodules": int(n_ann.sum())}
    new["stats"] = stats
    excluded = []
    for s in drop:
        pid = str(idx.loc[s, "patient_id"]) if s in idx.index else ""
        e = err_of.get(s, {"stage": "", "error": "không có meta/.npz", "raw_defect": None})
        excluded.append({"scan_id": s, "patient_id": pid, "split": split_of_scan.get(s, ""),
                         "assignment": split.get("assignment", {}).get(pid, ""),
                         "n_annotations": int(idx.loc[s, "n_annotations"]) if s in idx.index
                         and "n_annotations" in idx.columns else 0, **e})
    new["excluded_raw_defects"] = [e for e in excluded if e["raw_defect"]]
    new["excluded_other"] = [e for e in excluded if not e["raw_defect"]]
    return new


def write_split_file(path: str | Path, split: dict, dataset: str, sources: dict[str, Any], note: str) -> dict:
    from src.data.ct_utils import save_json_atomic

    payload = {"dataset": dataset, "created": dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), "rule": note,
               "sources": sources, **split}
    payload["content_sha256"] = content_sha256(split)
    save_json_atomic(path, payload)
    return payload


def load_heldout_sources(cfg: dict, root: Path = Path(".")) -> dict[str, dict]:
    """`luna16.json`, `lidc.json`, `nsclc_selected.csv` → patients/series của `val`/`test` (kiểm tra 4)."""
    sp = cfg["splits"]
    out: dict[str, dict] = {}
    for name, key in (("luna16", "luna16_json"), ("lidc", "lidc_json")):
        p = root / sp[key]
        if not p.is_file():
            continue
        js = json.loads(p.read_text(encoding="utf-8"))
        idx = js.get("index")
        out[name] = {"patients": split_patients(js), "series": split_series(js, root / idx if idx else None),
                     "path": p.as_posix(), "sha256": sha256_file(p)}
    sel = root / sp["nsclc_selected"]
    if sel.is_file():
        df = pd.read_csv(sel, dtype=str, encoding="utf-8-sig")
        out["nsclc"] = {"patients": {"val": set(), "test": set(df["patient_id"])},
                        "series": {"val": set(), "test": set(df["ref_ct_uid"])}, "path": sel.as_posix(),
                        "sha256": sha256_file(sel)}
    return out


# ---------------------------------------------------------------------------
# Gộp, kiểm tra bắt buộc, QC, manifest
# ---------------------------------------------------------------------------
def merge_outputs(out_dir: str | Path, scan_ids: list[str], split_of: dict[str, str]) -> dict[str, pd.DataFrame]:
    """Đọc `meta/<scan_id>.json` của các scan đã xong → `scans.csv`, `targets.csv`, `ignored.csv` (sắp ổn định)."""
    from src.data.ct_utils import save_csv_atomic

    out_dir = Path(out_dir)
    scans, targets, ignored = [], [], []
    for sid in scan_ids:
        mp = out_dir / META_DIR / f"{sid}.json"
        if not mp.is_file():
            continue
        meta = json.loads(with_retry(mp.read_text, encoding="utf-8"))
        split = split_of.get(sid, "")
        scans.append({"dataset": meta["dataset"], "patient_id": meta["patient_id"], "split": split,
                      "n_targets": len(meta["targets"]), "n_ignored": len(meta["ignored"]), **meta["scan"]})
        targets += [{**t, "split": split} for t in meta["targets"]]
        ignored += [{**t, "split": split} for t in meta["ignored"]]
    frames = {"scans": pd.DataFrame(scans, columns=SCAN_COLUMNS),
              "targets": pd.DataFrame(targets, columns=TARGET_COLUMNS),
              "ignored": pd.DataFrame(ignored, columns=IGNORED_COLUMNS)}
    frames["scans"] = frames["scans"].sort_values("scan_id").reset_index(drop=True)
    frames["targets"] = frames["targets"].sort_values(["scan_id", "nodule_idx"]).reset_index(drop=True)
    frames["ignored"] = frames["ignored"].sort_values(["scan_id", "z", "y", "x"]).reset_index(drop=True)
    for name, df in frames.items():
        save_csv_atomic(out_dir / f"{name}.csv", df)
    return frames


NONUNIFORM_STAGE = "nonuniform_slices"
# Lỗi DICOM gốc của TCIA LIDC-IDRI do hàm ĐÓNG BĂNG `preprocess_lidc.read_ct_series` chặn (bước `read_ct`, thông báo
# "có N lát trùng tọa độ z"; cùng 5 ca trong `data/interim/lidc/errors.csv` Phase 5B). Nhận diện theo cụm từ của thông
# báo vì không được sửa hàm đóng băng để đổi tên bước.
DUPLICATE_Z_STAGE = "read_ct"
DUPLICATE_Z_MARK = "lát trùng tọa độ z"


def raw_defect_masks(errors: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """`(nonuniform, duplicate_z)`: 2 mặt nạ bool trên các dòng `errors.csv` là lỗi DICOM gốc hợp lệ (không phải lỗi mã)."""
    if not len(errors) or "stage" not in errors.columns:
        empty = pd.Series(False, index=errors.index, dtype=bool)
        return empty, empty.copy()
    stage = errors["stage"].astype(str)
    msg = errors["error"].astype(str) if "error" in errors.columns else pd.Series("", index=errors.index)
    nonu = stage == NONUNIFORM_STAGE
    dup = (stage == DUPLICATE_Z_STAGE) & msg.str.contains(DUPLICATE_Z_MARK, regex=False)
    return nonu, dup


def run_checks(frames: dict[str, pd.DataFrame], errors: pd.DataFrame, expected: dict[str, int], leakage: dict,
               min_margin_mm: float, tol_mm: float) -> dict[str, Any]:
    """4 kiểm tra bắt buộc §15.1 (mỗi mục có `ok`). Hai loại lỗi DICOM gốc (chỉ nhánh `lidc`) được ghi rõ và không tính
    là lỗi: scan lát không đều (`nonuniform_slices`) và scan có lát trùng tọa độ z (`read_ct` của hàm đóng băng). Kiểm
    tra 1 đạt khi `n_scans + n_skipped_nonuniform + n_skipped_duplicate_z = expected_scans` (`expected_targets` đã trừ
    nốt của các scan đó) và không còn lỗi nào khác."""
    sc, tg = frames["scans"], frames["targets"]
    is_nonu, is_dup = raw_defect_masks(errors)
    nonu, dup = errors[is_nonu], errors[is_dup]
    c1 = {"n_scans": int(len(sc)), "expected_scans": int(expected["scans"]), "n_targets": int(len(tg)),
          "expected_targets": int(expected["targets"]), "n_errors": int(len(errors) - len(nonu) - len(dup)),
          "n_skipped_nonuniform": int(len(nonu)),
          "skipped_nonuniform": nonu.to_dict("records") if len(nonu) else [],
          "n_skipped_duplicate_z": int(len(dup)),
          "skipped_duplicate_z": dup.to_dict("records") if len(dup) else [],
          "n_lung_crop_fallback": int(sc["lung_crop_fallback"].astype(bool).sum()) if len(sc) else 0,
          "fallback_scans": sc.loc[sc["lung_crop_fallback"].astype(bool), "scan_id"].tolist() if len(sc) else []}
    c1["ok"] = (c1["n_scans"] + c1["n_skipped_nonuniform"] + c1["n_skipped_duplicate_z"] == c1["expected_scans"]
                and c1["n_targets"] == c1["expected_targets"] and c1["n_errors"] == 0)
    bad = tg[~tg["margin_ok"].astype(bool)] if len(tg) else tg
    slack = (tg["dist_box_mm"] - tg["r_mm"]) if len(tg) else pd.Series(dtype=float)
    slack_all = (tg["dist_box_all_mm"] - tg["r_mm"]) if len(tg) else pd.Series(dtype=float)
    c2 = {"min_margin_mm": float(min_margin_mm), "n_truncated": int(len(bad)),
          "truncated": bad[["scan_id", "nodule_idx", "r_mm", "dist_box_mm"]].to_dict("records")[:50],
          "min_slack_mm": float(slack.min()) if len(slack) else None,
          "min_slack_all_faces_mm": float(slack_all.min()) if len(slack_all) else None,
          "n_below_all_faces": int((slack_all < float(min_margin_mm)).sum()) if len(slack_all) else 0,
          "note": "dist_box_mm chỉ tính các mặt hộp do hộp bao cắt; mặt trùng biên ảnh gốc ghi ở *_all_faces"}
    c2["ok"] = bool(len(tg)) and c2["n_truncated"] == 0
    rt = float(tg["roundtrip_err_mm"].max()) if len(tg) else float("nan")
    we = float(tg["world_err_mm"].max()) if len(tg) else float("nan")
    c3_ = {"max_roundtrip_err_mm": rt, "max_world_err_mm": we, "tol_mm": float(tol_mm)}
    c3_["ok"] = bool(len(tg)) and rt < tol_mm and we < tol_mm
    c4 = {**leakage}
    return {"1_counts_errors": c1, "2_no_truncation": c2, "3_roundtrip": c3_, "4_no_leakage": c4,
            "all_ok": bool(c1["ok"] and c2["ok"] and c3_["ok"] and c4.get("ok"))}


def pick_qc_targets(targets: pd.DataFrame, scans: pd.DataFrame, n: int = 12) -> list[int]:
    """Chỉ số dòng `targets` cho QC: nốt nhỏ nhất, lớn nhất, "sát màng phổi" nhất, ca nằm sấp, sát mặt cắt hộp nhất,
    ca fallback, rồi rải đều theo đường kính cho đủ `n`."""
    if not len(targets):
        return []
    t = targets.reset_index(drop=True)
    picks: list[int] = []

    def add(idx):
        for i in idx:
            i = int(i)
            if i not in picks and len(picks) < n:
                picks.append(i)

    add([t["r_mm"].idxmin(), t["r_mm"].idxmax()])
    soft = t["shell_soft_frac"].fillna(-1)
    add(soft.sort_values(ascending=False).index[:2])
    prone = set(scans.loc[scans["orientation_in"].astype(str) != c3.CANONICAL_ORIENTATION, "scan_id"])
    add(t.index[t["scan_id"].isin(prone)][:2])
    add([(t["dist_box_mm"] - t["r_mm"]).idxmin()])
    fb = set(scans.loc[scans["lung_crop_fallback"].astype(bool), "scan_id"])
    add(t.index[t["scan_id"].isin(fb)][:1])
    if "spacing_z" in scans.columns:     # ca lát dày > 2,5 mm (nhánh lidc)
        thick = set(scans.loc[pd.to_numeric(scans["spacing_z"], errors="coerce") > THICK_SLICE_MM, "scan_id"])
        add(t.index[t["scan_id"].isin(thick)][:2])
    order = t.sort_values(["r_mm", "scan_id"]).index.to_numpy()
    add(order[np.linspace(0, len(order) - 1, num=min(n, len(order))).round().astype(int)])
    return picks


def save_qc_figures(out_dir: str | Path, frames: dict[str, pd.DataFrame], qc_dir: str | Path, dataset: str,
                    n: int = 12, display_window: tuple[float, float] = c3.HU_WINDOW) -> list[Path]:
    """Ảnh 3 mặt cắt trực giao (axial / coronal / sagittal) qua tâm nốt, vẽ vòng tròn `(c*, r*)` (và mặt cắt của các nốt /
    vùng bỏ qua khác cùng scan) — kiểm tra 3 của §15.1."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    out_dir, qc_dir = Path(out_dir), Path(qc_dir)
    qc_dir.mkdir(parents=True, exist_ok=True)
    tg, sc, ig = frames["targets"].reset_index(drop=True), frames["scans"], frames["ignored"]
    paths = []
    rows = []
    lo, hi = (float(v) for v in display_window)
    for i in pick_qc_targets(tg, sc, n):
        t = tg.loc[i]
        vol = with_retry(c3.load_scan_npz, out_dir / f"{t['scan_id']}.npz").vol_hu
        c = np.clip(np.rint([t["z"], t["y"], t["x"]]).astype(int), 0, np.asarray(vol.shape) - 1)
        same = tg[tg["scan_id"] == t["scan_id"]]
        ign = ig[ig["scan_id"] == t["scan_id"]] if len(ig) else ig
        fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
        planes = [("axial z=%d" % c[0], vol[c[0]], 0, (2, 1)), ("coronal y=%d" % c[1], vol[:, c[1], :], 1, (2, 0)),
                  ("sagittal x=%d" % c[2], vol[:, :, c[2]], 2, (1, 0))]
        for ax, (name, img, axis, (u, v)) in zip(axes, planes):
            ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, origin="upper" if axis == 0 else "lower")
            for df, color, ls in ((same, "lime", "-"), (ign, "orange", "--")):
                for _, o in df.iterrows():
                    oc = np.array([o["z"], o["y"], o["x"]], float)
                    dpl = abs(oc[axis] - c[axis])
                    if dpl < o["r_mm"]:
                        rr = math.sqrt(o["r_mm"] ** 2 - dpl ** 2)
                        lw = 2.0 if (df is same and o["nodule_idx"] == t["nodule_idx"]) else 1.0
                        ax.add_patch(Circle((oc[u], oc[v]), rr, fill=False, color=color, lw=lw, ls=ls))
            ax.set_title(name, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
        srow = sc.loc[sc["scan_id"] == t["scan_id"]]
        orient = srow["orientation_in"].iloc[0] if len(srow) else "?"
        sz = float(srow["spacing_z"].iloc[0]) if len(srow) else float("nan")
        fig.suptitle(f"{dataset} {t['scan_id'][-24:]} | nốt {int(t['nodule_idx'])}: d = {2 * t['r_mm']:.1f} mm, "
                     f"lề hộp {t['dist_box_mm'] - t['r_mm']:.1f} mm, mô mềm vỏ {t['shell_soft_frac']:.2f}, "
                     f"hướng gốc {orient}, lát {sz:.2f} mm", fontsize=10)
        fig.tight_layout()
        p = qc_dir / f"{dataset}_{str(t['scan_id'])[-20:]}_n{int(t['nodule_idx'])}.png"
        with_retry(fig.savefig, p, dpi=90)
        plt.close(fig)
        paths.append(p)
        rows.append({"png": p.name, "scan_id": t["scan_id"], "nodule_idx": int(t["nodule_idx"]),
                     "diameter_mm": round(2 * float(t["r_mm"]), 3), "slack_mm": round(float(t["dist_box_mm"] - t["r_mm"]), 3),
                     "shell_soft_frac": t["shell_soft_frac"], "spacing_z": sz, "orientation_in": orient})
    if rows:
        pd.DataFrame(rows).to_csv(qc_dir / f"{dataset}_qc_index.csv", index=False)
    return paths


def write_manifest(out_dir: str | Path, split_path: str | Path | None) -> dict[str, Any]:
    """SHA-256 mọi `.npz` của `out_dir` + 3 CSV (thư mục tự chứa, không tham chiếu thư mục khác)."""
    from src.data.ct_utils import save_json_atomic

    out_dir = Path(out_dir)
    files = {p.name: with_retry(sha256_file, p) for p in sorted(out_dir.glob("*.npz"))}
    for name in ("scans.csv", "targets.csv", "ignored.csv"):
        if (out_dir / name).is_file():
            files[name] = with_retry(sha256_file, out_dir / name)
    man = {"created": dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), "preproc_version": c3.PREPROC_VERSION,
           "storage_dtype": "int16", "files": files}
    if split_path is not None and Path(split_path).is_file():
        js = json.loads(Path(split_path).read_text(encoding="utf-8"))
        man["split"] = {"path": Path(split_path).as_posix(), "sha256": sha256_file(split_path),
                        "content_sha256": js.get("content_sha256")}
    with_retry(save_json_atomic, out_dir / "manifest.json", man)
    return man


def verify_manifest(out_dir: str | Path) -> list[str]:
    """Danh sách tệp sai / thiếu SHA-256 so với `manifest.json` (rỗng = toàn vẹn)."""
    out_dir = Path(out_dir)
    man = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    return [n for n, h in man["files"].items()
            if not (out_dir / n).is_file() or with_retry(sha256_file, out_dir / n) != h]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Tiền xử lý thể tích 3D cho Detector SCPM-Net (SPECS §15.1)")
    p.add_argument("--dataset", required=True, choices=list(DATASETS),
                   help="luna16 (888 scan) | lidc (1.018 scan) | nsclc (66 ca) — mỗi bộ một thư mục độc lập")
    p.add_argument("--raw-dir", required=True,
                   help="Thư mục dữ liệu thô (LUNA16 gốc / LIDC-IDRI gốc / data/NSCLC-Radiogenomics)")
    p.add_argument("--out-dir", default=None, help="Mặc định data/detect_3d/<dataset>")
    p.add_argument("--splits", default=None, help="Tệp split Detector (mặc định data/splits/detect_<dataset>.json)")
    p.add_argument("--config", default=DEFAULT_CONFIG, help=f"Config tiền xử lý (mặc định {DEFAULT_CONFIG})")
    p.add_argument("--workers", type=int, default=2, help="Số tiến trình song song (mặc định 2, HDD)")
    p.add_argument("--limit", type=int, default=None, help="Chỉ xử lý N scan đầu (ưu tiên scan dương tính) để gỡ lỗi")
    p.add_argument("--qc-dir", default=None,
                   help="Thư mục ảnh QC 3 mặt cắt (mặc định qc.dir của config = reports/detect/qc; Colab: thư mục trên Drive)")
    return p


def build_luna_jobs(raw_dir: Path, cfg: dict, out_dir: Path, gk: dict) -> tuple[list[dict], pd.DataFrame, int]:
    lc = cfg["luna16"]
    index = pd.read_csv(lc["index_csv"], dtype={"series_uid": str, "patient_id": str})
    ann = read_luna_csv(resolve_raw_file(raw_dir, lc["annotations_csv"],
                                         ("evaluationScript/annotations/annotations.csv",)))
    exc = read_luna_csv(resolve_raw_file(raw_dir, lc["excluded_csv"], ("annotations_excluded.csv",)))
    by_ann = {k: g.to_dict("records") for k, g in ann.groupby("seriesuid")}
    by_exc = {k: g.to_dict("records") for k, g in exc.groupby("seriesuid")}
    index = index.assign(n_annotations=index["series_uid"].map(lambda s: len(by_ann.get(s, []))))
    jobs = []
    for r in index.sort_values(["n_annotations", "series_uid"], ascending=[False, True]).to_dict("records"):
        sid = str(r["series_uid"])
        jobs.append({"series_uid": sid, "scan_id": sid, "patient_id": str(r["patient_id"]),
                     "mhd_rel_path": str(r["mhd_rel_path"]), "raw_dir": str(raw_dir), "out_dir": str(out_dir),
                     "done_marker": str(out_dir / META_DIR / f"{sid}.json"), "geom_kwargs": gk,
                     "annotations": by_ann.get(sid, []), "excluded": by_exc.get(sid, []),
                     "excluded_default_diameter_mm": float(lc["excluded_default_diameter_mm"]),
                     "min_margin_mm": float(cfg["checks"]["min_box_margin_mm"])})
    return jobs, index, int(len(ann))


def build_lidc_jobs(raw_dir: Path, cfg: dict, out_dir: Path, gk: dict) -> tuple[list[dict], pd.DataFrame, dict[str, Any]]:
    """1.018 scan của `ct_scans.csv` + SEG hợp lệ của `seg_index.csv` (loại `label_anomaly`, P1-BUG1). Mọi scan đọc DICOM
    gốc và ghi `.npz` vào chính `out_dir`. Thứ tự: scan dương tính trước (ưu tiên scan ngoài LUNA16 — lát dày — để
    `--limit` nhỏ vẫn có ca lát dày cho QC), rồi scan âm tính."""
    lc = cfg["lidc"]
    ct = pd.read_csv(lc["ct_scans_csv"], dtype={"patient_id": str, "series_uid": str, "ct_rel_dir": str, "iop": str})
    seg = pd.read_csv(lc["seg_index_csv"], dtype={"patient_id": str, "ref_series_uid": str, "seg_rel_path": str,
                                                  "nodule_key": str})
    anomaly = seg["label_anomaly"].astype(str).str.lower().eq("true")
    info: dict[str, Any] = {"n_seg_files": int(len(seg)), "n_label_anomaly": int(anomaly.sum())}
    if bool(lc.get("exclude_label_anomaly", True)):
        seg = seg[~anomaly]
    min_readers = int(lc["min_readers"])
    by_scan = {uid: g[["seg_rel_path", "nodule_key", "nodule_num"]].to_dict("records")
               for uid, g in seg.groupby("ref_series_uid")}
    readers = seg.groupby(["ref_series_uid", "nodule_key"]).size()
    n_pos = (readers >= min_readers).groupby(level=0).sum()
    n_ign = (readers < min_readers).groupby(level=0).sum()
    index = ct.assign(n_annotations=ct["series_uid"].map(n_pos).fillna(0).astype(int),
                      n_ignored_expected=ct["series_uid"].map(n_ign).fillna(0).astype(int))
    info.update(n_seg_used=int(len(seg)), n_clusters=int(len(readers)),
                n_target_clusters=int((readers >= min_readers).sum()), n_ignored_clusters=int((readers < min_readers).sum()))
    jobs_pos, jobs_neg = [], []
    for r in index.sort_values(["n_annotations", "series_uid"], ascending=[False, True]).to_dict("records"):
        sid = str(r["series_uid"])
        job = {"series_uid": sid, "scan_id": sid, "patient_id": str(r["patient_id"]), "ct_rel_dir": str(r["ct_rel_dir"]),
               "seg_rows": by_scan.get(sid, []), "ct_iop": parse_iop(r["iop"]).tolist(),
               "ct_pixel_spacing": (float(r["pixel_spacing_y"]), float(r["pixel_spacing_x"])),
               "rows": int(r["rows"]), "cols": int(r["cols"]), "in_luna16": str(r.get("in_luna16")).lower() == "true",
               "n_annotations": int(r["n_annotations"]), "raw_dir": str(raw_dir), "out_dir": str(out_dir),
               "done_marker": str(out_dir / META_DIR / f"{sid}.json"), "geom_kwargs": gk,
               "clevel": float(lc["clevel"]), "min_readers": min_readers,
               "nonuniform_rel_tol": float(lc["nonuniform_rel_tol"]),
               "min_margin_mm": float(cfg["checks"]["min_box_margin_mm"])}
        (jobs_pos if r["n_annotations"] else jobs_neg).append(job)
    outside, inside = [j for j in jobs_pos if not j["in_luna16"]], [j for j in jobs_pos if j["in_luna16"]]
    k = min(len(outside), len(inside))
    pos = [j for pair in zip(outside, inside) for j in pair] + outside[k:] + inside[k:]
    jobs = pos + jobs_neg
    info.update(n_scans=len(jobs), n_in_luna16=sum(1 for j in jobs if j["in_luna16"]))
    return jobs, index, info


def build_nsclc_jobs(raw_dir: Path, cfg: dict, out_dir: Path, gk: dict) -> tuple[list[dict], pd.DataFrame]:
    from src.data.preprocess_nsclc import load_selected

    selected = load_selected(raw_dir / cfg["nsclc"]["selected_csv"])
    jobs = [{"series_uid": str(r["ref_ct_uid"]), "scan_id": str(r["patient_id"]), "patient_id": str(r["patient_id"]),
             "case": r, "raw_dir": str(raw_dir), "out_dir": str(out_dir),
             "done_marker": str(out_dir / META_DIR / f"{r['patient_id']}.json"), "geom_kwargs": gk,
             "min_margin_mm": float(cfg["checks"]["min_box_margin_mm"])} for r in selected.to_dict("records")]
    return jobs, selected


def lidc_expected_adjustment(out_dir: Path, jobs: list[dict], errors: pd.DataFrame) -> int:
    """Số nốt dương kỳ vọng phải trừ: nốt của scan bị loại vì lỗi DICOM gốc (lát không đều, lát trùng tọa độ z) + cụm
    `≥ 3` bác sĩ có đồng thuận rỗng (chuyển sang `ignored`, `reason = empty_consensus`)."""
    n = 0
    if len(errors) and "stage" in errors.columns:
        is_nonu, is_dup = raw_defect_masks(errors)
        skipped = set(errors.loc[is_nonu | is_dup, "series_uid"].astype(str))
        n += sum(j["n_annotations"] for j in jobs if j["series_uid"] in skipped)
    for j in jobs:
        mp = out_dir / META_DIR / f"{j['scan_id']}.json"
        if mp.is_file():
            meta = json.loads(mp.read_text(encoding="utf-8"))
            n += sum(1 for c in meta.get("clusters", []) if c.get("status") == "empty_consensus")
    return n


def main(argv: list[str] | None = None) -> int:
    from src.data.ct_utils import run_parallel, save_json_atomic

    args = build_parser().parse_args(argv)
    t0 = time.time()
    cfg = load_config(args.config)
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir or f"data/detect_3d/{args.dataset}")
    split_path = Path(args.splits or f"data/splits/detect_{args.dataset}.json")
    out_dir.mkdir(parents=True, exist_ok=True)
    gk = geometry_kwargs(cfg)
    heldout = load_heldout_sources(cfg)
    sources = {k: {"path": v["path"], "sha256": v["sha256"]} for k, v in heldout.items()}
    lidc_info: dict[str, Any] = {}
    if args.dataset == "lidc":
        jobs, index, lidc_info = build_lidc_jobs(raw_dir, cfg, out_dir, gk)
        for name in ("luna16", "lidc"):
            if name not in heldout:
                raise FileNotFoundError(f"thiếu {cfg['splits'][name + '_json']} (split Phase 5 cần để khóa val/test, Z2)")
        luna_js = json.loads(Path(cfg["splits"]["luna16_json"]).read_text(encoding="utf-8"))
        lidc_js = json.loads(Path(cfg["splits"]["lidc_json"]).read_text(encoding="utf-8"))
        split = build_detect_splits(index, luna_js, lidc_js, int(cfg["splits"]["seed"]), primary="lidc")
        note = ("Z2: khóa 100% BN val/test của lidc.json; BN train của lidc.json thuộc val/test của luna16.json → "
                "đúng tập đó; BN val/test còn lại của luna16.json giữ nguyên; phần còn lại chia theo patient_id")
        expected = {"scans": int(cfg["lidc"]["expected_scans"]), "targets": int(index["n_annotations"].sum())}
        series_of = dict(zip(index["series_uid"].astype(str), index["patient_id"].astype(str)))
    elif args.dataset == "luna16":
        jobs, index, n_ann = build_luna_jobs(raw_dir, cfg, out_dir, gk)
        if "luna16" not in heldout:
            raise FileNotFoundError(f"thiếu {cfg['splits']['luna16_json']} (split Phase 5 cần để khóa val/test, Z2)")
        luna_js = json.loads(Path(cfg["splits"]["luna16_json"]).read_text(encoding="utf-8"))
        lidc_p = Path(cfg["splits"]["lidc_json"])
        lidc_js = json.loads(lidc_p.read_text(encoding="utf-8")) if lidc_p.is_file() else None
        split = build_detect_splits(index, luna_js, lidc_js, int(cfg["splits"]["seed"]))
        note = ("Z2: khóa 100% BN val/test của luna16.json; BN train của luna16.json thuộc val/test của lidc.json → "
                "đúng tập đó; BN val/test còn lại của lidc.json giữ nguyên; phần còn lại chia theo patient_id")
        expected = {"scans": int(cfg["luna16"]["expected_scans"]), "targets": int(cfg["luna16"]["expected_nodules"])}
        series_of = dict(zip(index["series_uid"].astype(str), index["patient_id"].astype(str)))
    else:
        jobs, selected = build_nsclc_jobs(raw_dir, cfg, out_dir, gk)
        pids = sorted(selected["patient_id"].astype(str))
        split = {"train": [], "val": [], "test": pids, "patients": {"train": [], "val": [], "test": pids},
                 "assignment": {p: "external_test" for p in pids}, "seed": -1,
                 "stats": {"test": {"n_patients": len(pids), "n_scans": len(pids), "n_nodules": len(pids)}}}
        note = "Tập kiểm định ngoại viện: toàn bộ 66 ca ở test (SPECS §10.3, Z2)"
        expected = {"scans": int(cfg["nsclc"]["expected_cases"]), "targets": int(cfg["nsclc"]["expected_cases"])}
        series_of = dict(zip(selected["ref_ct_uid"].astype(str), selected["patient_id"].astype(str)))
    split_payload = write_split_file(split_path, split, args.dataset, sources, note)
    if args.dataset in ("luna16", "lidc"):
        leakage = leakage_report(split_payload, series_of, heldout)
    else:
        from src.data.preprocess_nsclc import find_ct_index, independence_check

        ind = independence_check(selected, find_ct_index(cfg))
        leakage = {"independence_vs_lidc_index": ind, "ok": bool(ind.get("ok"))}
    if args.limit:
        jobs = jobs[: int(args.limit)]
    print(f"[preprocess_3d] {args.dataset}: {len(jobs)} scan → {out_dir} | split {split_path} "
          f"({', '.join(f'{k}={len(split_payload[k])}' for k in SPLITS)})", flush=True)
    n_done = sum(1 for j in jobs if Path(j["done_marker"]).exists())
    print(f"[preprocess_3d] resume: đã xong {n_done}/{len(jobs)}, còn lại {len(jobs) - n_done} scan "
          f"(workers={int(args.workers)})", flush=True)
    fn = {"luna16": process_luna16_scan, "lidc": process_lidc_scan, "nsclc": process_nsclc_case}[args.dataset]
    run = run_parallel(fn, jobs, int(args.workers), out_dir / "errors.csv", desc=f"preprocess_3d {args.dataset}")
    split_of = {sid: k for k in SPLITS for sid in split_payload[k]}     # scan_id → split
    frames = merge_outputs(out_dir, [j["scan_id"] for j in jobs], split_of)
    err_p = out_dir / "errors.csv"
    errors = pd.read_csv(err_p) if err_p.is_file() and err_p.stat().st_size else pd.DataFrame()
    if args.limit:   # chạy gỡ lỗi: kỳ vọng theo đúng các scan đã chọn
        n_t = (sum(len(j["annotations"]) for j in jobs) if args.dataset == "luna16"
               else sum(j["n_annotations"] for j in jobs) if args.dataset == "lidc" else len(jobs))
        expected = {"scans": len(jobs), "targets": int(n_t)}
    if args.dataset == "lidc":
        expected["targets"] -= lidc_expected_adjustment(out_dir, jobs, errors)
    if not args.limit and args.dataset in ("luna16", "lidc"):
        # split chỉ giữ scan thực sự có .npz (lỗi DICOM gốc → excluded_raw_defects), ghi lại TRƯỚC write_manifest
        restricted = restrict_split_to_scans(split_payload, index, frames["scans"]["scan_id"].astype(str), errors)
        if restricted is not None:
            split_payload = write_split_file(split_path, restricted, args.dataset, sources, note)
            leakage = leakage_report(split_payload, series_of, heldout)
            print(f"[preprocess_3d] split lọc lại: bỏ {len(restricted['excluded_raw_defects'])} scan lỗi DICOM gốc"
                  f" + {len(restricted['excluded_other'])} scan lỗi khác → "
                  f"{', '.join(f'{k}={len(split_payload[k])}' for k in SPLITS)}", flush=True)
    checks = run_checks(frames, errors, expected, leakage, float(cfg["checks"]["min_box_margin_mm"]),
                        float(cfg["checks"]["roundtrip_tol_mm"]))
    qc_dir = Path(args.qc_dir or cfg["qc"]["dir"])
    qc = save_qc_figures(out_dir, frames, qc_dir, args.dataset, int(cfg["qc"]["n_cases"]),
                         tuple(float(v) for v in cfg["qc"].get("display_window", c3.HU_WINDOW)))
    man = write_manifest(out_dir, split_path)
    summary = {
        "dataset": args.dataset, "created": dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "raw_dir": raw_dir.as_posix(), "out_dir": out_dir.as_posix(), "config": Path(args.config).as_posix(),
        "geometry": {k: list(v) if isinstance(v, tuple) else v for k, v in gk.items()},
        "limit": args.limit, "run": {k: v for k, v in run.items() if k != "results"} if isinstance(run, dict) else None,
        "split": {"path": split_path.as_posix(), "content_sha256": split_payload["content_sha256"],
                  "stats": split_payload.get("stats"), "assignment_counts": split_payload.get("assignment_counts"),
                  "n_excluded_raw_defects": len(split_payload.get("excluded_raw_defects", [])),
                  "n_excluded_other": len(split_payload.get("excluded_other", []))},
        "preproc_version": c3.PREPROC_VERSION, "storage_dtype": "int16", "qc_dir": qc_dir.as_posix(),
        "checks": checks, "qc_figures": [p.as_posix() for p in qc], "n_manifest_files": len(man["files"]),
        "n_skipped_nonuniform": checks["1_counts_errors"]["n_skipped_nonuniform"],
        "n_skipped_duplicate_z": checks["1_counts_errors"]["n_skipped_duplicate_z"],
        "lidc": ({**lidc_info, "n_npz": int(len(frames["scans"])),
                  "n_empty_consensus": int((frames["ignored"]["reason"] == "empty_consensus").sum())}
                 if args.dataset == "lidc" else None),
        "seconds": round(time.time() - t0, 1),
    }
    save_json_atomic(out_dir / "preprocess_3d_summary.json", summary)
    for k in ("1_counts_errors", "2_no_truncation", "3_roundtrip", "4_no_leakage"):
        print(f"  [{'ĐẠT' if checks[k].get('ok') else 'TRƯỢT'}] kiểm tra {k}", flush=True)
    print(f"  → {out_dir / 'preprocess_3d_summary.json'} | QC {len(qc)} ảnh ở {qc_dir.as_posix()}", flush=True)
    if args.limit:
        return 0
    return 0 if checks["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
