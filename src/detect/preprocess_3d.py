"""Tiền xử lý thể tích 3D cho Detector `SCPM-Net` — SPECS §15.1, OPEN_ISSUES `Z2`, `Z3`, `Z4`, `Z8`.

Mỗi scan → `<out-dir>/<scan_id>.npz` (nén) gồm `vol_u8` (`uint8 [0, 255]` = cửa sổ `[-1000, 400] HU`, lưới `1 mm³`, đã
cắt hộp bao 2 lá phổi + lề 20 mm, không zero-out mô mềm) và hình học `orig_shape_zyx`, `orig_spacing_zyx`,
`resampled_shape_zyx`, `crop_zyx` (`[z0, z1, y0, y1, x0, x1]`), `origin_xyz`, `direction`, `spacing_1mm` để khứ hồi
tọa độ (`src.detect.coords_3d`). `scan_id` = `series_uid` (LUNA16) hoặc `PatientID` (NSCLC, 1 CT/BN).

- `luna16` (888 scan): `.mhd` đọc bằng SimpleITK (`<raw>/<mhd_rel_path>` từ `data/index/luna16_scans.csv`); nhãn dương từ
  `annotations.csv` (1.186 nốt, `r* = d/2`), vùng bỏ qua từ `annotations_excluded.csv` (`diameter < 0 → 10 mm` như
  `noduleCADEvaluationLUNA16.py`). Split `detect_luna16.json` (`Z2`): khóa 100% BN `val`/`test` của `luna16.json`; BN
  `train` của `luna16.json` thuộc `val`/`test` của `lidc.json` bị đưa sang đúng `val`/`test` đó (0 trùng với CAAF-ResUNet
  LIDC); BN `val`/`test` của `lidc.json` chưa gán → giữ nguyên; phần còn lại (scan âm tính) chia theo `patient_id`
  (seed 42, tỷ lệ BN của `luna16.json`). Danh sách được khóa bằng `content_sha256` + `manifest.json`.
- `nsclc` (66 ca, chỉ `test`): CT DICOM + SEG khối u người vẽ (gọi lại hàm đọc đã đóng băng của `preprocess_lidc`, như
  `preprocess_nsclc`); tâm 3D = trọng tâm mặt nạ, `r* = d_2D / 2` (đường kính hình tròn cùng diện tích lát lớn nhất).

Đầu ra cạnh các `.npz`: `meta/<scan_id>.json` (đánh dấu xong → resume), `scans.csv`, `targets.csv`, `ignored.csv`,
`errors.csv`, `preprocess_3d_summary.json` (4 kiểm tra bắt buộc §15.1, mã thoát 1 nếu trượt khi chạy đủ), `manifest.json`
(SHA-256 mọi tệp) và ảnh QC 3 mặt cắt trực giao ở `reports/detect/qc/`.

    uv run python -m src.detect.preprocess_3d --dataset luna16 --raw-dir D:/.../LUNA16 --out-dir data/detect_3d/luna16 \
        [--splits data/splits/detect_luna16.json] [--config configs/detect/preprocess_3d.yaml] [--workers 2] [--limit 3]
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

DATASETS = ("luna16", "nsclc")
DEFAULT_CONFIG = "configs/detect/preprocess_3d.yaml"
META_DIR = "meta"
SPLITS = ("train", "val", "test")
TARGET_COLUMNS = [
    "dataset", "scan_id", "patient_id", "split", "nodule_idx", "z", "y", "x", "r_mm", "diameter_mm",
    "world_x", "world_y", "world_z", "orig_z", "orig_y", "orig_x", "dist_box_mm", "dist_box_all_mm", "margin_ok",
    "roundtrip_err_mm", "world_err_mm", "shell_soft_frac",
]
IGNORED_COLUMNS = ["dataset", "scan_id", "patient_id", "split", "z", "y", "x", "r_mm", "diameter_mm",
                   "world_x", "world_y", "world_z"]
SCAN_COLUMNS = [
    "dataset", "scan_id", "patient_id", "split", "orientation_in", "lung_crop_fallback", "air_liters",
    "z0", "z1", "y0", "y1", "x0", "x1", "crop_d", "crop_h", "crop_w", "orig_d", "orig_h", "orig_w",
    "spacing_z", "spacing_y", "spacing_x", "n_targets", "n_ignored", "npz_mb", "seconds",
]
ID_DTYPES = {"scan_id": str, "patient_id": str, "split": str, "dataset": str}
SHELL_INNER_MM, SHELL_OUTER_MM = 2.0, 6.0     # vỏ cầu quanh nốt để ước lượng "dính thành ngực" cho QC
SOFT_TISSUE_HU = -500.0


# ---------------------------------------------------------------------------
# Tiện ích
# ---------------------------------------------------------------------------
def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def geometry_kwargs(cfg: dict) -> dict[str, Any]:
    g = cfg["geometry"]
    return {"spacing_mm": float(g["spacing_mm"]), "hu_floor": float(g["hu_floor"]),
            "hu_window": tuple(float(v) for v in g["hu_window"]), "pad_value": float(g["pad_value_hu"]),
            "margin_mm": float(g["margin_mm"]), "air_hu": tuple(float(v) for v in g["air_hu"]),
            "min_air_liters": float(g["min_air_liters"])}


def shell_soft_fraction(vol_u8: np.ndarray, center_zyx, r_mm: float, window=c3.HU_WINDOW) -> float:
    """Tỷ lệ voxel mô mềm (`HU > -500`) trong vỏ cầu `[r + 2, r + 6] mm` quanh nốt — chỉ số "sát màng phổi" cho QC."""
    c = np.asarray(center_zyx, np.float64)
    ro = float(r_mm) + SHELL_OUTER_MM
    lo = np.maximum(np.floor(c - ro).astype(int), 0)
    hi = np.minimum(np.ceil(c + ro).astype(int) + 1, vol_u8.shape)
    if np.any(hi <= lo):
        return float("nan")
    sub = vol_u8[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    zz, yy, xx = np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij")
    d = np.sqrt((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2)
    shell = (d >= float(r_mm) + SHELL_INNER_MM) & (d <= ro)
    if not shell.any():
        return float("nan")
    return float((c3.uint8_to_hu(sub[shell], window) > SOFT_TISSUE_HU).mean())


def _target_row(dataset, scan_id, patient_id, k, crop, r, diam, world, orig, geom: c3.Geometry3D, vol_u8,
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
        "shell_soft_frac": round(shell_soft_fraction(vol_u8, crop, r), 4),
    }


def save_scan(out_dir: Path, scan_id: str, pre: c3.Preprocessed3D, meta: dict) -> dict:
    """Ghi `<scan_id>.npz` (atomic, nén) rồi `meta/<scan_id>.json` (tệp đánh dấu xong cho resume)."""
    from src.data.ct_utils import save_json_atomic, save_npz_atomic

    npz = out_dir / f"{scan_id}.npz"
    save_npz_atomic(npz, compress=True, vol_u8=pre.vol_u8, **pre.geometry.to_npz_fields(),
                    lung_crop_fallback=np.asarray(pre.lung_box.fallback))
    z0, z1, y0, y1, x0, x1 = pre.geometry.crop_zyx
    od, oh, ow = pre.geometry.orig_shape_zyx
    sz, sy, sx = pre.geometry.orig_spacing_zyx
    scan = {"scan_id": scan_id, "orientation_in": pre.orientation_in, "lung_crop_fallback": bool(pre.lung_box.fallback),
            "air_liters": round(pre.lung_box.air_liters, 4), "z0": z0, "z1": z1, "y0": y0, "y1": y1, "x0": x0, "x1": x1,
            "crop_d": z1 - z0, "crop_h": y1 - y0, "crop_w": x1 - x0, "orig_d": od, "orig_h": oh, "orig_w": ow,
            "spacing_z": sz, "spacing_y": sy, "spacing_x": sx, "npz_mb": round(npz.stat().st_size / 2 ** 20, 3)}
    meta = {**meta, "scan": {**meta.get("scan", {}), **scan}}
    save_json_atomic(out_dir / META_DIR / f"{scan_id}.json", meta)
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
    img = sitk.ReadImage(str(Path(job["raw_dir"]) / job["mhd_rel_path"]))
    pre = c3.preprocess_sitk_image(img, **job["geom_kwargs"])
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
                                   pre.vol_u8, job["min_margin_mm"], rt_err, w_err))
    for a in job["excluded"]:
        world = np.array([a["coordX"], a["coordY"], a["coordZ"]], np.float64)
        d = float(a["diameter_mm"])
        d = d if d > 0 else float(job["excluded_default_diameter_mm"])
        crop = geom.world_to_crop(world)
        ignored.append({"dataset": "luna16", "scan_id": job["scan_id"], "patient_id": job["patient_id"], "split": "",
                        "z": float(crop[0]), "y": float(crop[1]), "x": float(crop[2]), "r_mm": d / 2.0,
                        "diameter_mm": float(a["diameter_mm"]), "world_x": float(world[0]),
                        "world_y": float(world[1]), "world_z": float(world[2])})
    meta = {"dataset": "luna16", "scan_id": job["scan_id"], "patient_id": job["patient_id"], "targets": targets,
            "ignored": ignored, "scan": {"seconds": round(time.time() - t0, 2)}}
    return save_scan(out_dir, job["scan_id"], pre, meta)


# ---------------------------------------------------------------------------
# NSCLC
# ---------------------------------------------------------------------------
def ct_volume_to_sitk(vol_zyx: np.ndarray, spacing_zyx, z_pos, ipp_xy, iop) -> sitk.Image:
    """Dựng ảnh SimpleITK từ `preprocess_lidc.CTVolume` (lát sắp theo z tăng dần): origin = IPP lát đầu, direction =
    `[cosin hàng, cosin cột, hướng chồng lát]`, spacing z = khoảng cách IPP đầu–cuối / (N − 1)."""
    img = sitk.GetImageFromArray(np.ascontiguousarray(vol_zyx))
    iop = np.asarray(iop, np.float64)
    row, col = iop[:3], iop[3:]
    first = np.array([ipp_xy[0][0], ipp_xy[0][1], z_pos[0]], np.float64)
    if len(z_pos) > 1:
        last = np.array([ipp_xy[-1][0], ipp_xy[-1][1], z_pos[-1]], np.float64)
        normal = (last - first) / np.linalg.norm(last - first)
        sz = float(np.linalg.norm(last - first)) / (len(z_pos) - 1)
    else:
        normal, sz = np.cross(row, col), float(spacing_zyx[0])
    img.SetSpacing((float(spacing_zyx[2]), float(spacing_zyx[1]), sz))
    img.SetOrigin(tuple(first))
    img.SetDirection(tuple(np.stack([row, col, normal], axis=1).ravel()))
    return img


def process_nsclc_case(job: dict) -> dict:
    """Một ca NSCLC: CT + SEG khối u → `.npz` + 1 nhãn dương (trọng tâm 3D, `r* = d_2D / 2`)."""
    from src.data.ct_utils import StageError, compute_nodule_diameters
    from src.data.preprocess_lidc import lidc_reader_slices, read_ct_series, read_seg_frames
    from src.data.preprocess_nsclc import find_seg_file

    t0 = time.time()
    raw = Path(job["raw_dir"])
    row = job["case"]
    pid, ct_uid = str(row["patient_id"]), str(row["ref_ct_uid"])
    ct = read_ct_series(raw / "CT" / f"{pid}__{ct_uid}")
    slices = lidc_reader_slices(read_seg_frames(find_seg_file(raw, row)), ct)
    if not slices:
        raise StageError("seg_map", "mặt nạ rỗng sau khi ánh xạ lên lưới CT")
    cmask = np.zeros(ct.vol_zyx.shape, dtype=np.uint8)
    for k, m in slices.items():
        cmask[k] = m
    img = ct_volume_to_sitk(ct.vol_zyx, ct.spacing_zyx, ct.z_pos, ct.ipp_xy, ct.iop)
    mimg = sitk.GetImageFromArray(cmask)
    mimg.CopyInformation(img)
    pre = c3.preprocess_sitk_image(img, **job["geom_kwargs"])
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
    target = _target_row("nsclc", pid, pid, 0, crop, d2 / 2.0, d2, world, orig, geom, pre.vol_u8,
                         job["min_margin_mm"], rt_err, w_err)
    meta = {"dataset": "nsclc", "scan_id": pid, "patient_id": pid, "series_uid": ct_uid, "targets": [target],
            "ignored": [], "scan": {"seconds": round(time.time() - t0, 2)}}
    return save_scan(Path(job["out_dir"]), pid, pre, meta)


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


def build_detect_splits(scans: pd.DataFrame, luna_split: dict, lidc_split: dict | None, seed: int = 42) -> dict:
    """Split của Detector theo `patient_id` (Z2). `scans` cần cột `series_uid`, `patient_id`, `n_annotations`.

    Thứ tự ưu tiên: (1) BN `val`/`test` của `luna16.json` giữ nguyên; (2) BN `train` của `luna16.json` → `train`, trừ BN
    thuộc `val`/`test` của `lidc.json` (đưa sang đúng tập đó); (3) BN `val`/`test` của `lidc.json` còn lại → giữ nguyên;
    (4) phần còn lại (scan âm tính / BN ngoài Phase 5) chia ngẫu nhiên seed `seed` theo tỷ lệ BN của `luna16.json`.
    """
    luna = split_patients(luna_split)
    lidc = split_patients(lidc_split) if lidc_split else {k: set() for k in SPLITS}
    patients = sorted(set(scans["patient_id"].astype(str)))
    reason: dict[str, str] = {}
    assign: dict[str, str] = {}
    for p in patients:
        if p in luna["val"] or p in luna["test"]:
            s = "val" if p in luna["val"] else "test"
            assign[p], reason[p] = s, f"luna16_{s}"
        elif p in luna["train"]:
            if p in lidc["val"] or p in lidc["test"]:
                s = "val" if p in lidc["val"] else "test"
                assign[p], reason[p] = s, f"lidc_{s}_guard"
            else:
                assign[p], reason[p] = "train", "luna16_train"
        elif p in lidc["val"] or p in lidc["test"]:
            s = "val" if p in lidc["val"] else "test"
            assign[p], reason[p] = s, f"lidc_{s}"
    rest = [p for p in patients if p not in assign]
    n_ref = {k: len(luna[k]) for k in SPLITS}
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
            "assignment_counts": reasons, "seed": int(seed)}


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
        meta = json.loads(mp.read_text(encoding="utf-8"))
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


def run_checks(frames: dict[str, pd.DataFrame], errors: pd.DataFrame, expected: dict[str, int], leakage: dict,
               min_margin_mm: float, tol_mm: float) -> dict[str, Any]:
    """4 kiểm tra bắt buộc §15.1 (mỗi mục có `ok`)."""
    sc, tg = frames["scans"], frames["targets"]
    c1 = {"n_scans": int(len(sc)), "expected_scans": int(expected["scans"]), "n_targets": int(len(tg)),
          "expected_targets": int(expected["targets"]), "n_errors": int(len(errors)),
          "n_lung_crop_fallback": int(sc["lung_crop_fallback"].astype(bool).sum()) if len(sc) else 0,
          "fallback_scans": sc.loc[sc["lung_crop_fallback"].astype(bool), "scan_id"].tolist() if len(sc) else []}
    c1["ok"] = (c1["n_scans"] == c1["expected_scans"] and c1["n_targets"] == c1["expected_targets"]
                and c1["n_errors"] == 0)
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
    order = t.sort_values(["r_mm", "scan_id"]).index.to_numpy()
    add(order[np.linspace(0, len(order) - 1, num=min(n, len(order))).round().astype(int)])
    return picks


def save_qc_figures(out_dir: str | Path, frames: dict[str, pd.DataFrame], qc_dir: str | Path, dataset: str,
                    n: int = 12) -> list[Path]:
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
    for i in pick_qc_targets(tg, sc, n):
        t = tg.loc[i]
        vol = np.load(out_dir / f"{t['scan_id']}.npz")["vol_u8"]
        c = np.clip(np.rint([t["z"], t["y"], t["x"]]).astype(int), 0, np.asarray(vol.shape) - 1)
        same = tg[tg["scan_id"] == t["scan_id"]]
        ign = ig[ig["scan_id"] == t["scan_id"]] if len(ig) else ig
        fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
        planes = [("axial z=%d" % c[0], vol[c[0]], 0, (2, 1)), ("coronal y=%d" % c[1], vol[:, c[1], :], 1, (2, 0)),
                  ("sagittal x=%d" % c[2], vol[:, :, c[2]], 2, (1, 0))]
        for ax, (name, img, axis, (u, v)) in zip(axes, planes):
            ax.imshow(img, cmap="gray", vmin=0, vmax=255, origin="upper" if axis == 0 else "lower")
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
        orient = sc.loc[sc["scan_id"] == t["scan_id"], "orientation_in"]
        fig.suptitle(f"{dataset} {t['scan_id'][-24:]} | nốt {int(t['nodule_idx'])}: d = {2 * t['r_mm']:.1f} mm, "
                     f"lề hộp {t['dist_box_mm'] - t['r_mm']:.1f} mm, mô mềm vỏ {t['shell_soft_frac']:.2f}, "
                     f"hướng gốc {orient.iloc[0] if len(orient) else '?'}", fontsize=10)
        fig.tight_layout()
        p = qc_dir / f"{dataset}_{str(t['scan_id'])[-20:]}_n{int(t['nodule_idx'])}.png"
        fig.savefig(p, dpi=90)
        plt.close(fig)
        paths.append(p)
        rows.append({"png": p.name, "scan_id": t["scan_id"], "nodule_idx": int(t["nodule_idx"]),
                     "diameter_mm": round(2 * float(t["r_mm"]), 3), "slack_mm": round(float(t["dist_box_mm"] - t["r_mm"]), 3),
                     "shell_soft_frac": t["shell_soft_frac"]})
    if rows:
        pd.DataFrame(rows).to_csv(qc_dir / f"{dataset}_qc_index.csv", index=False)
    return paths


def write_manifest(out_dir: str | Path, split_path: str | Path | None) -> dict[str, Any]:
    from src.data.ct_utils import save_json_atomic

    out_dir = Path(out_dir)
    files = {p.name: sha256_file(p) for p in sorted(out_dir.glob("*.npz"))}
    for name in ("scans.csv", "targets.csv", "ignored.csv"):
        if (out_dir / name).is_file():
            files[name] = sha256_file(out_dir / name)
    man = {"created": dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), "preproc_version": c3.PREPROC_VERSION,
           "files": files}
    if split_path is not None and Path(split_path).is_file():
        js = json.loads(Path(split_path).read_text(encoding="utf-8"))
        man["split"] = {"path": Path(split_path).as_posix(), "sha256": sha256_file(split_path),
                        "content_sha256": js.get("content_sha256")}
    save_json_atomic(out_dir / "manifest.json", man)
    return man


def verify_manifest(out_dir: str | Path) -> list[str]:
    """Danh sách tệp sai / thiếu SHA-256 so với `manifest.json` (rỗng = toàn vẹn)."""
    out_dir = Path(out_dir)
    man = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    return [n for n, h in man["files"].items() if not (out_dir / n).is_file() or sha256_file(out_dir / n) != h]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Tiền xử lý thể tích 3D cho Detector SCPM-Net (SPECS §15.1)")
    p.add_argument("--dataset", required=True, choices=list(DATASETS), help="luna16 (888 scan) | nsclc (66 ca)")
    p.add_argument("--raw-dir", required=True, help="Thư mục dữ liệu thô (LUNA16 gốc / data/NSCLC-Radiogenomics)")
    p.add_argument("--out-dir", default=None, help="Mặc định data/detect_3d/<dataset>")
    p.add_argument("--splits", default=None, help="Tệp split Detector (mặc định data/splits/detect_<dataset>.json)")
    p.add_argument("--config", default=DEFAULT_CONFIG, help=f"Config tiền xử lý (mặc định {DEFAULT_CONFIG})")
    p.add_argument("--workers", type=int, default=2, help="Số tiến trình song song (mặc định 2, HDD)")
    p.add_argument("--limit", type=int, default=None, help="Chỉ xử lý N scan đầu (ưu tiên scan dương tính) để gỡ lỗi")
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


def build_nsclc_jobs(raw_dir: Path, cfg: dict, out_dir: Path, gk: dict) -> tuple[list[dict], pd.DataFrame]:
    from src.data.preprocess_nsclc import load_selected

    selected = load_selected(raw_dir / cfg["nsclc"]["selected_csv"])
    jobs = [{"series_uid": str(r["ref_ct_uid"]), "scan_id": str(r["patient_id"]), "patient_id": str(r["patient_id"]),
             "case": r, "raw_dir": str(raw_dir), "out_dir": str(out_dir),
             "done_marker": str(out_dir / META_DIR / f"{r['patient_id']}.json"), "geom_kwargs": gk,
             "min_margin_mm": float(cfg["checks"]["min_box_margin_mm"])} for r in selected.to_dict("records")]
    return jobs, selected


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
    if args.dataset == "luna16":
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
    if args.dataset == "luna16":
        leakage = leakage_report(split_payload, series_of, heldout)
    else:
        from src.data.preprocess_nsclc import find_ct_index, independence_check

        ind = independence_check(selected, find_ct_index(cfg))
        leakage = {"independence_vs_lidc_index": ind, "ok": bool(ind.get("ok"))}
    if args.limit:
        jobs = jobs[: int(args.limit)]
    print(f"[preprocess_3d] {args.dataset}: {len(jobs)} scan → {out_dir} | split {split_path} "
          f"({', '.join(f'{k}={len(split_payload[k])}' for k in SPLITS)})", flush=True)
    fn = process_luna16_scan if args.dataset == "luna16" else process_nsclc_case
    run = run_parallel(fn, jobs, int(args.workers), out_dir / "errors.csv", desc=f"preprocess_3d {args.dataset}")
    split_of = {sid: k for k in SPLITS for sid in split_payload[k]}     # scan_id → split
    frames = merge_outputs(out_dir, [j["scan_id"] for j in jobs], split_of)
    err_p = out_dir / "errors.csv"
    errors = pd.read_csv(err_p) if err_p.is_file() and err_p.stat().st_size else pd.DataFrame()
    if args.limit:   # chạy gỡ lỗi: kỳ vọng theo đúng các scan đã chọn
        n_t = sum(len(j["annotations"]) for j in jobs) if args.dataset == "luna16" else len(jobs)
        expected = {"scans": len(jobs), "targets": int(n_t)}
    checks = run_checks(frames, errors, expected, leakage, float(cfg["checks"]["min_box_margin_mm"]),
                        float(cfg["checks"]["roundtrip_tol_mm"]))
    qc = save_qc_figures(out_dir, frames, cfg["qc"]["dir"], args.dataset, int(cfg["qc"]["n_cases"]))
    man = write_manifest(out_dir, split_path)
    summary = {
        "dataset": args.dataset, "created": dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "raw_dir": raw_dir.as_posix(), "out_dir": out_dir.as_posix(), "config": Path(args.config).as_posix(),
        "geometry": {k: list(v) if isinstance(v, tuple) else v for k, v in gk.items()},
        "limit": args.limit, "run": {k: v for k, v in run.items() if k != "results"} if isinstance(run, dict) else None,
        "split": {"path": split_path.as_posix(), "content_sha256": split_payload["content_sha256"],
                  "stats": split_payload.get("stats"), "assignment_counts": split_payload.get("assignment_counts")},
        "checks": checks, "qc_figures": [p.as_posix() for p in qc], "n_manifest_files": len(man["files"]),
        "seconds": round(time.time() - t0, 1),
    }
    save_json_atomic(out_dir / "preprocess_3d_summary.json", summary)
    for k in ("1_counts_errors", "2_no_truncation", "3_roundtrip", "4_no_leakage"):
        print(f"  [{'ĐẠT' if checks[k].get('ok') else 'TRƯỢT'}] kiểm tra {k}", flush=True)
    print(f"  → {out_dir / 'preprocess_3d_summary.json'} | QC {len(qc)} ảnh ở {cfg['qc']['dir']}", flush=True)
    if args.limit:
        return 0
    return 0 if checks["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
