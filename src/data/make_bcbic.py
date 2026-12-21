"""Phase 18B — Tái hiện giao thức cắt dịch tâm (BCBIC) của bài tiền nhiệm [12] trên LUNA16 — SPECS §18B.

[12] = Lai, K.D.; Le, T.H.; Nguyen, T.T., VNU J. Sci. Comput. Sci. Commun. Eng. 41(1), 2025, §4.1.3, Figure 11,
Eq. 7: mỗi nốt của `annotations.csv` lấy 1 lát, cắt 10 bản 64×64 quanh tâm annotation dịch ngẫu nhiên theo phân
phối đều rời rạc sao cho nốt vẫn nằm trong khung. Bài không công bố mã nguồn; mọi điểm không viết rõ được chốt
`[A]` ở `OPEN_ISSUES.md` W1–W7 và `configs/bcbic/luna16_bcbic.yaml`.

CT `.mhd` + DICOM-SEG gốc được đọc lại và mask đồng thuận dựng bằng chính các hàm đóng băng của Phase 5 (chỉ
import, không sửa). Mỗi scan đồng thời được **kiểm khứ hồi**: cắt lại theo đúng quy tắc Phase 5 phải trùng từng
bit `<src-interim-dir>/by_scan/<uid>/patches.npz`, nếu không scan bị ghi lỗi (`stage = roundtrip`).

Đầu ra (cùng định dạng Phase 5, đọc trực tiếp bởi `make_splits` / `pack_h5`):
    <out_dir>/{patches_hu.npy, masks.npy, patches.csv, match_report.csv, errors.csv, bcbic_summary.json,
               qc_crops.png}
    + by_scan/<series_uid>/{patches.npz, meta.csv, match.csv, summary.json, _DONE}   (resume theo _DONE)

    uv run python -m src.data.make_bcbic --raw-dir D:/.../LUNA16 --lidc-dir D:/.../LIDC-IDRI --index-dir data/index \
        --src-interim-dir data/interim/luna16 --out-dir data/interim/luna16_bcbic \
        --config configs/data.yaml --bcbic-config configs/bcbic/luna16_bcbic.yaml [--workers 2] [--limit 3]

`patch_id = <patient>_sNN_nNN_zNNN_cK` (K = 0..n_crops−1); `src_patch_id` bỏ hậu tố `_cK` (= `patch_id` Phase 5
của lát gốc) để gom 10 bản cùng lát khi thống kê (W7).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
import zlib
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import ndimage

from src.data.ct_utils import (
    StageError,
    compute_nodule_diameters,
    compute_patch_morphology,
    crop_patch,
    floor_hu,
    run_parallel,
    save_json_atomic,
)
from src.data.make_splits import make_splits
from src.data.preprocess_lidc import DONE, extract_scan_patches, merge_by_scan, save_scan_outputs
from src.data.preprocess_luna16 import MATCH_COLUMNS, build_jobs, build_luna_clusters, match_clusters
from src.utils import load_config

BCBIC_KEYS = (
    "n_crops", "crop_size", "slice_rule", "center_rule", "margin_px", "max_tries",
    "distinct_offsets", "include_centered", "seed",
)
BCBIC_COLUMNS = [
    "src_patch_id", "crop_k", "dx", "dy", "m_px", "r_px", "z_ann", "z_shift", "ann_cx", "ann_cy", "ann_dist_px",
    "n_reject_outside", "n_reject_dup", "fallback", "repeat", "fully_inside",
]
# [12] Table 1: số mẫu theo nhóm đường kính (< 5 mm, 5–<10 mm, ≥ 10 mm), tổng 11.847 — chỉ để đối chiếu, không ép khớp.
REF12_SIZE_GROUPS = {"lt5": 2700, "5to10": 6330, "ge10": 2817}
ID_DTYPES = {"patch_id": str, "patient_id": str, "series_uid": str, "src_patch_id": str, "nodule_key": str}


# ---------------------------------------------------------------------------
# Tham số
# ---------------------------------------------------------------------------
def load_bcbic_config(path: str | Path) -> dict:
    """Đọc khối `bcbic` (đủ đúng 9 khóa); chỉ chấp nhận các quy tắc đã khóa ở SPECS §18B.1."""
    cfg = load_config(path)
    if set(cfg) != {"bcbic"}:
        raise KeyError(f"{path}: chỉ được có khối `bcbic`, nhận {sorted(cfg)}")
    b = dict(cfg["bcbic"])
    missing, unknown = set(BCBIC_KEYS) - set(b), set(b) - set(BCBIC_KEYS)
    if missing or unknown:
        raise KeyError(f"{path}: thiếu khóa {sorted(missing)}, khóa lạ {sorted(unknown)}")
    if b["slice_rule"] != "ann_center" or b["center_rule"] != "ann":
        raise ValueError("chỉ hỗ trợ slice_rule = ann_center (W1) và center_rule = ann (W2)")
    for key in ("n_crops", "crop_size", "max_tries"):
        if not isinstance(b[key], int) or b[key] < 1:
            raise ValueError(f"bcbic.{key} phải là số nguyên ≥ 1, nhận {b[key]!r}")
    if b["crop_size"] % 2 or b["crop_size"] < 8:
        raise ValueError(f"bcbic.crop_size phải chẵn và ≥ 8, nhận {b['crop_size']}")
    if not isinstance(b["margin_px"], int) or b["margin_px"] < 0:
        raise ValueError(f"bcbic.margin_px phải là số nguyên ≥ 0, nhận {b['margin_px']!r}")
    for key in ("distinct_offsets", "include_centered"):
        if not isinstance(b[key], bool):
            raise ValueError(f"bcbic.{key} phải là bool, nhận {b[key]!r}")
    if not isinstance(b["seed"], int):
        raise ValueError(f"bcbic.seed phải là số nguyên, nhận {b['seed']!r}")
    return b


# ---------------------------------------------------------------------------
# Thuật toán (thuần numpy — kiểm thử được không cần SimpleITK)
# ---------------------------------------------------------------------------
def radius_px(diameter_mm: float, spacing_x: float, spacing_y: float) -> int:
    """`r_px = ceil(D / (2·min(s_x, s_y)))` — bán kính nốt theo pixel mặt phẳng trục (W3)."""
    if not diameter_mm > 0:
        raise ValueError(f"diameter_mm phải > 0, nhận {diameter_mm}")
    return int(math.ceil(float(diameter_mm) / (2.0 * min(float(spacing_x), float(spacing_y)))))


def max_offset(crop_size: int, r_px: int, margin_px: int) -> int:
    """`m = max(0, W/2 − 1 − r_px − margin)` — biên độ dịch tối đa mỗi trục (W3)."""
    return max(0, int(crop_size) // 2 - 1 - int(r_px) - int(margin_px))


def nodule_rng(seed: int, series_uid: str, nodule_key: str) -> np.random.Generator:
    """RNG tất định theo nốt, không phụ thuộc thứ tự scan hay số worker."""
    return np.random.default_rng([int(seed), zlib.crc32(f"{series_uid}/{nodule_key}".encode("utf-8"))])


def choose_slice(mask_zyx: np.ndarray, z_ann: int, min_area: int = 1) -> tuple[int, int]:
    """Chọn lát theo W1 → `(z, z − z_ann)`.

    Lát chứa tâm annotation nếu mask tại đó có diện tích ≥ `min_area`; ngược lại lát gần nhất có mask
    (hòa khoảng cách → diện tích lớn hơn → `z` nhỏ hơn).
    """
    m = np.asarray(mask_zyx) > 0
    areas = m.reshape(m.shape[0], -1).sum(axis=1)
    cand = np.nonzero(areas >= max(1, int(min_area)))[0]
    if not len(cand):
        raise ValueError("mask 3D rỗng, không chọn được lát")
    if 0 <= z_ann < m.shape[0] and areas[z_ann] >= max(1, int(min_area)):
        return int(z_ann), 0
    z = int(min(cand, key=lambda k: (abs(int(k) - int(z_ann)), -int(areas[k]), int(k))))
    return z, z - int(z_ann)


def mask_inside(mask_yx: np.ndarray, cy: int, cx: int, size: int, margin: int) -> bool:
    """True nếu mọi pixel mask nằm trong khung `size × size` tâm `(cy, cx)` và cách mép ≥ `margin` pixel.

    Khung theo đúng quy ước `crop_patch`: góc trên-trái `(cy − size//2, cx − size//2)`.
    """
    ys, xs = np.nonzero(np.asarray(mask_yx))
    if not len(ys):
        return True
    y0, x0 = int(cy) - size // 2, int(cx) - size // 2
    lo, hi = margin, size - 1 - margin
    return bool(ys.min() - y0 >= lo and ys.max() - y0 <= hi and xs.min() - x0 >= lo and xs.max() - x0 <= hi)


def sample_offsets(
    rng: np.random.Generator,
    m: int,
    n: int,
    inside: Callable[[int, int], bool],
    max_tries: int = 100,
    distinct: bool = True,
    include_centered: bool = False,
) -> list[dict]:
    """Sinh `n` độ lệch `(dy, dx)` theo Eq. 7 của [12] (W3–W4).

    `dx, dy ~ U{−m..m}` độc lập (rút `[dx, dy]` một lần). Mỗi bản thử tối đa `max_tries` lần với điều kiện khác
    các bản trước (nếu `distinct`) và `inside(dy, dx)`; hết lượt thì thử lại `max_tries` lần chỉ với `inside`
    (cờ `repeat` nếu trùng); vẫn hỏng thì dùng `(0, 0)` với cờ `fallback`. Trả list dict
    `{dy, dx, n_reject_outside, n_reject_dup, fallback, repeat}`.
    """
    used: set[tuple[int, int]] = set()
    out: list[dict] = []
    for k in range(int(n)):
        rec = None
        n_out = n_dup = 0
        if include_centered and k == 0:
            rec = {"dy": 0, "dx": 0, "fallback": not inside(0, 0), "repeat": False}
        rounds = (True, False) if distinct else (False,)
        for need_distinct in rounds if rec is None else ():
            for _ in range(int(max_tries)):
                dx, dy = (int(v) for v in rng.integers(-int(m), int(m) + 1, size=2))
                if need_distinct and (dy, dx) in used:
                    n_dup += 1
                    continue
                if not inside(dy, dx):
                    n_out += 1
                    continue
                rec = {"dy": dy, "dx": dx, "fallback": False, "repeat": (dy, dx) in used}
                break
            if rec is not None:
                break
        if rec is None:
            rec = {"dy": 0, "dx": 0, "fallback": True, "repeat": (0, 0) in used}
        rec.update(n_reject_outside=n_out, n_reject_dup=n_dup)
        used.add((rec["dy"], rec["dx"]))
        out.append(rec)
    return out


def phase5_nodules(clusters: list[dict], assign: dict, ann_rows: list[dict], spacing_zyx) -> list[dict]:
    """Danh sách nốt đã khớp, dựng y hệt `preprocess_luna16.process_luna16_scan` (để khứ hồi trùng từng bit)."""
    nodules = []
    for a, (pos, dist) in sorted(assign.items()):
        cl = clusters[pos]
        d3, d2 = compute_nodule_diameters(cl["cmask"], spacing_zyx)
        nodules.append(
            {
                "nodule_idx": cl["nodule_idx"],
                "n_readers": cl["n_readers"],
                "diameter_mm": float(ann_rows[a]["diameter_mm"]),
                "diameter_2d_mm": d2,
                "cmask": cl["cmask"],
                "extra": {
                    "nodule_key": cl["nodule_key"],
                    "ann_idx": a,
                    "match_dist_mm": round(dist, 4),
                    "diameter_3d_mm": round(d3, 4),
                },
            }
        )
    return nodules


def extract_bcbic_patches(
    vol_zyx: np.ndarray,
    geom,
    spacing_zyx: tuple[float, float, float],
    nodules: list[dict],
    ann_rows: list[dict],
    *,
    patient_id: str,
    series_uid: str,
    scan_idx: int,
    common: dict,
    bcfg: dict,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Cắt `n_crops` bản dịch tâm cho mỗi nốt (§18B.1). Không sửa đầu vào.

    `geom` cần `TransformPhysicalPointToContinuousIndex` (ảnh SimpleITK hoặc `MhdGeometry`); mỗi nốt cần
    `extra.ann_idx` trỏ vào `ann_rows` (tọa độ thế giới `coordX/Y/Z`, `diameter_mm`). Ảnh/mask theo đúng
    tiền xử lý Phase 5 (W5): cắt đáy HU, pad `pad_value_hu`, hợp các nốt khi `include_other_nodules`.
    """
    size = int(common["patch_size"])
    if int(bcfg["crop_size"]) != size:
        raise ValueError(f"bcbic.crop_size ({bcfg['crop_size']}) khác common.patch_size ({size})")
    if common.get("resample_mm") is not None:
        raise ValueError("W5: BCBIC giữ spacing gốc, cần common.resample_mm = null")
    sz, sy, sx = (float(s) for s in spacing_zyx)
    vol = floor_hu(vol_zyx, float(common.get("hu_floor", -1000)))
    binary = [np.asarray(n["cmask"]) > 0 for n in nodules]
    union = np.zeros(vol.shape, dtype=bool)
    for m in binary:
        union |= m
    union_u8 = union.astype(np.uint8)
    min_area = max(1, int(common.get("min_mask_area_px", 1)))
    include_other = bool(common.get("include_other_nodules", True))
    pad_hu = float(common.get("pad_value_hu", -1000))
    n_crops, margin = int(bcfg["n_crops"]), int(bcfg["margin_px"])
    width = len(str(n_crops - 1))

    patches, masks, rows = [], [], []
    for j, (nod, m) in enumerate(zip(nodules, binary)):
        if not m.any():
            continue
        ann = ann_rows[int(nod["extra"]["ann_idx"])]
        ix, iy, iz = geom.TransformPhysicalPointToContinuousIndex(
            (float(ann["coordX"]), float(ann["coordY"]), float(ann["coordZ"]))
        )
        ann_cx, ann_cy, z_ann = int(round(ix)), int(round(iy)), int(round(iz))
        z, z_shift = choose_slice(m, z_ann, min_area)
        m2d = m[z]
        my, mx = ndimage.center_of_mass(m2d)
        r_px = radius_px(nod["diameter_mm"], sx, sy)
        m_px = max_offset(size, r_px, margin)
        rng = nodule_rng(int(bcfg["seed"]), series_uid, str(nod["extra"]["nodule_key"]))
        offsets = sample_offsets(
            rng, m_px, n_crops,
            lambda dy, dx: mask_inside(m2d, ann_cy + dy, ann_cx + dx, size, margin),
            max_tries=int(bcfg["max_tries"]),
            distinct=bool(bcfg["distinct_offsets"]),
            include_centered=bool(bcfg["include_centered"]),
        )
        src_patch_id = f"{patient_id}_s{int(scan_idx):02d}_n{int(nod['nodule_idx']):02d}_z{z:03d}"
        src = union_u8[z] if include_other else m2d.astype(np.uint8)
        for k, off in enumerate(offsets):
            cy_c, cx_c = ann_cy + off["dy"], ann_cx + off["dx"]
            patch_hu = crop_patch(vol[z], cy_c, cx_c, size, pad_value=pad_hu)
            patch_mask = crop_patch(src, cy_c, cx_c, size, pad_value=0).astype(np.uint8)
            n_other = sum(
                1
                for i, other in enumerate(binary)
                if i != j and other[z].any() and crop_patch(other[z], cy_c, cx_c, size, pad_value=False).any()
            )
            morph = compute_patch_morphology(patch_hu, patch_mask)
            rows.append(
                {
                    "patch_id": f"{src_patch_id}_c{k:0{width}d}",
                    "patient_id": patient_id,
                    "series_uid": series_uid,
                    "scan_idx": int(scan_idx),
                    "nodule_idx": int(nod["nodule_idx"]),
                    "z": z,
                    "cx": cx_c,
                    "cy": cy_c,
                    "n_readers": int(nod["n_readers"]),
                    "diameter_mm": float(nod["diameter_mm"]),
                    "diameter_2d_mm": float(nod["diameter_2d_mm"]),
                    "area_nodule_px": int(m2d.sum()),
                    "area_union_px": int(patch_mask.sum()),
                    "n_other_nodules": int(n_other),
                    "touches_border": bool(morph["touches_border"]),
                    "spacing_x": sx,
                    "spacing_y": sy,
                    "spacing_z": sz,
                    "mean_hu": morph["mean_hu"],
                    "min_hu": morph["min_hu"],
                    "std_hu": morph["std_hu"],
                    "solidity": morph["solidity"],
                    **nod.get("extra", {}),
                    "src_patch_id": src_patch_id,
                    "crop_k": k,
                    "dx": off["dx"],
                    "dy": off["dy"],
                    "m_px": m_px,
                    "r_px": r_px,
                    "z_ann": z_ann,
                    "z_shift": z_shift,
                    "ann_cx": ann_cx,
                    "ann_cy": ann_cy,
                    "ann_dist_px": round(math.hypot(my - ann_cy, mx - ann_cx), 4),
                    "n_reject_outside": off["n_reject_outside"],
                    "n_reject_dup": off["n_reject_dup"],
                    "fallback": bool(off["fallback"]),
                    "repeat": bool(off["repeat"]),
                    "fully_inside": mask_inside(m2d, cy_c, cx_c, size, 0),
                }
            )
            patches.append(np.clip(np.rint(patch_hu), -32768, 32767).astype(np.int16))
            masks.append(patch_mask)
    if not rows:
        return np.zeros((0, size, size), np.int16), np.zeros((0, size, size), np.uint8), []
    return np.stack(patches), np.stack(masks), rows


def roundtrip_phase5(src_scan_dir: str | Path, hu: np.ndarray, masks: np.ndarray, rows: list[dict]) -> dict:
    """So các patch cắt lại theo quy tắc Phase 5 với `by_scan` gốc: cùng tập `patch_id`, HU và mask trùng từng bit."""
    src_scan_dir = Path(src_scan_dir)
    meta_path = src_scan_dir / "meta.csv"
    ids_new = [str(r["patch_id"]) for r in rows]
    if not meta_path.exists():
        if ids_new:
            raise StageError("roundtrip", f"thiếu {meta_path} của Phase 5 nhưng cắt lại được {len(ids_new)} patch")
        return {"n_compared": 0, "ok": True}
    meta = pd.read_csv(meta_path, dtype=ID_DTYPES)
    with np.load(src_scan_dir / "patches.npz") as npz:
        old_hu, old_mk = npz["patches_hu"], npz["masks"]
    ids_old = meta["patch_id"].astype(str).tolist()
    if set(ids_old) != set(ids_new) or len(ids_old) != len(ids_new):
        raise StageError("roundtrip", f"patch_id lệch Phase 5: cũ {len(ids_old)}, mới {len(ids_new)}")
    pos = {pid: i for i, pid in enumerate(ids_old)}
    order = [pos[p] for p in ids_new]
    if not (np.array_equal(old_hu[order], hu) and np.array_equal(old_mk[order], masks)):
        raise StageError("roundtrip", "HU/mask cắt lại không trùng từng bit với Phase 5")
    return {"n_compared": len(ids_new), "ok": True}


# ---------------------------------------------------------------------------
# Một scan
# ---------------------------------------------------------------------------
def process_bcbic_scan(job: dict) -> dict:
    """Đọc CT + SEG của một scan, kiểm khứ hồi Phase 5 rồi cắt BCBIC; trả tóm tắt nhỏ (không chứa mảng)."""
    import SimpleITK as sitk

    t0 = time.time()
    scan_dir = Path(job["scan_dir"])
    common, bcfg = job["common_cfg"], job["bcbic_cfg"]
    size = int(common["patch_size"])
    empty = (np.zeros((0, size, size), np.int16), np.zeros((0, size, size), np.uint8), [])
    ann_rows, seg_rows = job["ann_rows"], job["seg_rows"]
    summary: dict[str, Any] = {
        "series_uid": job["series_uid"],
        "patient_id": job["patient_id"],
        "scan_idx": int(job["scan_idx"]),
        "n_annotations": len(ann_rows),
        "n_matched": 0,
        "n_patches": 0,
        "roundtrip": {"n_compared": 0, "ok": True},
    }
    if not ann_rows:  # scan âm tính
        save_scan_outputs(scan_dir, *empty, summary)
        return summary
    if not job["patient_id"] or int(job["scan_idx"]) < 0:
        raise StageError("lookup", "series_uid không có trong ct_scans.csv của LIDC-IDRI")

    img = sitk.ReadImage(str(Path(job["raw_dir"]) / job["mhd_rel_path"]))
    vol = sitk.GetArrayFromImage(img).astype(np.float32)  # (Z, Y, X)
    sx, sy, sz = img.GetSpacing()
    spacing_zyx = (float(sz), float(sy), float(sx))
    clusters = build_luna_clusters(img, seg_rows, job["lidc_dir"], float(job["luna16_cfg"].get("clevel", 0.5)), vol.shape)
    assign, report = match_clusters(clusters, img, ann_rows, job["series_uid"])
    nodules = phase5_nodules(clusters, assign, ann_rows, spacing_zyx)
    ids = {"patient_id": job["patient_id"], "series_uid": job["series_uid"], "scan_idx": int(job["scan_idx"])}

    p5 = extract_scan_patches(vol, spacing_zyx, nodules, **ids, common=common) if nodules else empty
    summary["roundtrip"] = roundtrip_phase5(job["src_scan_dir"], *p5)
    patches, masks, rows = (
        extract_bcbic_patches(vol, img, spacing_zyx, nodules, ann_rows, **ids, common=common, bcfg=bcfg)
        if nodules else empty
    )
    summary.update(n_matched=len(nodules), n_patches=len(rows), seconds=round(time.time() - t0, 2))
    save_scan_outputs(scan_dir, patches, masks, rows, summary, reports={"match.csv": report})
    return summary


# ---------------------------------------------------------------------------
# Kiểm tra dấu vân tay (§18B.3)
# ---------------------------------------------------------------------------
def size_group(diameter_mm: float) -> str:
    d = float(diameter_mm)
    return "lt5" if d < 5 else ("5to10" if d < 10 else "ge10")


def offset_ks(meta: pd.DataFrame, seed: int, min_m: int = 3) -> dict:
    """KS của độ lệch chuẩn hóa so với U(0, 1), gộp `dx`, `dy` của các bản có `m_px ≥ min_m`.

    Độ lệch rời rạc được làm liên tục bằng `u = (d + m + V) / (2m + 1)`, `V ~ U(0, 1)` tất định theo `seed`
    (đúng U(0, 1) nếu `d ~ U{−m..m}`). Báo cáo cả nhóm "sạch" (nốt không bị loại vì ra khỏi khung) — nhóm này
    phải đều tuyệt đối — và toàn bộ (lấy mẫu loại bỏ có thể làm lệch ở biên).
    """
    from scipy import stats

    sub = meta[meta["m_px"] >= min_m]
    if not len(sub):
        return {"n": 0}
    clean_keys = sub.groupby("src_patch_id")["n_reject_outside"].transform("sum") == 0
    rng = np.random.default_rng(int(seed))
    out: dict[str, Any] = {"min_m": int(min_m)}
    for name, part in (("clean", sub[clean_keys]), ("all", sub)):
        if not len(part):
            out[name] = {"n": 0}
            continue
        m = part["m_px"].to_numpy(dtype=float)
        d = np.concatenate([part["dx"].to_numpy(dtype=float), part["dy"].to_numpy(dtype=float)])
        mm = np.concatenate([m, m])
        u = (d + mm + rng.random(len(d))) / (2 * mm + 1)
        res = stats.kstest(u, "uniform")
        out[name] = {
            "n": int(len(u)),
            "ks_stat": round(float(res.statistic), 6),
            "p_value": float(res.pvalue),
            "mean_dx": round(float(part["dx"].mean()), 4),
            "mean_dy": round(float(part["dy"].mean()), 4),
        }
    return out


def split_preview(meta: pd.DataFrame, split_cfg: dict) -> dict:
    """Chạy trước `make_splits` (cùng hàm, cùng tham số `configs/data.yaml`) cho 2 cách chia B-rand / B-pat.

    Tệp split ghi bằng CLI `make_splits` sau đó phải trùng đúng kết quả này. Thống kê rò rỉ: tỉ lệ patch test
    có ít nhất một bản cùng lát gốc (`src_patch_id`) trong train.
    """
    if len(meta) < int(split_cfg["test_patches"]):
        return {"skipped": f"chỉ có {len(meta)} patch < test_patches = {split_cfg['test_patches']}"}
    src_of = dict(zip(meta["patch_id"].astype(str), meta["src_patch_id"].astype(str)))
    out = {}
    for name, mode in (("rand", "slice"), ("pat", "patient")):
        res = make_splits(meta, mode, split_cfg["seed"], split_cfg["test_patches"], split_cfg["val_ratio"])
        src_train = {src_of[p] for p in res["train"]}
        test_src = [src_of[p] for p in res["test"]]
        out[name] = {
            "mode": mode,
            "n": {k: len(res[k]) for k in ("train", "val", "test", "dropped")},
            "n_patients": {k: res["stats"][k]["n_patients"] for k in ("train", "val", "test")},
            "patient_overlap": res["stats"]["patient_overlap"],
            "test_patch_src_in_train_frac": round(float(np.mean([s in src_train for s in test_src])), 6),
            "test_src_slices": len(set(test_src)),
            "test_src_slices_in_train": len(set(test_src) & src_train),
        }
    return out


def fingerprints(meta: pd.DataFrame, src_meta: pd.DataFrame, bcfg: dict, scan_summaries: list[dict]) -> dict:
    """7 kiểm tra §18B.3 (mục 7 — lưới ảnh QC — ghi riêng ở `qc_crops.png`)."""
    n_crops = int(bcfg["n_crops"])
    key = ["series_uid", "nodule_idx"]
    done_uids = {s["series_uid"] for s in scan_summaries}
    src_sub = src_meta[src_meta["series_uid"].astype(str).isin(done_uids)]
    nod_new = set(map(tuple, meta[key].astype(str).drop_duplicates().to_numpy()))
    nod_src = set(map(tuple, src_sub[key].astype(str).drop_duplicates().to_numpy()))
    per_nod = meta.groupby(key).size()
    nod_level = meta.drop_duplicates(key)
    groups = nod_level["diameter_mm"].map(size_group).value_counts().reindex(list(REF12_SIZE_GROUPS), fill_value=0)
    m0 = meta[meta["m_px"] == 0].drop_duplicates(key)
    rt = [s.get("roundtrip", {}) for s in scan_summaries]
    return {
        "counts": {
            "n_scans": len(scan_summaries),
            "n_nodules": len(nod_new),
            "n_nodules_src": len(nod_src),
            "same_nodules_as_phase5": nod_new == nod_src,
            "n_patches": int(len(meta)),
            "n_patches_expected": len(nod_src) * n_crops,
            "all_nodules_have_n_crops": bool((per_nod == n_crops).all()) if len(per_nod) else True,
        },
        "size_groups": {
            "bins_mm": {"lt5": "< 5", "5to10": "5 – < 10", "ge10": ">= 10"},
            "ours_patches": {k: int(v) * n_crops for k, v in groups.items()},
            "ref12_table1": REF12_SIZE_GROUPS,
            "diff_ours_minus_ref12": {k: int(groups[k]) * n_crops - REF12_SIZE_GROUPS[k] for k in REF12_SIZE_GROUPS},
        },
        "roundtrip_phase5": {
            "n_scans": len(rt),
            "n_patches_compared": int(sum(r.get("n_compared", 0) for r in rt)),
            "n_patches_phase5": int(len(src_sub)),
            "all_ok": all(r.get("ok", False) for r in rt),
        },
        "inside": {
            "fully_inside_frac": round(float(meta["fully_inside"].astype(bool).mean()), 6) if len(meta) else None,
            "n_not_fully_inside": int((~meta["fully_inside"].astype(bool)).sum()),
            "n_fallback": int(meta["fallback"].astype(bool).sum()),
            "n_repeat": int(meta["repeat"].astype(bool).sum()),
            "n_nodules_m0": int(len(m0)),
            "n_nodules_z_shift": int((nod_level["z_shift"] != 0).sum()),
            "ann_dist_px": {
                "median": round(float(nod_level["ann_dist_px"].median()), 4) if len(nod_level) else None,
                "max": round(float(nod_level["ann_dist_px"].max()), 4) if len(nod_level) else None,
            },
            "m_px": {
                "min": int(meta["m_px"].min()) if len(meta) else None,
                "median": float(meta["m_px"].median()) if len(meta) else None,
                "max": int(meta["m_px"].max()) if len(meta) else None,
            },
        },
        "offset_ks": offset_ks(meta, int(bcfg["seed"])),
    }


def save_qc_grid(out_path: str | Path, hu: np.ndarray, masks: np.ndarray, meta: pd.DataFrame,
                 hu_window: tuple[float, float], seed: int, n_nodules: int = 6) -> str:
    """Lưới `n_nodules` hàng × `n_crops` cột (cửa sổ phổi + viền mask), nốt chọn tất định theo `seed`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    srcs = sorted(meta["src_patch_id"].astype(str).unique())
    if not srcs:
        return "không có patch"
    rng = np.random.default_rng(int(seed))
    pick = sorted(rng.choice(len(srcs), size=min(n_nodules, len(srcs)), replace=False).tolist())
    rows_idx = [np.nonzero(meta["src_patch_id"].astype(str).to_numpy() == srcs[i])[0] for i in pick]
    n_cols = max(len(r) for r in rows_idx)
    lo, hi = hu_window
    fig, axes = plt.subplots(len(rows_idx), n_cols, figsize=(1.4 * n_cols, 1.5 * len(rows_idx)), squeeze=False)
    for r, idx in enumerate(rows_idx):
        for c in range(n_cols):
            ax = axes[r][c]
            ax.axis("off")
            if c >= len(idx):
                continue
            i = idx[c]
            ax.imshow(np.clip((hu[i].astype(np.float32) - lo) / (hi - lo), 0, 1), cmap="gray", vmin=0, vmax=1)
            if masks[i].any():
                ax.contour(masks[i], levels=[0.5], colors="r", linewidths=0.6)
            ax.set_title(f"dx={meta['dx'].iat[i]} dy={meta['dy'].iat[i]}", fontsize=6)
        axes[r][0].text(-4, 32, srcs[pick[r]].split("_s")[0][-4:], fontsize=6, ha="right", va="center")
    fig.suptitle("BCBIC — 10 bản cắt dịch tâm mỗi lát (Phase 18B, đối chiếu Figure 12 của [12])", fontsize=8)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return Path(out_path).as_posix()


def _git_state(path: str | Path) -> dict:
    """Commit HEAD và trạng thái git của tệp tham số (để kiểm 'W1–W7 được commit trước khi dựng dữ liệu')."""
    def run(*cmd: str) -> str:
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False).stdout.strip()
        except OSError:
            return ""

    return {
        "head": run("git", "rev-parse", "HEAD"),
        "bcbic_config_status": run("git", "status", "--porcelain", "--", str(path)) or "clean",
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default=None, help="Thư mục LUNA16 (mặc định paths.luna16_raw)")
    parser.add_argument("--lidc-dir", default=None, help="Thư mục LIDC-IDRI chứa SEG_* (mặc định paths.lidc_raw)")
    parser.add_argument("--index-dir", default=None, help="Thư mục chỉ mục Phase 1 (mặc định paths.index_dir)")
    parser.add_argument("--src-interim-dir", default="data/interim/luna16",
                        help="Interim LUNA16 Phase 5 (patches.csv + by_scan/) để kiểm khứ hồi và đối chiếu nốt")
    parser.add_argument("--out-dir", required=True, help="Thư mục interim BCBIC, ví dụ data/interim/luna16_bcbic")
    parser.add_argument("--config", default="configs/data.yaml", help="Config dữ liệu (khối common, luna16, split)")
    parser.add_argument("--bcbic-config", default="configs/bcbic/luna16_bcbic.yaml", help="Tham số BCBIC (W1–W7)")
    parser.add_argument("--workers", type=int, default=None, help="Số tiến trình (mặc định common.workers)")
    parser.add_argument("--limit", type=int, default=None, help="Chỉ xử lý N scan dương tính đầu (debug)")
    return parser


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    cfg = load_config(args.config)
    bcfg = load_bcbic_config(args.bcbic_config)
    raw_dir = Path(args.raw_dir or cfg["paths"]["luna16_raw"])
    lidc_dir = Path(args.lidc_dir or cfg["paths"]["lidc_raw"])
    index_dir = Path(args.index_dir or cfg["paths"]["index_dir"])
    src_dir, out_dir = Path(args.src_interim_dir), Path(args.out_dir)
    if src_dir.resolve() == out_dir.resolve():
        raise ValueError("--out-dir phải khác --src-interim-dir (không ghi đè interim Phase 5)")
    if not (src_dir / "patches.csv").exists() or not (src_dir / "by_scan").is_dir():
        raise FileNotFoundError(f"{src_dir} thiếu patches.csv hoặc by_scan/ của Phase 5")
    if int(bcfg["crop_size"]) != int(cfg["common"]["patch_size"]):
        raise ValueError("bcbic.crop_size phải bằng common.patch_size")
    workers = int(args.workers if args.workers is not None else cfg["common"].get("workers", 1))
    progress = bool(cfg["common"].get("progress_bar", True))

    jobs = build_jobs(index_dir, raw_dir, lidc_dir, out_dir, cfg, args.limit)
    for job in jobs:
        job["bcbic_cfg"] = dict(bcfg)
        job["src_scan_dir"] = str(src_dir / "by_scan" / job["series_uid"])
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    run = run_parallel(process_bcbic_scan, jobs, workers, out_dir / "errors.csv", desc="BCBIC", progress=progress)
    merged = merge_by_scan(
        out_dir,
        int(cfg["common"]["patch_size"]),
        reports={"match.csv": "match_report.csv"},
        report_columns={"match.csv": MATCH_COLUMNS},
        progress=progress,
    )
    meta = pd.read_csv(out_dir / "patches.csv", dtype=ID_DTYPES)
    src_meta = pd.read_csv(src_dir / "patches.csv", dtype=ID_DTYPES)
    job_uids = {j["series_uid"] for j in jobs}
    scan_summaries = []
    for d in sorted((out_dir / "by_scan").iterdir()):
        if d.name in job_uids and (d / DONE).exists() and (d / "summary.json").exists():
            s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
            if int(s.get("n_annotations", 0)) > 0:
                scan_summaries.append(s)
    fp = fingerprints(meta, src_meta, bcfg, scan_summaries)
    fp["split_preview"] = split_preview(meta, cfg["split"]) if len(meta) else {"skipped": "không có patch"}
    hu_window = tuple(float(v) for v in cfg["common"]["hu_window"])
    qc = ""
    if len(meta):
        hu, mk = np.load(out_dir / "patches_hu.npy"), np.load(out_dir / "masks.npy")
        qc = save_qc_grid(out_dir / "qc_crops.png", hu, mk, meta, hu_window, int(bcfg["seed"]))
    save_json_atomic(
        out_dir / "bcbic_summary.json",
        {
            "phase": "18B",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "seconds": round(time.time() - t0, 1),
            "raw_dir": raw_dir.as_posix(),
            "lidc_dir": lidc_dir.as_posix(),
            "index_dir": index_dir.as_posix(),
            "src_interim_dir": src_dir.as_posix(),
            "limit": args.limit,
            "bcbic_config": Path(args.bcbic_config).as_posix(),
            "bcbic_config_sha256": _sha256(args.bcbic_config),
            "bcbic": bcfg,
            "git": _git_state(args.bcbic_config),
            "data_config": cfg,
            "n_jobs": run["n_jobs"],
            "n_skipped_done": run["n_skipped"],
            "n_processed": run["n_done"],
            "n_failed": run["n_failed"],
            **merged,
            "fingerprints": fp,
            "qc_crops": qc,
        },
    )
    c, sg, rt, ins = fp["counts"], fp["size_groups"], fp["roundtrip_phase5"], fp["inside"]
    print(
        f"BCBIC: {run['n_done']} scan mới, {run['n_skipped']} đã có _DONE, {run['n_failed']} lỗi; "
        f"{c['n_nodules']}/{c['n_nodules_src']} nốt → {c['n_patches']} patch (kỳ vọng {c['n_patches_expected']}); "
        f"khứ hồi Phase 5: {rt['n_patches_compared']}/{rt['n_patches_phase5']} patch, ok={rt['all_ok']}; "
        f"nhóm kích thước {sg['ours_patches']} so với [12] {sg['ref12_table1']}; "
        f"fully_inside={ins['fully_inside_frac']}, fallback={ins['n_fallback']}, repeat={ins['n_repeat']}"
    )
    return 0 if run["n_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
