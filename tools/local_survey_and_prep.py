#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Khảo sát dữ liệu Phase 1.1–1.3 trên máy Local (0 Compute Units) — SPECS Phase 1, PLAN 1.1–1.3, OPEN_ISSUES N1/N6/N7, B6–B17.

Chuyển thể các cell khảo sát của `notebooks/00_colab_data_survey.ipynb` sang CLI chạy trực tiếp từ HDD `D:\\` → SSD `E:\\`,
bổ sung các phép đo điểm mù N1, N6, N7. Chỉ đọc header `.mhd` và pixel `SEG_*.dcm` cho phần thống kê; chỉ đọc `.raw`
cho 5 ca vẽ chồng mask và 50 ca histogram HU.

    uv run python tools/local_survey_and_prep.py \\
        --lidc-dir "D:/GG_1/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/DATASET/LIDC-IDRI" \\
        --luna16-dir "D:/GG_1/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/DATASET/LUNA16" \\
        --index-dir data/index --out-dir data/index --config configs/data.yaml --workers 2

Các bước:
  1.1  Chỉ mục: nếu `--index-dir` chưa có `index_summary.json` thì chạy `src.data.build_index`; kiểm tra toàn vẹn
       (1.018 scan LIDC, 888 scan / 1.186 nốt LUNA16, 0 SEG trỏ sai CT, 601/601 scan dương tính có SEG).
  1.2a LIDC-IDRI (chỉ pixel SEG): mỗi cụm nốt → diện tích mask đồng thuận từng lát, đường kính 3D/2D, độ lệch tâm
       3D vs 2D; bảng N7 = `min_readers ∈ {1..4}` × `min_mask_area_px ∈ {1, 5, 10}` × lọc đường kính
       `{0.0, diam_3d ≥ 3, diam_2d ≥ 3}`, chọn tổ hợp gần 15.128 patch (Table 4) nhất.
  1.2b LUNA16 (header `.mhd` + pixel SEG): ánh xạ tọa độ + khớp 1-1 `annotations.csv` như §5.3 (B15) →
       `survey_match_report.csv`; N1 = số lát của cụm khớp 1-1 vs số lát của mọi cụm SEG trên 888 scan; N6 trên cụm khớp.
  1.3  Hình: 5 PNG chồng mask đồng thuận lên lát `.mhd` (ưu tiên Direction ≠ I), histogram HU trong mask 50 scan (B9),
       kèm thống kê B6 (diện tích lát), B8 (nốt khác lọt vào patch), B10 (PixelSpacing), B17 (chạm biên).

Đầu ra trong `--out-dir`: `survey_summary.json`, `survey_match_report.csv`, `survey_lidc_clusters.csv`,
`survey_lidc_n7.csv`, `survey_overlay_<k>_<uid8>.png` (×5), `survey_hu_hist.png`; bộ nhớ đệm
`survey_cluster_stats_clevel<c>.json` cho phép chạy lại bỏ qua các cụm đã đo.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

if sys.platform == "win32":  # console Windows mặc định cp1252 không in được tiếng Việt
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import ndimage  # noqa: E402

from src.data import build_index as bi  # noqa: E402
from src.data.ct_utils import compute_nodule_diameters, save_csv_atomic, save_json_atomic, window_hu  # noqa: E402
from src.data.preprocess_lidc import consensus_threshold, extract_scan_patches, read_seg_frames  # noqa: E402
from src.data.preprocess_luna16 import (  # noqa: E402
    MhdGeometry,
    build_luna_clusters,
    match_clusters,
    world_to_voxel_batch,
)
from src.utils import format_eta, load_config, progress_iter  # noqa: E402

EXPECTED = {"lidc_ct_scans": 1018, "luna16_scans": 888, "luna16_annotations": 1186, "luna16_positive_scans": 601,
            "lidc_qin_anomaly": 90}  # P1-BUG1: 90 ca "QIN CT challenge" (nodule_key == "Segmentation")
TARGET_LIDC = 13928 + 1200    # [P] Table 4: LIDC-IDRI train + test
TARGET_LUNA16 = 9800 + 1200   # [P] Table 4: LUNA16 train + test
READERS = (1, 2, 3, 4)
AREAS = (1, 5, 10)
DIAM_FILTERS = {"none_0.0": None, "3d_ge_3.0": "d3", "2d_ge_3.0": "d2"}  # N7
MIN_DIAM = 3.0
N_OVERLAY = 5                 # số ca LUNA16 vẽ chồng mask (Phase 1.3)
N_HU = 50                     # số scan LUNA16 lấy mẫu histogram HU (B9)
CROP_HALF = 48                # nửa cạnh khung vẽ chồng (96×96 px)


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Tiện ích thống kê
# ---------------------------------------------------------------------------
def center_offsets(slices: list[np.ndarray]) -> tuple[list[int], list[int]]:
    """Diện tích từng lát và độ lệch tâm N6 `max(|cy2d − cy3d|, |cx2d − cx3d|)` (pixel, sau khi làm tròn như §5.2).

    Tâm 3D (trong mặt phẳng) = trung bình có trọng số diện tích của tâm 2D từng lát = `center_of_mass(cmask_3d)[1:]`.
    """
    areas = [int(m.sum()) for m in slices]
    if not slices or sum(areas) == 0:
        return areas, []
    cents = [ndimage.center_of_mass(m) for m in slices]
    w = np.asarray(areas, dtype=np.float64)
    cy3 = int(round(float(np.dot(w, [c[0] for c in cents]) / w.sum())))
    cx3 = int(round(float(np.dot(w, [c[1] for c in cents]) / w.sum())))
    offs = [max(abs(int(round(cy)) - cy3), abs(int(round(cx)) - cx3)) for cy, cx in cents]
    return areas, offs


def offset_summary(offsets: list[list[int]]) -> dict[str, Any]:
    flat = np.asarray([o for offs in offsets for o in offs], dtype=np.float64)
    per_nod = np.asarray([max(offs) for offs in offsets if offs], dtype=np.float64)
    if not len(flat):
        return {"n_slices": 0, "n_nodules": 0}
    return {
        "n_nodules": int(len(per_nod)),
        "n_slices": int(len(flat)),
        "slice_mean_px": round(float(flat.mean()), 3),
        "slice_median_px": float(np.median(flat)),
        "slice_p95_px": float(np.percentile(flat, 95)),
        "slice_max_px": int(flat.max()),
        "frac_slices_ge_1px": round(float((flat >= 1).mean()), 4),
        "frac_slices_ge_3px": round(float((flat >= 3).mean()), 4),
        "frac_slices_ge_6px": round(float((flat >= 6).mean()), 4),
        "nodule_max_median_px": float(np.median(per_nod)),
        "nodule_max_p95_px": float(np.percentile(per_nod, 95)),
    }


def _pct(values: np.ndarray, qs=(1, 5, 25, 50, 75, 95, 99)) -> dict[str, float]:
    if not len(values):
        return {}
    return {f"p{q}": round(float(v), 2) for q, v in zip(qs, np.percentile(values, qs))}


def _check(name: str, ok: bool, value: Any, expected: Any) -> dict:
    log(("  ✔ " if ok else "  ✘ ") + f"{name}: {value} (kỳ vọng {expected})")
    return {"name": name, "ok": bool(ok), "value": value, "expected": expected}


# ---------------------------------------------------------------------------
# 1.1 Chỉ mục & toàn vẹn
# ---------------------------------------------------------------------------
def ensure_index(index_dir: Path, lidc_dir: Path, luna16_dir: Path, workers: int) -> dict:
    summary_path = index_dir / "index_summary.json"
    if not summary_path.is_file():
        log(f"[1.1] Chưa có {summary_path} → chạy build_index (chỉ đọc header)…")
        bi.build_index(lidc_dir, luna16_dir, index_dir, workers)
    else:
        log(f"[1.1] Dùng chỉ mục có sẵn: {index_dir}")
    return json.loads(summary_path.read_text(encoding="utf-8"))


def integrity_checks(summary: dict, luna: pd.DataFrame, cfg: dict) -> list[dict]:
    lidc, l16 = summary["lidc"], summary["luna16"]
    pos = luna[luna["n_annotations"] > 0]
    n_pos_seg = int((pos["n_seg_files"] > 0).sum())
    exclude = bool(cfg["common"].get("exclude_label_anomaly", True))
    # P1-BUG1: 90 ca "QIN CT challenge" (nodule_key == "Segmentation") là kết quả thuật toán máy tính, không
    # phải nhãn dị biệt cần sửa — đã nhận diện & loại trừ hợp lệ qua exclude_label_anomaly, không còn là lỗi.
    anomaly_ok = exclude and lidc["n_label_anomaly"] == EXPECTED["lidc_qin_anomaly"]
    return [
        _check("LIDC n_ct_scans", lidc["n_ct_scans"] == EXPECTED["lidc_ct_scans"], lidc["n_ct_scans"], EXPECTED["lidc_ct_scans"]),
        _check("LUNA16 n_scans", l16["n_scans"] == EXPECTED["luna16_scans"], l16["n_scans"], EXPECTED["luna16_scans"]),
        _check("LUNA16 n_annotations", l16["n_annotations"] == EXPECTED["luna16_annotations"], l16["n_annotations"],
               EXPECTED["luna16_annotations"]),
        _check("SEG trỏ sai CT của bệnh nhân", lidc["n_seg_ref_not_in_patient_ct"] == 0,
               lidc["n_seg_ref_not_in_patient_ct"], 0),
        _check("LUNA16 dương tính có SEG", n_pos_seg == len(pos) == EXPECTED["luna16_positive_scans"],
               f"{n_pos_seg}/{len(pos)}", f"{EXPECTED['luna16_positive_scans']}/{EXPECTED['luna16_positive_scans']}"),
        _check("Nhãn SEG dị biệt (QIN CT challenge, đã loại trừ qua exclude_label_anomaly)", anomaly_ok,
               lidc["n_label_anomaly"], f"{EXPECTED['lidc_qin_anomaly']} (exclude_label_anomaly=True)"),
        _check("Lỗi đọc header", summary["n_errors"] == 0, summary["n_errors"], 0),
    ]


# ---------------------------------------------------------------------------
# 1.2a LIDC-IDRI: thống kê từng cụm nốt (chỉ pixel SEG)
# ---------------------------------------------------------------------------
def seg_cluster_stats(lidc_dir: Path, seg_rel_paths: list[str], clevel: float, fallback_dz: float) -> dict:
    """Mask đồng thuận theo lát của một cụm (chỉ đọc SEG) → diện tích, đường kính 3D/2D, độ lệch tâm N6.

    Lát nhận diện bằng `ReferencedSOPInstanceUID` (hoặc z làm tròn 0,01 mm). `dz` = trung vị khoảng cách z giữa
    các lát SEG của cụm; cụm chỉ có 1 lát dùng `SliceThickness` của CT (`fallback_dz`).
    """
    try:
        readers: list[dict[str, np.ndarray]] = []
        z_of: dict[str, float] = {}
        sy = sx = float("nan")
        for rel in seg_rel_paths:
            seg = read_seg_frames(lidc_dir / rel)
            sy, sx = (float(v) for v in seg.pixel_spacing)
            slices: dict[str, np.ndarray] = {}
            for i, frame in enumerate(seg.arr):
                if not frame.any():
                    continue
                key = seg.sops[i] or f"z{seg.ipps[i, 2]:.2f}"
                slices[key] = slices[key] | frame if key in slices else frame
                if not np.isnan(seg.ipps[i, 2]):
                    z_of.setdefault(key, float(seg.ipps[i, 2]))
            readers.append(slices)
        thresh = consensus_threshold(len(readers), clevel)
        keys = sorted({k for r in readers for k in r}, key=lambda k: (z_of.get(k, math.inf), k))
        cons = []
        for key in keys:
            votes = sum(r[key].astype(np.uint8) for r in readers if key in r)
            m = votes >= thresh
            if m.any():
                cons.append(m)
        zs = np.unique(np.round([z_of[k] for k in keys if k in z_of], 3))
        dz, dz_src = (float(np.median(np.diff(zs))), "seg_z") if len(zs) >= 2 else (float(fallback_dz), "slice_thickness")
        areas, offs = center_offsets(cons)
        n_vox = int(sum(areas))
        if n_vox and math.isfinite(dz) and math.isfinite(sy):
            d3 = (6.0 * n_vox * dz * sy * sx / math.pi) ** (1.0 / 3.0)
            d2 = 2.0 * math.sqrt(max(areas) * sy * sx / math.pi)
        else:
            d3 = d2 = 0.0
        return {"n_readers": len(readers), "areas": areas, "offsets": offs, "dz": round(dz, 4), "dz_src": dz_src,
                "sy": sy, "sx": sx, "d3": round(d3, 4), "d2": round(d2, 4), "error": ""}
    except Exception as exc:  # noqa: BLE001 — ghi lại, không dừng cả lượt khảo sát
        return {"n_readers": len(seg_rel_paths), "areas": [], "offsets": [], "d3": 0.0, "d2": 0.0,
                "error": f"{type(exc).__name__}: {exc}"[:500]}


def lidc_clusters(seg: pd.DataFrame) -> pd.DataFrame:
    cl = (seg.sort_values("seg_rel_path").groupby(["patient_id", "ref_series_uid", "nodule_key"])["seg_rel_path"]
             .apply(list).reset_index())
    cl["key"] = cl["ref_series_uid"] + "|" + cl["nodule_key"]
    return cl


def cluster_stats_cached(cl: pd.DataFrame, lidc_dir: Path, clevel: float, ct: pd.DataFrame, cache: Path,
                         workers: int) -> dict[str, dict]:
    """Đo mọi cụm còn thiếu trong bộ nhớ đệm (resume được), ghi lại đệm sau khi xong."""
    stats: dict[str, dict] = json.loads(cache.read_text(encoding="utf-8")) if cache.is_file() else {}
    thick = ct.set_index("series_uid")["slice_thickness"].to_dict()
    todo = cl[~cl["key"].isin(stats)]
    if len(todo):
        log(f"  đo {len(todo)} cụm SEG (đã có {len(stats)} trong {cache.name}), {workers} luồng…")
        jobs = list(todo.itertuples(index=False))
        with ThreadPoolExecutor(max(1, int(workers))) as pool:
            results = pool.map(
                lambda r: (r.key, seg_cluster_stats(lidc_dir, list(r.seg_rel_path), clevel,
                                                    float(thick.get(r.ref_series_uid, float("nan"))))), jobs)
            for key, st in progress_iter(results, total=len(jobs), desc="SEG cụm", unit="cụm"):
                stats[key] = st
        save_json_atomic(cache, stats)
    return {k: stats[k] for k in cl["key"]}


def n7_table(cl: pd.DataFrame, stats: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for filt, metric in DIAM_FILTERS.items():
        for r in READERS:
            for a in AREAS:
                n_nod = n_sl = 0
                for key, n_readers in zip(cl["key"], cl["n_readers"]):
                    st = stats[key]
                    if n_readers < r or not st["areas"]:
                        continue
                    if metric is not None and st[metric] < MIN_DIAM:
                        continue
                    n_nod += 1
                    n_sl += sum(1 for x in st["areas"] if x >= a)
                rows.append({"diameter_filter": filt, "min_readers": r, "min_mask_area_px": a, "n_nodules": n_nod,
                             "n_slices": n_sl, "delta_vs_target": n_sl - TARGET_LIDC})
    return pd.DataFrame(rows)


def survey_lidc(seg: pd.DataFrame, ct: pd.DataFrame, lidc_dir: Path, cfg: dict, out_dir: Path, workers: int) -> dict:
    log("[1.2a] LIDC-IDRI: thống kê cụm nốt từ SEG (N7, N6, B3, B6)…")
    clevel = float(cfg["lidc"]["clevel"])
    cl = lidc_clusters(seg)
    cl["n_readers"] = cl["seg_rel_path"].map(len)
    stats = cluster_stats_cached(cl, lidc_dir, clevel, ct, out_dir / f"survey_cluster_stats_clevel{clevel}.json", workers)
    per = pd.DataFrame([
        {"patient_id": p, "series_uid": s, "nodule_key": k, "n_readers": n, "n_slices": len(stats[key]["areas"]),
         "n_voxels": int(sum(stats[key]["areas"])), "diameter_3d_mm": stats[key]["d3"], "diameter_2d_mm": stats[key]["d2"],
         "dz_mm": stats[key].get("dz"), "dz_src": stats[key].get("dz_src"),
         "max_center_offset_px": max(stats[key]["offsets"]) if stats[key]["offsets"] else None, "error": stats[key]["error"]}
        for p, s, k, n, key in zip(cl["patient_id"], cl["ref_series_uid"], cl["nodule_key"], cl["n_readers"], cl["key"])
    ])
    save_csv_atomic(out_dir / "survey_lidc_clusters.csv", per)
    table = n7_table(cl, stats)
    save_csv_atomic(out_dir / "survey_lidc_n7.csv", table)
    best = table.loc[table["delta_vs_target"].abs().idxmin()].to_dict()
    lidc_cfg, common = cfg["lidc"], cfg["common"]
    min_d = float(lidc_cfg["min_diameter_mm"])
    dkey = "d3" if str(lidc_cfg.get("diameter_metric", "3d")).lower() == "3d" else "d2"
    min_readers, min_area = int(lidc_cfg["min_readers"]), int(common["min_mask_area_px"])
    cur_filter = {0.0: "none_0.0", MIN_DIAM: f"{dkey[1]}d_ge_3.0"}.get(min_d)  # None nếu ngưỡng ngoài bảng N7
    current = table[(table["diameter_filter"] == cur_filter) & (table["min_readers"] == min_readers)
                    & (table["min_mask_area_px"] == min_area)]
    small_3d_only = per[(per["n_voxels"] > 0) & (per["diameter_3d_mm"] < MIN_DIAM) & (per["diameter_2d_mm"] >= MIN_DIAM)]
    kept = [stats[k] for k, n in zip(cl["key"], cl["n_readers"])  # các nốt giữ lại theo configs/data.yaml hiện tại
            if n >= min_readers and stats[k]["areas"] and stats[k][dkey] >= min_d]
    offs = [[o for o, a in zip(st["offsets"], st["areas"]) if a >= min_area] for st in kept]
    log(f"  {len(cl)} cụm, {int((per['error'] != '').sum())} lỗi; gần {TARGET_LIDC} nhất: {best}")
    return {
        "n_clusters": int(len(cl)),
        "n_cluster_errors": int((per["error"] != "").sum()),
        "readers_per_cluster": {str(k): int(v) for k, v in cl["n_readers"].value_counts().sort_index().items()},
        "n_empty_consensus": int((per["n_voxels"] == 0).sum()),
        "diameter_3d_mm": _pct(per.loc[per["n_voxels"] > 0, "diameter_3d_mm"].to_numpy()),
        "diameter_2d_mm": _pct(per.loc[per["n_voxels"] > 0, "diameter_2d_mm"].to_numpy()),
        "n7": {
            "target_patches": TARGET_LIDC,
            "n_clusters_3d_lt_3_but_2d_ge_3": int(len(small_3d_only)),
            "best": best,
            "current_config": current.iloc[0].to_dict() if len(current) else None,
            "table_csv": "survey_lidc_n7.csv",
        },
        "n6_center_offset_px": offset_summary(offs),
        "dz_from_slice_thickness": int((per["dz_src"] == "slice_thickness").sum()),
    }


# ---------------------------------------------------------------------------
# 1.2b LUNA16: khớp annotations.csv (B15), N1, N6
# ---------------------------------------------------------------------------
def luna_check_scan(row, luna16_dir: Path, lidc_dir: Path, seg_by: dict, ann_by: dict, clevel: float) -> dict:
    """Chỉ đọc header `.mhd` + pixel SEG: dựng cụm đồng thuận trên lưới `.mhd`, khớp 1-1, đo lát & độ lệch tâm."""
    try:
        geom = MhdGeometry.from_file(luna16_dir / row.mhd_rel_path)
        sx, sy, sz = geom.GetSize()
        clusters = build_luna_clusters(geom, seg_by.get(row.series_uid, []), lidc_dir, clevel, (sz, sy, sx))
        assign, rep = match_clusters(clusters, geom, ann_by[row.series_uid], row.series_uid)
        n_general = sum(c["n_general_frames"] for c in clusters)
        matched = []
        for a, (pos, _) in sorted(assign.items()):
            cm = clusters[pos]["cmask"] > 0
            zs = np.nonzero(cm.any(axis=(1, 2)))[0]
            areas, offs = center_offsets([cm[z] for z in zs])
            matched.append({"ann_idx": a, "n_readers": clusters[pos]["n_readers"], "areas": areas, "offsets": offs})
        extra = {"n_clusters": len(clusters), "n_general_frames": n_general,
                 "direction_is_identity": bool(row.direction_is_identity), "error": ""}
        return {"report": [dict(r, **extra) for r in rep], "matched": matched}
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"[:500]
        return {"report": [{"series_uid": row.series_uid, "status": "error", "error": err}], "matched": []}


def survey_luna16(luna: pd.DataFrame, seg: pd.DataFrame, ct: pd.DataFrame, lidc_stats_fn, luna16_dir: Path,
                  lidc_dir: Path, cfg: dict, out_dir: Path, workers: int) -> tuple[dict, dict]:
    log("[1.2b] LUNA16: ánh xạ SEG → lưới .mhd + khớp 1-1 annotations.csv (B15, N1, N6)…")
    clevel = float(cfg["luna16"]["clevel"])
    ann = bi.load_annotations(luna16_dir, cfg["luna16"].get("annotations_csv", "annotations.csv"))
    ann_by = {u: g[["coordX", "coordY", "coordZ", "diameter_mm"]].astype(float).to_dict("records")
              for u, g in ann.groupby("seriesuid", sort=False)}
    seg_by = {u: g[["seg_rel_path", "nodule_key", "nodule_num", "label_anomaly"]].to_dict("records")
              for u, g in seg.groupby("ref_series_uid")}
    pos = luna[luna["series_uid"].isin(ann_by)].sort_values("series_uid")
    jobs = list(pos.itertuples(index=False))
    with ThreadPoolExecutor(max(1, int(workers))) as pool:
        results = list(progress_iter(
            pool.map(lambda r: luna_check_scan(r, luna16_dir, lidc_dir, seg_by, ann_by, clevel), jobs),
            total=len(jobs), desc="LUNA16 khớp", unit="scan"))
    match_df = pd.DataFrame([r for res in results for r in res["report"]])
    save_csv_atomic(out_dir / "survey_match_report.csv", match_df)
    counts = {str(k): int(v) for k, v in match_df["status"].value_counts().items()}
    matched = [m for res in results for m in res["matched"]]

    # N1 (b): mọi cụm SEG của 888 scan LUNA16 (kể cả scan âm tính, nốt 1–2 bác sĩ) — đếm trên SEG, cùng clevel LUNA16
    cl_all = lidc_clusters(seg[seg["ref_series_uid"].isin(set(luna["series_uid"]))])
    cl_all["n_readers"] = cl_all["seg_rel_path"].map(len)
    all_stats = lidc_stats_fn(cl_all, clevel)
    n1 = {"paper_table4_patches": TARGET_LUNA16, "matched_1to1": {}, "all_seg_clusters": {}, "all_seg_clusters_ge3_readers": {}}
    for a in AREAS:
        n1["matched_1to1"][f"min_area_{a}"] = {"n_nodules": len(matched),
                                               "n_slices": int(sum(sum(x >= a for x in m["areas"]) for m in matched))}
        for name, rmin in (("all_seg_clusters", 1), ("all_seg_clusters_ge3_readers", 3)):
            sel = [all_stats[k] for k, n in zip(cl_all["key"], cl_all["n_readers"]) if n >= rmin and all_stats[k]["areas"]]
            n1[name][f"min_area_{a}"] = {"n_nodules": len(sel), "n_slices": int(sum(sum(x >= a for x in s["areas"]) for s in sel))}
    min_area = int(cfg["common"]["min_mask_area_px"])
    n_ok = counts.get("matched", 0) + counts.get("multi_cand", 0)
    log(f"  khớp: {counts} → {n_ok}/{len(ann)} nốt; N1 lát khớp 1-1 = {n1['matched_1to1']['min_area_1']['n_slices']}, "
        f"mọi cụm SEG = {n1['all_seg_clusters']['min_area_1']['n_slices']} (Table 4: {TARGET_LUNA16})")
    out = {
        "n_positive_scans": int(len(pos)),
        "n_annotations": int(len(ann)),
        "match_status": counts,
        "match_rate": round(n_ok / max(len(ann), 1), 4),
        "n_scans_direction_not_identity": int((~luna["direction_is_identity"].astype(bool)).sum()),
        "n_general_frames": int(sum(res["report"][0].get("n_general_frames", 0) for res in results if res["report"])),
        "n_scan_errors": int(sum(1 for res in results if res["report"] and res["report"][0].get("status") == "error")),
        "n1": n1,
        "n6_center_offset_px": offset_summary([[o for o, a in zip(m["offsets"], m["areas"]) if a >= min_area]
                                               for m in matched]),
        "match_report_csv": "survey_match_report.csv",
    }
    return out, {"ann_by": ann_by, "seg_by": seg_by, "match_df": match_df, "pos": pos}


# ---------------------------------------------------------------------------
# 1.3 Hình chồng mask + histogram HU (B6, B8, B9, B10, B17)
# ---------------------------------------------------------------------------
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _read_scan(luna16_dir: Path, row, ctx: dict, clevel: float, lidc_dir: Path):
    import SimpleITK as sitk

    img = sitk.ReadImage(str(luna16_dir / row.mhd_rel_path))
    vol = sitk.GetArrayFromImage(img).astype(np.float32)  # (Z, Y, X)
    clusters = build_luna_clusters(img, ctx["seg_by"].get(row.series_uid, []), lidc_dir, clevel, vol.shape)
    assign, _ = match_clusters(clusters, img, ctx["ann_by"][row.series_uid], row.series_uid)
    return img, vol, clusters, assign


def plot_overlays(ctx: dict, luna16_dir: Path, lidc_dir: Path, cfg: dict, out_dir: Path) -> list[str]:
    """5 PNG: mask đồng thuận (đỏ) + tâm annotations.csv (+ lục lam) + tâm 3D (x vàng) + tâm 2D lát (• hồng)."""
    plt = _plt()
    clevel = float(cfg["luna16"]["clevel"])
    lo, hi = (float(v) for v in cfg["common"]["hu_window"])
    md = ctx["match_df"]
    ok_uids = set(md.loc[md["status"].isin(["matched", "multi_cand"]), "series_uid"])
    cand = ctx["pos"][ctx["pos"]["series_uid"].isin(ok_uids) & (ctx["pos"]["n_seg_files"] > 0)]
    cand = cand.sort_values(["direction_is_identity", "series_uid"])  # Direction ≠ I lên trước
    names = []
    for k, row in enumerate(progress_iter(list(cand.head(N_OVERLAY).itertuples(index=False)), desc="Ảnh chồng mask",
                                          unit="scan"), 1):
        img, vol, clusters, assign = _read_scan(luna16_dir, row, ctx, clevel, lidc_dir)
        if not assign:
            continue
        a_idx, (pos, dist) = sorted(assign.items())[0]
        cm = clusters[pos]["cmask"] > 0
        cz3, cy3, cx3 = ndimage.center_of_mass(cm)
        cz = int(np.argmax(cm.sum(axis=(1, 2))))  # lát có diện tích nốt lớn nhất
        cy2, cx2 = ndimage.center_of_mass(cm[cz])
        _, h, w = vol.shape
        y0, y1 = max(int(round(cy3)) - CROP_HALF, 0), min(int(round(cy3)) + CROP_HALF, h)
        x0, x1 = max(int(round(cx3)) - CROP_HALF, 0), min(int(round(cx3)) + CROP_HALF, w)
        fig, ax = plt.subplots(figsize=(4.6, 4.8))
        ax.imshow(window_hu(vol[cz, y0:y1, x0:x1], lo, hi), cmap="gray", vmin=0, vmax=1)
        ax.contour(cm[cz, y0:y1, x0:x1], levels=[0.5], colors="r", linewidths=1)
        ax.plot(cx2 - x0, cy2 - y0, "m.", ms=7)
        ax.plot(cx3 - x0, cy3 - y0, "yx", ms=9, mew=1.5)
        for ann in ctx["ann_by"][row.series_uid]:  # vẽ sau cùng để dấu + không bị tâm 3D/2D che
            ix, iy, iz = world_to_voxel_batch(img, np.array([[ann["coordX"], ann["coordY"], ann["coordZ"]]]))[0]
            if abs(iz - cz) * img.GetSpacing()[2] <= ann["diameter_mm"] / 2:
                ax.plot(ix - x0, iy - y0, "c+", ms=18, mew=1.2)
        ax.set_title(f"…{row.series_uid[-8:]} z={cz} Dir=I:{bool(row.direction_is_identity)}\n"
                     f"ann#{a_idx} d={dist:.1f} mm | đỏ: mask, +: annotations, x: tâm 3D, •: tâm 2D", fontsize=8)
        ax.axis("off")
        name = f"survey_overlay_{k}_{row.series_uid[-8:]}.png"
        fig.tight_layout()
        fig.savefig(out_dir / name, dpi=150)
        plt.close(fig)
        names.append(name)
    log(f"  đã ghi {len(names)} ảnh chồng mask")
    return names


def survey_hu_and_patches(ctx: dict, ct: pd.DataFrame, luna16_dir: Path, lidc_dir: Path, cfg: dict,
                          out_dir: Path) -> dict:
    plt = _plt()
    log(f"[1.3] Lấy mẫu {N_HU} scan LUNA16: histogram HU (B9) + cắt patch đúng §5.3 (B6, B8, B17)…")
    clevel = float(cfg["luna16"]["clevel"])
    common = cfg["common"]
    cand = ctx["pos"][ctx["pos"]["n_seg_files"] > 0]
    sample = cand.sample(min(N_HU, len(cand)), random_state=0) if len(cand) else cand
    rng = np.random.default_rng(0)
    hu_vals, rows, errors = [], [], []
    for row in progress_iter(list(sample.itertuples(index=False)), desc="Mẫu HU", unit="scan"):
        try:
            img, vol, clusters, assign = _read_scan(luna16_dir, row, ctx, clevel, lidc_dir)
            sx, sy, sz = img.GetSpacing()
            nodules = []
            for a, (k, _) in sorted(assign.items()):
                vals = vol[clusters[k]["cmask"] > 0]
                hu_vals.append(rng.choice(vals, size=min(len(vals), 5000), replace=False))
                _, d2 = compute_nodule_diameters(clusters[k]["cmask"], (sz, sy, sx))
                nodules.append({"nodule_idx": clusters[k]["nodule_idx"], "n_readers": clusters[k]["n_readers"],
                                "diameter_mm": ctx["ann_by"][row.series_uid][a]["diameter_mm"], "diameter_2d_mm": d2,
                                "cmask": clusters[k]["cmask"]})
            if nodules:
                rows += extract_scan_patches(vol, (sz, sy, sx), nodules, patient_id=row.patient_id,
                                             series_uid=row.series_uid, scan_idx=int(row.scan_idx), common=common)[2]
        except Exception as exc:  # noqa: BLE001
            errors.append({"series_uid": row.series_uid, "error": f"{type(exc).__name__}: {exc}"[:300]})
    hu = np.concatenate(hu_vals) if hu_vals else np.zeros(0, np.float32)
    pr = pd.DataFrame(rows)
    spx = ct["pixel_spacing_x"].astype(float)
    out: dict[str, Any] = {"n_scans": int(len(sample)), "n_errors": len(errors), "errors": errors[:20]}
    if len(hu):
        out["B9_hu_in_mask"] = {
            **_pct(hu), "frac_gt_150": round(float((hu > 150).mean()), 4), "frac_gt_400": round(float((hu > 400).mean()), 4),
            "suggest_hu_window": "[-1000, 150]" if np.percentile(hu, 95) <= 150 else "[-1000, 400]",
        }
    if len(pr):
        ar = pr["area_nodule_px"].to_numpy(dtype=float)
        out["n_patches_sample"] = int(len(pr))
        out["B6_area_nodule_px"] = {**_pct(ar), "frac_lt_5": round(float((ar < 5).mean()), 4),
                                    "frac_lt_10": round(float((ar < 10).mean()), 4)}
        out["B8_frac_other_nodules"] = round(float((pr["n_other_nodules"] > 0).mean()), 4)
        out["B17_frac_touches_border"] = round(float(pr["touches_border"].astype(bool).mean()), 4)
    out["B10_pixel_spacing_lidc"] = {"median_mm": round(float(spx.median()), 4), "frac_lt_1mm": round(float((spx < 1).mean()), 4),
                                     "suggest": "resample_mm: null" if (spx < 1).mean() > 0.5 else "cân nhắc resample_mm: 1.0"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].hist(hu, bins=120, range=(-1100, 600), color="tab:blue")
    for v, c in ((150, "orange"), (400, "r")):
        ax[0].axvline(v, color=c, ls="--", lw=1, label=f"{v} HU")
    ax[0].set_title(f"HU trong mask đồng thuận — {len(sample)} scan LUNA16 (B9)", fontsize=9)
    ax[0].legend(fontsize=8)
    if len(pr):
        ax[1].hist(pr["area_nodule_px"], bins=60, color="tab:green")
    ax[1].set_title("area_nodule_px theo lát (B6)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "survey_hu_hist.png", dpi=150)
    plt.close(fig)
    out["figure"] = "survey_hu_hist.png"
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lidc-dir", default=None, help="Thư mục LIDC-IDRI (mặc định paths.lidc_raw của --config)")
    parser.add_argument("--luna16-dir", default=None, help="Thư mục LUNA16 (mặc định paths.luna16_raw của --config)")
    parser.add_argument("--index-dir", default="data/index", help="Thư mục chỉ mục Phase 1 (tự chạy build_index nếu thiếu)")
    parser.add_argument("--out-dir", default="data/index", help="Nơi ghi survey_*.json/csv/png")
    parser.add_argument("--config", default="configs/data.yaml", help="Config dữ liệu")
    parser.add_argument("--workers", type=int, default=None, help="Số luồng đọc SEG/.mhd (mặc định common.workers)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()
    cfg = load_config(args.config)
    lidc_dir = Path(args.lidc_dir or cfg["paths"]["lidc_raw"])
    luna16_dir = Path(args.luna16_dir or cfg["paths"]["luna16_raw"])
    index_dir, out_dir = Path(args.index_dir), Path(args.out_dir)
    workers = int(args.workers if args.workers is not None else cfg["common"].get("workers", 2))
    for d in (lidc_dir, luna16_dir):
        if not d.is_dir():
            raise SystemExit(f"Không thấy thư mục dữ liệu: {d}")
    out_dir.mkdir(parents=True, exist_ok=True)

    index_summary = ensure_index(index_dir, lidc_dir, luna16_dir, workers)
    ct = pd.read_csv(index_dir / "ct_scans.csv", dtype={"series_uid": str, "patient_id": str})
    seg = pd.read_csv(index_dir / "seg_index.csv", dtype={"ref_series_uid": str, "patient_id": str, "nodule_key": str,
                                                          "seg_rel_path": str})
    luna = pd.read_csv(index_dir / "luna16_scans.csv", dtype={"series_uid": str, "patient_id": str, "mhd_rel_path": str})
    luna["patient_id"] = luna["patient_id"].fillna("")
    checks = integrity_checks(index_summary, luna, cfg)
    if bool(cfg["common"].get("exclude_label_anomaly", True)):  # [F] P1-BUG1: loại 90 ca QIN CT challenge
        seg = seg[~seg["label_anomaly"].astype(bool)]

    lidc = survey_lidc(seg, ct, lidc_dir, cfg, out_dir, workers)

    def stats_fn(cl: pd.DataFrame, clevel: float) -> dict[str, dict]:
        return cluster_stats_cached(cl, lidc_dir, clevel, ct, out_dir / f"survey_cluster_stats_clevel{clevel}.json", workers)

    luna16, ctx = survey_luna16(luna, seg, ct, stats_fn, luna16_dir, lidc_dir, cfg, out_dir, workers)
    overlays = plot_overlays(ctx, luna16_dir, lidc_dir, cfg, out_dir)
    b_checks = survey_hu_and_patches(ctx, ct, luna16_dir, lidc_dir, cfg, out_dir)

    summary = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seconds": round(time.time() - t0, 1),
        "config": Path(args.config).as_posix(),
        "data_config": {k: cfg[k] for k in ("common", "lidc", "luna16")},
        "lidc_dir": lidc_dir.as_posix(),
        "luna16_dir": luna16_dir.as_posix(),
        "index_dir": index_dir.as_posix(),
        "integrity_1_1": {"all_ok": all(c["ok"] for c in checks), "checks": checks},
        "lidc_1_2a": lidc,
        "luna16_1_2b": luna16,
        "phase_1_3": {"overlay_pngs": overlays, **b_checks},
    }
    save_json_atomic(out_dir / "survey_summary.json", summary)
    log(f"Xong sau {format_eta(time.time() - t0)} → {out_dir / 'survey_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
