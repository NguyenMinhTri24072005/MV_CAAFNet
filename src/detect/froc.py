"""Giải mã ứng viên, 3D Sphere NMS, khớp chuẩn LUNA16, FROC/CPM, Recall@Top-K — SPECS §15.4, OPEN_ISSUES `Z10`.

Thuần NumPy/SciPy (không `torch`) để dùng chung cho `eval_det` (PyTorch), cổng parity của `export_det_bundle` (ONNX) và
lõi phục vụ Phase 16. Mọi tọa độ là `crop_1mm` (mm, lưới 1 mm) của scan.

- `decode_window`: đỉnh cục bộ `M_C == MaxPool3d(M_C, 3)` có `score ≥ score_thresh` → cầu `(z, y, x, r, score)` với tâm
  `ws + (i + 0,5 + Δ)·R`; bỏ ứng viên trong dải `edge_mm` sát mặt cửa sổ nằm **bên trong** khối (cửa sổ kề phủ chỗ đó).
- `sphere_nms`: sắp giảm theo `score`, loại cầu `b` nếu `SIoU(a, b) > τ` hoặc `d ≤ max(r_a, r_b, min_dist)` (`Z10`).
- `match_scan`: dự đoán trúng nốt thật nếu `d ≤ max(r_gt, 3 mm)`; mỗi nốt chỉ ứng viên điểm cao nhất là `TP`, các ứng viên
  trúng còn lại tính `FP` (SPECS §15.4; `duplicates_as_fp=False` = giao thức gốc `noduleCADEvaluationLUNA16.py` bỏ qua
  chúng); ứng viên không trúng nốt nào mà rơi vào vùng `annotations_excluded` (`d ≤ r_ex`) bị bỏ qua.
- `froc_curve` / `cpm`: như `noduleCADEvaluationLUNA16.py` — mỗi ngưỡng điểm cho một điểm `(FP/scan, sensitivity)`,
  `np.interp` tại 7 mốc `0,125 … 8 FP/scan`, `CPM` = trung bình; KTC 95% bootstrap theo bệnh nhân.
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
from scipy import ndimage

from src.detect import sphere
from src.detect.coords_3d import (HU_WINDOW, PAD_HU_I16, coord_maps, extract_window, normalize_volume,
                                  sliding_window_grid)

FROC_FPS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
TOPK_RECALL = (1, 3, 5, 10)
CAND_COLUMNS = ["z", "y", "x", "r", "score"]


# ---------------------------------------------------------------------------
# Giải mã & NMS
# ---------------------------------------------------------------------------
def local_maxima(prob: np.ndarray, score_thresh: float) -> np.ndarray:
    """Chỉ số `(K, 3)` các đỉnh cục bộ 3×3×3 (`MaxPool3d(3, stride 1, pad 1)`) có `prob ≥ score_thresh`."""
    p = np.asarray(prob, np.float32)
    mx = ndimage.maximum_filter(p, size=3, mode="constant", cval=-np.inf)
    return np.argwhere((p == mx) & (p >= float(score_thresh)))


def decode_window(prob, radius, offset, stride: int, window_start=(0, 0, 0), score_thresh: float = 0.05,
                  crop_shape=None, patch: int = 96, edge_mm: float = 8.0, max_per_window: int | None = None) -> np.ndarray:
    """Đầu ra 1 mức của 1 cửa sổ (`prob/radius (G,G,G)`, `offset (3,G,G,G)`) → mảng ứng viên `(K, 5)`."""
    prob = np.asarray(prob, np.float32).reshape(np.shape(prob)[-3:])
    radius = np.asarray(radius, np.float32).reshape(np.shape(radius)[-3:])
    offset = np.asarray(offset, np.float32).reshape((3,) + np.shape(offset)[-3:])
    idx = local_maxima(prob, score_thresh)
    if not len(idx):
        return np.zeros((0, 5), np.float64)
    ws = np.asarray(window_start, np.float64)
    off = offset[:, idx[:, 0], idx[:, 1], idx[:, 2]].T
    ctr = ws + (idx + 0.5 + off) * float(stride)
    out = np.column_stack([ctr, radius[idx[:, 0], idx[:, 1], idx[:, 2]], prob[idx[:, 0], idx[:, 1], idx[:, 2]]])
    if crop_shape is not None and edge_mm > 0:
        shape = np.asarray(crop_shape, np.float64)
        rel = ctr - ws
        lo_in = ws > 0                                  # mặt thấp nằm bên trong khối → có cửa sổ kề
        hi_in = ws + patch < shape                      # mặt cao nằm bên trong khối
        drop = np.any((lo_in & (rel < edge_mm)) | (hi_in & (rel > patch - edge_mm)), axis=1)
        out = out[~drop]
    out = out[np.argsort(-out[:, 4], kind="stable")]
    return out[:max_per_window] if max_per_window else out


def sphere_nms(cands: np.ndarray, siou_thresh: float = 0.2, min_dist_mm: float = 3.0,
               max_keep: int | None = None) -> np.ndarray:
    """3D Sphere NMS (`Z10`): giữ cầu điểm cao, loại cầu có `SIoU > τ` hoặc tâm cách `≤ max(r_a, r_b, min_dist)`.

    Tối ưu (kết quả trùng từng phần tử với bản tính `SIoU` cho mọi cặp): `sphere.siou` chỉ được gọi trên các cầu chưa bị
    loại theo khoảng cách và **có thể giao nhau** — `sphere.center_distance` (cùng `ε`) `< r_a + r_b`; ngoài miền đó
    `regime` = rời nhau nên `SIoU = 0` không thể `> τ` khi `τ ≥ 0` (`τ < 0` → tính trên mọi cầu như cũ).
    """
    c = np.asarray(cands, np.float64).reshape(-1, 5)
    if not len(c):
        return c
    c = c[np.argsort(-c[:, 4], kind="stable")]
    alive = np.ones(len(c), bool)
    keep = []
    for i in range(len(c)):
        if not alive[i]:
            continue
        keep.append(i)
        if max_keep and len(keep) >= max_keep:
            break
        rest = np.flatnonzero(alive[i + 1:]) + (i + 1)
        if not len(rest):
            continue
        d = np.sqrt(((c[rest, :3] - c[i, :3]) ** 2).sum(1))
        kill = d <= np.maximum(np.maximum(c[rest, 3], c[i, 3]), min_dist_mm)
        cand = ~kill
        if siou_thresh >= 0:
            cand &= sphere.center_distance(c[rest, :3], c[i, :3]) < c[rest, 3] + c[i, 3]
        if cand.any():
            sub = rest[cand]
            kill[cand] = sphere.siou(c[sub, :3], c[sub, 3], c[i, :3], c[i, 3]) > siou_thresh
        alive[rest[kill]] = False
    return c[keep]


ModelFn = Callable[[np.ndarray], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]


def infer_volume(model_fn: ModelFn, vol_hu: np.ndarray, strides: Sequence[int], *, patch: int = 96,
                 sw_stride: int = 64, coord: bool = False, score_thresh: float = 0.05, edge_mm: float = 8.0,
                 nms_siou: float = 0.2, nms_min_dist_mm: float = 3.0, max_candidates: int = 100,
                 batch: int = 1, norm_mode: str = "zscore", hu_mean: float | None = None,
                 hu_std: float | None = None, hu_window=HU_WINDOW) -> np.ndarray:
    """Suy luận toàn khối bằng cửa sổ trượt `patch³` (bước `sw_stride`) → ứng viên sau Sphere NMS `(K, 5)` (crop_1mm).

    `model_fn(x [B, C, P, P, P] float32)` trả list theo mức (cùng thứ tự `strides`) các bộ `(prob, radius, offset)` NumPy
    `[B, 1|3, G, G, G]` — dùng được cho cả PyTorch lẫn ONNX Runtime. `vol_hu` (`int16`, có thể là `np.memmap`) được
    chuẩn hóa **một lần cho cả khối** bằng `normalize_volume(norm_mode, hu_mean, hu_std, hu_window)`, rồi cắt cửa sổ với
    giá trị đệm = `normalize_volume(PAD_HU_I16)` — trùng từng bit với cắt (đệm `-1000 HU`) trước rồi chuẩn hóa từng cửa sổ
    vì phép chuẩn hóa là phép toán từng phần tử `float32`.
    """
    starts = sliding_window_grid(vol_hu.shape, patch, sw_stride)
    norm_kw = {"hu_mean": hu_mean, "hu_std": hu_std, "hu_window": hu_window}
    vol_n = normalize_volume(vol_hu, norm_mode, **norm_kw)
    pad_n = normalize_volume(np.array([PAD_HU_I16], np.int16), norm_mode, **norm_kw)[0]
    cands = []
    for i in range(0, len(starts), int(batch)):
        chunk = starts[i:i + int(batch)]
        xs = []
        for s in chunk:
            img = extract_window(vol_n, s, patch, pad_value=pad_n)[None]
            xs.append(np.concatenate([img, coord_maps(s, vol_hu.shape, patch)]) if coord else img)
        outs = model_fn(np.stack(xs).astype(np.float32))
        for lv, R in zip(outs, strides):
            prob, rad, off = lv
            for b, s in enumerate(chunk):
                cands.append(decode_window(prob[b], rad[b], off[b], int(R), s, score_thresh, vol_hu.shape, patch,
                                           edge_mm))
    allc = np.concatenate(cands) if cands else np.zeros((0, 5))
    return sphere_nms(allc, nms_siou, nms_min_dist_mm, max_candidates)


# ---------------------------------------------------------------------------
# Khớp chuẩn LUNA16 & FROC
# ---------------------------------------------------------------------------
def hit_matrix(cands: np.ndarray, gts: np.ndarray, hit_min_mm: float = 3.0) -> np.ndarray:
    """`H[c, g] = d(ĉ, c_gt) ≤ max(r_gt, hit_min_mm)`."""
    c = np.asarray(cands, np.float64).reshape(-1, 5)
    g = np.asarray(gts, np.float64).reshape(-1, 4)
    if not len(c) or not len(g):
        return np.zeros((len(c), len(g)), bool)
    d = np.sqrt(((c[:, None, :3] - g[None, :, :3]) ** 2).sum(-1))
    return d <= np.maximum(g[None, :, 3], float(hit_min_mm))


def match_scan(cands: np.ndarray, gts: np.ndarray, ignored: np.ndarray | None = None, hit_min_mm: float = 3.0,
               duplicates_as_fp: bool = True) -> dict[str, np.ndarray]:
    """Khớp ứng viên 1 scan. Trả `cand_status` (1 TP, 0 FP, -1 bỏ qua), `gt_score` (điểm TP cao nhất, `-inf` nếu sót),
    `gt_cand` (chỉ số ứng viên TP, `-1`), `gt_dist` (mm)."""
    c = np.asarray(cands, np.float64).reshape(-1, 5)
    g = np.asarray(gts, np.float64).reshape(-1, 4)
    H = hit_matrix(c, g, hit_min_mm)
    status = np.zeros(len(c), np.int8)
    gt_score = np.full(len(g), -np.inf)
    gt_cand = np.full(len(g), -1, np.int64)
    gt_dist = np.full(len(g), np.nan)
    for j in range(len(g)):
        hits = np.flatnonzero(H[:, j])
        if len(hits):
            best = hits[np.argmax(c[hits, 4])]
            gt_score[j], gt_cand[j] = c[best, 4], best
            gt_dist[j] = float(np.sqrt(((c[best, :3] - g[j, :3]) ** 2).sum()))
    is_tp = np.zeros(len(c), bool)
    is_tp[gt_cand[gt_cand >= 0]] = True
    any_hit = H.any(axis=1) if len(g) else np.zeros(len(c), bool)
    status[is_tp] = 1
    dup = any_hit & ~is_tp
    status[dup] = 0 if duplicates_as_fp else -1
    ig = np.asarray(ignored if ignored is not None else np.zeros((0, 4)), np.float64).reshape(-1, 4)
    if len(ig) and len(c):
        d = np.sqrt(((c[:, None, :3] - ig[None, :, :3]) ** 2).sum(-1))
        in_ex = (d <= ig[None, :, 3]).any(axis=1)
        status[in_ex & ~any_hit] = -1
    return {"cand_status": status, "gt_score": gt_score, "gt_cand": gt_cand, "gt_dist": gt_dist}


def froc_curve(gt_scores: np.ndarray, fp_scores: np.ndarray, n_scans: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Điểm FROC `(fps, sens, thresholds)` tại mọi ngưỡng điểm phân biệt (giảm dần), bắt đầu từ `(0, 0)`."""
    gt = np.asarray(gt_scores, np.float64)
    fp = np.asarray(fp_scores, np.float64)
    n_gt = len(gt)
    finite = gt[np.isfinite(gt)]
    th = np.unique(np.concatenate([finite, fp]))[::-1]
    if not len(th) or n_gt == 0:
        return np.zeros(1), np.zeros(1), np.array([np.inf])
    gt_sorted = np.sort(finite)
    fp_sorted = np.sort(fp)
    tp_cnt = len(gt_sorted) - np.searchsorted(gt_sorted, th, side="left")
    fp_cnt = len(fp_sorted) - np.searchsorted(fp_sorted, th, side="left")
    fps = np.concatenate([[0.0], fp_cnt / max(int(n_scans), 1)])
    sens = np.concatenate([[0.0], tp_cnt / n_gt])
    return fps, sens, np.concatenate([[np.inf], th])


def sens_at_fps(fps: np.ndarray, sens: np.ndarray, points: Sequence[float] = FROC_FPS) -> np.ndarray:
    """Nội suy như `noduleCADEvaluationLUNA16.py` (`np.interp`; tại hoành độ trùng lấy điểm cuối = sensitivity cao nhất)."""
    return np.interp(np.asarray(points, np.float64), np.asarray(fps, np.float64), np.asarray(sens, np.float64))


def cpm(gt_scores, fp_scores, n_scans: int, points: Sequence[float] = FROC_FPS) -> tuple[float, np.ndarray]:
    fps, sens, _ = froc_curve(gt_scores, fp_scores, n_scans)
    s = sens_at_fps(fps, sens, points)
    return float(np.mean(s)), s


def evaluate_scans(per_scan: dict[str, dict[str, np.ndarray]], hit_min_mm: float = 3.0,
                   duplicates_as_fp: bool = True) -> dict[str, Any]:
    """`per_scan[sid] = {"cands": (K,5), "gts": (M,4), "ignored": (L,4), "patient_id": str}` → bảng khớp đầy đủ."""
    rows_gt, rows_fp = [], []
    scans_by_patient: dict[str, list[str]] = {}
    for sid, d in per_scan.items():
        scans_by_patient.setdefault(str(d.get("patient_id", sid)), []).append(sid)
        m = match_scan(d["cands"], d["gts"], d.get("ignored"), hit_min_mm, duplicates_as_fp)
        c = np.asarray(d["cands"], np.float64).reshape(-1, 5)
        g = np.asarray(d["gts"], np.float64).reshape(-1, 4)
        pid = str(d.get("patient_id", sid))
        for j in range(len(g)):
            k = int(m["gt_cand"][j])
            rows_gt.append({"scan_id": sid, "patient_id": pid, "gt_idx": j, "r_gt": g[j, 3],
                            "score": float(m["gt_score"][j]), "dist": float(m["gt_dist"][j]),
                            "r_pred": float(c[k, 3]) if k >= 0 else np.nan,
                            "rank": int((c[:, 4] > c[k, 4]).sum()) + 1 if k >= 0 else -1})
        for k in np.flatnonzero(m["cand_status"] == 0):
            rows_fp.append({"scan_id": sid, "patient_id": pid, "score": float(c[k, 4])})
    return {"gt": rows_gt, "fp": rows_fp, "n_scans": len(per_scan), "scans_by_patient": scans_by_patient}


def recall_at_topk(per_scan: dict[str, dict[str, np.ndarray]], ks: Sequence[int] = TOPK_RECALL,
                   hit_min_mm: float = 3.0) -> dict[str, float]:
    """Tỷ lệ nốt thật có ít nhất 1 ứng viên trúng trong `K` ứng viên điểm cao nhất của scan."""
    tot = 0
    hit = {int(k): 0 for k in ks}
    for d in per_scan.values():
        c = np.asarray(d["cands"], np.float64).reshape(-1, 5)
        g = np.asarray(d["gts"], np.float64).reshape(-1, 4)
        tot += len(g)
        if not len(g) or not len(c):
            continue
        c = c[np.argsort(-c[:, 4], kind="stable")]
        H = hit_matrix(c, g, hit_min_mm)
        for k in hit:
            hit[k] += int(H[:k].any(axis=0).sum())
    return {f"recall@{k}": (hit[k] / tot if tot else float("nan")) for k in hit}


def summarize(per_scan: dict[str, dict[str, np.ndarray]], hit_min_mm: float = 3.0, n_boot: int = 1000,
              seed: int = 2024, duplicates_as_fp: bool = True) -> dict[str, Any]:
    """FROC/CPM + KTC 95% bootstrap theo bệnh nhân + Recall@Top-K + sai số tâm / bán kính trên nốt trúng."""
    ev = evaluate_scans(per_scan, hit_min_mm, duplicates_as_fp)
    gt_s = np.array([r["score"] for r in ev["gt"]], np.float64)
    fp_s = np.array([r["score"] for r in ev["fp"]], np.float64)
    score, sens = cpm(gt_s, fp_s, ev["n_scans"])
    fps, sens_curve, th = froc_curve(gt_s, fp_s, ev["n_scans"])
    det = [r for r in ev["gt"] if np.isfinite(r["score"])]
    ce = np.array([r["dist"] for r in det], np.float64)
    re = np.array([abs(r["r_pred"] - r["r_gt"]) for r in det], np.float64)
    out: dict[str, Any] = {
        "n_scans": ev["n_scans"], "n_nodules": len(gt_s), "n_detected": int(np.isfinite(gt_s).sum()),
        "n_fp": len(fp_s), "cpm": score, "sens_at_fps": {str(f): float(s) for f, s in zip(FROC_FPS, sens)},
        "max_sensitivity": float(np.isfinite(gt_s).mean()) if len(gt_s) else float("nan"),
        **recall_at_topk(per_scan, TOPK_RECALL, hit_min_mm),
        "center_error_mm": _stats(ce), "radius_error_mm": _stats(re),
        "duplicates_as_fp": bool(duplicates_as_fp), "hit_min_mm": float(hit_min_mm),
    }
    if n_boot and len(gt_s):
        out["cpm_ci95"] = bootstrap_cpm(ev, n_boot, seed)
    out["_curve"] = {"fps": fps.tolist(), "sens": sens_curve.tolist(), "thresholds": th.tolist()}
    out["_rows"] = ev
    return out


def _stats(x: np.ndarray) -> dict[str, float]:
    if not len(x):
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "p95": float("nan")}
    return {"n": int(len(x)), "mean": float(np.mean(x)), "median": float(np.median(x)),
            "p95": float(np.percentile(x, 95))}


def bootstrap_cpm(ev: dict[str, Any], n_boot: int = 1000, seed: int = 2024) -> dict[str, float]:
    """KTC 95% (phân vị 2,5–97,5) của CPM khi lấy mẫu lại **bệnh nhân** có hoàn lại (mọi scan của BN đi cùng nhau,
    kể cả scan không có nốt / không có FP — chúng vẫn góp vào mẫu số FP/scan)."""
    sbp = ev.get("scans_by_patient") or {}
    pids = sorted(set(sbp) | {r["patient_id"] for r in ev["gt"]} | {r["patient_id"] for r in ev["fp"]})
    n_sc_of = {p: max(len(sbp.get(p, [])), 1) for p in pids}
    gt_by: dict[str, list[float]] = {p: [] for p in pids}
    fp_by: dict[str, list[float]] = {p: [] for p in pids}
    for r in ev["gt"]:
        gt_by[r["patient_id"]].append(r["score"])
    for r in ev["fp"]:
        fp_by[r["patient_id"]].append(r["score"])
    rng = np.random.default_rng(int(seed))
    vals = []
    for _ in range(int(n_boot)):
        pick = rng.integers(0, len(pids), len(pids))
        g = np.concatenate([np.asarray(gt_by[pids[i]], np.float64) for i in pick] or [np.zeros(0)])
        f = np.concatenate([np.asarray(fp_by[pids[i]], np.float64) for i in pick] or [np.zeros(0)])
        if not len(g):
            continue
        vals.append(cpm(g, f, sum(n_sc_of[pids[i]] for i in pick))[0])
    v = np.asarray(vals)
    if not len(v):
        return {"low": float("nan"), "high": float("nan"), "n_boot": 0, "seed": int(seed)}
    return {"low": float(np.percentile(v, 2.5)), "high": float(np.percentile(v, 97.5)), "n_boot": int(len(v)),
            "seed": int(seed)}


# Tên theo SPECS Phụ lục C (`compute_froc`) — cùng hàm với `summarize`.
compute_froc = summarize
