"""Thống kê dùng chung cho báo cáo Detector và đánh giá ngoại viện (SPECS §19.2, PLAN 20.2b). Không cần torch.

`cpm_draws` tính CPM của nhiều mẫu bootstrap theo bệnh nhân cùng lúc bằng trọng số, cho đúng giá trị của `froc.cpm` trên từng mẫu
nhưng nhanh hơn hàng chục lần. Các Detector dùng chung ma trận `draws` nên hiệu CPM là hiệu ghép cặp.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.detect import froc
from src.external_report import bootstrap_mean_ci, holm, patient_paired_test

PerPatient = Mapping[str, Mapping[str, Any]]      # {bn: {"gt_scores": [điểm | None nếu sót], "fp_scores": [...], "n_scans": k}}


def per_patient_scores(per_scan: Mapping[str, Mapping[str, Any]], hit_min_mm: float = 3.0, duplicates_as_fp: bool = True) -> dict[str, dict]:
    """Khớp ứng viên bằng `froc.evaluate_scans` rồi gom điểm TP / FP theo bệnh nhân."""
    ev = froc.evaluate_scans(per_scan, hit_min_mm, duplicates_as_fp)
    out = {p: {"gt_scores": [], "fp_scores": [], "n_scans": len(s)} for p, s in sorted(ev["scans_by_patient"].items())}
    for r in ev["gt"]:
        out[r["patient_id"]]["gt_scores"].append(float(r["score"]) if np.isfinite(r["score"]) else None)
    for r in ev["fp"]:
        out[r["patient_id"]]["fp_scores"].append(float(r["score"]))
    return out


def patient_draws(n_patients: int, n_boot: int, seed: int) -> np.ndarray:
    """Chỉ số bệnh nhân được rút có hoàn lại, `(n_boot, n_patients)`."""
    rng = np.random.default_rng(int(seed))
    return np.stack([rng.integers(0, n_patients, n_patients) for _ in range(int(n_boot))]) if n_boot else np.zeros((0, n_patients), int)


def cpm_draws(pp: PerPatient, pids: Sequence[str], draws: np.ndarray, chunk: int = 500) -> np.ndarray:
    """CPM của từng mẫu bootstrap; mẫu không có nốt thật nào cho `nan`."""
    n_pat = len(pids)
    score, owner, is_tp = [], [], []
    for i, p in enumerate(pids):
        for key, tp in (("gt_scores", True), ("fp_scores", False)):
            s = [v for v in pp[p][key] if v is not None]
            score += s
            owner += [i] * len(s)
            is_tp += [tp] * len(s)
    order = np.argsort(-np.asarray(score, float), kind="stable")
    sc, own, tp = np.asarray(score, float)[order], np.asarray(owner, int)[order], np.asarray(is_tp, bool)[order]
    last = np.flatnonzero(np.r_[sc[1:] != sc[:-1], True]) if len(sc) else np.zeros(0, int)   # hết nhóm cùng điểm
    n_gt = np.array([len(pp[p]["gt_scores"]) for p in pids], float)
    n_scan = np.array([pp[p]["n_scans"] for p in pids], float)
    points, out = np.asarray(froc.FROC_FPS), []
    # Phần đuôi sau mốc 8 FP/scan không ảnh hưởng CPM: thử trên đoạn đầu trước, chỉ tính cả dãy khi có mẫu chưa vượt mốc
    n_fp = np.cumsum(~tp)[last] if len(sc) else np.zeros(0, int)
    head = int(np.searchsorted(n_fp, 2 * points[-1] * n_scan.sum())) + 1
    for i in range(0, len(draws), chunk):
        w = np.stack([np.bincount(d, minlength=n_pat) for d in draws[i:i + chunk]]).astype(float)
        g_all, n_all = w @ n_gt, w @ n_scan
        for cols in ([last[:head], last] if head < len(last) else [last]):
            m = int(cols[-1]) + 1 if len(cols) else 0
            we = w[:, own[:m]]
            cum_tp, cum_fp = np.cumsum(we * tp[:m], axis=1)[:, cols], np.cumsum(we * ~tp[:m], axis=1)[:, cols]
            if not len(cols) or np.all(cum_fp[:, -1] > points[-1] * n_all):
                break
        for t, f, g, n in zip(cum_tp, cum_fp, g_all, n_all):
            out.append(np.interp(points, np.r_[0.0, f / n], np.r_[0.0, t / g]).mean() if g else np.nan)
    return np.asarray(out, float)


def _ci(v: np.ndarray) -> list[float | None]:
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None]


def compare_cpm(per_patient: Mapping[str, PerPatient], base: str, n_boot: int = 10000, seed: int = 2024) -> dict[str, dict[str, Any]]:
    """`{tên: {cpm, ci95, delta, delta_ci95, p_boot}}`; hiệu so với `base` ghép cặp theo bệnh nhân, cùng một ma trận rút."""
    pids = sorted(per_patient[base])
    for k, pp in per_patient.items():
        if sorted(pp) != pids:
            raise ValueError(f"{k} và {base} không cùng tập bệnh nhân")
    draws, one = patient_draws(len(pids), n_boot, seed), np.arange(len(pids))[None]
    val = {k: float(cpm_draws(pp, pids, one)[0]) for k, pp in per_patient.items()}
    boot = {k: cpm_draws(pp, pids, draws) for k, pp in per_patient.items()}
    out = {}
    for k in per_patient:
        d = boot[k] - boot[base]
        d = d[np.isfinite(d)]
        p = min(1.0, 2.0 * min((np.sum(d <= 0) + 1) / (len(d) + 1), (np.sum(d >= 0) + 1) / (len(d) + 1))) if len(d) and k != base else None
        out[k] = {"cpm": val[k], "ci95": _ci(boot[k]), "delta": val[k] - val[base] if k != base else None,
                  "delta_ci95": _ci(d) if k != base else [None, None], "p_boot": None if p is None else float(p), "n_patients": len(pids),
                  "n_boot": int(n_boot), "seed": int(seed)}
    return out


def patient_cpm(pp: PerPatient) -> pd.Series:
    """Phần đóng góp CPM trong `[0, 1]` của từng bệnh nhân có nốt thật, để kiểm định ghép cặp.

    Tại mỗi mốc FP/scan (nội suy tuyến tính giữa hai ngưỡng kề như `froc.cpm`), nốt được tính là trúng hoặc sót; lấy trung bình 7 mốc rồi
    trung bình các nốt của bệnh nhân. Khi mỗi bệnh nhân có đúng một nốt, trung bình của chuỗi này bằng CPM."""
    pids = sorted(p for p in pp if pp[p]["gt_scores"])
    gt = [np.array([-np.inf if v is None else v for v in pp[p]["gt_scores"]], float) for p in pids]
    fp = np.sort(np.array([v for p in pp for v in pp[p]["fp_scores"]], float))
    n_scans = sum(pp[p]["n_scans"] for p in pp)
    thr = np.unique(np.concatenate([fp, *gt]))[::-1] if pids else np.zeros(0)
    thr = thr[np.isfinite(thr)]
    fps = np.r_[0.0, (len(fp) - np.searchsorted(fp, thr, side="left")) / n_scans]
    points = np.asarray(froc.FROC_FPS)
    # hai điểm vận hành kề mốc và trọng số nội suy, cùng quy ước với np.interp (mốc trùng → điểm cuối)
    j = np.clip(np.searchsorted(fps, points, side="right") - 1, 0, len(fps) - 1)
    k = np.minimum(j + 1, len(fps) - 1)
    gap = fps[k] - fps[j]
    w = np.where(gap > 0, (points - fps[j]) / np.where(gap > 0, gap, 1.0), 0.0)
    level = np.r_[np.inf, thr]
    return pd.Series([float(np.mean([(1 - w) * (s >= level[j]) + w * (s >= level[k]) for s in g])) for g in gt], index=pids, dtype=float)


def mean_block(values, n_boot: int = 10000, seed: int = 2024) -> dict[str, Any]:
    """Trung bình theo bệnh nhân + KTC 95% bootstrap; bỏ giá trị không hữu hạn (ví dụ sai số thể tích của ca trượt)."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    lo, hi = bootstrap_mean_ci(v, n_boot, seed)
    return {"mean": float(v.mean()) if len(v) else None, "ci95": [lo, hi], "median": float(np.median(v)) if len(v) else None, "n": int(len(v))}


def paired_family(scores: Mapping[str, pd.Series], pairs: Sequence[tuple[str, str]], n_boot: int = 10000, seed: int = 2024) -> list[dict[str, Any]]:
    """Wilcoxon signed-rank ghép cặp theo bệnh nhân cho từng cặp `(A, B)` + Holm trong cả họ. `scores` ở thang `[0, 1]`, hiệu ở điểm %."""
    out = []
    for a, b in pairs:
        if a in scores and b in scores:
            t = patient_paired_test(scores[a], scores[b], n_boot, seed)
            if t["n_ties"] == t["n_patients"]:                 # mọi hiệu bằng 0: không có bằng chứng khác nhau
                t["wilcoxon_p"] = 1.0
            out.append({"a": a, "b": b, **t})
    for t, p in zip(out, holm([t["wilcoxon_p"] for t in out])):
        t["wilcoxon_p_holm"] = p
        t["holm_family_size"] = len(out)
    return out


def clean(o: Any) -> Any:
    """Đổi kiểu NumPy sang Python và NaN / Inf thành `None` để ghi JSON chuẩn."""
    if isinstance(o, Mapping):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, np.generic):
        o = o.item()
    return None if isinstance(o, float) and not math.isfinite(o) else o
