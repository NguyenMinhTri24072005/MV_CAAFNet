"""Đánh giá ghép nối đầu–cuối `Detector → CAAF-ResUNet` (SPECS §17.1–17.3, OPEN_ISSUES `Z12`) — 0 `torch`.

    cd app/backend
    uv run python -X utf8 -m caafseg.eval.e2e_eval --luna16-dir <LUNA16 thô> --splits ../../data/splits/detect_luna16.json \
        --nsclc-dir ../../data/NSCLC-Radiogenomics --model-store ../../models [--detect-model id@ver] [--seg-model id@ver] \
        [--top-k 3 5] [--min-score 0.37] [--n-boot 10000] [--seed 2024] [--out-dir ../../reports/detect]

Đo đúng hệ thống phục vụ: nạp 1 bundle Detector (`caafseg.detect`, `registry_detect.yaml`) + 1 bundle Segmentor
(`caafseg.bundle.load_model`, `registry.yaml`), đọc CT gốc bằng `caafseg.io.read_volume` (MHD LUNA16 / DICOM NSCLC) —
cùng đường với `POST /studies` → `/detect` → `/segmentations` của ứng dụng web.

**Tầng 1 — Detector độc lập** (tập `test` LUNA16 theo `--splits` + 66 BN NSCLC theo `--selected`): mỗi ca chạy
`detect(min_score = 0,05, max_candidates = 100)` (giải mã đầy đủ như `eval_det`), khớp **trong tọa độ thế giới (mm)**:
ứng viên trúng nốt nếu `d ≤ max(r_gt, 3 mm)`; vùng `annotations_excluded` của LUNA16 (`diameter < 0 → 10 mm`) bỏ qua.
FROC tại 7 mốc `0,125 … 8 FP/scan`, CPM + KTC 95% bootstrap theo BN, Recall@Top-K (`1, 3, 5, 10`), Center Error / sai
số bán kính (mm) trên nốt trúng, giây `detect` trung bình & p95 — mọi phép chấm gọi lại `src.detect.froc` (không chép
công thức). NSCLC: nốt thật = trọng tâm 3D mặt nạ SEG, `r = d_2D / 2` (như `preprocess_3d`).

**Tầng 2 — ghép nối** (ca có mặt nạ GT 3D: 66 BN NSCLC; bản LUNA16 thô không có SEG 3D nên ghi `available: false`).
Gợi ý như giao diện: `score ≥ --min-score` (mặc định `default_score_thresh` của bundle), tối đa 10, sắp giảm theo score.
Giao thức khóa cứng trước khi chạy (`Z12`):
- `auto_top1`: chỉ xét ứng viên hạng 1 — trúng khối u GT thì đưa vào `caafseg.segment`, ngược lại **Miss**.
- `assisted_top{K}` (`K ∈ --top-k`, mặc định 3, 5): trong K gợi ý đầu, chọn ứng viên **trúng** có score cao nhất đưa
  vào `caafseg.segment`; không có ứng viên trúng → **Miss**.
Miss → `Dice 3D = 0` (vẫn tính vào trung bình toàn tập); thất bại phân đoạn (không thấy nốt) → Dice 0 như `click_eval`.
Báo cáo mỗi giao thức: Miss rate, Dice 3D toàn tập, Dice 3D trên nhóm trúng, sai số thể tích tương đối, sai số đường
kính 2D, giây `detect + segment` — KTC 95% bootstrap percentile theo BN (`bootstrap_mean_ci`, giá trị theo BN sắp theo
`patient_id`, `--n-boot`, `--seed`).

**Phân rã 3 nguồn sai số** (§17.2) với `reports/external/click_eval.json` (+ `click_eval_runs.csv` nếu có, để ghép cặp
đúng nhóm BN trúng): (1) do bỏ sót = Dice_trúng − Dice_toàn_tập; (2) do lệch tâm tự động = Dice_click(j=0, nhóm trúng)
− Dice_trúng; (3) giới hạn nội tại Segmentor = 1 − Dice_click(j=0, 66 BN); cộng phần chênh nhóm (click toàn tập − click
nhóm trúng) thì tổng đúng bằng `1 − Dice_toàn_tập`.

**Cổng thăng hạng** (§17.3) là hàm thuần `check_promotion_gates(...)`; tiêu chí khóa sẵn trong mọi báo cáo
(`promotion_criteria`). Đầu ra: `<out-dir>/e2e_<tag>.md`, `e2e_<tag>.json`, `e2e_<tag>_<ds>_candidates.csv`,
`e2e_<tag>_<ds>_nodules.csv`, `e2e_<tag>_<ds>_froc.csv`, `e2e_<tag>_nsclc_cases.csv` (đủ để tái tính độc lập).
`<tag>` = `baseline_v<ver>` khi Detector là bản `production`, `<stage>_v<ver>` nếu khác (`E2E_EVAL_TAG` ghi đè).

Biến môi trường: `ORT_PROVIDER=cuda` (Colab GPU, cần `onnxruntime-gpu`), `DET_MAX_BATCH` (lô cửa sổ 96³),
`E2E_EVAL_RESUME=1` (cache kết quả từng ca, ghi atomic vào `<out-dir>/.cache/<tag>/`, chạy lại bỏ qua ca đã có cache
cùng khóa bundle / tham số).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import inspect
import json
import math
import os
import platform
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from caafseg import _ctutils
from caafseg._ctutils import import_src
from caafseg.eval.click_eval import compare_masks, load_case

froc = import_src("src.detect.froc")

FROC_FPS = tuple(froc.FROC_FPS)
TOPK_RECALL = tuple(froc.TOPK_RECALL)
HIT_MIN_MM = 3.0                         # [P] d ≤ max(r_gt, 3 mm) (SPECS §15.4, Z12)
DEFAULT_TOP_K = (3, 5)                   # [A] Z12: Assisted Top-3 / Top-5
UI_MAX_CANDIDATES = 10                   # số gợi ý tối đa giao diện hiện (SPECS §16.2)
TIER1_MAX_CANDIDATES = 100               # = MAX_CANDIDATES_LIMIT, giải mã đầy đủ cho FROC
TIER1_MIN_SCORE = 0.05                   # = DECODE_SCORE_FLOOR của eval_det / caafseg.detect
EXCLUDED_DEFAULT_DIAMETER_MM = 10.0      # [P] noduleCADEvaluationLUNA16.py: diameter < 0 → 10 mm
RSS_BUDGET_MB = 2252.8                   # Z7: caafseg + caafdet ≤ 2,2 GB
CACHE_VERSION = 1
RESUME_ENV = "E2E_EVAL_RESUME"
TAG_ENV = "E2E_EVAL_TAG"
DATASETS = ("luna16", "nsclc")
T2_METRICS = ["hit", "miss", "dice_3d", "iou_3d", "rel_volume_err", "abs_rel_volume_err", "diam_2d_err_mm",
              "abs_diam_2d_err_mm", "seg_failure", "seconds_detect", "seconds_segment", "seconds_total"]
PCT_METRICS = {"hit", "miss", "dice_3d", "iou_3d", "rel_volume_err", "abs_rel_volume_err", "seg_failure"}

# Tiêu chí thăng hạng khai báo trước (SPECS §17.3) — khóa cứng, ghi nguyên vào mọi báo cáo
PROMOTION_CRITERIA: dict[str, Any] = {
    "spec": "SPECS §17.3",
    "locked": True,
    "gate1": {"dataset": "luna16", "rule": "ΔCPM > 0 hoặc ci95_low(ΔCPM) > -0.01", "ci_low_min": -0.01},
    "gate2": {"dataset": "nsclc", "rule": "Recall@Top-5(mới) ≥ Recall@Top-5(cũ) và ci95_low(ΔDice3D Assisted Top-5) > -0.01",
              "protocol": "assisted_top5", "ci_low_min": -0.01},
    "gate3": {"rule": "parity ONNX đạt, peak_rss_mb ≤ 2252.8, có model card, SHA256SUMS hợp lệ",
              "peak_rss_mb_max": RSS_BUDGET_MB},
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Đánh giá ghép nối Detector → CAAF-ResUNet (SPECS §17.1)")
    p.add_argument("--luna16-dir", default=None, help="Thư mục LUNA16 thô (subset*/<uid>.mhd + annotations*.csv)")
    p.add_argument("--nsclc-dir", default=None, help="Thư mục NSCLC-Radiogenomics (CT/, SEG/)")
    p.add_argument("--splits", default=None, help="detect_luna16.json (danh sách scan của tập test)")
    p.add_argument("--selected", default=None, help="Danh sách ca NSCLC (mặc định <nsclc-dir>/nsclc_selected.csv)")
    p.add_argument("--model-store", default="models", help="MODEL_STORE (bundle + registry.yaml + registry_detect.yaml)")
    p.add_argument("--detect-model", default=None, help="Detector id@version hoặc thư mục bundle (mặc định production)")
    p.add_argument("--seg-model", default=None, help="Segmentor id@version hoặc thư mục bundle (mặc định production)")
    p.add_argument("--top-k", type=int, nargs="+", default=list(DEFAULT_TOP_K), help="K của Assisted Top-K (1..10)")
    p.add_argument("--min-score", type=float, default=None,
                   help="Ngưỡng gợi ý Tầng 2 (mặc định default_score_thresh của bundle Detector)")
    p.add_argument("--n-boot", type=int, default=10000, help="Số mẫu bootstrap theo bệnh nhân")
    p.add_argument("--seed", type=int, default=2024, help="Seed bootstrap")
    p.add_argument("--out-dir", default="reports/detect", help="Thư mục báo cáo")
    return p


# ---------------------------------------------------------------------------
# Hàm thuần: chọn điểm khởi tạo (Z12)
# ---------------------------------------------------------------------------
def protocol_names(top_k: Iterable[int] = DEFAULT_TOP_K) -> list[str]:
    ks = sorted({int(k) for k in top_k})
    if not ks or ks[0] < 1 or ks[-1] > UI_MAX_CANDIDATES:
        raise ValueError(f"--top-k phải thuộc [1, {UI_MAX_CANDIDATES}]")
    return ["auto_top1"] + [f"assisted_top{k}" for k in ks]


def protocol_k(name: str) -> int:
    return 1 if name == "auto_top1" else int(name.removeprefix("assisted_top"))


def candidate_array(cands: Sequence[dict[str, Any]]) -> np.ndarray:
    """Ứng viên → mảng `(K, 5)` `[world_x, world_y, world_z, r_mm, score]`, sắp giảm theo score (ổn định theo hạng)."""
    if not len(cands):
        return np.zeros((0, 5), np.float64)
    a = np.array([[*c["world_xyz"], float(c["diameter_mm"]) / 2.0, float(c["score"])] for c in cands], np.float64)
    return a[np.argsort(-a[:, 4], kind="stable")]


def ui_suggestions(cands: np.ndarray, min_score: float, limit: int = UI_MAX_CANDIDATES) -> np.ndarray:
    """Gợi ý giao diện hiện ra: `score ≥ min_score`, Top-`limit` (đầu vào đã sắp giảm theo score)."""
    c = np.asarray(cands, np.float64).reshape(-1, 5)
    return c[c[:, 4] >= float(min_score) - 1e-12][: int(limit)]


def select_seed(cands: np.ndarray, gt: Sequence[float], k: int, hit_min_mm: float = HIT_MIN_MM) -> dict[str, Any]:
    """Chọn điểm khởi tạo trong `k` gợi ý đầu (đã sắp giảm theo score) cho khối u GT `(x, y, z, r)` (cùng hệ mm).

    Trúng nếu `d ≤ max(r_gt, hit_min_mm)`; nhiều ứng viên trúng → ứng viên trúng **score cao nhất** (hòa → hạng nhỏ hơn).
    Trả `{hit, index (0-based trong danh sách), rank (1-based), dist_mm, n_hits}`; không trúng → `index = None`."""
    c = np.asarray(cands, np.float64).reshape(-1, 5)[: int(k)]
    g = np.asarray(gt, np.float64).reshape(4)
    if not len(c):
        return {"hit": False, "index": None, "rank": None, "dist_mm": None, "n_hits": 0}
    d = np.sqrt(((c[:, :3] - g[None, :3]) ** 2).sum(-1))
    hits = np.flatnonzero(d <= max(float(g[3]), float(hit_min_mm)))
    if not len(hits):
        return {"hit": False, "index": None, "rank": None, "dist_mm": None, "n_hits": 0}
    best = int(hits[np.lexsort((hits, -c[hits, 4]))][0])
    return {"hit": True, "index": best, "rank": best + 1, "dist_mm": float(d[best]), "n_hits": int(len(hits))}


def miss_metrics() -> dict[str, float]:
    """Ca trượt: Dice = IoU = 0, sai số thể tích / đường kính bỏ trống (không có mặt nạ)."""
    nan = float("nan")
    return {"dice_3d": 0.0, "iou_3d": 0.0, "rel_volume_err": nan, "abs_rel_volume_err": nan, "diam_2d_err_mm": nan,
            "abs_diam_2d_err_mm": nan, "seg_failure": 0.0}


def accepts_radius(seg_fn: Callable[..., Any]) -> bool:
    """`seg_fn` có nhận `radius_mm` không (chữ ký cũ chỉ có điểm click)."""
    ps = inspect.signature(seg_fn).parameters
    return "radius_mm" in ps or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in ps.values())


def score_case_tier2(case: dict[str, Any], cands: np.ndarray, cand_zyx: Sequence[Sequence[int]], gt: Sequence[float],
                     protocols: Sequence[str], seg_fn: Callable[..., tuple[dict[str, float], float]],
                     min_score: float, seconds_detect: float) -> list[dict[str, Any]]:
    """Chấm một ca theo mọi giao thức. `cands` (đã sắp) + `cand_zyx` (voxel nguyên gốc cùng thứ tự);
    `seg_fn(click_zyx, radius_mm=r̂) → (chỉ số mặt nạ của compare_masks, giây segment)` — gọi tối đa 1 lần cho mỗi ứng
    viên; r̂ là bán kính Detector dự đoán (SPECS §20.5), bỏ qua nếu `seg_fn` không nhận `radius_mm`."""
    sugg = ui_suggestions(cands, min_score)
    with_radius = accepts_radius(seg_fn)
    cache: dict[int, tuple[dict[str, float], float]] = {}
    rows = []
    for proto in protocols:
        sel = select_seed(sugg, gt, protocol_k(proto))
        row = {**case, "protocol": proto, "k": protocol_k(proto), "n_suggestions": int(len(sugg)),
               "hit": float(sel["hit"]), "miss": float(not sel["hit"]), "seed_rank": sel["rank"],
               "seed_dist_mm": sel["dist_mm"], "seed_score": None, "seed_z": None, "seed_y": None, "seed_x": None,
               "n_hits_in_k": sel["n_hits"], "seconds_detect": float(seconds_detect)}
        if sel["hit"]:
            i = int(sel["index"])
            if i not in cache:
                kw = {"radius_mm": float(sugg[i, 3])} if with_radius else {}
                cache[i] = seg_fn(tuple(int(v) for v in cand_zyx[i]), **kw)
            m, sec = cache[i]
            z, y, x = (int(v) for v in cand_zyx[i])
            row.update({**m, "seed_score": float(sugg[i, 4]), "seed_z": z, "seed_y": y, "seed_x": x,
                        "seg_failure": float(m.get("failure", 0.0)), "seconds_segment": float(sec)})
            row.pop("failure", None)
        else:
            row.update({**miss_metrics(), "seconds_segment": 0.0})
        row["seconds_total"] = row["seconds_detect"] + row["seconds_segment"]
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Hàm thuần: tổng hợp + bootstrap theo BN
# ---------------------------------------------------------------------------
def bootstrap_ci(values, n_boot: int, seed: int) -> tuple[float | None, float | None]:
    from src.external_report import bootstrap_mean_ci

    return bootstrap_mean_ci(values, n_boot=int(n_boot), seed=int(seed))


def per_patient_table(rows: Sequence[dict[str, Any]], protocol: str, metrics: Sequence[str] = T2_METRICS):
    """Bảng theo BN (trung bình các ca của BN; NSCLC 1 ca/BN), sắp theo `patient_id` — thứ tự cố định cho bootstrap."""
    import pandas as pd

    df = pd.DataFrame([r for r in rows if r["protocol"] == protocol])
    if df.empty:
        return pd.DataFrame(columns=list(metrics))
    df = df.assign(patient_id=df["patient_id"].astype(str))
    return df.groupby("patient_id", sort=True)[list(metrics)].mean(numeric_only=True).sort_index()


def _block(v: np.ndarray, n_boot: int, seed: int) -> dict[str, Any]:
    fin = v[np.isfinite(v)]
    lo, hi = bootstrap_ci(fin, n_boot, seed)
    return {"mean": float(fin.mean()) if len(fin) else None, "ci95": [lo, hi],
            "median": float(np.median(fin)) if len(fin) else None, "n": int(len(fin))}


def summarize_tier2(rows: Sequence[dict[str, Any]], protocols: Sequence[str], n_boot: int, seed: int) -> dict[str, Any]:
    """Mỗi giao thức: Miss rate, Dice 3D toàn tập (Miss = 0), Dice 3D trên nhóm trúng, sai số thể tích / đường kính
    (chỉ ca trúng có mặt nạ), giây detect + segment — trung bình + KTC 95% bootstrap theo BN."""
    out: dict[str, Any] = {}
    for proto in protocols:
        pp = per_patient_table(rows, proto)
        if pp.empty:
            out[proto] = {"n_patients": 0}
            continue
        hit = pp["hit"].to_numpy(np.float64)
        dice = pp["dice_3d"].to_numpy(np.float64)
        blk: dict[str, Any] = {"n_patients": int(len(pp)), "n_hit": int(np.round(hit.sum())), "k": protocol_k(proto)}
        blk["miss_rate"] = _block(pp["miss"].to_numpy(np.float64), n_boot, seed)
        blk["dice_3d_all"] = _block(dice, n_boot, seed)
        blk["dice_3d_hit"] = _block(np.where(hit > 0.5, dice, np.nan), n_boot, seed)
        blk["iou_3d_all"] = _block(pp["iou_3d"].to_numpy(np.float64), n_boot, seed)
        for m in ("rel_volume_err", "abs_rel_volume_err", "diam_2d_err_mm", "abs_diam_2d_err_mm", "seg_failure",
                  "seconds_detect", "seconds_segment", "seconds_total"):
            blk[m] = _block(pp[m].to_numpy(np.float64), n_boot, seed)
        tot = pp["seconds_total"].to_numpy(np.float64)
        blk["seconds_total_p95"] = float(np.percentile(tot, 95)) if len(tot) else None
        out[proto] = blk
    return out


def per_patient_dice(rows: Sequence[dict[str, Any]], protocols: Sequence[str]) -> dict[str, dict[str, float]]:
    """`{giao_thức: {patient_id: Dice 3D (Miss = 0)}}` — lưu vào JSON để cổng §17.3 ghép cặp theo BN."""
    out = {}
    for proto in protocols:
        pp = per_patient_table(rows, proto, ["dice_3d"])
        out[proto] = {str(pid): float(v) for pid, v in pp["dice_3d"].items()}
    return out


def tier1_per_scan(cases: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """`case` (cache / kết quả detect) → `per_scan` của `froc`: cands `(K,5)` `[x, y, z, r, score]` mm thế giới."""
    out = {}
    for c in cases:
        out[c["case_id"]] = {"cands": candidate_array(c["candidates"]),
                             "gts": np.asarray(c["gts"], np.float64).reshape(-1, 4),
                             "ignored": np.asarray(c.get("ignored") or [], np.float64).reshape(-1, 4),
                             "patient_id": str(c["patient_id"])}
    return out


def tier1_per_patient(ev: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Điểm TP (None = sót) / điểm FP / số scan của từng BN — đủ để tính lại CPM và bootstrap ΔCPM ghép cặp."""
    sbp = ev.get("scans_by_patient") or {}
    pids = sorted(set(sbp) | {r["patient_id"] for r in ev["gt"]} | {r["patient_id"] for r in ev["fp"]})
    out: dict[str, dict[str, Any]] = {p: {"gt_scores": [], "fp_scores": [], "n_scans": max(len(sbp.get(p, [])), 1)}
                                      for p in pids}
    for r in ev["gt"]:
        out[r["patient_id"]]["gt_scores"].append(float(r["score"]) if np.isfinite(r["score"]) else None)
    for r in ev["fp"]:
        out[r["patient_id"]]["fp_scores"].append(float(r["score"]))
    return out


def _pp_arrays(pp: dict[str, dict[str, Any]], pids: Sequence[str]) -> tuple[np.ndarray, np.ndarray, int]:
    g = [(-np.inf if s is None else float(s)) for p in pids for s in pp[p]["gt_scores"]]
    f = [float(s) for p in pids for s in pp[p]["fp_scores"]]
    return np.asarray(g, np.float64), np.asarray(f, np.float64), int(sum(pp[p]["n_scans"] for p in pids))


def cpm_from_per_patient(pp: dict[str, dict[str, Any]], pids: Sequence[str] | None = None) -> float:
    pids = sorted(pp) if pids is None else list(pids)
    g, f, n = _pp_arrays(pp, pids)
    return float(froc.cpm(g, f, n)[0]) if len(g) else float("nan")


def bootstrap_delta_cpm(cand_pp: dict[str, dict[str, Any]], base_pp: dict[str, dict[str, Any]], n_boot: int = 10000,
                        seed: int = 2024) -> dict[str, Any]:
    """ΔCPM = CPM(mới) − CPM(cũ) trên các BN chung; KTC 95% bootstrap **ghép cặp** theo BN (cùng mẫu BN cho 2 bundle)."""
    pids = sorted(set(cand_pp) & set(base_pp))
    if not pids:
        return {"delta": None, "ci95": [None, None], "n_patients": 0, "n_boot": 0, "seed": int(seed)}
    delta = cpm_from_per_patient(cand_pp, pids) - cpm_from_per_patient(base_pp, pids)
    rng = np.random.default_rng(int(seed))
    vals = []
    for _ in range(int(n_boot)):
        pick = [pids[i] for i in rng.integers(0, len(pids), len(pids))]
        gc_, fc_, nc_ = _pp_arrays(cand_pp, pick)
        gb_, fb_, nb_ = _pp_arrays(base_pp, pick)
        if not len(gc_) or not len(gb_):
            continue
        vals.append(froc.cpm(gc_, fc_, nc_)[0] - froc.cpm(gb_, fb_, nb_)[0])
    v = np.asarray(vals, np.float64)
    ci = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None]
    return {"delta": float(delta), "ci95": ci, "n_patients": len(pids), "n_boot": int(len(v)), "seed": int(seed)}


def bootstrap_delta_mean(cand: dict[str, float], base: dict[str, float], n_boot: int = 10000,
                         seed: int = 2024) -> dict[str, Any]:
    """Hiệu trung bình ghép cặp theo BN (mới − cũ) + KTC 95% bootstrap (`bootstrap_mean_ci` trên hiệu từng BN)."""
    pids = sorted(set(cand) & set(base))
    d = np.array([float(cand[p]) - float(base[p]) for p in pids], np.float64)
    lo, hi = bootstrap_ci(d, n_boot, seed)
    return {"delta": float(d.mean()) if len(d) else None, "ci95": [lo, hi], "n_patients": len(pids),
            "n_boot": int(n_boot), "seed": int(seed)}


def summarize_tier1(cases: Sequence[dict[str, Any]], n_boot: int, seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """`(summary, phụ)` — summary = FROC/CPM/Recall@K/Center Error/sai số bán kính (`froc.summarize`) + giây detect;
    phụ = `_curve`, `_rows` (bảng nốt / FP) cho CSV."""
    per_scan = tier1_per_scan(cases)
    s = froc.summarize(per_scan, HIT_MIN_MM, n_boot=int(n_boot), seed=int(seed))
    extra = {"curve": s.pop("_curve"), "rows": s.pop("_rows"), "per_scan": per_scan}
    sec = np.array([float(c["seconds_detect"]) for c in cases], np.float64)
    s["seconds_detect"] = {"mean": float(sec.mean()) if len(sec) else None,
                           "p95": float(np.percentile(sec, 95)) if len(sec) else None, "n": int(len(sec))}
    s["n_windows_mean"] = float(np.mean([c.get("n_windows", 0) for c in cases])) if cases else None
    flags: dict[str, int] = {}
    for c in cases:
        for f in c.get("flags") or []:
            flags[f] = flags.get(f, 0) + 1
    s["flags"] = flags
    s["per_patient"] = tier1_per_patient(extra["rows"])
    return s, extra


# ---------------------------------------------------------------------------
# Hàm thuần: phân rã 3 nguồn sai số (§17.2)
# ---------------------------------------------------------------------------
def decompose_errors(tier2: dict[str, Any], click_eval: dict[str, Any] | None,
                     click_runs: Sequence[dict[str, Any]] | None = None,
                     hit_patients: Mapping[str, Sequence[str]] | None = None,
                     protocols: Sequence[str] | None = None) -> dict[str, Any]:
    """So `Auto Top-1` / `Assisted Top-K` với `click_eval` (`jitter = 0, 3, 6 px`).

    Với mỗi giao thức (D_all = Dice toàn tập, D_hit = Dice nhóm trúng, C0 = Dice click tâm thật `j = 0` trên toàn bộ BN,
    C0_hit = cùng chỉ số nhưng chỉ trên các BN trúng — cần `click_runs`, nếu thiếu dùng C0):
    (1) bỏ sót = D_hit − D_all; (2) lệch tâm tự động = C0_hit − D_hit; (3) nội tại Segmentor = 1 − C0;
    chênh nhóm = C0 − C0_hit. Tổng (1) + (2) + (3) + chênh nhóm = 1 − D_all (đúng đẳng thức)."""
    if not click_eval or "summary" not in click_eval:
        return {"available": False, "reason": "không có reports/external/click_eval.json"}
    cs = click_eval["summary"]
    jit = {j: cs[j]["dice_3d"]["mean"] for j in sorted(cs, key=lambda x: int(x)) if cs[j].get("dice_3d")}
    j0 = min(jit, key=lambda x: int(x)) if jit else None
    if j0 is None or jit[j0] is None:
        return {"available": False, "reason": "click_eval.json thiếu dice_3d"}
    c0 = float(jit[j0])
    runs_j0: dict[str, list[float]] = {}
    for r in click_runs or []:
        if int(float(r["jitter_px"])) == int(j0):
            runs_j0.setdefault(str(r["patient_id"]), []).append(float(r["dice_3d"]))
    click_j0 = {p: float(np.mean(v)) for p, v in runs_j0.items()}
    out: dict[str, Any] = {"available": True, "click_eval_model": (click_eval.get("meta") or {}).get("model"),
                           "click_dice_3d": {str(j): (float(v) if v is not None else None) for j, v in jit.items()},
                           "paired": False, "protocols": {}}
    for proto in protocols or list(tier2):
        blk = tier2.get(proto) or {}
        if not blk.get("n_patients"):
            continue
        d_all = float(blk["dice_3d_all"]["mean"])
        d_hit = blk["dice_3d_hit"]["mean"]
        hits = list((hit_patients or {}).get(proto) or [])
        paired = bool(click_j0 and hits and all(p in click_j0 for p in hits))
        c0_hit = float(np.mean([click_j0[p] for p in hits])) if paired else c0
        if d_hit is None:                                     # không có ca trúng
            comp = {"miss": 0.0 - d_all, "auto_centering": None, "segmentor": 1.0 - c0, "cohort": c0 - c0_hit}
        else:
            comp = {"miss": float(d_hit) - d_all, "auto_centering": c0_hit - float(d_hit), "segmentor": 1.0 - c0,
                    "cohort": c0 - c0_hit}
        total = sum(v for v in comp.values() if v is not None)
        out["protocols"][proto] = {"dice_3d_all": d_all, "dice_3d_hit": d_hit, "click_j0_all": c0,
                                   "click_j0_hit": c0_hit, "components": comp, "sum": total, "one_minus_dice_all": 1 - d_all,
                                   "n_hit": blk.get("n_hit"), "n_patients": blk.get("n_patients"), "paired": paired}
    out["paired"] = bool(out["protocols"]) and all(b["paired"] for b in out["protocols"].values())
    return out


# ---------------------------------------------------------------------------
# Hàm thuần: cổng thăng hạng (§17.3)
# ---------------------------------------------------------------------------
def check_promotion_gates(candidate_report: dict[str, Any], baseline_report: dict[str, Any], *, parity_passed: bool,
                          peak_rss_mb: float, has_model_card: bool, sha256_ok: bool, n_boot: int | None = None,
                          seed: int | None = None) -> dict[str, Any]:
    """3 cổng khai báo trước của SPECS §17.3 trên 2 báo cáo `e2e_eval` (cùng bộ ca). Trả từng cổng `passed` + số liệu +
    lý do; `passed` tổng = cả 3 cổng đạt. Bootstrap ghép cặp theo BN (`n_boot` / `seed` mặc định theo báo cáo mới)."""
    meta = candidate_report.get("meta") or {}
    nb = int(n_boot if n_boot is not None else meta.get("n_boot", 10000))
    sd = int(seed if seed is not None else meta.get("seed", 2024))
    crit = PROMOTION_CRITERIA
    gates: dict[str, Any] = {}

    # Cổng 1 — LUNA16 test: ΔCPM > 0 hoặc ci95_low(ΔCPM) > -0.01
    t1c = (candidate_report.get("tier1") or {}).get("luna16") or {}
    t1b = (baseline_report.get("tier1") or {}).get("luna16") or {}
    ppc = ((candidate_report.get("per_patient") or {}).get("tier1") or {}).get("luna16")
    ppb = ((baseline_report.get("per_patient") or {}).get("tier1") or {}).get("luna16")
    if ppc and ppb:
        dc = bootstrap_delta_cpm(ppc, ppb, nb, sd)
        lo = dc["ci95"][0]
        ok = bool((dc["delta"] is not None and dc["delta"] > 0) or (lo is not None and lo > crit["gate1"]["ci_low_min"]))
        gates["gate1"] = {"passed": ok, "delta_cpm": dc["delta"], "ci95": dc["ci95"], "cpm_candidate": t1c.get("cpm"),
                          "cpm_baseline": t1b.get("cpm"), "n_patients": dc["n_patients"], "rule": crit["gate1"]["rule"]}
    else:
        gates["gate1"] = {"passed": False, "reason": "thiếu Tầng 1 LUNA16 (per_patient) ở một trong hai báo cáo",
                          "rule": crit["gate1"]["rule"]}

    # Cổng 2 — 66 BN NSCLC: Recall@Top-5 không giảm và ci95_low(ΔDice3D Assisted Top-5) > -0.01
    proto = crit["gate2"]["protocol"]
    r5c = ((candidate_report.get("tier1") or {}).get("nsclc") or {}).get("recall@5")
    r5b = ((baseline_report.get("tier1") or {}).get("nsclc") or {}).get("recall@5")
    dpc = ((candidate_report.get("per_patient") or {}).get("tier2") or {}).get("nsclc", {}).get(proto)
    dpb = ((baseline_report.get("per_patient") or {}).get("tier2") or {}).get("nsclc", {}).get(proto)
    if r5c is None or r5b is None or not dpc or not dpb:
        gates["gate2"] = {"passed": False, "reason": f"thiếu Recall@5 / Dice {proto} NSCLC ở một trong hai báo cáo",
                          "rule": crit["gate2"]["rule"]}
    else:
        dd = bootstrap_delta_mean(dpc, dpb, nb, sd)
        recall_ok = float(r5c) >= float(r5b) - 1e-12
        lo = dd["ci95"][0]
        dice_ok = lo is not None and lo > crit["gate2"]["ci_low_min"]
        gates["gate2"] = {"passed": bool(recall_ok and dice_ok), "recall5_ok": bool(recall_ok), "dice_ok": bool(dice_ok),
                          "recall5_candidate": float(r5c), "recall5_baseline": float(r5b),
                          "delta_dice_3d": dd["delta"], "ci95": dd["ci95"], "n_patients": dd["n_patients"],
                          "protocol": proto, "rule": crit["gate2"]["rule"]}

    # Cổng 3 — vận hành & toàn vẹn
    rss_ok = peak_rss_mb is not None and math.isfinite(float(peak_rss_mb)) and float(peak_rss_mb) <= RSS_BUDGET_MB
    gates["gate3"] = {"passed": bool(parity_passed and rss_ok and has_model_card and sha256_ok),
                      "parity_passed": bool(parity_passed), "peak_rss_mb": float(peak_rss_mb) if peak_rss_mb is not None else None,
                      "rss_ok": bool(rss_ok), "has_model_card": bool(has_model_card), "sha256_ok": bool(sha256_ok),
                      "rule": crit["gate3"]["rule"]}
    return {"criteria": crit, "n_boot": nb, "seed": sd, **gates,
            "passed": all(gates[g]["passed"] for g in ("gate1", "gate2", "gate3"))}


# ---------------------------------------------------------------------------
# Đọc ca (LUNA16 test / NSCLC)
# ---------------------------------------------------------------------------
@dataclass
class CaseSpec:
    dataset: str
    case_id: str
    patient_id: str
    load: Callable[[], tuple[Any, np.ndarray, np.ndarray, np.ndarray | None]]   # → (Volume, gts, ignored, gt_mask)


def read_luna_csv(path: Path):
    import pandas as pd

    df = pd.read_csv(path, dtype={"seriesuid": str})
    need = {"seriesuid", "coordX", "coordY", "coordZ", "diameter_mm"}
    if need - set(df.columns):
        raise KeyError(f"{path.name} thiếu cột {sorted(need - set(df.columns))}")
    return df


def _first_file(root: Path, rels: Sequence[str]) -> Path | None:
    for r in rels:
        if (root / r).is_file():
            return root / r
    return None


def luna16_spheres(df, uid: str, excluded: bool = False) -> np.ndarray:
    """Hình cầu `(x, y, z, r)` mm thế giới của một scan; vùng loại trừ `diameter < 0 → 10 mm`."""
    sub = df[df["seriesuid"] == uid] if len(df) else df
    out = []
    for a in sub.itertuples(index=False):
        d = float(a.diameter_mm)
        if excluded and not d > 0:
            d = EXCLUDED_DEFAULT_DIAMETER_MM
        out.append([float(a.coordX), float(a.coordY), float(a.coordZ), d / 2.0])
    return np.asarray(out, np.float64).reshape(-1, 4)


def luna16_cases(luna_dir: str | Path, splits: str | Path, split: str = "test") -> list[CaseSpec]:
    """Tập `test` của `detect_luna16.json`; `.mhd` tìm dưới `luna_dir` (subset*/); BN theo `luna16_scans.csv` nếu có
    (cạnh dữ liệu hoặc `data/index/`), không thì BN = scan (tập test LUNA16 là 1 scan / BN)."""
    import pandas as pd

    from caafseg.io import read_volume

    root = Path(luna_dir)
    sp = json.loads(Path(splits).read_text(encoding="utf-8"))
    ids = [str(s) for s in sp[split]]
    ann_p = _first_file(root, ("annotations.csv", "evaluationScript/annotations/annotations.csv"))
    exc_p = _first_file(root, ("evaluationScript/annotations/annotations_excluded.csv", "annotations_excluded.csv"))
    if ann_p is None:
        raise FileNotFoundError(f"không thấy annotations.csv trong {root}")
    ann = read_luna_csv(ann_p)
    exc = read_luna_csv(exc_p) if exc_p else ann.iloc[0:0]
    mhd = {p.stem: p for p in root.rglob("*.mhd")}
    pid_of: dict[str, str] = {}
    for idx in (root / "luna16_scans.csv", Path(splits).resolve().parents[1] / "index" / "luna16_scans.csv"):
        if idx.is_file():
            t = pd.read_csv(idx, dtype={"series_uid": str, "patient_id": str})
            pid_of = dict(zip(t["series_uid"], t["patient_id"]))
            break
    out = []
    for uid in ids:
        def load(uid=uid):
            if uid not in mhd:
                raise FileNotFoundError(f"thiếu {uid}.mhd dưới {root}")
            vol = read_volume(mhd[uid])
            return vol, luna16_spheres(ann, uid), luna16_spheres(exc, uid, excluded=True), None
        out.append(CaseSpec("luna16", uid, pid_of.get(uid, uid), load))
    return out


def gt_sphere_from_mask(vol: Any, gt: np.ndarray) -> np.ndarray:
    """Khối u GT `(x, y, z, r)` mm thế giới: trọng tâm 3D mặt nạ → thế giới qua hình học của `Volume`;
    `r = d_2D / 2` (đường kính hình tròn cùng diện tích lát lớn nhất — như `preprocess_3d` của NSCLC)."""
    from scipy import ndimage

    m = np.asarray(gt) > 0
    if not m.any():
        raise ValueError("mặt nạ GT rỗng")
    c = np.asarray(ndimage.center_of_mass(m), np.float64)
    world = vol.index_to_world(c)
    d2 = float(_ctutils.compute_nodule_diameters(m, vol.spacing_zyx)[1])
    return np.array([*world, d2 / 2.0], np.float64)


def nsclc_cases(nsclc_dir: str | Path, selected: str | Path | None = None) -> list[CaseSpec]:
    from src.data.preprocess_nsclc import load_selected

    raw = Path(nsclc_dir)
    sel = load_selected(selected or raw / "nsclc_selected.csv")
    out = []
    for row in sel.to_dict("records"):
        def load(row=row):
            vol, gt = load_case(raw, row)
            return vol, gt_sphere_from_mask(vol, gt).reshape(1, 4), np.zeros((0, 4)), gt
        out.append(CaseSpec("nsclc", str(row["patient_id"]), str(row["patient_id"]), load))
    return out


# ---------------------------------------------------------------------------
# Cache từng ca (E2E_EVAL_RESUME=1)
# ---------------------------------------------------------------------------
def resume_enabled() -> bool:
    return (os.environ.get(RESUME_ENV) or "").strip().lower() in ("1", "true", "yes")


def cache_key(params: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:20]


def _safe_name(case_id: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in case_id)


def cache_path(cache_dir: Path, dataset: str, case_id: str) -> Path:
    return cache_dir / dataset / f"{_safe_name(case_id)}.json"


def read_cache(path: Path, key: str) -> dict[str, Any] | None:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if d.get("key") == key and d.get("cache_version") == CACHE_VERSION else None


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, default=_json_default), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Một ca
# ---------------------------------------------------------------------------
def run_case(spec: CaseSpec, det_bundle: Any, seg_bundle: Any, protocols: Sequence[str], min_score_ui: float,
             seg_options: Any = None) -> dict[str, Any]:
    """Đọc CT → detect (Tầng 1, giải mã đầy đủ) → Tầng 2 nếu có mặt nạ GT. Trả bản ghi JSON-được (cũng là nội dung cache)."""
    from caafseg.detect import detect
    from caafseg.segment import SegmentError, SegmentOptions, segment

    vol, gts, ignored, gt_mask = spec.load()
    res = detect(vol, det_bundle, min_score=TIER1_MIN_SCORE, max_candidates=TIER1_MAX_CANDIDATES)
    cands: list[dict[str, Any]] = [{"rank": c.cid, "zyx": list(c.zyx), "score": float(c.score), "diameter_mm": float(c.diameter_mm),
              "world_xyz": [float(v) for v in c.world_xyz]} for c in res.candidates]
    rec: dict[str, Any] = {"dataset": spec.dataset, "case_id": spec.case_id, "patient_id": spec.patient_id,
                           "shape_zyx": list(vol.shape), "spacing_zyx": [float(v) for v in vol.spacing_zyx],
                           "candidates": cands, "gts": np.asarray(gts).tolist(), "ignored": np.asarray(ignored).tolist(),
                           "seconds_detect": float(res.elapsed_s), "n_windows": int(res.n_windows),
                           "flags": list(res.flags), "lung_box_version": int(res.lung_box_version), "tier2": None}
    if gt_mask is not None:
        opts = seg_options or SegmentOptions()
        arr = candidate_array(cands)
        order = np.argsort(-np.array([c["score"] for c in cands]), kind="stable") if cands else np.zeros(0, int)
        zyx = [cands[i]["zyx"] for i in order]

        def seg_fn(click, radius_mm=None):
            t0 = time.perf_counter()
            r = radius_mm if radius_mm is not None and math.isfinite(radius_mm) and radius_mm > 0 else None
            try:
                pred = segment(vol, click, seg_bundle, replace(opts, radius_mm=r)).mask
            except SegmentError:
                pred = None
            return compare_masks(pred, gt_mask, vol.spacing_zyx), time.perf_counter() - t0

        case = {"dataset": spec.dataset, "case_id": spec.case_id, "patient_id": spec.patient_id}
        rec["tier2"] = score_case_tier2(case, arr, zyx, np.asarray(gts)[0], protocols, seg_fn, min_score_ui,
                                        float(res.elapsed_s))
    return rec                                    # vol / gt_mask hết tham chiếu khi hàm trả về (Z7)


# ---------------------------------------------------------------------------
# Báo cáo
# ---------------------------------------------------------------------------
def _pct(v, k=100.0, nd=1) -> str:
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v * k:.{nd}f}"


def _ci(block: dict[str, Any], pct: bool = True, nd: int = 1) -> str:
    if not block or block.get("mean") is None:
        return "—"
    k = 100.0 if pct else 1.0
    lo, hi = block.get("ci95") or [None, None]
    ci = f" [{lo * k:.{nd}f}, {hi * k:.{nd}f}]" if lo is not None and hi is not None else ""
    return f"{block['mean'] * k:.{nd}f}{ci}"


def render_md(report: dict[str, Any]) -> str:
    m = report["meta"]
    lines = [f"# Đánh giá ghép nối Detector → CAAF-ResUNet — `{m['tag']}` (SPECS §17.1)", "",
             f"- Detector `{m['detector']['label']}` (sha256 `{m['detector']['digest'][:12]}…`, stage "
             f"`{m['detector'].get('stage')}`, hộp phổi v{m['detector']['lung_box_version']}, `sw_stride = "
             f"{m['detector']['sw_stride']}`, lô {m['detector']['max_batch']}, ORT `{m['detector']['ort_provider']}`).",
             f"- Segmentor `{m['segmentor']['label']}` (sha256 `{m['segmentor']['digest'][:12]}…`, ngưỡng "
             f"{m['segmentor']['threshold']}, ORT `{m['segmentor']['ort_provider']}`).",
             f"- CT đọc bằng `caafseg.io.read_volume` (đúng đường ứng dụng). Trúng nếu `d ≤ max(r_gt, {HIT_MIN_MM:g} mm)` "
             f"(mm thế giới). Tầng 1: giải mã `score ≥ {TIER1_MIN_SCORE}`, ≤ {TIER1_MAX_CANDIDATES} ứng viên. Tầng 2: gợi ý "
             f"`score ≥ {m['min_score_ui']:.4f}`, ≤ {UI_MAX_CANDIDATES}.",
             f"- KTC 95% bootstrap percentile theo BN ({m['n_boot']} mẫu, seed {m['seed']}). {m['machine']}.", ""]
    head = (["Tập", "Scan", "Nốt", "CPM [KTC 95%]"] + [f"S@{f:g}" for f in FROC_FPS] + [f"R@{k}" for k in TOPK_RECALL]
            + ["Center err (mm)", "Sai số r (mm)", "detect s/ca (TB / p95)"])
    lines += ["## Tầng 1 — Detector độc lập", "", "| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for ds in DATASETS:
        t = (report.get("tier1") or {}).get(ds)
        if not t:
            continue
        ci = t.get("cpm_ci95") or {}
        cpm_s = f"{t['cpm'] * 100:.1f}" + (f" [{ci['low'] * 100:.1f}, {ci['high'] * 100:.1f}]" if ci.get("low") is not None else "")
        sens = " | ".join(_pct(t["sens_at_fps"][str(f)]) for f in FROC_FPS)
        rk = " | ".join(_pct(t.get(f"recall@{k}")) for k in TOPK_RECALL)
        lines.append(f"| {ds} | {t['n_scans']} | {t['n_nodules']} | {cpm_s} | {sens} | {rk} | "
                     f"{_pct(t['center_error_mm']['mean'], 1, 2)} | {_pct(t['radius_error_mm']['mean'], 1, 2)} | "
                     f"{_pct(t['seconds_detect']['mean'], 1, 2)} / {_pct(t['seconds_detect']['p95'], 1, 2)} |")
    t2 = (report.get("tier2") or {}).get("nsclc") or {}
    lines += ["", "## Tầng 2 — ghép nối Detector → CAAF-ResUNet (NSCLC)", ""]
    if t2.get("available") is False or not t2.get("protocols"):
        lines.append(f"- Không có: {t2.get('reason', 'không có ca NSCLC')}.")
    else:
        protos = list(t2["protocols"])
        rows = [("BN (trúng / tổng)", None), ("Miss rate (%)", "miss_rate"), ("Dice 3D toàn tập (%)", "dice_3d_all"),
                ("Dice 3D nhóm trúng (%)", "dice_3d_hit"), ("Sai số thể tích tương đối (%)", "rel_volume_err"),
                ("Sai số thể tích tuyệt đối (%)", "abs_rel_volume_err"), ("Sai số đường kính 2D (mm)", "diam_2d_err_mm"),
                ("Sai số đường kính 2D tuyệt đối (mm)", "abs_diam_2d_err_mm"), ("Thất bại phân đoạn (%)", "seg_failure"),
                ("Giây detect + segment / ca", "seconds_total")]
        lines += ["| Chỉ số | " + " | ".join(f"`{p}`" for p in protos) + " |", "|---|" + "---|" * len(protos)]
        for label, key in rows:
            if key is None:
                cells = [f"{t2['protocols'][p]['n_hit']} / {t2['protocols'][p]['n_patients']}" for p in protos]
            else:
                pct = key in PCT_METRICS or key in ("miss_rate", "dice_3d_all", "dice_3d_hit")
                cells = [_ci(t2["protocols"][p].get(key), pct=pct, nd=1 if pct else 2) for p in protos]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("| Giây detect + segment p95 | " + " | ".join(
            _pct(t2["protocols"][p].get("seconds_total_p95"), 1, 2) for p in protos) + " |")
    l2 = (report.get("tier2") or {}).get("luna16")
    if l2:
        lines.append(f"- LUNA16 Tầng 2: {l2.get('reason')}.")
    dec = report.get("decomposition") or {}
    lines += ["", "## Phân rã 3 nguồn sai số (§17.2, so với `click_eval`)", ""]
    if not dec.get("available"):
        lines.append(f"- Không có: {dec.get('reason')}.")
    else:
        cj = dec["click_dice_3d"]
        lines.append("- `click_eval` (click tâm GT + nhiễu): " + ", ".join(f"jitter {j} px = {_pct(v)}%" for j, v in cj.items())
                     + (" — ghép cặp đúng nhóm BN trúng (click_eval_runs.csv)." if dec["paired"] else
                        " — không ghép cặp được đủ BN trúng (thiếu click_eval_runs.csv hoặc khác bộ BN), dùng trung bình toàn tập."))
        lines += ["", "| Giao thức | Dice toàn tập | Dice nhóm trúng | Click j=0 nhóm trúng | (1) bỏ sót | (2) lệch tâm tự động | "
                  "(3) nội tại Segmentor | chênh nhóm | Tổng = 1 − Dice toàn tập |", "|---|---|---|---|---|---|---|---|---|"]
        for p, b in dec["protocols"].items():
            c = b["components"]
            lines.append(f"| `{p}` | {_pct(b['dice_3d_all'])} | {_pct(b['dice_3d_hit'])} | {_pct(b['click_j0_hit'])} | "
                         f"{_pct(c['miss'])} | {_pct(c['auto_centering'])} | {_pct(c['segmentor'])} | {_pct(c['cohort'])} | "
                         f"{_pct(b['sum'])} |")
        lines.append("- Đơn vị: điểm % Dice 3D. (1) = Dice nhóm trúng − Dice toàn tập; (2) = Dice click tâm thật (j = 0) trên "
                     "chính nhóm trúng − Dice nhóm trúng; (3) = 100% − Dice click j = 0 (66 BN).")
    lines += ["", "## Tiêu chí thăng hạng khai báo trước (§17.3, khóa cứng)", ""]
    for g in ("gate1", "gate2", "gate3"):
        lines.append(f"- **{g}**: {PROMOTION_CRITERIA[g]['rule']}")
    pg = report.get("promotion_gates") or {}
    lines.append(f"- Trạng thái: {'đã chấm' if pg.get('evaluated') else 'chưa chấm'} — {pg.get('note', '')}")
    errs = [e for ds in DATASETS for e in ((m.get('datasets') or {}).get(ds) or {}).get("errors", [])]
    if errs:
        lines += ["", "## Ca không đọc / chạy được", ""] + [f"- `{e['dataset']}/{e['case_id']}`: {e['error']}" for e in errs]
    lines += ["", "> Công cụ nghiên cứu, không phải thiết bị y tế, không dùng cho chẩn đoán. NSCLC: 1 người vẽ, 1 khối u mục "
              "tiêu/BN (nốt phụ thật có thể bị tính FP ở Tầng 1).", ""]
    return "\n".join(lines)


def write_csvs(out: Path, tag: str, tier1_extra: dict[str, dict[str, Any]], cases: dict[str, list[dict[str, Any]]],
               t2_rows: list[dict[str, Any]]) -> list[str]:
    import pandas as pd

    names = []
    for ds, ex in tier1_extra.items():
        rows = []
        for c in cases[ds]:
            arr = candidate_array(c["candidates"])
            ps = ex["per_scan"][c["case_id"]]
            st = froc.match_scan(arr, ps["gts"], ps["ignored"], HIT_MIN_MM)["cand_status"] if len(arr) else []
            srt = sorted(c["candidates"], key=lambda x: -x["score"])
            for k, cd in enumerate(srt):
                rows.append({"dataset": ds, "case_id": c["case_id"], "patient_id": c["patient_id"], "rank": k + 1,
                             "score": cd["score"], "r_mm": cd["diameter_mm"] / 2.0, "diameter_mm": cd["diameter_mm"],
                             "world_x": cd["world_xyz"][0], "world_y": cd["world_xyz"][1], "world_z": cd["world_xyz"][2],
                             "orig_z": cd["zyx"][0], "orig_y": cd["zyx"][1], "orig_x": cd["zyx"][2],
                             "status": {1: "TP", 0: "FP", -1: "ignored"}[int(st[k])]})
        for name, df in ((f"e2e_{tag}_{ds}_candidates.csv", pd.DataFrame(rows)),
                         (f"e2e_{tag}_{ds}_nodules.csv", pd.DataFrame(ex["rows"]["gt"])),
                         (f"e2e_{tag}_{ds}_froc.csv", pd.DataFrame(ex["curve"])),
                         (f"e2e_{tag}_{ds}_scans.csv", pd.DataFrame([
                             {"case_id": c["case_id"], "patient_id": c["patient_id"], "n_candidates": len(c["candidates"]),
                              "n_gts": len(c["gts"]), "n_ignored": len(c.get("ignored") or []),
                              "seconds_detect": c["seconds_detect"], "n_windows": c["n_windows"],
                              "flags": ";".join(c.get("flags") or [])} for c in cases[ds]]))):
            df.to_csv(out / name, index=False)
            names.append(name)
    if t2_rows:
        name = f"e2e_{tag}_nsclc_cases.csv"
        pd.DataFrame(t2_rows).to_csv(out / name, index=False)
        names.append(name)
    return names


def _json_default(o):
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return str(o)


def _clean(o):
    """NaN / inf → None đệ quy (JSON chuẩn)."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


# ---------------------------------------------------------------------------
# Chạy
# ---------------------------------------------------------------------------
def resolve_detector(model_store: str | Path, spec: str | None):
    """`(DetectorBundle, stage)`: thư mục bundle, `id@version` trong `registry_detect.yaml`, hoặc bản production."""
    from caafseg.detect import (DetectorError, default_detect_registry_path, find_entry, load_detect_registry,
                                load_detector_bundle, load_registry_entry, production_entry)

    if spec and Path(spec).is_dir():
        return load_detector_bundle(spec), None
    entries = load_detect_registry(default_detect_registry_path(model_store))
    entry = find_entry(entries, spec) if spec else production_entry(entries)
    if entry is None:
        raise DetectorError(f"không có Detector {spec or 'production'} trong registry_detect.yaml")
    return load_registry_entry(entry, model_store), str(entry.get("stage") or "")


def default_tag(det_bundle: Any, stage: str | None) -> str:
    env = (os.environ.get(TAG_ENV) or "").strip()
    if env:
        return _safe_name(env)
    if stage == "production":
        return f"baseline_v{det_bundle.version}"
    return _safe_name(f"{stage or det_bundle.id}_v{det_bundle.version}")


def machine_info() -> str:
    try:
        import onnxruntime as ort

        eps = ",".join(ort.get_available_providers())
    except Exception:  # noqa: BLE001
        eps = "?"
    return f"{platform.processor() or platform.machine()} ({platform.system()}), {os.cpu_count()} vCPU, ORT EPs: {eps}"


def load_click_eval(path: Path | None) -> tuple[dict[str, Any] | None, list[dict[str, Any]] | None]:
    if path is None or not Path(path).is_file():
        return None, None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    runs_p = Path(path).with_name("click_eval_runs.csv")
    runs = None
    if runs_p.is_file():
        import pandas as pd

        runs = pd.read_csv(runs_p, dtype={"patient_id": str}).to_dict("records")
    return payload, runs


def run_e2e_eval(luna16_dir: str | Path | None = None, nsclc_dir: str | Path | None = None,
                 splits: str | Path | None = None, selected: str | Path | None = None,
                 model_store: str | Path = "models", detect_model: str | None = None, seg_model: str | None = None,
                 top_k: Sequence[int] = DEFAULT_TOP_K, min_score: float | None = None, n_boot: int = 10000,
                 seed: int = 2024, out_dir: str | Path = "reports/detect", *, limit: int | None = None,
                 seg_options: Any = None, click_eval_path: str | Path | None = "default",
                 cases_override: dict[str, list[CaseSpec]] | None = None) -> dict[str, Any]:
    from caafseg.bundle import load_model

    if not (luna16_dir or nsclc_dir or cases_override):
        raise ValueError("cần ít nhất --luna16-dir hoặc --nsclc-dir")
    if luna16_dir and not splits and not cases_override:
        raise ValueError("--luna16-dir cần --splits (detect_luna16.json)")
    protocols = protocol_names(top_k)
    det, stage = resolve_detector(model_store, detect_model)
    seg = load_model(model_store, seg_model)
    min_ui = float(det.default_score_thresh if min_score is None else min_score)
    if not 0.0 <= min_ui <= 1.0:
        raise ValueError("--min-score phải thuộc [0, 1]")
    tag = default_tag(det, stage)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = out / ".cache" / tag
    resume = resume_enabled()
    key = cache_key({"v": CACHE_VERSION, "det": det.digest, "seg": seg.digest, "min_ui": min_ui, "protocols": protocols,
                     "hit_min_mm": HIT_MIN_MM, "t1": [TIER1_MIN_SCORE, TIER1_MAX_CANDIDATES], "lung_box": det.lung_box_version})

    specs: dict[str, list[CaseSpec]] = dict(cases_override or {})
    if not cases_override:
        if luna16_dir:
            specs["luna16"] = luna16_cases(luna16_dir, splits)  # type: ignore[arg-type]
        if nsclc_dir:
            specs["nsclc"] = nsclc_cases(nsclc_dir, selected)
    if limit:
        specs = {ds: s[: int(limit)] for ds, s in specs.items()}

    cases: dict[str, list[dict[str, Any]]] = {ds: [] for ds in specs}
    errors: dict[str, list[dict[str, str]]] = {ds: [] for ds in specs}
    n_cached = 0
    t_start = time.perf_counter()
    for ds, lst in specs.items():
        for i, sp in enumerate(lst):
            cp = cache_path(cache_dir, ds, sp.case_id)
            rec = read_cache(cp, key) if resume else None
            if rec is not None:
                n_cached += 1
                cases[ds].append(rec["record"])
                print(f"[{ds} {i + 1}/{len(lst)}] {sp.case_id}: cache", flush=True)
                continue
            try:
                r = run_case(sp, det, seg, protocols, min_ui, seg_options)
            except Exception as exc:  # noqa: BLE001 — ghi lại rồi bỏ qua ca (như click_eval)
                errors[ds].append({"dataset": ds, "case_id": sp.case_id, "error": f"{type(exc).__name__}: {exc}"})
                print(f"[{ds} {i + 1}/{len(lst)}] {sp.case_id}: LỖI {exc}", flush=True)
                continue
            cases[ds].append(r)
            if resume:
                write_json_atomic(cp, {"key": key, "cache_version": CACHE_VERSION, "record": _clean(r)})
            t2 = r.get("tier2") or []
            hit = {x["protocol"]: int(x["hit"]) for x in t2}
            print(f"[{ds} {i + 1}/{len(lst)}] {sp.case_id}: {len(r['candidates'])} ứng viên, detect "
                  f"{r['seconds_detect']:.1f} s" + (f", trúng {hit}" if hit else ""), flush=True)

    tier1, tier1_extra = {}, {}
    for ds, recs in cases.items():
        if recs:
            tier1[ds], tier1_extra[ds] = summarize_tier1(recs, n_boot, seed)
            tier1[ds]["ort_provider"] = det.session.ort_provider
    t2_rows = [row for ds in cases for c in cases[ds] for row in (c.get("tier2") or [])]
    tier2: dict[str, Any] = {}
    if "luna16" in cases:
        tier2["luna16"] = {"available": False, "reason": "bản LUNA16 thô không có mặt nạ SEG 3D cho từng nốt"}
    nsclc_rows = [r for r in t2_rows if r["dataset"] == "nsclc"]
    if nsclc_rows:
        tier2["nsclc"] = {"available": True, "protocols": summarize_tier2(nsclc_rows, protocols, n_boot, seed)}
    elif "nsclc" in cases:
        tier2["nsclc"] = {"available": False, "reason": "không có ca NSCLC chạy được"}
    hit_pids = {p: sorted({str(r["patient_id"]) for r in nsclc_rows if r["protocol"] == p and r["hit"] > 0.5})
                for p in protocols}
    if click_eval_path == "default":
        root = _ctutils.find_repo_root()
        click_eval_path = root / "reports" / "external" / "click_eval.json" if root else None
    ce, ce_runs = load_click_eval(Path(click_eval_path) if click_eval_path else None)
    decomposition = (decompose_errors(tier2["nsclc"]["protocols"], ce, ce_runs, hit_pids, protocols)
                     if (tier2.get("nsclc") or {}).get("available") else
                     {"available": False, "reason": "không có Tầng 2 NSCLC"})

    report = {
        "meta": {
            "created": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "tag": tag,
            "spec": "SPECS §17.1–17.3", "detector": {
                "label": det.label, "digest": det.digest, "stage": stage, "lung_box_version": det.lung_box_version,
                "sw_stride": det.sw_stride, "max_batch": det.max_batch, "default_score_thresh": det.default_score_thresh,
                "ort_provider": det.session.ort_provider, "providers": det.session.providers},
            "segmentor": {"label": seg.label, "digest": seg.digest, "threshold": seg.threshold,
                          "ort_provider": getattr(seg.model, "ort_provider", "cpu")},
            "min_score_ui": min_ui, "top_k": [protocol_k(p) for p in protocols[1:]], "protocols": protocols,
            "hit_min_mm": HIT_MIN_MM, "tier1_min_score": TIER1_MIN_SCORE, "tier1_max_candidates": TIER1_MAX_CANDIDATES,
            "ui_max_candidates": UI_MAX_CANDIDATES, "n_boot": int(n_boot), "seed": int(seed),
            "bootstrap": "percentile, lấy mẫu lại BN có hoàn lại; giá trị theo BN sắp theo patient_id",
            "machine": machine_info(), "env": {k: os.environ.get(k) for k in ("ORT_PROVIDER", "DET_MAX_BATCH",
                                                                                   "ORT_NUM_THREADS", RESUME_ENV)},
            "resume": resume, "n_cached_cases": n_cached, "wall_seconds": round(time.perf_counter() - t_start, 1),
            "click_eval": str(click_eval_path) if ce else None,
            "datasets": {ds: {"n_selected": len(specs[ds]), "n_ok": len(cases[ds]), "errors": errors[ds]} for ds in specs},
        },
        "tier1": tier1, "tier2": tier2, "decomposition": decomposition,
        "promotion_criteria": PROMOTION_CRITERIA,
        "promotion_gates": {"evaluated": False,
                            "note": "báo cáo mốc — cổng §17.3 chấm bằng check_promotion_gates(ứng viên, mốc này, ...)"},
        "per_patient": {"tier1": {ds: t.pop("per_patient") for ds, t in tier1.items()},
                        "tier2": {"nsclc": per_patient_dice(nsclc_rows, protocols)} if nsclc_rows else {}},
    }
    report = _clean(report)
    files = write_csvs(out, tag, tier1_extra, {ds: cases[ds] for ds in tier1_extra}, t2_rows)
    report["meta"]["files"] = [f"e2e_{tag}.md", f"e2e_{tag}.json", *files]
    (out / f"e2e_{tag}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=_json_default),
                                         encoding="utf-8")
    (out / f"e2e_{tag}.md").write_text(render_md(report), encoding="utf-8")
    print(f"Đã ghi {out / f'e2e_{tag}.md'}, e2e_{tag}.json và {len(files)} CSV", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    run_e2e_eval(a.luna16_dir, a.nsclc_dir, a.splits, a.selected, a.model_store, a.detect_model, a.seg_model, a.top_k,
                 a.min_score, a.n_boot, a.seed, a.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
