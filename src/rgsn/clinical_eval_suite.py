"""Đánh giá ngoại viện 3 tầng (PLAN 20.2b, SPECS §20.7, §20.7b). Không cần torch.

    PYTHONPATH=app/backend:. ORT_PROVIDER=cuda DET_MAX_BATCH=4 python -m src.rgsn.clinical_eval_suite \\
        --stage detect segment report --nsclc-dir <NSCLC> --rider-dir <dir> --radiomics-dir <dir> \\
        --model-store models --bench-store models_bench --cache-dir <Drive>/cache --out-dir reports/clinical

Ba bước độc lập, chạy tiếp được sau khi ngắt:
- `detect`: mỗi Detector quét mỗi ca **một lần** (`score ≥ 0,05`, ≤ 100 ứng viên); 5 Detector dùng chung bản tiền xử lý 1 mm;
- `segment`: mọi cú click của Tầng 2 và mọi điểm khởi tạo của Tầng 3; mỗi cặp (mô hình, điểm, bán kính) chỉ chạy một lần;
- `report`: chỉ đọc cache, tính lại toàn bộ bảng và kiểm định.

Tập dữ liệu là các thư mục được truyền vào: `--nsclc-dir`, `--rider-dir` và `--radiomics-dir` (`src.rgsn.idc_external_adapter`), `--lndb-dir`
(`src.rgsn.lndb_adapter`). Báo cáo chỉ gồm các tập có trong lượt chạy.

Danh sách mô hình, hệ thống và phép so ở dưới được khóa trước khi chấm. Đọc CT, phát hiện, phân đoạn đều gọi đúng lõi của ứng dụng (`caafseg`).
Ca có nhiều nốt đích: chấm từng nốt rồi lấy trung bình theo bệnh nhân trước khi tính trung bình toàn tập, KTC và kiểm định.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np
import pandas as pd

from src.detect import froc
from src.rgsn import lndb_adapter as L
from src.rgsn.clinical_stats import clean, compare_cpm, mean_block, paired_family, patient_cpm, per_patient_scores

SUITE_VERSION = 1
STAGES = ("detect", "segment", "report")
DETECTORS = {"D0": ("caafdet-luna16-scpm_baseline", "1.0.0"), "D1": ("caafdet-luna16-scpm_se_coord_refocal", "2.0.0"),
             "D2": ("caafdet-luna16-scpm_full_sioupp", "2.0.0"), "D3": ("caafdet-luna16-scpm_full_aug3d_cos", "2.0.0"),
             "D4": ("caafdet-luna16-scpm_official", "2.0.0")}
BEST_DETECTOR = "D3"                                   # CPM cao nhất trên LUNA16 val (reports/detect/ablation_scpm.md)
SEGMENTORS = {"bcbic_caaf": ("caafseg-luna16-caaf_hausdorff-bcbic-rand", "1.0.0"), "bcbic_pa": ("caafseg-luna16-pa_resunet-bcbic-rand", "1.0.0"),
              "v1": ("caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos", "1.0.0"), "a3_luna16": ("caafseg-luna16-a3_gauss_prior", "2.0.0"),
              "a3_lidc": ("caafseg-lidc-a3_gauss_prior", "2.0.0")}
BENCH_ONLY = ("bcbic_caaf", "bcbic_pa")                # nằm ở --bench-store, không có trong registry của ứng dụng
SEG_LABEL = {"bcbic_caaf": "CAAF + Hausdorff (BCBIC)", "bcbic_pa": "PA-ResUNet (BCBIC)", "v1": "CAAF-ResUNet 2D v1.0.0",
             "a3_luna16": "RGSN A3 LUNA16 v2.0.0", "a3_lidc": "RGSN A3 LIDC v2.0.0"}
SYSTEMS = {"S1": ("D0", "v1"), "S2": ("D3", "bcbic_caaf"), "S3": ("D3", "bcbic_pa"), "S4": ("D3", "v1"), "S5": ("D3", "a3_luna16"),
           "S6": ("D3", "a3_lidc"), "S7": ("D4", "a3_luna16")}
TIER2_PAIRS = (("a3_luna16", "v1"), ("a3_luna16", "bcbic_caaf"), ("a3_luna16", "bcbic_pa"), ("a3_lidc", "v1"), ("a3_lidc", "a3_luna16"))
TIER3_PAIRS = (("S5", "S1"), ("S5", "S2"), ("S5", "S3"), ("S5", "S4"), ("S6", "S4"), ("S6", "S5"), ("S5", "S7"), ("S4", "S1"))
_TOP5 = ("auto_top1", "assisted_top3", "assisted_top5")
PROTOCOLS = {"nsclc": _TOP5, "rider": _TOP5, "radiomics": _TOP5,
             "lndb": ("auto_top1", "assisted_top3", "assisted_top5", "assisted_top10")}
JITTERS, REPEATS = (0, 3, 6), 3
RULES = {"project": {"hit_min_mm": 3.0, "duplicates_as_fp": True}, "luna16": {"hit_min_mm": 0.0, "duplicates_as_fp": False}}
BANDS = ((0.0, 6.0), (6.0, 10.0), (10.0, 20.0), (20.0, math.inf))
BAND_LABEL = ("< 6 mm", "6 – < 10 mm", "10 – < 20 mm", "≥ 20 mm")
VIEWS = {"nsclc": ("nsclc", 1), "rider": ("rider", 1), "radiomics": ("radiomics", 1), "lndb": ("lndb", 1),
         "lndb_multi": ("lndb", 2)}                    # tên → (tập, số bác sĩ đọc tối thiểu)
VIEW_LABEL = {"nsclc": "NSCLC-Radiogenomics", "rider": "RIDER Lung CT", "radiomics": "NSCLC-Radiomics", "lndb": "LNDb", "lndb_multi": "LNDb, chỉ ca có ≥ 2 bác sĩ đọc"}
SEG_METRICS = ("dice_3d", "iou_3d", "abs_rel_volume_err", "abs_diam_2d_err_mm", "failure", "fp_slices")
DASH = "—"


# ---------------------------------------------------------------------------
# Nguồn ca
# ---------------------------------------------------------------------------
@dataclass
class Source:
    dataset: str
    case_id: str
    load: Callable[[], L.Case]


def nsclc_sources(raw: Path) -> list[Source]:
    from src.data.preprocess_nsclc import load_selected

    def load(row: dict, i: int) -> L.Case:
        from caafseg.eval.click_eval import load_case

        vol, gt = load_case(raw, row)
        pid = str(row["patient_id"])
        return L.Case("nsclc", pid, pid, i, vol, [L.make_target(vol, gt, pid)])

    return [Source("nsclc", str(r["patient_id"]), partial(load, r, i))
            for i, r in enumerate(load_selected(raw / "nsclc_selected.csv").to_dict("records"))]


def lndb_sources(work: Path) -> list[Source]:
    findings, n_readers = L.read_labels(work / "csv")
    return [Source("lndb", L.case_name(i), partial(L.load_case, work, i, findings, n)) for i, n in sorted(n_readers.items())]


def dataset_sources(dataset: str, root: Path) -> list[Source]:
    from src.rgsn.idc_external_adapter import idc_sources

    return {"nsclc": nsclc_sources, "lndb": lndb_sources}.get(dataset, partial(idc_sources, dataset))(root)


def copy_cohorts(dirs: dict[str, str | None], out: Path) -> list[str]:
    """Chép danh sách ca và phễu loại trừ của các tập IDC mới vào `<out>/cohorts/` để kiểm toán."""
    done = []
    for ds in ("rider", "radiomics"):
        for name in (f"{ds}_selected.csv", f"{ds}_selection_summary.json") if dirs.get(ds) else ():
            if (src := Path(dirs[ds]) / name).is_file():
                (out / "cohorts").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, out / "cohorts" / name)
                done.append(name)
    return done


def prefetch(items: Sequence[Any], fn: Callable[[Any], Any], n: int) -> Iterator[tuple[Any, Any, Exception | None]]:
    """Chạy `fn` trước tối đa `n` phần tử ở luồng nền, trả kết quả theo đúng thứ tự."""
    def safe(x):
        try:
            return fn(x), None
        except Exception as e:  # noqa: BLE001 — ca lỗi được ghi lại, không làm hỏng cả lượt chạy
            return None, e

    todo, wait = iter(items), deque()
    with ThreadPoolExecutor(max(1, n)) as ex:
        for x in todo:
            wait.append((x, ex.submit(safe, x)))
            if len(wait) >= max(1, n):
                break
        while wait:
            x, fut = wait.popleft()
            res, err = fut.result()
            if (nxt := next(todo, None)) is not None:
                wait.append((nxt, ex.submit(safe, nxt)))
            yield x, res, err


# ---------------------------------------------------------------------------
# Cache từng ca
# ---------------------------------------------------------------------------
class Cache:
    """`<root>/case/<tập>/<ca>.json` (nhãn rút gọn) và `<root>/{detect,segment}/<tập>/<ca>/<mô hình>.json`, có khóa theo bundle."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def _read(self, path: Path, key: str) -> dict | None:
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return d if d.get("key") == key else None

    def _write(self, path: Path, d: dict) -> None:
        from caafseg.eval.e2e_eval import write_json_atomic

        write_json_atomic(path, clean(d))

    def case(self, ds: str, cid: str) -> dict | None:
        return self._read(self.root / "case" / ds / f"{cid}.json", f"v{SUITE_VERSION}")

    def put_case(self, ds: str, cid: str, d: dict) -> None:
        self._write(self.root / "case" / ds / f"{cid}.json", {"key": f"v{SUITE_VERSION}", **d})

    def get(self, kind: str, ds: str, cid: str, model: str, key: str) -> dict | None:
        return self._read(self.root / kind / ds / cid / f"{model}.json", key)

    def put(self, kind: str, ds: str, cid: str, model: str, key: str, d: dict) -> None:
        self._write(self.root / kind / ds / cid / f"{model}.json", {"key": key, **d})


def model_dirs(model_store: Path, bench_store: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    det = {k: model_store / i / v for k, (i, v) in DETECTORS.items()}
    seg = {k: (bench_store if k in BENCH_ONLY else model_store) / i / v for k, (i, v) in SEGMENTORS.items()}
    missing = [str(p) for p in [*det.values(), *seg.values()] if not (p / "SHA256SUMS").is_file()]
    if missing:
        raise FileNotFoundError("thiếu bundle:\n  " + "\n  ".join(missing))
    return det, seg


def model_keys(dirs: dict[str, Path]) -> dict[str, str]:
    from caafseg.bundle import bundle_digest

    return {k: f"v{SUITE_VERSION}:{bundle_digest(p)}" for k, p in dirs.items()}


# ---------------------------------------------------------------------------
# Bước 1: phát hiện
# ---------------------------------------------------------------------------
def case_record(case: L.Case) -> dict[str, Any]:
    from caafseg.eval.click_eval import gt_click

    targets = []
    for t in case.targets:
        z, y, x = gt_click(t.mask)
        targets.append({"id": t.target_id, "click": [z + t.start[0], y + t.start[1], x + t.start[2]], "sphere": t.sphere, "d_mm": t.d_mm,
                        "n_seg": t.n_seg, "agr_level": t.agr_level})
    return {"dataset": case.dataset, "case_id": case.case_id, "patient_id": case.patient_id, "case_index": case.case_index,
            "n_readers": case.n_readers, "shape": case.vol.shape, "spacing": case.vol.spacing_zyx, "targets": targets,
            "ignored": case.ignored, "flags": case.flags}


def run_detect(sources: Sequence[Source], detectors: dict[str, Any], keys: dict[str, str], cache: Cache, workers: int = 3,
               parallel: int = 2) -> list[dict[str, str]]:
    """Quét mọi ca chưa có trong cache; trả danh sách ca lỗi."""
    from caafseg.detect import detect, preprocess
    from caafseg.eval.e2e_eval import TIER1_MAX_CANDIDATES, TIER1_MIN_SCORE

    def missing(s: Source) -> list[str]:
        return [k for k in detectors if cache.get("detect", s.dataset, s.case_id, k, keys[k]) is None]

    todo = [s for s in sources if cache.case(s.dataset, s.case_id) is None or missing(s)]
    by_version = {b.lung_box_version: b for b in detectors.values()}
    errors, t0 = [], time.time()

    def load(s: Source):
        case, need = s.load(), missing(s)
        pre = {v: preprocess(case.vol, b) for v, b in by_version.items() if any(detectors[k].lung_box_version == v for k in need)}
        return case, need, pre

    with ThreadPoolExecutor(max(1, parallel)) as pool:
        for i, (s, res, err) in enumerate(prefetch(todo, load, workers), 1):
            try:
                if err:
                    raise err
                case, need, pre = res

                def one(k: str) -> None:
                    b = detectors[k]
                    r = detect(case.vol, b, min_score=TIER1_MIN_SCORE, max_candidates=TIER1_MAX_CANDIDATES, pre=pre[b.lung_box_version])
                    cands = [{"rank": c.cid, "zyx": c.zyx, "score": c.score, "diameter_mm": c.diameter_mm, "world_xyz": c.world_xyz}
                             for c in r.candidates]
                    cache.put("detect", s.dataset, s.case_id, k, keys[k], {"candidates": cands, "flags": r.flags, "n_windows": r.n_windows})

                list(pool.map(one, need))
                cache.put_case(s.dataset, s.case_id, case_record(case))
            except Exception as e:  # noqa: BLE001
                errors.append({"dataset": s.dataset, "case_id": s.case_id, "stage": "detect", "error": f"{type(e).__name__}: {e}"})
                print(f"  LỖI {s.dataset}/{s.case_id}: {errors[-1]['error']}", flush=True)
            if i % 10 == 0 or i == len(todo):
                print(f"[detect] {i}/{len(todo)} ca, {(time.time() - t0) / i:.1f} giây/ca", flush=True)
            res = case = pre = None
    return errors


# ---------------------------------------------------------------------------
# Bước 2: phân đoạn
# ---------------------------------------------------------------------------
def tier2_clicks(rec: dict, seed: int) -> list[dict[str, Any]]:
    """Điểm click của Tầng 2 (không kèm bán kính): `j = 0` một lần, `j > 0` lặp `REPEATS` lần, tất định theo `seed`."""
    from caafseg.eval.click_eval import jitter_click

    out = []
    for n, t in enumerate(rec["targets"]):
        idx = rec["case_index"] if rec["dataset"] != "lndb" else 1000 * rec["case_index"] + int(t["id"].rsplit("_f", 1)[1])
        for j in JITTERS:
            for rep in range(1 if j == 0 else REPEATS):
                out.append({"target": n, "jitter_px": j, "rep": rep, "click": list(jitter_click(t["click"], j, seed, idx, rep, rec["shape"]))})
    return out


def tier3_seeds(rec: dict, det: dict, min_score: float) -> list[dict[str, Any]]:
    """Điểm khởi tạo Tầng 3 của từng nốt và từng giao thức, chọn bằng đúng hàm của `e2e_eval`."""
    from caafseg.eval.e2e_eval import candidate_array, protocol_k, select_seed, ui_suggestions

    cands = det["candidates"]
    order = sorted(range(len(cands)), key=lambda i: -cands[i]["score"])
    sugg = ui_suggestions(candidate_array(cands), min_score)
    out = []
    for n, t in enumerate(rec["targets"]):
        for proto in PROTOCOLS[rec["dataset"]]:
            s = select_seed(sugg, t["sphere"], protocol_k(proto))
            row = {"target": n, "protocol": proto, "hit": bool(s["hit"]), "rank": s["rank"], "dist_mm": s["dist_mm"]}
            if s["hit"]:
                c = cands[order[s["index"]]]
                row.update(click=[int(v) for v in c["zyx"]], radius_mm=float(c["diameter_mm"]) / 2.0)
            out.append(row)
    return out


def job_id(target: int, click: Sequence[int], radius: float | None) -> str:
    return f"{target}|{','.join(str(int(v)) for v in click)}|{'' if radius is None else repr(float(radius))}"


def segment_job(vol: Any, target: L.Target, click: Sequence[int], radius: float | None, bundle: Any) -> dict[str, float]:
    """Phân đoạn trên khối con quanh điểm click; kết quả trùng với chạy trên cả khối (có test), nhanh hơn nhiều."""
    from caafseg.eval.click_eval import compare_masks
    from caafseg.io import Volume
    from caafseg.segment import SegmentError, SegmentOptions, segment
    from src.rgsn.sampling_25d import crop_side_mm

    opts = SegmentOptions(radius_mm=radius)
    sz, sy, sx = vol.spacing_zyx
    extent = max(opts.max_half_extent_mm, 2.0 * radius + 4.0 if radius else 0.0)
    side = 64 if radius is None else max(64, math.ceil(crop_side_mm(radius) / min(sy, sx)) + 4)
    pad = np.array([math.ceil(extent / sz) + 3, side + 8, side + 8])    # định tâm lại dời tâm ≤ nửa cạnh, cộng nửa cạnh patch
    c, start = np.asarray(click, int), np.asarray(target.start, int)
    lo = np.maximum(np.minimum(c - pad, start), 0)
    hi = np.minimum(np.maximum(c + pad + 1, start + target.mask.shape), vol.shape)
    sub = np.ascontiguousarray(vol.hu[tuple(slice(a, b) for a, b in zip(lo, hi))])
    gt = np.zeros(sub.shape, np.uint8)
    gt[tuple(slice(a, a + n) for a, n in zip(start - lo, target.mask.shape))] = target.mask
    local = Volume(sub, vol.spacing_zyx, (0.0, 0.0, 0.0), (1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0), {"format": "internal"})
    try:
        pred = segment(local, tuple(int(v) for v in c - lo), bundle, opts).mask
    except SegmentError:
        pred = None
    m = compare_masks(pred, gt, vol.spacing_zyx)
    return {k: m[k] for k in SEG_METRICS}


def needed_jobs(rec: dict, dets: dict[str, dict], min_scores: dict[str, float], seed: int) -> dict[str, dict[str, tuple]]:
    """`{segmentor: {job_id: (nốt, điểm, bán kính)}}` cho Tầng 2 và Tầng 3 của một ca."""
    out: dict[str, dict[str, tuple]] = {k: {} for k in SEGMENTORS}
    for c in tier2_clicks(rec, seed):
        for jobs in out.values():
            jobs[job_id(c["target"], c["click"], None)] = (c["target"], c["click"], None)
    for d, s in SYSTEMS.values():
        for r in tier3_seeds(rec, dets[d], min_scores[d]):
            if r["hit"]:
                out[s][job_id(r["target"], r["click"], r["radius_mm"])] = (r["target"], r["click"], r["radius_mm"])
    return out


def run_segment(sources: Sequence[Source], segmentors: dict[str, Any], keys: dict[str, str], det_keys: dict[str, str], min_scores: dict[str, float],
                cache: Cache, seed: int, workers: int = 3, parallel: int = 1) -> list[dict[str, str]]:
    plan = []
    for s in sources:
        rec = cache.case(s.dataset, s.case_id)
        dets = {d: cache.get("detect", s.dataset, s.case_id, d, det_keys[d]) for d in {d for d, _ in SYSTEMS.values()}}
        if rec is None or not rec["targets"] or any(v is None for v in dets.values()):
            continue
        need = {}
        for k, jobs in needed_jobs(rec, dets, min_scores, seed).items():
            done = (cache.get("segment", s.dataset, s.case_id, k, keys[k]) or {}).get("runs", {})
            if rest := {j: v for j, v in jobs.items() if j not in done}:
                need[k] = (done, rest)
        if need:
            plan.append((s, need))
    errors, t0 = [], time.time()
    with ThreadPoolExecutor(max(1, parallel)) as pool:
        for i, ((s, need), case, err) in enumerate(prefetch(plan, lambda x: x[0].load(), workers), 1):
            try:
                if err:
                    raise err
                futs = {k: {j: pool.submit(segment_job, case.vol, case.targets[n], c, r, segmentors[k]) for j, (n, c, r) in rest.items()}
                        for k, (_, rest) in need.items()}
                for k, (done, _) in need.items():
                    cache.put("segment", s.dataset, s.case_id, k, keys[k], {"runs": {**done, **{j: f.result() for j, f in futs[k].items()}}})
            except Exception as e:  # noqa: BLE001
                errors.append({"dataset": s.dataset, "case_id": s.case_id, "stage": "segment", "error": f"{type(e).__name__}: {e}"})
                print(f"  LỖI {s.dataset}/{s.case_id}: {errors[-1]['error']}", flush=True)
            if i % 10 == 0 or i == len(plan):
                print(f"[segment] {i}/{len(plan)} ca, {(time.time() - t0) / i:.1f} giây/ca", flush=True)
            case = None
    return errors


# ---------------------------------------------------------------------------
# Bước 3: tổng hợp
# ---------------------------------------------------------------------------
def gather(cases: Iterable[tuple[str, str]], cache: Cache, det_keys: dict[str, str], seg_keys: dict[str, str], min_scores: dict[str, float],
           seed: int) -> dict[str, Any]:
    """Đọc cache → bảng phẳng; ca thiếu bất kỳ phần nào bị loại khỏi **mọi** tầng và được liệt kê."""
    recs, dets, t2, t3, missing = {}, {}, [], [], []
    for ds, cid in cases:
        rec = cache.case(ds, cid)
        det = {d: cache.get("detect", ds, cid, d, k) for d, k in det_keys.items()}
        if rec is None or any(v is None for v in det.values()):
            missing.append({"dataset": ds, "case_id": cid, "stage": "detect"})
            continue
        jobs = needed_jobs(rec, det, min_scores, seed) if rec["targets"] else {k: {} for k in seg_keys}
        seg = {k: (cache.get("segment", ds, cid, k, key) or {}).get("runs", {}) for k, key in seg_keys.items()}
        if any(j not in seg[k] for k, js in jobs.items() for j in js):
            missing.append({"dataset": ds, "case_id": cid, "stage": "segment"})
            continue
        recs[ds, cid], dets[ds, cid] = rec, det
        base = {"dataset": ds, "patient_id": rec["patient_id"], "n_readers": rec["n_readers"]}

        def info(n: int) -> dict:
            return {**base, "target_id": rec["targets"][n]["id"], "d_mm": rec["targets"][n]["d_mm"]}

        for c in tier2_clicks(rec, seed) if rec["targets"] else []:
            for k in seg_keys:
                t2.append({**info(c["target"]), "segmentor": k, "jitter_px": c["jitter_px"], "rep": c["rep"],
                           **seg[k][job_id(c["target"], c["click"], None)]})
        for name, (d, k) in SYSTEMS.items():
            for r in tier3_seeds(rec, det[d], min_scores[d]):
                m = seg[k][job_id(r["target"], r["click"], r["radius_mm"])] if r["hit"] else {
                    "dice_3d": 0.0, "iou_3d": 0.0, "abs_rel_volume_err": None, "abs_diam_2d_err_mm": None, "failure": 0.0, "fp_slices": 0.0}
                t3.append({**info(r["target"]), "system": name, "protocol": r["protocol"], "hit": float(r["hit"]), "miss": float(not r["hit"]),
                           "rank": r["rank"], "dist_mm": r["dist_mm"], "radius_mm": r.get("radius_mm"), **m})
    num = list(SEG_METRICS)
    df2, df3 = pd.DataFrame(t2), pd.DataFrame(t3)
    for df in (df2, df3):
        if len(df):
            df[num] = df[num].astype(float)
    return {"recs": recs, "dets": dets, "tier2": df2, "tier3": df3, "missing": missing}


def per_patient(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    """Lần lặp → nốt → bệnh nhân, mỗi bước là trung bình bỏ NaN."""
    return df.groupby(["patient_id", "target_id"])[list(cols)].mean().groupby("patient_id").mean().sort_index()


def tier1(g: dict, view: str, n_boot: int, seed: int) -> dict[str, Any] | None:
    from caafseg.eval.e2e_eval import candidate_array

    ds, min_readers = VIEWS[view]
    ids = [k for k, r in g["recs"].items() if k[0] == ds and r["n_readers"] >= min_readers]
    if not ids:
        return None
    scans = {d: {c: {"cands": candidate_array(g["dets"][ds, c][d]["candidates"]), "patient_id": g["recs"][ds, c]["patient_id"],
                     "gts": np.array([t["sphere"] for t in g["recs"][ds, c]["targets"]], float).reshape(-1, 4),
                     "ignored": np.asarray(g["recs"][ds, c]["ignored"], float).reshape(-1, 4)} for _, c in ids} for d in DETECTORS}
    out: dict[str, Any] = {"n_scans": len(ids), "n_targets": sum(len(g["recs"][k]["targets"]) for k in ids),
                           "n_scans_with_targets": sum(bool(g["recs"][k]["targets"]) for k in ids),
                           "n_ignored": sum(len(g["recs"][k]["ignored"]) for k in ids), "rules": {}}
    if not out["n_targets"]:
        return None
    for rule, kw in RULES.items():
        pp = {d: per_patient_scores(s, **kw) for d, s in scans.items()}
        cmp = compare_cpm(pp, "D0", n_boot, seed)
        block = {}
        for d in DETECTORS:
            s = froc.summarize(scans[d], n_boot=0, **kw)
            block[d] = {k: v for k, v in s.items() if not k.startswith("_")} | {"bootstrap": cmp[d]}
        contrib = {d: patient_cpm(p) for d, p in pp.items()}
        out["rules"][rule] = {"detectors": block, "tests": paired_family(contrib, [(d, "D0") for d in DETECTORS if d != "D0"], n_boot, seed)}
    return out


def _view(df: pd.DataFrame, view: str) -> pd.DataFrame:
    ds, m = VIEWS[view]
    return df[(df["dataset"] == ds) & (df["n_readers"] >= m)] if len(df) else df


def tier2(g: dict, view: str, n_boot: int, seed: int) -> dict[str, Any] | None:
    df = _view(g["tier2"], view)
    if df.empty:
        return None
    out: dict[str, Any] = {"n_patients": int(df["patient_id"].nunique()), "n_targets": int(df["target_id"].nunique()), "jitter": {}}
    for j in JITTERS:
        pp = {k: per_patient(df[(df["jitter_px"] == j) & (df["segmentor"] == k)], SEG_METRICS) for k in SEGMENTORS}
        out["jitter"][str(j)] = {"segmentors": {k: {m: mean_block(p[m], n_boot, seed) for m in SEG_METRICS} for k, p in pp.items()},
                                 "tests": paired_family({k: p["dice_3d"] for k, p in pp.items()}, TIER2_PAIRS, n_boot, seed)}
    d0 = df[df["jitter_px"] == 0]
    out["per_diameter"] = {lab: {"n_targets": int(d0.loc[m, "target_id"].nunique()),
                                 "dice_3d": {k: float(v) for k, v in d0[m].groupby("segmentor")["dice_3d"].mean().items()}}
                           for lab, (lo, hi) in zip(BAND_LABEL, BANDS) for m in [(d0["d_mm"] >= lo) & (d0["d_mm"] < hi)]}
    return out


def tier3(g: dict, view: str, n_boot: int, seed: int) -> dict[str, Any] | None:
    df = _view(g["tier3"], view)
    if df.empty:
        return None
    df = df.assign(dice_hit=df["dice_3d"].where(df["hit"] > 0))
    cols = ["miss", "dice_3d", "dice_hit", "iou_3d", "abs_rel_volume_err", "abs_diam_2d_err_mm"]
    out: dict[str, Any] = {"n_patients": int(df["patient_id"].nunique()), "n_targets": int(df["target_id"].nunique()), "protocols": {}}
    for proto in PROTOCOLS[VIEWS[view][0]]:
        pp = {k: per_patient(df[(df["protocol"] == proto) & (df["system"] == k)], cols) for k in SYSTEMS}
        out["protocols"][proto] = {"systems": {k: {m: mean_block(p[m], n_boot, seed) for m in cols} for k, p in pp.items()},
                                   "tests": paired_family({k: p["dice_3d"] for k, p in pp.items()}, TIER3_PAIRS, n_boot, seed)}
    return out


def regression(rep: dict, ref_dir: Path) -> list[dict[str, Any]]:
    """Đối chiếu với kết quả NSCLC cũ (chạy CPU, mã khác): cùng mô hình, cùng giao thức nên phải gần như trùng."""
    out = []
    p2, p3 = ref_dir / "external" / "click_eval.json", ref_dir / "detect" / "e2e_baseline_v1.0.0.json"
    t2, t3 = rep["tier2"].get("nsclc"), rep["tier3"].get("nsclc")
    if p2.is_file() and t2:
        old = json.loads(p2.read_text(encoding="utf-8"))["summary"]
        out += [{"what": f"Tầng 2, v1.0.0, nhiễu {j} px", "old": old[j]["dice_3d"]["mean"],
                 "new": t2["jitter"][j]["segmentors"]["v1"]["dice_3d"]["mean"]} for j in t2["jitter"] if j in old]
    if p3.is_file() and t3:
        old = json.loads(p3.read_text(encoding="utf-8"))["tier2"]["nsclc"]["protocols"]
        out += [{"what": f"Tầng 3, D0 + v1.0.0, {p}", "old": old[p]["dice_3d_all"]["mean"],
                 "new": t3["protocols"][p]["systems"]["S1"]["dice_3d"]["mean"]} for p in t3["protocols"] if p in old]
    return out


def write_csvs(g: dict, out: Path) -> None:
    from caafseg.eval.e2e_eval import candidate_array

    cand, nod = [], []
    names = {1: "TP", 0: "FP", -1: "ignored"}
    for (ds, cid), rec in g["recs"].items():
        gts = np.array([t["sphere"] for t in rec["targets"]], float).reshape(-1, 4)
        ign = np.asarray(rec["ignored"], float).reshape(-1, 4)
        for d in DETECTORS:
            c = candidate_array(g["dets"][ds, cid][d]["candidates"])
            m = {rule: froc.match_scan(c, gts, ign, **kw) for rule, kw in RULES.items()}
            for i, row in enumerate(c):
                cand.append({"dataset": ds, "case_id": cid, "n_readers": rec["n_readers"], "detector": d, "rank": i + 1, "score": row[4],
                             "r_mm": row[3], **{f"status_{r}": names[int(m[r]["cand_status"][i])] for r in RULES}})
        nod += [{"dataset": ds, "case_id": cid, "n_readers": rec["n_readers"], "target_id": t["id"], "d_mm": t["d_mm"],
                 "agr_level": t["agr_level"], "n_seg": t["n_seg"]} for t in rec["targets"]]
    for name, df in (("tier1_candidates", pd.DataFrame(cand)), ("targets", pd.DataFrame(nod)), ("tier2_runs", g["tier2"]), ("tier3_runs", g["tier3"]),
                     ("cases", pd.DataFrame([{"dataset": d, "case_id": c, "n_readers": r["n_readers"], "n_targets": len(r["targets"]),
                                              "n_ignored": len(r["ignored"]), "flags": ";".join(r["flags"])} for (d, c), r in g["recs"].items()]))):
        df.to_csv(out / f"{name}.csv", index=False)


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------
def _n(v: Any, k: float = 100.0, nd: int = 2, sign: bool = False) -> str:
    return DASH if v is None or not math.isfinite(v) else f"{k * v:{'+' if sign else ''}.{nd}f}"


def _b(b: dict, k: float = 100.0, nd: int = 2, sign: bool = False) -> str:
    lo, hi = b["ci95"]
    return _n(b["mean"], k, nd, sign) + ("" if lo is None else f" [{_n(lo, k, nd, sign)}; {_n(hi, k, nd, sign)}]")


def _table(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows])


def _p(v: float | None) -> str:
    return DASH if v is None else f"{v:.3g}"


def _tests(tests: list[dict], label: Callable[[str], str]) -> str:
    return _table(["So sánh", "n", "Δ [KTC 95%] (điểm %)", "Wilcoxon p", "p Holm"],
                  [[f"{label(t['a'])} vs {label(t['b'])}", str(t["n_patients"]), _b({"mean": t["mean_diff"], "ci95": t["diff_ci95"]}, 1, sign=True),
                    _p(t["wilcoxon_p"]), _p(t["wilcoxon_p_holm"])] for t in tests])


def render_markdown(rep: dict[str, Any]) -> str:
    m, has = rep["meta"], {VIEWS[v][0] for v in rep["tier1"]}
    names = [VIEW_LABEL[d] for d in ("nsclc", "rider", "radiomics", "lndb") if d in has]
    title = " và ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)
    idc_note = ("- RIDER Lung CT và NSCLC-Radiomics: danh sách ca, phễu loại trừ và SHA-256 nằm ở `cohorts/`, khóa theo SPECS §20.7b trước khi chấm. Nhãn là "
                "khối u nguyên phát do người vẽ, đường kính 2D từ 3 đến 40 mm.\n") if has & {"rider", "radiomics"} else ""
    lndb_note = ("- `auto_top1` trên LNDb bị giới hạn bởi số nốt của ca: một gợi ý chỉ trúng được một nốt.\n"
                 "- LNDb: nốt đích là nốt ≥ 3 mm có đủ đồng thuận bác sĩ; nốt nhỏ hơn, nốt thiếu đồng thuận và tổn thương không phải nốt là vùng bỏ qua.\n"
                 ) if "lndb" in has else ""
    parts = [
        f"# Đánh giá ngoại viện 3 tầng trên {title} (PLAN 20.2b)",
        f"Sinh tự động bởi `src.rgsn.clinical_eval_suite` lúc {m['created']}, commit `{m['commit']}`. ONNX Runtime: {m['providers']}. KTC 95% bootstrap theo "
        f"bệnh nhân ({m['n_boot']} mẫu, seed {m['seed']}). Kiểm định: Wilcoxon signed-rank ghép cặp theo bệnh nhân, Holm trong từng bảng.",
        ("- Mô hình, hệ thống, phép so và quy tắc nhãn được khóa ở SPECS §20.7 trước khi chấm. Không mô hình nào được huấn luyện trên các tập này; "
        "riêng `v1.0.0` đã được chọn trên NSCLC ở Phase 11 nên số của nó trên NSCLC lạc quan.\n"
        "- Ca có nhiều nốt đích: chấm từng nốt, lấy trung bình theo bệnh nhân rồi mới tính trung bình toàn tập.\n" + idc_note + lndb_note).rstrip()]
    if rep["regression"]:
        parts.append("**Đối chiếu với kết quả NSCLC cũ (Dice 3D, %):** " + "; ".join(
            f"{r['what']}: {_n(r['old'])} → {_n(r['new'])}" for r in rep["regression"]) + ".")
    parts.append("## Tầng 1. Detector độc lập")
    for v, t in rep["tier1"].items():
        if not t:
            continue
        rows, pr, lu = [], t["rules"]["project"], t["rules"]["luna16"]
        for d in DETECTORS:
            s, b = pr["detectors"][d], pr["detectors"][d]["bootstrap"]
            rows.append([f"**{d}**", _b({"mean": b["cpm"], "ci95": b["ci95"]}), _b({"mean": b["delta"], "ci95": b["delta_ci95"]}, sign=True),
                         _n(lu["detectors"][d]["cpm"]), *(_n(s["sens_at_fps"][str(f)], nd=1) for f in froc.FROC_FPS),
                         *(_n(s[f"recall@{k}"], nd=1) for k in froc.TOPK_RECALL), _n(s["center_error_mm"]["mean"], 1), _n(s["radius_error_mm"]["mean"], 1)])
        parts += [f"### {VIEW_LABEL[v]}: {t['n_scans']} ca, {t['n_targets']} nốt đích ở {t['n_scans_with_targets']} ca, {t['n_ignored']} vùng bỏ qua",
                  _table(["Mã", "CPM [KTC 95%]", "ΔCPM so với D0", "CPM luật LUNA16", *(f"S@{f:g}" for f in froc.FROC_FPS),
                          *(f"R@{k}" for k in froc.TOPK_RECALL), "Lệch tâm (mm)", "Sai số r (mm)"], rows),
                  "Kiểm định trên phần đóng góp CPM của từng bệnh nhân có nốt đích:", _tests(pr["tests"], str)]
    parts.append("## Tầng 2. Segmentor độc lập, click tại tâm nốt thật cộng nhiễu\n\nKhông mô hình nào nhận bán kính ở tầng này.")
    for v, t in rep["tier2"].items():
        if not t:
            continue
        parts.append(f"### {VIEW_LABEL[v]}: {t['n_targets']} nốt, {t['n_patients']} bệnh nhân")
        for j, b in t["jitter"].items():
            parts += [f"**Nhiễu {j} px**", _table(
                ["Segmentor", "Dice 3D (%)", "IoU 3D (%)", "|Sai số thể tích| (%)", "|Sai số đường kính| (mm)", "Thất bại (%)", "Lát dương tính giả"],
                [[SEG_LABEL[k], _b(s["dice_3d"]), _b(s["iou_3d"]), _n(s["abs_rel_volume_err"]["mean"], nd=1), _n(s["abs_diam_2d_err_mm"]["mean"], 1),
                  _n(s["failure"]["mean"], nd=1), _n(s["fp_slices"]["mean"], 1)] for k, s in b["segmentors"].items()]), _tests(b["tests"], SEG_LABEL.get)]
        parts.append("Dice 3D trung bình theo nốt (%), nhiễu 0 px, theo đường kính:\n\n" + _table(
            ["Đường kính", "Số nốt", *SEG_LABEL.values()],
            [[lab, str(b["n_targets"]), *(_n(b["dice_3d"].get(k)) for k in SEGMENTORS)] for lab, b in t["per_diameter"].items()]))
    parts += ["## Tầng 3. Hệ thống ghép nối", _table(["Mã", "Detector", "Segmentor"], [[f"**{k}**", d, SEG_LABEL[s]] for k, (d, s) in SYSTEMS.items()])]
    for v, t in rep["tier3"].items():
        if not t:
            continue
        parts.append(f"### {VIEW_LABEL[v]}: {t['n_targets']} nốt, {t['n_patients']} bệnh nhân")
        for proto, b in t["protocols"].items():
            parts += [f"**`{proto}`**", _table(
                ["Hệ thống", "Bỏ sót (%)", "Dice 3D, bỏ sót = 0 (%)", "Dice 3D nốt trúng (%)", "|Sai số thể tích| (%)"],
                [[f"**{k}** {SYSTEMS[k][0]} + {SEG_LABEL[SYSTEMS[k][1]]}", _b(s["miss"], nd=1), _b(s["dice_3d"]), _b(s["dice_hit"]),
                  _n(s["abs_rel_volume_err"]["mean"], nd=1)] for k, s in b["systems"].items()]), _tests(b["tests"], str)]
    f = rep["flags"]
    parts += ["## Ca đặc biệt và giới hạn",
              f"- Ca thiếu kết quả, bị loại khỏi mọi tầng: {len(rep['missing'])}" + (": " + ", ".join(
                  f"{e['dataset']}/{e['case_id']} ({e['stage']})" for e in rep["missing"]) if rep["missing"] else "") + ".\n"
              f"- Ca chụp nghiêng quá 5°, được đưa về trục gần nhất: {f.get('oblique_snapped', 0)}. Ứng dụng web hiện từ chối các ca này."
              + ("\n- Các tập từ NCI IDC chỉ có một khối u đích mỗi bệnh nhân; nốt thật khác bị tính là dương tính giả ở Tầng 1." if has - {"lndb"} else "")
              + ("\n- LNDb có nhiều ca chỉ 1 bác sĩ đọc; bảng \"chỉ ca có ≥ 2 bác sĩ đọc\" kiểm tra độ nhạy của kết quả với việc này.\n"
                 "- LNDb: Pedrosa và cộng sự, Zenodo 7153205, CC BY-NC-ND 4.0." if "lndb" in has else "")]
    return "\n\n".join(parts) + "\n"


def build_report(cases: Sequence[tuple[str, str]], cache: Cache, det_keys: dict, seg_keys: dict, min_scores: dict, out: Path, n_boot: int, seed: int,
                 meta: dict[str, Any], ref_dir: Path) -> dict[str, Any]:
    g = gather(cases, cache, det_keys, seg_keys, min_scores, seed)
    flags: dict[str, int] = {}
    for r in g["recs"].values():
        for f in r["flags"]:
            flags[f.split(":")[0]] = flags.get(f.split(":")[0], 0) + 1
    asked = {ds for ds, _ in cases}
    jobs = {(fn.__name__, v): fn for v in VIEWS if VIEWS[v][0] in asked for fn in (tier1, tier2, tier3)}
    with ThreadPoolExecutor(4) as ex:
        futs = {k: ex.submit(fn, g, k[1], n_boot, seed) for k, fn in jobs.items()}
        res = {k: f.result() for k, f in futs.items()}
    rep: dict[str, Any] = {"meta": {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_boot": n_boot, "seed": seed, "suite_version": SUITE_VERSION, **meta},
                           "design": {"detectors": DETECTORS, "best_detector": BEST_DETECTOR, "segmentors": SEGMENTORS, "systems": SYSTEMS,
                                      "tier2_pairs": TIER2_PAIRS, "tier3_pairs": TIER3_PAIRS, "protocols": {d: p for d, p in PROTOCOLS.items() if d in asked}, "rules": RULES,
                                      "jitter_px": JITTERS, "repeats": REPEATS, "min_scores": min_scores},
                           "missing": g["missing"], "flags": flags, **{t: {v: res[t, v] for v in VIEWS if res.get((t, v)) is not None} for t in ("tier1", "tier2", "tier3")}}
    rep["regression"] = regression(rep, ref_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_csvs(g, out)
    rep = clean(rep)
    (out / "clinical_eval.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "clinical_eval.md").write_text(render_markdown(rep), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Đánh giá ngoại viện 3 tầng (PLAN 20.2b)")
    p.add_argument("--stage", nargs="+", default=list(STAGES), choices=STAGES, help="Các bước cần chạy")
    p.add_argument("--nsclc-dir", default=None, help="Thư mục NSCLC-Radiogenomics (CT/, SEG/, nsclc_selected.csv)")
    p.add_argument("--rider-dir", default=None, help="Thư mục RIDER Lung CT do src.rgsn.idc_external_adapter chuẩn bị (CT/, SEG/, rider_selected.csv)")
    p.add_argument("--radiomics-dir", default=None, help="Thư mục NSCLC-Radiomics do src.rgsn.idc_external_adapter chuẩn bị")
    p.add_argument("--lndb-dir", default=None, help="Thư mục do src.rgsn.lndb_adapter chuẩn bị (csv/, masks/, ct/)")
    p.add_argument("--model-store", default="models", help="Thư mục bundle của ứng dụng")
    p.add_argument("--bench-store", default="models_bench", help="Thư mục hai bundle BCBIC chỉ dùng đối chứng")
    p.add_argument("--cache-dir", default="experiments/clinical_cache", help="Cache từng ca (đặt trên Drive để chạy tiếp được)")
    p.add_argument("--out-dir", default="reports/clinical")
    p.add_argument("--ref-dir", default="reports", help="Thư mục reports/ chứa kết quả NSCLC cũ để đối chiếu")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--load-workers", type=int, default=3, help="Số ca đọc và tiền xử lý trước ở luồng nền")
    p.add_argument("--det-parallel", type=int, default=2, help="Số Detector chạy đồng thời")
    p.add_argument("--seg-parallel", type=int, default=1, help="Số lượt phân đoạn chạy đồng thời; > 1 dễ hết bộ nhớ GPU ở khối PAM 64×64")
    p.add_argument("--limit", type=int, default=None, help="Chỉ lấy N ca đầu của mỗi tập (gỡ lỗi)")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    backend = str(Path(__file__).resolve().parents[2] / "app" / "backend")
    if backend not in sys.path:
        sys.path.insert(0, backend)
    from caafseg.bundle import load_bundle
    from caafseg.detect import load_detector_bundle
    from src.utils import git_commit

    det_dirs, seg_dirs = model_dirs(Path(a.model_store), Path(a.bench_store))
    det_keys, seg_keys = model_keys(det_dirs), model_keys(seg_dirs)
    dirs = {"nsclc": a.nsclc_dir, "rider": a.rider_dir, "radiomics": a.radiomics_dir, "lndb": a.lndb_dir}
    sources = [s for ds, d in dirs.items() if d for s in dataset_sources(ds, Path(d))[:a.limit]]
    if not sources:
        raise SystemExit("cần ít nhất một trong --nsclc-dir, --rider-dir, --radiomics-dir, --lndb-dir")
    cache, errors, providers = Cache(Path(a.cache_dir)), [], set()
    detectors = {k: load_detector_bundle(p) for k, p in det_dirs.items()}
    min_scores = {k: float(b.default_score_thresh) for k, b in detectors.items()}
    if "detect" in a.stage:
        providers |= {b.session.ort_provider for b in detectors.values()}
        print(f"[detect] {len(sources)} ca, provider {sorted(providers)}", flush=True)
        errors += run_detect(sources, detectors, det_keys, cache, a.load_workers, a.det_parallel)
    for b in detectors.values():
        b.close()                                      # trả bộ nhớ GPU trước khi nạp Segmentor
    if "segment" in a.stage:
        segmentors = {k: load_bundle(p) for k, p in seg_dirs.items()}
        providers |= {b.model.ort_provider for b in segmentors.values()}
        print(f"[segment] provider {sorted(providers)}", flush=True)
        errors += run_segment(sources, segmentors, seg_keys, det_keys, min_scores, cache, a.seed, a.load_workers, a.seg_parallel)
    if "report" in a.stage:
        rep = build_report([(s.dataset, s.case_id) for s in sources], cache, det_keys, seg_keys, min_scores, Path(a.out_dir), a.n_boot, a.seed,
                           {"commit": git_commit(), "providers": ", ".join(sorted(providers)) or "đọc cache", "errors": errors,
                            "digests": {**det_keys, **seg_keys}}, Path(a.ref_dir))
        copy_cohorts(dirs, Path(a.out_dir))
        print(f"→ {Path(a.out_dir) / 'clinical_eval.md'} | thiếu {len(rep['missing'])} ca", flush=True)
        if rep["missing"]:
            return 1
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
