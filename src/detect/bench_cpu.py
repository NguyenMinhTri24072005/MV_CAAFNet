"""Benchmark CPU Detector ONNX + trần RAM khi nạp đồng thời `caafseg` + `caafdet` — SPECS §15.4, OPEN_ISSUES `Z7`.

Không import `torch`; chạy trong môi trường `app/backend` (có `onnxruntime`, `caafseg`) từ gốc repo:

    ORT_NUM_THREADS=4 uv run --project app/backend python -X utf8 -m src.detect.bench_cpu sweep \
        --det-bundle models/caafdet-luna16-scpm_baseline/1.0.0 --raw-dir data/NSCLC-Radiogenomics \
        --targets data/detect_3d/nsclc/targets.csv --scans data/detect_3d/nsclc/scans.csv \
        --out-json reports/detect/cpu_benchmark_v1.0.0.json
    ... -m src.detect.bench_cpu dual --det-bundle ... --seg-bundle models/caafseg-luna16-…/1.0.0 --cases R01-094 ...
    ... -m src.detect.bench_cpu report --json reports/detect/cpu_benchmark_v1.0.0.json --out-md ….md

Đường xử lý mỗi ca giống lõi phục vụ Phase 16 (§16.1): **đọc DICOM gốc** bằng `caafseg.io.read_dicom_dir` (ép LPS,
`int16` HU) → `coords_3d.preprocess_sitk_image` (resample 1 mm³, hộp phổi + 20 mm, thống kê HU) → cửa sổ trượt `96³`
(`sw_stride`) trên một phiên `onnxruntime` CPU (`intra_op = ORT_NUM_THREADS = 4`, `inter_op = 1`, lô `batch`) →
`froc.infer_volume` (đỉnh cục bộ + 3D Sphere NMS, hậu xử lý theo `bundle.yaml`).
- `sweep`: mỗi cấu hình `(sw_stride, batch)` chạy trong **một tiến trình con riêng** (đỉnh RSS là cực đại trọn đời tiến
  trình nên phải tách) trên cùng tập ca; ghi giây/ca (đọc DICOM, tiền xử lý, suy luận), ms/cửa sổ, số ứng viên, độ nhạy
  tại `default_score_thresh` của bundle (nốt thật lấy tọa độ thế giới từ `targets.csv`, khớp `d ≤ max(r, 3 mm)`), hạng
  của ứng viên trúng, FP/ca, đỉnh RSS sau từng chặng. Kết quả ghi dần vào JSON sau mỗi cấu hình.
- `dual`: **một tiến trình** nạp cả bundle phân đoạn (`caafseg.bundle.load_bundle`, kiểm SHA-256) và Detector, rồi chạy
  liên tiếp `detect → segment` (click = tâm ứng viên Top-1 ánh xạ về voxel gốc) trên ca lớn; ghi đỉnh RSS.
- `report`: bảng Markdown từ JSON.
Đỉnh RSS: Windows `PeakWorkingSetSize` (`GetProcessMemoryInfo`), Linux `ru_maxrss`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STRIDES = (64, 48, 32)
DEFAULT_BATCHES = (1, 2)
DEFAULT_THREADS = 4
RSS_SLO_MB = 2.2 * 1024           # [A] Z7: tổng RSS đỉnh caafseg + caafdet ≤ 2,2 GB (< trần 3 GB)


# ---------------------------------------------------------------------------
# Bộ nhớ tiến trình
# ---------------------------------------------------------------------------
def _win_counters():
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo")
    return c


def memory_mb() -> dict[str, float]:
    """`rss_mb` (hiện tại), `peak_rss_mb` (đỉnh trọn đời tiến trình), `peak_private_mb` (Windows: commit riêng đỉnh)."""
    mb = 1024.0 ** 2
    if sys.platform == "win32":
        c = _win_counters()
        return {"rss_mb": round(c.WorkingSetSize / mb, 1), "peak_rss_mb": round(c.PeakWorkingSetSize / mb, 1),
                "peak_private_mb": round(c.PeakPagefileUsage / mb, 1)}
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0     # Linux: KiB
    rss = peak
    try:
        with open("/proc/self/statm") as fh:
            rss = int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / mb
    except OSError:
        pass
    return {"rss_mb": round(rss, 1), "peak_rss_mb": round(peak, 1), "peak_private_mb": None}


def cpu_info() -> dict[str, Any]:
    name = platform.processor() or platform.machine()
    if sys.platform == "win32":
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"],
                                 capture_output=True, text=True, timeout=30).stdout.strip()
            name = out or name
        except (OSError, subprocess.SubprocessError):
            pass
    elif Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                name = line.split(":", 1)[1].strip()
                break
    return {"cpu": name, "logical_cpus": os.cpu_count(), "platform": platform.platform(),
            "python": platform.python_version()}


# ---------------------------------------------------------------------------
# Detector ONNX
# ---------------------------------------------------------------------------
def load_det_meta(bundle_dir: Path) -> dict[str, Any]:
    import yaml

    return yaml.safe_load((bundle_dir / "bundle.yaml").read_text(encoding="utf-8"))


def det_session(bundle_dir: Path, threads: int, arena: bool = True):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = int(threads)
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    so.enable_cpu_mem_arena = bool(arena)          # False: trả bộ nhớ Conv3D tạm cho hệ điều hành sau mỗi lần chạy
    return ort.InferenceSession(str(bundle_dir / "model.onnx"), so, providers=["CPUExecutionProvider"])


class OnnxDetFn:
    """`model_fn` NumPy cho `froc.infer_volume`, cộng dồn thời gian `session.run` và số cửa sổ."""

    def __init__(self, sess, n_levels: int):
        self.sess = sess
        self.names = [o.name for o in sess.get_outputs()]
        self.n_levels = n_levels
        self.seconds = 0.0
        self.windows = 0
        self.runs = 0

    def __call__(self, x: np.ndarray):
        t0 = time.perf_counter()
        out = self.sess.run(self.names, {"x": np.ascontiguousarray(x, np.float32)})
        self.seconds += time.perf_counter() - t0
        self.windows += len(x)
        self.runs += 1
        return [tuple(out[3 * k:3 * k + 3]) for k in range(self.n_levels)]


def find_ct_dir(raw_dir: Path, pid: str) -> Path:
    hits = sorted(p for p in (raw_dir / "CT").glob(f"{pid}__*") if p.is_dir())
    if not hits:
        raise FileNotFoundError(f"không thấy thư mục DICOM {raw_dir / 'CT'}/{pid}__*")
    return hits[0]


def pick_cases(scans_csv: Path, raw_dir: Path, n: int = 5) -> list[str]:
    """`n` ca đại diện theo thể tích hộp phổi: nhỏ nhất, phân vị 25/50/75, lớn nhất (chỉ ca có thư mục DICOM)."""
    import pandas as pd

    df = pd.read_csv(scans_csv, dtype={"scan_id": str})
    df = df[[any(p.is_dir() for p in (raw_dir / "CT").glob(f"{s}__*")) for s in df["scan_id"]]]
    df = df.assign(vox=df["crop_d"] * df["crop_h"] * df["crop_w"]).sort_values("vox").reset_index(drop=True)
    idx = sorted({int(round(q * (len(df) - 1))) for q in np.linspace(0.0, 1.0, n)})
    return [str(df.loc[i, "scan_id"]) for i in idx]


def load_gts(targets_csv: Path) -> dict[str, np.ndarray]:
    """`scan_id → (M, 4)` = `(world_x, world_y, world_z, r_mm)`."""
    import pandas as pd

    df = pd.read_csv(targets_csv, dtype={"scan_id": str})
    return {k: g[["world_x", "world_y", "world_z", "r_mm"]].to_numpy(np.float64) for k, g in df.groupby("scan_id")}


def detect_case(vol, sess_fn: OnnxDetFn, meta: dict, sw_stride: int, batch: int):
    """`caafseg.io.Volume` → `(pre, ứng viên (K, 5) crop_1mm, thời gian)`."""
    from src.detect import froc
    from src.detect.coords_3d import preprocess_sitk_image

    pp, post = meta["preprocessing"], meta["postprocessing"]
    t0 = time.perf_counter()
    pre = preprocess_sitk_image(vol.to_sitk(), margin_mm=float(pp.get("lung_box_margin_mm", 20)))
    t_pre = time.perf_counter() - t0
    mem_pre = memory_mb()
    s0, w0 = sess_fn.seconds, sess_fn.windows
    t0 = time.perf_counter()
    cands = froc.infer_volume(
        sess_fn, pre.vol_hu, [int(s) for s in meta["strides"]], patch=int(meta["patch_size_3d"][0]),
        sw_stride=int(sw_stride), coord=int(meta["in_channels"]) == 4, score_thresh=0.05,
        edge_mm=float(post["edge_mm"]), nms_siou=float(post["nms_siou_thresh"]),
        nms_min_dist_mm=float(post["nms_min_dist_mm"]), max_candidates=int(post["max_candidates"]), batch=int(batch),
        norm_mode=str(meta["norm_mode"]), hu_mean=float(pre.hu_mean), hu_std=float(pre.hu_std),
        hu_window=tuple(pp["hu_window"]))
    t_det = time.perf_counter() - t0
    return pre, cands, {"preprocess_s": t_pre, "detect_s": t_det, "onnx_s": sess_fn.seconds - s0,
                        "n_windows": sess_fn.windows - w0, "mem_after_preprocess": mem_pre}


def score_case(cands: np.ndarray, gts_world: np.ndarray, geom, thr: float, hit_min_mm: float = 3.0) -> dict[str, Any]:
    from src.detect import froc

    g = np.zeros((0, 4))
    if len(gts_world):
        g = np.column_stack([geom.world_to_crop(gts_world[:, :3]), gts_world[:, 3]])
    c = cands[np.argsort(-cands[:, 4], kind="stable")] if len(cands) else cands
    H = froc.hit_matrix(c, g, hit_min_mm)
    ranks, scores = [], []
    for j in range(len(g)):
        hits = np.flatnonzero(H[:, j])
        ranks.append(int(hits[0]) + 1 if len(hits) else -1)
        scores.append(float(c[hits[0], 4]) if len(hits) else None)
    above = c[:, 4] >= thr if len(c) else np.zeros(0, bool)
    tp_thr = int(sum(1 for r, s in zip(ranks, scores) if r > 0 and s is not None and s >= thr))
    hit_any = H[above].any(axis=1) if len(c) else np.zeros(0, bool)
    return {"n_gt": int(len(g)), "n_cands": int(len(c)), "n_above_thr": int(above.sum()), "gt_rank": ranks,
            "gt_score": scores, "tp_at_thr": tp_thr, "fp_at_thr": int((~hit_any).sum())}


def run_one(args: argparse.Namespace) -> int:
    """Tiến trình con: 1 cấu hình `(sw_stride, batch)` trên mọi ca → in 1 dòng JSON."""
    sys.path.insert(0, str(REPO_ROOT / "app" / "backend"))
    from caafseg.io import read_dicom_dir

    bundle = Path(args.det_bundle)
    meta = load_det_meta(bundle)
    thr = float(meta["default_score_thresh"])
    gts = load_gts(Path(args.targets))
    m0 = memory_mb()
    fn = OnnxDetFn(det_session(bundle, args.threads, arena=not args.no_arena), len(meta["strides"]))
    mem_loaded = memory_mb()
    cases = []
    for pid in args.cases:
        t0 = time.perf_counter()
        vol = read_dicom_dir(find_ct_dir(Path(args.raw_dir), pid))
        t_read = time.perf_counter() - t0
        pre, cands, tm = detect_case(vol, fn, meta, args.sw_stride, args.batch)
        sc = score_case(cands, gts.get(pid, np.zeros((0, 4))), pre.geometry, thr)
        cases.append({"case": pid, "orig_shape_zyx": list(vol.shape), "spacing_zyx": [round(v, 4) for v in vol.spacing_zyx],
                      "lung_box_zyx": list(pre.vol_hu.shape), "read_dicom_s": round(t_read, 2),
                      "preprocess_s": round(tm["preprocess_s"], 2), "detect_s": round(tm["detect_s"], 2),
                      "onnx_s": round(tm["onnx_s"], 2), "n_windows": tm["n_windows"],
                      "ms_per_window": round(1000 * tm["onnx_s"] / max(tm["n_windows"], 1), 1),
                      "total_s": round(t_read + tm["preprocess_s"] + tm["detect_s"], 2), **sc,
                      "peak_rss_mb_after": memory_mb()["peak_rss_mb"]})
        del vol, pre, cands
        print(f"[bench] stride {args.sw_stride} batch {args.batch} {pid}: {cases[-1]['total_s']:.1f}s "
              f"({cases[-1]['n_windows']} cửa sổ, {cases[-1]['ms_per_window']} ms/cửa sổ), hạng nốt {sc['gt_rank']}",
              file=sys.stderr, flush=True)
    out = {"sw_stride": args.sw_stride, "batch": args.batch, "threads": args.threads,
           "det_cpu_mem_arena": not args.no_arena, "memory_start": m0,
           "memory_after_load": mem_loaded, "memory_end": memory_mb(), "cases": cases}
    print("BENCH_JSON " + json.dumps(out, ensure_ascii=False), flush=True)
    return 0


def summarize_config(r: dict) -> dict[str, Any]:
    cs = r["cases"]
    n_gt = sum(c["n_gt"] for c in cs)
    ranks = [k for c in cs for k in c["gt_rank"]]
    return {"sw_stride": r["sw_stride"], "batch": r["batch"], "n_cases": len(cs),
            "mean_total_s": round(float(np.mean([c["total_s"] for c in cs])), 1),
            "mean_detect_s": round(float(np.mean([c["detect_s"] for c in cs])), 1),
            "max_detect_s": round(float(np.max([c["detect_s"] for c in cs])), 1),
            "mean_read_preprocess_s": round(float(np.mean([c["read_dicom_s"] + c["preprocess_s"] for c in cs])), 1),
            "ms_per_window": round(1000 * sum(c["onnx_s"] for c in cs) / max(sum(c["n_windows"] for c in cs), 1), 1),
            "mean_windows": round(float(np.mean([c["n_windows"] for c in cs])), 1),
            "mean_cands": round(float(np.mean([c["n_cands"] for c in cs])), 1),
            "sens_at_thr": round(sum(c["tp_at_thr"] for c in cs) / max(n_gt, 1), 3),
            "fp_per_case_at_thr": round(float(np.mean([c["fp_at_thr"] for c in cs])), 2),
            "recall@1": round(sum(1 for k in ranks if 0 < k <= 1) / max(n_gt, 1), 3),
            "recall@5": round(sum(1 for k in ranks if 0 < k <= 5) / max(n_gt, 1), 3),
            "recall_any": round(sum(1 for k in ranks if k > 0) / max(n_gt, 1), 3),
            "peak_rss_mb": r["memory_end"]["peak_rss_mb"], "peak_private_mb": r["memory_end"].get("peak_private_mb")}


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def sweep(args: argparse.Namespace) -> int:
    raw = Path(args.raw_dir)
    cases = args.cases or pick_cases(Path(args.scans), raw, args.n_cases)
    out = Path(args.out_json)
    data = _load_json(out)
    meta = load_det_meta(Path(args.det_bundle))
    data.update({"created": dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), "machine": cpu_info(),
                 "det_bundle": f"{meta['id']}@{meta['version']}", "n_threads": args.threads,
                 "ort_env": {"ORT_NUM_THREADS": str(args.threads), "intra_op_num_threads": args.threads,
                             "inter_op_num_threads": 1},
                 "source": "DICOM gốc NSCLC-Radiogenomics (caafseg.io.read_dicom_dir) → coords_3d.preprocess_sitk_image",
                 "cases": cases, "default_score_thresh": float(meta["default_score_thresh"])})
    key = args.store_key
    data.setdefault(key, [])
    done = {(c["sw_stride"], c["batch"]) for c in data[key]}
    env = dict(os.environ, ORT_NUM_THREADS=str(args.threads), PYTHONIOENCODING="utf-8")
    for stride in args.strides:
        for batch in args.batches:
            if (stride, batch) in done and not args.force:
                print(f"[bench] bỏ qua stride {stride} batch {batch} (đã có trong {out})", flush=True)
                continue
            cmd = [sys.executable, "-X", "utf8", "-m", "src.detect.bench_cpu", "run-one", "--det-bundle", args.det_bundle,
                   "--raw-dir", args.raw_dir, "--targets", args.targets, "--sw-stride", str(stride), "--batch",
                   str(batch), "--threads", str(args.threads), "--cases", *cases]
            cmd += ["--no-arena"] if args.no_arena else []
            print(f"[bench] stride {stride} batch {batch}: {len(cases)} ca …", flush=True)
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, text=True, encoding="utf-8")
            if proc.returncode != 0:
                print(f"[bench] LỖI stride {stride} batch {batch}: mã {proc.returncode}", flush=True)
                return 1
            line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("BENCH_JSON "))
            res = json.loads(line[len("BENCH_JSON "):])
            res["wall_s"] = round(time.perf_counter() - t0, 1)
            res["summary"] = summarize_config(res)
            data[key] = [c for c in data[key] if (c["sw_stride"], c["batch"]) != (stride, batch)] + [res]
            _write_json(out, data)
            s = res["summary"]
            print(f"[bench] → {s['mean_detect_s']} s/ca detect, {s['ms_per_window']} ms/cửa sổ, sens@thr "
                  f"{s['sens_at_thr']}, đỉnh RSS {s['peak_rss_mb']} MB", flush=True)
    return 0


def dual(args: argparse.Namespace) -> int:
    """1 tiến trình: nạp caafseg + caafdet → detect → segment (click Top-1) trên từng ca; đo đỉnh RSS."""
    sys.path.insert(0, str(REPO_ROOT / "app" / "backend"))
    from caafseg.bundle import load_bundle
    from caafseg.io import read_dicom_dir
    from caafseg.segment import segment

    os.environ.setdefault("ORT_NUM_THREADS", str(args.threads))
    stages: list[dict[str, Any]] = [{"stage": "start", **memory_mb()}]
    seg_bundle = load_bundle(args.seg_bundle, verify=True)
    _ = seg_bundle.model                                     # tạo phiên ONNX phân đoạn (như backend khi khởi động)
    stages.append({"stage": "load_caafseg", **memory_mb()})
    det_dir = Path(args.det_bundle)
    meta = load_det_meta(det_dir)
    fn = OnnxDetFn(det_session(det_dir, args.threads, arena=not args.no_arena), len(meta["strides"]))
    stages.append({"stage": "load_caafdet", **memory_mb()})
    gts = load_gts(Path(args.targets))
    runs = []
    for pid in args.cases:
        t0 = time.perf_counter()
        vol = read_dicom_dir(find_ct_dir(Path(args.raw_dir), pid))
        t_read = time.perf_counter() - t0
        stages.append({"stage": f"{pid}:read_dicom", **memory_mb()})
        pre, cands, tm = detect_case(vol, fn, meta, args.sw_stride, args.batch)
        stages.append({"stage": f"{pid}:preprocess", **tm["mem_after_preprocess"]})
        stages.append({"stage": f"{pid}:detect", **memory_mb()})
        sc = score_case(cands, gts.get(pid, np.zeros((0, 4))), pre.geometry, float(meta["default_score_thresh"]))
        top = cands[np.argsort(-cands[:, 4], kind="stable")][0]
        click = [int(v) for v in pre.geometry.crop_to_orig_int(top[:3])]
        if args.free_after_detect:
            import gc

            del pre
            gc.collect()
        t0 = time.perf_counter()
        res = segment(vol, click, seg_bundle)
        t_seg = time.perf_counter() - t0
        stages.append({"stage": f"{pid}:segment", **memory_mb()})
        runs.append({"case": pid, "orig_shape_zyx": list(vol.shape), "read_dicom_s": round(t_read, 2),
                     "preprocess_s": round(tm["preprocess_s"], 2), "detect_s": round(tm["detect_s"], 2),
                     "n_windows": tm["n_windows"], "segment_s": round(t_seg, 2), "click_zyx": click,
                     "top1_score": round(float(top[4]), 4), "top1_is_nodule": bool(sc["gt_rank"] and sc["gt_rank"][0] == 1),
                     "seg_voxels": int(np.count_nonzero(res.mask)) if getattr(res, "mask", None) is not None else None})
        print(f"[dual] {pid}: detect {tm['detect_s']:.1f}s → segment {t_seg:.1f}s, đỉnh RSS "
              f"{stages[-1]['peak_rss_mb']} MB", file=sys.stderr, flush=True)
        del vol, cands, res
    peak = memory_mb()
    out = {"created": dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), "machine": cpu_info(),
           "seg_bundle": f"{seg_bundle.id}@{seg_bundle.version}", "seg_bundle_sha256": seg_bundle.digest,
           "seg_max_batch": seg_bundle.model.max_batch, "seg_threads": seg_bundle.model.num_threads,
           "det_bundle": f"{meta['id']}@{meta['version']}", "sw_stride": args.sw_stride, "batch": args.batch,
           "threads": args.threads, "free_after_detect": bool(args.free_after_detect),
           "det_cpu_mem_arena": not args.no_arena, "runs": runs,
           "stages": stages, "peak_rss_mb": peak["peak_rss_mb"], "peak_private_mb": peak["peak_private_mb"],
           "slo_mb": RSS_SLO_MB, "passed": peak["peak_rss_mb"] <= RSS_SLO_MB}
    if args.out_json:
        data = _load_json(Path(args.out_json))
        if args.diag_label:                          # chẩn đoán cách giảm RAM: không ghi đè số đo chính thức
            data.setdefault("dual_diagnostics", {})[args.diag_label] = out
        else:
            data["dual"] = out
        _write_json(Path(args.out_json), data)
    print(f"[dual] đỉnh RSS 1 tiến trình = {peak['peak_rss_mb']} MB ({'≤' if out['passed'] else '>'} "
          f"{RSS_SLO_MB:.0f} MB)", flush=True)
    return 0


def _config_rows(configs: list[dict]) -> list[str]:
    rows = ["| `sw_stride` | `batch` | arena ORT | ca | cửa sổ/ca (TB) | ms/cửa sổ | detect s/ca (TB / max) | đọc DICOM + "
            "tiền xử lý s/ca | tổng s/ca | ứng viên/ca | sens @thr | FP/ca @thr | Recall@1 | Recall@5 | đỉnh RSS (MB) |",
            "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in sorted(configs, key=lambda r: (-r["sw_stride"], r["batch"])):
        s = c["summary"]
        rows.append(f"| {s['sw_stride']} | {s['batch']} | {'bật' if c.get('det_cpu_mem_arena', True) else 'tắt'} | "
                    f"{s['n_cases']} | {s['mean_windows']} | {s['ms_per_window']} | {s['mean_detect_s']} / "
                    f"{s['max_detect_s']} | {s['mean_read_preprocess_s']} | {s['mean_total_s']} | {s['mean_cands']} | "
                    f"{s['sens_at_thr']} | {s['fp_per_case_at_thr']} | {s['recall@1']} | {s['recall@5']} | "
                    f"{s['peak_rss_mb']} |")
    return rows


def _case_rows(configs: list[dict]) -> list[str]:
    rows = ["| `sw_stride` | `batch` | ca | khối gốc (z, y, x) | hộp phổi 1 mm | cửa sổ | tiền xử lý s | detect s | "
            "ms/cửa sổ | hạng nốt | điểm nốt | ứng viên | FP @thr | đỉnh RSS sau ca (MB) |",
            "|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in sorted(configs, key=lambda r: (-r["sw_stride"], r["batch"])):
        for k in c["cases"]:
            sc = ", ".join("—" if v is None else f"{v:.3f}" for v in k["gt_score"])
            rows.append(f"| {c['sw_stride']} | {c['batch']} | {k['case']} | {tuple(k['orig_shape_zyx'])} | "
                        f"{tuple(k['lung_box_zyx'])} | {k['n_windows']} | {k['preprocess_s']} | {k['detect_s']} | "
                        f"{k['ms_per_window']} | {k['gt_rank']} | {sc} | {k['n_cands']} | {k['fp_at_thr']} | "
                        f"{k['peak_rss_mb_after']} |")
    return rows


def _dual_rows(d: dict) -> list[str]:
    rows = [f"- `{d['seg_bundle']}` (sha256 `{d['seg_bundle_sha256'][:16]}…`, `max_batch = {d['seg_max_batch']}`, "
            f"{d['seg_threads']} luồng) + `{d['det_bundle']}` (`sw_stride = {d['sw_stride']}`, `batch = {d['batch']}`, "
            f"{d['threads']} luồng, CPU memory arena Detector **{'bật' if d.get('det_cpu_mem_arena', True) else 'tắt'}**"
            f", giải phóng khối 1 mm sau detect: **{'có' if d.get('free_after_detect') else 'không'}**).",
            f"- **Đỉnh RSS = {d['peak_rss_mb']} MB** ({d['peak_rss_mb'] / 1024:.2f} GB) → "
            f"{'**ĐẠT**' if d['passed'] else '**KHÔNG ĐẠT**'} ngưỡng `≤ 2,2 GB` (2.253 MB; trần 3 GB)"
            + (f"; commit riêng đỉnh (Windows) {d['peak_private_mb']} MB" if d.get("peak_private_mb") else "") + ".",
            "", "| ca | khối gốc | đọc DICOM s | tiền xử lý s | detect s | cửa sổ | segment s | click (z, y, x) | "
            "Top-1 là nốt | voxel mặt nạ |", "|---|---|---:|---:|---:|---:|---:|---|---|---:|"]
    for r in d["runs"]:
        rows.append(f"| {r['case']} | {tuple(r['orig_shape_zyx'])} | {r['read_dicom_s']} | {r['preprocess_s']} | "
                    f"{r['detect_s']} | {r['n_windows']} | {r['segment_s']} | {tuple(r['click_zyx'])} | "
                    f"{'có' if r['top1_is_nodule'] else 'không'} | {r['seg_voxels']} |")
    rows += ["", "| chặng | RSS hiện tại (MB) | đỉnh RSS tới chặng này (MB) |", "|---|---:|---:|"]
    rows += [f"| {s['stage']} | {s['rss_mb']} | {s['peak_rss_mb']} |" for s in d["stages"]]
    return rows


def _micro_rows(mi: dict) -> list[str]:
    rows = [f"Đầu vào {mi['input']}; mỗi cấu hình 1 tiến trình con, 1 lượt khởi động + {mi['windows_per_config']} "
            "cửa sổ tính giờ. **Số micro-benchmark (ONNX thuần), không phải full-scan.**", "",
            "| `batch` | arena ORT | ms/cửa sổ | ms/lượt | khởi động ms | RSS sau nạp (MB) | RSS cuối (MB) | "
            "đỉnh RSS (MB) | tăng đỉnh khi suy luận (MB) |", "|---:|---|---:|---|---:|---:|---:|---:|---:|"]
    for r in mi["runs"]:
        rows.append(f"| {r['batch']} | {'bật' if r['arena'] else 'tắt'} | {r['ms_per_window']} | "
                    f"{', '.join(str(v) for v in r['ms_per_run'])} | {r['warmup_ms']} | {r['rss_after_load_mb']} | "
                    f"{r['rss_end_mb']} | {r['peak_rss_mb']} | +{r['infer_peak_delta_mb']} |")
    return rows


def _stride_rows(table: list[dict]) -> list[str]:
    rows = ["| ca | `sw_stride` | hộp phổi 1 mm (đường DICOM) | cửa sổ | cửa sổ theo `scans.csv` | ONNX ước lượng s "
            "(bs1 / bs2) | detect ước lượng s | detect đo thật s (cửa sổ) |",
            "|---|---:|---|---:|---:|---:|---:|---:|"]
    for t in sorted(table, key=lambda r: (r["case"], -r["sw_stride"])):
        meas = (f"**{t['detect_measured_s']}** ({t['n_windows_measured']})" if t.get("detect_measured_s") is not None
                else "—")
        rows.append(f"| {t['case']} | {t['sw_stride']} | {tuple(t['dicom_box_zyx'])} | {t['n_windows']} | "
                    f"{t['n_windows_scans_csv']} | {t.get('onnx_est_s_bs1')} / {t.get('onnx_est_s_bs2')} | "
                    f"{t['detect_est_s']} | {meas} |")
    return rows


def render_report(data: dict) -> str:
    m = data.get("machine", {})
    lines = [f"# Benchmark CPU Detector `{data.get('det_bundle')}` (SPECS §15.4, `Z7`)", "",
             f"- Máy đo: **{m.get('cpu')}** ({m.get('logical_cpus')} luồng logic), {m.get('platform')}, Python "
             f"{m.get('python')}; ONNX Runtime CPU `intra_op_num_threads = {data.get('n_threads')}`, "
             f"`inter_op_num_threads = 1`, `ORT_NUM_THREADS = {data.get('n_threads')}`.",
             f"- Dữ liệu: {data.get('source')} — đo **trọn đường đọc DICOM gốc + tiền xử lý + suy luận** (không dùng "
             "`.npz` tiền xử lý sẵn).",
             f"- Ngưỡng vận hành `default_score_thresh = {data.get('default_score_thresh')}` của bundle; nốt thật từ "
             "`data/detect_3d/nsclc/targets.csv` (tọa độ thế giới), trúng nếu `d ≤ max(r, 3 mm)`.",
             "- Mỗi cấu hình chạy trong **một tiến trình riêng** (đỉnh RSS là cực đại trọn đời tiến trình).",
             f"- Tạo bằng `python -m src.detect.bench_cpu` (lần ghi cuối {data.get('created')})."]
    if data.get("scope_note"):
        lines += [f"- Phạm vi: {data['scope_note']}"]
    if data.get("configs"):
        lines += ["", "## 1. Bảng đánh đổi `sw_stride` × `batch` (1 ca đại diện)", ""] + _config_rows(data["configs"])
    if data.get("selected"):
        lines += ["", "## 2. Cấu hình chốt trên 3 ca đại diện (nhỏ / trung bình / lớn nhất)", ""]
        lines += _config_rows(data["selected"])
    allc = data.get("configs", []) + data.get("selected", [])
    if allc:
        lines += ["", "### Chi tiết từng ca", ""] + _case_rows(allc)
    if data.get("micro"):
        lines += ["", "## 1. Micro-benchmark `batch` × CPU memory arena (vài cửa sổ `96³`)", ""]
        lines += _micro_rows(data["micro"])
    if data.get("stride_table"):
        lines += ["", "## 2. Bảng đánh đổi `sw_stride` (số cửa sổ chính xác × ms/cửa sổ)", "",
                  "Số cửa sổ tính đúng bằng `coords_3d.sliding_window_grid` trên hộp phổi của đường DICOM Phase 16. "
                  "*ONNX ước lượng* = số cửa sổ × ms/cửa sổ micro (arena bật, như lần đo full-scan). *detect ước "
                  "lượng* = số cửa sổ × (detect s / cửa sổ của lần **full-scan thật** cùng ca ở `sw_stride = 64`, "
                  "`batch = 1`), gồm cả chuẩn hóa + giải mã đỉnh + Sphere NMS. Chỉ ô **in đậm** là số đo full-scan "
                  "thật; mọi ô khác là ngoại suy. FROC/độ nhạy theo `sw_stride` 48/32 chưa đo trên CPU (để Colab).", ""]
        lines += _stride_rows(data["stride_table"])
    if data.get("dual"):
        lines += ["", "## 3. Tổng RAM 1 tiến trình nạp đồng thời `caafseg` + `caafdet` (`detect → segment`, cấu hình "
                  "mặc định của bundle)", ""] + _dual_rows(data["dual"])
    for k, d in (data.get("dual_diagnostics") or {}).items():
        lines += ["", f"### Chẩn đoán `{k}`", ""] + _dual_rows(d)
    for sec in ("analysis", "decision"):
        if data.get(sec):
            title = {"analysis": "## 4. Nguyên nhân & khuyến nghị cấu hình ORT cho Phase 16 (`caafseg.detect`)",
                     "decision": "## 5. Chốt `bundle.yaml.runtime`"}[sec]
            lines += ["", title, "", data[sec]]
    return "\n".join(lines) + "\n"


def report(args: argparse.Namespace) -> int:
    data = _load_json(Path(args.json))
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text(render_report(data), encoding="utf-8", newline="\n")
    print(f"Đã ghi {args.out_md}")
    return 0


# ---------------------------------------------------------------------------
# Micro-benchmark vài cửa sổ + ngoại suy theo lưới cửa sổ trượt (không chạy detect cả ca)
# ---------------------------------------------------------------------------
MICRO_CONFIGS = ((1, True), (1, False), (2, True), (2, False))      # (batch, CPU memory arena ORT)
MICRO_PREFIX = "MICRO_JSON "


def micro_one(args: argparse.Namespace) -> int:
    """(nội bộ) 1 cấu hình `(batch, arena)` trong tiến trình hiện tại: 1 lượt khởi động + `reps` lượt đo trên khối
    N(0, 1) `(batch, C, 96, 96, 96)` — thời gian Conv3D không phụ thuộc nội dung ảnh; in 1 dòng JSON."""
    bundle = Path(args.det_bundle)
    meta = load_det_meta(bundle)
    m_start = memory_mb()
    sess = det_session(bundle, args.threads, arena=not args.no_arena)
    fn = OnnxDetFn(sess, len(meta["strides"]))
    m_load = memory_mb()
    P = int(meta["patch_size_3d"][0])
    x = np.random.default_rng(0).standard_normal((args.batch, int(meta["in_channels"]), P, P, P), dtype=np.float32)
    t0 = time.perf_counter()
    fn(x)
    warm = time.perf_counter() - t0
    m_warm = memory_mb()
    fn.seconds, fn.windows, per_run = 0.0, 0, []
    for _ in range(int(args.reps)):
        s0 = fn.seconds
        fn(x)
        per_run.append(fn.seconds - s0)
    m_end = memory_mb()
    out = {"batch": int(args.batch), "arena": not args.no_arena, "reps": int(args.reps), "windows_timed": fn.windows,
           "warmup_ms": round(1000 * warm, 1), "ms_per_window": round(1000 * fn.seconds / max(fn.windows, 1), 1),
           "ms_per_run": [round(1000 * s, 1) for s in per_run],
           "rss_after_load_mb": m_load["rss_mb"], "rss_after_warmup_mb": m_warm["rss_mb"],
           "rss_end_mb": m_end["rss_mb"], "peak_rss_mb": m_end["peak_rss_mb"],
           "peak_private_mb": m_end["peak_private_mb"], "rss_start_mb": m_start["rss_mb"],
           "infer_peak_delta_mb": round(m_end["peak_rss_mb"] - m_load["rss_mb"], 1)}
    print(MICRO_PREFIX + json.dumps(out))
    return 0


def lung_boxes(args: argparse.Namespace, cases: list[str]) -> dict[str, dict[str, Any]]:
    """Hộp phổi 1 mm `(z, y, x)` của từng ca theo 2 nguồn: đường DICOM gốc Phase 16 (`read_dicom_dir` →
    `preprocess_sitk_image`, đúng đường đã đo full-scan) và `scans.csv` của `preprocess_3d` (đường đánh giá FROC)."""
    import pandas as pd

    sys.path.insert(0, str(REPO_ROOT / "app" / "backend"))
    from caafseg.io import read_dicom_dir

    from src.detect.coords_3d import preprocess_sitk_image

    df = pd.read_csv(args.scans, dtype={"scan_id": str}).set_index("scan_id")
    out = {}
    for pid in cases:
        t0 = time.perf_counter()
        pre = preprocess_sitk_image(read_dicom_dir(find_ct_dir(Path(args.raw_dir), pid)).to_sitk(), margin_mm=20.0)
        out[pid] = {"dicom_box_zyx": [int(s) for s in pre.vol_hu.shape],
                    "scans_csv_box_zyx": [int(df.loc[pid, k]) for k in ("crop_d", "crop_h", "crop_w")]
                    if pid in df.index else None, "read_preprocess_s": round(time.perf_counter() - t0, 2)}
        del pre
    return out


def stride_table(boxes: dict, micro_rows: list[dict], dual: dict | None, strides: list[int], patch: int,
                 arena: bool = True) -> list[dict[str, Any]]:
    """Số cửa sổ chính xác × ms/cửa sổ micro (ONNX thuần) + ước lượng trọn chặng detect theo s/cửa sổ full-scan thật
    của chính ca đó tại `sw_stride = 64`, `batch = 1` (gồm chuẩn hóa, giải mã đỉnh, Sphere NMS)."""
    from src.detect.coords_3d import sliding_window_grid

    ms = {r["batch"]: r["ms_per_window"] for r in micro_rows if r["arena"] == arena}
    measured = {r["case"]: r for r in (dual or {}).get("runs", [])}
    rows = []
    for pid, b in boxes.items():
        m = measured.get(pid)
        s_per_win = m["detect_s"] / m["n_windows"] if m and m.get("n_windows") else None
        for s in strides:
            n = len(sliding_window_grid(tuple(b["dicom_box_zyx"]), patch, int(s)))
            n_csv = len(sliding_window_grid(tuple(b["scans_csv_box_zyx"]), patch, int(s))) \
                if b.get("scans_csv_box_zyx") else None
            rows.append({"case": pid, "sw_stride": int(s), "dicom_box_zyx": b["dicom_box_zyx"], "n_windows": n,
                         "n_windows_scans_csv": n_csv,
                         **{f"onnx_est_s_bs{k}": round(n * v / 1000, 1) for k, v in sorted(ms.items())},
                         "detect_est_s": round(n * s_per_win, 1) if s_per_win else None,
                         "detect_measured_s": m["detect_s"] if m and int(s) == int(dual["sw_stride"]) else None,
                         "n_windows_measured": m["n_windows"] if m and int(s) == int(dual["sw_stride"]) else None})
    return rows


def micro(args: argparse.Namespace) -> int:
    bundle = Path(args.det_bundle)
    meta = load_det_meta(bundle)
    env = {**os.environ, "ORT_NUM_THREADS": str(args.threads)}
    rows = []
    for b, arena in MICRO_CONFIGS:
        cmd = [sys.executable, "-X", "utf8", "-m", "src.detect.bench_cpu", "micro-one", "--det-bundle", str(bundle),
               "--threads", str(args.threads), "--batch", str(b), "--reps", str(max(1, args.windows // b))]
        res = subprocess.run(cmd + ([] if arena else ["--no-arena"]), cwd=REPO_ROOT, env=env, capture_output=True,
                             text=True, encoding="utf-8", timeout=600)
        if res.returncode:
            print(res.stdout, res.stderr, file=sys.stderr)
            return 1
        r = json.loads(next(ln for ln in res.stdout.splitlines() if ln.startswith(MICRO_PREFIX))[len(MICRO_PREFIX):])
        rows.append(r)
        print(f"[micro] batch={b} arena={'bật' if arena else 'tắt'}: {r['ms_per_window']} ms/cửa sổ, "
              f"đỉnh RSS {r['peak_rss_mb']} MB (+{r['infer_peak_delta_mb']} MB so với sau nạp)")
    out = Path(args.out_json)
    data = _load_json(out)
    boxes = lung_boxes(args, args.cases)
    table = stride_table(boxes, rows, data.get("dual"), args.strides, int(meta["patch_size_3d"][0]))
    data.update({"created": dt.datetime.now().isoformat(timespec="seconds"), "machine": cpu_info(),
                 "det_bundle": f"{meta['id']}@{meta['version']}", "n_threads": int(args.threads),
                 "source": "DICOM gốc NSCLC-Radiogenomics (caafseg.io.read_dicom_dir) → coords_3d.preprocess_sitk_image",
                 "default_score_thresh": float(meta["default_score_thresh"]),
                 "micro": {"input": "N(0, 1) float32 (thời gian Conv3D không phụ thuộc nội dung)",
                           "windows_per_config": int(args.windows), "runs": rows},
                 "lung_boxes": boxes, "stride_table": table})
    _write_json(out, data)
    for t in table:
        print(f"[lưới] {t['case']} stride={t['sw_stride']}: {t['n_windows']} cửa sổ "
              f"(scans.csv {t['n_windows_scans_csv']}), ONNX ≈ {t.get('onnx_est_s_bs1')} s (bs1), "
              f"detect ≈ {t['detect_est_s']} s")
    print(f"Đã ghi {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Benchmark CPU Detector ONNX + RAM caafseg + caafdet (SPECS §15.4, Z7)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q, cases_required: bool = False):
        q.add_argument("--det-bundle", default="models/caafdet-luna16-scpm_baseline/1.0.0")
        q.add_argument("--raw-dir", default="data/NSCLC-Radiogenomics", help="Có CT/<pid>__<series_uid>/*.dcm")
        q.add_argument("--targets", default="data/detect_3d/nsclc/targets.csv")
        q.add_argument("--threads", type=int, default=DEFAULT_THREADS)
        q.add_argument("--cases", nargs="+", required=cases_required, default=None)

    q = sub.add_parser("sweep", help="Bảng sw_stride × batch (mỗi cấu hình 1 tiến trình con)")
    common(q)
    q.add_argument("--scans", default="data/detect_3d/nsclc/scans.csv")
    q.add_argument("--n-cases", type=int, default=5)
    q.add_argument("--strides", type=int, nargs="+", default=list(DEFAULT_STRIDES))
    q.add_argument("--batches", type=int, nargs="+", default=list(DEFAULT_BATCHES))
    q.add_argument("--out-json", default="reports/detect/cpu_benchmark_v1.0.0.json")
    q.add_argument("--force", action="store_true", help="Đo lại cấu hình đã có trong JSON")
    q.add_argument("--no-arena", action="store_true", help="Tắt CPU memory arena của phiên ONNX Detector")
    q.add_argument("--store-key", default="configs",
                   help="Khóa JSON lưu kết quả (configs = bảng đánh đổi; selected = cấu hình chốt trên nhiều ca)")
    q = sub.add_parser("run-one", help="(nội bộ) 1 cấu hình trong tiến trình hiện tại")
    common(q, cases_required=True)
    q.add_argument("--sw-stride", type=int, required=True)
    q.add_argument("--batch", type=int, required=True)
    q.add_argument("--no-arena", action="store_true")
    q = sub.add_parser("dual", help="1 tiến trình nạp caafseg + caafdet, detect → segment, đo đỉnh RSS")
    common(q, cases_required=True)
    q.add_argument("--seg-bundle", required=True)
    q.add_argument("--sw-stride", type=int, default=64)
    q.add_argument("--batch", type=int, default=1)
    q.add_argument("--free-after-detect", action="store_true", help="Giải phóng khối 1 mm trước khi segment")
    q.add_argument("--no-arena", action="store_true", help="Tắt CPU memory arena của phiên ONNX Detector")
    q.add_argument("--diag-label", default=None, help="Lưu vào dual_diagnostics[<nhãn>] thay vì dual (chẩn đoán)")
    q.add_argument("--out-json", default=None)
    q = sub.add_parser("micro", help="Micro-benchmark vài cửa sổ (batch × arena) + ngoại suy theo lưới sw_stride")
    common(q)
    q.set_defaults(cases=None)
    q.add_argument("--scans", default="data/detect_3d/nsclc/scans.csv")
    q.add_argument("--strides", type=int, nargs="+", default=list(DEFAULT_STRIDES))
    q.add_argument("--windows", type=int, default=2, help="Số cửa sổ được tính giờ mỗi cấu hình (ngoài 1 lượt khởi động)")
    q.add_argument("--out-json", default="reports/detect/cpu_benchmark_v1.0.0.json")
    q = sub.add_parser("micro-one", help="(nội bộ) 1 cấu hình micro trong tiến trình hiện tại")
    q.add_argument("--det-bundle", default="models/caafdet-luna16-scpm_baseline/1.0.0")
    q.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    q.add_argument("--batch", type=int, required=True)
    q.add_argument("--reps", type=int, default=2)
    q.add_argument("--no-arena", action="store_true")
    q = sub.add_parser("report", help="JSON → Markdown")
    q.add_argument("--json", default="reports/detect/cpu_benchmark_v1.0.0.json")
    q.add_argument("--out-md", default="reports/detect/cpu_benchmark_v1.0.0.md")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "micro" and not args.cases:
        args.cases = ["R01-081", "R01-094"]
    return {"sweep": sweep, "run-one": run_one, "dual": dual, "report": report, "micro": micro,
            "micro-one": micro_one}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
