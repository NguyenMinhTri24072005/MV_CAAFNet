"""Đo RAM tiến trình phục vụ `caafseg` + `caafdet` qua nhiều ca nối tiếp — kiểm chứng điều kiện chuyển giao `CP-15` →
Phase 16 (`Z7`): phiên ORT Detector `enable_cpu_mem_arena = False` + giải phóng khối 1 mm ngay sau `detect`.

Mô phỏng đúng đường của backend (`caafseg_api`, 1 tiến trình) bằng chính mã phục vụ:
1. nạp bundle phân đoạn `production` (`registry.yaml`) + Detector `production` (`registry_detect.yaml`) qua
   `ModelService` / `DetectorService` (kiểm SHA-256 + tự kiểm), như lúc khởi động;
2. mỗi ca: đọc DICOM gốc bằng `caafseg.io.read_volume` (như `POST /studies`), ghi `hu.npy`, bỏ `Volume`; rồi mở lại
   `hu.npy` dạng mmap (như `Study.volume()`), `caafseg.detect.detect` (như `POST .../detect`), `caafseg.segment` tại
   ứng viên Top-1 kèm bán kính của ứng viên (như `POST .../segmentations`, `seed_source = auto_detect`).
Một luồng nền lấy mẫu RSS mỗi 20 ms để có **đỉnh RSS theo từng chặng** (Windows `PeakWorkingSetSize` chỉ có đỉnh trọn
đời); cuối cùng ghi cả đỉnh trọn đời + commit riêng đỉnh.

    cd app/backend
    ORT_NUM_THREADS=4 uv run python -X utf8 ../../tools/bench_detect_rss.py --cases R01-081 R01-128 \
        --out-json ../../reports/detect/phase16_rss_v1.0.0.json

Không import torch. Dữ liệu: `data/NSCLC-Radiogenomics/CT/<pid>__<uid>/`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT / "app" / "backend", REPO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

SLO_MB = 2.2 * 1024


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cases", nargs="+", default=["R01-081", "R01-128"], help="Mã BN NSCLC (chạy nối tiếp)")
    p.add_argument("--raw-dir", default=str(REPO_ROOT / "data" / "NSCLC-Radiogenomics"))
    p.add_argument("--model-store", default=str(REPO_ROOT / "models"))
    p.add_argument("--detector", default=None, metavar="ID@VERSION", help="Detector cần đo (mặc định production), để làm --ops của evaluate_bundle")
    p.add_argument("--threads", type=int, default=4, help="ORT_NUM_THREADS")
    p.add_argument("--out-json", default=None)
    return p


class RssSampler:
    """Lấy mẫu RSS nền; `mark(stage)` đóng chặng vừa chạy xong, đặt tên nó là `stage` (ghi RSS cuối + đỉnh trong
    chặng), rồi mở chặng kế tiếp."""

    def __init__(self, interval_s: float = 0.02):
        from src.detect.bench_cpu import memory_mb

        self._mem = memory_mb
        self.interval = interval_s
        self.rows: list[dict] = []
        self._peak = self._mem()["rss_mb"]
        self._t0 = time.perf_counter()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _run(self):
        while not self._stop.is_set():
            rss = self._mem()["rss_mb"]
            with self._lock:
                self._peak = max(self._peak, rss)
            time.sleep(self.interval)

    def mark(self, stage: str) -> dict:
        m = self._mem()
        with self._lock:
            row = {"stage": stage, "seconds": round(time.perf_counter() - self._t0, 2),
                   "rss_end_mb": m["rss_mb"], "peak_in_stage_mb": round(max(self._peak, m["rss_mb"]), 1),
                   "peak_lifetime_mb": m["peak_rss_mb"]}
            self.rows.append(row)
            self._peak, self._t0 = m["rss_mb"], time.perf_counter()
        print(f"[rss] {row['stage']:<28} {row['seconds']:>7.1f}s  cuối {row['rss_end_mb']:>7.1f} MB  "
              f"đỉnh chặng {row['peak_in_stage_mb']:>7.1f} MB", flush=True)
        return row

    def close(self):
        self._stop.set()
        self._th.join()


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    os.environ["ORT_NUM_THREADS"] = str(args.threads)
    import yaml

    from caafseg.detect import detect, load_detect_registry
    from caafseg.io import Volume, read_volume
    from caafseg.segment import SegmentOptions, segment
    from caafseg_api.observability import setup_logging
    from caafseg_api.services.detector import DetectorService
    from caafseg_api.services.models import ModelService
    from src.detect.bench_cpu import cpu_info, memory_mb

    setup_logging("WARNING")
    smp = RssSampler()
    smp.mark("import")
    seg_svc = ModelService(Path(args.model_store), REPO_ROOT / "app" / "models" / "registry.yaml")
    seg = seg_svc.load_default()
    smp.mark("load_caafseg")
    work = Path(tempfile.mkdtemp(prefix="rss_bench_"))
    det_reg = REPO_ROOT / "app" / "models" / "registry_detect.yaml"
    if args.detector:                                              # registry tạm có ứng viên ở vị trí production
        entries = [{**e, "stage": "production" if f"{e['id']}@{e['version']}" == args.detector else "archived"} for e in load_detect_registry(det_reg)]
        det_reg = work / "registry_detect.yaml"
        det_reg.write_text(yaml.safe_dump({"bundles": entries}), encoding="utf-8")
    det_svc = DetectorService(Path(args.model_store), det_reg)
    det = det_svc.load_default()
    if seg is None or det is None:
        print(f"không nạp được bundle: seg={seg_svc.error} det={det_svc.error}", file=sys.stderr)
        shutil.rmtree(work, ignore_errors=True)
        return 2
    smp.mark("load_caafdet")
    runs = []
    try:
        for pid in args.cases:
            ct_dir = sorted(p for p in (Path(args.raw_dir) / "CT").glob(f"{pid}__*") if p.is_dir())[0]
            t0 = time.perf_counter()
            vol = read_volume(ct_dir)                              # POST /studies
            np.save(work / f"{pid}.npy", vol.hu)
            meta = {"spacing": vol.spacing_zyx, "origin": vol.origin_xyz, "direction": vol.direction,
                    "meta": dict(vol.meta), "shape": vol.shape}
            del vol
            gc.collect()
            t_read = time.perf_counter() - t0
            smp.mark(f"{pid}:upload_read")
            hu = np.load(work / f"{pid}.npy", mmap_mode="r")      # Study.volume()
            study_vol = Volume(hu=hu, spacing_zyx=meta["spacing"], origin_xyz=meta["origin"],
                               direction=meta["direction"], meta=meta["meta"])
            with det_svc.running():
                res = detect(study_vol, det)                       # POST .../detect
            smp.mark(f"{pid}:detect")
            top = res.candidates[0] if res.candidates else None
            # POST .../segmentations (auto_detect); bundle interface_version 1 không dùng bán kính cho khung cắt
            seg_res = segment(study_vol, top.zyx, seg, SegmentOptions(radius_mm=top.diameter_mm / 2)) if top else None
            smp.mark(f"{pid}:segment")
            runs.append({"case": pid, "orig_shape_zyx": list(meta["shape"]), "read_s": round(t_read, 2),
                         "detect_s": res.elapsed_s, "n_windows": res.n_windows, "crop_zyx": res.crop_zyx,
                         "lung_box_version": res.lung_box_version, "timings": res.timings,
                         "n_candidates": len(res.candidates), "top1_zyx": top.zyx if top else None,
                         "top1_score": top.score if top else None,
                         "segment_s": round(seg_res.seconds, 2) if seg_res else None,
                         "seg_voxels": int(np.count_nonzero(seg_res.mask)) if seg_res else None})
            del study_vol, hu, res, seg_res
            gc.collect()
            (work / f"{pid}.npy").unlink(missing_ok=True)
            smp.mark(f"{pid}:released")
    finally:
        smp.close()
        shutil.rmtree(work, ignore_errors=True)
    peak = memory_mb()
    stage = {r["stage"]: r for r in smp.rows}
    detect_peaks = [stage[f"{r['case']}:detect"]["peak_in_stage_mb"] for r in runs]
    serve_peak = max(max(stage[f"{r['case']}:{s}"]["peak_in_stage_mb"] for s in ("detect", "segment")) for r in runs)
    out = {
        "created": dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), "machine": cpu_info(), "threads": args.threads,
        "seg_bundle": seg.label, "det_bundle": det.label, "det_lung_box_version": det.lung_box_version,
        "det_ort": {"enable_cpu_mem_arena": bool(det.session.options.enable_cpu_mem_arena),
                    "intra_op_num_threads": det.session.options.intra_op_num_threads,
                    "inter_op_num_threads": det.session.options.inter_op_num_threads,
                    "max_batch": det.session.max_batch},
        "runs": runs, "stages": smp.rows,
        "peak_detect_stage_mb": detect_peaks, "peak_detect_segment_mb": serve_peak,
        "peak_rss_lifetime_mb": peak["peak_rss_mb"], "peak_private_mb": peak["peak_private_mb"],
        "slo_mb": SLO_MB, "passed_lifetime": peak["peak_rss_mb"] <= SLO_MB,
        "rss_after_each_case_mb": [stage[f"{r['case']}:released"]["rss_end_mb"] for r in runs],
    }
    print(json.dumps({k: out[k] for k in ("peak_detect_stage_mb", "peak_detect_segment_mb", "peak_rss_lifetime_mb",
                                          "peak_private_mb", "rss_after_each_case_mb", "passed_lifetime")},
                     ensure_ascii=False), flush=True)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
