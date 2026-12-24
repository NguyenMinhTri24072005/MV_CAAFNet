"""Đo thời gian suy luận CPU của các bundle ONNX trên cùng một máy (Bảng 5.7 của báo cáo, PLAN Phase 22).

Mỗi bundle nhận đầu vào ngẫu nhiên đúng kích thước hợp đồng, lô 1, bỏ lượt khởi động. Mỗi vòng đo lần lượt từng bundle, mỗi bundle chạy
`block` lượt liên tiếp (giống ứng dụng gọi cùng một mô hình cho nhiều lát) và lấy trung vị; tỉ số tốc độ là trung vị của tỉ số giữa hai
bundle trong cùng một vòng, nên ít phụ thuộc xung nhịp lúc đo. Không cần torch.

    app/backend/.venv/Scripts/python.exe -X utf8 tools/bench_cpu_latency.py [--part seg|det|all]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.detect.bench_cpu import cpu_info  # noqa: E402

SEG = {"SE": "caafseg-luna16-baseline_resunetpp/1.0.0", "A0": "caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos/1.0.0",
       "A3": "caafseg-luna16-a3_gauss_prior/2.0.0"}
DET = {"D0": "caafdet-luna16-scpm_baseline/1.0.0", "D1": "caafdet-luna16-scpm_se_coord_refocal/2.0.0", "D2": "caafdet-luna16-scpm_full_sioupp/2.0.0",
       "D3": "caafdet-luna16-scpm_full_aug3d_cos/2.0.0", "D4": "caafdet-luna16-scpm_official/2.0.0"}


def session(path: Path, threads: int, arena: bool) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads, so.log_severity_level, so.enable_cpu_mem_arena = threads, 1, 3, arena
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def bench(group: dict[str, str], store: Path, rounds: int, block: int, threads: int, arena: bool, ratios: dict[str, float], pairs) -> list[dict]:
    rng, runs = np.random.default_rng(0), {}
    for ma, d in group.items():
        meta = yaml.safe_load((store / d / "bundle.yaml").read_text(encoding="utf-8"))
        shape = [1, *meta["interface"]["input"]["shape"][1:]]
        s = session(store / d / "model.onnx", threads, arena)
        x = {s.get_inputs()[0].name: rng.random(shape, dtype=np.float32)}
        s.run(None, x)
        runs[ma] = (s, x, shape, [])
    for _ in range(rounds):
        for s, x, _, t in runs.values():
            ms = []
            for i in range(block + (block > 1)):
                t0 = time.perf_counter()
                s.run(None, x)
                ms.append(1000 * (time.perf_counter() - t0))
            t.append(statistics.median(ms[-block:]))          # bỏ lượt đầu của khối
    for a, b in pairs:
        ratios[f"{a}/{b}"] = round(statistics.median(x / y for x, y in zip(runs[a][3], runs[b][3])), 3)
    return [{"ma": ma, "bundle": group[ma], "input": shape, "rounds": rounds, "block": block, "ms_median": round(statistics.median(t), 2),
             "ms_min": round(min(t), 2), "ms_max": round(max(t), 2)} for ma, (_, _, shape, t) in runs.items()]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model-store", default=str(ROOT / "models"))
    p.add_argument("--part", choices=("seg", "det", "all"), default="all", help="Phần đo lại; phần kia giữ số đã ghi trong --out")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", default=str(ROOT / "reports/app/cpu_latency_v2.0.0.json"))
    a = p.parse_args()
    store = Path(a.model_store)
    old = json.loads(Path(a.out).read_text(encoding="utf-8")) if a.part != "all" else {}
    ratios: dict[str, float] = old.get("ratio_median_per_round", {})
    out = {**old, "created": dt.datetime.now().isoformat(timespec="seconds"), "may": f"{cpu_info()['cpu']}, {a.threads} luồng", "cpu": platform.processor(),
           "platform": platform.platform(), "onnxruntime": ort.__version__, "threads": a.threads}
    if a.part in ("seg", "all"):
        out["segment"] = bench(SEG, store, 8, 10, a.threads, True, ratios, [("A0", "A3"), ("A3", "SE")])
    if a.part in ("det", "all"):
        out["detect"] = bench(DET, store, 7, 1, a.threads, False, ratios, [("D3", "D0"), ("D3", "D4")])
    out["ratio_median_per_round"] = ratios
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    for x in out["segment"] + out["detect"]:
        print(f"{x['ma']:>3} {x['ms_median']:9.1f} ms  [{x['ms_min']:.1f}; {x['ms_max']:.1f}]")
    print(ratios)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
