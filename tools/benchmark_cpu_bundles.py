"""Benchmark độ trễ và RAM đỉnh trên CPU cho các model bundle ONNX (Phase 11.4, SPECS §11.3 & §13.6).

Chạy trong môi trường `app/backend` (không cần torch):
    cd app/backend
    uv run python ../../tools/benchmark_cpu_bundles.py --threads 4 --out-dir ../../reports/external

Mỗi cặp `(bundle, batch_size)` chạy trong một tiến trình con độc lập để đo **RAM đỉnh (Peak Working Set / RSS)**
chính xác, không bị nhiễu high-water-mark từ cỡ lô hay mô hình trước.

Tùy chọn `--update-bundles --max-batch <N>` ghi số đo vào `bundle.yaml.runtime`, tính lại `SHA256SUMS` và cập nhật
mã băm trong `app/models/registry.yaml`.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "app" / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

SLO_SEGMENT_SEC = 15.0
SLO_RAM_MB = 3072.0
SUMS_NAME = "SHA256SUMS"


def peak_rss_mb() -> float:
    """Peak RSS của tiến trình hiện tại (MiB) trên Windows hoặc POSIX."""
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        handle = k32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / (1024.0 * 1024.0)
        return 0.0
    import resource

    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (ru / (1024.0 * 1024.0)) if sys.platform == "darwin" else (ru / 1024.0)


def worker_measure(model_path: Path, batch_size: int, threads: int, warmup: int, repeats: int) -> dict[str, Any]:
    """Chạy trong tiến trình con sạch để đo ms/patch và RAM đỉnh cho 1 `(model, batch_size)`."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]

    rng = np.random.default_rng(2024)
    x = rng.random((batch_size, 1, 64, 64), dtype=np.float32)

    for _ in range(warmup):
        sess.run(out_names, {in_name: x})

    times_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        sess.run(out_names, {in_name: x})
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    rss_mb = peak_rss_mb()
    med_batch_ms = float(np.median(times_ms))
    mean_batch_ms = float(np.mean(times_ms))
    return {
        "batch_size": batch_size,
        "threads": threads,
        "repeats": repeats,
        "batch_median_ms": round(med_batch_ms, 2),
        "batch_mean_ms": round(mean_batch_ms, 2),
        "per_patch_median_ms": round(med_batch_ms / batch_size, 2),
        "per_patch_mean_ms": round(mean_batch_ms / batch_size, 2),
        "peak_ram_mb": round(rss_mb, 1),
    }


def estimate_case_seconds(per_patch_ms: float, n_slices: int, max_batch: int) -> float:
    """Ước lượng giây/ca cho quy trình `segment` (`recenter_iters=1`, `stop_after_empty=1`):
    Pass 1 (click lát z0 + lan truyền 2 chiều theo từng khối `max_batch`) + Pass 2 (định tâm lại `n_slices` lát).
    """
    half = n_slices / 2.0
    # 1 lát đầu + 2 hướng lan truyền làm tròn lên bội số max_batch để phủ ít nhất (half + 1) lát mỗi phía
    dir_blocks = int(np.ceil((half + 1.0) / max_batch))
    pass1_patches = 1 + 2 * dir_blocks * max_batch
    pass2_patches = n_slices
    total_patches = pass1_patches + pass2_patches
    return round(total_patches * per_patch_ms / 1000.0, 2)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def write_sha256sums(bundle_dir: Path) -> str:
    lines = []
    for p in sorted(bundle_dir.rglob("*"), key=lambda q: q.relative_to(bundle_dir).as_posix()):
        rel = p.relative_to(bundle_dir).as_posix()
        if p.is_file() and rel != SUMS_NAME:
            lines.append(f"{sha256_file(p)}  {rel}")
    (bundle_dir / SUMS_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sha256_file(bundle_dir / SUMS_NAME)


def run_benchmark(
    model_store: Path,
    batches: list[int],
    threads: int,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    bundle_dirs = sorted(p.parent for p in model_store.glob("*/*/bundle.yaml"))
    if not bundle_dirs:
        raise FileNotFoundError(f"Không tìm thấy bundle nào trong {model_store}")

    results = []
    for bdir in bundle_dirs:
        meta = yaml.safe_load((bdir / "bundle.yaml").read_text(encoding="utf-8"))
        bid = f"{meta['id']}@{meta['version']}"
        model_path = bdir / "model.onnx"
        nsclc_dice = ((meta.get("metrics") or {}).get("eval_ext-nsclc_last") or {}).get("dice_patient_mean")
        print(f"\n=== {bid} (NSCLC BN Dice: {nsclc_dice:.2f}%) ===" if nsclc_dice else f"\n=== {bid} ===", flush=True)
        by_batch: dict[int, dict[str, Any]] = {}
        for bs in batches:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--model-path", str(model_path),
                "--batch-size", str(bs),
                "--threads", str(threads),
                "--warmup", str(warmup),
                "--repeats", str(repeats),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            row = json.loads(proc.stdout.strip().splitlines()[-1])
            by_batch[bs] = row
            print(
                f"  bs={bs:2d}: {row['per_patch_median_ms']:6.2f} ms/patch "
                f"(batch={row['batch_median_ms']:7.1f} ms) | peak RAM={row['peak_ram_mb']:6.1f} MiB",
                flush=True,
            )

        results.append({
            "id": meta["id"],
            "version": meta["version"],
            "label": bid,
            "bundle_dir": str(bdir),
            "model_name": (meta.get("model") or {}).get("name"),
            "train_dataset": meta.get("train_dataset"),
            "nsclc_patient_dice": round(float(nsclc_dice), 2) if nsclc_dice is not None else None,
            "batches": {str(k): v for k, v in by_batch.items()},
        })

    return {
        "created": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": f"{platform.processor() or platform.machine()} ({os.cpu_count()} logical CPUs)",
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "ort_threads": threads,
        "batches_tested": batches,
        "warmup": warmup,
        "repeats": repeats,
        "slo": {"segment_40_slices_sec": SLO_SEGMENT_SEC, "backend_ram_mb": SLO_RAM_MB},
        "bundles": results,
    }


def attach_decisions(report: dict[str, Any], chosen_max_batch: int) -> None:
    report["chosen_max_batch"] = chosen_max_batch
    for b in report["bundles"]:
        row = b["batches"][str(chosen_max_batch)]
        ms = row["per_patch_median_ms"]
        s20 = estimate_case_seconds(ms, 20, chosen_max_batch)
        s40 = estimate_case_seconds(ms, 40, chosen_max_batch)
        # Ước lượng cận dưới (không tính dư khối lan truyền): (2*N + 2) patch
        s20_min = round((2 * 20 + 2) * ms / 1000.0, 2)
        s40_min = round((2 * 40 + 2) * ms / 1000.0, 2)
        b["chosen_max_batch"] = chosen_max_batch
        b["est_case_20_slices_sec"] = s20
        b["est_case_40_slices_sec"] = s40
        b["est_case_20_slices_min_sec"] = s20_min
        b["est_case_40_slices_min_sec"] = s40_min
        b["slo_40_slices_pass"] = bool(s40 <= SLO_SEGMENT_SEC and row["peak_ram_mb"] <= SLO_RAM_MB)


def render_markdown(report: dict[str, Any]) -> str:
    mb = report["chosen_max_batch"]
    lines = [
        "# Benchmark độ trễ & RAM CPU — Phase 11.4 (ONNX Runtime CPU)",
        "",
        f"- **Thời điểm đo:** `{report['created']}`",
        f"- **Phần cứng tham chiếu:** `{report['device']}` | OS: `{report['os']}` | `ORT_NUM_THREADS = {report['ort_threads']}`",
        f"- **Phương pháp:** mỗi cặp `(bundle, batch_size)` chạy trong một tiến trình con sạch (`warmup = {report['warmup']}`, `repeats = {report['repeats']}`, lấy trung vị `ms/patch` và `PeakWorkingSetSize` MiB).",
        f"- **SLO tham chiếu (SPECS §13.6):** `segment` nốt ≤ 40 lát `≤ {SLO_SEGMENT_SEC:.0f} s`, RAM backend `≤ {SLO_RAM_MB:.0f} MiB` (3 GB).",
        f"- **`MAX_BATCH` đã chốt:** **`{mb}`**",
        "",
        "## 1. Bảng ms/patch và RAM đỉnh theo cỡ lô",
        "",
        "| Bundle (`@1.0.0`) | Dice BN NSCLC (%) | bs=1 (ms / MiB) | bs=4 (ms / MiB) | bs=8 (ms / MiB) | bs=16 (ms / MiB) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for b in report["bundles"]:
        cols = []
        for bs in report["batches_tested"]:
            r = b["batches"][str(bs)]
            cols.append(f"{r['per_patch_median_ms']:.2f} / {r['peak_ram_mb']:.0f}")
        dice_s = f"{b['nsclc_patient_dice']:.2f}" if b["nsclc_patient_dice"] is not None else "—"
        lines.append(f"| `{b['id']}` | {dice_s} | " + " | ".join(cols) + " |")

    lines += [
        "",
        f"## 2. Ước lượng thời gian mỗi ca & Đối chiếu SLO tại `MAX_BATCH = {mb}`",
        "",
        "*(Quy trình `segment` với `recenter_iters=1`, `stop_after_empty=1`: pass 1 lan truyền 2 phía theo khối `MAX_BATCH` + pass 2 định tâm lại `N` lát.)*",
        "",
        f"| Bundle (`@1.0.0`) | `ms/patch` (bs={mb}) | RAM đỉnh (MiB) | Ca 20 lát (s) | Ca 40 lát (s) | Đạt SLO ≤ 15 s? |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for b in report["bundles"]:
        r = b["batches"][str(mb)]
        ok = "✅ Đạt" if b["slo_40_slices_pass"] else "❌ Vượt SLO"
        lines.append(
            f"| `{b['id']}` | {r['per_patch_median_ms']:.2f} | {r['peak_ram_mb']:.0f} | "
            f"{b['est_case_20_slices_min_sec']:.2f}–{b['est_case_20_slices_sec']:.2f} | "
            f"{b['est_case_40_slices_min_sec']:.2f}–{b['est_case_40_slices_sec']:.2f} | {ok} |"
        )
    lines.append("")
    return "\n".join(lines)


def update_bundles_and_registry(report: dict[str, Any], registry_path: Path) -> None:
    from caafseg.bundle import load_bundle

    mb = report["chosen_max_batch"]
    new_digests: dict[tuple[str, str], str] = {}
    for b in report["bundles"]:
        bdir = Path(b["bundle_dir"])
        byaml = bdir / "bundle.yaml"
        meta = yaml.safe_load(byaml.read_text(encoding="utf-8"))
        rt = meta.setdefault("runtime", {})
        rt["max_batch"] = int(mb)
        rt["latency_ms"] = {
            "device": report["device"],
            "n_threads": int(report["ort_threads"]),
            "per_patch_bs1": b["batches"]["1"]["per_patch_median_ms"],
            "per_patch_bs4": b["batches"]["4"]["per_patch_median_ms"],
            "per_patch_bs8": b["batches"]["8"]["per_patch_median_ms"],
            "per_patch_bs16": b["batches"]["16"]["per_patch_median_ms"],
        }
        rt["peak_ram_mb"] = {
            f"bs{bs}": b["batches"][str(bs)]["peak_ram_mb"] for bs in report["batches_tested"]
        }
        rt["est_case_sec"] = {
            "slices_20": b["est_case_20_slices_sec"],
            "slices_40": b["est_case_40_slices_sec"],
        }
        rt["slo_pass"] = b["slo_40_slices_pass"]
        byaml.write_text(yaml.safe_dump(meta, sort_keys=False, allow_unicode=True), encoding="utf-8")
        digest = write_sha256sums(bdir)
        # Kiểm tra lại ngay bằng caafseg.bundle.load_bundle
        loaded = load_bundle(bdir, verify=True, expected_sha256=digest)
        assert loaded.max_batch == mb
        new_digests[(b["id"], b["version"])] = digest
        print(f"Đã cập nhật {b['label']}: max_batch={mb}, sha256={digest}", flush=True)

    # Cập nhật sha256 trong app/models/registry.yaml giữ nguyên thứ tự và stage
    reg_lines = registry_path.read_text(encoding="utf-8").splitlines()
    out_lines = []
    for ln in reg_lines:
        updated = ln
        for (bid, ver), dig in new_digests.items():
            if f"id: {bid}," in ln and f'version: "{ver}"' in ln:
                import re
                updated = re.sub(r"sha256:\s*[0-9a-f]{64}", f"sha256: {dig}", ln)
                break
        out_lines.append(updated)
    registry_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"Đã đồng bộ SHA-256 trong {registry_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark CPU cho các ONNX model bundle (Phase 11.4)")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--model-path", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("--batch-size", type=int, default=1, help=argparse.SUPPRESS)
    p.add_argument("--model-store", type=Path, default=REPO_ROOT / "models")
    p.add_argument("--registry", type=Path, default=REPO_ROOT / "app" / "models" / "registry.yaml")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8, 16])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--max-batch", type=int, default=None, help="Chốt MAX_BATCH (mặc định chọn tự động theo số đo)")
    p.add_argument("--update-bundles", action="store_true", help="Ghi vào bundle.yaml.runtime + SHA256SUMS + registry.yaml")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports" / "external")
    args = p.parse_args()

    if args.worker:
        print(json.dumps(worker_measure(args.model_path, args.batch_size, args.threads, args.warmup, args.repeats)))
        return

    report = run_benchmark(args.model_store, args.batches, args.threads, args.warmup, args.repeats)
    if args.max_batch is not None:
        chosen = args.max_batch
    else:
        # Chọn cỡ lô có RAM đỉnh mọi mô hình ≤ 1536 MiB (để lại ≥ 1.5 GB cho FastAPI + CT) và tối ưu ms/patch cho mô hình PAM
        candidates = [bs for bs in args.batches if all(b["batches"][str(bs)]["peak_ram_mb"] <= 1536.0 for b in report["bundles"])]
        if not candidates:
            candidates = [min(args.batches)]
        chosen = min(candidates, key=lambda bs: np.mean([b["batches"][str(bs)]["per_patch_median_ms"] for b in report["bundles"]]))

    attach_decisions(report, chosen)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "cpu_benchmark.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md = render_markdown(report)
    (args.out_dir / "cpu_benchmark.md").write_text(md, encoding="utf-8")
    print("\n" + md)

    if args.update_bundles:
        update_bundles_and_registry(report, args.registry)


if __name__ == "__main__":
    main()
