"""Hàng đợi huấn luyện Detector `DET_RUN_QUEUE` của notebook 14 (Phase 19, SPECS §19.1, Phụ lục B 6) — không `torch` ở
cấp module.

Mỗi job là dict `{"config": "configs/detect/...", "dataset": "luna16", "version": "2.0.0", ...}`; khóa vắng mặt kế thừa
biến của cell tham số (`job_settings`). Với từng job notebook:
1. dựng tham số `train_det` (KHÔNG `--resume`), suy ra thư mục run tất định bằng `train_det.resolve_config`;
2. `train_state(run_dir, epochs)`: `fresh` (chưa có `last.pt` → chạy không `--resume`), `resume` (`last.pt` có
   `saved_epoch < epochs` → thêm `--resume`), `skip_done` (`saved_epoch ≥ epochs` → in `[skip train]`, sang đánh giá);
3. `eval_det` cho từng tập trong `eval_datasets` trừ tập đã có đủ `results.json` mới hơn checkpoint (`eval_is_fresh`);
4. `export_det_bundle` nếu `export` và bundle chưa có `SHA256SUMS` mới hơn checkpoint (`bundle_is_fresh`).
`runs_summary` gom mọi run trong `OUT_DIR` thành bảng so sánh D0..D5 (luna16 / lidc).

`saved_epoch` đọc `epoch` của `last.pt` (0-based → số epoch đã xong = `epoch + 1`; `torch` import lười), nếu không đọc
được thì lấy dòng cuối hợp lệ của `train_log.csv` (dòng log ghi ngay trước `last.pt` nên có thể hơn 1 epoch khi phiên
chết giữa hai lần ghi — chỉ là dự phòng).
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from src.detect.eval_det import SPLITS_EVAL
from src.detect.export_det_bundle import default_bundle_id

STATES = ("fresh", "resume", "skip_done")
# Nhãn chuỗi tối ưu theo tên config (SPECS §19.1)
D_LABELS = {"scpm_baseline": "D0", "scpm_se_coord_refocal": "D1", "scpm_full_sioupp": "D2", "scpm_full_aug3d_cos": "D3",
            "scpm_official": "D4", "cpm_official": "D5"}           # Phase 19B, SPECS §19B
JOB_KEYS = ("config", "dataset", "version", "epochs", "run_name", "extra_set", "eval_datasets", "export", "bundle_id",
            "eval_ckpt", "export_ckpt", "batch_size", "grad_accum", "lr", "amp", "seed")


def job_settings(job: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    """Gộp job với mặc định của cell tham số; `eval_datasets` mặc định `[dataset, "nsclc"]`. Khóa lạ → `KeyError`."""
    bad = sorted(set(job) - set(JOB_KEYS))
    if bad:
        raise KeyError(f"DET_RUN_QUEUE: khóa không hỗ trợ {bad} (cho phép {list(JOB_KEYS)})")
    if not job.get("config"):
        raise KeyError("DET_RUN_QUEUE: mỗi job cần 'config'")
    out = {k: defaults.get(k) for k in JOB_KEYS}
    out.update({k: v for k, v in job.items()})
    ds = str(out.get("dataset") or "luna16")
    out["dataset"] = ds
    if out.get("eval_datasets") is None:
        out["eval_datasets"] = [ds, "nsclc"]
    out["extra_set"] = list(out.get("extra_set") or [])
    out["eval_ckpt"] = out.get("eval_ckpt") or "best"
    out["export_ckpt"] = out.get("export_ckpt") or out["eval_ckpt"]
    out["export"] = bool(out.get("export"))
    return out


def train_args(job: dict[str, Any], data_dir: str, splits: str, out_dir: str) -> list[str]:
    """Tham số `python -m src.detect.train_det` cho một job (chưa có `--resume`; `dataset ≠ luna16` → `--set`)."""
    a = ["--config", job["config"], "--data-dir", data_dir, "--splits", splits, "--out-dir", out_dir]
    if job["dataset"] != "luna16":                       # config ghi dataset: luna16; khóa này không vào băm tên run
        a += ["--set", f"dataset={job['dataset']}"]
    for kv in job["extra_set"]:
        a += ["--set", kv]
    for flag, key in (("--run-name", "run_name"), ("--epochs", "epochs"), ("--batch-size", "batch_size"),
                      ("--grad-accum", "grad_accum"), ("--lr", "lr"), ("--seed", "seed")):
        if job.get(key) is not None:
            a += [flag, job[key]]
    if job.get("amp") is not None:
        a.append("--amp" if job["amp"] else "--no-amp")
    return [str(x) for x in a]


def last_log_epoch(log_csv: str | Path) -> int | None:
    """Epoch (1-based) lớn nhất của các dòng hợp lệ trong `train_log.csv` (None nếu không có)."""
    p = Path(log_csv)
    if not p.is_file():
        return None
    best = None
    with open(p, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                ep, loss = int(float(row["epoch"])), float(row.get("train_loss") or "nan")
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(loss):
                best = ep if best is None else max(best, ep)
    return best


def checkpoint_epoch(path: str | Path) -> int | None:
    """Số epoch đã xong ghi trong `last.pt` (`epoch + 1`); None nếu không có torch / không đọc được."""
    try:
        import torch
    except ImportError:
        return None
    try:
        st = torch.load(str(path), map_location="cpu", weights_only=False)
        return int(st["epoch"]) + 1
    except Exception:  # noqa: BLE001 — checkpoint hỏng / khác định dạng → dùng train_log.csv
        return None


def saved_epoch(run_dir: str | Path) -> int | None:
    """Số epoch đã huấn luyện xong của run (None = chưa có `last.pt`)."""
    run_dir = Path(run_dir)
    if not (run_dir / "last.pt").is_file():
        return None
    ep = checkpoint_epoch(run_dir / "last.pt")
    if ep is None:
        ep = last_log_epoch(run_dir / "train_log.csv")
    return 0 if ep is None else int(ep)


def train_state(run_dir: str | Path, target_epochs: int, saved: int | None = None,
                has_last: bool | None = None) -> str:
    """`fresh` (chưa có `last.pt`) | `resume` (`saved < target`) | `skip_done` (`saved ≥ target`)."""
    run_dir = Path(run_dir)
    if has_last is None:
        has_last = (run_dir / "last.pt").is_file()
    if not has_last:
        return "fresh"
    if saved is None:
        saved = saved_epoch(run_dir) or 0
    return "skip_done" if int(saved) >= int(target_epochs) else "resume"


def _newer(path: Path, than: Path) -> bool:
    return path.is_file() and than.is_file() and path.stat().st_mtime >= than.stat().st_mtime


def eval_dirs(run_dir: str | Path, dataset: str, ckpt: str = "best", out_dir: str | Path | None = None) -> list[Path]:
    root = Path(out_dir) if out_dir else Path(run_dir)
    return [root / f"eval_det_{dataset}_{sp}_{ckpt}" for sp in SPLITS_EVAL[dataset]]


def eval_is_fresh(run_dir: str | Path, dataset: str, ckpt: str = "best", out_dir: str | Path | None = None) -> bool:
    """Mọi split của tập (`luna16`/`lidc`: val + test, `nsclc`: test) đã có `results.json` mới hơn `<ckpt>.pt`."""
    ck = Path(run_dir) / f"{ckpt}.pt"
    return all(_newer(d / "results.json", ck) for d in eval_dirs(run_dir, dataset, ckpt, out_dir))


def bundle_dir(model_out_dir: str | Path, run_dir: str | Path, version: str, bundle_id: str | None = None) -> Path:
    """`MODEL_OUT_DIR/<bundle_id>/<version>` (`bundle_id` mặc định `caafdet-<dataset>-<config_stem>` như export)."""
    run_dir = Path(run_dir)
    if bundle_id is None:
        bundle_id = default_bundle_id(run_dir.parent.name, run_config_stem(run_dir))
    return Path(model_out_dir) / bundle_id / str(version)


def bundle_is_fresh(model_out_dir: str | Path, run_dir: str | Path, version: str, ckpt: str = "best",
                    bundle_id: str | None = None) -> bool:
    """Bundle đã có `SHA256SUMS` mới hơn `<ckpt>.pt` của run → bỏ qua export."""
    return _newer(bundle_dir(model_out_dir, run_dir, version, bundle_id) / "SHA256SUMS", Path(run_dir) / f"{ckpt}.pt")


def run_config_stem(run_dir: str | Path) -> str:
    """Tên config của run (theo `overrides.json`, nếu thiếu thì phần trước `_s<seed>` của tên thư mục)."""
    run_dir = Path(run_dir)
    ov = run_dir / "overrides.json"
    if ov.is_file():
        try:
            return Path(json.loads(ov.read_text(encoding="utf-8"))["config"]).stem
        except (KeyError, ValueError):
            pass
    name = run_dir.name.split("__", 1)[0]
    return name.rsplit("_s", 1)[0] if "_s" in name else name


def _read_json(p: Path) -> dict[str, Any] | None:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _metrics(run_dir: Path, ds: str, split: str, ckpt: str) -> dict[str, Any] | None:
    js = _read_json(run_dir / f"eval_det_{ds}_{split}_{ckpt}" / "results.json")
    return (js or {}).get("metrics")


def runs_summary(out_dir: str | Path, model_out_dir: str | Path | None = None, ckpt: str = "best",
                 datasets: tuple[str, ...] = ("luna16", "lidc")) -> list[dict[str, Any]]:
    """Một dòng/run trong `OUT_DIR/<ds>/*` (bỏ `__overfit` và run chưa có `train_log.csv`): nhãn D0..D3, epoch,
    số tham số, `val CPM` (best trong log), `test CPM [KTC 95%]`, `NSCLC CPM`, `R@1`, `R@5`, `Center Error`, bundle."""
    rows = []
    for ds in datasets:
        root = Path(out_dir) / ds
        if not root.is_dir():
            continue
        for run in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.endswith("__overfit")):
            if not (run / "train_log.csv").is_file():
                continue
            stem = run_config_stem(run)
            env = _read_json(run / "env.json") or {}
            val_cpm = None
            with open(run / "train_log.csv", newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    try:
                        v = float(r.get("val_cpm") or "nan")
                    except ValueError:
                        continue
                    if math.isfinite(v):
                        val_cpm = v if val_cpm is None else max(val_cpm, v)
            test = _metrics(run, ds, "test", ckpt) or {}
            nsclc = _metrics(run, "nsclc", "test", ckpt) or {}
            ci = test.get("cpm_ci95") or {}
            bundles = []
            if model_out_dir is not None:
                broot = Path(model_out_dir) / default_bundle_id(ds, stem)
                ck = run / f"{ckpt}.pt"
                for v in sorted(p for p in broot.glob("*") if (p / "SHA256SUMS").is_file()) if broot.is_dir() else []:
                    bundles.append(f"{v.name}" + ("" if not ck.is_file() or _newer(v / "SHA256SUMS", ck) else " (cũ)"))
            rows.append({
                "dataset": ds, "D": D_LABELS.get(stem, "—"), "run": run.name, "config": stem,
                "epochs": last_log_epoch(run / "train_log.csv"), "n_params_M": (env["n_params"] / 1e6 if env.get("n_params")
                                                                                else None),
                "val_cpm": val_cpm, "test_cpm": test.get("cpm"), "test_cpm_ci95": [ci.get("low"), ci.get("high")],
                "nsclc_cpm": nsclc.get("cpm"), "recall@1": test.get("recall@1"), "recall@5": test.get("recall@5"),
                "center_error_mm": (test.get("center_error_mm") or {}).get("mean"),
                "bundle": ", ".join(bundles) if bundles else ("—" if model_out_dir is not None else None),
            })
    return rows


def format_summary(rows: list[dict[str, Any]]) -> str:
    """Bảng Markdown của `runs_summary` (CPM, Recall theo %)."""
    def pct(v):
        return "—" if v is None else f"{100 * float(v):.1f}"

    head = ("| Tập | D | Run | Epoch | Tham số (M) | val CPM | test CPM [KTC 95%] | NSCLC CPM | R@1 | R@5 | "
            "Center err (mm) | Bundle ONNX |")
    def num(v):
        return "—" if v is None else f"{float(v):.2f}"

    lines = [head, "|---" * 12 + "|"]
    for r in rows:
        lo, hi = r["test_cpm_ci95"]
        ci = f" [{pct(lo)}, {pct(hi)}]" if lo is not None and hi is not None else ""
        lines.append(f"| {r['dataset']} | {r['D']} | `{r['run']}` | {r['epochs'] or '—'} | {num(r['n_params_M'])} | "
                     f"{pct(r['val_cpm'])} | {pct(r['test_cpm'])}{ci} | {pct(r['nsclc_cpm'])} | {pct(r['recall@1'])} | "
                     f"{pct(r['recall@5'])} | {num(r['center_error_mm'])} | {r['bundle'] or '—'} |")
    return "\n".join(lines)
