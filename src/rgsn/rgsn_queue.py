"""Hàng đợi `RGSN_RUN_QUEUE` và bảng tổng hợp của notebook 16 (SPECS §20.6) — không import torch ở cấp module.

Mỗi job là dict có `config`; khóa vắng mặt kế thừa cell tham số (`job_settings`). Trạng thái huấn luyện suy từ thư mục run:
`fresh` (chưa có `last.pt`), `resume` (`last.pt` chưa đủ epoch), `skip_done` (đủ epoch). Bước chấm và bước xuất bundle bị bỏ
qua khi kết quả đã có và mới hơn checkpoint, nên ngắt phiên chỉ cần Run all lại.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from src.export_bundle import config_stem
from src.rgsn.eval_25d import eval_dir_name, supported_modes
from src.rgsn.export_bundle_v2 import default_bundle_id
from src.utils import RESOLVED_CONFIG_NAME, load_config

JOB_KEYS = ("config", "dataset", "seed", "version", "epochs", "batch_size", "lr", "amp", "extra_set", "run_name",
            "eval_splits", "eval_modes", "export", "bundle_id")
LABELS = {"a1_fast_25d": "A1", "a2_scale_norm": "A2", "a3_gauss_prior": "A3", "a3_se_only": "A3-SE",
          "a4_spatial_gate": "A4", "a5_soft_rater": "A5"}


def job_settings(job: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    """Gộp job với mặc định; khóa lạ hoặc thiếu `config` → `KeyError`."""
    bad = sorted(set(job) - set(JOB_KEYS))
    if bad:
        raise KeyError(f"RGSN_RUN_QUEUE: khóa không hỗ trợ {bad} (cho phép {list(JOB_KEYS)})")
    if not job.get("config"):
        raise KeyError("RGSN_RUN_QUEUE: mỗi job cần 'config'")
    out = {**{k: defaults.get(k) for k in JOB_KEYS}, **job}
    out["extra_set"] = list(out["extra_set"] or [])
    out["eval_splits"] = list(out["eval_splits"] or [])
    return out


# ---------------------------------------------------------------------------
# Trạng thái
# ---------------------------------------------------------------------------
def _log_rows(run_dir: Path) -> list[dict[str, str]]:
    p = run_dir / "train_log.csv"
    if not p.is_file():
        return []
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _num(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def saved_epoch(run_dir: str | Path) -> int | None:
    """Số epoch đã lưu trong `last.pt` (đếm từ 1); None khi chưa có. Không đọc được bằng torch → dòng cuối của log."""
    run_dir = Path(run_dir)
    last = run_dir / "last.pt"
    if not last.is_file():
        return None
    try:
        import torch

        return int(torch.load(str(last), map_location="cpu", weights_only=False)["epoch"])
    except Exception:  # noqa: BLE001 — thiếu torch hoặc checkpoint hỏng
        return max((int(e) for e in (_num(r.get("epoch")) for r in _log_rows(run_dir)) if math.isfinite(e)), default=0)


def train_state(saved: int | None, epochs: int) -> str:
    return "fresh" if saved is None else "resume" if saved < int(epochs) else "skip_done"


def _newer(path: Path, ref: Path) -> bool:
    return path.is_file() and (not ref.is_file() or path.stat().st_mtime >= ref.stat().st_mtime)


def eval_is_fresh(run_dir: str | Path, split: str, ckpt: str, modes=None) -> bool:
    """Mọi chế độ mà cấu hình hỗ trợ đã có `results.json` mới hơn checkpoint."""
    run_dir = Path(run_dir)
    ok = supported_modes(load_config(run_dir / RESOLVED_CONFIG_NAME))
    want = [m for m in modes or ok if m in ok]
    return all(_newer(run_dir / eval_dir_name(split, m, ckpt) / "results.json", run_dir / f"{ckpt}.pt") for m in want)


def bundle_dir(model_out_dir: str | Path, run_dir: str | Path, version: str, bundle_id: str | None = None) -> Path:
    run_dir = Path(run_dir)
    bid = bundle_id or default_bundle_id(load_config(run_dir / RESOLVED_CONFIG_NAME), run_dir)
    return Path(model_out_dir) / bid / version


def bundle_is_fresh(model_out_dir, run_dir, version: str, ckpt: str, bundle_id: str | None = None) -> bool:
    return _newer(bundle_dir(model_out_dir, run_dir, version, bundle_id) / "SHA256SUMS", Path(run_dir) / f"{ckpt}.pt")


# ---------------------------------------------------------------------------
# Bảng tổng hợp
# ---------------------------------------------------------------------------
def _json(p: Path) -> dict[str, Any]:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def runs_summary(out_dir: str | Path, model_out_dir: str | Path, ckpt: str = "best",
                 datasets=("luna16", "lidc")) -> list[dict[str, Any]]:
    """Một dòng mỗi run, sắp theo mã A1..A5 rồi seed. Dice là Dice khung gốc trung bình theo nốt (%)."""
    rows = []
    for ds in datasets:
        for run in sorted(p for p in (Path(out_dir) / ds).glob("*") if (p / RESOLVED_CONFIG_NAME).is_file()):
            cfg, log = load_config(run / RESOLVED_CONFIG_NAME), _log_rows(run)
            row: dict[str, Any] = {"dataset": ds, "code": LABELS.get(config_stem(run), "—"), "run": run.name,
                                   "seed": int(cfg["seed"]), "epochs": len(log),
                                   "n_params_M": _num((_json(run / "env.json").get("params") or {}).get("total")) / 1e6,
                                   "best_val_dice": max((v for v in (100 * _num(r.get("val_dice")) for r in log)
                                                         if math.isfinite(v)), default=math.nan)}
            for split in ("val", "test"):
                for mode in ("guided", "click"):
                    res = _json(run / eval_dir_name(split, mode, ckpt) / "results.json")
                    row[f"{split}_{mode}"] = _num((res.get("native") or {}).get("dice_nodule_mean"))
            root = bundle_dir(model_out_dir, run, "x").parent
            row["bundle"] = ", ".join(sorted(p.name for p in root.glob("*") if (p / "SHA256SUMS").is_file()))
            rows.append(row)
    return sorted(rows, key=lambda r: (r["dataset"] != "luna16", r["code"], r["seed"], r["run"]))


def format_summary(rows: list[dict[str, Any]]) -> str:
    def f(v: float) -> str:
        return f"{v:.2f}" if math.isfinite(v) else "—"

    head = ["Tập", "Mã", "Run", "Epoch", "Tham số (M)", "Dice val lúc huấn luyện (lưới 64×64)", "val có r̂", "val click tay",
            "test có r̂", "test click tay", "Bundle"]
    lines = ["Dice khung gốc, trung bình theo nốt (%). Chọn mô hình chỉ theo hai cột `val`.", "", "| " + " | ".join(head) + " |",
             "|---" * len(head) + "|"]
    for r in rows:
        cells = [r["dataset"], r["code"], f"`{r['run']}`", str(r["epochs"]), f(r["n_params_M"]), f(r["best_val_dice"]),
                 *(f(r[k]) for k in ("val_guided", "val_click", "test_guided", "test_click")), r["bundle"] or "—"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
