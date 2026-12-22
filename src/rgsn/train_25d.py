"""Huấn luyện `RGSN-CAAFNet-2.5D` (bậc thang `A1..A5`) — SPECS §20.3–20.6.

    python -m src.rgsn.train_25d --config configs/rgsn/a3_gauss_prior.yaml --dataset luna16 \
        --data-dir /content/processed_25d --out-dir "$DRIVE_ROOT/experiments/rgsn" [--resume] [--seed 7]

Dùng lại vòng `validate`, bộ lập lịch, checkpoint và định dạng log của `src.train` (đóng băng, chỉ import). Khác `src.train`:

- dữ liệu là `Nodule25DDataset` (nhiễu `(c̃, r̃)`, `D4`), mô hình là `build_rgsn_model`, loss là `RGSNLoss`;
- `val` tất định theo từng mẫu (`eval.noise_seed`, nhánh `mixed`), không đổi theo epoch hay seed huấn luyện; `val_loss` luôn
  tính với mặt nạ đồng thuận nhị phân nên so sánh được giữa A3 và A5;
- `train_log.csv` nối thêm `LOG_EXTRA`: tỷ lệ mẫu có dẫn hướng và thống kê cổng `A4` (`mean`, `std_xy` mỗi tầng).

Thư mục run `<out-dir>/<dataset>/<run_name>/`: `config_resolved.yaml`, `overrides.json`, `commit.txt`, `env.json`,
`env_history.jsonl`, `train_log.csv`, `train.log`, `last.pt` (mỗi epoch, atomic), `best.pt` (khi `val_dice` tăng).
torch chỉ import trong hàm, nên `build_parser` dùng được ở máy không có torch.
"""
from __future__ import annotations

import argparse
import csv
import logging
import math
import time
from collections import deque
from pathlib import Path
from typing import Any

from src.utils import (
    OVERRIDES_NAME,
    RESOLVED_CONFIG_NAME,
    _nonneg_int,
    _positive_float,
    _positive_int,
    add_common_args,
    format_eta,
    get_logger,
    load_checkpoint,
    load_config,
    prepare_run_config,
    progress_iter,
    save_checkpoint,
    save_json,
    save_yaml,
    seed_everything,
)

GATE_COLUMNS = ["gate2_mean", "gate2_std_xy", "gate3_mean", "gate3_std_xy"]
LOG_EXTRA = ["train_guided_frac", *GATE_COLUMNS]
RESUME_MUTABLE_KEYS = frozenset({"train.epochs", "train.progress_bar", "data.num_workers"})
OVERFIT_PASS = 0.95


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Huấn luyện RGSN-CAAFNet-2.5D (SPECS §20.3–20.6)")
    add_common_args(p)
    p.add_argument("--resume", action="store_true", help="Tiếp tục từ last.pt của run cùng tên")
    p.add_argument("--run-name", default=None, help="Ghi đè tên run tự sinh")
    p.add_argument("--max-batches", type=_positive_int, default=None, help="Giới hạn số batch mỗi epoch (chạy thử)")
    p.add_argument("--overfit-steps", type=_positive_int, default=None,
                   help="Lặp N bước trên đúng 1 batch train, đạt khi Dice > 95%% (không tạo run_dir)")
    p.add_argument("--epochs", type=_positive_int, default=None, help="train.epochs")
    p.add_argument("--batch-size", dest="batch_size", type=_positive_int, default=None, help="train.batch_size")
    p.add_argument("--lr", type=_positive_float, default=None, help="train.optimizer.lr")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None, help="train.amp")
    p.add_argument("--seed", type=_nonneg_int, default=None, help="seed")
    p.set_defaults(data_dir="data/processed_25d", out_dir="experiments/rgsn")
    return p


# ---------------------------------------------------------------------------
# Log
# ---------------------------------------------------------------------------
def log_columns() -> list[str]:
    from src.train import LOG_COLUMNS

    return [*LOG_COLUMNS, *LOG_EXTRA]


def write_log(path: Path, rows: list[dict[str, Any]], append: bool = False) -> None:
    """Ghi thêm một epoch, hoặc ghi lại cả tệp (atomic) khi `append = False`."""
    cols = log_columns()
    new = not append or not path.exists() or path.stat().st_size == 0
    target = path if append else path.with_name(path.name + ".tmp")
    with open(target, "a" if append else "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerows({k: r.get(k, "") for k in cols} for r in rows)
    if not append:
        target.replace(path)


def truncate_log(path: Path, max_epoch: int) -> int:
    """Bỏ các dòng `epoch > max_epoch` (phiên trước chết sau khi ghi log, trước khi ghi `last.pt`)."""
    if not path.exists():
        return 0
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    keep = [r for r in rows if r.get("epoch") not in (None, "") and int(float(r["epoch"])) <= max_epoch]
    write_log(path, keep)
    return len(rows) - len(keep)


# ---------------------------------------------------------------------------
# Một epoch
# ---------------------------------------------------------------------------
def _to_device(batch: dict, device) -> dict:
    return {k: batch[k].to(device, non_blocking=True) for k in ("image", "mask", "target", "dist")}


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, amp: bool, grad_clip, max_batches, desc: str,
                    progress: bool, boundary_scale: float):
    """Trả `WeightedMean` gồm thành phần loss, `w1/w2`, tỷ lệ dẫn hướng và thống kê cổng."""
    import torch

    from src.models.rgsn_caaf import gate_stats
    from src.train import WeightedMean, _n_batches

    model.train()
    acc = WeightedMean()
    bar = progress_iter(loader, total=_n_batches(loader, max_batches), desc=desc, unit="batch", enabled=progress,
                        leave=False, mininterval=2.0)
    for i, raw in enumerate(bar):
        if max_batches is not None and i >= max_batches:
            break
        batch = _to_device(raw, device)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            out = model(batch["image"])
        total, parts = criterion(out, batch, boundary_scale=boundary_scale)
        scaler.scale(total).backward()
        if grad_clip is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        w = [None, None] if out["w"] is None else out["w"].detach().float().mean(dim=0).tolist()
        acc.add(int(batch["image"].shape[0]), **{k: parts[k] for k in (
            "total", "dice", "boundary", "bce", "boundary_term", "bce_term", "d_pg", "d_gp", "empty_pred_frac")},
            w1=w[0], w2=w[1], guided=float(raw["guided"].float().mean()), **gate_stats(out))
    return acc


# ---------------------------------------------------------------------------
# Học thuộc 1 batch
# ---------------------------------------------------------------------------
def overfit(cfg: dict, loader, device, steps: int, logger, peak_lr: float | None = None) -> float:
    """Học thuộc một batch train với lịch `overfit_lr_at` của `src.train`; trả Dice trung bình của batch sau bước cuối."""
    import torch

    from src.metrics import compute_patch_metrics
    from src.models.rgsn_caaf import build_rgsn_model
    from src.rgsn.losses_25d import RGSNLoss
    from src.train import OVERFIT_FLOOR_LR, OVERFIT_GRAD_CLIP, OVERFIT_PEAK_LR, OVERFIT_WARMUP_FRAC, overfit_lr_at

    batch = _to_device(next(iter(loader)), device)
    model, criterion = build_rgsn_model(cfg).to(device), RGSNLoss(cfg).to(device)
    peak = peak_lr or max(float(cfg["train"]["optimizer"]["lr"]), OVERFIT_PEAK_LR)
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=0.0,
                                  betas=tuple(cfg["train"]["optimizer"]["betas"]))
    warm, thr = max(1, int(OVERFIT_WARMUP_FRAC * steps)), float(cfg["eval"]["threshold"])

    def dice_now(out) -> float:
        return float(compute_patch_metrics(out["prob"].detach(), batch["mask"], thr)["dice"].mean())

    dice = float("nan")
    for step in range(1, steps + 1):
        model.train()
        for pg in optimizer.param_groups:
            pg["lr"] = overfit_lr_at(step, steps, peak, OVERFIT_FLOOR_LR)
        out = model(batch["image"])
        total, parts = criterion(out, batch, boundary_scale=0.2 + 0.8 * min(1.0, step / warm))
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), OVERFIT_GRAD_CLIP)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step == steps:                                    # đo trọng số sau bước cập nhật cuối
            with torch.no_grad():
                out = model(batch["image"])
        if step == 1 or step % 25 == 0 or step == steps:
            dice = dice_now(out)
            logger.info("overfit bước %4d | loss %.4f | Dice(batch) %.2f%%", step, parts["total"], 100 * dice)
    logger.log(logging.INFO if dice > OVERFIT_PASS else logging.ERROR, "overfit kết thúc: Dice(batch) = %.2f%% → %s ngưỡng %.0f%%",
               100 * dice, "ĐẠT" if dice > OVERFIT_PASS else "CHƯA ĐẠT", 100 * OVERFIT_PASS)
    return dice


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _, cfg, run_name, overrides = prepare_run_config(args)

    import torch

    from src.models import count_parameters
    from src.models.rgsn_caaf import build_rgsn_model
    from src.rgsn.dataset_25d import Nodule25DDataset, make_loader, make_train_loaders, split_path
    from src.rgsn.losses_25d import RGSNLoss
    from src.train import (ETA_WINDOW, _append_jsonl, build_scheduler, ckpt_tmp_dir, config_diff, env_info,
                           epoch_log_lines, make_scaler, rng_state, scheduler_step, set_rng_state, validate)

    seed_everything(int(cfg["seed"]), bool(cfg["train"]["deterministic"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.overfit_steps:
        ds = Nodule25DDataset(split_path(args.data_dir, cfg["dataset"], "train"), cfg, train=True)
        ds.set_epoch(1)
        return 0 if overfit(cfg, make_loader(ds, cfg), device, args.overfit_steps, get_logger("train_25d.overfit"),
                            args.lr) > OVERFIT_PASS else 1

    run_dir = Path(args.out_dir) / cfg["dataset"] / run_name
    last_path, best_path, log_csv = run_dir / "last.pt", run_dir / "best.pt", run_dir / "train_log.csv"
    if last_path.exists() and not args.resume:
        raise SystemExit(f"{run_dir} đã có last.pt — thêm --resume để tiếp tục, hoặc đổi --run-name")
    loaders = make_train_loaders(cfg, args.data_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger(f"train_25d.{run_name}", run_dir / "train.log")
    tr, va = loaders["train"].dataset, loaders["val"].dataset
    if not tr.attrs.get("complete", True):
        logger.warning("%s chưa đủ split (đóng gói bằng --allow-partial) — kết quả chỉ để chạy thử", tr.h5_path)

    model, criterion = build_rgsn_model(cfg).to(device), RGSNLoss(cfg).to(device)
    opt_cfg = cfg["train"]["optimizer"]
    if opt_cfg["name"] != "adamw":
        raise SystemExit("Chỉ hỗ trợ optimizer adamw")
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(opt_cfg["lr"]), weight_decay=float(opt_cfg["weight_decay"]),
                                  betas=tuple(opt_cfg["betas"]))
    amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    scaler, epochs = make_scaler(amp), int(cfg["train"]["epochs"])
    scheduler = build_scheduler(optimizer, cfg["train"]["scheduler"], epochs)
    best_val, start_epoch = float("-inf"), 1
    env = {**env_info(device), "data": {"train": tr.attrs, "val": va.attrs}}

    if args.resume and last_path.exists():
        saved = load_config(run_dir / RESOLVED_CONFIG_NAME)
        diff = config_diff(saved, cfg)
        blocked = [k for k in diff if k not in RESUME_MUTABLE_KEYS]
        if blocked:
            raise SystemExit(f"--resume: config hiện tại khác {RESOLVED_CONFIG_NAME} ở các khóa {blocked}")
        if diff:
            save_yaml(cfg, run_dir / RESOLVED_CONFIG_NAME)
        ckpt = load_checkpoint(last_path, map_location="cpu")
        for obj, key in ((model, "model"), (optimizer, "optimizer"), (scheduler, "scheduler"), (scaler, "scaler")):
            obj.load_state_dict(ckpt[key])
        best_val, start_epoch = float(ckpt["best_val_dice"]), int(ckpt["epoch"]) + 1
        set_rng_state(ckpt["rng"], loaders["train"])
        removed = truncate_log(log_csv, int(ckpt["epoch"]))
        _append_jsonl(run_dir / "env_history.jsonl", {**env, "event": "resume", "from_epoch": start_epoch,
                                                       "log_rows_removed": removed, "config_changed": diff})
        logger.info("resume từ epoch %d (đã bỏ %d dòng log thừa)", start_epoch, removed)
        if start_epoch > epochs:
            logger.info("run đã xong đủ %d epoch", epochs)
            return 0
    else:
        save_yaml(cfg, run_dir / RESOLVED_CONFIG_NAME)
        save_json(overrides, run_dir / OVERRIDES_NAME)
        (run_dir / "commit.txt").write_text(env["git_commit"] + "\n", encoding="utf-8")
        save_json({**env, "params": count_parameters(model)}, run_dir / "env.json")
        _append_jsonl(run_dir / "env_history.jsonl", {**env, "event": "start", "from_epoch": 1})
        log_csv.unlink(missing_ok=True)

    logger.info("run %s | mid_attn %s | in_channels %d | scale_norm %s | prior %s | soft_target %s | %d tham số | %s | "
                "train %d / val %d lát", run_name, model.mid_attn, model.in_channels, tr.scale_norm, tr.prior, tr.soft,
                count_parameters(model)["total"], device, len(tr), len(va))
    thr, grad_clip = float(cfg["eval"]["threshold"]), cfg["train"]["grad_clip"]
    progress = bool(cfg["train"]["progress_bar"])
    secs: deque[float] = deque(maxlen=ETA_WINDOW)

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        tr.set_epoch(epoch)
        lr, b_scale = optimizer.param_groups[0]["lr"], criterion.warmup_scale(epoch)
        acc = train_one_epoch(model, loaders["train"], criterion, optimizer, scaler, device, amp, grad_clip,
                              args.max_batches, f"Ep {epoch}/{epochs} [train]", progress, b_scale)
        vm = validate(model, loaders["val"], criterion, device, amp, thr, args.max_batches,
                      desc=f"Ep {epoch}/{epochs} [val]", progress=progress)
        scheduler_step(scheduler, vm["val_loss"])
        row = {"epoch": epoch, "lr": lr, "train_loss": acc.mean("total"), "train_dice_loss": acc.mean("dice"),
               "train_boundary_loss": acc.mean("boundary"), "train_mean_w1": acc.mean("w1"),
               "train_mean_w2": acc.mean("w2"), "d_pg": acc.mean("d_pg"), "d_gp": acc.mean("d_gp"),
               "empty_pred_frac": acc.mean("empty_pred_frac"), "seconds": round(time.time() - t0, 2),
               "train_bce_loss": acc.mean("bce"), "train_boundary_scale": b_scale,
               "train_boundary_term": acc.mean("boundary_term"), "train_bce_term": acc.mean("bce_term"), **vm,
               "train_guided_frac": acc.mean("guided"),
               **{k: acc.mean(k) for k in GATE_COLUMNS if model.mid_attn == "spatial_gate"}}
        improved = math.isfinite(vm["val_dice"]) and vm["val_dice"] > best_val
        best_val = vm["val_dice"] if improved else best_val
        write_log(log_csv, [row], append=True)
        weights = {"epoch": epoch, "model": model.state_dict(), "best_val_dice": best_val, "cfg": cfg}
        save_checkpoint(last_path, {**weights, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                                    "scaler": scaler.state_dict(), "rng": rng_state(loaders["train"])}, tmp_dir=ckpt_tmp_dir())
        if improved:
            save_checkpoint(best_path, weights, tmp_dir=ckpt_tmp_dir())
        secs.append(time.time() - t0)
        lines = epoch_log_lines(row, epochs, criterion.lam, criterion.bce_weight, improved,
                                format_eta((epochs - epoch) * sum(secs) / len(secs)))
        if model.mid_attn == "spatial_gate":
            lines.append("          cổng  " + " | ".join(f"{k} {row[k]:.4f}" for k in GATE_COLUMNS))
        for line in lines:
            logger.info(line)
    logger.info("xong: best val Dice %.2f%% → %s", 100 * best_val, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
