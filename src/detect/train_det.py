"""Huấn luyện Detector 3D `SCPM-Net` — SPECS §15.3, OPEN_ISSUES `Z1`, `Z5`, `Z6`.

    uv run python -m src.detect.train_det --config configs/detect/scpm_baseline.yaml \
        --data-dir data/detect_3d/luna16 --splits data/splits/detect_luna16.json --out-dir experiments/detect \
        [--set k=v ...] [--resume] [--run-name NAME] [--epochs N] [--batch-size B] [--grad-accum A] [--lr LR] \
        [--amp | --no-amp] [--seed S] [--max-batches N] [--overfit-steps N]

Thư mục run `<out-dir>/<dataset>/<run_name>/` (`run_name = {config_stem}_s{seed}[__token…]`, tất định):
`config_resolved.yaml`, `overrides.json`, `commit.txt`, `env.json`, `train.log`, `train_log.csv`, `last.pt` (trạng thái
đầy đủ, ghi atomic mỗi epoch), `best.pt` (trọng số khi `val_cpm` tăng — chấm FROC/CPM trên `val` mỗi `train.val_every`
epoch và ở epoch cuối, cùng hàm `froc.infer_volume` với `eval_det`, `batch = 8` cửa sổ trên CUDA).
Đặt biến môi trường `DET_NPY_CACHE` (thư mục đĩa local, notebook 14 dùng `/content/det_npy_cache`) → giải nén `.npz` của
split `train` + `val` 1 lần thành `.npy` và đọc patch bằng mmap (`coords_3d.ensure_npy_cache`; đĩa trống không đủ → cảnh
báo và đọc `.npz` như cũ). Không đổi kết quả: patch / nhãn trùng từng bit với đường `.npz`.

- AMP (`train.amp`, fp16 + `GradScaler`; loss luôn fp32), `grad_accum` (`effective_bs = batch_size × grad_accum`),
  `grad_clip_norm`, lịch lr `paper_step` (khởi động `warmup_lr` → `lr`, ×`gamma` tại `milestones`) | `cosine` | `constant`.
- `--resume`: nạp `last.pt` và tiếp tục; chỉ `train.epochs` / `train.progress_bar` / `train.val_every` được khác config
  đã lưu.
- `--max-batches N`: smoke test (N batch/epoch, chấm val trên N scan).
- `--overfit-steps N`: học thuộc 1 batch dương cố định (AdamW, `weight_decay = 0`, khởi động + cosine) rồi kiểm ứng viên
  Top-1 của từng patch lệch tâm nốt `< 1,5 mm`; thoát mã 1 nếu trượt.
`torch` chỉ import khi chạy (`main`) để `build_parser`, `lr_at` dùng được khi không có `torch`.
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.detect import froc
from src.detect.coords_3d import ensure_npy_cache
from src.detect.dataset_3d import DetectionDataset, load_split_scans, read_table
from src.detect.det_config import level_strides, load_det_config, make_det_run_name, validate_det_config
from src.utils import (OVERRIDES_NAME, RESOLVED_CONFIG_NAME, format_eta, get_logger, git_commit, load_config,
                       progress_iter, save_json, save_yaml, seed_everything)

LOG_COLUMNS = ["epoch", "lr", "train_loss", "train_cls", "train_radius", "train_offset", "train_siou", "train_n_pos",
               "val_cpm", "val_recall@1", "val_recall@5", "val_max_sensitivity", "val_center_err_mm", "val_fp_per_scan",
               "seconds", "max_mem_gb"]
# [A] val_every chỉ đổi epoch nào chấm val / ghi best.pt, không đổi quỹ đạo huấn luyện (val không dùng RNG) → cho phép
# --resume run cũ đã lưu val_every: 10 sau khi mặc định đổi thành 4.
# [A] data.num_workers chỉ đổi số tiến trình đọc dữ liệu: RNG mỗi mẫu = (seed, epoch, index) đặt từ tiến trình chính
# (set_epoch), thứ tự lô do sampler ở tiến trình chính → cùng dữ liệu, cùng quỹ đạo; cho phép --resume run D1 đã lưu
# num_workers: 4 sau khi scpm_se_coord_refocal.yaml đổi thành 6 (commit 523b2a2).
RESUME_MUTABLE = {("train", "epochs"), ("train", "progress_bar"), ("train", "val_every"), ("data", "num_workers")}
OVERFIT_MAX_ERR_MM = 1.5


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Huấn luyện Detector 3D SCPM-Net (SPECS §15.3)")
    p.add_argument("--config", required=True, help="YAML trong configs/detect/ (ví dụ scpm_baseline.yaml)")
    p.add_argument("--data-dir", required=True, help="Thư mục .npz + targets.csv + ignored.csv (data/detect_3d/<ds>)")
    p.add_argument("--splits", required=True, help="Tệp split khóa theo bệnh nhân (data/splits/detect_luna16.json)")
    p.add_argument("--out-dir", default="experiments/detect", help="Gốc thư mục run (mặc định experiments/detect)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="Ghi đè config, lặp lại được")
    p.add_argument("--resume", action="store_true", help="Tiếp tục từ last.pt của run cùng tên")
    p.add_argument("--run-name", default=None, help="Tên run thay cho tên tất định")
    p.add_argument("--epochs", type=int, default=None, help="Ghi đè train.epochs")
    p.add_argument("--batch-size", type=int, default=None, help="Ghi đè train.batch_size")
    p.add_argument("--grad-accum", type=int, default=None, help="Ghi đè train.grad_accum")
    p.add_argument("--lr", type=float, default=None, help="Ghi đè train.lr")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None, help="Bật/tắt AMP (train.amp)")
    p.add_argument("--seed", type=int, default=None, help="Ghi đè seed")
    p.add_argument("--max-batches", type=int, default=None, help="Smoke test: số batch tối đa mỗi epoch")
    p.add_argument("--overfit-steps", type=int, default=None, help="Kiểm tra học thuộc 1 batch trong N bước")
    return p


# ---------------------------------------------------------------------------
# Config & lịch lr
# ---------------------------------------------------------------------------
def resolve_config(args: argparse.Namespace) -> tuple[dict, dict, str]:
    """`(base_cfg, cfg, run_name)`: config gốc (+ --set), config sau cờ tắt, và tên run tất định."""
    base = load_det_config(args.config, args.set)
    cfg = copy.deepcopy(base)
    for flag, key in (("epochs", "epochs"), ("batch_size", "batch_size"), ("grad_accum", "grad_accum"),
                      ("lr", "lr"), ("amp", "amp")):
        v = getattr(args, flag)
        if v is not None:
            cfg["train"][key] = v
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    validate_det_config(cfg)
    name = make_det_run_name(args.config, base, cfg, args.set, args.run_name)
    return base, cfg, name


def lr_at(tr: dict, epoch: int) -> float:
    """lr của epoch `epoch` (đếm từ 0). `paper_step` [P]: `warmup_lr` trong `warmup_epochs` đầu, sau đó `lr` nhân
    `gamma` tại mỗi mốc `milestones`; `cosine`: khởi động tuyến tính rồi cosine về `lr·1e-2`; `constant`: `lr`."""
    lr, mode = float(tr["lr"]), tr["scheduler"]
    wu = int(tr.get("warmup_epochs", 0))
    wlr = float(tr.get("warmup_lr", lr))
    if mode == "constant":
        return lr
    if mode == "paper_step":
        if epoch < wu:
            return wlr
        return lr * float(tr["gamma"]) ** sum(epoch >= int(m) for m in tr["milestones"])
    if epoch < wu:
        return wlr + (lr - wlr) * epoch / max(wu, 1)
    total = max(int(tr["epochs"]) - wu, 1)
    t = min(max(epoch - wu, 0) / total, 1.0)
    lo = lr * 1e-2
    return lo + 0.5 * (lr - lo) * (1.0 + math.cos(math.pi * t))


def config_diff(a: Any, b: Any, prefix: tuple = ()) -> list[tuple]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            out += config_diff(a.get(k), b.get(k), prefix + (k,))
        return out
    return [] if a == b else [prefix]


# ---------------------------------------------------------------------------
# Giải mã patch & kiểm tra học thuộc
# ---------------------------------------------------------------------------
def outputs_to_numpy(out: dict) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    return [(lv["prob"].detach().float().cpu().numpy(), lv["radius"].detach().float().cpu().numpy(),
             lv["offset"].detach().float().cpu().numpy()) for lv in out["levels"]]


def top1_center_errors(levels_np, strides, nodules: np.ndarray, n_nodules: np.ndarray, patch: int,
                       nms_siou: float = 0.2) -> np.ndarray:
    """Lệch tâm (mm) giữa ứng viên Top-1 của mỗi patch và nốt gần nhất trong patch; `inf` nếu không có ứng viên."""
    errs = []
    for b in range(len(n_nodules)):
        m = int(n_nodules[b])
        if m <= 0:
            continue
        cands = [froc.decode_window(prob[b], rad[b], off[b], int(R), (0, 0, 0), 0.0, None, patch, 0.0)
                 for (prob, rad, off), R in zip(levels_np, strides)]
        c = froc.sphere_nms(np.concatenate(cands), nms_siou, 3.0, 1)
        if not len(c):
            errs.append(np.inf)
            continue
        d = np.sqrt(((nodules[b, :m, :3] - c[0, :3]) ** 2).sum(-1))
        errs.append(float(d.min()))
    return np.asarray(errs, np.float64)


def overfit_batch(model, batch: dict, loss_fn, cfg: dict, steps: int, device, lr: float | None = None,
                  amp: bool = False, log=print) -> dict[str, Any]:
    """Học thuộc 1 batch trong `steps` bước (AdamW, wd 0, 10% khởi động + cosine) → lệch tâm Top-1 từng patch."""
    import torch

    lr = float(lr if lr is not None else 1e-3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1))))
    use_amp = bool(amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    x = batch["image"].to(device)
    model.train()
    last: dict[str, float] = {}
    for step in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            out = model(x)
        loss, last = loss_fn(out, batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss không hữu hạn tại bước {step}: {last}")
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % max(1, steps // 10) == 0 or step == steps - 1:
            log(f"[overfit] bước {step + 1}/{steps} loss {last['total']:.4f} (cls {last['cls']:.4f}, "
                f"r {last['radius']:.4f}, o {last['offset']:.4f}, siou {last['siou']:.4f}, n_pos {last['n_pos']:.0f})")
    model.eval()
    with torch.no_grad():
        out = model(x)
    errs = top1_center_errors(outputs_to_numpy(out), level_strides(cfg), batch["nodules"].numpy(),
                              batch["n_nodules"].numpy(), int(cfg["data"]["patch_size"]))
    ok = bool(len(errs)) and bool(np.all(errs < OVERFIT_MAX_ERR_MM))
    return {"center_errors_mm": errs.tolist(), "max_err_mm": float(errs.max()) if len(errs) else float("nan"),
            "passed": ok, "final_loss": last}


# ---------------------------------------------------------------------------
# Vòng huấn luyện
# ---------------------------------------------------------------------------
def append_log(path: Path, row: dict) -> None:
    new = not path.is_file()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=LOG_COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LOG_COLUMNS})


def truncate_log(path: Path, upto_epoch: int) -> None:
    """Giữ các dòng `epoch ≤ upto_epoch` (khi `--resume` sau khi dừng giữa epoch)."""
    if not path.is_file():
        return
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if int(r["epoch"]) <= upto_epoch]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=LOG_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def validate_cpm(model, cfg: dict, data_dir: Path, scan_ids: list[str], device, progress: bool) -> dict[str, Any]:
    from src.detect.eval_det import evaluate_split, infer_batch, infer_params, torch_model_fn

    model.eval()
    fn = torch_model_fn(model, device, bool(cfg["train"]["amp"]))
    summ, _ = evaluate_split(fn, data_dir, scan_ids, cfg, infer_params(cfg), n_boot=0, progress=progress,
                             batch=infer_batch(device))
    return summ


def restore_rng_state(rng: dict) -> None:
    """Khôi phục RNG torch (CPU) + numpy từ `last.pt`. `torch.set_rng_state` chỉ nhận CPU `ByteTensor` (`uint8`), nên
    ép kiểu / thiết bị phòng khi checkpoint được nạp với `map_location` là GPU."""
    import torch

    torch.set_rng_state(torch.as_tensor(rng["torch"]).to(dtype=torch.uint8, device="cpu"))
    np.random.set_state(rng["numpy"])


def env_info(torch_module, device, n_params: int) -> dict[str, Any]:
    info = {"python": platform.python_version(), "torch": torch_module.__version__, "device": str(device),
            "cuda": torch_module.version.cuda, "n_params": n_params, "platform": platform.platform()}
    if device.type == "cuda":
        info["gpu"] = torch_module.cuda.get_device_name(device)
    return info


def main(argv: list[str] | None = None) -> int:
    import torch
    from torch.utils.data import DataLoader

    from src.detect.losses import DetectionLoss
    from src.detect.model import build_model, count_parameters
    from src.utils import load_checkpoint, save_checkpoint

    args = build_parser().parse_args(argv)
    _, cfg, run_name = resolve_config(args)
    ds_name = cfg.get("dataset", "luna16")
    run_dir = Path(args.out_dir) / ds_name / run_name
    if args.overfit_steps:
        run_dir = run_dir.with_name(run_dir.name + "__overfit")
    resolved = run_dir / RESOLVED_CONFIG_NAME
    if args.resume:
        if not (run_dir / "last.pt").is_file():
            raise SystemExit(f"[train_det] --resume nhưng không có {run_dir / 'last.pt'} (đúng cờ/--run-name chưa?)")
        saved = load_config(resolved)
        bad = [k for k in config_diff(saved, cfg) if k not in RESUME_MUTABLE]
        if bad:
            raise SystemExit(f"[train_det] --resume: config khác run đã lưu ở {['.'.join(map(str, k)) for k in bad]}")
    elif (run_dir / "last.pt").is_file() and not args.overfit_steps and not args.max_batches:
        raise SystemExit(f"[train_det] {run_dir} đã có last.pt — dùng --resume hoặc --run-name khác")
    run_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger(f"train_det.{run_name}", run_dir / "train.log")
    save_yaml(cfg, resolved)
    save_json({"argv": argv if argv is not None else __import__("sys").argv[1:], "set": args.set,
               "config": Path(args.config).as_posix(), "data_dir": Path(args.data_dir).as_posix(),
               "splits": Path(args.splits).as_posix()}, run_dir / OVERRIDES_NAME)
    (run_dir / "commit.txt").write_text(git_commit() + "\n", encoding="utf-8")

    seed_everything(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = cfg["train"]
    use_amp = bool(tr["amp"]) and device.type == "cuda"
    model = build_model(cfg).to(device)
    n_params = count_parameters(model)
    save_json(env_info(torch, device, n_params), run_dir / "env.json")
    loss_fn = DetectionLoss(cfg)
    data_dir = Path(args.data_dir)
    targets, ignored = read_table(data_dir / "targets.csv"), read_table(data_dir / "ignored.csv")
    train_ids = load_split_scans(args.splits, "train")
    val_ids = load_split_scans(args.splits, "val")
    log.info(f"run {run_dir} | {n_params / 1e6:.2f} M tham số | thiết bị {device} | AMP {use_amp} | "
             f"train {len(train_ids)} scan, val {len(val_ids)} scan | effective_bs "
             f"{int(tr['batch_size']) * int(tr['grad_accum'])}")

    if args.overfit_steps:
        positive = set(targets["scan_id"])
        dset = DetectionDataset(data_dir, [s for s in train_ids if s in positive], cfg, targets, ignored,
                                augment=False, pos_fraction=1.0)
        loader = DataLoader(dset, batch_size=int(tr["batch_size"]), shuffle=False, num_workers=0)
        batch = next(iter(loader))
        res = overfit_batch(model, batch, loss_fn, cfg, int(args.overfit_steps), device, args.lr, use_amp, log.info)
        save_json(res, run_dir / "overfit.json")
        log.info(f"[overfit] lệch tâm Top-1 (mm): {np.round(res['center_errors_mm'], 3).tolist()} → "
                 f"{'ĐẠT' if res['passed'] else 'TRƯỢT'} (ngưỡng < {OVERFIT_MAX_ERR_MM} mm)")
        return 0 if res["passed"] else 1

    val_scans = val_ids[: args.max_batches] if args.max_batches else val_ids
    # cache .npy + mmap (DET_NPY_CACHE) cho train + val TRƯỚC khi tạo DataLoader; None → đọc .npz như cũ.
    # Không bật persistent_workers: dset.set_epoch chạy ở tiến trình chính, worker phải được tạo lại mỗi epoch.
    npy_cache = ensure_npy_cache(data_dir, train_ids + val_scans, log=log.info)
    dset = DetectionDataset(data_dir, train_ids, cfg, targets, ignored, npy_cache=npy_cache)
    loader = DataLoader(dset, batch_size=int(tr["batch_size"]), shuffle=True, drop_last=True,
                        num_workers=int(cfg["data"]["num_workers"]), pin_memory=device.type == "cuda",
                        generator=torch.Generator().manual_seed(int(cfg["seed"])))
    if tr["optimizer"] == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr_at(tr, 0), momentum=float(tr["momentum"]),
                              weight_decay=float(tr["weight_decay"]))
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr_at(tr, 0), weight_decay=float(tr["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    start_epoch, best = 0, -1.0
    log_csv = run_dir / "train_log.csv"
    if args.resume:
        # nạp lên CPU (như src/train.py, eval_det, export_det_bundle): map_location=device đẩy cả trạng thái RNG lên
        # cuda:0 → torch.set_rng_state báo "RNG state must be a torch.ByteTensor". Trọng số / optimizer được
        # load_state_dict tự chép sang thiết bị của tham số.
        st = load_checkpoint(run_dir / "last.pt", map_location="cpu")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        scaler.load_state_dict(st["scaler"])
        start_epoch, best = int(st["epoch"]) + 1, float(st.get("best_val_cpm", -1.0))
        if "rng" in st:
            restore_rng_state(st["rng"])
        truncate_log(log_csv, start_epoch)          # cột epoch đếm từ 1 = số epoch đã xong
        log.info(f"tiếp tục từ epoch {start_epoch + 1} (best val_cpm {best:.4f})")
    elif log_csv.is_file():
        log_csv.unlink()

    epochs, accum = int(tr["epochs"]), int(tr["grad_accum"])
    t_run = time.time()
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        lr = lr_at(tr, epoch)
        for g in opt.param_groups:
            g["lr"] = lr
        dset.set_epoch(epoch)
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        sums = {"total": 0.0, "cls": 0.0, "radius": 0.0, "offset": 0.0, "siou": 0.0, "n_pos": 0.0}
        n_b = len(loader) if not args.max_batches else min(len(loader), int(args.max_batches))
        opt.zero_grad(set_to_none=True)
        it = progress_iter(loader, total=n_b, desc=f"ep {epoch + 1}/{epochs}", unit="batch",
                           enabled=bool(tr["progress_bar"]), leave=False, mininterval=2.0)
        done = 0
        for bi, batch in enumerate(it):
            if bi >= n_b:
                break
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(batch["image"].to(device, non_blocking=True))
            loss, parts = loss_fn(out, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss không hữu hạn ở epoch {epoch + 1}, batch {bi}: {parts}")
            scaler.scale(loss / accum).backward()
            if (bi + 1) % accum == 0 or bi + 1 == n_b:
                if float(tr["grad_clip_norm"]) > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr["grad_clip_norm"]))
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            for k in sums:
                sums[k] += float(parts[k])
            done += 1
            if hasattr(it, "set_postfix"):
                it.set_postfix(loss=f"{sums['total'] / done:.4f}")
        row: dict[str, Any] = {"epoch": epoch + 1, "lr": lr, "train_loss": sums["total"] / max(done, 1)}
        for k in ("cls", "radius", "offset", "siou", "n_pos"):
            row[f"train_{k}"] = sums[k] / max(done, 1)
        is_val = (epoch + 1) % int(tr["val_every"]) == 0 or epoch + 1 == epochs
        if is_val and val_scans:
            summ = validate_cpm(model, cfg, data_dir, val_scans, device, bool(tr["progress_bar"]))
            row.update({"val_cpm": summ["cpm"], "val_recall@1": summ["recall@1"], "val_recall@5": summ["recall@5"],
                        "val_max_sensitivity": summ["max_sensitivity"],
                        "val_center_err_mm": summ["center_error_mm"]["mean"],
                        "val_fp_per_scan": summ["n_fp"] / max(summ["n_scans"], 1)})
            if summ["cpm"] > best:
                best = float(summ["cpm"])
                save_checkpoint(run_dir / "best.pt", {"model": model.state_dict(), "epoch": epoch, "val_cpm": best,
                                                      "cfg": cfg})
        row["seconds"] = round(time.time() - t0, 1)
        row["max_mem_gb"] = round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 2) if device.type == "cuda" else 0
        append_log(log_csv, row)
        save_checkpoint(run_dir / "last.pt", {
            "model": model.state_dict(), "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
            "epoch": epoch, "best_val_cpm": best, "cfg": cfg,
            "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state()}})
        el = time.time() - t_run
        eta = el / (epoch + 1 - start_epoch) * (epochs - epoch - 1)
        msg = (f"ep {epoch + 1}/{epochs} lr {lr:.2e} | loss {row['train_loss']:.4f} = cls {row['train_cls']:.4f} + "
               f"r {row['train_radius']:.4f} + o {row['train_offset']:.4f} + siou {row['train_siou']:.4f} "
               f"(n_pos/batch {row['train_n_pos']:.1f}) | {row['seconds']:.0f}s, VRAM {row['max_mem_gb']} GB, "
               f"ETA {format_eta(eta)}")
        if "val_cpm" in row:
            msg += (f"\n    val ({len(val_scans)} scan): CPM {row['val_cpm']:.4f} (best {best:.4f}) | R@1 "
                    f"{row['val_recall@1']:.3f} R@5 {row['val_recall@5']:.3f} | sens tối đa "
                    f"{row['val_max_sensitivity']:.3f} | tâm lệch {row['val_center_err_mm']:.2f} mm | "
                    f"FP/scan {row['val_fp_per_scan']:.1f}")
        log.info(msg)
    log.info(f"xong {epochs} epoch trong {format_eta(time.time() - t_run)} | best val_cpm {best:.4f} → {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
