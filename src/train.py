"""Huấn luyện CAAF-ResUNet / ResUNet++ — SPECS §6.1.

20 tham số CLI (Phụ lục A): 5 chung (`--config`, `--dataset`, `--data-dir`, `--out-dir`, `--set`)
+ 4 điều khiển (`--resume`, `--run-name`, `--max-batches`, `--overfit-steps`) + 11 cờ tắt (§6.1.1).

    python -m src.train --config configs/caaf_hausdorff.yaml --dataset luna16 \
        --data-dir /content/processed --out-dir "$DRIVE_ROOT/experiments" [--resume] [--batch-size 8 ...]

Thư mục run: `<out-dir>/<dataset>/<run_name>/` gồm `config_resolved.yaml`, `overrides.json`,
`commit.txt`, `env.json`, `env_history.jsonl`, `train_log.csv`, `train.log`, `last.pt` (mỗi epoch,
atomic), `best.pt` (chỉ trọng số + metadata, khi `val_dice` tăng).

Bộ lập lịch LR (`train.scheduler.name`, N3): `steplr` [P] (mặc định), `plateau` (`ReduceLROnPlateau` theo
`val_loss`, cho S6) hoặc `cosine` (`CosineAnnealingLR(T_max=epochs, eta_min=1e-6)`); `scheduler.state_dict()` được
lưu trong `last.pt` và khôi phục khi `--resume`.

[F] P6-BUG1 (CP6-FIX-v2/v3/v4): pha train nhân thành phần biên với `criterion.warmup_scale(epoch)`
(`loss.boundary_warmup_epochs`), còn `validate` luôn dùng `boundary_scale = 1.0`; `--overfit-steps` dùng lịch
warmup 10% → cosine một nhịp (`max(lr, 2.5e-3) → 1e-5`, không giữ đỉnh), `weight_decay = 0` (trừ khi `--lr` ghi đè)
và warmup biên `0.2 → 1.0` trong 20% bước đầu. `train_boundary_loss` trong `train_log.csv` là giá trị biên thô.

Log mỗi epoch (`LOG_COLUMNS`, `epoch_log_lines`): thành phần loss của cả train lẫn val dạng
`total = dice + bnd×(λ·s) + bce×α` (giá trị thô + phần đóng góp thực), `d_pg / d_gp` (Hausdorff), và metric val
đầy đủ (`val_dice`, `val_iou`, `val_sensitivity`, `val_specificity`, `val_miss_rate`, `val_dice_global`,
`val_pred_gt_ratio`, `val_empty_pred_frac`). 13 cột gốc giữ nguyên thứ tự, cột mới nối phía sau.

Tiến độ (SPECS §0.4): thanh `tqdm` gọn cho từng epoch (`leave=False, mininterval=2.0`, ghi ra stderr nên không vào
`train.log`; tắt bằng `--set train.progress_bar=false`) và ETA trượt theo trung bình 5 epoch gần nhất ở cuối dòng log.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import platform
import random
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.data.dataset import make_loaders
from src.losses import BoundaryAwareLoss
from src.metrics import compute_patch_metrics
from src.models import build_model, count_parameters
from src.utils import (
    OVERRIDES_NAME,
    RESOLVED_CONFIG_NAME,
    add_common_args,
    add_train_shortcuts,
    format_eta,
    get_logger,
    git_commit,
    load_checkpoint,
    load_config,
    prepare_run_config,
    progress_iter,
    save_checkpoint,
    save_json,
    save_yaml,
    seed_everything,
)

# Khóa được phép khác `config_resolved.yaml` khi --resume: kéo dài số epoch của một run đang dở,
# bật/tắt thanh tiến trình (chỉ ảnh hưởng hiển thị, không đổi kết quả).
RESUME_MUTABLE_KEYS = frozenset({"train.epochs", "train.progress_bar"})
SCHEDULERS = ("steplr", "plateau", "cosine")
ETA_WINDOW = 5  # số epoch gần nhất dùng để ước lượng thời gian còn lại

# 13 cột gốc giữ nguyên thứ tự (log của run cũ vẫn là tiền tố hợp lệ); các cột bổ sung nối thêm phía sau.
# `d_pg`, `d_gp`, `empty_pred_frac` (không tiền tố) là của pha train.
LOG_COLUMNS = [
    "epoch", "lr", "train_loss", "train_dice_loss", "train_boundary_loss", "val_loss", "val_dice",
    "train_mean_w1", "train_mean_w2", "d_pg", "d_gp", "empty_pred_frac", "seconds",
    # thành phần loss train: giá trị thô của BCE, hệ số warmup biên và phần đóng góp thực (đã nhân hệ số)
    "train_bce_loss", "train_boundary_scale", "train_boundary_term", "train_bce_term",
    # thành phần loss val (boundary_scale = 1): total = dice + λ·boundary + bce_weight·bce
    "val_dice_loss", "val_boundary_loss", "val_bce_loss", "val_d_pg", "val_d_gp",
    # metric val đầy đủ (ngưỡng eval.threshold; trung bình theo patch, thang [0, 1])
    "val_iou", "val_sensitivity", "val_specificity", "val_miss_rate",
    "val_dice_global", "val_pred_gt_ratio", "val_empty_pred_frac",
]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--resume", action="store_true", help="Tiếp tục từ last.pt của run cùng tên")
    parser.add_argument("--run-name", default=None, help="Ghi đè tên run tự sinh")
    parser.add_argument("--max-batches", type=int, default=None, help="Giới hạn số batch mỗi epoch (smoke test)")
    parser.add_argument("--overfit-steps", type=int, default=None,
                        help="Lặp N bước trên đúng 1 batch train để kiểm tra khả năng học (không tạo run_dir)")
    add_train_shortcuts(parser)
    return parser


# ---------------------------------------------------------------------------
# Tiện ích
# ---------------------------------------------------------------------------
class WeightedMean:
    """Trung bình có trọng số theo kích thước batch thực (drop_last=False); bỏ qua giá trị NaN/None."""

    def __init__(self) -> None:
        self.total: dict[str, float] = {}
        self.weight: dict[str, float] = {}

    def add(self, weight: float, **values: float | None) -> None:
        for key, value in values.items():
            if value is None or not math.isfinite(float(value)):
                continue
            self.total[key] = self.total.get(key, 0.0) + float(value) * weight
            self.weight[key] = self.weight.get(key, 0.0) + weight

    def mean(self, key: str) -> float:
        w = self.weight.get(key, 0.0)
        return self.total[key] / w if w > 0 else float("nan")


def make_scaler(enabled: bool):
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)  # PyTorch < 2.3


def ckpt_tmp_dir() -> str | None:
    """Trên Linux/Colab ghi checkpoint ra /tmp (SSD) trước rồi mới chép sang Drive FUSE."""
    return "/tmp" if sys.platform.startswith("linux") else None


def env_info(device: torch.device) -> dict[str, Any]:
    info = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "device": str(device),
        "git_commit": git_commit(),
    }
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
        info["gpu_mem_gb"] = round(torch.cuda.get_device_properties(device).total_memory / 1024 ** 3, 1)
    return info


def rng_state(loader) -> dict[str, Any]:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    gen = getattr(loader, "generator", None)
    if gen is not None:
        state["loader"] = gen.get_state()
    return state


def set_rng_state(state: dict[str, Any], loader) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    gen = getattr(loader, "generator", None)
    if gen is not None and "loader" in state:
        gen.set_state(state["loader"].cpu())


def _flatten(d: dict, prefix: str = "") -> dict[str, Any]:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def config_diff(a: dict, b: dict) -> list[str]:
    fa, fb = _flatten(a), _flatten(b)
    return sorted(k for k in set(fa) | set(fb) if fa.get(k, "<thiếu>") != fb.get(k, "<thiếu>"))


def append_log(path: Path, row: dict[str, Any]) -> None:
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LOG_COLUMNS, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in LOG_COLUMNS})


def _finite(v: Any) -> bool:
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _loss_breakdown(total, dice, boundary, boundary_mult, bce, bce_weight, d_pg, d_gp) -> str:
    """`total = dice + bnd·(λ·s) + bce·α`, kèm phần đóng góp thực trong ngoặc và `d_pg / d_gp` nếu là Hausdorff."""
    s = (f"{total:.4f} = dice {dice:.4f} + bnd {boundary:.4f}×{boundary_mult:.2f} ({boundary * boundary_mult:.4f})"
         f" + bce {bce:.4f}×{bce_weight:.2f} ({bce * bce_weight:.4f})")
    if _finite(d_pg) and _finite(d_gp):
        s += f" [d_pg {d_pg:.3f}, d_gp {d_gp:.3f}]"
    return s


def epoch_log_lines(row: dict[str, Any], epochs: int, lam: float, bce_weight: float, improved: bool,
                    eta: str) -> list[str]:
    """Hai dòng `train.log` mỗi epoch: (1) train + thành phần loss, (2) val + thành phần loss + metric đầy đủ.

    Hệ số sau `bnd` ở dòng train là `λ·boundary_scale` (warmup), ở dòng val là `λ` (boundary_scale = 1).
    """
    pct = lambda k: f"{100 * row[k]:.2f}%" if _finite(row.get(k)) else "--"  # noqa: E731
    train = (f"epoch {row['epoch']:3d}/{epochs} | lr {row['lr']:.2e} | train "
             + _loss_breakdown(row["train_loss"], row["train_dice_loss"], row["train_boundary_loss"],
                               lam * float(row["train_boundary_scale"]), row["train_bce_loss"], bce_weight,
                               row["d_pg"], row["d_gp"]))
    if _finite(row.get("empty_pred_frac")):
        train += f" | rỗng {pct('empty_pred_frac')}"
    if _finite(row.get("train_mean_w1")):
        train += f" | w1 {row['train_mean_w1']:.3f} w2 {row['train_mean_w2']:.3f}"
    train += f" | {row['seconds']:.1f}s | ETA còn {eta}"
    val = ("          val   "
           + _loss_breakdown(row["val_loss"], row["val_dice_loss"], row["val_boundary_loss"], lam,
                             row["val_bce_loss"], bce_weight, row["val_d_pg"], row["val_d_gp"])
           + f" | Dice {pct('val_dice')}{' *' if improved else ''} (gộp {pct('val_dice_global')})"
           f" | IoU {pct('val_iou')} | Sens {pct('val_sensitivity')} | Spec {pct('val_specificity')}"
           f" | Miss {pct('val_miss_rate')}"
           + (f" | Pred/GT {row['val_pred_gt_ratio']:.3f}" if _finite(row.get("val_pred_gt_ratio")) else "")
           + f" | rỗng {pct('val_empty_pred_frac')}")
    return [train, val]


def truncate_log(path: Path, max_epoch: int) -> int:
    """Xóa mọi dòng `epoch > max_epoch` (ghi lại atomic); trả số dòng đã xóa."""
    if not path.exists():
        return 0
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    keep = [r for r in rows if r.get("epoch") not in (None, "") and int(float(r["epoch"])) <= max_epoch]
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LOG_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: r.get(k, "") for k in LOG_COLUMNS} for r in keep)
    tmp.replace(path)
    return len(rows) - len(keep)


def _append_jsonl(path: Path, obj: dict) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _to_device(batch: dict, device: torch.device) -> dict[str, torch.Tensor]:
    return {k: batch[k].to(device, non_blocking=True) for k in ("image", "mask", "dist")}


def _batch_dice(prob: torch.Tensor, mask: torch.Tensor, threshold: float) -> np.ndarray:
    return compute_patch_metrics(prob, mask, threshold)["dice"]


def build_scheduler(optimizer, sch_cfg: dict, epochs: int):
    """Tạo bộ lập lịch LR theo `train.scheduler.name` ∈ {steplr, plateau, cosine} (N3)."""
    name = sch_cfg["name"]
    if name == "steplr":  # [P] §2.6.3
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=int(sch_cfg["step_size"]), gamma=float(sch_cfg["gamma"]))
    if name == "plateau":  # [A] S6: giảm LR khi val_loss không giảm `patience` epoch liên tiếp
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=float(sch_cfg.get("factor", 0.5)), patience=int(sch_cfg.get("patience", 8))
        )
    if name == "cosine":  # [A]
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)), eta_min=1e-6)
    raise SystemExit(f"train.scheduler.name phải thuộc {SCHEDULERS}, nhận {name!r}")


def scheduler_step(scheduler, val_loss: float) -> None:
    """Gọi `scheduler.step()` cuối epoch; `ReduceLROnPlateau` nhận `val_loss` (bỏ qua nếu NaN/inf)."""
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        if math.isfinite(val_loss):
            scheduler.step(val_loss)
    else:
        scheduler.step()


def _n_batches(loader, max_batches) -> int | None:
    try:
        n = len(loader)
    except TypeError:
        return None
    return min(n, int(max_batches)) if max_batches is not None else n


# ---------------------------------------------------------------------------
# Một epoch
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, scaler, device, amp: bool, grad_clip, max_batches,
                    desc: str = "train", progress: bool = False, boundary_scale: float = 1.0) -> WeightedMean:
    """`boundary_scale` = `criterion.warmup_scale(epoch)` ([F] P6-BUG1); `train_boundary_loss` ghi giá trị biên thô."""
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
        total, parts = criterion(out, batch, boundary_scale=boundary_scale)  # fp32 bên trong criterion
        scaler.scale(total).backward()
        if grad_clip is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        bs = int(batch["image"].shape[0])
        w = out["w"]
        w_mean = w.detach().float().mean(dim=0).tolist() if w is not None else [None, None]
        acc.add(bs, total=parts["total"], dice=parts["dice"], boundary=parts["boundary"], bce=parts["bce"],
                boundary_term=parts.get("boundary_term"), bce_term=parts.get("bce_term"),
                d_pg=parts["d_pg"], d_gp=parts["d_gp"], empty_pred_frac=parts["empty_pred_frac"],
                w1=w_mean[0], w2=w_mean[1])
    return acc


VAL_PATCH_METRICS = ("dice", "iou", "sensitivity", "specificity", "miss_rate")


def _nanmean(values: list[np.ndarray]) -> float:
    if not values:
        return float("nan")
    v = np.concatenate(values).astype(np.float64)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


@torch.no_grad()
def validate(model, loader, criterion, device, amp: bool, threshold: float, max_batches,
             desc: str = "val", progress: bool = False) -> dict[str, float]:
    """Trả dict `val_*`: thành phần loss (trung bình có trọng số theo batch) + metric val đầy đủ (thang [0, 1]).

    - `val_loss`, `val_dice_loss`, `val_boundary_loss` (thô), `val_bce_loss` (thô), `val_boundary_term`,
      `val_bce_term` (đã nhân hệ số), `val_d_pg`, `val_d_gp` (NaN nếu không phải Hausdorff)
    - `val_dice`, `val_iou`, `val_sensitivity`, `val_specificity`, `val_miss_rate`: trung bình theo patch
      (bỏ NaN), cùng quy ước `src/metrics.py` → `val_dice` vẫn là tiêu chí chọn `best.pt` như trước
    - `val_dice_global` = 2ΣTP / (2ΣTP + ΣFP + ΣFN) gộp toàn tập; `val_pred_gt_ratio` = Σpred / ΣGT
      (< 1 là co mặt nạ); `val_empty_pred_frac` = tỉ lệ patch dự đoán rỗng (mọi loss)
    """
    model.eval()
    acc = WeightedMean()
    per_patch: dict[str, list[np.ndarray]] = {k: [] for k in VAL_PATCH_METRICS}
    sums = {"tp": 0, "fp": 0, "fn": 0, "pred": 0, "gt": 0, "empty": 0, "n": 0}
    bar = progress_iter(loader, total=_n_batches(loader, max_batches), desc=desc, unit="batch", enabled=progress,
                        leave=False, mininterval=2.0)
    for i, raw in enumerate(bar):
        if max_batches is not None and i >= max_batches:
            break
        batch = _to_device(raw, device)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            out = model(batch["image"])
        # luôn boundary_scale = 1.0: val_loss cùng thước đo ở mọi epoch (không trôi giả theo warmup → ReduceLROnPlateau)
        _, parts = criterion(out, batch, boundary_scale=1.0)
        acc.add(int(batch["image"].shape[0]), total=parts["total"], dice=parts.get("dice"),
                boundary=parts.get("boundary"), bce=parts.get("bce"), boundary_term=parts.get("boundary_term"),
                bce_term=parts.get("bce_term"), d_pg=parts.get("d_pg"), d_gp=parts.get("d_gp"))
        m = compute_patch_metrics(out["prob"], batch["mask"], threshold)
        for k in VAL_PATCH_METRICS:
            per_patch[k].append(m[k])
        sums["tp"] += int(m["tp"].sum())
        sums["fp"] += int(m["fp"].sum())
        sums["fn"] += int(m["fn"].sum())
        sums["pred"] += int(m["pred_area"].sum())
        sums["gt"] += int(m["gt_area"].sum())
        sums["empty"] += int((m["pred_area"] == 0).sum())
        sums["n"] += int(len(m["dice"]))
    nan = float("nan")
    denom = 2 * sums["tp"] + sums["fp"] + sums["fn"]
    return {
        "val_loss": acc.mean("total"),
        "val_dice_loss": acc.mean("dice"),
        "val_boundary_loss": acc.mean("boundary"),
        "val_bce_loss": acc.mean("bce"),
        "val_boundary_term": acc.mean("boundary_term"),
        "val_bce_term": acc.mean("bce_term"),
        "val_d_pg": acc.mean("d_pg"),
        "val_d_gp": acc.mean("d_gp"),
        **{f"val_{k}": _nanmean(per_patch[k]) for k in VAL_PATCH_METRICS},
        "val_dice_global": 2 * sums["tp"] / denom if denom > 0 else nan,
        "val_pred_gt_ratio": sums["pred"] / sums["gt"] if sums["gt"] > 0 else nan,
        "val_empty_pred_frac": sums["empty"] / sums["n"] if sums["n"] > 0 else nan,
    }


# ---------------------------------------------------------------------------
# Overfit 1 batch (P6.4b)
# ---------------------------------------------------------------------------
OVERFIT_PEAK_LR = 2.5e-3     # [F] P6-BUG1: LR đỉnh đủ nhanh để qua pha phình → co quầng biên trong ~60 bước đầu
OVERFIT_FLOOR_LR = 1.0e-5    # [F] CP6-FIX-v4: cosine về gần 0 (= đỉnh / 250) để trọng số lắng hẳn ở bước đo cuối
OVERFIT_WARMUP_FRAC = 0.2    # [F] khởi động biên 0.2 → 1.0 trong 20% bước đầu; 80% bước cuối chạy đủ 1.0
OVERFIT_GRAD_CLIP = 5.0      # [F] chặn xung đạo hàm khi 1 patch tạm rơi về dự đoán rỗng (`empty_value = 90.51`)


def overfit_lr_at(step: int, steps: int, peak_lr: float, min_lr: float) -> float:
    """Lịch LR cho `overfit()` (bước `1..steps`): warmup tuyến tính 10% (≤ 10 bước, `0.2·peak → peak`) rồi cosine
    một nhịp về `min_lr` ở bước cuối — KHÔNG có pha giữ đỉnh.

    [F] CP6-FIX-v4 (đo trên CPU, `luna16/train.h5`, seed 42): lịch 3 pha của v3 giữ `2.5e-3` tới 65% số bước làm
    Dice(batch) dao động ngược `83.8% (bước 50) → 72.9% (75) → 71.2% (100)` đúng lúc bắt đầu gọt biên, chỉ còn
    ~50 bước cosine để lắng (`94.46%` ở bước 150). Cosine ngay sau warmup giảm LR dần trong pha tinh chỉnh nên
    Dice tăng đơn điệu từ bước ~50 (`87.1% → 92.9% → 95.5% → 96.5%` ở bước 70/80/100/120).
    """
    steps = max(1, int(steps))
    warmup = min(10, max(1, steps // 10))
    if step <= warmup:
        return peak_lr if warmup == 1 else peak_lr * (0.2 + 0.8 * (step - 1) / (warmup - 1))
    u = min(1.0, float(step - warmup) / max(1, steps - warmup))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * u))


def lr_overridden_in(overrides: dict) -> bool:
    """True nếu người dùng chủ động đặt `train.optimizer.lr` (cờ `--lr` hoặc `--set train.optimizer.lr=...`).

    `overrides` là dict của `make_run_name` (ghi ra overrides.json), nên tra trong `shortcuts`, `changed` và các
    mục `--set` thô — kể cả khi giá trị đặt trùng config (khi đó `changed` không ghi nhận).
    """
    key = "train.optimizer.lr"
    if key in (overrides.get("shortcuts") or {}) or key in (overrides.get("changed") or {}):
        return True
    return any(str(item).split("=", 1)[0].strip() == key for item in (overrides.get("set") or []))


def overfit(cfg: dict, loaders: dict, device: torch.device, steps: int, logger, *,
            lr_overridden: bool = False) -> int:
    """Học thuộc đúng 1 batch train trong `steps` bước; mã thoát 0 nếu Dice(batch) > 95%, ngược lại 1.

    [F] P6-BUG1 (CP6-FIX-v4): nếu không ghi đè LR thì dùng AdamW (`weight_decay = 0`) với lịch `overfit_lr_at`
    (warmup `0.2·peak → peak = max(lr_cfg, 2.5e-3)` trong 10 bước rồi cosine một nhịp về `1e-5`); khi có
    `--lr`/`--set train.optimizer.lr` thì giữ cố định đúng `lr` và `weight_decay` của config. Khởi động biên
    `0.2 → 1.0` trong 20% số bước đầu (khớp `warmup_scale(1) = 0.2`), 80% cuối chạy đủ `1.0`, và đánh giá lại sau
    cập nhật bước cuối `step == steps`.
    """
    batch = _to_device(next(iter(loaders["train"])), device)
    model = build_model(cfg).to(device)
    criterion = BoundaryAwareLoss(cfg).to(device)
    opt_cfg = cfg["train"]["optimizer"]
    steps = int(steps)
    cfg_lr = float(opt_cfg["lr"])
    if lr_overridden:
        peak_lr = floor_lr = cfg_lr
        weight_decay = float(opt_cfg["weight_decay"])
    else:
        peak_lr = max(cfg_lr, OVERFIT_PEAK_LR)
        floor_lr = min(peak_lr, OVERFIT_FLOOR_LR)
        weight_decay = 0.0
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=weight_decay,
                                  betas=tuple(opt_cfg["betas"]))
    amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    scaler = make_scaler(amp)
    threshold = float(cfg["eval"]["threshold"])
    grad_clip = float(cfg["train"]["grad_clip"]) if cfg["train"]["grad_clip"] is not None else OVERFIT_GRAD_CLIP
    use_warmup = criterion.name != "dice" and criterion.boundary_warmup_epochs > 0
    warmup_steps = max(1, int(OVERFIT_WARMUP_FRAC * steps))
    n_patch = int(batch["image"].shape[0])
    logger.info(
        "overfit: %d bước trên 1 batch (%d patch), loss=%s | lr %s | wd %g | bce_weight %g | warmup biên %s",
        steps, n_patch, cfg["loss"]["name"],
        f"{peak_lr:.2e} (warmup→cosine → {floor_lr:.2e})" if not lr_overridden else f"{peak_lr:.2e} (cố định, --lr ghi đè)",
        weight_decay, criterion.bce_weight, f"{warmup_steps} bước (0.2→1.0)" if use_warmup else "tắt",
    )
    dice = float("nan")
    for step in range(1, steps + 1):
        model.train()
        cur_lr = peak_lr if lr_overridden else overfit_lr_at(step, steps, peak_lr, floor_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        b_scale = (0.2 + 0.8 * min(1.0, float(step) / warmup_steps)) if use_warmup else 1.0
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            out = model(batch["image"])
        total, parts = criterion(out, batch, boundary_scale=b_scale)
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if step == steps:  # đo đúng trọng số SAU bước cập nhật cuối cùng với boundary_scale = 1.0 đầy đủ
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=amp):
                out = model(batch["image"])
                _, parts = criterion(out, batch, boundary_scale=1.0)
            b_scale = 1.0
        if step == 1 or step % 25 == 0 or step == steps:
            per_patch = _batch_dice(out["prob"].detach(), batch["mask"], threshold)
            dice = float(per_patch.mean())
            zero = int((per_patch == 0).sum())
            logger.info(
                "overfit bước %4d | lr %.2e | loss %.4f | dice %.4f | bnd %.4f (×%.2f) | bce %.4f"
                " | Dice(batch) %.2f%% | min_dice %.2f%% | zero %d/%d",
                step, cur_lr, parts["total"], parts["dice"], parts["boundary"], b_scale, parts["bce"], 100 * dice,
                100 * float(per_patch.min()), zero, n_patch,
            )
    passed = dice > 0.95  # NaN → False
    level = logging.INFO if passed else logging.ERROR
    logger.log(level, "overfit kết thúc: Dice(batch) = %.2f%% → %s ngưỡng 95%%", 100 * dice,
               "ĐẠT" if passed else "CHƯA ĐẠT")
    return 0 if passed else 1  # mã thoát khác 0 để notebook / CI dừng khi không học thuộc được 1 batch


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _, cfg, run_name, overrides = prepare_run_config(args)
    seed_everything(int(cfg["seed"]), bool(cfg["train"]["deterministic"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = make_loaders(cfg, args.data_dir, cfg["dataset"])

    if args.overfit_steps:
        return overfit(cfg, loaders, device, int(args.overfit_steps), get_logger("train.overfit"),
                       lr_overridden=lr_overridden_in(overrides))

    run_dir = Path(args.out_dir) / cfg["dataset"] / run_name
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    log_csv = run_dir / "train_log.csv"
    if last_path.exists() and not args.resume:
        raise SystemExit(f"{run_dir} đã có last.pt — thêm --resume để tiếp tục, hoặc đổi --run-name")
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger(f"train.{run_name}", run_dir / "train.log")

    model = build_model(cfg).to(device)
    criterion = BoundaryAwareLoss(cfg).to(device)
    opt_cfg, sch_cfg = cfg["train"]["optimizer"], cfg["train"]["scheduler"]
    if opt_cfg["name"] != "adamw":
        raise SystemExit("Chỉ hỗ trợ optimizer adamw ([P] §2.6.3)")
    if sch_cfg["name"] not in SCHEDULERS:
        raise SystemExit(f"train.scheduler.name phải thuộc {SCHEDULERS}, nhận {sch_cfg['name']!r}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(opt_cfg["lr"]),
                                  weight_decay=float(opt_cfg["weight_decay"]), betas=tuple(opt_cfg["betas"]))
    amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    scaler = make_scaler(amp)
    epochs = int(cfg["train"]["epochs"])
    scheduler = build_scheduler(optimizer, sch_cfg, epochs)
    best_val = float("-inf")
    start_epoch = 1
    env = env_info(device)

    if args.resume and last_path.exists():
        saved = load_config(run_dir / RESOLVED_CONFIG_NAME)
        diff = config_diff(saved, cfg)
        blocked = [k for k in diff if k not in RESUME_MUTABLE_KEYS]
        if blocked:
            raise SystemExit(f"--resume: config hiện tại khác {RESOLVED_CONFIG_NAME} ở các khóa {blocked}")
        if diff:  # chỉ khóa trong RESUME_MUTABLE_KEYS đổi → cập nhật config_resolved.yaml và ghi lại lý do
            logger.info("--resume: đổi %s (train.epochs %s → %s)", diff, saved["train"]["epochs"], epochs)
            save_yaml(cfg, run_dir / RESOLVED_CONFIG_NAME)
        ckpt = load_checkpoint(last_path, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        best_val = float(ckpt["best_val_dice"])
        set_rng_state(ckpt["rng"], loaders["train"])
        removed = truncate_log(log_csv, int(ckpt["epoch"]))
        start_epoch = int(ckpt["epoch"]) + 1
        _append_jsonl(run_dir / "env_history.jsonl", {**env, "event": "resume", "from_epoch": start_epoch,
                                                       "log_rows_removed": removed, "config_changed": diff})
        logger.info("resume từ epoch %d (đã bỏ %d dòng log thừa)", start_epoch, removed)
        if start_epoch > epochs:
            logger.info("run đã xong đủ %d epoch", epochs)
            return 0
    else:
        if args.resume:
            logger.info("--resume nhưng chưa có last.pt → bắt đầu run mới")
        save_yaml(cfg, run_dir / RESOLVED_CONFIG_NAME)
        save_json(overrides, run_dir / OVERRIDES_NAME)
        (run_dir / "commit.txt").write_text(env["git_commit"] + "\n", encoding="utf-8")
        save_json({**env, "params": count_parameters(model)}, run_dir / "env.json")
        _append_jsonl(run_dir / "env_history.jsonl", {**env, "event": "start", "from_epoch": 1})
        log_csv.unlink(missing_ok=True)

    params = count_parameters(model)["total"]
    logger.info("run %s | %s | %s | %d tham số | device %s | amp %s | train %d / val %d patch",
                run_name, cfg["model"]["name"], cfg["loss"]["name"], params, device, amp,
                len(loaders["train"].dataset), len(loaders["val"].dataset))
    threshold = float(cfg["eval"]["threshold"])
    grad_clip = cfg["train"]["grad_clip"]
    progress = bool(cfg["train"].get("progress_bar", True))
    epoch_secs: deque[float] = deque(maxlen=ETA_WINDOW)  # cửa sổ trượt thời gian epoch cho ETA

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        loaders["train"].dataset.set_epoch(epoch)
        epoch_lr = optimizer.param_groups[0]["lr"]  # ghi TRƯỚC scheduler.step()
        b_scale = criterion.warmup_scale(epoch)  # [F] P6-BUG1: 0.2, 0.4, …, 1.0 rồi giữ 1.0 (warmup = 5)
        acc = train_one_epoch(model, loaders["train"], criterion, optimizer, scaler, device, amp, grad_clip,
                              args.max_batches, desc=f"Ep {epoch}/{epochs} [train]", progress=progress,
                              boundary_scale=b_scale)
        vm = validate(model, loaders["val"], criterion, device, amp, threshold, args.max_batches,
                      desc=f"Ep {epoch}/{epochs} [val]", progress=progress)
        val_loss, val_dice = vm["val_loss"], vm["val_dice"]
        scheduler_step(scheduler, val_loss)
        row = {
            "epoch": epoch, "lr": epoch_lr, "train_loss": acc.mean("total"), "train_dice_loss": acc.mean("dice"),
            "train_boundary_loss": acc.mean("boundary"), "val_loss": val_loss, "val_dice": val_dice,
            "train_mean_w1": acc.mean("w1"), "train_mean_w2": acc.mean("w2"), "d_pg": acc.mean("d_pg"),
            "d_gp": acc.mean("d_gp"), "empty_pred_frac": acc.mean("empty_pred_frac"),
            "seconds": round(time.time() - t0, 2),
            "train_bce_loss": acc.mean("bce"), "train_boundary_scale": b_scale,
            "train_boundary_term": acc.mean("boundary_term"), "train_bce_term": acc.mean("bce_term"),
            **vm,  # các khóa val_* không có trong LOG_COLUMNS (val_boundary_term, val_bce_term) chỉ hiện ở train.log
        }
        improved = math.isfinite(val_dice) and val_dice > best_val
        if improved:
            best_val = val_dice
        append_log(log_csv, row)
        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_val_dice": best_val,
            "rng": rng_state(loaders["train"]),
            "cfg": cfg,
        }
        save_checkpoint(last_path, state, tmp_dir=ckpt_tmp_dir())
        if improved:
            save_checkpoint(best_path, {"epoch": epoch, "model": model.state_dict(), "best_val_dice": best_val, "cfg": cfg},
                            tmp_dir=ckpt_tmp_dir())
        epoch_secs.append(time.time() - t0)  # tính cả thời gian ghi checkpoint
        eta_sec = (epochs - epoch) * (sum(epoch_secs) / len(epoch_secs))
        for line in epoch_log_lines(row, epochs, criterion.lam, criterion.bce_weight, improved, format_eta(eta_sec)):
            logger.info(line)
    logger.info("xong: best val Dice %.2f%% → %s", 100 * best_val, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
