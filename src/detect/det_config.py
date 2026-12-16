"""Config Detector `configs/detect/*.yaml` — nạp, kiểm tra hợp lệ, đặt tên run (không import `torch`, `Z5`).

Dùng lại `src.utils.load_config` (kế thừa `base:`, chặn khóa YAML trùng, `--set a.b.c=value` báo `KeyError` khi khóa lạ).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from src.utils import load_config

NORMS = ("groupnorm", "batchnorm", "instancenorm")
ACTS = ("silu", "relu")
UPSAMPLES = ("transpose", "trilinear")
CLS_MODES = ("focal", "refocal")
RADIUS_MODES = ("mm", "normalized")
OPTIMIZERS = ("sgd", "adamw")
SCHEDULERS = ("paper_step", "cosine", "constant")
ENCODER_POOLS = 3                       # 96³ → 48³ → 24³ → 12³ (SPECS §15.2)
REQUIRED = {
    "model": ("channels", "blocks_per_stage", "norm", "gn_groups", "act", "coord_maps", "se_3d", "se_reduction",
              "dilated_fusion", "dilations", "two_level_head", "upsample", "cls_bias_init", "r_min_mm"),
    "data": ("patch_size", "pos_fraction", "max_shift_mm", "augment", "num_workers", "norm_mode", "hu_window"),
    "labels": ("top_k", "pos_grid_factor", "ignore_grid_factor", "ohem_ratio"),
    "loss": ("cls_loss_mode", "focal_alpha", "focal_gamma", "refocal_weight", "refocal_thresh", "radius_mode",
             "radius_beta", "lambda_radius", "lambda_offset", "lambda_siou", "siou_eps", "siou_clamp"),
    "train": ("epochs", "batch_size", "grad_accum", "optimizer", "lr", "momentum", "weight_decay", "scheduler",
              "warmup_epochs", "warmup_lr", "milestones", "gamma", "grad_clip_norm", "amp", "val_every"),
    "eval": ("sw_stride", "score_thresh", "nms_siou", "nms_min_dist_mm", "edge_mm", "max_candidates", "hit_min_mm",
             "n_boot", "boot_seed"),
}

NORM_MODES = ("zscore", "window")   # Z3 (2026-12-16), đồng bộ src.detect.coords_3d.NORM_MODES
DET_DATASETS = ("luna16", "lidc")   # tập huấn luyện Detector (nsclc chỉ để chấm ngoại viện)


def validate_det_config(cfg: dict) -> dict:
    """Kiểm tra khóa bắt buộc và giá trị hợp lệ; trả lại `cfg` (ValueError/KeyError khi sai)."""
    for sec, keys in REQUIRED.items():
        if sec not in cfg:
            raise KeyError(f"config detect thiếu mục `{sec}`")
        miss = [k for k in keys if k not in cfg[sec]]
        if miss:
            raise KeyError(f"config detect thiếu khóa {sec}.{miss}")
    if str(cfg.get("dataset", "luna16")) not in DET_DATASETS:
        raise ValueError(f"dataset phải thuộc {DET_DATASETS} (tập huấn luyện Detector), nhận {cfg.get('dataset')!r}")
    m, d, lo, tr = cfg["model"], cfg["data"], cfg["loss"], cfg["train"]
    ch = list(m["channels"])
    if len(ch) != 4 or any(int(c) <= 0 for c in ch):
        raise ValueError(f"model.channels cần 4 số dương [C1, C2, C3, C4], nhận {ch}")
    if m["norm"] not in NORMS or m["act"] not in ACTS or m["upsample"] not in UPSAMPLES:
        raise ValueError(f"model.norm/act/upsample không hợp lệ: {m['norm']}, {m['act']}, {m['upsample']}")
    if m["norm"] == "groupnorm" and any(int(c) % int(m["gn_groups"]) for c in ch):
        raise ValueError(f"mọi kênh {ch} phải chia hết cho gn_groups={m['gn_groups']}")
    if float(m["r_min_mm"]) <= 0:
        raise ValueError("model.r_min_mm phải > 0 (Z1: bán kính dương chặt)")
    ps = int(d["patch_size"])
    if ps % (2 ** ENCODER_POOLS) or ps < 2 ** (ENCODER_POOLS + 1):
        raise ValueError(f"data.patch_size {ps} phải chia hết cho {2 ** ENCODER_POOLS}")
    if d["norm_mode"] not in NORM_MODES:
        raise ValueError(f"data.norm_mode phải thuộc {NORM_MODES} (Z3), nhận {d['norm_mode']!r}")
    hw = list(d["hu_window"])
    if len(hw) != 2 or not float(hw[1]) > float(hw[0]):
        raise ValueError(f"data.hu_window cần [lo, hi] với hi > lo, nhận {hw}")
    if not 0.0 <= float(d["pos_fraction"]) <= 1.0:
        raise ValueError("data.pos_fraction phải trong [0, 1]")
    if lo["cls_loss_mode"] not in CLS_MODES or lo["radius_mode"] not in RADIUS_MODES:
        raise ValueError(f"loss.cls_loss_mode/radius_mode không hợp lệ: {lo['cls_loss_mode']}, {lo['radius_mode']}")
    if float(lo["lambda_siou"]) < 0 or not 0 < float(lo["siou_clamp"]) < 0.5 or float(lo["siou_eps"]) <= 0:
        raise ValueError("loss.lambda_siou ≥ 0, 0 < siou_clamp < 0,5, siou_eps > 0")
    if tr["optimizer"] not in OPTIMIZERS or tr["scheduler"] not in SCHEDULERS:
        raise ValueError(f"train.optimizer/scheduler không hợp lệ: {tr['optimizer']}, {tr['scheduler']}")
    for k in ("epochs", "batch_size", "grad_accum", "val_every"):
        if int(tr[k]) <= 0:
            raise ValueError(f"train.{k} phải > 0")
    if int(cfg["labels"]["top_k"]) <= 0:
        raise ValueError("labels.top_k phải > 0")
    return cfg


def load_det_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    return validate_det_config(load_config(path, overrides))


def in_channels(cfg: dict) -> int:
    """`C_in = 1` (Baseline) hoặc `4` khi `coord_maps: true` (SPECS §15.2)."""
    return 4 if bool(cfg["model"]["coord_maps"]) else 1


def level_strides(cfg: dict) -> list[int]:
    """Bước lưới các mức đầu ra: `[4]` hoặc `[4, 2]` khi `two_level_head: true`."""
    return [4, 2] if bool(cfg["model"]["two_level_head"]) else [4]


# Cờ tắt của train_det → khóa config (thứ tự cố định để tên run tất định)
SHORTCUTS = (("epochs", "train.epochs", "ep"), ("batch_size", "train.batch_size", "bs"),
             ("grad_accum", "train.grad_accum", "ga"), ("lr", "train.lr", "lr"), ("amp", "train.amp", None),
             ("seed", "seed", None))


def _get(cfg: dict, dotted: str) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        cur = cur[part]
    return cur


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        s = f"{v:g}"
        return s.replace("+", "")
    return str(v)


def make_det_run_name(config_path: str | Path, base_cfg: dict, final_cfg: dict, set_items: list[str] | None,
                      run_name: str | None = None) -> str:
    """`{config_stem}_s{seed}` + hậu tố `__ep..-bs..-ga..-lr..-amp|noamp-set-<sha6>` khi khác config (tất định)."""
    if run_name:
        if not re.fullmatch(r"[A-Za-z0-9_.\-]+", run_name):
            raise ValueError(f"--run-name chỉ gồm chữ, số, '_.-': {run_name!r}")
        return run_name
    stem = Path(config_path).stem
    name = f"{stem}_s{int(final_cfg['seed'])}"
    tokens = []
    for _, key, tok in SHORTCUTS:
        if key == "seed":
            continue
        old, new = _get(base_cfg, key), _get(final_cfg, key)
        if old != new:
            tokens.append(("amp" if new else "noamp") if tok is None else f"{tok}{_fmt(new)}")
    # `dataset=...` đã nằm trong đường dẫn run `<out-dir>/<dataset>/` → không tính vào băm `set-<sha6>`
    set_items = [s for s in (set_items or []) if not str(s).split("=", 1)[0].strip() == "dataset"]
    if set_items:
        digest = hashlib.sha1(json.dumps(sorted(set_items)).encode("utf-8")).hexdigest()[:6]
        tokens.append(f"set-{digest}")
    return name + ("__" + "-".join(tokens) if tokens else "")
