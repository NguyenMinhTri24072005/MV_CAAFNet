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
ARCHS = ("unet", "cpmnet")              # khóa TÙY CHỌN model.arch (Phase 19B); vắng mặt = "unet" (D0..D3)
CPMNET_UPSAMPLES = ("nearest", "trilinear")
CPMNET_POOLS = 4                        # 96³ → 48³ → 24³ → 12³ → 6³ (mã chính thức HiLab-git/SCPM-Net, SPECS §19B.1)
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

# Khóa augmentation 3D TÙY CHỌN của `data` (Phase 19 D3) — không nằm trong REQUIRED để `config_resolved.yaml` cũ của D0
# vẫn nạp được; vắng mặt = tắt (scale 1, không dịch sáng, không nhiễu).
AUG_SCALE_LIMITS = (0.5, 1.5)       # [A] 0,5 ≤ lo ≤ 1 ≤ hi ≤ 1,5
AUG_DEFAULTS = {"aug_scale_range": [1.0, 1.0], "aug_hu_shift": 0.0, "aug_noise_std": 0.0}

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
    cpm = model_arch(cfg) == "cpmnet"
    if m["norm"] not in NORMS or m["act"] not in ACTS or m["upsample"] not in (CPMNET_UPSAMPLES if cpm else UPSAMPLES):
        raise ValueError(f"model.norm/act/upsample không hợp lệ: {m['norm']}, {m['act']}, {m['upsample']}")
    if m["norm"] == "groupnorm" and any(int(c) % int(m["gn_groups"]) for c in ch):
        raise ValueError(f"mọi kênh {ch} phải chia hết cho gn_groups={m['gn_groups']}")
    if cpm:
        fc = int(m.get("fpn_channels", 0))
        if fc <= 0 or (m["norm"] == "groupnorm" and fc % int(m["gn_groups"])):
            raise ValueError(f"model.fpn_channels cần số dương chia hết gn_groups (arch cpmnet), nhận {fc}")
        if not bool(m["two_level_head"]):
            raise ValueError("arch cpmnet luôn có 2 đầu ra 48³ (two_level_head: true)")
        stage_blocks(m)
    elif isinstance(m["blocks_per_stage"], (list, tuple)):
        raise ValueError("model.blocks_per_stage dạng danh sách chỉ dùng với arch cpmnet")
    if float(m["r_min_mm"]) <= 0:
        raise ValueError("model.r_min_mm phải > 0 (Z1: bán kính dương chặt)")
    ps = int(d["patch_size"])
    pools = CPMNET_POOLS if cpm else ENCODER_POOLS
    if ps % (2 ** pools) or ps < 2 ** (pools + 1):
        raise ValueError(f"data.patch_size {ps} phải chia hết cho {2 ** pools}")
    if d["norm_mode"] not in NORM_MODES:
        raise ValueError(f"data.norm_mode phải thuộc {NORM_MODES} (Z3), nhận {d['norm_mode']!r}")
    hw = list(d["hu_window"])
    if len(hw) != 2 or not float(hw[1]) > float(hw[0]):
        raise ValueError(f"data.hu_window cần [lo, hi] với hi > lo, nhận {hw}")
    if not 0.0 <= float(d["pos_fraction"]) <= 1.0:
        raise ValueError("data.pos_fraction phải trong [0, 1]")
    aug_params(cfg)                                     # kiểm các khóa augmentation tùy chọn nếu có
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


def aug_params(cfg: dict) -> dict[str, Any]:
    """Tham số augmentation 3D tùy chọn của `data` (mặc định tắt): `scale_range (lo, hi)`, `hu_shift`, `noise_std` (HU).

    `aug_scale_range` = `[lo, hi]` với `0,5 ≤ lo ≤ 1,0 ≤ hi ≤ 1,5`; `aug_hu_shift`, `aug_noise_std` ≥ 0 (ValueError khi sai)."""
    d = cfg.get("data", {})
    sr = d.get("aug_scale_range", AUG_DEFAULTS["aug_scale_range"])
    try:
        lo, hi = (float(v) for v in sr)
    except (TypeError, ValueError):
        raise ValueError(f"data.aug_scale_range cần [lo, hi], nhận {sr!r}") from None
    if not AUG_SCALE_LIMITS[0] <= lo <= 1.0 <= hi <= AUG_SCALE_LIMITS[1]:
        raise ValueError(f"data.aug_scale_range cần {AUG_SCALE_LIMITS[0]} ≤ lo ≤ 1,0 ≤ hi ≤ {AUG_SCALE_LIMITS[1]}, "
                         f"nhận {[lo, hi]}")
    out: dict[str, Any] = {"scale_range": (lo, hi)}
    for key, name in (("aug_hu_shift", "hu_shift"), ("aug_noise_std", "noise_std")):
        try:
            v = float(d.get(key, AUG_DEFAULTS[key]))
        except (TypeError, ValueError):
            raise ValueError(f"data.{key} phải là số ≥ 0, nhận {d.get(key)!r}") from None
        if not v >= 0.0:                                 # bắt cả NaN
            raise ValueError(f"data.{key} phải ≥ 0, nhận {v}")
        out[name] = v
    return out


def load_det_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    return validate_det_config(load_config(path, overrides))


def in_channels(cfg: dict) -> int:
    """`C_in = 1` (Baseline) hoặc `4` khi `coord_maps: true` (SPECS §15.2)."""
    return 4 if bool(cfg["model"]["coord_maps"]) else 1


def model_arch(cfg: dict) -> str:
    """`model.arch` tùy chọn: `"unet"` (mặc định, D0..D3) | `"cpmnet"` (kiến trúc theo mã chính thức, Phase 19B)."""
    arch = str(cfg["model"].get("arch", "unet"))
    if arch not in ARCHS:
        raise ValueError(f"model.arch phải thuộc {ARCHS}, nhận {arch!r}")
    return arch


def stage_blocks(model_cfg: dict) -> list[int]:
    """Số khối dư của 4 tầng: số nguyên dùng chung hoặc danh sách 4 số (`[2, 2, 3, 3]` ở mã chính thức)."""
    b = model_cfg["blocks_per_stage"]
    out = [int(v) for v in b] if isinstance(b, (list, tuple)) else [int(b)] * 4
    if len(out) != 4 or any(v <= 0 for v in out):
        raise ValueError(f"model.blocks_per_stage cần 1 hoặc 4 số dương, nhận {b!r}")
    return out


def level_strides(cfg: dict) -> list[int]:
    """Bước lưới các mức đầu ra: `[4]`, `[4, 2]` khi `two_level_head: true`; arch `cpmnet` → `[2, 2]` (cả hai ở 48³)."""
    if model_arch(cfg) == "cpmnet":
        return [2, 2]
    return [4, 2] if bool(cfg["model"]["two_level_head"]) else [4]


def level_tags(cfg: dict) -> list[str]:
    """Hậu tố tên đầu ra từng mức, không trùng nhau: `[s4, s2]`; hai mức cùng bước lưới → `[s2, s2b]`."""
    tags: list[str] = []
    for s in level_strides(cfg):
        t = f"s{s}"
        while t in tags:
            t += "b"
        tags.append(t)
    return tags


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
