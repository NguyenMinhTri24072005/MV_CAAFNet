"""Dataset 2.5D của `RGSN-CAAFNet-2.5D` — đọc `.h5` của `pack_25d`, sinh nhiễu `(c̃, r̃)` độc lập Detector (SPECS §20.3 mục 3).

Mỗi mẫu là một lát dương của một nốt. Có hai cách cắt:

- **có dẫn hướng** (`guided`): rút `r̃`, `c̃` từ nhãn thật theo `data.noise`; hộp `L(r̃)` nếu `data.scale_norm`, kênh `P`
  nếu `data.prior`;
- **không dẫn hướng** (`click`): cắt `64×64` px gốc quanh `round(c_gt)` + dịch đều `±data.fixed_jitter_px` px, `P = 0`.

`branch` quyết định cách cắt: `mixed` (xác suất `data.prior_dropout` đi nhánh `click`; dùng khi huấn luyện và cho `val`
trong lúc huấn luyện), `guided`, `click` (hai chế độ chấm của `eval_25d`). Cấu hình tắt cả `scale_norm` lẫn `prior` (A1)
luôn đi nhánh `click`.

Ngẫu nhiên là hàm tất định: train theo `(seed, epoch, i)`; val / test theo `(eval.noise_seed, patch_id)`, không phụ thuộc
epoch, seed huấn luyện hay thứ tự mẫu, nên mọi epoch và mọi seed được chấm trên đúng cùng một bộ hộp cắt.

`D4` áp đồng bộ lên ảnh, kênh `P`, nhãn và EDT. EDT tính trên lưới `64×64` sau khi cắt nên là `D_G` của đúng mặt nạ đó.
Module không import torch ở cấp module (chỉ `__getitem__` và `make_loader` cần).
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.data.compute_edt import edt_from_mask
from src.data.dataset import N_D4, d4_transform, train_drop_last
from src.rgsn.sampling_25d import (
    CropBox,
    consensus_mask,
    gaussian_prior,
    make_box,
    sample_mask,
    sample_stack,
    sample_votes,
    soft_target,
)

BRANCHES = ("mixed", "guided", "click")
OTHER_POLICIES = ("positive", "background")


# ---------------------------------------------------------------------------
# Mô hình nhiễu đọc từ YAML
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class NoiseModel:
    """Nhiễu `(c, r)` theo khối `data.noise`. Với giá trị mặc định, thứ tự rút số và kết quả trùng từng bit với
    `sampling_25d.noisy_radius` / `center_noise_mm`."""

    radius_mu_bins: tuple[tuple[float, float], ...]
    radius_sigma: float
    radius_tail_sigma: float
    radius_tail_prob: float
    center_base_mm: float
    center_per_mm: float

    @classmethod
    def from_cfg(cls, d: dict[str, Any]) -> "NoiseModel":
        bins = tuple((float(hi), float(mu)) for hi, mu in d["radius_mu_bins"])
        his = [hi for hi, _ in bins]
        if not bins or his != sorted(set(his)) or not math.isinf(his[-1]):
            raise ValueError("data.noise.radius_mu_bins cần cận trên tăng dần và kết thúc bằng .inf")
        vals = {k: float(d[k]) for k in ("radius_sigma", "radius_tail_sigma", "radius_tail_prob", "center_base_mm",
                                         "center_per_mm")}
        if any(not (math.isfinite(v) and v >= 0) for v in vals.values()) or vals["radius_tail_prob"] > 1:
            raise ValueError(f"data.noise có giá trị ngoài miền: {vals}")
        return cls(bins, **vals)

    def radius(self, r_gt: float, rng: np.random.Generator) -> float:
        mu = next(m for hi, m in self.radius_mu_bins if 2.0 * r_gt <= hi)
        if rng.random() < self.radius_tail_prob:
            eps = rng.normal(0.0, self.radius_tail_sigma)
        else:
            eps = rng.normal(mu, self.radius_sigma)
        return float(r_gt) * math.exp(eps)

    def center_mm(self, r_gt: float, rng: np.random.Generator) -> np.ndarray:
        return rng.normal(0.0, self.center_base_mm + self.center_per_mm * float(r_gt), size=3)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Draw:
    """Một lần rút hộp cắt; `box` ở hệ tọa độ của khối con."""

    guided: bool
    r_hat: float | None                     # r̃ (mm); None = nhánh click
    dz_mm: float                            # (z − z̃₀)·s_z
    box: CropBox
    op: int                                 # phép D4


def patch_seed(patch_id: str) -> int:
    return int.from_bytes(hashlib.sha256(patch_id.encode()).digest()[:8], "little")


def check_data_cfg(cfg: dict[str, Any]) -> None:
    """Bắt các tổ hợp config vô nghĩa ngay từ đầu."""
    d, ch = cfg["data"], int(cfg["model"]["in_channels"])
    if ch not in (3, 4):
        raise ValueError(f"model.in_channels phải là 3 hoặc 4, nhận {ch}")
    if d["prior"] and ch != 4:
        raise ValueError("data.prior = true cần model.in_channels = 4")
    if not 0.0 <= float(d["prior_dropout"]) <= 1.0:
        raise ValueError(f"data.prior_dropout phải thuộc [0, 1], nhận {d['prior_dropout']}")
    if int(d["fixed_jitter_px"]) < 0:
        raise ValueError("data.fixed_jitter_px phải ≥ 0")
    if d["other_nodules"] not in OTHER_POLICIES:
        raise ValueError(f"data.other_nodules phải thuộc {OTHER_POLICIES}, nhận {d['other_nodules']!r}")
    if int(d["patch_size"]) != 64:
        raise ValueError("RGSN chỉ hỗ trợ lưới 64×64")


class Nodule25DDataset:
    """Nạp toàn bộ một `<split>.h5` vào RAM (HU `int16`, phiếu `uint8`) rồi lấy mẫu khi truy cập."""

    def __init__(self, h5_path: str | Path, cfg: dict[str, Any], train: bool = False, branch: str = "mixed",
                 seed: int | None = None):
        import h5py

        from src.rgsn.pack_25d import read_block, read_index

        check_data_cfg(cfg)
        if branch not in BRANCHES:
            raise ValueError(f"branch phải thuộc {BRANCHES}, nhận {branch!r}")
        d = cfg["data"]
        self.h5_path, self.train, self.branch = str(h5_path), bool(train), branch
        self.in_channels = int(cfg["model"]["in_channels"])
        self.scale_norm, self.prior = bool(d["scale_norm"]), bool(d["prior"])
        self.prior_dropout, self.jitter = float(d["prior_dropout"]), int(d["fixed_jitter_px"])
        self.other_positive = d["other_nodules"] == "positive"
        self.soft = bool(cfg["loss"]["soft_target"])
        self.empty_value = float(cfg["loss"]["hausdorff_empty_value"])
        self.noise = NoiseModel.from_cfg(d["noise"])
        self.augment = self.train and bool(d["augment"])
        self.seed = int(cfg["seed"] if seed is None else seed)
        self.noise_seed = int(cfg["eval"]["noise_seed"])
        self.epoch = 0
        with h5py.File(self.h5_path, "r") as h5:
            self.index = read_index(h5)
            self.attrs = {k: (v.item() if hasattr(v, "item") else v) for k, v in h5.attrs.items()}
            self.blocks = {}
            for nid in self.index["nodule_id"].unique():
                b = read_block(h5, nid)
                if not b["other"].any():
                    b["other"] = None
                self.blocks[nid] = b
        self.rows = list(self.index.itertuples(index=False))
        self.patch_id = self.index["patch_id"].tolist()
        self.patient_id = self.index["patient_id"].tolist()

    @property
    def uses_radius(self) -> bool:
        return self.scale_norm or self.prior

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.rows)

    # ---- rút hộp cắt -----------------------------------------------------
    def draw(self, i: int) -> Draw:
        i = int(i)
        row = self.rows[i]
        rng = np.random.default_rng([self.seed, self.epoch, i] if self.train else [self.noise_seed, patch_seed(row.patch_id)])
        dropped = rng.random() < self.prior_dropout          # luôn rút để ba chế độ dùng chung dãy số phía sau
        guided = self.uses_radius and (self.branch == "guided" or (self.branch == "mixed" and not dropped))
        r_gt = float(row.r_gt_mm)
        if guided:
            r = self.noise.radius(r_gt, rng)
            dz, dy, dx = self.noise.center_mm(r_gt, rng)
            box = make_box(row.cy_3d + dy / row.sy, row.cx_3d + dx / row.sx, (row.sy, row.sx), r if self.scale_norm else None)
            r_hat, dz_mm = r, float(row.dz_mm - dz)
        else:
            jy, jx = rng.integers(-self.jitter, self.jitter + 1, size=2)
            box = make_box(round(row.cy_3d) + int(jy), round(row.cx_3d) + int(jx), (row.sy, row.sx), None)
            r_hat, dz_mm = None, float(row.dz_mm)
        op = int(rng.integers(N_D4)) if self.augment else 0
        if box.fixed:                                         # làm tròn ở khung gốc rồi mới dời, tránh lệch khi .5
            box = make_box(*box.center_px, (row.sy, row.sx), None)
        return Draw(guided, r_hat, dz_mm, box.shifted(-float(row.crop_y0), -float(row.crop_x0)), op)

    # ---- mẫu -------------------------------------------------------------
    def arrays(self, i: int) -> dict[str, Any]:
        """`image (C, 64, 64)`, `mask`, `target`, `dist` `(1, 64, 64)` đều `float32`, kèm `draw`."""
        row, dr = self.rows[int(i)], self.draw(i)
        b, k, R = self.blocks[row.nodule_id], int(row.local_k), int(row.num_raters)
        image = sample_stack(b["hu"][k:k + 3], dr.box)
        if self.in_channels == 4:
            p = gaussian_prior(dr.box, dr.r_hat if self.prior else None, dr.dz_mm)
            image = np.concatenate([image, p[None]])
        if self.soft:
            v = sample_votes(b["votes"][k], R, dr.box)
            mask, target = consensus_mask(v, R), soft_target(v, R)
        else:
            mask = sample_mask(consensus_mask(b["votes"][k], R), dr.box)
            target = mask.astype(np.float32)
        if self.other_positive and b["other"] is not None and b["other"][k].any():
            om = sample_mask(b["other"][k], dr.box)
            mask, target = mask | om, np.maximum(target, om.astype(np.float32))
        out = {"image": image, "mask": mask.astype(np.float32)[None], "target": target[None],
               "dist": edt_from_mask(mask, self.empty_value)[None]}
        return {**{n: d4_transform(a, dr.op) if dr.op else np.ascontiguousarray(a) for n, a in out.items()}, "draw": dr}

    def native_gt(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """`(đồng thuận của nốt đích, nốt khác)` `bool (S, S)` ở khung pixel gốc của khối con."""
        row = self.rows[int(i)]
        b, k = self.blocks[row.nodule_id], int(row.local_k)
        gt = consensus_mask(b["votes"][k], int(row.num_raters)).astype(bool)
        return gt, np.zeros_like(gt) if b["other"] is None else b["other"][k].astype(bool)

    def __getitem__(self, i: int) -> dict[str, Any]:
        import torch

        a = self.arrays(i)
        dr = a.pop("draw")
        return {**{k: torch.from_numpy(v) for k, v in a.items()}, "guided": float(dr.guided), "idx": int(i),
                "patch_id": self.patch_id[int(i)], "patient_id": self.patient_id[int(i)]}


# ---------------------------------------------------------------------------
def make_loader(ds: Nodule25DDataset, cfg: dict[str, Any], batch_size: int | None = None):
    """`DataLoader`: train thì xáo trộn (generator theo `seed`) và áp quy tắc `drop_last` N8 như Phase 5."""
    import torch
    from torch.utils.data import DataLoader

    bs = int(batch_size or cfg["train"]["batch_size"])
    gen = torch.Generator()
    gen.manual_seed(int(cfg["seed"]))
    return DataLoader(ds, batch_size=bs, shuffle=ds.train, drop_last=ds.train and train_drop_last(len(ds), bs),
                      num_workers=int(cfg["data"]["num_workers"]), pin_memory=torch.cuda.is_available(),
                      generator=gen if ds.train else None)


def split_path(data_dir: str | Path, dataset: str, split: str) -> Path:
    return Path(data_dir) / dataset / f"{split}.h5"


def make_train_loaders(cfg: dict[str, Any], data_dir: str | Path) -> dict[str, Any]:
    ds = cfg["dataset"]
    return {"train": make_loader(Nodule25DDataset(split_path(data_dir, ds, "train"), cfg, train=True), cfg),
            "val": make_loader(Nodule25DDataset(split_path(data_dir, ds, "val"), cfg), cfg)}
