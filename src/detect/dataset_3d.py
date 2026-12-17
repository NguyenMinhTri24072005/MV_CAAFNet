"""Lấy mẫu patch 3D `96³` cho huấn luyện Detector — SPECS §15.3 (NumPy, không cần `torch`).

`DetectionDataset` là dataset dạng map (`__len__`, `__getitem__`) dùng thẳng được với `torch.utils.data.DataLoader`
(collate mặc định đổi mảng NumPy → tensor). Mỗi epoch duyệt mọi scan của split một lần:
- xác suất `pos_fraction = 0,7` (scan có nốt): cắt quanh một nốt dương ngẫu nhiên, tâm patch dịch ngẫu nhiên trong
  `±max_shift_mm = 28 mm` nhưng kẹp để **nốt vẫn nằm trọn trong patch**;
- còn lại (và mọi scan âm tính): cắt ngẫu nhiên trong hộp bao phổi (`vol_hu` đã là khối đã cắt hộp).
Phần ngoài khối được đệm `-1000 HU` (`int16`); cửa sổ được chuẩn hóa theo `data.norm_mode` (`"zscore"` dùng `hu_mean`,
`hu_std` của toàn khối phổi lưu trong `.npz`; `"window"` cắt `[-1000, 400] → [0, 1]`) bằng `coords_3d.normalize_volume`. Nhãn Top-K / bỏ qua sinh ngay trong worker bằng
`src.detect.losses.assign_targets` cho từng stride của mô hình: nốt có tâm trong patch → dương; nốt có tâm ngoài patch
nhưng hình cầu chạm patch và mọi vùng `ignored.csv` → vùng bỏ qua. Ngẫu nhiên tất định theo `(seed, epoch, index)`
(gọi `set_epoch` mỗi epoch). `augment: true` (Phase 18 D3): lật 3 trục + xoay 90° trong mặt phẳng axial, biến đổi đồng bộ
ảnh / kênh tọa độ / tâm nốt (bán kính bất biến).

`npy_cache` (thư mục do `coords_3d.ensure_npy_cache` trả về khi đặt `DET_NPY_CACHE`): `__getitem__` mở `<scan_id>.npy`
bằng `mmap_mode="r"`, cắt đúng patch rồi bỏ tham chiếu ngay (không giữ mmap trong dataset → an toàn khi `fork` worker);
scan chưa có / cũ trong cache tự đọc `.npz`. Kết quả trùng từng bit với đường `.npz` cho cùng `(seed, epoch, index)`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.detect.coords_3d import (HU_WINDOW, ScanVolume, coord_maps, extract_window, load_scan_volume, normalize_volume,
                                  read_manifest_files)
from src.detect.det_config import in_channels, level_strides
from src.detect.losses import assign_targets

TARGET_DTYPES = {"scan_id": str, "patient_id": str, "split": str}


def load_split_scans(splits_path: str | Path, split: str) -> list[str]:
    import json

    js = json.loads(Path(splits_path).read_text(encoding="utf-8"))
    if split not in js:
        raise KeyError(f"{splits_path} không có split `{split}`")
    return [str(s) for s in js[split]]


def read_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.is_file():
        return pd.DataFrame(columns=["scan_id", "z", "y", "x", "r_mm"])
    return pd.read_csv(p, dtype=TARGET_DTYPES)


def group_spheres(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """`scan_id → (M, 4)` mảng `(z, y, x, r_mm)` trong `crop_1mm`."""
    if not len(df):
        return {}
    return {str(k): g[["z", "y", "x", "r_mm"]].to_numpy(np.float64) for k, g in df.groupby("scan_id")}


def augment_ops(rng: np.random.Generator) -> tuple[tuple[bool, bool, bool], int]:
    flips = tuple(bool(v) for v in rng.random(3) < 0.5)
    return flips, int(rng.integers(0, 4))


def apply_augment(x: np.ndarray, spheres: list[np.ndarray], flips, k: int, patch: int):
    """Lật / xoay đồng bộ ảnh `(C, P, P, P)` và tâm cầu `(M, 4)` (tâm voxel `i` → `P − 1 − i` khi lật).

    `np.rot90(k=1, axes=(y, x))`: voxel `(y, x)` → `(P − 1 − x, y)`.
    """
    out = x
    sph = [s.copy() for s in spheres]
    for ax, f in enumerate(flips):
        if f:
            out = np.flip(out, axis=ax + 1)
            for s in sph:
                s[:, ax] = patch - 1 - s[:, ax]
    for _ in range(int(k) % 4):
        out = np.rot90(out, k=1, axes=(2, 3))
        for s in sph:
            y, xx = s[:, 1].copy(), s[:, 2].copy()
            s[:, 1], s[:, 2] = patch - 1 - xx, y
    return np.ascontiguousarray(out), sph


class DetectionDataset:
    def __init__(self, data_dir: str | Path, scan_ids: list[str], cfg: dict, targets: pd.DataFrame | None = None,
                 ignored: pd.DataFrame | None = None, seed: int | None = None, augment: bool | None = None,
                 pos_fraction: float | None = None, npy_cache: str | Path | None = None):
        self.data_dir = Path(data_dir)
        self.scan_ids = [str(s) for s in scan_ids]
        self.cfg = cfg
        d, lb = cfg["data"], cfg["labels"]
        self.patch = int(d["patch_size"])
        self.pos_fraction = float(d["pos_fraction"] if pos_fraction is None else pos_fraction)
        self.max_shift = float(d["max_shift_mm"])
        self.augment = bool(d["augment"] if augment is None else augment)
        self.coord = in_channels(cfg) == 4
        self.strides = level_strides(cfg)
        self.label_kw = {"top_k": int(lb["top_k"]), "pos_grid_factor": float(lb["pos_grid_factor"]),
                         "ignore_grid_factor": float(lb["ignore_grid_factor"])}
        self.seed = int(cfg["seed"] if seed is None else seed)
        self.epoch = 0
        tg = targets if targets is not None else read_table(self.data_dir / "targets.csv")
        ig = ignored if ignored is not None else read_table(self.data_dir / "ignored.csv")
        self.nodules = group_spheres(tg)
        self.ignored = group_spheres(ig)
        self.norm_mode = str(d.get("norm_mode", "zscore"))
        self.hu_window = tuple(float(v) for v in d.get("hu_window", HU_WINDOW))
        self.npy_cache = Path(npy_cache) if npy_cache else None
        self.manifest_files = read_manifest_files(self.data_dir) if self.npy_cache else None   # dict str nhẹ, fork an toàn

    def __len__(self) -> int:
        return len(self.scan_ids)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def rng(self, index: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, self.epoch, int(index)])

    def load_scan(self, scan_id: str) -> ScanVolume:
        """Cache `.npy` mmap (nếu bật và mục cache khớp khóa `.npz`), ngược lại giải nén `.npz` như cũ."""
        return load_scan_volume(self.data_dir / f"{scan_id}.npz", self.npy_cache, self.manifest_files)

    def load_volume(self, scan_id: str) -> np.ndarray:
        return self.load_scan(scan_id).vol_hu

    def sample_start(self, shape, nodules: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, int]:
        """Góc patch `(z, y, x)` và chỉ số nốt được chọn (`-1` = patch ngẫu nhiên)."""
        P = self.patch
        shape = np.asarray(shape)
        if len(nodules) and rng.random() < self.pos_fraction:
            k = int(rng.integers(len(nodules)))
            c, r = nodules[k, :3], float(nodules[k, 3])
            lim = max(0.0, (P - 1) / 2.0 - r - 1.0)                     # nốt vẫn nằm trọn trong patch
            s = np.clip(rng.uniform(-self.max_shift, self.max_shift, 3), -lim, lim)
            start = np.rint(c - ((P - 1) / 2.0 + s)).astype(np.int64)
            return start, k
        hi = np.maximum(shape - P, 0)
        return np.array([int(rng.integers(0, h + 1)) for h in hi], np.int64), -1

    def make_item(self, vol: np.ndarray, scan_id: str, start, rng: np.random.Generator | None = None,
                  stats: tuple[float, float] | None = None) -> dict[str, Any]:
        """`vol` = `vol_hu` (`int16`); `stats = (hu_mean, hu_std)` của khối phổi (bắt buộc khi `norm_mode = zscore`)."""
        P = self.patch
        start = np.asarray(start, np.int64)
        mean, std = stats if stats is not None else (None, None)
        img = normalize_volume(extract_window(vol, start, P), self.norm_mode, hu_mean=mean, hu_std=std,
                               hu_window=self.hu_window)[None]
        x = np.concatenate([img, coord_maps(start, vol.shape, P)]) if self.coord else img
        nod = self.nodules.get(scan_id, np.zeros((0, 4)))
        ign = self.ignored.get(scan_id, np.zeros((0, 4)))
        rel = nod.copy()
        rel[:, :3] -= start
        inside = np.all((rel[:, :3] >= -0.5) & (rel[:, :3] < P - 0.5), axis=1) if len(rel) else np.zeros(0, bool)
        pos = rel[inside]
        touch = rel[~inside]
        if len(touch):   # tâm ngoài patch nhưng cầu chạm patch → bỏ qua (không ép làm âm)
            gap = np.maximum(np.maximum(-0.5 - touch[:, :3], touch[:, :3] - (P - 0.5)), 0.0)
            touch = touch[np.sqrt((gap ** 2).sum(1)) <= touch[:, 3]]
        ig_rel = ign.copy()
        if len(ig_rel):
            ig_rel[:, :3] -= start
        if self.augment and rng is not None:
            flips, k = augment_ops(rng)
            x, (pos, touch, ig_rel) = apply_augment(x, [pos, touch, ig_rel], flips, k, P)
        ignore_all = np.concatenate([touch.reshape(-1, 4), ig_rel.reshape(-1, 4)])
        item: dict[str, Any] = {"image": x.astype(np.float32), "scan_id": scan_id, "start": start,
                                "n_nodules": np.int64(len(pos))}
        for R in self.strides:
            t = assign_targets((P // R,) * 3, R, pos, ignore_all, **self.label_kw)
            item[f"label_s{R}"] = t["label"]
            item[f"offset_s{R}"] = t["offset"]
            item[f"radius_s{R}"] = t["radius"]
            item[f"center_s{R}"] = t["center"]
        item["nodules"] = np.zeros((8, 4), np.float32)          # tối đa 8 nốt/patch cho kiểm tra overfit / log
        item["nodules"][: min(8, len(pos))] = pos[:8]
        return item

    def __getitem__(self, index: int) -> dict[str, Any]:
        sid = self.scan_ids[int(index)]
        rng = self.rng(index)
        sc = self.load_scan(sid)
        start, _ = self.sample_start(sc.vol_hu.shape, self.nodules.get(sid, np.zeros((0, 4))), rng)
        item = self.make_item(sc.vol_hu, sid, start, rng, (sc.hu_mean, sc.hu_std))   # extract_window trả bản sao
        del sc                                                                         # đóng mmap ngay
        return item
