"""Dữ liệu 2.5D tổng hợp đúng định dạng `.h5` của `src.rgsn.pack_25d` (không cần CT thật)."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from src.rgsn.preprocess_25d import INDEX_COLUMNS, INDEX_DTYPES, crop_size_px
from src.rgsn.sampling_25d import consensus_mask

LUNG, SOFT = -800, 40


def ball(shape, center, r_mm, spacing):
    grids = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    return sum(((g - c) * s) ** 2 for g, c, s in zip(grids, center, spacing)) <= r_mm ** 2


def make_nodule(k: int, radius: float, raters: int = 4, spacing=(1.25, 0.7, 0.7), with_other: bool = False,
                split: str = "train", rng=None):
    """Một nốt cầu: `(khối con, các dòng index)`; bác sĩ thứ `j` khoanh bán kính `radius + 0,5·(j − (R−1)/2)` mm."""
    rng = rng or np.random.default_rng(k)
    sz, sy, sx = spacing
    s = crop_size_px(sy, sx)
    zc = int(np.ceil((radius + 1.5) / sz)) + 1
    nz = 2 * zc + 1
    cy, cx = s // 2 + rng.uniform(-0.4, 0.4), s // 2 + rng.uniform(-0.4, 0.4)
    raw = sum(ball((nz, s, s), (zc, cy, cx), radius + 0.5 * (j - (raters - 1) / 2), spacing).astype(np.uint8)
              for j in range(raters))
    cons = consensus_mask(raw, raters)
    zs = np.flatnonzero(cons.any(axis=(1, 2)))
    z0, z1 = int(zs[0]), int(zs[-1])
    other = np.zeros_like(raw)
    if with_other:
        other = ball((nz, s, s), (zc, cy, cx + 18.0), 3.0, spacing).astype(np.uint8)
    hu = np.where(cons | other > 0, SOFT, LUNG) + rng.normal(0, 15, (nz, s, s))
    block = {"hu": np.rint(hu[z0 - 1:z1 + 2]).astype(np.int16), "votes": raw[z0:z1 + 1], "other": other[z0:z1 + 1]}
    y0, x0 = 100, 140                                          # vị trí khối con trong lát gốc
    pat, nid = f"LIDC-IDRI-{k:04d}", f"LIDC-IDRI-{k:04d}_s00_n00"
    rows = []
    for lk, z in enumerate(range(z0, z1 + 1)):
        rows.append({
            "patch_id": f"{nid}_z{z:03d}", "nodule_id": nid, "patient_id": pat, "series_uid": f"1.2.{k}", "scan_idx": 0,
            "nodule_idx": 0, "split": split, "z": z, "local_k": lk, "cz_3d": float(zc), "cy_3d": cy + y0, "cx_3d": cx + x0,
            "sz": sz, "sy": sy, "sx": sx, "dz_mm": (z - zc) * sz, "r_gt_mm": radius, "num_raters": raters,
            "crop_y0": y0, "crop_x0": x0, "s_crop": s, "area_px": int(cons[z].sum()), "diameter_3d_mm": 2 * radius,
            "diameter_2d_mm": 2 * radius})
    return block, rows


def write_h5(path: Path, nodules, split: str = "train", dataset: str = "luna16") -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    index = pd.DataFrame([r for _, rows in nodules for r in rows]).sort_values("patch_id").reset_index(drop=True)
    str_dt = h5py.string_dtype("utf-8")
    with h5py.File(path, "w") as h5:
        for block, rows in nodules:
            g = h5.create_group(f"nodules/{rows[0]['nodule_id']}")
            for name, arr in block.items():
                g.create_dataset(name, data=arr)
        for col in INDEX_COLUMNS:
            if col in INDEX_DTYPES:
                h5.create_dataset(f"index/{col}", data=index[col].astype(str).tolist(), dtype=str_dt)
            else:
                h5.create_dataset(f"index/{col}", data=index[col].to_numpy())
        h5.attrs.update({"dataset": dataset, "split": split, "splits_sha256": "0" * 64, "complete": True})
    return index


def write_dataset(root: Path, dataset: str = "luna16", sizes=((2.5, 4.0, 7.0), (3.0, 12.0), (5.0, 9.0))) -> Path:
    """`<root>/<dataset>/{train,val,test}.h5`; nốt cuối của mỗi tập có nốt khác nằm cạnh."""
    k = 1
    for split, radii in zip(("train", "val", "test"), sizes):
        nods = []
        for j, r in enumerate(radii):
            nods.append(make_nodule(k, r, raters=(4, 3, 1)[j % 3], with_other=j == len(radii) - 1, split=split))
            k += 1
        write_h5(root / dataset / f"{split}.h5", nods, split, dataset)
    return root
