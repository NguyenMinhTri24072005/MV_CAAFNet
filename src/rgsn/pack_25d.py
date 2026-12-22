"""Phase 20 — đóng gói khối con 2.5D thành `{train,val,test}.h5` + `manifest.json` SHA-256 + ảnh QC (SPECS §20.2).

    uv run python -X utf8 -m src.rgsn.pack_25d --interim-dir data/interim_25d/luna16 --splits data/splits/luna16.json \
        --out-dir data/processed_25d/luna16 --ref-interim-dir data/interim/luna16

Mỗi `<split>.h5`:
- `/nodules/<nodule_id>/{hu, votes, other}` — khối con của từng nốt, `gzip=4` (định nghĩa ở `preprocess_25d`).
- `/index/<cột>` — bảng chỉ mục từng lát dương, sắp theo `patch_id` (cùng thứ tự với `.h5` của Phase 5).

`manifest.json` cùng định dạng với `pack_h5` nên kiểm bằng chính `verify_manifest` đã đóng băng. Dữ liệu chưa đủ split (chạy
`--limit`, hoặc còn scan lỗi) bị từ chối, trừ khi có `--allow-partial`.

QC (`<qc-dir>/<dataset>_qc.json`, `<dataset>_samples.png`): Dice khứ hồi 3D theo dải kích thước (đối chiếu Phép đo 1), và khi có
`--ref-interim-dir` thì so từng bit ô `64×64` cắt từ khối con với `patches_hu.npy` / `masks.npy` của Phase 5.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

from src.data.ct_utils import save_csv_atomic, save_json_atomic
from src.data.pack_h5 import MANIFEST, _copy_atomic, sha256_file, verify_manifest
from src.rgsn.preprocess_25d import INDEX_COLUMNS, INDEX_DTYPES, SPLITS, load_split_lock, merge_index, summarize
from src.rgsn.sampling_25d import (
    consensus_mask,
    gaussian_prior,
    make_box,
    roundtrip_mask,
    sample_stack,
    sample_votes,
    soft_target,
)
from src.utils import git_commit, progress_iter

BLOCK_NAMES = ("hu", "votes", "other")
SIZE_BANDS = ((0.0, 4.0), (4.0, 6.0), (6.0, 10.0), (10.0, 20.0), (20.0, float("inf")))   # đường kính mm (Phép đo 1)


# ---------------------------------------------------------------------------
# Ghi / đọc
# ---------------------------------------------------------------------------
def iter_blocks(interim_dir: str | Path, index: pd.DataFrame) -> Iterator[tuple[str, dict[str, np.ndarray]]]:
    """`(nodule_id, {hu, votes, other})`, mở mỗi `blocks.npz` đúng một lần."""
    nodules = index.drop_duplicates("nodule_id")
    for uid, grp in nodules.groupby("series_uid", sort=True):
        with np.load(Path(interim_dir) / "by_scan" / str(uid) / "blocks.npz") as npz:
            for row in grp.itertuples(index=False):
                yield row.nodule_id, {k: npz[f"n{int(row.nodule_idx):02d}_{k}"] for k in BLOCK_NAMES}


def check_block(block: dict[str, np.ndarray], rows: pd.DataFrame) -> None:
    """Khối phải khớp chỉ mục: kích thước, số phiếu, diện tích đồng thuận từng lát."""
    r0 = rows.iloc[0]
    n, s, raters = len(block["votes"]), int(r0["s_crop"]), int(r0["num_raters"])
    ok = (block["hu"].shape == (n + 2, s, s) and block["votes"].shape == block["other"].shape == (n, s, s)
          and block["hu"].dtype == np.int16 and int(block["votes"].max()) <= raters
          and rows["local_k"].between(0, n - 1).all()
          and np.array_equal(consensus_mask(block["votes"][rows["local_k"].to_numpy()], raters).sum(axis=(1, 2)),
                             rows["area_px"].to_numpy()))
    if not ok:
        raise ValueError(f"{r0['nodule_id']}: khối con không khớp index.csv")


def write_split(path: str | Path, interim_dir: str | Path, index: pd.DataFrame, attrs: dict[str, Any]) -> dict[str, int]:
    import h5py

    path = Path(path)
    tmp = path.with_name(f"{path.name}.tmp")
    str_dt = h5py.string_dtype("utf-8")
    rows_of = dict(iter(index.groupby("nodule_id")))
    try:
        with h5py.File(tmp, "w") as h5:
            grp = h5.create_group("nodules")
            blocks = iter_blocks(interim_dir, index)
            for nid, block in progress_iter(blocks, total=len(rows_of), desc=f"Đóng gói {path.stem}", unit="nốt"):
                check_block(block, rows_of[nid])
                g = grp.create_group(nid)
                for name, arr in block.items():
                    g.create_dataset(name, data=arr, compression="gzip", compression_opts=4, chunks=(1, *arr.shape[1:]))
            idx = h5.create_group("index")
            for col in INDEX_COLUMNS:
                if col in INDEX_DTYPES:
                    data = np.array(index[col].astype(str).tolist(), dtype=object)
                    idx.create_dataset(col, data=data, dtype=str_dt)
                else:
                    idx.create_dataset(col, data=index[col].to_numpy())
            for key, value in {**attrs, "n_patches": len(index), "n_nodules": len(rows_of)}.items():
                h5.attrs[key] = value
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return {"n": len(index), "n_nodules": len(rows_of)}


def read_index(h5) -> pd.DataFrame:
    """Bảng chỉ mục của một `.h5` đang mở."""
    g = h5["index"]
    return pd.DataFrame({c: (g[c].asstr()[:] if c in INDEX_DTYPES else g[c][:]) for c in INDEX_COLUMNS})


def read_block(h5, nodule_id: str) -> dict[str, np.ndarray]:
    g = h5["nodules"][nodule_id]
    return {k: g[k][:] for k in BLOCK_NAMES}


# ---------------------------------------------------------------------------
# QC
# ---------------------------------------------------------------------------
def local_box(row, r_hat: float | None):
    """Hộp cắt quanh tâm thật của nốt, trong hệ tọa độ của khối con."""
    return make_box(row.cy_3d, row.cx_3d, (row.sy, row.sx), r_hat).shifted(-row.crop_y0, -row.crop_x0)


def roundtrip_dice(block: dict[str, np.ndarray], row) -> float:
    """Dice 3D giữa mặt nạ đồng thuận và bản khứ hồi qua lưới `64×64` với `r̂ = r_gt`."""
    box = local_box(row, row.r_gt_mm)
    gt = consensus_mask(block["votes"], row.num_raters)
    rec = np.stack([roundtrip_mask(m, box) for m in gt])
    return 2.0 * float((gt & rec).sum()) / float(gt.sum() + rec.sum())


def compare_reference(block: dict[str, np.ndarray], rows: pd.DataFrame, ref: dict[str, Any]) -> int:
    """Số lát có ô `64×64` (HU + mặt nạ gồm nốt khác) trùng từng bit với interim Phase 5."""
    n_ok = 0
    for row in rows.itertuples(index=False):
        i = ref["row_of"].get(row.patch_id)
        if i is None:
            continue
        cy, cx = int(round(row.cy_3d)) - row.crop_y0, int(round(row.cx_3d)) - row.crop_x0
        win = (slice(cy - 32, cy + 32), slice(cx - 32, cx + 32))
        mask = consensus_mask(block["votes"][row.local_k], row.num_raters) | block["other"][row.local_k]
        n_ok += bool(np.array_equal(block["hu"][row.local_k + 1][win], ref["hu"][i])
                     and np.array_equal(mask[win], ref["masks"][i]))
    return n_ok


def load_reference(ref_dir: str | Path) -> dict[str, Any]:
    d = Path(ref_dir)
    ids = pd.read_csv(d / "patches.csv", usecols=["patch_id"], dtype=str)["patch_id"]
    return {"row_of": {p: i for i, p in enumerate(ids)}, "hu": np.load(d / "patches_hu.npy", mmap_mode="r"),
            "masks": np.load(d / "masks.npy", mmap_mode="r")}


def pick_samples(nodules: pd.DataFrame, n: int) -> list[str]:
    """`n` nốt cách đều theo thứ hạng kích thước (tất định)."""
    order = nodules.sort_values(["r_gt_mm", "nodule_id"])["nodule_id"].tolist()
    return [order[i] for i in np.unique(np.linspace(0, len(order) - 1, min(n, len(order))).round().astype(int))]


def save_qc_figure(path: str | Path, samples: list[tuple[Any, dict[str, np.ndarray]]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = ["Khối con ≥ 112 mm: đồng thuận + hộp L", "Lát z sau chuẩn hóa tỷ lệ (64×64)", "Kênh tiên nghiệm P",
              "Nhãn mềm t trên lưới 64×64"]
    fig, axes = plt.subplots(len(samples), 4, figsize=(13, 3.3 * len(samples)), squeeze=False, layout="constrained")
    for axs, (row, block) in zip(axes, samples):
        box = local_box(row, row.r_gt_mm)
        k = int(row.local_k)
        gt = consensus_mask(block["votes"][k], row.num_raters)
        x = sample_stack(block["hu"][k:k + 3], box)
        axs[0].imshow(block["hu"][k + 1], cmap="gray", vmin=-1000, vmax=400)
        axs[0].contour(gt, levels=[0.5], colors="#eb6834", linewidths=1)
        hy, hx = box.side_mm / box.sy / 2, box.side_mm / box.sx / 2
        axs[0].add_patch(plt.Rectangle((box.cx - hx, box.cy - hy), 2 * hx, 2 * hy, fill=False, ec="#2a78d6", lw=1.2))
        axs[1].imshow(x[1], cmap="gray", vmin=0, vmax=1)
        t = soft_target(sample_votes(block["votes"][k], row.num_raters, box), row.num_raters)
        if (t > 0.5).any():
            axs[1].contour(t > 0.5, levels=[0.5], colors="#eb6834", linewidths=1)
        axs[2].imshow(gaussian_prior(box, row.r_gt_mm, row.dz_mm), cmap="Blues", vmin=0, vmax=1)
        axs[3].imshow(t, cmap="Blues", vmin=0, vmax=1)
        axs[0].set_ylabel(f"{row.nodule_id}\nd = {2 * row.r_gt_mm:.1f} mm, R = {row.num_raters}\nz = {row.z}, "
                          f"Δz = {row.dz_mm:+.1f} mm, L = {box.side_mm:.0f} mm", fontsize=8)
        for ax in axs:
            ax.set_xticks([])
            ax.set_yticks([])
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=9)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run_qc(interim_dir, index: pd.DataFrame, dataset: str, qc_dir, ref_dir=None, n_samples: int = 8) -> dict[str, Any]:
    qc_dir = Path(qc_dir)
    ref = load_reference(ref_dir) if ref_dir else None
    rows_of = dict(iter(index.groupby("nodule_id")))
    nodules = index.drop_duplicates("nodule_id")
    chosen = set(pick_samples(nodules, n_samples))
    recs, samples, n_ok = [], [], 0
    for nid, block in progress_iter(iter_blocks(interim_dir, index), total=len(rows_of), desc="QC", unit="nốt"):
        rows = rows_of[nid]
        first = next(rows.itertuples(index=False))
        recs.append({"split": first.split, "diameter_mm": 2 * first.r_gt_mm, "dice": roundtrip_dice(block, first)})
        if ref:
            n_ok += compare_reference(block, rows, ref)
        if nid in chosen:
            samples.append((next(rows.sort_values("area_px", ascending=False).itertuples(index=False)), block))
    df = pd.DataFrame(recs)

    def stats(d: pd.DataFrame) -> dict[str, Any]:
        v = 100.0 * d["dice"].to_numpy()
        return {"n": int(len(v)), "mean": float(v.mean()) if len(v) else None,
                "p5": float(np.percentile(v, 5)) if len(v) else None}

    out: dict[str, Any] = {
        "dataset": dataset,
        "roundtrip_dice_pct": {"all": stats(df), "per_split": {s: stats(df[df["split"] == s]) for s in SPLITS},
                               "per_diameter_mm": {f"{lo:g}-{hi:g}": stats(df[(df["diameter_mm"] >= lo) & (df["diameter_mm"] < hi)])
                                                   for lo, hi in SIZE_BANDS}},
        "reference_phase5": {"dir": str(ref_dir), "n_compared": int(len(index)), "n_bit_exact": n_ok,
                             "all_ok": n_ok == len(index)} if ref else None,
    }
    samples.sort(key=lambda t: t[0].r_gt_mm)
    save_qc_figure(qc_dir / f"{dataset}_samples.png", samples)
    save_json_atomic(qc_dir / f"{dataset}_qc.json", out)
    return out


# ---------------------------------------------------------------------------
def pack(interim_dir, splits_path, out_dir, qc_dir=None, ref_dir=None, allow_partial: bool = False,
         n_samples: int = 8) -> dict[str, Any]:
    interim_dir, splits_path, out_dir = Path(interim_dir), Path(splits_path), Path(out_dir)
    lock = load_split_lock(splits_path)
    index, summaries = merge_index(interim_dir, lock)
    summary = summarize(index, summaries, lock)
    if not len(index):
        raise RuntimeError(f"{interim_dir}: chưa có lát nào — chạy preprocess_25d trước")
    if any(summary["patient_overlap"].values()):
        raise RuntimeError(f"trùng bệnh nhân giữa các tập: {summary['patient_overlap']}")
    if not summary["complete"] and not allow_partial:
        raise RuntimeError(
            f"mới có {summary['n_patches']} + {summary['excluded_r_gt_4']['n_patches']} (loại) / "
            f"{summary['split_patches_total']} lát của split — chạy tiếp preprocess_25d, hoặc thêm --allow-partial để thử")
    qc = run_qc(interim_dir, index, lock.dataset, qc_dir, ref_dir, n_samples) if qc_dir else None
    if qc and qc["reference_phase5"] and not qc["reference_phase5"]["all_ok"]:
        raise RuntimeError(f"khối con lệch Phase 5: {qc['reference_phase5']}")
    out_dir.mkdir(parents=True, exist_ok=True)
    created, commit = time.strftime("%Y-%m-%dT%H:%M:%S"), git_commit()
    files: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        part = index[index["split"] == split].reset_index(drop=True)
        attrs = {"dataset": lock.dataset, "split": split, "splits_sha256": lock.sha256, "created": created,
                 "git_commit": commit, "complete": summary["complete"]}
        files[f"{split}.h5"] = write_split(out_dir / f"{split}.h5", interim_dir, part, attrs)
    save_csv_atomic(out_dir / "index.csv", index)
    _copy_atomic(splits_path, out_dir / f"{lock.dataset}.json")
    files["index.csv"], files[f"{lock.dataset}.json"] = {"n": len(index)}, {"n": None}
    for name, info in files.items():
        info["sha256"], info["bytes"] = sha256_file(out_dir / name), (out_dir / name).stat().st_size
    manifest = {"dataset": lock.dataset, "created": created, "git_commit": commit, "splits_sha256": lock.sha256,
                "summary": summary, "qc": qc, "files": files}
    save_json_atomic(out_dir / MANIFEST, manifest)
    bad = verify_manifest(out_dir)
    if bad:
        raise RuntimeError(f"manifest không khớp ngay sau khi ghi: {bad}")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Đóng gói khối con 2.5D thành .h5 + manifest + QC (SPECS §20.2)")
    p.add_argument("--interim-dir", required=True, help="Thư mục của preprocess_25d (có by_scan/)")
    p.add_argument("--splits", required=True, help="Split đã khóa, ví dụ data/splits/luna16.json")
    p.add_argument("--out-dir", required=True, help="Nơi ghi {train,val,test}.h5, ví dụ data/processed_25d/luna16")
    p.add_argument("--qc-dir", default="reports/rgsn/qc", help="Nơi ghi ảnh và số liệu QC")
    p.add_argument("--ref-interim-dir", default=None, help="Interim Phase 5 cùng bộ dữ liệu, để so từng bit ô 64×64")
    p.add_argument("--qc-samples", type=int, default=8, help="Số nốt trong ảnh QC")
    p.add_argument("--allow-partial", action="store_true", help="Cho phép đóng gói khi chưa đủ split (chạy thử)")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    m = pack(a.interim_dir, a.splits, a.out_dir, a.qc_dir, a.ref_interim_dir, a.allow_partial, a.qc_samples)
    rt, ref = m["qc"]["roundtrip_dice_pct"]["all"], m["qc"]["reference_phase5"]
    counts = {k: v["n"] for k, v in m["files"].items() if k.endswith(".h5")}
    print(f"{m['dataset']}: {counts} lát → {a.out_dir}; manifest SHA-256 khớp; Dice khứ hồi {rt['mean']:.2f}% ({rt['n']} nốt)"
          + (f"; trùng Phase 5 {ref['n_bit_exact']}/{ref['n_compared']} lát" if ref else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
