"""Phase 20 — trích khối con cửa sổ rộng `≥ 112 mm` ở spacing gốc + phiếu bác sĩ `votes` (SPECS §20.2).

    uv run python -X utf8 -m src.rgsn.preprocess_25d --dataset luna16 --raw-dir D:/.../LUNA16 --lidc-dir D:/.../LIDC-IDRI
    uv run python -X utf8 -m src.rgsn.preprocess_25d --dataset lidc --raw-dir D:/.../LIDC-IDRI

- Đọc CT + DICOM-SEG gốc bằng đúng các hàm đã đóng băng của `preprocess_lidc` / `preprocess_luna16` (chỉ import).
- **Khóa theo `data/splits/<ds>.json`**: chỉ xử lý scan, nốt và lát có `patch_id` trong `train`/`val`/`test`. Tập nốt dựng
  lại từ dữ liệu gốc phải trùng tập nốt của split, nếu không scan đó bị báo lỗi (`split_mismatch`).
- Scan không có nốt nào trong split không được mở. Cụm có `R > 4` (gộp lỗi) bị loại; `R` biết từ `seg_index.csv` nên scan
  chỉ có cụm loại cũng không phải đọc CT.
- Mỗi scan ghi `<out>/by_scan/<series_uid>/{blocks.npz, index.csv, summary.json, _DONE}`, resume theo `_DONE`. Bước gộp
  ghi `<out>/{index.csv, errors.csv, preprocess_25d_summary.json}`.

Khối của một nốt (`n<idx>_*` trong `blocks.npz`), với `z_min..z_max` là dải lát có mặt nạ đồng thuận:
- `hu`    int16 `(Z_nod + 2, S, S)`: lát `clip(z, 0, Z−1)` với `z = z_min−1 .. z_max+1`; `S = 2·⌈56 / min(sy, sx)⌉`; cắt đáy
  −1000 HU như Phase 5, ngoài ảnh −1000.
- `votes` uint8 `(Z_nod, S, S)`: số phiếu `0..R` của chính cụm này.
- `other` uint8 `(Z_nod, S, S)`: mặt nạ đồng thuận của các nốt khác trong scan. Phase 5 tính chúng là dương
  (`include_other_nodules`), nên giữ lại để bước huấn luyện chọn được cách xử lý và để đối chiếu từng bit với Phase 5.

`index.csv` mỗi dòng một lát dương; `local_k = z − z_min` nên `votes[local_k]` là nhãn và `hu[local_k : local_k + 3]` là chồng
`(z−1, z, z+1)`. Pixel gốc `(y, x)` nằm ở `(y − crop_y0, x − crop_x0)` trong khối.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage

from src.data import preprocess_lidc as LIDC
from src.data import preprocess_luna16 as LUNA
from src.data.ct_utils import (
    HU_FLOOR,
    StageError,
    compute_nodule_diameters,
    run_parallel,
    save_csv_atomic,
    save_json_atomic,
    save_npz_atomic,
    save_text_atomic,
)
from src.data.preprocess_lidc import DONE, consensus_threshold, group_clusters
from src.rgsn.sampling_25d import MAX_RATERS
from src.utils import load_config

PREPROC_25D_VERSION = 1
DATASETS = ("luna16", "lidc")
SPLITS = ("train", "val", "test")
HALF_WINDOW_MM = 56.0
PATCH_RE = re.compile(r"^(?P<pid>.+)_s(?P<scan>\d+)_n(?P<nod>\d+)_z(?P<z>\d+)$")
INDEX_COLUMNS = [
    "patch_id", "nodule_id", "patient_id", "series_uid", "scan_idx", "nodule_idx", "split", "z", "local_k",
    "cz_3d", "cy_3d", "cx_3d", "sz", "sy", "sx", "dz_mm", "r_gt_mm", "num_raters",
    "crop_y0", "crop_x0", "s_crop", "area_px", "diameter_3d_mm", "diameter_2d_mm",
]
INDEX_DTYPES = {"patch_id": str, "nodule_id": str, "patient_id": str, "series_uid": str, "split": str}


def parse_patch_id(patch_id: str) -> tuple[str, int, int, int]:
    """`<patient>_sNN_nNN_zNNN` → `(patient_id, scan_idx, nodule_idx, z)`."""
    m = PATCH_RE.match(patch_id)
    if not m:
        raise ValueError(f"patch_id không đúng dạng: {patch_id!r}")
    return m["pid"], int(m["scan"]), int(m["nod"]), int(m["z"])


def make_nodule_id(patient_id: str, scan_idx: int, nodule_idx: int) -> str:
    return f"{patient_id}_s{int(scan_idx):02d}_n{int(nodule_idx):02d}"


def crop_size_px(sy: float, sx: float) -> int:
    """`S = 2·⌈56 / min(sy, sx)⌉` → cửa sổ rộng ít nhất 112 mm theo cả hai trục."""
    return 2 * math.ceil(HALF_WINDOW_MM / min(float(sy), float(sx)) - 1e-9)


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
@dataclass
class SplitLock:
    """Nội dung split đã khóa: nốt và lát được phép dùng của từng scan."""

    dataset: str
    sha256: str
    split_of_patient: dict[str, str]
    wanted: dict[tuple[str, int], dict[int, set[int]]] = field(default_factory=dict)
    dropped: set[str] = field(default_factory=set)


def load_split_lock(path: str | Path) -> SplitLock:
    path = Path(path)
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    if data.get("mode") != "patient":
        raise ValueError(f"{path.name}: Phase 20 chỉ dùng split theo bệnh nhân, nhận mode={data.get('mode')!r}")
    split_of: dict[str, str] = {}
    wanted: dict[tuple[str, int], dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
    for split in SPLITS:
        for pid in data[split]:
            patient, scan, nod, z = parse_patch_id(str(pid))
            if split_of.setdefault(patient, split) != split:
                raise ValueError(f"{path.name}: bệnh nhân {patient} nằm ở cả {split_of[patient]} và {split}")
            wanted[(patient, scan)][nod].add(z)
    return SplitLock(path.stem, hashlib.sha256(raw).hexdigest(), split_of,
                     {k: dict(v) for k, v in wanted.items()}, {str(p) for p in data.get("dropped", [])})


# ---------------------------------------------------------------------------
# Đọc một scan
# ---------------------------------------------------------------------------
@dataclass
class Nodule:
    """Một cụm nốt trên lưới gốc; `votes` chỉ gồm các lát từ `z0` có ít nhất một phiếu."""

    nodule_idx: int
    nodule_key: str
    num_raters: int
    z0: int
    votes: np.ndarray
    diameter_mm: float = float("nan")
    diameter_3d_mm: float = float("nan")
    diameter_2d_mm: float = float("nan")

    @property
    def cmask(self) -> np.ndarray:
        return self.votes >= consensus_threshold(self.num_raters, 0.5)

    def center_zyx(self) -> tuple[float, float, float]:
        cz, cy, cx = ndimage.center_of_mass(self.cmask)
        return float(cz) + self.z0, float(cy), float(cx)

    def positive_slices(self) -> list[int]:
        return [int(k) + self.z0 for k in np.nonzero(self.cmask.any(axis=(1, 2)))[0]]


@dataclass
class Scan:
    hu: np.ndarray                                # int16 (Z, Y, X), HU gốc (chưa cắt đáy)
    spacing_zyx: tuple[float, float, float]
    nodules: list[Nodule]                         # mọi nốt Phase 5 giữ lại, kể cả R > 4
    n_empty: int = 0                              # cụm có mặt nạ đồng thuận rỗng


def _nodule(cl: dict, readers: list[dict[int, np.ndarray]], shape_yx: tuple[int, int]) -> Nodule | None:
    """Cộng phiếu (mỗi bác sĩ tối đa 1 phiếu/pixel) trên dải lát của cụm; `None` nếu đồng thuận rỗng."""
    zs = sorted({z for r in readers for z in r})
    if not zs:
        return None
    n = zs[-1] - zs[0] + 1
    shifted = [{z - zs[0]: m for z, m in r.items()} for r in readers]
    nod = Nodule(cl["nodule_idx"], cl["nodule_key"], len(readers), zs[0],
                 LIDC.votes_from_slices(shifted, (n, *shape_yx)))
    return nod if nod.cmask.any() else None


def _match_luna(nodules: list[Nodule], img, ann_rows: list[dict], series_uid: str) -> list[Nodule]:
    """Khớp `annotations.csv` bằng `match_clusters` đóng băng, trên khung bao chung của các cụm để không quét cả khối."""
    if not nodules:
        return []
    lo_z = min(n.z0 for n in nodules)
    hi_z = max(n.z0 + len(n.votes) for n in nodules)
    ys = [np.nonzero(n.votes.any(axis=(0, 2)))[0] for n in nodules]
    xs = [np.nonzero(n.votes.any(axis=(0, 1)))[0] for n in nodules]
    y0, y1 = min(int(a[0]) for a in ys), max(int(a[-1]) for a in ys) + 1
    x0, x1 = min(int(a[0]) for a in xs), max(int(a[-1]) for a in xs) + 1
    sub = LUNA.MhdGeometry(img.TransformContinuousIndexToPhysicalPoint((float(x0), float(y0), float(lo_z))),
                           img.GetSpacing(), img.GetDirection(), (x1 - x0, y1 - y0, hi_z - lo_z))
    clusters = []
    for n in nodules:
        cm = np.zeros((hi_z - lo_z, y1 - y0, x1 - x0), dtype=np.uint8)
        cm[n.z0 - lo_z:n.z0 - lo_z + len(n.votes)] = n.cmask[:, y0:y1, x0:x1]
        clusters.append({"cmask": cm, "nodule_key": n.nodule_key, "nodule_idx": n.nodule_idx})
    assign, _ = LUNA.match_clusters(clusters, sub, ann_rows, series_uid)
    kept = []
    for a, (pos, _dist) in sorted(assign.items()):
        nodules[pos].diameter_mm = float(ann_rows[a]["diameter_mm"])
        kept.append(nodules[pos])
    return kept


def read_scan(job: dict) -> Scan:
    """Đọc CT + mọi cụm SEG của scan, dựng lại đúng tập nốt của Phase 5."""
    clusters = group_clusters(job["seg_rows"])
    seg_root = Path(job["lidc_dir"])
    if job["dataset"] == "luna16":
        import SimpleITK as sitk

        img = sitk.ReadImage(str(Path(job["raw_dir"]) / job["mhd_rel_path"]))
        vol = sitk.GetArrayFromImage(img)
        sx, sy, sz = (float(v) for v in img.GetSpacing())

        def reader(rel: str) -> dict[int, np.ndarray]:
            return LUNA.luna_reader_slices(LIDC.read_seg_frames(seg_root / rel), img, vol.shape)[0]
    else:
        ct = LIDC.read_ct_series(Path(job["raw_dir"]) / job["ct_rel_dir"])
        vol, img = ct.vol_zyx, None
        sz, sy, sx = (float(v) for v in ct.spacing_zyx)

        def reader(rel: str) -> dict[int, np.ndarray]:
            return LIDC.lidc_reader_slices(LIDC.read_seg_frames(seg_root / rel), ct)

    raw = [_nodule(cl, [reader(r["seg_rel_path"]) for r in cl["rows"]], vol.shape[1:]) for cl in clusters]
    nodules = [n for n in raw if n is not None]
    n_empty = len(raw) - len(nodules)
    if job["dataset"] == "luna16":
        nodules = _match_luna(nodules, img, job["ann_rows"], job["series_uid"])
    for n in nodules:
        n.diameter_3d_mm, n.diameter_2d_mm = compute_nodule_diameters(n.cmask, (sz, sy, sx))
        if job["dataset"] == "lidc":
            n.diameter_mm = n.diameter_3d_mm
    hu = vol if vol.dtype == np.int16 else np.clip(np.rint(vol), -32768, 32767).astype(np.int16)
    return Scan(hu, (sz, sy, sx), sorted(nodules, key=lambda n: n.nodule_idx), n_empty)


# ---------------------------------------------------------------------------
# Khối con
# ---------------------------------------------------------------------------
def crop_planes(planes: np.ndarray, y0: int, x0: int, size: int, pad_value: int) -> np.ndarray:
    """Cắt ô `size × size` có góc trên-trái `(y0, x0)` trên mọi lát `(N, H, W)`; ngoài ảnh = `pad_value`."""
    n, h, w = planes.shape
    out = np.full((n, size, size), pad_value, dtype=planes.dtype)
    ya, yb, xa, xb = max(y0, 0), min(y0 + size, h), max(x0, 0), min(x0 + size, w)
    if ya < yb and xa < xb:
        out[:, ya - y0:yb - y0, xa - x0:xb - x0] = planes[:, ya:yb, xa:xb]
    return out


def _planes(nod: Nodule, arr: np.ndarray, zs: range, shape_yx: tuple[int, int]) -> np.ndarray:
    """Lấy các lát `zs` của mảng theo cụm (`arr` bắt đầu ở `nod.z0`); lát ngoài dải cụm = 0."""
    out = np.zeros((len(zs), *shape_yx), dtype=np.uint8)
    for i, z in enumerate(zs):
        if 0 <= z - nod.z0 < len(arr):
            out[i] = arr[z - nod.z0]
    return out


def nodule_block(scan: Scan, nod: Nodule) -> dict[str, Any]:
    """Khối `hu`/`votes`/`other` của một nốt kèm hình học cắt."""
    nz, h, w = scan.hu.shape
    sz, sy, sx = scan.spacing_zyx
    size = crop_size_px(sy, sx)
    cz, cy, cx = nod.center_zyx()
    y0, x0 = int(round(cy)) - size // 2, int(round(cx)) - size // 2
    pos = nod.positive_slices()
    zs = range(pos[0], pos[-1] + 1)
    hu_idx = [min(max(z, 0), nz - 1) for z in range(zs[0] - 1, zs[-1] + 2)]
    hu = np.maximum(scan.hu[hu_idx], np.int16(HU_FLOOR))
    other = np.zeros((len(zs), h, w), dtype=np.uint8)
    for o in scan.nodules:
        if o is not nod:
            other |= _planes(o, o.cmask, zs, (h, w))
    votes = _planes(nod, nod.votes, zs, (h, w))
    return {
        "hu": crop_planes(hu, y0, x0, size, int(HU_FLOOR)),
        "votes": crop_planes(votes, y0, x0, size, 0),
        "other": crop_planes(other, y0, x0, size, 0),
        "z_min": zs[0], "positive": pos, "center": (cz, cy, cx), "crop_y0": y0, "crop_x0": x0, "s_crop": size,
    }


def index_rows(job: dict, scan: Scan, nod: Nodule, block: dict, wanted_z: set[int]) -> list[dict]:
    sz, sy, sx = scan.spacing_zyx
    cz, cy, cx = block["center"]
    nid = make_nodule_id(job["patient_id"], job["scan_idx"], nod.nodule_idx)
    need = consensus_threshold(nod.num_raters, 0.5)
    rows = []
    for z in sorted(wanted_z):
        k = z - block["z_min"]
        rows.append({
            "patch_id": f"{nid}_z{z:03d}", "nodule_id": nid, "patient_id": job["patient_id"],
            "series_uid": job["series_uid"], "scan_idx": int(job["scan_idx"]), "nodule_idx": nod.nodule_idx,
            "split": job["split"], "z": z, "local_k": k, "cz_3d": cz, "cy_3d": cy, "cx_3d": cx,
            "sz": sz, "sy": sy, "sx": sx, "dz_mm": (z - cz) * sz, "r_gt_mm": nod.diameter_mm / 2.0,
            "num_raters": nod.num_raters, "crop_y0": block["crop_y0"], "crop_x0": block["crop_x0"],
            "s_crop": block["s_crop"], "area_px": int((block["votes"][k] >= need).sum()),
            "diameter_3d_mm": nod.diameter_3d_mm, "diameter_2d_mm": nod.diameter_2d_mm,
        })
    return rows


def excluded_nodules(job: dict) -> list[dict]:
    """Cụm của split có `R > 4` (biết trước khi đọc CT)."""
    out = []
    for cl in group_clusters(job["seg_rows"]):
        idx, r = cl["nodule_idx"], len(cl["rows"])
        if idx in job["wanted"] and r > MAX_RATERS:
            out.append({"nodule_id": make_nodule_id(job["patient_id"], job["scan_idx"], idx),
                        "nodule_key": cl["nodule_key"], "num_raters": r, "split": job["split"],
                        "n_patches": len(job["wanted"][idx])})
    return out


def check_against_split(job: dict, scan: Scan) -> None:
    """Tập nốt và lát dương dựng lại từ dữ liệu gốc phải trùng split (cộng các patch `dropped` của split)."""
    got = {(n.nodule_idx, z) for n in scan.nodules for z in n.positive_slices()}
    want = {(idx, z) for idx, zs in job["wanted"].items() for z in zs}
    dropped = {parse_patch_id(p)[2:] for p in job["dropped"]}
    if got != want | dropped:
        raise StageError("split_mismatch", f"thiếu {sorted(want - got)[:5]}, thừa {sorted(got - want - dropped)[:5]}")


def process_scan(job: dict) -> dict:
    t0 = time.time()
    scan_dir = Path(job["scan_dir"])
    excluded = excluded_nodules(job)
    bad = {parse_patch_id(e["nodule_id"] + "_z000")[2] for e in excluded}
    keep = {idx: zs for idx, zs in job["wanted"].items() if idx not in bad}
    summary: dict[str, Any] = {
        "preproc_25d_version": PREPROC_25D_VERSION, "splits_sha256": job["splits_sha256"], "dataset": job["dataset"],
        "series_uid": job["series_uid"], "patient_id": job["patient_id"], "scan_idx": int(job["scan_idx"]),
        "split": job["split"], "excluded": excluded, "ct_opened": bool(keep), "n_nodules": 0, "n_patches": 0,
    }
    arrays: dict[str, np.ndarray] = {}
    rows: list[dict] = []
    if keep:
        scan = read_scan(job)
        check_against_split(job, scan)
        for nod in scan.nodules:
            if nod.nodule_idx not in keep:
                continue
            block = nodule_block(scan, nod)
            for name in ("hu", "votes", "other"):
                arrays[f"n{nod.nodule_idx:02d}_{name}"] = block[name]
            rows += index_rows(job, scan, nod, block, keep[nod.nodule_idx])
        summary.update(shape_zyx=list(scan.hu.shape), spacing_zyx=[round(v, 6) for v in scan.spacing_zyx],
                       n_empty_consensus=scan.n_empty)
    summary.update(n_nodules=len(arrays) // 3, n_patches=len(rows), seconds=round(time.time() - t0, 2))
    scan_dir.mkdir(parents=True, exist_ok=True)
    (scan_dir / DONE).unlink(missing_ok=True)
    if rows:
        save_npz_atomic(scan_dir / "blocks.npz", **arrays)
    save_csv_atomic(scan_dir / "index.csv", rows, columns=INDEX_COLUMNS)
    save_json_atomic(scan_dir / "summary.json", summary)
    save_text_atomic(scan_dir / DONE, "")
    return summary


# ---------------------------------------------------------------------------
# Danh sách việc & gộp
# ---------------------------------------------------------------------------
def build_jobs(dataset: str, raw_dir, lidc_dir, index_dir, lock: SplitLock, out_dir, cfg: dict,
               limit: int | None = None, splits: tuple[str, ...] = SPLITS) -> list[dict]:
    """Mỗi scan có ít nhất một nốt trong split là một việc. `limit` lấy xen kẽ train/val/test để bản thử đủ 3 tập."""
    if dataset == "luna16":
        base = LUNA.build_jobs(index_dir, raw_dir, lidc_dir, out_dir, cfg, None)
    else:
        base = LIDC.build_jobs(index_dir, raw_dir, out_dir, cfg, None)
    by_split: dict[str, list[dict]] = {s: [] for s in splits}
    found = set()
    for job in base:
        key = (job["patient_id"], int(job["scan_idx"]))
        split = lock.split_of_patient.get(key[0])
        if key not in lock.wanted or split not in by_split:
            continue
        found.add(key)
        prefix = f"{key[0]}_s{key[1]:02d}_"
        by_split[split].append({**job, "dataset": dataset, "lidc_dir": str(lidc_dir), "split": split,
                                "wanted": lock.wanted[key], "splits_sha256": lock.sha256,
                                "dropped": sorted(p for p in lock.dropped if p.startswith(prefix))})
    missing = {k for k in lock.wanted if lock.split_of_patient[k[0]] in by_split} - found
    if missing:
        raise KeyError(f"{len(missing)} scan của split không có trong chỉ mục, ví dụ {sorted(missing)[:3]}")
    ranked = [(i, SPLITS.index(s), j) for s, jobs in by_split.items() for i, j in enumerate(jobs)]
    jobs = [j for _, _, j in sorted(ranked, key=lambda t: t[:2])]
    return jobs[:int(limit)] if limit else jobs


def merge_index(out_dir: str | Path, lock: SplitLock) -> tuple[pd.DataFrame, list[dict]]:
    """Gộp `index.csv` của mọi scan `_DONE`; từ chối kết quả sinh từ split hoặc phiên bản mã khác."""
    out_dir = Path(out_dir)
    by_scan = out_dir / "by_scan"
    parts, summaries = [], []
    for d in sorted(p for p in by_scan.iterdir() if (p / DONE).exists()) if by_scan.is_dir() else []:
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        if s["splits_sha256"] != lock.sha256 or s["preproc_25d_version"] != PREPROC_25D_VERSION:
            raise RuntimeError(f"{d}: sinh từ split hoặc phiên bản mã khác — chuyển thư mục này đi rồi chạy lại")
        summaries.append(s)
        if s["n_patches"]:
            parts.append(pd.read_csv(d / "index.csv", dtype=INDEX_DTYPES))
    index = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=INDEX_COLUMNS)
    index = index.sort_values("patch_id", kind="stable").reset_index(drop=True)
    if index["patch_id"].duplicated().any():
        raise RuntimeError("index.csv có patch_id trùng lặp")
    save_csv_atomic(out_dir / "index.csv", index)
    return index, summaries


def summarize(index: pd.DataFrame, summaries: list[dict], lock: SplitLock) -> dict[str, Any]:
    excluded = sorted((e for s in summaries for e in s["excluded"]), key=lambda e: e["nodule_id"])
    patients = {s: set(index.loc[index["split"] == s, "patient_id"]) for s in SPLITS}
    n_split = sum(len(z) for nods in lock.wanted.values() for z in nods.values())
    n_excl = sum(e["n_patches"] for e in excluded)
    return {
        "n_scans_done": len(summaries),
        "n_scans_ct_opened": sum(bool(s["ct_opened"]) for s in summaries),
        "n_nodules": int(index["nodule_id"].nunique()),
        "n_patches": int(len(index)),
        "per_split": {s: {"n_patients": len(patients[s]),
                          "n_nodules": int(index.loc[index["split"] == s, "nodule_id"].nunique()),
                          "n_patches": int((index["split"] == s).sum())} for s in SPLITS},
        "num_raters_nodules": {str(k): int(v) for k, v in sorted(
            Counter(index.drop_duplicates("nodule_id")["num_raters"].tolist()).items())},
        "patient_overlap": {f"{a}_{b}": len(patients[a] & patients[b])
                            for a, b in (("train", "val"), ("train", "test"), ("val", "test"))},
        "excluded_r_gt_4": {"n_clusters": len(excluded), "n_patches": n_excl, "clusters": excluded},
        "split_patches_total": n_split,
        "complete": len(index) + n_excl == n_split,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Trích khối con 2.5D cửa sổ rộng + phiếu bác sĩ (SPECS §20.2)")
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--raw-dir", required=True, help="Thư mục CT gốc: LUNA16 (.mhd) hoặc LIDC-IDRI (DICOM)")
    p.add_argument("--lidc-dir", default=None, help="Thư mục LIDC-IDRI chứa SEG_* (bắt buộc với luna16)")
    p.add_argument("--index-dir", default="data/index", help="Thư mục chỉ mục Phase 1")
    p.add_argument("--splits", default=None, help="Split đã khóa (mặc định data/splits/<dataset>.json)")
    p.add_argument("--out-dir", default=None, help="Thư mục interim (mặc định data/interim_25d/<dataset>)")
    p.add_argument("--config", default="configs/data.yaml", help="Config dữ liệu đã đóng băng (chỉ đọc)")
    p.add_argument("--workers", type=int, default=2, help="Số tiến trình (2 cho ổ cứng cơ)")
    p.add_argument("--limit", type=int, default=None, help="Chỉ xử lý N scan, xen kẽ train/val/test (chạy thử)")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    a = parser.parse_args(argv)
    if a.dataset == "luna16" and not a.lidc_dir:
        parser.error("--dataset luna16 cần --lidc-dir (nơi chứa DICOM-SEG)")
    cfg = load_config(a.config)
    lock = load_split_lock(a.splits or f"data/splits/{a.dataset}.json")
    out_dir = Path(a.out_dir or f"data/interim_25d/{a.dataset}")
    lidc_dir = Path(a.lidc_dir or a.raw_dir)
    jobs = build_jobs(a.dataset, a.raw_dir, lidc_dir, a.index_dir, lock, out_dir, cfg, a.limit)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    run = run_parallel(process_scan, jobs, a.workers, out_dir / "errors.csv", desc=f"2.5D {a.dataset}")
    index, summaries = merge_index(out_dir, lock)
    summary = summarize(index, summaries, lock)
    save_json_atomic(out_dir / "preprocess_25d_summary.json", {
        "dataset": a.dataset, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds": round(time.time() - t0, 1),
        "preproc_25d_version": PREPROC_25D_VERSION, "splits": Path(a.splits or f"data/splits/{a.dataset}.json").as_posix(),
        "splits_sha256": lock.sha256, "raw_dir": Path(a.raw_dir).as_posix(), "lidc_dir": lidc_dir.as_posix(),
        "limit": a.limit, "n_jobs": run["n_jobs"], "n_skipped_done": run["n_skipped"], "n_processed": run["n_done"],
        "n_failed": run["n_failed"], **summary,
    })
    exc = summary["excluded_r_gt_4"]
    print(f"{a.dataset}: {run['n_done']} scan mới, {run['n_skipped']} đã có _DONE, {run['n_failed']} lỗi → "
          f"{summary['n_nodules']} nốt / {summary['n_patches']} lát; loại {exc['n_clusters']} cụm R > {MAX_RATERS} "
          f"({exc['n_patches']} lát); đủ split: {summary['complete']}")
    return 1 if run["n_failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
