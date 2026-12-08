"""Tiền xử lý NSCLC-Radiogenomics (kiểm định ngoại viện) → patch 64×64 — SPECS §10.2–10.3, OPEN_ISSUES I3.

Đọc 66 ca đã niêm phong trong `nsclc_selected.csv` (SPECS §10.1): mỗi ca 1 chuỗi CT
`<raw>/CT/<PatientID>__<ref_ct_uid>/*.dcm` + 1 tệp DICOM-SEG khối u do người vẽ
`<raw>/SEG/<PatientID>__<seg_uid>/*.dcm` (1 người vẽ → dùng trực tiếp, không bước đồng thuận).
Tệp mới, **chỉ gọi lại** hàm đã đóng băng ở `v3.3-phase8-freeze` (không sửa chúng):
`preprocess_lidc.read_ct_series` / `read_seg_frames` / `lidc_reader_slices` (ánh xạ frame → lát theo SOP/z, kiểm tra
lưới, PixelSpacing, IOP như P1-BUG2), `extract_scan_patches` (nguyên khối `common` của `configs/data.yaml`, tâm 3D
cố định), `save_scan_outputs`, `merge_by_scan`, `ct_utils.run_parallel`.

Đầu ra (cùng định dạng interim với LUNA16/LIDC):
    <out_dir>/by_scan/<ref_ct_uid>/{patches.npz, meta.csv, summary.json, _DONE}   (resume theo _DONE)
    <out_dir>/{patches_hu.npy, masks.npy, patches.csv, errors.csv, preprocess_summary.json, qc/*.png}
    <out_dir>/../../splits/nsclc.json   (toàn bộ patch ở `test`; train/val/dropped rỗng — §10.3)

`patch_id = <PatientID>_s00_n00_zNNN` (z = chỉ số lát CT), `patient_id = <PatientID>`; `patches.csv` thêm
`diameter_mm` (= `diameter_2d_mm` của khảo sát), `diameter_2d_mm` (đo lại từ mặt nạ đã ánh xạ), `diameter_3d_mm`,
`seg_uid` và các cột `ct_*` (phân tầng mô tả). 4 kiểm tra bắt buộc của §10.2 được in ra và ghi vào
`preprocess_summary.json` (mã thoát 1 nếu có kiểm tra không đạt).

    python -m src.data.preprocess_nsclc --raw-dir data/NSCLC-Radiogenomics --out-dir data/interim/nsclc \
        --config configs/data.yaml --workers 2 [--limit 3]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.ct_utils import (
    StageError,
    compute_nodule_diameters,
    run_parallel,
    save_json_atomic,
    window_hu,
)
from src.data.preprocess_lidc import (
    DONE,
    extract_scan_patches,
    lidc_reader_slices,
    merge_by_scan,
    read_ct_series,
    read_seg_frames,
    save_scan_outputs,
)
from src.utils import load_config

DATASET = "nsclc"
# Niêm phong danh sách ca (SPECS §10.1) — chốt trước khi chạy bất kỳ mô hình nào
SEALED_SELECTED_SHA256 = "833ab5249f8121ca8db98b851e902199784102f411483d33ce0722e1bc436307"
SEALED_N_PATIENTS = 66
SEALED_N_SLICES = 1073
DEFAULT_RAW_DIR = "data/NSCLC-Radiogenomics"
SELECTED_NAME = "nsclc_selected.csv"
DIAMETER_TOL_MM = 0.1      # kiểm tra 3: |d2D đo lại − d2D khảo sát| ≤ 0,1 mm
HU_MIN, HU_MAX = -1000, 3100  # kiểm tra 4: HU ∈ [-1000, ~3000] (CT 12-bit tối đa 3071)
SELECTED_ID_DTYPES = {"patient_id": str, "seg_uid": str, "ref_ct_uid": str}
QC_N_CASES = 12


# ---------------------------------------------------------------------------
# Danh sách ca & niêm phong
# ---------------------------------------------------------------------------
def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def check_seal(selected: str | Path) -> dict[str, Any]:
    """SHA-256 của `nsclc_selected.csv` so với giá trị niêm phong ở SPECS §10.1."""
    sha = sha256_file(selected)
    return {"selected_sha256": sha, "sealed_sha256": SEALED_SELECTED_SHA256, "sealed": sha == SEALED_SELECTED_SHA256}


def load_selected(selected: str | Path) -> pd.DataFrame:
    """Đọc danh sách ca đã chọn (UTF-8 có BOM), kiểm tra cột bắt buộc và 1 ca/bệnh nhân."""
    df = pd.read_csv(selected, dtype=SELECTED_ID_DTYPES, encoding="utf-8-sig")
    need = {"patient_id", "seg_uid", "ref_ct_uid", "n_slices", "diameter_2d_mm"}
    if need - set(df.columns):
        raise KeyError(f"{Path(selected).name} thiếu cột {sorted(need - set(df.columns))}")
    if df["patient_id"].duplicated().any():
        raise ValueError(f"{Path(selected).name}: patient_id trùng lặp {df['patient_id'][df['patient_id'].duplicated()].tolist()}")
    return df.sort_values("patient_id").reset_index(drop=True)


def ct_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("ct_")]


def _clean(v: Any) -> Any:
    """NaN/`<NA>` → None (ô trống trong CSV); numpy scalar → Python."""
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
        return None
    return v.item() if isinstance(v, np.generic) else v


def find_seg_file(raw_dir: Path, row: dict) -> Path:
    """Tệp SEG của ca: `<raw>/SEG/<PatientID>__<seg_uid>/*.dcm` (đúng 1 tệp); nếu thiếu thì dùng `seg_file` của khảo sát."""
    seg_dir = raw_dir / "SEG" / f"{row['patient_id']}__{row['seg_uid']}"
    files = sorted(seg_dir.glob("*.dcm")) if seg_dir.is_dir() else []
    if len(files) == 1:
        return files[0]
    if len(files) > 1:
        raise StageError("read_seg", f"{seg_dir.name}: có {len(files)} tệp SEG, cần đúng 1")
    fallback = Path(str(row.get("seg_file") or ""))
    if fallback.is_file():
        return fallback
    raise StageError("read_seg", f"không tìm thấy SEG {seg_dir}")


# ---------------------------------------------------------------------------
# Một ca
# ---------------------------------------------------------------------------
def process_nsclc_case(job: dict) -> dict:
    """Đọc CT + SEG của một ca, ánh xạ mặt nạ lên lưới CT, cắt patch mọi lát dương tính; trả tóm tắt (không chứa mảng)."""
    t0 = time.time()
    raw = Path(job["raw_dir"])
    row = job["case"]
    pid, ct_uid = str(row["patient_id"]), str(row["ref_ct_uid"])
    ct = read_ct_series(raw / "CT" / f"{pid}__{ct_uid}")
    seg_path = find_seg_file(raw, row)
    slices = lidc_reader_slices(read_seg_frames(seg_path), ct)  # frame → lát (SOP, rồi z), kiểm tra hình học
    if not slices:
        raise StageError("seg_map", "mặt nạ rỗng sau khi ánh xạ lên lưới CT")
    cmask = np.zeros(ct.vol_zyx.shape, dtype=np.uint8)
    for k, m in slices.items():
        cmask[k] = m
    d3, d2 = compute_nodule_diameters(cmask, ct.spacing_zyx)
    extra = {
        "seg_uid": str(row["seg_uid"]),
        "diameter_3d_mm": round(d3, 4),
        **{c: _clean(row.get(c)) for c in job["ct_cols"]},
    }
    nodule = {
        "nodule_idx": 0,
        "n_readers": 1,
        "diameter_mm": float(row["diameter_2d_mm"]),  # = đường kính 2D của khảo sát (SPECS §10.2)
        "diameter_2d_mm": d2,                         # đo lại từ mặt nạ đã ánh xạ (kiểm tra 3)
        "cmask": cmask,
        "extra": extra,
    }
    patches, masks, rows = extract_scan_patches(
        ct.vol_zyx, ct.spacing_zyx, [nodule], patient_id=pid, series_uid=ct_uid, scan_idx=0, common=job["common_cfg"],
    )
    slice_area = cmask.sum(axis=(1, 2))
    summary = {
        "series_uid": ct_uid,
        "patient_id": pid,
        "seg_uid": str(row["seg_uid"]),
        "seg_file": seg_path.name,
        "n_slices_survey": int(row["n_slices"]),
        "n_slices_mapped": int((slice_area > 0).sum()),
        "diameter_2d_survey_mm": float(row["diameter_2d_mm"]),
        "diameter_2d_mm": round(d2, 4),
        "diameter_3d_mm": round(d3, 4),
        "n_patches": len(rows),
        "n_truncated": int(sum(r["area_union_px"] != r["area_nodule_px"] for r in rows)),
        "shape_zyx": list(ct.vol_zyx.shape),
        "spacing_zyx": [round(float(s), 6) for s in ct.spacing_zyx],
        "seconds": round(time.time() - t0, 2),
    }
    save_scan_outputs(job["scan_dir"], patches, masks, rows, summary)
    return summary


def build_jobs(selected: pd.DataFrame, raw_dir: Path, out_dir: Path, common: dict) -> list[dict]:
    cols = ct_columns(selected)
    jobs = []
    for row in selected.to_dict("records"):
        scan_dir = out_dir / "by_scan" / str(row["ref_ct_uid"])
        jobs.append(
            {
                "series_uid": str(row["ref_ct_uid"]),
                "patient_id": str(row["patient_id"]),
                "case": row,
                "ct_cols": cols,
                "raw_dir": str(raw_dir),
                "scan_dir": str(scan_dir),
                "done_marker": str(scan_dir / DONE),
                "common_cfg": dict(common),
            }
        )
    return jobs


# ---------------------------------------------------------------------------
# Kiểm tra bắt buộc (SPECS §10.2) & độc lập dữ liệu (§10.3)
# ---------------------------------------------------------------------------
def run_checks(out_dir: str | Path, selected: pd.DataFrame) -> dict[str, Any]:
    """4 kiểm tra bắt buộc trên đầu ra đã gộp; mỗi mục có `ok` (bool) và số liệu để in/ghi."""
    out_dir = Path(out_dir)
    meta = pd.read_csv(out_dir / "patches.csv", dtype={"patch_id": str, "patient_id": str, "series_uid": str})
    hu = np.load(out_dir / "patches_hu.npy")
    masks = np.load(out_dir / "masks.npy")
    err_path = out_dir / "errors.csv"
    errors = pd.read_csv(err_path) if err_path.exists() and err_path.stat().st_size else pd.DataFrame()
    want_n = int(selected["n_slices"].sum())
    want_patients = set(selected["patient_id"].astype(str))
    have_patients = set(meta["patient_id"].astype(str))
    per_patient = meta.groupby("patient_id").size()
    survey_n = selected.set_index("patient_id")["n_slices"].astype(int)
    slice_mismatch = {p: [int(per_patient.get(p, 0)), int(n)] for p, n in survey_n.items() if per_patient.get(p, 0) != n}
    c1 = {
        "n_patches": int(len(meta)), "expected_n_patches": want_n,
        "n_patients": len(have_patients), "expected_n_patients": len(want_patients),
        "missing_patients": sorted(want_patients - have_patients), "extra_patients": sorted(have_patients - want_patients),
        "n_errors": int(len(errors)), "slice_count_mismatch": slice_mismatch,
    }
    c1["ok"] = (c1["n_patches"] == want_n and have_patients == want_patients and not len(errors) and not slice_mismatch)

    area_patch = masks.reshape(len(masks), -1).sum(axis=1).astype(np.int64) if len(masks) else np.zeros(0, np.int64)
    area_slice = meta["area_nodule_px"].to_numpy(dtype=np.int64)
    bad = meta.loc[area_patch != area_slice, "patch_id"].tolist()
    c2 = {"n_truncated": len(bad), "truncated_patch_ids": bad[:20],
          "n_touches_border": int(meta["touches_border"].astype(bool).sum()), "ok": not bad and len(meta) > 0}

    d_re = meta.groupby("patient_id")["diameter_2d_mm"].first()
    d_sv = selected.set_index("patient_id")["diameter_2d_mm"].astype(float)
    diff = (d_re - d_sv.reindex(d_re.index)).abs()
    c3 = {"max_abs_diff_mm": float(diff.max()) if len(diff) else None, "tol_mm": DIAMETER_TOL_MM,
          "n_over_tol": int((diff > DIAMETER_TOL_MM).sum()),
          "over_tol": {p: round(float(v), 4) for p, v in diff[diff > DIAMETER_TOL_MM].items()}}
    c3["ok"] = bool(len(diff)) and c3["n_over_tol"] == 0 and bool(np.isfinite(diff).all())

    n_empty = int((area_patch == 0).sum())
    hu_min = int(hu.min()) if hu.size else None
    hu_max = int(hu.max()) if hu.size else None
    c4 = {"n_empty_masks": n_empty, "hu_min": hu_min, "hu_max": hu_max, "hu_range_expected": [HU_MIN, HU_MAX],
          "mask_values": sorted(int(v) for v in np.unique(masks)) if masks.size else [],
          "median_mean_hu_in_mask": float(meta["mean_hu"].median()) if len(meta) else None}
    c4["ok"] = (n_empty == 0 and hu_min is not None and hu_min >= HU_MIN and hu_max <= HU_MAX
                and set(c4["mask_values"]) <= {0, 1})
    return {"1_count_patients_errors": c1, "2_no_truncation": c2, "3_diameter_2d": c3, "4_nonempty_hu_range": c4,
            "all_ok": bool(c1["ok"] and c2["ok"] and c3["ok"] and c4["ok"])}


def find_ct_index(cfg: dict) -> Path | None:
    """`ct_scans.csv` của Phase 1 (LIDC-IDRI, bao trùm LUNA16): ưu tiên `data/index/`, rồi `paths.index_dir`."""
    for cand in (Path("data/index/ct_scans.csv"), Path(str(cfg.get("paths", {}).get("index_dir", ""))) / "ct_scans.csv"):
        if cand.is_file():
            return cand
    return None


def independence_check(selected: pd.DataFrame, ct_index: Path | None) -> dict[str, Any]:
    """Số `SeriesInstanceUID` (CT) và `PatientID` trùng với chỉ mục LIDC-IDRI (phải = 0, SPECS §10.3)."""
    if ct_index is None:
        return {"ct_index": None, "ok": None, "note": "không tìm thấy data/index/ct_scans.csv — chưa kiểm tra được"}
    idx = pd.read_csv(ct_index, dtype={"patient_id": str, "series_uid": str})
    series = sorted(set(selected["ref_ct_uid"].astype(str)) & set(idx["series_uid"].astype(str)))
    patients = sorted(set(selected["patient_id"].astype(str)) & set(idx["patient_id"].astype(str)))
    return {"ct_index": ct_index.as_posix(), "n_index_series": int(len(idx)), "series_overlap": series,
            "patient_overlap": patients, "ok": not series and not patients}


def default_splits_path(out_dir: str | Path) -> Path:
    """`data/interim/nsclc` → `data/splits/nsclc.json` (cùng gốc `data/` với thư mục interim)."""
    return Path(out_dir).resolve().parent.parent / "splits" / f"{DATASET}.json"


def write_splits(out_dir: str | Path, splits_path: str | Path) -> dict[str, Any]:
    """Mọi `patch_id` của `patches.csv` vào `test`; `train`/`val`/`dropped` rỗng (không dùng make_splits)."""
    meta = pd.read_csv(Path(out_dir) / "patches.csv", dtype={"patch_id": str, "patient_id": str})
    payload = {
        "dataset": DATASET,
        "mode": "external",
        "seed": -1,  # pack_h5 ghi `int(seed)` → không để None
        "train": [],
        "val": [],
        "test": sorted(meta["patch_id"].astype(str)),
        "dropped": [],
        "note": "Tập kiểm định ngoại viện: toàn bộ ca đã niêm phong ở test (SPECS §10.3)",
        "stats": {"test": {"n_patches": int(len(meta)), "n_patients": int(meta["patient_id"].nunique())}},
    }
    save_json_atomic(splits_path, payload)
    return payload


# ---------------------------------------------------------------------------
# Kiểm tra trực quan (SPECS §10.2)
# ---------------------------------------------------------------------------
def pick_qc_cases(selected: pd.DataFrame, n: int = QC_N_CASES) -> list[str]:
    """Ca nhỏ nhất, lớn nhất, kernel BONE/BONEPLUS, máy Siemens, rồi rải đều theo đường kính cho đủ `n` ca."""
    df = selected.sort_values(["diameter_2d_mm", "patient_id"]).reset_index(drop=True)
    picks: list[str] = []

    def add(pids):
        for p in pids:
            if p not in picks and len(picks) < n:
                picks.append(str(p))

    if not len(df):
        return picks
    add([df["patient_id"].iloc[0], df["patient_id"].iloc[-1]])
    kernel = df.get("ct_kernel", pd.Series("", index=df.index)).fillna("").astype(str).str.upper()
    maker = df.get("ct_manufacturer", pd.Series("", index=df.index)).fillna("").astype(str).str.upper()
    add(df.loc[kernel.str.startswith("BONE"), "patient_id"].head(2))
    add(df.loc[maker.str.contains("SIEMENS"), "patient_id"].head(2))
    add(df["patient_id"].iloc[np.linspace(0, len(df) - 1, num=min(n, len(df))).round().astype(int)])
    return picks


def save_qc_figures(out_dir: str | Path, selected: pd.DataFrame, qc_dir: str | Path | None = None,
                    hu_window: tuple[float, float] = (-1000.0, 400.0), per_figure: int = 6) -> list[Path]:
    """Vẽ chồng đường viền mặt nạ lên patch CT (lát đầu, lát diện tích lớn nhất, lát cuối) cho các ca QC."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    qc_dir = Path(qc_dir) if qc_dir is not None else out_dir / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(out_dir / "patches.csv", dtype={"patch_id": str, "patient_id": str})
    hu = np.load(out_dir / "patches_hu.npy", mmap_mode="r")
    masks = np.load(out_dir / "masks.npy", mmap_mode="r")
    info = selected.set_index("patient_id")
    cases = [p for p in pick_qc_cases(selected) if p in set(meta["patient_id"])]
    paths = []
    for f0 in range(0, len(cases), per_figure):
        chunk = cases[f0:f0 + per_figure]
        fig, axes = plt.subplots(len(chunk), 3, figsize=(7.5, 2.6 * len(chunk)), squeeze=False)
        for r, pid in enumerate(chunk):
            rows = meta.index[meta["patient_id"] == pid].to_numpy()
            rows = rows[np.argsort(meta.loc[rows, "z"].to_numpy())]
            k_max = rows[int(np.argmax(meta.loc[rows, "area_nodule_px"].to_numpy()))]
            for c, (k, label) in enumerate(((rows[0], "lát đầu"), (k_max, "lát lớn nhất"), (rows[-1], "lát cuối"))):
                ax = axes[r, c]
                ax.imshow(window_hu(np.asarray(hu[k]), *hu_window), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                ax.contour(np.asarray(masks[k]), levels=[0.5], colors="red", linewidths=0.8)
                ax.set_title(f"{label} z={int(meta.at[k, 'z'])} · {int(meta.at[k, 'area_nodule_px'])} px "
                             f"· {meta.at[k, 'mean_hu']:.0f} HU", fontsize=7)
                ax.set_xticks([])
                ax.set_yticks([])
            row = info.loc[pid]
            kernel, maker = (_clean(row.get(c)) or "—" for c in ("ct_kernel", "ct_manufacturer"))
            axes[r, 0].set_ylabel(f"{pid}\n{float(row['diameter_2d_mm']):.1f} mm · {kernel}\n{str(maker)[:18]}",
                                  fontsize=7)
        fig.suptitle("NSCLC QC — đường viền đỏ = mặt nạ SEG đã ánh xạ (cửa sổ [-1000, 400] HU)", fontsize=8)
        fig.tight_layout()
        path = qc_dir / f"qc_nsclc_{f0 // per_figure + 1:02d}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        paths.append(path)
    return paths


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default=DEFAULT_RAW_DIR, help="Thư mục chứa CT/, SEG/ và nsclc_selected.csv")
    parser.add_argument("--selected", default=None, help="Danh sách ca đã niêm phong (mặc định <raw-dir>/nsclc_selected.csv)")
    parser.add_argument("--out-dir", required=True, help="Thư mục interim, ví dụ data/interim/nsclc")
    parser.add_argument("--config", default="configs/data.yaml", help="Config dữ liệu (dùng nguyên khối common)")
    parser.add_argument("--workers", type=int, default=None, help="Số tiến trình (mặc định common.workers)")
    parser.add_argument("--limit", type=int, default=None, help="Chỉ xử lý N ca đầu theo patient_id (debug)")
    return parser


def _print_checks(checks: dict, seal: dict, indep: dict) -> None:
    tick = lambda ok: "ĐẠT" if ok else ("—" if ok is None else "KHÔNG ĐẠT")  # noqa: E731
    c1, c2, c3, c4 = (checks[k] for k in ("1_count_patients_errors", "2_no_truncation", "3_diameter_2d",
                                          "4_nonempty_hu_range"))
    seal_msg = "khớp niêm phong" if seal["sealed"] else f"⚠ KHÁC niêm phong {SEALED_SELECTED_SHA256[:12]}…"
    print(f"  Niêm phong nsclc_selected.csv: {seal['selected_sha256'][:12]}… ({seal_msg})")
    print(f"  [1] {tick(c1['ok'])}: {c1['n_patches']}/{c1['expected_n_patches']} patch, "
          f"{c1['n_patients']}/{c1['expected_n_patients']} BN, errors.csv {c1['n_errors']} dòng, "
          f"lệch số lát {len(c1['slice_count_mismatch'])} BN")
    print(f"  [2] {tick(c2['ok'])}: {c2['n_truncated']} patch bị cắt cụt (diện tích trong patch ≠ trên lát gốc); "
          f"chạm biên patch {c2['n_touches_border']}")
    dmax = "—" if c3["max_abs_diff_mm"] is None else f"{c3['max_abs_diff_mm']:.4f}"
    med = "—" if c4["median_mean_hu_in_mask"] is None else f"{c4['median_mean_hu_in_mask']:.1f}"
    print(f"  [3] {tick(c3['ok'])}: |d2D đo lại − khảo sát| lớn nhất {dmax} mm "
          f"(ngưỡng {DIAMETER_TOL_MM}), vượt ngưỡng {c3['n_over_tol']} BN")
    print(f"  [4] {tick(c4['ok'])}: {c4['n_empty_masks']} mặt nạ rỗng, HU [{c4['hu_min']}, {c4['hu_max']}] "
          f"(cho phép [{HU_MIN}, {HU_MAX}]), giá trị mask {c4['mask_values']}, "
          f"trung vị HU trung bình trong mặt nạ {med}")
    if indep.get("ok") is None:
        print(f"  [độc lập] —: {indep['note']}")
    else:
        print(f"  [độc lập] {tick(indep['ok'])}: trùng SeriesInstanceUID {len(indep['series_overlap'])}, "
              f"trùng PatientID {len(indep['patient_overlap'])} với {indep['ct_index']} ({indep['n_index_series']} scan)")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    common = dict(cfg["common"])
    raw_dir = Path(args.raw_dir)
    selected_path = Path(args.selected) if args.selected else raw_dir / SELECTED_NAME
    out_dir = Path(args.out_dir)
    seal = check_seal(selected_path)
    if not seal["sealed"]:
        print(f"⚠ CẢNH BÁO: SHA-256 của {selected_path} = {seal['selected_sha256']} KHÁC giá trị niêm phong "
              f"{SEALED_SELECTED_SHA256} (SPECS §10.1) — kết quả chỉ được dùng như phân tích phụ.", flush=True)
    selected_all = load_selected(selected_path)
    selected = selected_all.head(int(args.limit)) if args.limit else selected_all
    workers = int(args.workers if args.workers is not None else common.get("workers", 1))
    progress = bool(common.get("progress_bar", True))
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = build_jobs(selected, raw_dir, out_dir, common)
    run = run_parallel(process_nsclc_case, jobs, workers, out_dir / "errors.csv", desc="NSCLC", progress=progress)
    merged = merge_by_scan(out_dir, int(common["patch_size"]), progress=progress)
    checks = run_checks(out_dir, selected)
    indep = independence_check(selected, find_ct_index(cfg))
    splits_path = default_splits_path(out_dir)
    write_splits(out_dir, splits_path)
    try:
        qc = [p.as_posix() for p in save_qc_figures(out_dir, selected, hu_window=tuple(common["hu_window"]))]
    except Exception as exc:  # noqa: BLE001 — QC trực quan không được làm hỏng đầu ra chính
        qc = [f"lỗi vẽ QC: {type(exc).__name__}: {exc}"]
    save_json_atomic(
        out_dir / "preprocess_summary.json",
        {
            "dataset": DATASET,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "seconds": round(time.time() - t0, 1),
            "raw_dir": raw_dir.as_posix(),
            "selected": selected_path.as_posix(),
            **seal,
            "limit": args.limit,
            "n_cases_selected": int(len(selected_all)),
            "n_cases_used": int(len(selected)),
            "data_config": cfg,
            "n_jobs": run["n_jobs"],
            "n_skipped_done": run["n_skipped"],
            "n_processed": run["n_done"],
            "n_failed": run["n_failed"],
            **merged,
            "checks": checks,
            "independence": indep,
            "splits": splits_path.as_posix(),
            "qc_figures": qc,
        },
    )
    print(f"NSCLC: {run['n_done']} ca mới, {run['n_skipped']} đã có _DONE, {run['n_failed']} lỗi (xem errors.csv) "
          f"→ {merged['n_patches']} patch / {merged['n_patients']} bệnh nhân; splits → {splits_path}")
    _print_checks(checks, seal, indep)
    print(json.dumps({"all_checks_ok": checks["all_ok"]}, ensure_ascii=False))
    return 0 if checks["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
