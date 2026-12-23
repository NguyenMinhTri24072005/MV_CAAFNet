"""Bộ chuyển đổi RIDER Lung CT và NSCLC-Radiomics từ NCI IDC cho đánh giá ngoại viện (PLAN 20.2b, SPECS §20.7b). Không cần torch.

    python -m src.rgsn.idc_external_adapter --dataset {rider,radiomics} --work-dir <dir> [--dry-run]

Ba pha, chạy lại thì bỏ qua phần đã tải:
1. truy vấn chỉ mục IDC, chọn đúng một SEG cho mỗi bệnh nhân, tải các SEG đó;
2. đọc mặt nạ của **đúng segment khối u nguyên phát**, áp tiêu chí §20.7b, ghi `<tập>_seg_survey.csv`, `<tập>_selected.csv`,
   `<tập>_selection_summary.json` (phễu loại trừ + SHA-256 của danh sách chọn);
3. chỉ tải các chuỗi CT đã chọn vào `CT/<patient_id>__<ref_ct_uid>/` (bỏ qua khi `--dry-run`).

Nguồn nhãn, theo khảo sát trên IDC v26 (2026-12-23):
- `rider_lung_ct`: SEG `RIDER-<id>_*_TEST` của RIDER-LungCT-Seg chứa **hai** segment, `GTVp_test_man` (MANUAL) và `GTVp_test_auto` (AUTOMATIC), nên
  `AlgorithmType` của cả chuỗi là `AUTOMATIC,MANUAL`. Vì vậy nhãn tự động được loại ở **mức segment** (`SegmentAlgorithmType`); một chuỗi chỉ bị loại
  ngay từ chỉ mục khi mọi segment của nó đều tự động. Kết quả thuật toán của QIN CT challenge tự khai là SEMIAUTOMATIC nên phải loại theo tên.
- `nsclc_radiomics`: một SEG chứa 2–6 segment (`GTV-1`, phổi, tim, thực quản, tủy sống); tên nằm ở `SegmentDescription`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.data.ct_utils import StageError, compute_nodule_diameters
from src.data.preprocess_lidc import SegFrames, _functional_item, lidc_reader_slices
from src.rgsn import lndb_adapter as L

COLLECTIONS = {"rider": "rider_lung_ct", "radiomics": "nsclc_radiomics"}
SERIES_DIR = "%PatientID__%SeriesInstanceUID"
INDEXES = ("seg_index", "ct_index", "volume_geometry_index", "contrast_index")
DIAMETER_TOL_MM = 0.1                                  # đường kính đo lại trên lưới CT so với khảo sát (như SPECS §10.2)
CT_COLS = ["ct_size_mb", "ct_n_files", "ct_desc", "ct_manufacturer", "ct_thickness_mm", "ct_slice_spacing_mm", "ct_regular_3d",
           "ct_pixel_spacing_mm", "ct_kernel", "ct_kvp", "ct_contrast"]
SELECTED_COLS = ["patient_id", "ref_ct_uid", "seg_uid", "seg_number", "segment_label", "segment_algorithm", "seg_desc", "n_slices",
                 "diameter_2d_mm", "diameter_3d_mm", *CT_COLS]
ID_DTYPES = {"patient_id": str, "ref_ct_uid": str, "seg_uid": str}
_TEST_RE = re.compile(r"^RIDER-\d+_\d+_TEST$", re.I)
_NOT_PRIMARY_RE = re.compile(r"^(gtv[-_ ]?0*([2-9]|1\d)\b|gtv[-_ ]?n|ln|lymph|node)", re.I)
_ORGAN_RE = re.compile(r"^(lung|heart|o?esophag|spinal|cord|trachea|body)", re.I)
_TUMOR_RE = re.compile(r"tumou?r|neoplasm", re.I)


# ---------------------------------------------------------------------------
# Pha 1: chỉ mục IDC
# ---------------------------------------------------------------------------
def _text(v: Any) -> str:
    """Ô thiếu → rỗng; cột REPEATED của IDC → `a|b`."""
    if isinstance(v, (list, tuple, np.ndarray)):
        return "|".join(_text(x) for x in v)
    return "" if v is None or pd.isna(v) else str(v).strip()


def fetch_indexes(client: Any, attempts: int = 5, wait_s: float = 5.0) -> None:
    for name in INDEXES:
        for k in range(1, attempts + 1):
            try:
                client.fetch_index(name)
                break
            except Exception as e:  # noqa: BLE001 — mạng đứt giữa chừng
                if k == attempts:
                    raise SystemExit(f"Không tải được chỉ mục IDC `{name}` sau {attempts} lần ({type(e).__name__})") from e
                time.sleep(wait_s * k)


def query_catalog(client: Any, dataset: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """`(mọi SEG của tập, thông tin CT theo SeriesInstanceUID, định danh CT của tập còn lại)`."""
    col = COLLECTIONS[dataset]
    seg = client.sql_query(f"""
        SELECT i.PatientID AS patient_id, i.SeriesInstanceUID AS seg_uid, i.SeriesDescription AS seg_desc, i.instanceCount AS seg_n_files,
               s.AlgorithmType AS algorithm_type, s.total_segments, s.segmented_SeriesInstanceUID AS ref_ct_uid, r.Modality AS ref_modality
        FROM seg_index s JOIN index i ON s.SeriesInstanceUID = i.SeriesInstanceUID
        LEFT JOIN index r ON r.SeriesInstanceUID = s.segmented_SeriesInstanceUID
        WHERE i.collection_id = '{col}' ORDER BY i.PatientID, i.SeriesInstanceUID""")
    ct = client.sql_query(f"""
        SELECT i.SeriesInstanceUID AS uid, i.series_size_MB AS ct_size_mb, i.instanceCount AS ct_n_files, i.SeriesDescription AS ct_desc,
               i.Manufacturer AS ct_manufacturer, t.SliceThickness AS ct_thickness_mm, v.slice_spacing_mm AS ct_slice_spacing_mm,
               v.regularly_spaced_3d_volume AS ct_regular_3d, t.PixelSpacing_row_mm AS ct_pixel_spacing_mm, t.ConvolutionKernel AS ct_kernel,
               t.KVP AS ct_kvp, c.ContrastBolusAgent AS ct_contrast
        FROM index i LEFT JOIN ct_index t ON t.SeriesInstanceUID = i.SeriesInstanceUID
        LEFT JOIN volume_geometry_index v ON v.SeriesInstanceUID = i.SeriesInstanceUID
        LEFT JOIN contrast_index c ON c.SeriesInstanceUID = i.SeriesInstanceUID
        WHERE i.collection_id = '{col}' AND i.Modality = 'CT'""").drop_duplicates("uid").set_index("uid")
    for c in ("ct_size_mb", "ct_thickness_mm", "ct_slice_spacing_mm", "ct_pixel_spacing_mm", "ct_kvp"):
        ct[c] = pd.to_numeric(ct[c], errors="coerce").astype(float).round(6)
    for c in ("ct_desc", "ct_manufacturer", "ct_regular_3d", "ct_kernel", "ct_contrast"):
        ct[c] = ct[c].map(_text)
    ct["ct_n_files"] = ct["ct_n_files"].astype(int)
    others = ", ".join(f"'{v}'" for k, v in COLLECTIONS.items() if k != dataset)
    other = client.sql_query(f"SELECT DISTINCT PatientID AS patient_id, SeriesInstanceUID AS series_uid FROM index "
                             f"WHERE collection_id IN ({others}) AND Modality = 'CT'")
    return seg, ct[CT_COLS], other


def human_drawn(algorithm_type: Any) -> bool:
    """Chuỗi SEG còn ít nhất một segment không do thuật toán tự động sinh (hoặc không khai loại)."""
    kinds = {k.strip().upper() for k in _text(algorithm_type).replace("|", ",").split(",") if k.strip()}
    return not kinds or kinds != {"AUTOMATIC"}


def pick_series(seg: pd.DataFrame, ct: pd.DataFrame, dataset: str) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    """Đúng một SEG cho mỗi bệnh nhân, chọn tất định; trả kèm phễu theo số bệnh nhân."""
    df, flow = seg.copy(), [("Bệnh nhân có DICOM-SEG", int(seg["patient_id"].nunique()))]
    desc = df["seg_desc"].map(_text)

    def step(label: str, keep: pd.Series) -> None:
        nonlocal df
        df = df[keep.reindex(df.index).astype(bool)]
        flow.append((label, int(df["patient_id"].nunique())))

    step("SEG có segment do người vẽ, vẽ trên CT", df["algorithm_type"].map(human_drawn) & (df["ref_modality"].map(_text) == "CT"))
    if dataset == "rider":
        retest = desc.str.contains("RETEST", case=False)
        retest_ct = set(seg.loc[retest, "ref_ct_uid"].map(_text)) - {""}
        step("Bỏ lần chụp RETEST và QIN CT challenge",
             ~retest & ~desc.str.contains("QIN CT challenge", case=False) & ~seg["ref_ct_uid"].map(_text).isin(retest_ct))
        preferred = desc.str.match(_TEST_RE)
        step("RIDER-LungCT-Seg lần TEST, hoặc Tumor Segmentation dự phòng", preferred | desc.str.contains("Tumor Segmentation", case=False))
        df = df.assign(_rank=(~preferred.reindex(df.index)).astype(int))
    else:
        df = df.assign(_rank=0)
    df = df.assign(_t=df["ref_ct_uid"].map(ct["ct_thickness_mm"]).fillna(math.inf))
    df = df.sort_values(["patient_id", "_rank", "_t", "ref_ct_uid", "seg_uid"]).drop_duplicates("patient_id")
    return df.drop(columns=["_rank", "_t"]).reset_index(drop=True), flow


def series_dir(root: Path, patient_id: str, uid: str) -> Path:
    return root / f"{patient_id}__{uid}"


def download_series(client: Any, rows: Sequence[tuple[str, str, int]], root: Path, batch: int, label: str) -> None:
    """Tải các chuỗi `(patient_id, uid, số tệp)` còn thiếu theo lô song song; đếm lại số tệp sau khi tải."""
    def missing() -> list[str]:
        return [u for p, u, n in rows if len(list(series_dir(root, p, u).glob("*.dcm"))) < max(1, n)]

    root.mkdir(parents=True, exist_ok=True)
    for _ in range(3):
        if not (todo := missing()):
            break
        t0 = time.time()
        for i in range(0, len(todo), batch):
            client.download_from_selection(seriesInstanceUID=todo[i:i + batch], downloadDir=str(root), dirTemplate=SERIES_DIR, quiet=True)
            print(f"[{label}] {min(i + batch, len(todo))}/{len(todo)} chuỗi, {time.time() - t0:.0f} giây", flush=True)
    if left := missing():
        raise SystemExit(f"{label}: còn {len(left)} chuỗi tải chưa đủ tệp, chạy lại để tải tiếp: {left[:3]}")


# ---------------------------------------------------------------------------
# Pha 2: đọc SEG, áp tiêu chí
# ---------------------------------------------------------------------------
def pick_segment(ds: Any) -> tuple[int, str, str]:
    """`(SegmentNumber, tên, SegmentAlgorithmType)` của khối u nguyên phát do người vẽ.

    Thứ tự: `GTV-1` → `GTV1` / `GTV` → `GTVp*` (RIDER; p = primary) → segment khối u duy nhất. Mỗi bậc phải cho đúng một segment."""
    segs = []
    for s in ds.SegmentSequence:
        algo = _text(s.get("SegmentAlgorithmType")).upper()
        if algo == "AUTOMATIC":
            continue
        names = [n for n in (_text(s.get("SegmentDescription")), _text(s.get("SegmentLabel"))) if n]
        code = s.get("SegmentedPropertyTypeCodeSequence")
        segs.append((int(s.SegmentNumber), names, _text(code[0].get("CodeMeaning")) if code else "", algo))
    segs = [s for s in segs if not any(_NOT_PRIMARY_RE.match(n) for n in s[1])]
    single = len(ds.SegmentSequence) == 1

    def tumor(s) -> bool:
        organ = any(_ORGAN_RE.match(n) for n in s[1])
        if _TUMOR_RE.search(s[2]):                                 # mã chuẩn nói là u; tên cơ quan chỉ được bỏ qua khi tệp có một segment
            return single or not organ
        return not organ and any(_TUMOR_RE.search(n) for n in s[1])

    tiers = (lambda s: any(n.lower() == "gtv-1" for n in s[1]), lambda s: any(n.lower() in ("gtv1", "gtv") for n in s[1]),
             lambda s: any(n.lower().startswith("gtvp") for n in s[1]), tumor)
    for match in tiers:
        hit = [s for s in segs if match(s)]
        if len(hit) > 1:
            raise StageError("read_seg", f"có {len(hit)} segment khối u nguyên phát: {[s[1] for s in hit]}")
        if hit:
            n, names, _, algo = hit[0]
            return n, next((x for x in names if match((n, [x], "", algo))), names[0] if names else ""), algo
    raise StageError("read_seg", "không có segment khối u nguyên phát do người vẽ")


def read_segment(path: str | Path, number: int | None = None) -> tuple[SegFrames, tuple[int, str, str], str]:
    """Đọc **chỉ** các frame của một segment (`number=None`: tự chọn khối u nguyên phát); trả kèm mô tả segment và UID chuỗi CT tham chiếu."""
    import pydicom

    ds = pydicom.dcmread(path)
    seg = pick_segment(ds)
    if number is not None and seg[0] != int(number):
        raise StageError("read_seg", f"segment khối u là {seg[0]}, danh sách chọn ghi {number}")
    pfg = ds.PerFrameFunctionalGroupsSequence
    keep = [i for i, g in enumerate(pfg) if int(g.SegmentIdentificationSequence[0].ReferencedSegmentNumber) == seg[0]]
    if not keep:
        raise StageError("read_seg", f"segment {seg[0]} không có frame nào")
    arr = np.asarray(ds.pixel_array).reshape(len(pfg), int(ds.Rows), int(ds.Columns))[keep] > 0
    sops, ipps = [], np.full((len(keep), 3), np.nan)
    for k, i in enumerate(keep):
        try:
            sops.append(str(pfg[i].DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID))
        except (AttributeError, IndexError, KeyError):
            sops.append(None)
        pos = _functional_item(ds, i, "PlanePositionSequence")
        if pos is not None and "ImagePositionPatient" in pos:
            ipps[k] = [float(v) for v in pos.ImagePositionPatient]
    measures, orient = _functional_item(ds, keep[0], "PixelMeasuresSequence"), _functional_item(ds, keep[0], "PlaneOrientationSequence")
    ps = tuple(float(v) for v in measures.PixelSpacing) if measures is not None else (math.nan, math.nan)
    iop = np.array([float(v) for v in orient.ImageOrientationPatient]) if orient is not None else np.full(6, math.nan)
    ref = ds.get("ReferencedSeriesSequence")
    return SegFrames(arr=arr, sops=sops, ipps=ipps, pixel_spacing=ps, iop=iop), seg, _text(ref[0].get("SeriesInstanceUID")) if ref else ""


def find_seg(work: Path, patient_id: str, seg_uid: str) -> Path:
    files = sorted(series_dir(work / "SEG", patient_id, seg_uid).glob("*.dcm"))
    if len(files) != 1:
        raise StageError("read_seg", f"{patient_id}: có {len(files)} tệp SEG, cần đúng 1")
    return files[0]


def survey_one(work: Path, row: dict) -> dict[str, Any]:
    """Một dòng khảo sát: segment được chọn, số lát dương tính, đường kính 2D / 3D."""
    out = {k: row[k] for k in ("patient_id", "seg_uid", "seg_desc", "total_segments", "ref_ct_uid")}
    try:
        frames, (n, label, algo), ref = read_segment(find_seg(work, row["patient_id"], row["seg_uid"]))
        if ref and ref != row["ref_ct_uid"]:
            raise StageError("read_seg", "chuỗi CT tham chiếu trong tệp khác chỉ mục IDC")
        pos = [i for i, a in enumerate(frames.arr) if a.any()]
        if not pos:
            raise StageError("read_seg", "mặt nạ rỗng")
        planes: dict[Any, np.ndarray] = {}
        for i in pos:                                              # hai frame của cùng một lát được gộp, như khi đặt lên lưới CT
            key = frames.sops[i] or round(float(frames.ipps[i, 2]), 2)
            planes[key] = planes[key] | frames.arr[i] if key in planes else frames.arr[i]
        dz = row["ct_slice_spacing_mm"] if row["ct_slice_spacing_mm"] == row["ct_slice_spacing_mm"] else row["ct_thickness_mm"]
        d3, d2 = compute_nodule_diameters(np.stack(list(planes.values())), (dz, *frames.pixel_spacing))
        out.update(seg_number=n, segment_label=label, segment_algorithm=algo, n_slices=len(planes), diameter_2d_mm=round(d2, 4),
                   diameter_3d_mm=round(d3, 4), error="")
    except Exception as e:  # noqa: BLE001 — SEG hỏng được ghi vào bảng khảo sát, ca bị loại
        out.update(error=f"{type(e).__name__}: {e}"[:300])
    return out


def ct_geometry_ok(df: pd.DataFrame, max_mm: float) -> pd.Series:
    spacing = df["ct_slice_spacing_mm"].fillna(df["ct_thickness_mm"])
    return (df["ct_thickness_mm"] <= max_mm) & (spacing <= max_mm) & (df["ct_regular_3d"].astype(str) != "False")


def select_cases(survey: pd.DataFrame, known: dict[str, tuple[set, set]], min_d: float, max_d: float, max_mm: float,
                 min_slices: int) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    """Tiêu chí khóa của §20.7b. `known`: tên tập → (PatientID, SeriesInstanceUID) đã dùng ở nơi khác."""
    df, flow = survey, []

    def step(label: str, keep: pd.Series) -> None:
        nonlocal df
        df = df[keep.fillna(False).astype(bool)]
        flow.append((label, int(df["patient_id"].nunique())))

    step("Đọc được segment khối u nguyên phát, mặt nạ không rỗng", df["error"].fillna("") == "")
    step(f"CT đều lát, dày và cách ≤ {max_mm:g} mm", ct_geometry_ok(df, max_mm))
    step(f"≥ {min_slices} lát dương tính", df["n_slices"] >= min_slices)
    step(f"{min_d:g} ≤ đường kính 2D ≤ {max_d:g} mm", df["diameter_2d_mm"].between(min_d, max_d))
    for name, (pids, uids) in known.items():
        step(f"Không trùng định danh với {name}", ~df["patient_id"].isin(pids) & ~df["ref_ct_uid"].isin(uids))
    df = df.sort_values("patient_id").reset_index(drop=True)
    if df["patient_id"].duplicated().any() or df["ref_ct_uid"].duplicated().any():
        raise ValueError("danh sách chọn có bệnh nhân hoặc chuỗi CT lặp lại")
    return df.astype({"seg_number": int, "n_slices": int})[SELECTED_COLS], flow


def known_ids(lidc_index: Path, nsclc_selected: Path, other: pd.DataFrame, other_name: str) -> dict[str, tuple[set, set]]:
    lidc = pd.read_csv(lidc_index, dtype=str, usecols=["patient_id", "series_uid"])
    ns = pd.read_csv(nsclc_selected, dtype=str, encoding="utf-8-sig", usecols=["patient_id", "ref_ct_uid"])
    return {"LIDC-IDRI": (set(lidc["patient_id"]), set(lidc["series_uid"])), "NSCLC-Radiogenomics": (set(ns["patient_id"]), set(ns["ref_ct_uid"])),
            other_name: (set(other["patient_id"]), set(other["series_uid"]))}


def write_csv(df: pd.DataFrame, path: Path) -> str:
    """Ghi CSV giống từng byte trên mọi hệ điều hành; trả SHA-256."""
    data = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Pha 3: đọc ca cho bộ chấm
# ---------------------------------------------------------------------------
def load_selected(work: Path, dataset: str) -> pd.DataFrame:
    return pd.read_csv(Path(work) / f"{dataset}_selected.csv", dtype=ID_DTYPES).sort_values("patient_id").reset_index(drop=True)


def load_case(dataset: str, work: Path, row: dict, index: int) -> L.Case:
    """CT đọc như ứng dụng, mặt nạ đặt lên lưới CT gốc theo `ReferencedSOPInstanceUID` (dự phòng: z) rồi chuyển sang lưới `Volume` hướng LPS.

    CT nghiêng quá 5° được thay ma trận hướng bằng hướng trục gần nhất như LNDb và gắn cờ `oblique_snapped`."""
    import pydicom
    import SimpleITK as sitk

    from caafseg.io import MAX_OBLIQUE_DEG, axis_obliquity_deg, check_uniform_slices, volume_from_sitk

    pid, flags = str(row["patient_id"]), []
    ct_dir = series_dir(Path(work) / "CT", pid, row["ref_ct_uid"])
    files = list(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(ct_dir), row["ref_ct_uid"]))
    if len(files) != int(row["ct_n_files"]):
        raise StageError("read_ct", f"{pid}: đọc được {len(files)} lát, IDC ghi {row['ct_n_files']}")
    check_uniform_slices(files)
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    img = reader.Execute()
    heads = [pydicom.dcmread(f, stop_before_pixels=True, specific_tags=["SOPInstanceUID", "ImagePositionPatient", "ImageOrientationPatient"])
             for f in files]
    ipp = np.array([[float(v) for v in h.ImagePositionPatient] for h in heads])
    sx, sy, sz = img.GetSpacing()
    grid = SimpleNamespace(vol_zyx=SimpleNamespace(shape=img.GetSize()[::-1]), spacing_zyx=(sz, sy, sx), z_pos=ipp[:, 2], ipp_xy=ipp[:, :2],
                           iop=np.array([float(v) for v in heads[0].ImageOrientationPatient]),
                           sop2idx={str(h.SOPInstanceUID): i for i, h in enumerate(heads)})
    frames, _, _ = read_segment(find_seg(Path(work), pid, row["seg_uid"]), int(row["seg_number"]))
    slices = lidc_reader_slices(frames, grid)

    if max(axis_obliquity_deg(img.GetDirection())) > MAX_OBLIQUE_DEG:
        img.SetDirection([float(v) for v in L.snap_direction(img.GetDirection()).ravel()])
        flags.append("oblique_snapped")
    vol = volume_from_sitk(img, "dicom", {"modality": "CT"})
    m, b = L.index_flip(img, vol)
    idx = np.concatenate([np.column_stack([np.full(int(a.sum()), k), np.argwhere(a)]) for k, a in slices.items()]) @ m.T + b
    gt = np.zeros(vol.shape, np.uint8)
    gt[tuple(idx.T)] = 1
    target = L.make_target(vol, gt, pid)
    if abs(2.0 * target.sphere[3] - float(row["diameter_2d_mm"])) > DIAMETER_TOL_MM:
        raise StageError("seg_map", f"{pid}: đường kính trên lưới CT {2 * target.sphere[3]:.2f} mm khác khảo sát {row['diameter_2d_mm']} mm")
    return L.Case(dataset, pid, pid, index, vol, [target], flags=flags)


def idc_sources(dataset: str, work: Path) -> list[Any]:
    from src.rgsn.clinical_eval_suite import Source

    return [Source(dataset, r["patient_id"], partial(load_case, dataset, Path(work), r, i))
            for i, r in enumerate(load_selected(work, dataset).to_dict("records"))]


# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Chọn và tải RIDER Lung CT / NSCLC-Radiomics từ NCI IDC (SPECS §20.7b)")
    p.add_argument("--dataset", required=True, choices=sorted(COLLECTIONS))
    p.add_argument("--work-dir", required=True, help="Thư mục trên đĩa nhanh: SEG/, CT/ và ba tệp danh sách")
    p.add_argument("--lidc-index", default="data/index/ct_scans.csv", help="Chỉ mục CT của LIDC-IDRI, để kiểm trùng định danh")
    p.add_argument("--nsclc-selected", default="data/NSCLC-Radiogenomics/nsclc_selected.csv", help="66 ca NSCLC đã niêm phong, để kiểm trùng")
    p.add_argument("--min-diameter-mm", type=float, default=3.0)
    p.add_argument("--max-diameter-mm", type=float, default=40.0)
    p.add_argument("--max-slice-thickness-mm", type=float, default=3.05)
    p.add_argument("--min-slices", type=int, default=3)
    p.add_argument("--seg-batch-size", type=int, default=32)
    p.add_argument("--ct-batch-size", type=int, default=16)
    p.add_argument("--dry-run", action="store_true", help="Dừng sau khi khóa danh sách chọn, không tải CT")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    ds, work = a.dataset, Path(a.work_dir)
    for f in (a.lidc_index, a.nsclc_selected):
        if not Path(f).is_file():
            raise SystemExit(f"thiếu {f}: không kiểm được trùng định danh")
    from idc_index import IDCClient

    client = IDCClient()
    fetch_indexes(client)
    seg, ct, other = query_catalog(client, ds)
    picked, flow = pick_series(seg, ct, ds)
    work.mkdir(parents=True, exist_ok=True)
    print(f"[{ds}] IDC {client.get_idc_version()}: {len(seg)} SEG, chọn {len(picked)} (một SEG mỗi bệnh nhân)", flush=True)
    download_series(client, [(r.patient_id, r.seg_uid, int(r.seg_n_files)) for r in picked.itertuples()], work / "SEG", a.seg_batch_size, f"{ds} SEG")

    rows = picked.join(ct, on="ref_ct_uid")
    with ProcessPoolExecutor(max(1, min(8, (os.cpu_count() or 2) - 1))) as ex:
        done = pd.DataFrame(ex.map(partial(survey_one, work), rows.to_dict("records"), chunksize=4))
    survey = done.reindex(columns=["patient_id", "seg_uid", "seg_desc", "total_segments", "ref_ct_uid", "seg_number", "segment_label",
                                   "segment_algorithm", "n_slices", "diameter_2d_mm", "diameter_3d_mm", "error"]).join(ct, on="ref_ct_uid")
    other_name = next(v for k, v in COLLECTIONS.items() if k != ds)
    sel, flow2 = select_cases(survey, known_ids(Path(a.lidc_index), Path(a.nsclc_selected), other, other_name), a.min_diameter_mm,
                              a.max_diameter_mm, a.max_slice_thickness_mm, a.min_slices)
    if sel.empty:
        raise SystemExit(f"[{ds}] không còn ca nào sau khi lọc")
    write_csv(survey, work / f"{ds}_seg_survey.csv")
    sha = write_csv(sel, work / f"{ds}_selected.csv")
    summary = {"dataset": ds, "collection_id": COLLECTIONS[ds], "idc_version": client.get_idc_version(), "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "criteria": {"min_diameter_mm": a.min_diameter_mm, "max_diameter_mm": a.max_diameter_mm,
                            "max_slice_thickness_mm": a.max_slice_thickness_mm, "min_slices": a.min_slices},
               "flow": [{"step": s, "n_patients": n} for s, n in flow + flow2], "n_selected": len(sel), "n_positive_slices": int(sel["n_slices"].sum()),
               "ct_size_gb": round(float(sel["ct_size_mb"].sum()) / 1024, 2),
               "diameter_2d_mm": {k: round(float(v), 2) for k, v in sel["diameter_2d_mm"].describe()[["min", "50%", "max"]].items()},
               "seg_errors": survey.loc[survey["error"] != "", ["patient_id", "error"]].to_dict("records"), "selected_sha256": sha}
    (work / f"{ds}_selection_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for s, n in flow + flow2:
        print(f"  {n:4d} BN  {s}", flush=True)
    print(f"[{ds}] {len(sel)} ca, {summary['ct_size_gb']} GB CT, SHA-256 {sha}", flush=True)
    if not a.dry_run:
        download_series(client, [(r.patient_id, r.ref_ct_uid, int(r.ct_n_files)) for r in sel.itertuples()], work / "CT", a.ct_batch_size, f"{ds} CT")
    return 0


if __name__ == "__main__":
    sys.exit(main())
