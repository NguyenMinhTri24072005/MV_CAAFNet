"""Tải và chọn lọc tập đánh giá lâm sàng ngoại viện NSCLC-Radiogenomics (chỉ CT, bỏ PET) từ NCI IDC.

Thành phần collection `nsclc_radiogenomics` trên IDC (chỉ mục v25):
  CT ≈ 88,8 GB (727 series / 211 BN) · PT ≈ 6,1 GB (480 series) · SEG ≈ 2,5 GB (515 series).
  → Chỉ bỏ PET thì vẫn còn ~89 GB CT; phần tiết kiệm thật sự đến từ việc CHỈ tải đúng chuỗi CT
    mà mặt nạ khối u tham chiếu (1 chuỗi/BN, ~20 GB cho 144 BN, ~9 GB sau lọc ≤ 30 mm).

Các SEG trên IDC gồm 2 nguồn (không có TotalSegmentator):
  - Mặt nạ gốc của collection (`ePAD Generated DSO*`, `3D Slicer segmentation result`, nhóm R01):
    SEMIAUTOMATIC, 1 segment khối u, vẽ trên CT → dùng làm ground truth.
  - Mặt nạ AIMI (`AIMI lung and nodule/FDG tumor ...`): AUTOMATIC hoặc 2 segment (phổi + u),
    một phần vẽ trên PET → loại, vì là nhãn do AI sinh hoặc trộn nhãn phổi.
  Việc chọn dựa trên `seg_index` của IDC: AlgorithmType không chứa AUTOMATIC,
  total_segments == 1, chuỗi được tham chiếu có Modality = CT.

Tiêu chí chọn ca (chốt TRƯỚC khi chạy mô hình, không chỉnh theo kết quả):
  1. Mặt nạ khối u do người vẽ (như trên).
  2. CT có độ dày lát và khoảng cách lát ≤ 2,5 mm, thể tích đều lát (giống tiêu chí scan LUNA16).
  3. Đường kính 2D tương đương (lát có diện tích lớn nhất) ≤ 30 mm — ranh giới lâm sàng "nodule"/"mass".
  4. Mặt nạ lọt khung 64×64 cắt quanh trọng tâm 3D cố định (`center_mode: 3d`, spacing gốc như
     pipeline), chừa lề ≥ 5 px mỗi phía.
  5. ≥ 3 lát dương tính. Lấy TOÀN BỘ bệnh nhân đạt (mặc định `--max-patients 0`).
  Kernel, thuốc cản quang, hãng máy KHÔNG dùng để lọc mà được ghi vào `nsclc_selected.csv`
  để báo cáo phân tầng.

Quy trình:
  0. `--estimate-only`: chỉ đọc chỉ mục IDC (không tải gì), in dung lượng theo từng mức lọc
     và kiểm tra dung lượng trống trên ổ đích. Nếu đã có `nsclc_seg_survey.csv` từ lần
     `--dry-run` trước thì áp đúng bộ lọc để ra con số chính xác.
  1. Tải các SEG khối u đã chọn bằng `s5cmd` song song theo lô.
  2. Đọc từng SEG bằng `pydicom`: lấy `ReferencedSeriesInstanceUID` (CT gốc), đo đường kính,
     lề khung 64×64, kiểm tra trùng SeriesInstanceUID với LIDC-IDRI, áp tiêu chí và in sơ đồ loại trừ.
  3. Chỉ tải đúng các chuỗi CT đã chọn (bỏ PET và các chuỗi CT phụ), có resume.

Cách chạy trên Windows PowerShell:
    $env:PYTHONUTF8="1"
    uv run --with idc-index python tools/download_external_nsclc.py --estimate-only
    uv run --with idc-index python tools/download_external_nsclc.py --dry-run
    uv run --with idc-index python tools/download_external_nsclc.py
"""
from __future__ import annotations

import argparse
import logging
import math
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pydicom
from tqdm import tqdm

DEFAULT_OUT_DIR = Path(
    r"E:\COMPUTER SCIENCE\NAM4_HK1_(2026-2027)\CT208E\MV_CAAFNet\data\NSCLC-Radiogenomics"
)
# Chỉ mục CT của LIDC-IDRI do `src.data.build_index` sinh ra (cột `series_uid`)
DEFAULT_LIDC_INDEX = Path("data/index/ct_scans.csv")
COLLECTION_ID = "nsclc_radiogenomics"
SURVEY_NAME = "nsclc_seg_survey.csv"
PATCH_SIZE = 64  # khớp `common.patch_size` trong configs/data.yaml
CT_INFO_COLS = [
    "ct_size_mb",
    "ct_n_files",
    "ct_desc",
    "ct_manufacturer",
    "ct_thickness_mm",
    "ct_slice_spacing_mm",
    "ct_regular_3d",
    "ct_pixel_spacing_mm",
    "ct_kernel",
    "ct_kvp",
    "ct_contrast",
]


def format_eta(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0:
        return "--"
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}g {m:02d}p {sec:02d}s"
    if m:
        return f"{m}p {sec:02d}s"
    return f"{sec}s"


def format_size(mb: float) -> str:
    return f"{mb / 1024:.2f} GB" if mb >= 1024 else f"{mb:.1f} MB"


def _is_missing(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    return False


def _join_values(v: Any) -> str:
    """Gộp cột REPEATED của IDC (mảng numpy / list) thành chuỗi `a|b`; rỗng nếu thiếu."""
    if _is_missing(v):
        return ""
    if isinstance(v, (list, tuple, np.ndarray)):
        return "|".join(str(x) for x in v if not _is_missing(x))
    return str(v)


def _is_expert_algorithm(algorithm_type: Any) -> bool:
    """True nếu SEG không do thuật toán tự động sinh (MANUAL / SEMIAUTOMATIC / không ghi)."""
    if _is_missing(algorithm_type):
        return True
    kinds = {k.strip().upper() for k in str(algorithm_type).split(",") if k.strip()}
    return "AUTOMATIC" not in kinds


def _download_batch(client: Any, uids: list[str], target_dir: Path, dir_template: str) -> None:
    """Tải song song một lô series DICOM qua `s5cmd` (nhanh gấp ~50× so với gọi từng series lẻ)."""
    if not uids:
        return
    target_dir.mkdir(parents=True, exist_ok=True)
    client.download_from_selection(
        seriesInstanceUID=uids,
        downloadDir=str(target_dir),
        dirTemplate=dir_template,
        quiet=True,
    )


def _fetch_index_with_retry(client: Any, name: str, attempts: int = 5) -> None:
    """Tải chỉ mục phụ của IDC (vài MB, lưu cache trong AppData) và thử lại khi mạng đứt giữa chừng.

    `idc_index` chỉ ghi tệp .parquet sau khi nhận đủ nội dung, nên lần thử lại không gặp tệp hỏng.
    """
    for k in range(1, attempts + 1):
        try:
            client.fetch_index(name)
            return
        except Exception as exc:  # requests.ChunkedEncodingError / ConnectionError / Timeout
            if k == attempts:
                raise SystemExit(
                    f"Không tải được chỉ mục IDC `{name}` sau {attempts} lần ({type(exc).__name__}). "
                    "Kiểm tra mạng rồi chạy lại."
                ) from exc
            wait = 5 * k
            print(f"      Mạng lỗi khi tải chỉ mục `{name}` ({type(exc).__name__}), thử lại sau {wait}s ({k}/{attempts})...")
            time.sleep(wait)


def query_catalog(client: Any) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Trả về (tổng theo modality, toàn bộ SEG kèm chuỗi tham chiếu, thông tin mọi chuỗi CT).

    Thông tin CT (index theo SeriesInstanceUID) gồm dung lượng và thông số chụp lấy từ
    `ct_index`, `volume_geometry_index`, `contrast_index` của IDC — không cần tải ảnh.
    """
    for name in ("seg_index", "ct_index", "volume_geometry_index", "contrast_index"):
        _fetch_index_with_retry(client, name)
    by_modality = client.sql_query(
        f"""
        SELECT Modality, COUNT(*) AS n_series, COUNT(DISTINCT PatientID) AS n_patients,
               SUM(instanceCount) AS n_files, SUM(series_size_MB) AS size_mb
        FROM index
        WHERE collection_id = '{COLLECTION_ID}'
        GROUP BY Modality
        ORDER BY size_mb DESC
        """
    )
    seg_all = client.sql_query(
        f"""
        SELECT i.PatientID, i.SeriesInstanceUID, i.SeriesDescription, i.series_size_MB,
               s.AlgorithmType, s.total_segments,
               s.segmented_SeriesInstanceUID AS ref_uid, r.Modality AS ref_modality
        FROM seg_index s
        JOIN index i ON s.SeriesInstanceUID = i.SeriesInstanceUID
        LEFT JOIN index r ON r.SeriesInstanceUID = s.segmented_SeriesInstanceUID
        WHERE i.collection_id = '{COLLECTION_ID}'
        ORDER BY i.PatientID, i.SeriesInstanceUID
        """
    )
    ct = client.sql_query(
        f"""
        SELECT i.PatientID, i.SeriesInstanceUID, i.SeriesDescription, i.series_size_MB,
               i.instanceCount, i.Manufacturer,
               t.SliceThickness, t.PixelSpacing_row_mm, t.ConvolutionKernel, t.KVP,
               v.slice_spacing_mm, v.regularly_spaced_3d_volume,
               c.ContrastBolusAgent
        FROM index i
        LEFT JOIN ct_index t ON t.SeriesInstanceUID = i.SeriesInstanceUID
        LEFT JOIN volume_geometry_index v ON v.SeriesInstanceUID = i.SeriesInstanceUID
        LEFT JOIN contrast_index c ON c.SeriesInstanceUID = i.SeriesInstanceUID
        WHERE i.collection_id = '{COLLECTION_ID}' AND i.Modality = 'CT'
        """
    )
    ct_info = pd.DataFrame(
        {
            "PatientID": ct["PatientID"].astype(str),
            "ct_size_mb": ct["series_size_MB"].astype(float),
            "ct_n_files": ct["instanceCount"],
            "ct_desc": ct["SeriesDescription"],
            "ct_manufacturer": ct["Manufacturer"],
            "ct_thickness_mm": pd.to_numeric(ct["SliceThickness"], errors="coerce"),
            "ct_slice_spacing_mm": pd.to_numeric(ct["slice_spacing_mm"], errors="coerce"),
            "ct_regular_3d": ct["regularly_spaced_3d_volume"],
            "ct_pixel_spacing_mm": pd.to_numeric(ct["PixelSpacing_row_mm"], errors="coerce"),
            "ct_kernel": ct["ConvolutionKernel"].map(_join_values),
            "ct_kvp": pd.to_numeric(ct["KVP"], errors="coerce"),
            "ct_contrast": ct["ContrastBolusAgent"].map(_join_values),
        }
    )
    ct_info.index = ct["SeriesInstanceUID"].astype(str)
    return by_modality, seg_all, ct_info


def select_expert_segs(seg_all: pd.DataFrame) -> pd.DataFrame:
    """Giữ SEG khối u do người vẽ: không AUTOMATIC, đúng 1 segment, vẽ trên CT."""
    keep = (
        seg_all["AlgorithmType"].map(_is_expert_algorithm)
        & (seg_all["total_segments"] == 1)
        & (seg_all["ref_modality"] == "CT")
    )
    return seg_all[keep].copy()


def ct_geometry_ok(ct_info: pd.DataFrame, max_thickness_mm: float) -> pd.Series:
    """Tiêu chí 2: độ dày lát và khoảng cách lát ≤ ngưỡng, thể tích đều lát (thiếu spacing → dùng độ dày)."""
    spacing = ct_info["ct_slice_spacing_mm"].fillna(ct_info["ct_thickness_mm"])
    # Chỉ loại khi IDC ghi rõ False (kể cả numpy.bool_); thiếu thông tin thì giữ
    regular = ct_info["ct_regular_3d"].map(lambda v: str(v) != "False")
    return (ct_info["ct_thickness_mm"] <= max_thickness_mm) & (spacing <= max_thickness_mm) & regular


def select_cases(
    survey: pd.DataFrame, ct_info: pd.DataFrame, args: argparse.Namespace
) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    """Áp tiêu chí 2–5 lên bảng khảo sát SEG; trả về (ca được chọn, sơ đồ loại trừ theo số BN)."""
    flow: list[tuple[str, int]] = []
    if survey.empty or "ref_ct_uid" not in survey.columns:
        return survey.iloc[0:0].copy(), flow

    df = survey.drop(columns=[c for c in CT_INFO_COLS if c in survey.columns]).copy()
    df["ref_ct_uid"] = df["ref_ct_uid"].astype(str)
    df = df.join(ct_info[CT_INFO_COLS], on="ref_ct_uid")
    geo_ok = ct_geometry_ok(ct_info, args.max_slice_thickness_mm)
    df["ct_geometry_ok"] = df["ref_ct_uid"].map(geo_ok).fillna(False).astype(bool)

    def step(label: str, keep: pd.Series) -> None:
        nonlocal df
        df = df[keep.fillna(False).astype(bool)]
        flow.append((label, int(df["patient_id"].nunique())))

    flow.append(("SEG khối u do người vẽ đã khảo sát", int(df["patient_id"].nunique())))
    step("Đọc được mặt nạ 1 segment, không rỗng", (df["error"].fillna("") == "") & df["ct_size_mb"].notna())
    step(f"CT dày lát & khoảng cách lát ≤ {args.max_slice_thickness_mm:g} mm, đều lát", df["ct_geometry_ok"])
    step(f"≥ {args.min_slices} lát dương tính", df["n_slices"] >= args.min_slices)
    step(f"Đường kính 2D ≤ {args.max_diameter_mm:g} mm", df["diameter_2d_mm"] <= args.max_diameter_mm)
    if "fit_margin_px" in df.columns:
        step(
            f"Lọt khung {PATCH_SIZE}×{PATCH_SIZE} quanh tâm 3D, lề ≥ {args.min_margin_px} px",
            df["fit_margin_px"] >= args.min_margin_px,
        )
    else:
        # Bảng khảo sát cũ chưa có lề tâm 3D → xấp xỉ bằng hộp bao từng lát
        step(
            f"Hộp bao ≤ {PATCH_SIZE - 2 * args.min_margin_px} px (xấp xỉ, bảng khảo sát cũ)",
            df["max_bbox_px"] <= PATCH_SIZE - 2 * args.min_margin_px,
        )

    valid = df.sort_values(["diameter_2d_mm", "patient_id"]).drop_duplicates(subset=["patient_id"], keep="first")
    if args.max_patients > 0 and len(valid) > args.max_patients:
        idx = np.linspace(0, len(valid) - 1, args.max_patients, dtype=int)
        valid = valid.iloc[idx]
        flow.append((f"Lấy mẫu đều theo đường kính còn {args.max_patients} BN", len(valid)))
    return valid.copy(), flow


def print_flow(flow: list[tuple[str, int]]) -> None:
    prev = None
    for label, n in flow:
        drop = "" if prev is None else f"  (loại {prev - n})"
        print(f"        → {label:62s}: {n:3d} BN{drop}")
        prev = n


def _free_space_mb(path: Path) -> float | None:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free / 2**20
    except OSError:
        return None


def _read_uid_lines(path: Path) -> set[str]:
    return set(path.read_text(encoding="utf-8").splitlines()) if path.exists() else set()


def print_estimate(
    by_modality: pd.DataFrame,
    seg_all: pd.DataFrame,
    seg_meta: pd.DataFrame,
    ct_info: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    """In dung lượng theo từng mức lọc, chỉ dựa trên chỉ mục IDC (+ bảng khảo sát nếu đã có)."""
    out_dir: Path = args.out_dir

    print("\n=== Ước tính dung lượng NSCLC-Radiogenomics (chỉ đọc chỉ mục IDC, chưa tải gì) ===")
    print("  Toàn collection theo modality:")
    for _, r in by_modality.iterrows():
        print(
            f"    - {str(r['Modality']):4s}: {int(r['n_series']):4d} series | {int(r['n_patients']):3d} BN | "
            f"{int(r['n_files']):7d} tệp | {format_size(float(r['size_mb']))}"
        )
    print(f"    Tổng cả collection: {format_size(float(by_modality['size_mb'].sum()))}")

    print("\n  Các mức lọc (càng xuống càng ít):")
    print(
        f"    [A] Bỏ PET + SEG, giữ MỌI chuỗi CT                 : {len(ct_info):4d} series | "
        f"{ct_info['PatientID'].nunique():3d} BN | {format_size(float(ct_info['ct_size_mb'].sum()))}"
    )
    ref = ct_info.loc[ct_info.index.isin(seg_meta["ref_uid"].dropna().astype(str))]
    print(
        f"    [B] Chỉ CT được SEG khối u (người vẽ) tham chiếu   : {len(ref):4d} series | "
        f"{ref['PatientID'].nunique():3d} BN | {format_size(float(ref['ct_size_mb'].sum()))}"
    )
    print(f"        SEG bị loại (AI tự động / 2 segment phổi+u / vẽ trên PET): {len(seg_all) - len(seg_meta)} series.")
    ref_ok = ref[ct_geometry_ok(ref, args.max_slice_thickness_mm)]
    print(
        f"    [B2] + dày lát ≤ {args.max_slice_thickness_mm:g} mm, đều lát                 : {len(ref_ok):4d} series | "
        f"{ref_ok['PatientID'].nunique():3d} BN | {format_size(float(ref_ok['ct_size_mb'].sum()))}"
    )
    if len(ref_ok):
        s = ref_ok["ct_size_mb"]
        print(f"        (mỗi chuỗi CT: min {s.min():.0f} MB · trung vị {s.median():.0f} MB · max {s.max():.0f} MB)")

    seg_mb = float(seg_meta["series_size_MB"].sum())
    done_seg = _read_uid_lines(out_dir / "SEG" / "_ALL_TUMOR_SEG_DONE.txt")
    seg_todo_mb = float(seg_meta.loc[~seg_meta["SeriesInstanceUID"].isin(done_seg), "series_size_MB"].sum())
    print(
        f"    SEG khối u cần tải cho --dry-run (Bước 1): {len(seg_meta)} series | {format_size(seg_mb)}"
        f" (còn thiếu {format_size(seg_todo_mb)})"
    )

    survey_csv = out_dir / SURVEY_NAME
    if survey_csv.exists():
        survey = pd.read_csv(survey_csv)
        survey = survey[survey["seg_uid"].isin(set(seg_meta["SeriesInstanceUID"]))]
        n_surveyed = survey["seg_uid"].nunique()
        valid, flow = select_cases(survey, ct_info, args)
        need_ct_mb = float(valid["ct_size_mb"].sum())
        print(f"    [C] Sau đủ tiêu chí — dựa trên {SURVEY_NAME} ({n_surveyed}/{len(seg_meta)} SEG đã khảo sát):")
        print_flow(flow)
        print(f"        {len(valid)} BN | {format_size(need_ct_mb)}  ← CON SỐ SẼ TẢI Ở BƯỚC 3")
        if n_surveyed < len(seg_meta) or "fit_margin_px" not in survey.columns:
            print("        (Bảng khảo sát chưa đủ/chưa mới → chạy lại --dry-run để có con số chính xác.)")
    else:
        need_ct_mb = float(ref_ok["ct_size_mb"].sum())
        print(f"    [C] Chưa có {SURVEY_NAME} nên chưa biết bao nhiêu ca qua lọc đường kính/khung 64×64.")
        print(f"        Tối đa {format_size(need_ct_mb)} (mức [B2]); chạy --dry-run để có con số chính xác.")

    done_ct = _read_uid_lines(out_dir / "CT" / "_DONE_CT_UIDS.txt")
    if done_ct:
        have_mb = float(ct_info.loc[ct_info.index.isin(done_ct), "ct_size_mb"].sum())
        print(f"    CT đã tải sẵn trên đĩa: {len(done_ct)} series (~{format_size(have_mb)}).")

    free_mb = _free_space_mb(out_dir)
    if free_mb is not None:
        need_total = need_ct_mb + seg_todo_mb
        status = "ĐỦ" if free_mb > need_total * 1.1 else "KHÔNG ĐỦ (cần dư ≥ 10%)"
        print(f"\n  Dung lượng trống trên ổ đích ({out_dir.anchor}): {format_size(free_mb)} → {status} cho ~{format_size(need_total)}.")


def _extract_seg_info(dcm_path: Path) -> dict[str, Any] | None:
    """Đọc 1 tệp DICOM-SEG để lấy ReferencedSeriesInstanceUID và hình thái khối u."""
    try:
        ds = pydicom.dcmread(str(dcm_path))
    except Exception as exc:
        return {"seg_file": str(dcm_path), "error": f"dcmread: {exc}"}

    patient_id = str(getattr(ds, "PatientID", ""))
    seg_uid = str(getattr(ds, "SeriesInstanceUID", ""))
    seg_desc = str(getattr(ds, "SeriesDescription", ""))

    # Mặt nạ nhiều segment (vd. phổi + u của AIMI) sẽ bị gộp nếu đọc `arr > 0` → loại
    seg_seq = getattr(ds, "SegmentSequence", None)
    n_segments = len(seg_seq) if seg_seq else 1
    if n_segments > 1:
        return {
            "patient_id": patient_id,
            "seg_uid": seg_uid,
            "seg_desc": seg_desc,
            "n_segments": n_segments,
            "seg_file": str(dcm_path),
            "error": f"multi_segment({n_segments})",
        }

    # 1. Lấy SeriesInstanceUID của chuỗi CT gốc mà bác sĩ đã vẽ
    ref_ct_uid = ""
    ref_seq = getattr(ds, "ReferencedSeriesSequence", None)
    if ref_seq and len(ref_seq) > 0:
        ref_ct_uid = str(getattr(ref_seq[0], "SeriesInstanceUID", ""))

    # 2. Lấy PixelSpacing (mm/pixel) từ Shared hoặc PerFrame FunctionalGroups
    sy = sx = None
    for attr in ("SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence"):
        seq = getattr(ds, attr, None)
        if seq and len(seq) > 0:
            pm = getattr(seq[0], "PixelMeasuresSequence", None)
            if pm and len(pm) > 0 and hasattr(pm[0], "PixelSpacing"):
                sy, sx = float(pm[0].PixelSpacing[0]), float(pm[0].PixelSpacing[1])
                break
    if sy is None and hasattr(ds, "PixelSpacing"):
        sy, sx = float(ds.PixelSpacing[0]), float(ds.PixelSpacing[1])

    # 3. Đọc mảng mặt nạ nhị phân để đo số lát, diện tích lớn nhất, bbox (px) và đường kính 2D (mm)
    try:
        arr = ds.pixel_array
    except Exception as exc:
        return {
            "patient_id": patient_id,
            "seg_uid": seg_uid,
            "ref_ct_uid": ref_ct_uid,
            "seg_file": str(dcm_path),
            "error": f"pixel_array: {exc}",
        }

    if arr.ndim == 2:
        arr = arr[None, ...]
    mask = arr > 0
    slice_areas = mask.sum(axis=(1, 2))
    pos_idx = np.flatnonzero(slice_areas > 0)
    if len(pos_idx) == 0:
        return {
            "patient_id": patient_id,
            "seg_uid": seg_uid,
            "seg_desc": seg_desc,
            "ref_ct_uid": ref_ct_uid,
            "n_slices": 0,
            "seg_file": str(dcm_path),
            "error": "empty_mask",
        }

    max_h_px = 0
    max_w_px = 0
    for z in pos_idx:
        ys, xs = np.nonzero(mask[z])
        max_h_px = max(max_h_px, int(ys.max() - ys.min() + 1))
        max_w_px = max(max_w_px, int(xs.max() - xs.min() + 1))

    # 4. Lề khung 64×64 khi cắt quanh trọng tâm 3D cố định (như preprocess, `center_mode: 3d`):
    #    patch phủ hàng [cy - 32, cy + 32) và cột [cx - 32, cx + 32); lề = số pixel trống ở phía chật nhất
    #    (< 0 nghĩa là mặt nạ bị cắt cụt). Trọng tâm trong mặt phẳng không phụ thuộc thứ tự frame.
    _, ys_all, xs_all = np.nonzero(mask)
    cy3, cx3 = int(round(float(ys_all.mean()))), int(round(float(xs_all.mean())))
    half = PATCH_SIZE // 2
    fit_margin_px = int(
        min(
            ys_all.min() - (cy3 - half),
            (cy3 + half - 1) - ys_all.max(),
            xs_all.min() - (cx3 - half),
            (cx3 + half - 1) - xs_all.max(),
        )
    )

    max_area_px = int(slice_areas[pos_idx].max())
    max_bbox_px = max(max_h_px, max_w_px)
    if sy is not None and sx is not None:
        diam_eq_mm = 2.0 * math.sqrt(max_area_px * sy * sx / math.pi)
        max_bbox_mm = max(max_h_px * sy, max_w_px * sx)
    else:
        diam_eq_mm = float("nan")
        max_bbox_mm = float("nan")

    return {
        "patient_id": patient_id,
        "seg_uid": seg_uid,
        "seg_desc": seg_desc,
        "n_segments": n_segments,
        "ref_ct_uid": ref_ct_uid,
        "n_slices": int(len(pos_idx)),
        "max_area_px": max_area_px,
        "max_bbox_px": int(max_bbox_px),
        "fit_margin_px": fit_margin_px,
        "spacing_y_mm": sy,
        "spacing_x_mm": sx,
        "diameter_2d_mm": round(diam_eq_mm, 2) if math.isfinite(diam_eq_mm) else float("nan"),
        "max_bbox_mm": round(max_bbox_mm, 2) if math.isfinite(max_bbox_mm) else float("nan"),
        "seg_file": str(dcm_path),
        "error": "",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Thư mục đích trên ổ D:\\")
    parser.add_argument(
        "--lidc-index", type=Path, default=DEFAULT_LIDC_INDEX, help="CSV chỉ mục CT LIDC (cột series_uid) để kiểm 0%% trùng lặp"
    )
    parser.add_argument(
        "--max-diameter-mm", type=float, default=30.0, help="Đường kính 2D tối đa (mm); 30 = ranh giới nodule/mass"
    )
    parser.add_argument(
        "--max-slice-thickness-mm", type=float, default=2.5, help="Độ dày & khoảng cách lát CT tối đa (mm), như LUNA16"
    )
    parser.add_argument(
        "--min-margin-px",
        type=int,
        default=5,
        help="Lề tối thiểu (px) giữa mặt nạ và biên khung 64×64 cắt quanh trọng tâm 3D",
    )
    parser.add_argument("--min-slices", type=int, default=3, help="Số lát dương tính tối thiểu mỗi nốt")
    parser.add_argument(
        "--max-patients",
        type=int,
        default=0,
        help="Số bệnh nhân tối đa tải CT (0 = lấy toàn bộ ca thỏa tiêu chí, mặc định)",
    )
    parser.add_argument("--seg-batch-size", type=int, default=40, help="Số series SEG tải song song mỗi lô s5cmd")
    parser.add_argument("--ct-batch-size", type=int, default=4, help="Số series CT tải song song mỗi lô s5cmd")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--estimate-only",
        action="store_true",
        help="Chỉ đọc chỉ mục IDC và in dung lượng theo từng mức lọc + dung lượng trống, KHÔNG tải gì",
    )
    mode.add_argument("--dry-run", action="store_true", help="Chỉ tải SEG + lọc + in dung lượng CT chính xác, chưa tải CT")
    args = parser.parse_args()

    # Tắt bớt log INFO dày đặc của idc_index để giữ thanh tqdm sạch đẹp
    logging.getLogger("idc_index").setLevel(logging.WARNING)
    logging.getLogger("root").setLevel(logging.WARNING)

    try:
        from idc_index import IDCClient
    except ImportError as exc:
        raise SystemExit(
            "Thiếu thư viện `idc-index`. Hãy chạy bằng:\n"
            "  uv run --with idc-index python tools/download_external_nsclc.py --estimate-only"
        ) from exc

    out_dir: Path = args.out_dir
    seg_root = out_dir / "SEG"
    ct_root = out_dir / "CT"

    print(f"[0/3] Khởi tạo IDCClient & truy vấn chỉ mục `{COLLECTION_ID}`...", flush=True)
    client = IDCClient.client()
    by_modality, seg_all, ct_info = query_catalog(client)
    seg_meta = select_expert_segs(seg_all)

    if args.estimate_only:
        print_estimate(by_modality, seg_all, seg_meta, ct_info, args)
        print("\nĐang bật --estimate-only → không tải gì. Bước tiếp: --dry-run (chỉ tải SEG) hoặc chạy thật.")
        return 0

    if seg_meta.empty:
        raise SystemExit("Không tìm thấy SEG khối u nào do người vẽ trên CT — kiểm tra lại phiên bản chỉ mục IDC.")

    print("      Phân loại các series SEG hiện có trên IDC:")
    for desc, grp in seg_all.groupby("SeriesDescription", dropna=False):
        n_keep = int(grp["SeriesInstanceUID"].isin(seg_meta["SeriesInstanceUID"]).sum())
        print(f"        - {str(desc):62s}: {len(grp):3d} series ({grp['series_size_MB'].sum():7.1f} MB) | giữ {n_keep}")
    total_seg_mb = float(seg_meta["series_size_MB"].sum())
    print(
        f"      → Chọn tải {len(seg_meta)}/{len(seg_all)} series SEG khối u do người vẽ "
        f"({seg_meta['PatientID'].nunique()} BN, ~{format_size(total_seg_mb)})."
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Bước 1: Tải song song SEG theo lô bằng s5cmd (nhanh gấp ~50×) ---
    done_seg_marker = seg_root / "_ALL_TUMOR_SEG_DONE.txt"
    done_seg_uids = _read_uid_lines(done_seg_marker)
    # Chỉ coi là đã có nếu thư mục thực sự chứa tệp .dcm (marker có thể ghi trước khi lô bị ngắt)
    have_seg_uids: set[str] = set()
    if seg_root.exists():
        for p in seg_root.iterdir():
            if p.is_dir() and "__" in p.name and any(p.rglob("*.dcm")):
                have_seg_uids.add(p.name.split("__", 1)[1])

    todo_seg = seg_meta[~seg_meta["SeriesInstanceUID"].isin(have_seg_uids)].copy()
    t0 = time.perf_counter()
    if len(todo_seg) > 0:
        todo_uids = todo_seg["SeriesInstanceUID"].tolist()
        todo_sizes = todo_seg["series_size_MB"].astype(float).tolist()
        pbar_seg = tqdm(total=len(todo_uids), desc="Bước 1/3 Tải SEG (song song)", unit="series", dynamic_ncols=True)
        for i in range(0, len(todo_uids), args.seg_batch_size):
            batch_uids = todo_uids[i : i + args.seg_batch_size]
            batch_mb = sum(todo_sizes[i : i + args.seg_batch_size])
            _download_batch(client, batch_uids, seg_root, "%PatientID__%SeriesInstanceUID")
            done_seg_uids.update(batch_uids)
            done_seg_marker.write_text("\n".join(sorted(done_seg_uids)), encoding="utf-8")
            elapsed = max(time.perf_counter() - t0, 1e-6)
            done_cnt = min(i + len(batch_uids), len(todo_uids))
            eta = elapsed * (len(todo_uids) - done_cnt) / max(done_cnt, 1)
            pbar_seg.set_postfix_str(f"lô {batch_mb:.1f} MB | ETA {format_eta(eta)}")
            pbar_seg.update(len(batch_uids))
        pbar_seg.close()
    else:
        print("      Tất cả series SEG khối u đã có sẵn trên đĩa (bỏ qua tải lại).")
    print(f"      Xong Bước 1 trong {format_eta(time.perf_counter() - t0)}.\n", flush=True)

    # --- Bước 2: Phân tích SEG bằng pydicom & lọc theo tiêu chí ---
    print("[2/3] Phân tích tệp SEG (đường kính, lề khung 64×64, kiểm tra 0% trùng LIDC)...", flush=True)
    # Chỉ đọc thư mục của SEG đã chọn (bỏ qua SEG AIMI còn sót từ các lần chạy trước)
    wanted_seg_uids = set(seg_meta["SeriesInstanceUID"])
    seg_files = sorted(
        f
        for p in seg_root.iterdir()
        if p.is_dir() and "__" in p.name and p.name.split("__", 1)[1] in wanted_seg_uids
        for f in p.rglob("*.dcm")
    )
    records = []
    for f in tqdm(seg_files, desc="Bước 2/3 Soi SEG", unit="file", dynamic_ncols=True):
        info = _extract_seg_info(f)
        if info:
            records.append(info)

    df = pd.DataFrame(records)
    if df.empty:
        raise SystemExit(f"Không đọc được tệp SEG nào trong {seg_root} — kiểm tra lại Bước 1.")
    for col in ("patient_id", "ref_ct_uid", "n_slices", "diameter_2d_mm", "max_bbox_px", "fit_margin_px"):
        if col not in df.columns:
            df[col] = np.nan
    df["ref_ct_uid"] = df["ref_ct_uid"].fillna("").astype(str)
    df = df.join(ct_info[CT_INFO_COLS], on="ref_ct_uid")
    survey_csv = out_dir / SURVEY_NAME
    df.to_csv(survey_csv, index=False, encoding="utf-8-sig")
    n_missing = len(wanted_seg_uids - set(df["seg_uid"].dropna()))
    if n_missing:
        print(f"      CẢNH BÁO: {n_missing}/{len(wanted_seg_uids)} SEG chưa có tệp trên đĩa → chạy lại để tải bù.")

    # Kiểm tra trùng lặp với LIDC-IDRI qua chỉ mục CT của LIDC
    if args.lidc_index.exists():
        lidc_df = pd.read_csv(args.lidc_index)
        uid_col = next((c for c in lidc_df.columns if "series" in c.lower() and "uid" in c.lower()), None)
        if uid_col is None:
            print(f"      CẢNH BÁO: {args.lidc_index} không có cột SeriesInstanceUID → KHÔNG kiểm tra được trùng LIDC.")
        else:
            lidc_uids = set(lidc_df[uid_col].astype(str))
            lidc_overlap = int(df["ref_ct_uid"].isin(lidc_uids).sum())
            print(f"      Kiểm tra trùng SeriesInstanceUID với LIDC-IDRI ({len(lidc_uids)} chuỗi): {lidc_overlap} ca trùng.")
    else:
        print(f"      CẢNH BÁO: không thấy {args.lidc_index} → KHÔNG kiểm tra được trùng LIDC (dùng --lidc-index).")

    valid, flow = select_cases(df, ct_info, args)
    selected_csv = out_dir / "nsclc_selected.csv"
    valid.to_csv(selected_csv, index=False, encoding="utf-8-sig")

    total_ct_mb = float(valid["ct_size_mb"].sum())
    print("      Sơ đồ loại trừ (số bệnh nhân):")
    print_flow(flow)
    if len(valid) > 0:
        print(
            f"      Dải đường kính đã chọn: {valid['diameter_2d_mm'].min():.1f} – {valid['diameter_2d_mm'].max():.1f} mm"
            f" | Tổng số lát dương tính: {int(valid['n_slices'].sum())}."
        )
        print(
            "      Phân tầng (không dùng để lọc): kernel "
            + ", ".join(f"{k or '?'}={n}" for k, n in valid["ct_kernel"].fillna("").value_counts().items())
            + f" | có thuốc cản quang {int((valid['ct_contrast'].fillna('') != '').sum())}/{len(valid)}"
        )
    print(f"      Ước lượng dung lượng CT cần tải: {total_ct_mb:.1f} MB (~{total_ct_mb / 1024:.2f} GB).")
    free_mb = _free_space_mb(out_dir)
    if free_mb is not None:
        print(f"      Dung lượng trống trên {out_dir.anchor}: {format_size(free_mb)}.")
    print(f"      Đã lưu bảng khảo sát: {survey_csv}")
    print(f"      Đã lưu danh sách chọn: {selected_csv}\n", flush=True)

    if args.dry_run:
        print("Đang bật --dry-run → Dừng trước khi tải CT. Bỏ --dry-run để bắt đầu tải CT.")
        return 0

    if free_mb is not None and free_mb < total_ct_mb * 1.1:
        raise SystemExit(
            f"Không đủ dung lượng trống ({format_size(free_mb)}) cho ~{format_size(total_ct_mb)} CT (+10% dự phòng)."
        )

    # --- Bước 3: Tải song song các chuỗi CT đã chọn theo lô bằng s5cmd ---
    done_ct_marker = ct_root / "_DONE_CT_UIDS.txt"
    done_ct_uids = _read_uid_lines(done_ct_marker)

    todo_ct = valid[~valid["ref_ct_uid"].isin(done_ct_uids)].copy()
    print(
        f"[3/3] Bắt đầu tải {len(todo_ct)}/{len(valid)} chuỗi CT còn lại "
        f"(~{todo_ct['ct_size_mb'].sum() / 1024:.2f} GB) về {ct_root}...",
        flush=True,
    )
    t_ct = time.perf_counter()
    if len(todo_ct) > 0:
        todo_ct_uids = todo_ct["ref_ct_uid"].tolist()
        todo_ct_sizes = todo_ct["ct_size_mb"].astype(float).tolist()
        rem_total_mb = sum(todo_ct_sizes)
        done_mb = 0.0
        pbar_ct = tqdm(total=round(rem_total_mb, 1), desc="Bước 3/3 Tải CT (song song)", unit="MB", dynamic_ncols=True)
        for i in range(0, len(todo_ct_uids), args.ct_batch_size):
            batch_uids = todo_ct_uids[i : i + args.ct_batch_size]
            batch_mb = sum(todo_ct_sizes[i : i + args.ct_batch_size])
            _download_batch(client, batch_uids, ct_root, "%PatientID__%SeriesInstanceUID")
            done_ct_uids.update(batch_uids)
            done_ct_marker.write_text("\n".join(sorted(done_ct_uids)), encoding="utf-8")
            done_mb += batch_mb
            elapsed = max(time.perf_counter() - t_ct, 1e-6)
            speed = done_mb / elapsed
            eta = (rem_total_mb - done_mb) / speed if speed > 0 else float("inf")
            done_bn = min(i + len(batch_uids), len(todo_ct_uids))
            pbar_ct.set_postfix_str(f"BN {done_bn}/{len(todo_ct_uids)} | {speed:.1f} MB/s | ETA {format_eta(eta)}")
            pbar_ct.update(round(batch_mb, 1))
        pbar_ct.close()

    print(f"\nHOÀN TẤT! Đã tải xong {len(valid)} bệnh nhân NSCLC-Radiogenomics trong {format_eta(time.perf_counter() - t_ct)}.")
    print(f"Thư mục dữ liệu: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
