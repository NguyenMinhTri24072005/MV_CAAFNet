"""Golden test Detector §16.1 trên **10 ca thật** (5 NSCLC + 5 LUNA16 hướng đơn vị) đọc từ DICOM / MHD gốc qua
`caafseg.io` — dữ liệu Local, tự bỏ qua khi thiếu (CI không có dữ liệu y tế).

Ba tầng kiểm, thiết kế cho CPU yếu (i3-1005G1 ~1,3 s / cửa sổ 96³; cả tệp ~3–4 phút ở chế độ mặc định):
1. **Tiền xử lý 10/10** (`caafseg.detect.preprocess`, đúng đường phục vụ) khớp `preprocess_3d` = `scans.csv` của dữ liệu
   đánh giá bundle: hộp phổi `crop_zyx` (từng voxel), kích thước / spacing gốc, hướng gốc, cờ fallback, `air_liters`,
   `hu_mean` / `hu_std` (làm tròn 4 chữ số của CSV). Ca `R01-081` (lệch hộp CP-15, `Z8`) còn kiểm: bộ đọc DICOM của app
   trùng từng bit bộ đọc đóng băng `preprocess_lidc.read_ct_series`, hộp v1 = `(269, 202, 292)` (= `scans.csv`), hộp v2
   = `(269, 246, 316)` (= số đo benchmark CP-15) → nguyên nhân là phiên bản thuật toán hộp phổi, không phải bộ đọc.
2. **ONNX ↔ PyTorch 10/10 trên cửa sổ chứa nốt thật**: với ứng viên TP của nốt thật và ứng viên Top-1 trong
   `candidates.csv` của run PyTorch (`experiments/detect/luna16/scpm_baseline_s42/eval_det_*_test_best`), chạy ONNX đúng
   các cửa sổ 96³ phủ tâm ứng viên (theo lưới `sw_stride_cpu` + luật bỏ dải rìa của `froc.decode_window`), giải mã, lấy
   ứng viên điểm cao nhất trong 3 mm: `|Δscore| ≤ 1e-3`, lệch tâm `≤ 0,5 mm`, cùng voxel nguyên trên khối gốc.
3. **Full-scan** `caafseg.detect` (đủ lưới cửa sổ + Sphere NMS + ánh xạ ngược): mặc định 1 ca thật nhỏ nhất (LUNA16
   36 cửa sổ ≈ 50 s); `CAAFSEG_GOLDEN_DETECT_FULL=1` → cả 10 ca (~25 phút trên i3). Top-5 khớp PyTorch như tầng 2.

Đường dẫn: bundle = `GOLDEN_SPEC` (`D0@1.0.0`, `archived` từ Phase 20.3; tham chiếu PyTorch ở dưới là của đúng run này) của
`app/models/registry_detect.yaml` trong `CAAFSEG_MODEL_STORE` (mặc định
`<repo>/models`); NSCLC = `data/NSCLC-Radiogenomics/CT`; LUNA16 = `CAAFSEG_LUNA16_RAW` hoặc `raw_dir` của
`data/interim/luna16/preprocess_summary.json`; `data/detect_3d/{nsclc,luna16}/scans.csv`; tham chiếu PyTorch =
`CAAFSEG_DETECT_REF_DIR` (mặc định thư mục run trên). `CAAFSEG_GOLDEN_REQUIRED=1` → thiếu dữ liệu là **lỗi** thay vì
bỏ qua (dùng trên máy có đủ dữ liệu để chắc chắn 10/10 ca thật sự chạy).

**Tham chiếu PyTorch chạy CUDA + AMP fp16** (`eval_det`, `train.amp`), còn ONNX chạy fp32 — điểm tham chiếu bị lượng tử
về lưới fp16 (bước 2⁻¹¹ ≈ 4,9e-4 quanh 0,5–1).
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import REPO_ROOT
from golden_cases import luna16_raw_dir, model_store

GOLDEN_SPEC = "caafdet-luna16-scpm_baseline@1.0.0"
N_PER_DATASET = 5
Z8_CASE = "R01-081"
SCORE_TOL = 1e-3
CENTER_TOL_MM = 0.5
MATCH_RADIUS_MM = 3.0
FULL = os.environ.get("CAAFSEG_GOLDEN_DETECT_FULL", "").strip() in ("1", "true", "yes")
REQUIRED = os.environ.get("CAAFSEG_GOLDEN_REQUIRED", "").strip() in ("1", "true", "yes")
REF_DIR = Path(os.environ.get("CAAFSEG_DETECT_REF_DIR",
                              REPO_ROOT / "experiments" / "detect" / "luna16" / "scpm_baseline_s42"))
NSCLC_CT = REPO_ROOT / "data" / "NSCLC-Radiogenomics" / "CT"
EVAL_DIRS = {"nsclc": "eval_det_nsclc_test_best", "luna16": "eval_det_luna16_test_best"}


# ---------------------------------------------------------------------------
# Chọn ca (nhẹ: chỉ đọc CSV) — chạy lúc thu thập test
# ---------------------------------------------------------------------------
def _read_csv(path: Path):
    import pandas as pd

    return pd.read_csv(path, dtype={"scan_id": str, "patient_id": str, "series_uid": str})


def _select_cases() -> tuple[list[dict], list[str]]:
    """5 ca NSCLC (luôn gồm `R01-081`) + 5 ca LUNA16 hướng đơn vị của tập test có ≥ 1 TP trong tham chiếu PyTorch,
    ưu tiên hộp phổi nhỏ (chạy nhanh). Trả `(ca, lý do thiếu)`."""
    missing = []
    cases: list[dict] = []
    for ds in ("nsclc", "luna16"):
        scans_csv = REPO_ROOT / "data" / "detect_3d" / ds / "scans.csv"
        ref_csv = REF_DIR / EVAL_DIRS[ds] / "candidates.csv"
        if not scans_csv.is_file() or not ref_csv.is_file():
            missing.append(f"{ds}: thiếu {scans_csv if not scans_csv.is_file() else ref_csv}")
            continue
        sc = _read_csv(scans_csv)
        ref = _read_csv(ref_csv)
        sc = sc[sc["scan_id"].isin(set(ref.loc[ref["status"] == "TP", "scan_id"]))]
        if ds == "nsclc":
            if not NSCLC_CT.is_dir():
                missing.append(f"nsclc: thiếu {NSCLC_CT}")
                continue
            sc = sc[[any(p.is_dir() for p in NSCLC_CT.glob(f"{s}__*")) for s in sc["scan_id"]]]
            path_of = {s: sorted(p for p in NSCLC_CT.glob(f"{s}__*") if p.is_dir())[0] for s in sc["scan_id"]}
        else:
            raw = luna16_raw_dir()
            idx_csv = REPO_ROOT / "data" / "index" / "luna16_scans.csv"
            if raw is None or not raw.is_dir() or not idx_csv.is_file():
                missing.append("luna16: thiếu .mhd gốc (CAAFSEG_LUNA16_RAW) hoặc data/index/luna16_scans.csv")
                continue
            idx = _read_csv(idx_csv).set_index("series_uid")
            sc = sc[sc["scan_id"].map(lambda s: s in idx.index and str(idx.loc[s, "direction_is_identity"]) == "True")]
            path_of = {s: raw / str(idx.loc[s, "mhd_rel_path"]) for s in sc["scan_id"]}
            sc = sc[[path_of[s].is_file() for s in sc["scan_id"]]]
        sc = sc.assign(_vox=sc["crop_d"] * sc["crop_h"] * sc["crop_w"]).sort_values(["_vox", "scan_id"])
        ids = list(sc["scan_id"])
        if ds == "nsclc" and Z8_CASE in ids:
            ids = [Z8_CASE] + [s for s in ids if s != Z8_CASE]
        for sid in ids[:N_PER_DATASET]:
            row = sc[sc["scan_id"] == sid].iloc[0].to_dict()
            cases.append({"dataset": ds, "scan_id": sid, "path": path_of[sid], "row": row,
                          "ref": ref[ref["scan_id"] == sid].sort_values("rank").reset_index(drop=True),
                          "id": f"{ds}-{sid[-12:]}"})
        if len([c for c in cases if c["dataset"] == ds]) < N_PER_DATASET:
            missing.append(f"{ds}: chỉ có {len([c for c in cases if c['dataset'] == ds])} ca đủ dữ liệu")
    return cases, missing


CASES, MISSING = _select_cases()
CASE_IDS = [c["id"] for c in CASES]
SMALLEST = min(CASES, key=lambda c: c["row"]["_vox"])["id"] if CASES else None


def test_golden_data_present():
    """Đủ 10 ca thật. Thiếu dữ liệu → bỏ qua (CI), trừ khi `CAAFSEG_GOLDEN_REQUIRED=1` → lỗi."""
    if len(CASES) == 2 * N_PER_DATASET and not MISSING:
        assert sorted({c["dataset"] for c in CASES}) == ["luna16", "nsclc"]
        assert Z8_CASE in {c["scan_id"] for c in CASES}
        return
    msg = "; ".join(MISSING) or f"chỉ có {len(CASES)} ca"
    if REQUIRED:
        pytest.fail(f"CAAFSEG_GOLDEN_REQUIRED=1 nhưng thiếu dữ liệu golden detect: {msg}")
    pytest.skip(f"thiếu dữ liệu golden detect: {msg}")


# ---------------------------------------------------------------------------
# Bundle & dữ liệu dùng chung (đọc mỗi ca một lần)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _bundle():
    from caafseg.detect import find_entry, load_detect_registry, load_registry_entry

    reg = REPO_ROOT / "app" / "models" / "registry_detect.yaml"
    entry = find_entry(load_detect_registry(reg), GOLDEN_SPEC)
    if entry is None:
        return None
    try:
        return load_registry_entry(entry, model_store())
    except Exception:  # noqa: BLE001 — thiếu bundle ở Local → bỏ qua
        return None


@pytest.fixture(scope="module")
def det_bundle():
    b = _bundle()
    if b is None:
        if REQUIRED:
            pytest.fail(f"CAAFSEG_GOLDEN_REQUIRED=1 nhưng không nạp được bundle {GOLDEN_SPEC}")
        pytest.skip(f"không có bundle {GOLDEN_SPEC} trong MODEL_STORE")
    return b


def _read(case):
    from caafseg.io import read_volume

    return read_volume(case["path"])


@pytest.fixture(scope="module")
def prepared(det_bundle):
    """`{case_id: Preprocessed3D}` — đọc ảnh gốc + tiền xử lý **một lần** cho cả module; không giữ `Volume` (RAM)."""
    from caafseg.detect import preprocess

    cache: dict[str, object] = {}

    def get(case):
        if case["id"] not in cache:
            vol = _read(case)
            cache[case["id"]] = (preprocess(vol, det_bundle), {"orig_shape": vol.shape,
                                                               "orientation": vol.meta.get("original_orientation")})
            del vol
        return cache[case["id"]]

    return get


def _case(case_id: str) -> dict:
    return next(c for c in CASES if c["id"] == case_id)


# ---------------------------------------------------------------------------
# Tầng 1 — tiền xử lý khớp preprocess_3d (10/10)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case_id", CASE_IDS)
def test_preprocess_matches_preprocess_3d(case_id, det_bundle, prepared):
    case = _case(case_id)
    r = case["row"]
    pre, info = prepared(case)
    g = pre.geometry
    assert list(g.crop_zyx) == [int(r[k]) for k in ("z0", "z1", "y0", "y1", "x0", "x1")], "hộp phổi lệch scans.csv"
    assert list(g.orig_shape_zyx) == [int(r["orig_d"]), int(r["orig_h"]), int(r["orig_w"])]
    assert np.allclose(g.orig_spacing_zyx, [r["spacing_z"], r["spacing_y"], r["spacing_x"]], atol=1e-4)
    assert bool(pre.lung_box.fallback) == bool(r["lung_crop_fallback"])
    assert str(info["orientation"]) == str(r["orientation_in"])
    assert abs(pre.lung_box.air_liters - float(r["air_liters"])) <= 6e-5
    assert abs(float(pre.hu_mean) - float(r["hu_mean"])) <= 6e-5
    assert abs(float(pre.hu_std) - float(r["hu_std"])) <= 6e-5
    assert pre.vol_hu.dtype == np.int16 and tuple(pre.vol_hu.shape) == tuple(g.crop_shape_zyx)
    assert pre.lung_box_version == det_bundle.lung_box_version


def test_z8_r01_081_reader_bit_exact_and_lung_box_versions(det_bundle):
    """Nguyên nhân lệch hộp `R01-081` ở CP-15: KHÔNG phải bộ đọc DICOM (app vs hàm đóng băng trùng từng bit) mà là phiên
    bản thuật toán hộp phổi: v1 (dữ liệu huấn luyện / đánh giá bundle) = scans.csv; v2 (hiện hành) = số đo benchmark."""
    if not any(c["scan_id"] == Z8_CASE for c in CASES):
        pytest.skip(f"thiếu ca {Z8_CASE}")
    import SimpleITK as sitk

    from src.data.preprocess_lidc import read_ct_series
    from src.detect import coords_3d as c3

    case = next(c for c in CASES if c["scan_id"] == Z8_CASE)
    vol = _read(case)
    ct = read_ct_series(case["path"])
    frozen = c3.canonicalize_lps(c3.ct_volume_to_sitk(ct.vol_zyx, ct.spacing_zyx, ct.z_pos, ct.ipp_xy, ct.iop))[0]
    arr = sitk.GetArrayFromImage(frozen)
    assert arr.shape == vol.hu.shape and np.array_equal(arr.astype(np.int16), vol.hu)
    assert np.array_equal(arr, np.rint(arr))                          # HU nguyên → ép int16 không mất gì
    assert np.allclose(frozen.GetSpacing()[::-1], vol.spacing_zyx, atol=1e-9)
    assert np.allclose(frozen.GetOrigin(), vol.origin_xyz, atol=1e-9)
    assert np.allclose(frozen.GetDirection(), vol.direction, atol=1e-12)
    del ct, frozen, arr
    img = vol.to_sitk()
    boxes = {v: c3.preprocess_sitk_image(img, lung_box_version=v).geometry.crop_shape_zyx for v in (1, 2)}
    assert boxes == {1: (269, 202, 292), 2: (269, 246, 316)}
    assert det_bundle.lung_box_version == 1                            # bundle v1.0.0 huấn luyện trên dữ liệu v1


# ---------------------------------------------------------------------------
# Tầng 2 — ONNX ↔ PyTorch trên cửa sổ chứa nốt (10/10)
# ---------------------------------------------------------------------------
def _covering_windows(center, shape, patch: int, sw: int, edge_mm: float) -> list[tuple[int, int, int]]:
    """Các cửa sổ của lưới trượt sinh được ứng viên tại `center` (trong cửa sổ và ngoài dải rìa nội bộ)."""
    from src.detect.coords_3d import sliding_window_grid

    out = []
    c = np.asarray(center, np.float64)
    sh = np.asarray(shape, np.float64)
    for s in sliding_window_grid(shape, patch, sw):
        ws = np.asarray(s, np.float64)
        rel = c - ws
        if np.any(rel < 0) or np.any(rel >= patch):
            continue
        if np.any(((ws > 0) & (rel < edge_mm)) | ((ws + patch < sh) & (rel > patch - edge_mm))):
            continue
        out.append(tuple(int(v) for v in s))
    return out


def _window_candidates(bundle, pre, windows) -> np.ndarray:
    from src.detect import froc
    from src.detect.coords_3d import PAD_HU_I16, extract_window, normalize_volume

    post = bundle.postprocessing
    kw = {"hu_mean": float(pre.hu_mean), "hu_std": float(pre.hu_std), "hu_window": bundle.hu_window}
    out = []
    for s in windows:
        # cắt (đệm −1000 HU) rồi chuẩn hóa = trùng từng bit cách infer_volume chuẩn hóa cả khối rồi cắt (đệm `pad`)
        win = normalize_volume(extract_window(pre.vol_hu, s, bundle.patch, pad_value=PAD_HU_I16), bundle.norm_mode,
                               **kw)
        for (prob, rad, off), R in zip(bundle.session(win[None, None]), bundle.strides):
            out.append(froc.decode_window(prob[0], rad[0], off[0], int(R), s, 0.05, pre.vol_hu.shape, bundle.patch,
                                          float(post["edge_mm"])))
    return np.concatenate(out) if out else np.zeros((0, 5))


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_onnx_matches_pytorch_on_nodule_windows(case_id, det_bundle, prepared):
    case = _case(case_id)
    pre, _ = prepared(case)
    ref = case["ref"]
    picks = ref[(ref["status"] == "TP") | (ref["rank"] == 1)].drop_duplicates("rank")
    assert len(picks) >= 1
    report = []
    for _, rc in picks.iterrows():
        center = np.array([rc["z"], rc["y"], rc["x"]], np.float64)
        wins = _covering_windows(center, pre.vol_hu.shape, det_bundle.patch, det_bundle.sw_stride,
                                 float(det_bundle.postprocessing["edge_mm"]))
        assert wins, f"không cửa sổ nào phủ ứng viên rank {rc['rank']}"
        cands = _window_candidates(det_bundle, pre, wins)
        d = np.sqrt(((cands[:, :3] - center) ** 2).sum(1)) if len(cands) else np.zeros(0)
        near = cands[d <= MATCH_RADIUS_MM]
        assert len(near), f"ONNX không sinh ứng viên trong {MATCH_RADIUS_MM} mm của rank {rc['rank']}"
        best = near[np.argmax(near[:, 4])]
        dist = float(np.linalg.norm(best[:3] - center))
        dscore = abs(float(best[4]) - float(rc["score"]))
        report.append({"rank": int(rc["rank"]), "status": rc["status"], "n_windows": len(wins), "dscore": dscore,
                       "dist_mm": dist, "dr_mm": abs(float(best[3]) - float(rc["r_mm"]))})
        assert dscore <= SCORE_TOL, report
        assert dist <= CENTER_TOL_MM, report
        orig = pre.geometry.crop_to_orig_int(best[None, :3])[0]
        assert orig.tolist() == [int(rc["orig_z"]), int(rc["orig_y"]), int(rc["orig_x"])], report
    print(json.dumps({"case": case_id, "checks": report}))


# ---------------------------------------------------------------------------
# Tầng 3 — full-scan caafseg.detect (1 ca nhỏ nhất; CAAFSEG_GOLDEN_DETECT_FULL=1 → 10 ca)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case_id", CASE_IDS)
def test_full_scan_top5_matches_pytorch(case_id, det_bundle):
    if not FULL and case_id != SMALLEST:
        pytest.skip("full-scan chỉ chạy ca nhỏ nhất (đặt CAAFSEG_GOLDEN_DETECT_FULL=1 để chạy đủ 10 ca)")
    from caafseg.detect import detect

    case = _case(case_id)
    vol = _read(case)
    res = detect(vol, det_bundle, min_score=0.05, max_candidates=5)
    ref = case["ref"].head(5)
    assert len(res.candidates) == len(ref)
    rows = []
    for c, (_, rc) in zip(res.candidates, ref.iterrows()):
        dist = float(np.linalg.norm(np.asarray(c.crop_zyx) - [rc["z"], rc["y"], rc["x"]]))
        dscore = abs(c.score - float(rc["score"]))
        rows.append({"cid": c.cid, "dist_mm": dist, "dscore": dscore, "zyx": c.zyx,
                     "ref_zyx": [int(rc["orig_z"]), int(rc["orig_y"]), int(rc["orig_x"])]})
    print(json.dumps({"case": case_id, "n_windows": res.n_windows, "elapsed_s": res.elapsed_s, "top5": rows}))
    for r in rows:
        assert r["dscore"] <= SCORE_TOL and r["dist_mm"] <= CENTER_TOL_MM and r["zyx"] == r["ref_zyx"], rows
    world = np.array([[rc["world_x"], rc["world_y"], rc["world_z"]] for _, rc in ref.iterrows()])
    assert np.allclose([c.world_xyz for c in res.candidates], world, atol=CENTER_TOL_MM)


def test_registry_detect_production_is_d3_v2():
    """Phase 20.3: `production` = `D3@2.0.0`; `D0@1.0.0` ở `archived` nên khôi phục được ngay."""
    reg = yaml.safe_load((REPO_ROOT / "app" / "models" / "registry_detect.yaml").read_text(encoding="utf-8"))
    stage = {f"{e['id']}@{e['version']}": e["stage"] for e in reg["bundles"]}
    assert [k for k, s in stage.items() if s == "production"] == ["caafdet-luna16-scpm_full_aug3d_cos@2.0.0"]
    assert stage[GOLDEN_SPEC] == "archived"
