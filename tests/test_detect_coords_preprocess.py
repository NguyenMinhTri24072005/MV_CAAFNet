"""Phase 15.1 — tọa độ 4 tầng, hộp bao phổi, lượng tử hóa `uint8`, khóa split 0% rò rỉ (SPECS §15.1, Phụ lục C).

Chạy Local, không cần `torch` (`Z2`, `Z3`, `Z4`, `Z8`).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

sitk = pytest.importorskip("SimpleITK")

from src.detect import coords_3d as c3  # noqa: E402
from src.detect import preprocess_3d as pp  # noqa: E402

SPACING_XYZ = (0.62, 0.62, 2.5)          # spacing không đẳng hướng (x, y, z) của Phụ lục C


def synthetic_chest(size_xyz=(256, 240, 64), spacing_xyz=SPACING_XYZ, nodule_r_mm=6.0, direction=None,
                    origin=(-80.0, -70.0, -120.0)):
    """CT tổng hợp: thân mô mềm (0 HU) trong không khí (-1000), 2 lá phổi (-850), nốt dính thành ngực (+40 HU).

    Trả `(img, nodule_world_xyz)`; nốt đặt sát bờ ngoài lá phổi phải (một nửa lấn vào thành ngực).
    """
    nx, ny, nz = size_xyz
    sx, sy, sz = spacing_xyz
    z, y, x = np.meshgrid(np.arange(nz) * sz, np.arange(ny) * sy, np.arange(nx) * sx, indexing="ij")
    cx, cy, cz = nx * sx / 2, ny * sy / 2, nz * sz / 2
    hu = np.full((nz, ny, nx), -1000.0, np.float32)
    body = ((x - cx) / (0.45 * nx * sx)) ** 2 + ((y - cy) / (0.42 * ny * sy)) ** 2 <= 1.0
    hu[body] = 0.0
    lung_ax = (0.36 * nz * sz, 0.27 * ny * sy, 0.14 * nx * sx)
    centers_x = (cx - 0.2 * nx * sx, cx + 0.2 * nx * sx)
    for lx in centers_x:
        lung = ((z - cz) / lung_ax[0]) ** 2 + ((y - cy) / lung_ax[1]) ** 2 + ((x - lx) / lung_ax[2]) ** 2 <= 1.0
        hu[lung] = -850.0
    nod_c = np.array([cz, cy, centers_x[1] + lung_ax[2]])   # (z, y, x) mm: đúng bờ ngoài lá phổi phải
    nod = ((z - nod_c[0]) ** 2 + (y - nod_c[1]) ** 2 + (x - nod_c[2]) ** 2) <= nodule_r_mm ** 2
    hu[nod] = 40.0
    img = sitk.GetImageFromArray(hu)
    img.SetSpacing(spacing_xyz)
    img.SetOrigin(origin)
    if direction is not None:
        img.SetDirection(direction)
    cidx_xyz = (nod_c[2] / sx, nod_c[1] / sy, nod_c[0] / sz)
    world = np.array(img.TransformContinuousIndexToPhysicalPoint(cidx_xyz))
    return img, world


# ---------------------------------------------------------------------------
# Z8 — khứ hồi tọa độ 4 tầng
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("direction", [None, (-1.0, 0, 0, 0, -1.0, 0, 0, 0, 1.0)], ids=["LPS", "prone_RAS"])
def test_roundtrip_four_levels_below_1e5_mm(direction):
    img, _ = synthetic_chest(direction=direction)
    pre = c3.preprocess_sitk_image(img)
    g = pre.geometry
    assert g.orig_spacing_zyx == pytest.approx((2.5, 0.62, 0.62))
    assert pre.orientation_in == ("LPS" if direction is None else "RAS")
    rng = np.random.default_rng(0)
    shape = np.asarray(g.orig_shape_zyx, np.float64)
    orig = rng.uniform(0, 1, (200, 3)) * (shape - 1)
    # orig ↔ crop_1mm
    crop = g.orig_to_crop(orig)
    assert np.abs(g.crop_to_orig(crop) - orig).max() * 2.5 < 1e-5
    # world ↔ crop_1mm, và đối chiếu với ITK trên ảnh gốc (chưa ép LPS)
    can, _ = c3.canonicalize_lps(img)
    world = np.array([can.TransformContinuousIndexToPhysicalPoint(tuple(p[::-1])) for p in orig])
    assert np.abs(g.world_to_crop(world) - crop).max() < 1e-5
    assert np.abs(g.crop_to_world(crop) - world).max() < 1e-5
    raw_idx = np.array([img.TransformPhysicalPointToContinuousIndex(tuple(w)) for w in world])
    world_raw = np.array([img.TransformContinuousIndexToPhysicalPoint(tuple(i)) for i in raw_idx])
    assert np.abs(world_raw - world).max() < 1e-5
    # crop_1mm ↔ grid_offset (bước 4 và 2, cửa sổ lệch gốc)
    for R in (4, 2):
        ws = np.array([7, 13, 29])
        idx, off = c3.crop1mm_to_grid(crop, R, ws)
        assert np.all(off >= -0.5) and np.all(off < 0.5)
        assert np.abs(c3.grid_to_crop1mm(idx, off, R, ws) - crop).max() < 1e-5
    # lưu/đọc npz giữ nguyên hình học
    g2 = c3.Geometry3D.from_npz(g.to_npz_fields())
    assert np.abs(g2.crop_to_world(crop) - world).max() < 1e-5


def test_world_point_maps_to_resampled_voxel_with_same_hu():
    """Tâm nốt (thế giới) → crop_1mm → giá trị `vol_u8` = mức xám của +40 HU (ánh xạ không lệch 1 voxel)."""
    img, world = synthetic_chest(direction=(-1.0, 0, 0, 0, -1.0, 0, 0, 0, 1.0))
    pre = c3.preprocess_sitk_image(img)
    zyx = np.rint(pre.geometry.world_to_crop(world)).astype(int)
    assert pre.vol_u8[tuple(zyx)] == c3.window_to_uint8(np.array([40.0]))[0]


# ---------------------------------------------------------------------------
# Z4 — hộp bao phổi không cắt nốt dính thành ngực, không zero-out mô mềm
# ---------------------------------------------------------------------------
def test_lung_box_keeps_juxtapleural_nodule_and_soft_tissue():
    r = 6.0
    img, world = synthetic_chest(nodule_r_mm=r)
    pre = c3.preprocess_sitk_image(img, keep_hu=True)
    box = pre.lung_box
    assert not box.fallback and box.air_liters > 0.3
    assert box.shape_zyx != tuple(pre.geometry.resampled_shape_zyx)       # thực sự cắt bớt khối
    ctr = pre.geometry.world_to_crop(world)
    faces = c3.image_edge_faces(pre.geometry.crop_zyx, pre.geometry.resampled_shape_zyx)
    dist = c3.distance_to_box_faces(ctr, r, box.shape_zyx, open_faces=faces)[0]
    assert dist >= r + 8.0, f"nốt sát mặt hộp: còn {dist:.1f} mm"
    # lõi khối cầu nốt (cách biên > 1 lát 2,5 mm, ngoài vùng nội suy) nằm trong hộp và giữ đúng mức xám +40 HU
    zz, yy, xx = np.meshgrid(*[np.arange(n) for n in pre.vol_u8.shape], indexing="ij")
    core = r - 2.6
    inside = ((zz - ctr[0]) ** 2 + (yy - ctr[1]) ** 2 + (xx - ctr[2]) ** 2) <= core ** 2
    assert inside.sum() > 0.5 * 4 / 3 * np.pi * core ** 3
    assert np.all(pre.vol_u8[inside] == c3.window_to_uint8(np.array([40.0]))[0])
    # mô mềm thành ngực trong hộp giữ nguyên (0 HU) — không có mặt nạ phổi nào xóa nó
    z0, z1, y0, y1, x0, x1 = pre.geometry.crop_zyx
    hu_box = pre.hu_1mm[z0:z1, y0:y1, x0:x1]
    soft = np.abs(hu_box) < 1.0
    assert soft.sum() > 1000
    assert np.all(pre.vol_u8[soft] == c3.window_to_uint8(np.array([0.0]))[0])


def test_lung_box_fallback_without_air():
    hu = np.zeros((40, 50, 60), np.float32)
    box = c3.lung_bounding_box(hu)
    assert box.fallback and box.crop_zyx == (0, 40, 0, 50, 0, 60)


# ---------------------------------------------------------------------------
# Z3 — lượng tử hóa uint8 [-1000, 400]
# ---------------------------------------------------------------------------
def test_uint8_window_scale():
    hu = np.array([-2000.0, -1000.0, -300.0, 400.0, 1000.0])
    assert c3.window_to_uint8(hu).tolist() == [0, 0, 128, 255, 255]
    assert c3.window_to_uint8(hu).dtype == np.uint8
    grid = np.linspace(-1000, 400, 1001)
    err = np.abs(c3.uint8_to_hu(c3.window_to_uint8(grid)) - grid)
    assert err.max() <= 1400 / 255 / 2 + 1e-3     # nửa bậc lượng tử (+ sai số float32)
    assert c3.uint8_to_unit(np.array([0, 255], np.uint8)).tolist() == [0.0, 1.0]


# ---------------------------------------------------------------------------
# Cửa sổ trượt (Z7): mọi nốt ≤ 30 mm nằm trọn trong ít nhất một cửa sổ 96³ bước 64
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("length", [60, 96, 97, 150, 231, 300, 333])
def test_sliding_windows_cover_every_30mm_interval(length):
    starts = c3.window_starts(length, 96, 64)
    assert starts[0] == 0 and starts[-1] == max(length - 96, 0)
    for a in range(0, max(length - 30, 0) + 1):
        assert any(s <= a and a + 30 <= s + 96 for s in starts), (length, a)


def test_extract_window_pads_with_air():
    vol = np.full((10, 10, 10), 200, np.uint8)
    w = c3.extract_window(vol, (-3, 5, 2), 8)
    assert w.shape == (8, 8, 8) and w[0, 0, 0] == 0 and w[5, 0, 0] == 200 and w[5, 6, 0] == 0


# ---------------------------------------------------------------------------
# Z2 — split Detector 0% rò rỉ
# ---------------------------------------------------------------------------
def _toy_sources():
    luna = {"patients": {"train": ["A", "B", "G"], "val": ["C"], "test": ["D"]}}
    lidc = {"patients": {"train": ["A"], "val": ["E", "G"], "test": ["F"]}}
    scans = pd.DataFrame({
        "series_uid": ["sA", "sB1", "sB2", "sC", "sD", "sE", "sF", "sG", "sN1", "sN2", "sN3", "sN4"],
        "patient_id": ["A", "B", "B", "C", "D", "E", "F", "G", "N1", "N2", "N3", "N4"],
        "n_annotations": [1, 2, 0, 1, 1, 0, 1, 3, 0, 0, 0, 0]})
    return scans, luna, lidc


def test_detect_split_locks_heldout_patients():
    scans, luna, lidc = _toy_sources()
    sp = pp.build_detect_splits(scans, luna, lidc, seed=42)
    where = {p: k for k in pp.SPLITS for p in sp["patients"][k]}
    assert where["C"] == "val" and where["D"] == "test"            # val/test LUNA16 giữ nguyên
    assert where["G"] == "val" and sp["assignment"]["G"] == "lidc_val_guard"   # train LUNA16 nhưng val LIDC
    assert where["E"] == "val" and where["F"] == "test"            # val/test LIDC ngoài LUNA16
    assert where["A"] == "train" and where["B"] == "train"
    assert set(sp["train"]) >= {"sB1", "sB2"}                       # mọi scan của 1 BN đi cùng nhau
    seen = [p for k in pp.SPLITS for p in sp["patients"][k]]
    assert len(seen) == len(set(seen)) == scans["patient_id"].nunique()
    nsclc = {"patients": {"val": set(), "test": {"Z1"}}, "series": {"val": set(), "test": {"x"}}}
    others = {"luna16": {"patients": pp.split_patients(luna), "series": None},
              "lidc": {"patients": pp.split_patients(lidc), "series": None}, "nsclc": nsclc}
    rep = pp.leakage_report(sp, dict(zip(scans["series_uid"], scans["patient_id"])), others)
    assert rep["ok"] and all(not rep[k]["patient_overlap"] for k in others)
    # tất định + mã băm nội dung ổn định
    assert pp.content_sha256(sp) == pp.content_sha256(pp.build_detect_splits(scans, luna, lidc, seed=42))


def test_leakage_report_flags_overlap():
    scans, luna, lidc = _toy_sources()
    sp = pp.build_detect_splits(scans, luna, lidc, seed=42)
    sp["patients"]["train"] = sp["patients"]["train"] + ["C"]       # cố tình rò rỉ
    rep = pp.leakage_report(sp, {}, {"luna16": {"patients": pp.split_patients(luna), "series": None}})
    assert not rep["ok"] and rep["luna16"]["patient_overlap"] == ["C"]


SPLIT_REAL = ROOT / "data" / "splits" / "detect_luna16.json"


@pytest.mark.skipif(not SPLIT_REAL.is_file(), reason="chưa chạy preprocess_3d --dataset luna16 (data/splits/detect_luna16.json)")
def test_real_detect_split_has_zero_leakage():
    """Trên tệp thật: 0 BN `train` của Detector thuộc `val`/`test` của luna16.json, lidc.json, nsclc_selected.csv."""
    det = json.loads(SPLIT_REAL.read_text(encoding="utf-8"))
    from src.utils import load_config

    cfg = load_config(ROOT / pp.DEFAULT_CONFIG)
    sources = pp.load_heldout_sources(cfg, ROOT)
    assert sources, "không đọc được luna16.json / lidc.json / nsclc_selected.csv"
    train = set(det["patients"]["train"])
    for name, src in sources.items():
        held = set().union(*(src["patients"].get(k, set()) for k in ("val", "test")))
        assert not (train & held), f"rò rỉ BN với {name}: {sorted(train & held)[:5]}"
    assert det["content_sha256"] == pp.content_sha256(det)
