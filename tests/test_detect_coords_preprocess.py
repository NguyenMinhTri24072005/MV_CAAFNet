"""Phase 15.1 — tọa độ 4 tầng, hộp bao phổi, lưu `int16` HU nguyên bản + `normalize_volume`, 3 bộ độc lập, khóa split
0% rò rỉ (SPECS §15.1 v3.12, Phụ lục C).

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
    """Tâm nốt (thế giới) → crop_1mm → giá trị `vol_hu` = đúng +40 HU (ánh xạ không lệch 1 voxel, không lượng tử hóa)."""
    img, world = synthetic_chest(direction=(-1.0, 0, 0, 0, -1.0, 0, 0, 0, 1.0))
    pre = c3.preprocess_sitk_image(img)
    zyx = np.rint(pre.geometry.world_to_crop(world)).astype(int)
    assert pre.vol_hu.dtype == np.int16 and pre.vol_hu[tuple(zyx)] == 40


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
    zz, yy, xx = np.meshgrid(*[np.arange(n) for n in pre.vol_hu.shape], indexing="ij")
    core = r - 2.6
    inside = ((zz - ctr[0]) ** 2 + (yy - ctr[1]) ** 2 + (xx - ctr[2]) ** 2) <= core ** 2
    assert inside.sum() > 0.5 * 4 / 3 * np.pi * core ** 3
    assert np.all(pre.vol_hu[inside] == 40)
    # mô mềm thành ngực trong hộp giữ nguyên (0 HU) — không có mặt nạ phổi nào xóa nó
    z0, z1, y0, y1, x0, x1 = pre.geometry.crop_zyx
    hu_box = pre.hu_1mm[z0:z1, y0:y1, x0:x1]
    soft = np.abs(hu_box) < 1.0
    assert soft.sum() > 1000
    assert np.array_equal(pre.vol_hu[soft], np.rint(hu_box[soft]).astype(np.int16))   # đúng HU, làm tròn 1 HU
    assert np.array_equal(pre.vol_hu, c3.hu_to_int16(hu_box))                          # cả khối: chỉ làm tròn


def test_lung_box_fallback_without_air():
    hu = np.zeros((40, 50, 60), np.float32)
    box = c3.lung_bounding_box(hu)
    assert box.fallback and box.crop_zyx == (0, 40, 0, 50, 0, 60)


def _chest_1mm(shape_zyx=(80, 200, 200)):
    """Khối `1 mm` (z, y, x) LPS: thân mô mềm 0 HU trong không khí, 2 lá phổi -850 HU (y nhỏ = phía trước)."""
    nz, ny, nx = shape_zyx
    z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    hu = np.full(shape_zyx, -1000.0, np.float32)
    cy, cx = ny / 2, nx / 2
    hu[((x - cx) / (0.45 * nx)) ** 2 + ((y - cy) / (0.40 * ny)) ** 2 <= 1.0] = 0.0
    lungs = []
    for lx in (cx - 0.2 * nx, cx + 0.2 * nx):
        lung = ((z - nz / 2) / (0.4 * nz)) ** 2 + ((y - cy) / (0.28 * ny)) ** 2 + ((x - lx) / (0.13 * nx)) ** 2 <= 1.0
        hu[lung] = -850.0
        lungs.append(lung)
    return hu, (z, y, x), lungs


def test_lung_box_2d_border_clearing_keeps_lung_leaking_on_few_slices():
    """Lá phổi phải rò ra biên trước (y = 0) qua một rãnh khí ở 4 lát: xóa khí chạm biên theo TỪNG LÁT chỉ bỏ phần lá
    phổi trên 4 lát đó, không xóa cả lá phổi 3D (lỗi cũ: lá phổi phải biến mất, hộp chỉ còn lá trái → cắt mất nốt)."""
    r = 5.0
    hu, (z, y, x), (_, right) = _chest_1mm()
    nz, ny, nx = hu.shape
    lx = nx / 2 + 0.2 * nx
    leak = (z >= 38) & (z <= 41) & (np.abs(x - lx) <= 3) & (y <= ny / 2)
    hu[leak] = -900.0                                            # rãnh khí nối lá phổi phải với khí ngoài cơ thể
    assert (hu[38:42, 0, :] < -320).any()                         # khí chạm biên y = 0 ở các lát rò
    # nốt ở phần trước của lá phổi phải, cách xa các lát rò
    ctr = np.array([20.0, ny / 2 - 0.2 * ny, lx])
    hu[(z - ctr[0]) ** 2 + (y - ctr[1]) ** 2 + (x - ctr[2]) ** 2 <= r ** 2] = 40.0
    box = c3.lung_bounding_box(hu)
    assert not box.fallback and box.air_liters > 0.3
    # hộp khí phủ cả 2 lá phổi theo trục x (lá phải còn nguyên ở các lát không rò)
    right_x = np.flatnonzero(right.any(axis=(0, 1)))
    assert box.air_bbox_zyx[5] >= right_x[-1] - 2
    faces = c3.image_edge_faces(box.crop_zyx, hu.shape)
    dist = c3.distance_to_box_faces(ctr - box.start_zyx, r, box.shape_zyx, open_faces=faces)[0]
    assert dist >= r + 8.0, f"nốt sát mặt hộp: còn {dist:.1f} mm"


def test_lung_box_ct_table_guard_falls_back_on_narrow_box():
    """Khối kích thước thật (260 × 260 mm) mất phổi, chỉ còn khoang khí kín của bàn chụp ở đáy (phía sau): hộp khí
    hẹp (crop_h < 150 mm) dù khí > 0,3 L → lưới an toàn bật fallback, giữ toàn khối (ca FOV hẹp …147663)."""
    shape = (60, 260, 260)
    hu = np.full(shape, -1000.0, np.float32)
    hu[:, 30:200, 30:230] = 0.0                                  # thân mô mềm, không còn khí phổi
    hu[:, 205:251, 30:231] = 100.0                               # vỏ bàn chụp
    hu[:, 210:246, 40:221] = -950.0                              # khoang khí kín bên trong bàn (không chạm biên)
    box = c3.lung_bounding_box(hu)
    assert box.air_liters > 0.3
    assert box.fallback
    assert box.crop_zyx == (0, 60, 0, 260, 0, 260)


def test_lung_box_versions_v1_legacy_vs_v2_default():
    """Z8 (chẩn đoán CP-15 → Phase 16): phiên bản 1 (`f35479e`, dữ liệu Phase 15 v1.0.0 của LUNA16 / NSCLC) loại cả
    thành phần khí 3D chạm biên Y/X và không có lưới an toàn; phiên bản 2 (mặc định hiện hành) xóa theo từng lát."""
    assert c3.LUNG_BOX_VERSION == 2 and c3.LUNG_BOX_VERSIONS == (1, 2)
    hu, (z, y, x), (_, right) = _chest_1mm()
    nz, ny, nx = hu.shape
    lx = nx / 2 + 0.2 * nx
    hu[(z >= 38) & (z <= 41) & (np.abs(x - lx) <= 3) & (y <= ny / 2)] = -900.0   # lá phải rò ra biên ở 4 lát
    v2 = c3.lung_bounding_box(hu)
    v1 = c3.lung_bounding_box(hu, version=1)
    assert c3.lung_bounding_box(hu, version=2) == v2                             # mặc định = v2
    right_x = np.flatnonzero(right.any(axis=(0, 1)))
    assert v2.air_bbox_zyx[5] >= right_x[-1] - 2                                 # v2 giữ lá phải
    # v1 loại cả thành phần 3D lá phải (chạm biên qua rãnh 4 lát) → chỉ còn lá trái < 0,3 L → fallback toàn khối
    # (đúng lỗi cũ "14 ca LUNA16 rơi vào fallback" mà 41c3e17 sửa)
    assert not v2.fallback and v1.fallback and v1.air_liters < c3.MIN_AIR_LITERS < v2.air_liters
    assert v1.crop_zyx == (0, nz, 0, ny, 0, nx)
    # v1 không có lưới an toàn bàn chụp: hộp hẹp được giữ nguyên, v2 fallback toàn khối
    tbl = np.full((60, 260, 260), -1000.0, np.float32)
    tbl[:, 30:200, 30:230] = 0.0
    tbl[:, 205:251, 30:231] = 100.0
    tbl[:, 210:246, 40:221] = -950.0
    assert c3.lung_bounding_box(tbl).fallback
    t1 = c3.lung_bounding_box(tbl, version=1)
    assert not t1.fallback and t1.crop_zyx[3] - t1.crop_zyx[2] < 150
    with pytest.raises(ValueError, match="lung_box_version"):
        c3.lung_bounding_box(hu, version=3)


def test_preprocess_records_lung_box_version_and_v1_changes_only_box():
    img, _ = synthetic_chest()
    p2 = c3.preprocess_sitk_image(img)
    p1 = c3.preprocess_sitk_image(img, lung_box_version=1)
    assert p2.lung_box_version == 2 and p1.lung_box_version == 1
    assert int(p1.npz_fields()["lung_box_version"]) == 1 and int(p2.npz_fields()["lung_box_version"]) == 2
    # cùng khối resample 1 mm và hình học gốc; chỉ hộp (và thống kê HU của hộp) có thể khác
    g1, g2 = p1.geometry, p2.geometry
    assert g1.resampled_shape_zyx == g2.resampled_shape_zyx and g1.orig_shape_zyx == g2.orig_shape_zyx
    assert g1.origin_xyz == g2.origin_xyz and g1.direction == g2.direction
    if g1.crop_zyx == g2.crop_zyx:
        assert np.array_equal(p1.vol_hu, p2.vol_hu) and p1.hu_mean == p2.hu_mean


# ---------------------------------------------------------------------------
# Z3 (2026-12-16) — lưu int16 HU nguyên bản, chuẩn hóa ở dataset / suy luận bằng normalize_volume
# ---------------------------------------------------------------------------
def test_int16_storage_keeps_1hu_and_no_400_ceiling():
    hu = np.array([-1000.0, -999.6, -300.4, -300.5, 0.49, 399.6, 400.0, 401.0, 1500.0, 3071.0, 40000.0, -40000.0])
    v = c3.hu_to_int16(hu)
    assert v.dtype == np.int16
    assert v.tolist() == [-1000, -1000, -300, -300, 0, 400, 400, 401, 1500, 3071, 32767, -32768]   # không cắt trần +400
    grid = np.linspace(-1000, 3000, 40001)                          # bước 0,1 HU
    assert np.abs(c3.hu_to_int16(grid).astype(np.float64) - grid).max() <= 0.5   # độ mịn 1 HU (làm tròn)
    assert len(np.unique(c3.hu_to_int16(np.arange(-1000, 401)))) == 1401    # 1.401 mức HU riêng biệt (uint8 chỉ 256)


def test_preprocess_keeps_bone_above_400_hu():
    img, _ = synthetic_chest()
    arr = sitk.GetArrayFromImage(img)
    arr[30:34, 100:110, 60:70] = 1200.0                               # "xương" trong thân, ngoài phổi
    img2 = sitk.GetImageFromArray(arr)
    img2.CopyInformation(img)
    pre = c3.preprocess_sitk_image(img2)
    assert pre.vol_hu.dtype == np.int16 and int(pre.vol_hu.max()) == 1200 and int(pre.vol_hu.min()) >= -1000
    fields = pre.npz_fields()
    assert int(fields["preproc_version"]) == c3.PREPROC_VERSION == 2
    assert set(c3.NPZ_KEYS) <= set(fields)
    assert fields["hu_mean"].dtype == np.float32 and fields["hu_std"].dtype == np.float32
    assert float(fields["hu_mean"]) == pytest.approx(float(pre.vol_hu.astype(np.float64).mean()), abs=1e-2)
    assert float(fields["hu_std"]) == pytest.approx(float(pre.vol_hu.astype(np.float64).std()), rel=1e-4)


def test_hu_stats_floor_on_constant_volume():
    m, s = c3.hu_stats(np.full((4, 5, 6), -1000, np.int16))
    assert m == pytest.approx(-1000.0) and s == pytest.approx(c3.HU_STD_MIN) and s.dtype == np.float32


def test_normalize_volume_zscore_and_window():
    vol = np.array([[[-1000, -300, 0, 400, 1200]]], np.int16)
    z = c3.normalize_volume(vol, "zscore", hu_mean=-500.0, hu_std=250.0)
    assert z.dtype == np.float32 and z.ravel().tolist() == pytest.approx([-2.0, 0.8, 2.0, 3.6, 6.8])
    w = c3.normalize_volume(vol, "window")
    assert w.dtype == np.float32 and w.ravel().tolist() == pytest.approx([0.0, 0.5, 1000 / 1400, 1.0, 1.0])
    w2 = c3.normalize_volume(vol, "window", hu_window=(-1000.0, 2000.0))
    assert w2.ravel()[-1] == pytest.approx(2200 / 3000)
    assert np.all(c3.normalize_volume(vol, "zscore", hu_mean=0.0, hu_std=0.0) == vol / c3.HU_STD_MIN)  # max(std, 1e-6)
    with pytest.raises(ValueError):
        c3.normalize_volume(vol, "zscore")                              # thiếu hu_mean / hu_std
    with pytest.raises(ValueError):
        c3.normalize_volume(vol, "minmax", hu_mean=0.0, hu_std=1.0)


def test_scan_npz_roundtrip_and_v1_rejected(tmp_path):
    img, world = synthetic_chest()
    pre = c3.preprocess_sitk_image(img)
    np.savez_compressed(tmp_path / "s.npz", **pre.npz_fields())
    sc = c3.load_scan_npz(tmp_path / "s.npz")
    assert sc.vol_hu.dtype == np.int16 and np.array_equal(sc.vol_hu, pre.vol_hu)
    assert sc.hu_mean == pytest.approx(float(pre.hu_mean)) and sc.hu_std == pytest.approx(float(pre.hu_std))
    assert np.abs(sc.geometry.world_to_crop(world) - pre.geometry.world_to_crop(world)).max() < 1e-9
    z = sc.normalized("zscore")
    assert abs(float(z.mean())) < 1e-3 and float(z.std()) == pytest.approx(1.0, rel=1e-3)
    np.savez_compressed(tmp_path / "old.npz", vol_u8=np.zeros((4, 4, 4), np.uint8), **pre.geometry.to_npz_fields())
    with pytest.raises(ValueError):
        c3.load_scan_npz(tmp_path / "old.npz")                          # preproc_version 1 (uint8) bị từ chối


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
    vol = np.full((10, 10, 10), 200, np.int16)
    w = c3.extract_window(vol, (-3, 5, 2), 8)
    assert w.dtype == np.int16 and w.shape == (8, 8, 8)
    assert w[0, 0, 0] == -1000 and w[5, 0, 0] == 200 and w[5, 6, 0] == -1000      # đệm -1000 HU (PAD_HU_I16)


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


@pytest.mark.parametrize("ds", ["luna16", "lidc"])
def test_real_detect_split_has_zero_leakage(ds):
    """Trên tệp thật: 0 BN `train` của Detector thuộc `val`/`test` của luna16.json, lidc.json, nsclc_selected.csv."""
    split_real = ROOT / "data" / "splits" / f"detect_{ds}.json"
    if not split_real.is_file():
        pytest.skip(f"chưa chạy preprocess_3d --dataset {ds} (data/splits/detect_{ds}.json)")
    det = json.loads(split_real.read_text(encoding="utf-8"))
    from src.utils import load_config

    cfg = load_config(ROOT / pp.DEFAULT_CONFIG)
    sources = pp.load_heldout_sources(cfg, ROOT)
    assert sources, "không đọc được luna16.json / lidc.json / nsclc_selected.csv"
    train = set(det["patients"]["train"])
    for name, src in sources.items():
        held = set().union(*(src["patients"].get(k, set()) for k in ("val", "test")))
        assert not (train & held), f"rò rỉ BN với {name}: {sorted(train & held)[:5]}"
    assert det["content_sha256"] == pp.content_sha256(det)


# ---------------------------------------------------------------------------
# Nhánh `lidc` (SPECS v3.12): thư mục độc lập (không tái dùng chéo ../luna16/), nhãn đồng thuận theo số bác sĩ,
# label_anomaly, lát không đều, --qc-dir, retry OSError (Drive FUSE)
# ---------------------------------------------------------------------------
LIDC_SPACING_XYZ = (0.7, 0.7, 2.5)
LIDC_SIZE_XYZ = (176, 168, 44)
PRONE_DIR = (-1.0, 0, 0, 0, -1.0, 0, 0, 0, 1.0)


def _nodule_index(img, world):
    return np.asarray(img.TransformPhysicalPointToContinuousIndex(tuple(world)))[::-1]   # (z, y, x) trên lưới DICOM


def _ct_volume(img):
    """`preprocess_lidc.CTVolume` tương đương ảnh tổng hợp (lát sắp theo z tăng dần, normal = +z)."""
    from src.data.preprocess_lidc import CTVolume

    vol = sitk.GetArrayFromImage(img).astype(np.float32)
    sx, sy, sz = img.GetSpacing()
    ox, oy, oz = img.GetOrigin()
    d = np.asarray(img.GetDirection()).reshape(3, 3)
    nz = vol.shape[0]
    return CTVolume(vol_zyx=vol, spacing_zyx=(sz, sy, sx), sop2idx={f"sop{k}": k for k in range(nz)},
                    z_pos=oz + np.arange(nz) * sz, ipp_xy=np.tile([ox, oy], (nz, 1)),
                    iop=np.concatenate([d[:, 0], d[:, 1]]))


def _seg(ct, center_zyx, r_mm, shift_x=0, seg_iop=None):
    """Một tệp SEG tổng hợp (1 bác sĩ × 1 nốt): hình cầu bán kính `r_mm` quanh `center_zyx` (lưới DICOM), lệch `shift_x` px."""
    from src.data.preprocess_lidc import SegFrames

    nz, ny, nx = ct.vol_zyx.shape
    sz, sy, sx = ct.spacing_zyx
    z, y, x = np.meshgrid(np.arange(nz) * sz, np.arange(ny) * sy, np.arange(nx) * sx, indexing="ij")
    c = np.asarray(center_zyx) * np.array([sz, sy, sx]) + np.array([0, 0, shift_x * sx])
    m = (z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2 <= r_mm ** 2
    ks = [k for k in range(nz) if m[k].any()]
    return SegFrames(arr=m[ks], sops=[f"sop{k}" for k in ks],
                     ipps=np.array([[ct.ipp_xy[k][0], ct.ipp_xy[k][1], ct.z_pos[k]] for k in ks]),
                     pixel_spacing=(sy, sx), iop=np.asarray(ct.iop if seg_iop is None else seg_iop, float))


def test_seg_world_clusters_match_frozen_ct_grid_consensus():
    """Nhãn chỉ từ SEG (không đọc điểm ảnh CT) trùng với đồng thuận trên lưới CT của hàm đã đóng băng (kể cả P1-BUG2)."""
    from src.data.ct_utils import compute_nodule_diameters
    from src.data.preprocess_lidc import (PRONE_SEG_IOP, consensus_threshold, lidc_reader_slices, votes_from_slices)

    from scipy import ndimage

    for direction, seg_iop in ((None, None), (PRONE_DIR, PRONE_SEG_IOP)):
        img, world = synthetic_chest(LIDC_SIZE_XYZ, LIDC_SPACING_XYZ, direction=direction)
        ct = _ct_volume(img)
        c = _nodule_index(img, world)
        segs = {f"r{j}.dcm": _seg(ct, c, 6.0, s, seg_iop) for j, s in enumerate((0, 2, -2, 1))}
        segs["far.dcm"] = _seg(ct, c + np.array([0, 25, -30]), 4.0, 0, seg_iop)
        rows = [{"seg_rel_path": k, "nodule_key": "Nodule 1", "nodule_num": 1} for k in list(segs)[:4]]
        rows.append({"seg_rel_path": "far.dcm", "nodule_key": "Nodule 2", "nodule_num": 2})
        cl = pp.seg_world_clusters(rows, segs, ct.iop, ct.spacing_zyx[1:], 0.5, 3)
        assert [x["status"] for x in cl] == ["target", "few_readers"]
        assert cl[0]["n_readers"] == 4 and cl[0]["consensus_thresh"] == consensus_threshold(4, 0.5) == 2
        readers = [lidc_reader_slices(segs[r["seg_rel_path"]], ct) for r in rows[:4]]
        cmask = votes_from_slices(readers, ct.vol_zyx.shape) >= 2
        ref = c3.dicom_index_to_world(ndimage.center_of_mass(cmask), *c3.dicom_geometry(ct.spacing_zyx, ct.z_pos,
                                                                                       ct.ipp_xy, ct.iop))
        assert np.allclose(cl[0]["world"], ref, atol=1e-6)
        assert np.abs(cl[0]["world"] - world).max() < 0.75          # khớp tâm nốt thật (prone: world lật đúng)
        assert cl[0]["diameter_2d_mm"] == pytest.approx(compute_nodule_diameters(cmask, ct.spacing_zyx)[1])
        assert cl[0]["n_voxels"] == int(cmask.sum())


def test_effective_seg_iop_rejects_real_mismatch():
    from src.data.ct_utils import StageError
    from src.data.preprocess_lidc import PRONE_CT_IOP, PRONE_SEG_IOP

    assert np.allclose(pp.effective_seg_iop(PRONE_SEG_IOP, PRONE_CT_IOP), PRONE_CT_IOP)    # P1-BUG2
    with pytest.raises(StageError):
        pp.effective_seg_iop((0, 1, 0, 1, 0, 0), (1, 0, 0, 0, 1, 0))


@pytest.fixture(scope="module")
def lidc_env(tmp_path_factory):
    """3 scan LIDC tổng hợp: S1 (P1, trùng LUNA16 — đã có `.npz` ở thư mục `luna16/` cạnh bên nhưng KHÔNG được dùng);
    S2 (P2, nằm sấp, đọc CT lần đầu gặp `OSError` tạm thời → retry); S3 (P3) lát không đều; S4 (P4) có lát trùng tọa độ
    z (hàm đóng băng `read_ct_series` chặn ở bước `read_ct`). Cụm 4 bác sĩ → dương, cụm 2 bác sĩ → ignored, cụm 3 bác sĩ
    `label_anomaly` → loại. Chạy `main` một lần với `--qc-dir` riêng."""
    with pytest.MonkeyPatch.context() as mp:
        yield _lidc_env(tmp_path_factory.mktemp("lidc"), mp)


def _lidc_env(tmp_path, monkeypatch):
    import yaml

    import src.data.preprocess_lidc as pl
    from src.data.preprocess_lidc import PRONE_SEG_IOP

    luna, out, raw = tmp_path / "detect_3d" / "luna16", tmp_path / "detect_3d" / "lidc", tmp_path / "raw"
    imgs, cts, segs, ct_rows, seg_rows = {}, {}, {}, [], []
    spec = {"S1": ("P1", None, None, True), "S2": ("P2", PRONE_DIR, PRONE_SEG_IOP, False),
            "S3": ("P3", None, None, False), "S4": ("P4", None, None, False)}
    for sid, (pid, direction, seg_iop, in_luna) in spec.items():
        img, world = synthetic_chest(LIDC_SIZE_XYZ, LIDC_SPACING_XYZ, direction=direction)
        ct = _ct_volume(img)
        if sid == "S3":
            ct.z_pos = ct.z_pos.copy()
            ct.z_pos[20:] += 2.5                      # mất 1 lát → lát không đều
        c = _nodule_index(img, world)
        imgs[sid], cts[f"{pid}/CT_{sid}"] = (img, world), ct
        clusters = [("Nodule 1", c, 6.0, (0, 2, -2, 1), False), ("Nodule 2", c + np.array([0, 25, -30]), 4.0, (0, 1), False),
                    ("Nodule 3", c + np.array([2, -20, -25]), 5.0, (0, 1, -1), True)]
        for num, (key, cc, r, shifts, anomaly) in enumerate(clusters, start=1):
            for j, s in enumerate(shifts):
                rel = f"{pid}/SEG_{sid}_{num}_{j}/00000001.dcm"
                segs[rel] = _seg(ct, cc, r, s, seg_iop)
                seg_rows.append({"patient_id": pid, "ref_series_uid": sid, "seg_rel_path": rel, "nodule_key": key,
                                 "nodule_num": num, "label_anomaly": anomaly})
        d = np.asarray(img.GetDirection()).reshape(3, 3)
        ct_rows.append({"patient_id": pid, "series_uid": sid, "scan_idx": 0, "ct_rel_dir": f"{pid}/CT_{sid}",
                        "rows": LIDC_SIZE_XYZ[1], "cols": LIDC_SIZE_XYZ[0], "pixel_spacing_y": LIDC_SPACING_XYZ[1],
                        "pixel_spacing_x": LIDC_SPACING_XYZ[0],
                        "iop": " ".join(f"{v:g}" for v in np.concatenate([d[:, 0], d[:, 1]])), "in_luna16": in_luna})
    # .npz LUNA16 của S1 ở thư mục bên cạnh (như preprocess_3d --dataset luna16 đã tạo) — nhánh lidc phải bỏ qua nó
    pre = c3.preprocess_ct_3d(imgs["S1"][0])
    pp.save_scan(luna, "S1", pre, {"dataset": "luna16", "scan_id": "S1", "patient_id": "P1", "targets": [],
                                  "ignored": []})
    idx = tmp_path / "index"
    idx.mkdir()
    pd.DataFrame(ct_rows).to_csv(idx / "ct_scans.csv", index=False)
    pd.DataFrame(seg_rows).to_csv(idx / "seg_index.csv", index=False)
    sp = tmp_path / "splits"
    sp.mkdir()
    (sp / "luna16.json").write_text(json.dumps({"train": [], "val": [], "test": [],
                                                "patients": {"train": ["P1"], "val": [], "test": ["P3"]}}))
    (sp / "lidc.json").write_text(json.dumps({"train": [], "val": [], "test": [],
                                              "patients": {"train": ["P1", "P3", "P4"], "val": ["P2"], "test": []}}))
    pd.DataFrame({"patient_id": ["R01-001"], "ref_ct_uid": ["X"]}).to_csv(sp / "nsclc_selected.csv", index=False)
    from src.utils import load_config

    cfg = load_config(ROOT / pp.DEFAULT_CONFIG)
    cfg["lidc"].update(ct_scans_csv=str(idx / "ct_scans.csv"), seg_index_csv=str(idx / "seg_index.csv"),
                       expected_scans=4)
    cfg["splits"].update(luna16_json=str(sp / "luna16.json"), lidc_json=str(sp / "lidc.json"),
                         nsclc_selected=str(sp / "nsclc_selected.csv"))
    cfg["qc"].update(dir=str(tmp_path / "qc_cfg"), n_cases=4)   # bị --qc-dir ghi đè
    cfg_path = tmp_path / "pp.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    monkeypatch.setattr(pl, "read_seg_frames", lambda p: segs[Path(p).relative_to(raw).as_posix()])
    flaky = {"calls": 0}

    from src.data.ct_utils import StageError

    def read_ct(p):
        rel = Path(p).relative_to(raw).as_posix()
        if rel == "P4/CT_S4":     # đúng bước + thông báo của preprocess_lidc.read_ct_series (đóng băng) khi trùng z
            raise StageError("read_ct", "có 1 lát trùng tọa độ z")
        if rel == "P2/CT_S2":
            flaky["calls"] += 1
            if flaky["calls"] == 1:
                raise OSError(5, "Input/output error (Drive FUSE)")      # lỗi tạm thời → with_retry đọc lại
        return cts[rel]

    monkeypatch.setattr(pl, "read_ct_series", read_ct)
    qc_dir = tmp_path / "qc_cli"
    argv = ["--dataset", "lidc", "--raw-dir", str(raw), "--out-dir", str(out), "--splits", str(sp / "detect_lidc.json"),
            "--config", str(cfg_path), "--workers", "1", "--qc-dir", str(qc_dir)]
    luna_before = {q.name: pp.sha256_file(q) for q in luna.glob("*.npz")}
    rc = pp.main(argv)
    return {"rc": rc, "luna_before": luna_before, "argv": argv, "out": out, "luna": luna, "imgs": imgs, "cfg": cfg,
            "split": sp / "detect_lidc.json", "qc_dir": qc_dir, "flaky": flaky}


def test_lidc_branch_independent_and_labels_by_readers(lidc_env):
    out, luna = lidc_env["out"], lidc_env["luna"]
    assert lidc_env["rc"] == 0
    # độc lập: mọi scan hợp lệ (kể cả S1 trùng LUNA16) có .npz riêng trong lidc/; .npz LUNA16 bên cạnh không bị đụng tới
    assert sorted(p.name for p in out.glob("*.npz")) == ["S1.npz", "S2.npz"]
    assert {q.name: pp.sha256_file(q) for q in luna.glob("*.npz")} == lidc_env["luna_before"]
    sc = pd.read_csv(out / "scans.csv", dtype={"scan_id": str}).set_index("scan_id")
    assert "npz_rel_path" not in sc.columns and "reused" not in sc.columns and "S3" not in sc.index
    assert {"hu_mean", "hu_std"} <= set(sc.columns) and (sc["hu_std"] > 0).all()
    for name in ("scans.csv", "targets.csv", "ignored.csv", "manifest.json", "preprocess_3d_summary.json"):
        assert "../luna16" not in (out / name).read_text(encoding="utf-8"), name
    err = pd.read_csv(out / "errors.csv")
    assert err["stage"].tolist() == ["nonuniform_slices", "read_ct"] and err["series_uid"].tolist() == ["S3", "S4"]
    assert lidc_env["flaky"]["calls"] == 2                         # OSError tạm thời được thử lại đúng 1 lần
    # .npz v2: int16 HU nguyên bản + thống kê khối phổi
    for sid in ("S1", "S2"):
        with np.load(out / f"{sid}.npz") as z:
            assert z["vol_hu"].dtype == np.int16 and int(z["preproc_version"]) == 2 and "vol_u8" not in z.files
            assert float(z["hu_std"]) > 0 and int(z["vol_hu"].min()) >= -1000
    # nhãn: cụm 4 bác sĩ → targets, cụm 2 bác sĩ → ignored, cụm label_anomaly không xuất hiện ở đâu
    tg = pd.read_csv(out / "targets.csv", dtype={"scan_id": str, "nodule_key": str})
    ig = pd.read_csv(out / "ignored.csv", dtype={"scan_id": str, "nodule_key": str})
    assert sorted(tg["scan_id"]) == ["S1", "S2"] and set(tg["n_readers"]) == {4} and set(tg["nodule_key"]) == {"Nodule 1"}
    assert sorted(ig["scan_id"]) == ["S1", "S2"] and set(ig["n_readers"]) == {2} and set(ig["reason"]) == {"few_readers"}
    assert "Nodule 3" not in set(tg["nodule_key"]) | set(ig["nodule_key"])
    for sid in ("S1", "S2"):     # tâm 3D đúng tọa độ thế giới (S2 nằm sấp)
        row = tg[tg["scan_id"] == sid].iloc[0]
        assert np.abs(row[["world_x", "world_y", "world_z"]].to_numpy(float) - lidc_env["imgs"][sid][1]).max() < 0.75
        assert row["r_mm"] == pytest.approx(row["diameter_mm"] / 2) and bool(row["margin_ok"])
        assert row["shell_soft_frac"] > 0                           # vỏ quanh nốt dính thành ngực có mô mềm (HU int16)
    summ = json.loads((out / "preprocess_3d_summary.json").read_text(encoding="utf-8"))
    c1 = summ["checks"]["1_counts_errors"]
    assert summ["checks"]["all_ok"] and summ["n_skipped_nonuniform"] == 1 and summ["n_skipped_duplicate_z"] == 1
    assert summ["preproc_version"] == 2 and summ["storage_dtype"] == "int16"
    assert c1["n_scans"] == 2 and c1["expected_targets"] == 2 and "n_reused_npz" not in c1
    assert summ["lidc"]["n_label_anomaly"] == 12 and summ["lidc"]["n_npz"] == 2 and "reuse_dir" not in summ["lidc"]
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert {"S1.npz", "S2.npz"} <= set(man["files"]) and "reused_from" not in man
    assert man["preproc_version"] == 2 and man["storage_dtype"] == "int16"
    assert pp.verify_manifest(out) == []
    # --qc-dir thắng qc.dir của config
    assert summ["qc_dir"] == lidc_env["qc_dir"].as_posix() and list(lidc_env["qc_dir"].glob("lidc_*.png"))
    assert not Path(lidc_env["cfg"]["qc"]["dir"]).exists()


def test_lidc_npz_is_loaded_by_dataset_and_export(lidc_env):
    from src.detect.dataset_3d import DetectionDataset
    from src.detect.det_config import load_det_config
    from src.detect.export_det_bundle import parity_windows

    out = lidc_env["out"]
    cfg = load_det_config(ROOT / "configs" / "detect" / "scpm_baseline.yaml", ["dataset=lidc"])
    assert cfg["data"]["norm_mode"] == "zscore"
    ds = DetectionDataset(out, ["S1", "S2"], cfg)
    sc = c3.load_scan_npz(out / "S1.npz")
    assert np.array_equal(ds.load_volume("S1"), sc.vol_hu) and ds.load_volume("S2").dtype == np.int16
    assert len(ds.nodules["S1"]) == 1 and len(ds.ignored["S2"]) == 1
    it = ds.make_item(sc.vol_hu, "S1", (0, 0, 0), None, (sc.hu_mean, sc.hu_std))
    P = int(cfg["data"]["patch_size"])
    want = c3.normalize_volume(c3.extract_window(sc.vol_hu, (0, 0, 0), P), "zscore", hu_mean=sc.hu_mean,
                               hu_std=sc.hu_std)
    assert it["image"].dtype == np.float32 and np.array_equal(it["image"][0], want)
    x, info = parity_windows(out, 4, 32, False, seed=0)
    assert x.shape == (4, 1, 32, 32, 32) and all(i.get("source") != "random" for i in info)
    xw, _ = parity_windows(out, 4, 32, False, seed=0, norm_mode="window")
    assert float(xw.min()) >= 0.0 and float(xw.max()) <= 1.0 and float(x.min()) < 0.0   # zscore có giá trị âm


def test_with_retry_transient_and_permanent_oserror():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] <= 2:
            raise OSError(5, "EIO")
        return "ok"

    assert pp.with_retry(flaky, sleep_s=0.0) == "ok" and calls["n"] == 3           # 2 lần thử lại
    calls["n"] = 0
    with pytest.raises(OSError):
        pp.with_retry(flaky, retries=1, sleep_s=0.0)                               # hết lượt thử lại → ném lỗi
    assert calls["n"] == 2
    seen = {"n": 0}

    def missing():
        seen["n"] += 1
        raise FileNotFoundError("không có")

    with pytest.raises(FileNotFoundError):
        pp.with_retry(missing, sleep_s=0.0)
    assert seen["n"] == 1                                                            # lỗi vĩnh viễn không thử lại
    assert pp.IO_RETRIES == 2 and pp.IO_RETRY_SLEEP_S == 1.5


def test_preprocess_3d_parser_has_qc_dir_not_reuse_dir():
    p = pp.build_parser()
    flags = {s for a in p._actions for s in a.option_strings if s.startswith("--")} - {"--help"}
    assert flags == {"--dataset", "--raw-dir", "--out-dir", "--splits", "--config", "--workers", "--limit", "--qc-dir"}
    assert p.parse_args(["--dataset", "nsclc", "--raw-dir", "r", "--out-dir", "o"]).qc_dir is None


def test_lidc_detect_split_zero_leakage(lidc_env):
    det = json.loads(lidc_env["split"].read_text(encoding="utf-8"))
    where = {p: k for k in pp.SPLITS for p in det["patients"][k]}
    assert det["primary"] == "lidc" and det["dataset"] == "lidc"
    assert where["P2"] == "val" and det["assignment"]["P2"] == "lidc_val"            # val của lidc.json giữ nguyên
    # P3 (train lidc nhưng test luna16 → guard) chỉ có scan S3 lát không đều: bị loại khỏi split, ghi lại nguyên gán cũ
    exc = {e["scan_id"]: e for e in det["excluded_raw_defects"]}
    assert exc["S3"]["split"] == "test" and exc["S3"]["assignment"] == "luna16_test_guard"
    assert "P3" not in where and "P4" not in where
    assert where["P1"] == "train"
    summ = json.loads((lidc_env["out"] / "preprocess_3d_summary.json").read_text(encoding="utf-8"))
    leak = summ["checks"]["4_no_leakage"]
    assert leak["ok"] and all(not leak[k]["patient_overlap"] for k in ("luna16", "lidc", "nsclc"))
    assert det["content_sha256"] == pp.content_sha256(det)


def test_lidc_duplicate_z_scan_counted_as_raw_defect(lidc_env):
    """Ca lát trùng tọa độ z (hàm đóng băng chặn ở `read_ct`) là lỗi DICOM gốc như `nonuniform_slices`: ghi
    `skipped_duplicate_z`, trừ nốt của nó khỏi kỳ vọng, `n_errors = 0` → kiểm tra 1 đạt."""
    frozen = (ROOT / "src" / "data" / "preprocess_lidc.py").read_text(encoding="utf-8")
    assert pp.DUPLICATE_Z_MARK in frozen and 'StageError("read_ct"' in frozen   # cụm từ nhận diện khớp mã đóng băng
    summ = json.loads((lidc_env["out"] / "preprocess_3d_summary.json").read_text(encoding="utf-8"))
    c1 = summ["checks"]["1_counts_errors"]
    assert c1["ok"] and c1["n_errors"] == 0
    assert c1["n_scans"] + c1["n_skipped_nonuniform"] + c1["n_skipped_duplicate_z"] == c1["expected_scans"] == 4
    assert [r["series_uid"] for r in c1["skipped_duplicate_z"]] == ["S4"]
    assert c1["skipped_duplicate_z"][0]["stage"] == "read_ct"
    assert [r["series_uid"] for r in c1["skipped_nonuniform"]] == ["S3"]
    assert c1["expected_targets"] == c1["n_targets"] == 2       # nốt 4 bác sĩ của S3, S4 đã trừ
    assert not (lidc_env["out"] / "S4.npz").exists()


def test_lidc_split_drops_scans_without_npz(lidc_env):
    """`detect_lidc.json` chỉ giữ scan có `.npz` (train_det / eval_det không gặp FileNotFoundError); scan bị loại ghi ở
    `excluded_raw_defects`; `content_sha256`, `stats`, leakage và manifest tính trên split đã lọc."""
    out = lidc_env["out"]
    det = json.loads(lidc_env["split"].read_text(encoding="utf-8"))
    listed = {s for k in pp.SPLITS for s in det[k]}
    assert listed == {p.stem for p in out.glob("*.npz")} == {"S1", "S2"}
    assert all((out / f"{s}.npz").is_file() for s in listed)
    exc = {e["scan_id"]: e for e in det["excluded_raw_defects"]}
    assert set(exc) == {"S3", "S4"} and det["excluded_other"] == []
    assert exc["S3"]["raw_defect"] == "nonuniform_slices" and exc["S4"]["raw_defect"] == "duplicate_z"
    assert exc["S4"]["patient_id"] == "P4" and exc["S4"]["split"] == "train" and exc["S4"]["n_annotations"] == 1
    assert {p for k in pp.SPLITS for p in det["patients"][k]} == {"P1", "P2"}
    assert set(det["assignment"]) == {"P1", "P2"} and sum(det["assignment_counts"].values()) == 2
    assert sum(det["stats"][k]["n_scans"] for k in pp.SPLITS) == 2
    assert sum(det["stats"][k]["n_nodules"] for k in pp.SPLITS) == 2
    assert det["content_sha256"] == pp.content_sha256(det)
    summ = json.loads((out / "preprocess_3d_summary.json").read_text(encoding="utf-8"))
    assert summ["split"]["content_sha256"] == det["content_sha256"] and summ["split"]["n_excluded_raw_defects"] == 2
    assert summ["checks"]["4_no_leakage"]["ok"]
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert man["split"]["content_sha256"] == det["content_sha256"]
    assert man["split"]["sha256"] == pp.sha256_file(lidc_env["split"])     # manifest ghi SAU khi lọc split


def test_restrict_split_to_scans_noop_and_other_errors():
    scans, luna, lidc = _toy_sources()
    sp = pp.build_detect_splits(scans, luna, lidc, seed=42, primary="lidc")
    all_ids = [s for k in pp.SPLITS for s in sp[k]]
    assert pp.restrict_split_to_scans(sp, scans, all_ids, pd.DataFrame()) is None
    gone = sp["train"][0]
    err = pd.DataFrame([{"series_uid": gone, "patient_id": "x", "stage": "preprocess", "error": "ValueError: hỏng"}])
    new = pp.restrict_split_to_scans(sp, scans, [s for s in all_ids if s != gone], err)
    assert gone not in new["train"] and new["excluded_raw_defects"] == []
    assert [e["scan_id"] for e in new["excluded_other"]] == [gone] and new["excluded_other"][0]["stage"] == "preprocess"
    for k in pp.SPLITS:   # scan còn lại giữ nguyên split
        assert new[k] == [s for s in sp[k] if s != gone]


def test_build_detect_splits_lidc_primary_locks_both_heldouts():
    scans, luna, lidc = _toy_sources()
    sp = pp.build_detect_splits(scans, luna, lidc, seed=42, primary="lidc")
    where = {p: k for k in pp.SPLITS for p in sp["patients"][k]}
    held = {p for s in (luna, lidc) for k in ("val", "test") for p in s["patients"][k]}
    assert not (set(sp["patients"]["train"]) & held)
    assert where["G"] == "val" and sp["assignment"]["G"] == "lidc_val"
    assert where["C"] == "val" and sp["assignment"]["C"] == "luna16_val"
    with pytest.raises(ValueError):
        pp.build_detect_splits(scans, luna, lidc, primary="nsclc")


# ---------------------------------------------------------------------------
# Cache `.npy` + mmap (`DET_NPY_CACHE`) — trùng từng bit với đường `.npz`, tự làm mới, thiếu đĩa → rơi về `.npz`
# ---------------------------------------------------------------------------
def _write_toy_npz(path: Path, vol: np.ndarray, fallback: bool = False) -> None:
    shape = vol.shape
    m, s = c3.hu_stats(vol)
    geom = c3.Geometry3D(orig_shape_zyx=(shape[0] // 2, shape[1], shape[2]), orig_spacing_zyx=(2.0, 0.7, 0.7),
                         origin_xyz=(-151.3, -170.25, -312.5), direction=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
                         resampled_shape_zyx=(shape[0] + 9, shape[1] + 20, shape[2] + 30),
                         crop_zyx=(3, 3 + shape[0], 11, 11 + shape[1], 17, 17 + shape[2]))
    np.savez_compressed(path, vol_hu=vol, hu_mean=m, hu_std=s, **geom.to_npz_fields(),
                        lung_crop_fallback=np.asarray(fallback), preproc_version=np.asarray(2, np.int32))


@pytest.fixture()
def npy_cache_env(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    d = tmp_path / "detect_3d" / "luna16"
    d.mkdir(parents=True)
    shapes = {"1.3.6.1.4.1.14519.5.2.1.6279.6001.100": (120, 150, 140), "S1": (70, 90, 110), "S2": (100, 100, 100)}
    for i, (sid, shape) in enumerate(shapes.items()):
        _write_toy_npz(d / f"{sid}.npz", rng.integers(-1200, 1800, shape).astype(np.int16), fallback=(i == 2))
    ids = list(shapes)
    pd.DataFrame([{"scan_id": ids[0], "patient_id": "P0", "z": 60.2, "y": 70.4, "x": 66.1, "r_mm": 6.0},
                  {"scan_id": ids[0], "patient_id": "P0", "z": 20.0, "y": 30.0, "x": 40.0, "r_mm": 3.5},
                  {"scan_id": "S1", "patient_id": "P1", "z": 30.0, "y": 44.0, "x": 50.0, "r_mm": 9.0}]).to_csv(
        d / "targets.csv", index=False)
    pd.DataFrame([{"scan_id": "S1", "patient_id": "P1", "z": 10.0, "y": 10.0, "x": 10.0, "r_mm": 4.0}]).to_csv(
        d / "ignored.csv", index=False)
    pp.write_manifest(d, None)
    root = tmp_path / "npy_cache"
    monkeypatch.setenv(c3.NPY_CACHE_ENV, str(root))
    return d, ids, root


def _items_equal(a: dict, b: dict) -> None:
    assert set(a) == set(b)
    for k in a:
        if isinstance(a[k], np.ndarray):
            assert a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k]), k
            if a[k].dtype == np.float32:
                assert np.array_equal(a[k].view(np.uint32), b[k].view(np.uint32)), k
        else:
            assert a[k] == b[k], k


def _release_mmaps():
    import gc

    gc.collect()                    # Windows: không thay được tệp .npy khi còn mmap mở


@pytest.mark.parametrize("norm_mode,augment", [("zscore", True), ("window", False)])
def test_npy_cache_dataset_bit_identical(npy_cache_env, norm_mode, augment):
    from src.detect.dataset_3d import DetectionDataset
    from src.detect.det_config import load_det_config

    d, ids, root = npy_cache_env
    cfg = load_det_config(ROOT / "configs" / "detect" / "scpm_baseline.yaml",
                          [f"data.norm_mode={norm_mode}", "model.coord_maps=true"])
    logs: list[str] = []
    cache = c3.ensure_npy_cache(d, ids, log=logs.append)
    assert cache is not None and cache.parent == root and cache.name.startswith("luna16_")
    assert sorted(p.name for p in cache.glob("*.npy")) == sorted(f"{s}.npy" for s in ids)
    assert not list(cache.glob("*.tmp")) and any("giải nén 3 scan" in m for m in logs)
    ds0 = DetectionDataset(d, ids, cfg, augment=augment)                    # đường .npz cũ
    ds1 = DetectionDataset(d, ids, cfg, augment=augment, npy_cache=cache)   # đường cache mmap
    assert ds1.manifest_files and ds0.manifest_files is None
    for sid in ids:
        a, b = ds0.load_scan(sid), ds1.load_scan(sid)
        assert isinstance(b.vol_hu, np.memmap) and not isinstance(a.vol_hu, np.memmap)
        assert b.vol_hu.dtype == np.int16 and np.array_equal(a.vol_hu, b.vol_hu)
        assert (a.hu_mean, a.hu_std, a.lung_crop_fallback) == (b.hu_mean, b.hu_std, b.lung_crop_fallback)
        assert a.geometry == b.geometry
        del a, b
    for epoch in (0, 5):
        ds0.set_epoch(epoch)
        ds1.set_epoch(epoch)
        for i in range(len(ids)):
            _items_equal(ds0[i], ds1[i])
    # lần gọi sau: mọi mục cache còn hợp lệ → không giải nén lại
    logs.clear()
    assert c3.ensure_npy_cache(d, ids, log=logs.append) == cache and logs == []


def test_npy_cache_refreshes_when_npz_changes(npy_cache_env):
    from src.detect.dataset_3d import DetectionDataset
    from src.detect.det_config import load_det_config

    d, ids, root = npy_cache_env
    cfg = load_det_config(ROOT / "configs" / "detect" / "scpm_baseline.yaml", [])
    cache = c3.ensure_npy_cache(d, ids, log=lambda m: None)
    sid = ids[1]
    old = c3.load_scan_npz(d / f"{sid}.npz")
    # (1) có manifest: .npz đổi nội dung + manifest đổi SHA → mục cache cũ bị bỏ qua, rồi được tạo lại
    _write_toy_npz(d / f"{sid}.npz", (old.vol_hu[:, :80, :] // 2 + 7).astype(np.int16))
    pp.write_manifest(d, None)
    new = c3.load_scan_npz(d / f"{sid}.npz")
    ds = DetectionDataset(d, ids, cfg, npy_cache=cache)
    sc = ds.load_scan(sid)
    assert not isinstance(sc.vol_hu, np.memmap) and np.array_equal(sc.vol_hu, new.vol_hu)   # khóa lệch → .npz
    assert sc.hu_mean == new.hu_mean != old.hu_mean
    del sc
    _release_mmaps()
    logs: list[str] = []
    c3.ensure_npy_cache(d, ids, log=logs.append)
    assert any("giải nén 1 scan" in m for m in logs)
    sc = ds.load_scan(sid)
    assert isinstance(sc.vol_hu, np.memmap) and np.array_equal(sc.vol_hu, new.vol_hu)
    assert (sc.hu_mean, sc.hu_std) == (new.hu_mean, new.hu_std)
    del sc
    _release_mmaps()
    # (2) không có manifest: khóa (size, mtime_ns) → đổi tệp là tạo lại
    (d / "manifest.json").unlink()
    assert c3.read_manifest_files(d) is None
    c3.ensure_npy_cache(d, ids, log=lambda m: None)                        # khóa đổi dạng sha256 → stat: tạo lại cả 3
    ds2 = DetectionDataset(d, ids, cfg, npy_cache=cache)
    vol3 = np.full((64, 64, 64), -321, np.int16)
    _write_toy_npz(d / f"{sid}.npz", vol3)
    st = (d / f"{sid}.npz").stat()
    import os
    os.utime(d / f"{sid}.npz", ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
    assert np.array_equal(ds2.load_scan(sid).vol_hu, vol3)                  # cache cũ không bao giờ trả dữ liệu sai
    _release_mmaps()
    logs.clear()
    c3.ensure_npy_cache(d, ids, log=logs.append)
    assert any("giải nén 1 scan" in m for m in logs)
    sc = ds2.load_scan(sid)
    assert isinstance(sc.vol_hu, np.memmap) and np.array_equal(sc.vol_hu, vol3)
    del sc


def test_npy_cache_low_disk_falls_back_to_npz(npy_cache_env, monkeypatch):
    import collections

    from src.detect.dataset_3d import DetectionDataset
    from src.detect.det_config import load_det_config

    d, ids, root = npy_cache_env
    need = sum(c3._npz_volume_bytes(d / f"{s}.npz") for s in ids)
    assert need == sum(int(np.prod(c3.load_scan_npz(d / f"{s}.npz").vol_hu.shape)) * 2 for s in ids) + 3 * 128
    Usage = collections.namedtuple("Usage", "total used free")
    margin = int(c3.NPY_CACHE_MIN_FREE_GB * 2 ** 30)
    monkeypatch.setattr(c3.shutil, "disk_usage", lambda p: Usage(10 ** 13, 0, need + margin - 1))
    logs: list[str] = []
    assert c3.ensure_npy_cache(d, ids, log=logs.append) is None            # thiếu 1 byte → không crash, đọc .npz
    assert any("đọc .npz như cũ" in m for m in logs) and not list(root.rglob("*.npy"))
    cfg = load_det_config(ROOT / "configs" / "detect" / "scpm_baseline.yaml", [])
    ds = DetectionDataset(d, ids, cfg, npy_cache=None)
    assert ds[0]["image"].shape[-1] == int(cfg["data"]["patch_size"])
    monkeypatch.setattr(c3.shutil, "disk_usage", lambda p: Usage(10 ** 13, 0, need + margin))
    assert c3.ensure_npy_cache(d, ids, log=logs.append) is not None and len(list(root.rglob("*.npy"))) == 3


def test_npy_cache_env_and_dir_per_data_dir(tmp_path, monkeypatch):
    monkeypatch.delenv(c3.NPY_CACHE_ENV, raising=False)
    assert c3.npy_cache_root() is None and c3.npy_cache_dir(tmp_path) is None
    assert c3.ensure_npy_cache(tmp_path, ["x"]) is None
    monkeypatch.setenv(c3.NPY_CACHE_ENV, "  ")
    assert c3.npy_cache_root() is None
    monkeypatch.setenv(c3.NPY_CACHE_ENV, str(tmp_path / "cache"))
    dirs = {c3.npy_cache_dir(tmp_path / a / "detect_3d" / b) for a in ("x", "y") for b in ("luna16", "lidc", "nsclc")}
    assert len(dirs) == 6 and all(p.parent == tmp_path / "cache" for p in dirs)
    assert c3.npy_cache_dir(tmp_path / "x" / "detect_3d" / "lidc").name.startswith("lidc_")
    # scan thiếu .npz: bỏ qua khi tạo cache (đường .npz báo lỗi thiếu tệp như cũ)
    assert c3.ensure_npy_cache(tmp_path, ["không_có"]) == c3.npy_cache_dir(tmp_path)
    with pytest.raises(FileNotFoundError):
        c3.load_scan_volume(tmp_path / "không_có.npz", c3.npy_cache_dir(tmp_path))
