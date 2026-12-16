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
# Nhánh `lidc` (2026-12-16): tái dùng `.npz` LUNA16, nhãn đồng thuận theo số bác sĩ, label_anomaly, npz_rel_path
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
    """3 scan LIDC tổng hợp: S1 (P1) có `.npz` LUNA16 để tái dùng; S2 (P2, nằm sấp) đọc DICOM mới; S3 (P3) lát không
    đều. Cụm 4 bác sĩ → dương, cụm 2 bác sĩ → ignored, cụm 3 bác sĩ `label_anomaly` → loại. Chạy `main` một lần."""
    with pytest.MonkeyPatch.context() as mp:
        yield _lidc_env(tmp_path_factory.mktemp("lidc"), mp)


def _lidc_env(tmp_path, monkeypatch):
    import yaml

    import src.data.preprocess_lidc as pl
    from src.data.preprocess_lidc import PRONE_SEG_IOP

    reuse, out, raw = tmp_path / "detect_3d" / "luna16", tmp_path / "detect_3d" / "lidc", tmp_path / "raw"
    imgs, cts, segs, ct_rows, seg_rows = {}, {}, {}, [], []
    spec = {"S1": ("P1", None, None, True), "S2": ("P2", PRONE_DIR, PRONE_SEG_IOP, False),
            "S3": ("P3", None, None, False)}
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
    # .npz LUNA16 của S1 (như preprocess_3d --dataset luna16 đã tạo)
    pre = c3.preprocess_ct_3d(imgs["S1"][0])
    pp.save_scan(reuse, "S1", pre, {"dataset": "luna16", "scan_id": "S1", "patient_id": "P1", "targets": [],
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
                                              "patients": {"train": ["P1", "P3"], "val": ["P2"], "test": []}}))
    pd.DataFrame({"patient_id": ["R01-001"], "ref_ct_uid": ["X"]}).to_csv(sp / "nsclc_selected.csv", index=False)
    from src.utils import load_config

    cfg = load_config(ROOT / pp.DEFAULT_CONFIG)
    cfg["lidc"].update(ct_scans_csv=str(idx / "ct_scans.csv"), seg_index_csv=str(idx / "seg_index.csv"),
                       reuse_luna16_dir=str(reuse), expected_scans=3)
    cfg["splits"].update(luna16_json=str(sp / "luna16.json"), lidc_json=str(sp / "lidc.json"),
                         nsclc_selected=str(sp / "nsclc_selected.csv"))
    cfg["qc"].update(dir=str(tmp_path / "qc"), n_cases=4)
    cfg_path = tmp_path / "pp.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    monkeypatch.setattr(pl, "read_seg_frames", lambda p: segs[Path(p).relative_to(raw).as_posix()])
    monkeypatch.setattr(pl, "read_ct_series", lambda p: cts[Path(p).relative_to(raw).as_posix()])
    argv = ["--dataset", "lidc", "--raw-dir", str(raw), "--out-dir", str(out), "--splits", str(sp / "detect_lidc.json"),
            "--config", str(cfg_path), "--workers", "1"]
    before = sorted(p.name for p in reuse.glob("*.npz"))
    rc = pp.main(argv)
    return {"rc": rc, "reuse_before": before, "argv": argv, "out": out, "reuse": reuse, "imgs": imgs, "cfg": cfg, "split": sp / "detect_lidc.json"}


def test_lidc_branch_reuses_npz_and_labels_by_readers(lidc_env):
    out, reuse = lidc_env["out"], lidc_env["reuse"]
    before = lidc_env["reuse_before"]
    assert lidc_env["rc"] == 0
    # tái dùng: không có bản sao S1.npz trong lidc/, .npz LUNA16 không bị đụng tới; S2 mới được ghi; S3 bị loại
    assert sorted(p.name for p in out.glob("*.npz")) == ["S2.npz"]
    assert sorted(p.name for p in reuse.glob("*.npz")) == before
    sc = pd.read_csv(out / "scans.csv", dtype={"scan_id": str, "npz_rel_path": str}).set_index("scan_id")
    assert sc.loc["S1", "npz_rel_path"] == "../luna16/S1.npz" and bool(sc.loc["S1", "reused"])
    assert sc.loc["S2", "npz_rel_path"] == "S2.npz" and not bool(sc.loc["S2", "reused"])
    assert "S3" not in sc.index
    err = pd.read_csv(out / "errors.csv")
    assert err["stage"].tolist() == ["nonuniform_slices"] and err["series_uid"].tolist() == ["S3"]
    # nhãn: cụm 4 bác sĩ → targets, cụm 2 bác sĩ → ignored, cụm label_anomaly không xuất hiện ở đâu
    tg = pd.read_csv(out / "targets.csv", dtype={"scan_id": str, "nodule_key": str})
    ig = pd.read_csv(out / "ignored.csv", dtype={"scan_id": str, "nodule_key": str})
    assert sorted(tg["scan_id"]) == ["S1", "S2"] and set(tg["n_readers"]) == {4} and set(tg["nodule_key"]) == {"Nodule 1"}
    assert sorted(ig["scan_id"]) == ["S1", "S2"] and set(ig["n_readers"]) == {2} and set(ig["reason"]) == {"few_readers"}
    assert "Nodule 3" not in set(tg["nodule_key"]) | set(ig["nodule_key"])
    for sid in ("S1", "S2"):     # tâm 3D đúng tọa độ thế giới (S2 nằm sấp, S1 qua Geometry3D của .npz tái dùng)
        row = tg[tg["scan_id"] == sid].iloc[0]
        assert np.abs(row[["world_x", "world_y", "world_z"]].to_numpy(float) - lidc_env["imgs"][sid][1]).max() < 0.75
        assert row["r_mm"] == pytest.approx(row["diameter_mm"] / 2) and bool(row["margin_ok"])
    summ = json.loads((out / "preprocess_3d_summary.json").read_text(encoding="utf-8"))
    c1 = summ["checks"]["1_counts_errors"]
    assert summ["checks"]["all_ok"] and summ["n_skipped_nonuniform"] == 1
    assert c1["n_scans"] == 2 and c1["expected_targets"] == 2 and c1["n_reused_npz"] == 1
    assert summ["lidc"]["n_label_anomaly"] == 9 and summ["lidc"]["n_reused"] == 1 and summ["lidc"]["n_new_npz"] == 1
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert "S2.npz" in man["files"] and "S1.npz" not in man["files"] and man["reused_from"]["n_reused"] == 1
    assert pp.verify_manifest(out) == []
    assert list(Path(lidc_env["cfg"]["qc"]["dir"]).glob("lidc_*.png"))


def test_lidc_npz_rel_path_is_loaded_by_dataset_eval_export(lidc_env):
    from src.detect.dataset_3d import DetectionDataset
    from src.detect.det_config import load_det_config
    from src.detect.export_det_bundle import parity_windows

    out, reuse = lidc_env["out"], lidc_env["reuse"]
    paths = c3.npz_path_map(out)
    assert paths["S1"].resolve() == (reuse / "S1.npz").resolve() and paths["S2"].resolve() == (out / "S2.npz").resolve()
    assert c3.resolve_npz(out, "S9", paths) == out / "S9.npz"                 # fallback <data_dir>/<scan_id>.npz
    cfg = load_det_config(ROOT / "configs" / "detect" / "scpm_baseline.yaml", ["dataset=lidc"])
    ds = DetectionDataset(out, ["S1", "S2"], cfg)
    with np.load(reuse / "S1.npz") as z:
        assert np.array_equal(ds.load_volume("S1"), z["vol_u8"])
    assert ds.load_volume("S2").dtype == np.uint8 and len(ds.nodules["S1"]) == 1 and len(ds.ignored["S2"]) == 1
    x, info = parity_windows(out, 4, 32, False, seed=0)
    assert x.shape == (4, 1, 32, 32, 32) and all(i.get("source") != "random" for i in info)


def test_lidc_detect_split_zero_leakage(lidc_env):
    det = json.loads(lidc_env["split"].read_text(encoding="utf-8"))
    where = {p: k for k in pp.SPLITS for p in det["patients"][k]}
    assert det["primary"] == "lidc" and det["dataset"] == "lidc"
    assert where["P2"] == "val" and det["assignment"]["P2"] == "lidc_val"            # val của lidc.json giữ nguyên
    assert where["P3"] == "test" and det["assignment"]["P3"] == "luna16_test_guard"  # train lidc nhưng test luna16
    assert where["P1"] == "train"
    summ = json.loads((lidc_env["out"] / "preprocess_3d_summary.json").read_text(encoding="utf-8"))
    leak = summ["checks"]["4_no_leakage"]
    assert leak["ok"] and all(not leak[k]["patient_overlap"] for k in ("luna16", "lidc", "nsclc"))
    assert det["content_sha256"] == pp.content_sha256(det)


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
