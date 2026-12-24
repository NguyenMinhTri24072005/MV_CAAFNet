"""SPECS §16.1 — lõi `caafseg.detect` (0 torch) trên Detector ONNX tổng hợp (`detect_helpers`):
- 3D Sphere NMS (`Z10`) là đúng hàm của `src.detect.froc` (không chép công thức), gộp trùng giữa các cửa sổ chồng lấp;
- cửa sổ trượt tìm đúng tâm quả cầu tổng hợp: hướng chuẩn LPS, spacing bất đẳng hướng, ca nằm sấp (lật trục) đọc qua
  `caafseg.io`, ánh xạ ngược `crop_1mm → (z, y, x)` voxel nguyên + tọa độ thế giới (`Z8`);
- phiên bản hộp phổi theo bundle (`lung_box_version`, chẩn đoán `Z8` CP-15 → Phase 16);
- *graceful degradation* khi vắng / rỗng / sai `registry_detect.yaml` hoặc thiếu bundle (`Z9`);
- phiên ORT `enable_cpu_mem_arena = False`, `intra = ORT_NUM_THREADS`, `inter = 1` và giải phóng khối 1 mm sau
  `detect` (`Z7`).
"""
from __future__ import annotations

import gc
import inspect
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
import yaml

from detect_helpers import (DET_ID, chest_phantom, detect_registry_entry, detector_meta, make_volume,
                            write_detect_registry, write_detector_bundle)

pytest.importorskip("onnx")


@pytest.fixture
def det_bundle(tmp_path):
    from caafseg.detect import load_detector_bundle

    return load_detector_bundle(write_detector_bundle(tmp_path / "models"))


# ---------------------------------------------------------------------------
# Z10 — Sphere NMS một nguồn
# ---------------------------------------------------------------------------
def test_sphere_nms_and_infer_volume_are_src_detect_functions():
    import caafseg.detect as cd
    from src.detect import coords_3d, froc

    assert cd.sphere_nms is froc.sphere_nms
    assert cd.infer_volume is froc.infer_volume
    assert cd.preprocess_sitk_image is coords_3d.preprocess_sitk_image
    src = inspect.getsource(cd)
    for forbidden in ("def sphere_nms", "maximum_filter", "def decode_window", "def sliding_window_grid",
                      "def crop1mm_to_orig", "+ 0.5 + "):
        assert forbidden not in src, forbidden


def test_sphere_nms_merges_duplicates_and_keeps_distinct():
    from caafseg.detect import sphere_nms

    c = np.array([[40.5, 60, 66, 4, 0.8],      # trùng cầu điểm cao (cửa sổ kề): d = 0,5 ≤ max(r) → loại
                  [80.0, 20, 20, 3, 0.6],      # xa → giữ
                  [40.0, 60, 66, 4, 0.9],      # cầu điểm cao nhất (đầu vào không cần sắp sẵn)
                  [46.0, 60, 66, 4, 0.7],      # d = 6 > max(r, 3): SIoU ≈ 0,045 ≤ 0,2 → giữ
                  [42.0, 60, 66, 5, 0.65]])    # d = 2 ≤ max(5, 4, 3) → loại
    out = sphere_nms(c, siou_thresh=0.2, min_dist_mm=3.0)
    assert out[:, 4].tolist() == [0.9, 0.7, 0.6]
    assert out[0, :3].tolist() == [40.0, 60.0, 66.0]
    strict = sphere_nms(c, siou_thresh=0.01, min_dist_mm=3.0)    # τ nhỏ → cầu cắt nhau (SIoU 0,045) bị loại
    assert strict[:, 4].tolist() == [0.9, 0.6]


def test_overlapping_windows_yield_one_candidate_per_sphere(det_bundle):
    from caafseg.detect import detect

    vol = make_volume(chest_phantom())                     # 80 × 128 × 128 mm → 1 × 2 × 2 = 4 cửa sổ chồng lấp
    res = detect(vol, det_bundle, min_score=0.3, max_candidates=10)
    assert res.n_windows == 4
    assert len(res.candidates) == 1                         # cả 4 cửa sổ đều thấy nốt → NMS gộp còn 1
    assert res.candidates[0].cid == 1


# ---------------------------------------------------------------------------
# Cửa sổ trượt tìm đúng tâm + ánh xạ ngược (Z8)
# ---------------------------------------------------------------------------
def test_detect_finds_sphere_center_lps(det_bundle):
    from caafseg.detect import detect

    vol = make_volume(chest_phantom(centers_mm=((40.0, 64.0, 70.0),)), origin_xyz=(-50.0, -80.0, -120.0))
    res = detect(vol, det_bundle)
    assert res.model == f"{DET_ID}@0.0.1" and res.min_score == 0.5 and res.flags == []
    (c,) = res.candidates
    assert c.zyx == [40, 64, 70]
    assert c.diameter_mm == pytest.approx(8.0)
    assert 0.5 <= c.score <= 1.0
    world = np.asarray(vol.index_to_world((40, 64, 70)))
    assert np.allclose(c.world_xyz, world, atol=1e-3)
    assert res.lung_box_version == 2 and res.timings["infer_s"] >= 0


def test_detect_accepts_shared_preprocessing(det_bundle):
    """`pre` tính sẵn cho cùng kết quả với tự tiền xử lý, dùng lại được nhiều lần; khác phiên bản hộp phổi thì từ chối."""
    from caafseg.detect import detect, preprocess

    vol = make_volume(chest_phantom(centers_mm=((40.0, 64.0, 70.0),)), origin_xyz=(-50.0, -80.0, -120.0))
    want, pre = detect(vol, det_bundle), preprocess(vol, det_bundle)
    for _ in range(2):
        got = detect(vol, det_bundle, pre=pre)
        assert [c.to_dict() for c in got.candidates] == [c.to_dict() for c in want.candidates]
        assert got.crop_zyx == want.crop_zyx and got.n_windows == want.n_windows
    pre.lung_box_version = 1
    with pytest.raises(ValueError, match="hộp phổi v1"):
        detect(vol, det_bundle, pre=pre)


def test_detect_anisotropic_two_spheres_sorted_and_filtered(det_bundle):
    from caafseg.detect import detect

    sp = (2.5, 0.7, 0.7)
    hu = chest_phantom(shape=(40, 180, 180), spacing_zyx=sp, centers_mm=((50.0, 63.0, 70.0), (50.0, 63.0, 30.1)))
    vol = make_volume(hu, sp)
    res = detect(vol, det_bundle, max_candidates=5)
    got = sorted(tuple(c.zyx) for c in res.candidates)
    assert got == [(20, 90, 43), (20, 90, 100)]
    assert [c.cid for c in res.candidates] == [1, 2]
    assert res.candidates[0].score >= res.candidates[1].score
    truth = {(20, 90, 100): (70.0, 63.0, 50.0), (20, 90, 43): (30.1, 63.0, 50.0)}   # thế giới (x, y, z), origin 0
    for c in res.candidates:                                 # tâm liên tục khớp tâm vật lý trong 0,5 mm
        assert np.linalg.norm(np.asarray(c.world_xyz) - truth[tuple(c.zyx)]) < 0.5
    top1 = detect(vol, det_bundle, max_candidates=1)
    assert [c.zyx for c in top1.candidates] == [res.candidates[0].zyx]
    none = detect(vol, det_bundle, min_score=0.999)
    assert none.candidates == []


def test_detect_prone_flipped_axes_read_through_caafseg_io(tmp_path, det_bundle):
    """Ca nằm sấp (direction −1, −1, 1) ghi ra MHA → `caafseg.io.read_volume` ép về LPS → detect → voxel nguyên trên
    khối chuẩn hóa trùng tâm cầu, tọa độ thế giới không đổi."""
    from caafseg.detect import detect
    from caafseg.io import read_volume

    hu = chest_phantom(centers_mm=((40.0, 50.0, 80.0),))
    lps = sitk.GetImageFromArray(hu)
    lps.SetSpacing((1.0, 1.0, 1.0))
    lps.SetOrigin((-60.0, -70.0, -100.0))
    world = np.asarray(lps.TransformIndexToPhysicalPoint((80, 50, 40)))
    prone = sitk.DICOMOrient(lps, "RAS")                     # lật X, Y — cùng tọa độ thế giới
    assert prone.GetDirection()[0] == -1.0 and prone.GetDirection()[4] == -1.0
    path = tmp_path / "prone.mha"
    sitk.WriteImage(prone, str(path))
    vol = read_volume(path)
    assert vol.meta["original_orientation"] == "RAS"
    res = detect(vol, det_bundle)
    (c,) = res.candidates
    expect = vol.to_sitk_geometry().TransformPhysicalPointToIndex(tuple(world))
    assert c.zyx == [int(expect[2]), int(expect[1]), int(expect[0])]
    assert np.allclose(vol.index_to_world(c.zyx), world, atol=1e-3)
    assert np.allclose(c.world_xyz, world, atol=1e-2)


def test_detect_validates_arguments(det_bundle):
    from caafseg.detect import detect

    vol = make_volume(chest_phantom())
    with pytest.raises(ValueError):
        detect(vol, det_bundle, min_score=1.5)
    with pytest.raises(ValueError):
        detect(vol, det_bundle, max_candidates=0)


# ---------------------------------------------------------------------------
# Z8 — phiên bản hộp phổi theo bundle
# ---------------------------------------------------------------------------
def test_lung_box_version_from_bundle_and_legacy_digests(tmp_path, monkeypatch):
    import caafseg.detect as cd

    d1 = write_detector_bundle(tmp_path / "m1", meta=detector_meta(lung_box_version=1))
    assert cd.load_detector_bundle(d1).lung_box_version == 1
    d0 = write_detector_bundle(tmp_path / "m0", meta=detector_meta(lung_box_version=None))
    with pytest.raises(cd.DetectorError, match="lung_box_version"):
        cd.load_detector_bundle(d0)                          # bundle mới không khai báo → từ chối, không đoán
    # 2 bundle v1.0.0 niêm phong ở CP-15: LUNA16 (dữ liệu v1) và LIDC (dữ liệu v2) — xác minh lại từ scans.csv
    assert cd.LEGACY_LUNG_BOX_VERSION_BY_DIGEST[
        "0a35ff28ffd86a28db172d690d6f1d8a10fe5c1d864312e2eb084a5f62d1beff"] == 1
    assert cd.LEGACY_LUNG_BOX_VERSION_BY_DIGEST[
        "34707106c963765010f75557f2522ab0eb663d38358efe725a757cd223bf7aa3"] == 2
    reg = yaml.safe_load((Path(cd.__file__).resolve().parents[2] / "models" / "registry_detect.yaml")
                         .read_text(encoding="utf-8"))
    # bảng tra cứu chỉ phủ đúng 2 bundle 1.0.0; mọi bundle 2.0.0 (Phase 20.3) tự khai báo lung_box_version
    assert {e["sha256"] for e in reg["bundles"] if e["version"] == "1.0.0"} == set(cd.LEGACY_LUNG_BOX_VERSION_BY_DIGEST)
    store = Path(cd.__file__).resolve().parents[3] / "models"
    for e in reg["bundles"]:
        meta = store / e["id"] / e["version"] / "bundle.yaml"
        if e["version"] != "1.0.0" and meta.is_file():
            assert yaml.safe_load(meta.read_text(encoding="utf-8"))["preprocessing"]["lung_box_version"] == 1, e["id"]
    from caafseg.bundle import bundle_digest

    monkeypatch.setitem(cd.LEGACY_LUNG_BOX_VERSION_BY_DIGEST, bundle_digest(d0), 1)
    assert cd.load_detector_bundle(d0).lung_box_version == 1


def test_detect_uses_bundle_lung_box_version(tmp_path, monkeypatch):
    import caafseg.detect as cd

    seen = []
    real = cd.preprocess_sitk_image

    def spy(img, **kw):
        seen.append(kw["lung_box_version"])
        return real(img, **kw)

    monkeypatch.setattr(cd, "preprocess_sitk_image", spy)
    vol = make_volume(chest_phantom())
    for v in (1, 2):
        b = cd.load_detector_bundle(write_detector_bundle(tmp_path / f"m{v}", meta=detector_meta(lung_box_version=v)))
        res = cd.detect(vol, b)
        assert res.lung_box_version == v and [c.zyx for c in res.candidates] == [[40, 64, 70]]
    assert seen == [1, 2]


# ---------------------------------------------------------------------------
# Hợp đồng bundle + registry_detect.yaml + graceful degradation (Z9)
# ---------------------------------------------------------------------------
def test_bundle_integrity_and_contract_rejections(tmp_path):
    import caafseg.detect as cd

    d = write_detector_bundle(tmp_path / "models")
    with open(d / "model.onnx", "ab") as fh:
        fh.write(b"\0")
    with pytest.raises(cd.DetectorError, match="không toàn vẹn"):
        cd.load_detector_bundle(d)
    d2 = write_detector_bundle(tmp_path / "m2", meta={**detector_meta(), "task": "segment"})
    with pytest.raises(cd.DetectorError, match="task"):
        cd.load_detector_bundle(d2)
    d3 = write_detector_bundle(tmp_path / "m3", meta={**detector_meta(), "preproc_version": 1})
    with pytest.raises(cd.DetectorError, match="preproc_version"):
        cd.load_detector_bundle(d3)
    good = write_detector_bundle(tmp_path / "m4")
    with pytest.raises(cd.DetectorError, match="registry"):
        cd.load_detector_bundle(good, expected_sha256="0" * 64)


def test_self_test_rejects_bad_outputs(tmp_path):
    import caafseg.detect as cd

    b = cd.load_detector_bundle(write_detector_bundle(tmp_path / "models", radius=-1.0))
    with pytest.raises(cd.DetectorError, match="tự kiểm"):
        cd.self_test(b)


def test_registry_graceful_degradation(tmp_path):
    from caafseg.detect import DetectorError, load_detect_registry, production_entry
    from caafseg_api.services.detector import DetectorService

    store = tmp_path / "models"
    store.mkdir()
    assert load_detect_registry(None) == [] and load_detect_registry(store / "khong_co.yaml") == []
    empty = store / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    assert load_detect_registry(empty) == []
    for reg in (None, store / "khong_co.yaml", empty):
        svc = DetectorService(store, reg)
        assert svc.load_default() is None and svc.available is False and svc.label is None and svc.error
    d = write_detector_bundle(store)
    only_cand = write_detect_registry(store / "cand.yaml", [detect_registry_entry(d, "candidate")])
    assert production_entry(load_detect_registry(only_cand)) is None
    assert DetectorService(store, only_cand).load_default() is None
    missing = write_detect_registry(store / "missing.yaml",
                                    [{**detect_registry_entry(d), "uri": "file://khong-co/0.0.1"}])
    assert DetectorService(store, missing).load_default() is None
    two_prod = write_detect_registry(store / "two.yaml", [detect_registry_entry(d),
                                                          {**detect_registry_entry(d), "version": "0.0.2"}])
    with pytest.raises(DetectorError, match="production"):
        load_detect_registry(two_prod)
    svc = DetectorService(store, two_prod)
    assert svc.entries() == [] and svc.load_default() is None
    ok = write_detect_registry(store / "registry_detect.yaml", [detect_registry_entry(d)])
    svc = DetectorService(store)                             # mặc định: MODEL_STORE/registry_detect.yaml
    assert svc.registry_path == ok
    assert svc.load_default() is not None and svc.available and svc.label == f"{DET_ID}@0.0.1"


def test_segment_registry_untouched_by_detect_registry():
    """`registry.yaml` (CP-11) không có mục detect; `registry_detect.yaml` chỉ có mục `task: detect`, ≤ 1 production."""
    from caafseg.bundle import load_registry, validate_registry
    from caafseg.detect import load_detect_registry

    models = Path(__file__).resolve().parents[2] / "models"
    seg = load_registry(models / "registry.yaml")
    assert all(e.get("task", "segment") != "detect" for e in seg)
    assert validate_registry(seg, require_production=True) == []
    det = load_detect_registry(models / "registry_detect.yaml")
    assert det and all(e["task"] == "detect" for e in det)
    assert sum(e["stage"] == "production" for e in det) == 1


# ---------------------------------------------------------------------------
# Z7 — phiên ORT & giải phóng bộ nhớ
# ---------------------------------------------------------------------------
def test_ort_session_options(tmp_path, monkeypatch):
    from caafseg.detect import load_detector_bundle

    monkeypatch.setenv("ORT_NUM_THREADS", "3")
    b = load_detector_bundle(write_detector_bundle(tmp_path / "models"))
    s = b.session
    assert s.options.enable_cpu_mem_arena is False
    assert s.options.intra_op_num_threads == 3 and s.num_threads == 3
    assert s.options.inter_op_num_threads == 1
    assert s.max_batch == 1
    assert b.session is s                                    # dùng lại giữa các lời gọi
    monkeypatch.setenv("DET_MAX_BATCH", "2")
    assert b.max_batch == 2


def test_detect_releases_volume_memory(det_bundle):
    """Khối 1 mm (`vol_hu` int16), khối chuẩn hóa `float32` và mảng trung gian không còn sau khi `detect` trả về; hai
    lượt nối tiếp không làm tăng bộ nhớ NumPy giữ lại (tracemalloc theo dõi cấp phát của NumPy)."""
    from caafseg.detect import detect

    vol = make_volume(chest_phantom(shape=(96, 192, 192), centers_mm=((48.0, 96.0, 96.0),)))
    detect(vol, det_bundle)                                  # khởi động (import, cache module)
    gc.collect()
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        r1 = detect(vol, det_bundle)
        gc.collect()
        cur1, peak1 = tracemalloc.get_traced_memory()
        r2 = detect(vol, det_bundle)
        gc.collect()
        cur2, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    vol_1mm_f32 = 96 * 192 * 192 * 4                         # ~14 MB nếu khối chuẩn hóa còn bị giữ
    assert peak1 - base > vol_1mm_f32 // 2                   # phép đo có nghĩa: lúc chạy có cấp phát cỡ khối
    assert cur1 - base < 1_000_000
    assert cur2 - cur1 < 500_000
    assert [c.zyx for c in r1.candidates] == [c.zyx for c in r2.candidates] == [[48, 96, 96]]
    assert not any(isinstance(v, np.ndarray) and v.size > 1000 for v in vars(r1).values())
