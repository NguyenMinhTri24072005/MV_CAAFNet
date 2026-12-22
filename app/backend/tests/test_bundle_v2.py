"""Bundle `interface_version: 2` (`RGSN-CAAFNet-2.5D`, SPECS §20.3–20.5) trong `caafseg` / `caafseg_api`, 0 torch.

Mô hình ONNX tổng hợp v2 = ngưỡng cường độ trên **lát giữa** (kênh 1), nên mặt nạ đúng biết trước. Nội dung đầu vào được kiểm
bằng mô hình giả ghi lại tensor. Luồng `detect → segment auto_detect` kiểm việc tự tra bán kính từ `last_detect.json`.
"""
from __future__ import annotations

import importlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import API, bundle_meta, make_volume, sphere_volume, upload, write_ct_nifti, write_registry, write_test_bundle
from detect_helpers import DET_ID, RADIUS_MM, chest_phantom, detect_registry_entry, write_detect_registry, write_detector_bundle

from caafseg._ctutils import import_src
from caafseg.bundle import BundleError, bundle_digest, load_bundle
from caafseg.preprocess import Preprocessing25D, make_model_input, make_model_input_25d
from caafseg.segment import SegmentError, SegmentOptions, segment

S = import_src("src.rgsn.sampling_25d")
CLICK = (20, 48, 48)
SPACING = (1.0, 0.7, 0.7)
V2_ID, DET_LABEL = "caafseg-test-v2", f"{DET_ID}@0.0.1"


def threshold_onnx_v2(path: Path, channels: int, k: float = 50.0, t: float = 0.5) -> Path:
    import onnx
    from onnx import TensorProto, helper

    c = lambda name, v: helper.make_tensor(name, TensorProto.FLOAT, [], [float(v)])  # noqa: E731
    nodes = [helper.make_node("Gather", ["x", "mid"], ["ct"], axis=1), helper.make_node("Sub", ["ct", "t"], ["xs"]),
             helper.make_node("Mul", ["xs", "k"], ["z"]), helper.make_node("Sigmoid", ["z"], ["prob"])]
    graph = helper.make_graph(
        nodes, "threshold_v2", [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", channels, 64, 64])],
        [helper.make_tensor_value_info("prob", TensorProto.FLOAT, ["N", 1, 64, 64])],
        initializer=[c("t", t), c("k", k), helper.make_tensor("mid", TensorProto.INT64, [1], [1])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def v2_meta(channels: int = 4, scale: bool = True, prior: bool | None = None, **post) -> dict:
    m = bundle_meta(V2_ID, "2.0.0")
    m["interface"].update(interface_version=2, in_channels=channels)
    m["interface"]["input"] = {"name": "x", "dtype": "float32", "shape": ["N", channels, 64, 64]}
    m["preprocessing"]["preproc_version"] = 2
    m["scale_norm"] = {"enabled": scale, "alpha": 5.0, "l_min_mm": 24.0, "l_max_mm": 96.0, "grid": 64}
    m["prior"] = {"enabled": channels == 4 if prior is None else prior, "floor": 0.1, "floor_z_scale": 2.0,
                  "floor_z_margin_mm": 4.0, "floor_xy_scale": 1.5}
    m["postprocessing"].update({"tracked_propagation": True, "centroid_jump_factor": 0.5, "adaptive_extent": True, **post})
    return m


def write_v2(store: Path, meta: dict | None = None, channels: int = 4) -> Path:
    from src.export_bundle import write_sha256sums

    d = store / V2_ID / "2.0.0"
    d.mkdir(parents=True, exist_ok=True)
    threshold_onnx_v2(d / "model.onnx", channels)
    (d / "bundle.yaml").write_text(yaml.safe_dump(meta or v2_meta(channels), sort_keys=False, allow_unicode=True), "utf-8")
    write_sha256sums(d)
    return d


@pytest.fixture
def v2(tmp_path):
    pytest.importorskip("onnx")
    return load_bundle(write_v2(tmp_path / "v2"))


def recorder(p_value=None):
    """Mô hình giả: ngưỡng trên lát giữa (hoặc hằng `p_value`), ghi lại mọi tensor đầu vào."""
    seen: list[np.ndarray] = []

    def predict(x):
        seen.append(x.copy())
        p = (x[:, 1] > 0.5).astype(np.float32) if p_value is None else np.full((len(x), 64, 64), p_value, np.float32)
        return p[:, None], None

    return predict, seen


def dice(a, b) -> float:
    a, b = np.asarray(a) > 0, np.asarray(b) > 0
    return 2 * (a & b).sum() / (a.sum() + b.sum())


# ---------------------------------------------------------------------------
# Hợp đồng bundle
# ---------------------------------------------------------------------------
def test_v2_bundle_loads_next_to_v1(tmp_path, v2, bundle):
    assert v2.interface_version == 2 and v2.in_channels == 4 and isinstance(v2.prep, Preprocessing25D)
    assert v2.prep.scale_norm and v2.prep.prior
    assert bundle.interface_version == 1 and bundle.in_channels == 1 and not isinstance(bundle.prep, Preprocessing25D)
    three = load_bundle(write_v2(tmp_path / "ch3", channels=3))
    assert three.in_channels == 3 and not three.prep.prior
    with pytest.raises(ValueError, match=r"\[N, 4, H, W\]"):
        v2.model.predict(np.zeros((1, 1, 64, 64), np.float32))
    with pytest.raises(ValueError, match=r"\[N, 1, H, W\]"):
        bundle.model.predict(np.zeros((1, 4, 64, 64), np.float32))


@pytest.mark.parametrize("path, value", [
    (("scale_norm", "alpha"), 6.0), (("scale_norm", "l_max_mm"), 128.0), (("prior", "floor"), 0.2), (("prior", "enabled"), None),
    (("preprocessing", "preproc_version"), 1), (("preprocessing", "hu_window"), [-1200, 600]),
    (("interface", "in_channels"), 5), (("interface", "in_channels"), 3), (("interface", "interface_version"), 3),
    (("interface", "input"), {"shape": ["N", 1, 64, 64]})])
def test_v2_bundle_with_unsupported_declaration_is_rejected(tmp_path, path, value):
    """Hằng số hình học khác `sampling_25d` phải bị từ chối, không âm thầm cắt sai."""
    pytest.importorskip("onnx")
    m = v2_meta()
    m[path[0]][path[1]] = value
    with pytest.raises(BundleError):
        load_bundle(write_v2(tmp_path, m))


def test_v1_bundle_cannot_claim_preproc_v2(tmp_path):
    m = bundle_meta()
    m["preprocessing"]["preproc_version"] = 2
    with pytest.raises(BundleError):
        load_bundle(write_test_bundle(tmp_path, meta=m))


# ---------------------------------------------------------------------------
# Đầu vào mạng
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("radius", [None, 6.0, 15.0])
def test_model_input_matches_training_sampler(radius, monkeypatch):
    """`segment()` gửi đúng tensor của `sampling_25d`: 3 lát, hộp L(r̂), kênh Gauss theo Δz (mm) tính từ lát click."""
    hu, _ = sphere_volume(shape=(24, 130, 140), centers=((12, 60, 70),), spacing_zyx=(1.25, 0.8, 0.6))
    vol = make_volume(hu, (1.25, 0.8, 0.6))
    predict, seen = recorder()
    seg_mod, order = importlib.import_module("caafseg.segment"), []      # lát click được dự đoán trước các lát khác
    monkeypatch.setattr(seg_mod, "make_model_input_25d",
                        lambda hu_, zs, *a: (order.extend(zs), make_model_input_25d(hu_, zs, *a))[1])
    prep = Preprocessing25D(in_channels=4, scale_norm=True, prior=True)
    res = segment(vol, (12, 60, 70), (predict, prep, 0.5), SegmentOptions(radius_mm=radius, z_range=(9, 15), recenter_iters=0))
    x = np.concatenate(seen)[np.argsort(order)]
    box = S.make_box(60, 70, (0.8, 0.6), radius)
    assert res.zs == sorted(order) == list(range(9, 16)) and x.shape == (7, 4, 64, 64) and x.dtype == np.float32
    for i, z in enumerate(res.zs):
        assert np.array_equal(x[i, :3], S.sample_slices(hu, z, box))
        assert np.array_equal(x[i, 3], S.gaussian_prior(box, radius, (z - 12) * 1.25))
    if radius is None:
        assert not x[:, 3].any()                                # P = 0, khung 64×64 px gốc
        v1 = make_model_input(hu, res.zs, 60, 70, prep)
        assert np.array_equal(x[:, 1], v1[:, 0])                # lát giữa trùng từng bit đường v1
        assert res.info["input_25d"]["side_mm"] is None
    else:
        assert x[3, 3].max() > 0.9 and res.info["input_25d"]["side_mm"] == S.crop_side_mm(radius)


def test_scale_norm_and_prior_switches():
    hu, _ = sphere_volume()
    fixed, _ = make_model_input_25d(hu, [20], 48, 48, SPACING, 20, 6.0, Preprocessing25D(in_channels=4))
    none, box = make_model_input_25d(hu, [20], 48, 48, SPACING, 20, None, Preprocessing25D(in_channels=4, scale_norm=True, prior=True))
    assert np.array_equal(fixed, none) and box.fixed and not fixed[:, 3].any()
    a2, _ = make_model_input_25d(hu, [20], 48, 48, SPACING, 20, 6.0, Preprocessing25D(in_channels=3, scale_norm=True))
    a3, _ = make_model_input_25d(hu, [20], 48, 48, SPACING, 20, 6.0, Preprocessing25D(in_channels=4, scale_norm=True, prior=True))
    assert a2.shape[1] == 3 and np.array_equal(a2, a3[:, :3]) and a3[:, 3].any()


# ---------------------------------------------------------------------------
# segment() đầu-cuối
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("radius", [None, 6.0])
def test_segment_v1_and_v2_recover_sphere(radius, bundle, v2):
    hu, gt = sphere_volume()
    vol = make_volume(hu)
    a = segment(vol, CLICK, bundle, SegmentOptions(radius_mm=radius))
    b = segment(vol, CLICK, v2, SegmentOptions(radius_mm=radius))
    assert dice(a.mask, gt) == 1.0 and dice(b.mask, gt) > (0.95 if radius else 0.9999)
    assert b.model == f"{V2_ID}@2.0.0" and "input_25d" not in a.info
    assert b.info["input_25d"] == {"in_channels": 4, "radius_mm": radius, "side_mm": 30.0 if radius else None,
                                   "prior": radius is not None}
    assert "touches_patch_border" not in b.flags and np.isfinite(b.measurements["mean_prob"])


@pytest.mark.parametrize("radius, spacing", [(3.0, (1.0, 0.7, 0.7)), (8.0, (1.25, 0.9, 0.55)), (18.0, (2.0, 0.6, 0.6))])
def test_native_window_equals_full_slice_paste(radius, spacing):
    """Dán vào cửa sổ quanh điểm click rồi ghép khối cho đúng kết quả của `paste_prob` lên cả lát."""
    rng = np.random.default_rng(0)
    hu = rng.integers(-1000, 400, (5, 220, 230)).astype(np.int16)
    fixed = rng.random((64, 64)).astype(np.float32)
    predict = lambda x: (np.repeat(fixed[None, None], len(x), 0), None)  # noqa: E731
    res = segment(make_volume(hu, spacing), (2, 100, 121), (predict, Preprocessing25D(in_channels=3, scale_norm=True), 0.55),
                  SegmentOptions(radius_mm=radius, z_range=(2, 2), recenter_iters=0, keep_largest_near_click=False))
    ref = S.paste_prob(fixed, S.make_box(100, 121, spacing[1:], radius), hu.shape[1:])
    assert np.array_equal(res.mask[2] > 0, ref >= 0.55) and res.mask.sum() == (ref >= 0.55).sum() > 0


def test_box_larger_than_v1_patch_and_image_border(v2):
    """Nốt 40 mm vượt khung 64 px của v1; hộp L(r̂) phủ trọn. Click sát mép ảnh vẫn chạy."""
    hu, gt = sphere_volume(shape=(60, 160, 160), centers=((30, 80, 80),), radii_mm=(24.0,))
    vol = make_volume(hu)
    opts = SegmentOptions(radius_mm=20.0, max_half_extent_mm=30.0)
    big = segment(vol, (30, 80, 80), v2, opts)
    assert big.prob_patches.shape[-1] > 64 and dice(big.mask, gt) > 0.97
    small = segment(vol, (30, 80, 80), v2, replace(opts, radius_mm=None, tracked_propagation=False))
    assert "touches_patch_border" in small.flags and "touches_patch_border" not in big.flags
    hu, gt = sphere_volume(centers=((20, 4, 90),))
    assert dice(segment(make_volume(hu), (20, 4, 90), v2, SegmentOptions(radius_mm=6.0)).mask, gt) > 0.93


def test_border_flag_uses_box_edge_not_window_edge():
    """Hộp L = 24 mm nhỏ hơn cửa sổ pixel gốc; mặt nạ đầy hộp phải bật cờ chạm mép."""
    hu, _ = sphere_volume()
    predict, _ = recorder(0.9)
    res = segment(make_volume(hu, (1.0, 0.9, 0.6)), CLICK, (predict, Preprocessing25D(in_channels=3, scale_norm=True), 0.5),
                  SegmentOptions(radius_mm=3.0, z_range=(20, 20)))
    assert "touches_patch_border" in res.flags
    ys, xs = np.nonzero(res.mask[20])
    assert (np.ptp(ys) + 1, np.ptp(xs) + 1) == (27, 41)          # 2·⌊12/0,9⌋ + 1 và 2·⌊12/0,6⌋ + 1


def test_empty_prediction_raises(v2):
    with pytest.raises(SegmentError, match="không thấy nốt"):
        segment(make_volume(np.full((20, 96, 96), -800)), (10, 48, 48), v2, SegmentOptions(radius_mm=5.0))


def test_jump_factor_option_overrides_bundle(tmp_path):
    pytest.importorskip("onnx")
    b = load_bundle(write_v2(tmp_path, v2_meta(centroid_jump_factor=0.75)))
    vol = make_volume(sphere_volume()[0])
    got = [segment(vol, CLICK, b, SegmentOptions(radius_mm=6.0, centroid_jump_factor=o)).info["propagation"]["centroid_jump_factor"]
           for o in (None, 0.25)]
    assert got == [0.75, 0.25]
    with pytest.raises(SegmentError, match="centroid_jump_factor"):
        segment(vol, CLICK, b, SegmentOptions(radius_mm=6.0, centroid_jump_factor=0.0))


# ---------------------------------------------------------------------------
# e2e_eval: bán kính Detector tới bước phân đoạn
# ---------------------------------------------------------------------------
def test_e2e_scoring_passes_detector_radius_and_keeps_old_signature():
    from caafseg.eval.e2e_eval import accepts_radius, score_case_tier2

    case = {"case_id": "c", "patient_id": "p", "nodule_id": "n", "diameter_mm": 10.0}
    cands = np.array([[0.9, 100.0, 100.0, 3.0], [0.8, 1.0, 0.0, 5.5]])
    cands = np.stack([[c[1], c[2], 0.0, c[3], c[0]] for c in cands])
    calls = []
    m = {"dice": 0.8}

    def new(click, radius_mm=None):
        calls.append((click, radius_mm))
        return dict(m), 0.1

    def old(click):
        calls.append((click, "cũ"))
        return dict(m), 0.1

    assert accepts_radius(new) and not accepts_radius(old) and accepts_radius(lambda c, **kw: None)
    for fn, want in ((new, 5.5), (old, "cũ")):
        calls.clear()
        score_case_tier2(case, cands, [(1, 2, 3), (4, 5, 6)], [0.0, 0.0, 0.0, 5.0], ["assisted_top3"], fn, 0.0, 1.0)
        assert calls == [((4, 5, 6), want)]


# ---------------------------------------------------------------------------
# API: detect → last_detect.json → segment auto_detect
# ---------------------------------------------------------------------------
@pytest.fixture
def v2_client(tmp_path, api_factory):
    pytest.importorskip("onnx")
    store = tmp_path / "models"
    d = write_v2(store)
    write_registry(store, [{"id": V2_ID, "version": "2.0.0", "uri": f"file://{V2_ID}/2.0.0", "sha256": bundle_digest(d),
                            "stage": "production"}])
    write_detect_registry(store / "registry_detect.yaml", [detect_registry_entry(write_detector_bundle(store))])
    return api_factory(model_store=store)


@pytest.fixture
def phantom(tmp_path):
    hu = chest_phantom(centers_mm=((40, 64, 70),))
    return write_ct_nifti(tmp_path / "p.nii.gz", hu, spacing_zyx=(1.0, 1.0, 1.0), origin=(-60.0, -70.0, -80.0))


@pytest.fixture
def seen_opts(monkeypatch):
    """Ghi lại `SegmentOptions` mà router truyền cho `segment`."""
    import caafseg_api.routers.segmentations as R

    seen, real = [], R.segment

    def spy(vol, click, model, opts=None, **kw):
        seen.append(opts)
        return real(vol, click, model, opts, **kw)

    monkeypatch.setattr(R, "segment", spy)
    return seen


def test_auto_detect_segment_gets_radius(v2_client, phantom, seen_opts):
    assert v2_client.get("/readyz").status_code == 200           # self-test dùng đúng 4 kênh
    st = upload(v2_client, phantom)["study_id"]
    det = v2_client.post(f"{API}/studies/{st}/detect").json()
    (cand,) = det["candidates"]
    z, y, x = cand["zyx"]
    store = v2_client.app.state.store
    saved = json.loads((store.get(st).dir / "last_detect.json").read_text(encoding="utf-8"))
    assert saved["detector_model"] == DET_LABEL and set(saved["candidates"][0]) == {"z", "y", "x", "radius_mm"}
    r_hat = saved["candidates"][0]["radius_mm"]
    assert r_hat == pytest.approx(RADIUS_MM, abs=1.5) and abs(cand["diameter_mm"] - 2 * r_hat) < 0.06
    url = f"{API}/studies/{st}/segmentations"

    def seg(dz=0, dy=0, dx=0, expect=201, **body):
        r = v2_client.post(url, json={"click": {"z": z + dz, "y": y + dy, "x": x + dx}, **body})
        assert r.status_code == expect, r.text
        return r.json(), seen_opts[-1].radius_mm

    js, r = seg(seed_source="auto_detect", detector_model=DET_LABEL)
    assert r == r_hat and js["measurements"]["volume_mm3"] == pytest.approx(4 / 3 * np.pi * RADIUS_MM ** 3, rel=0.2)
    assert seg(seed_source="auto_detect")[1] == r_hat
    assert seg(dy=1, dx=1, seed_source="auto_detect")[1] == r_hat                        # lệch 1,41 voxel
    assert seg(dy=2, dx=1, seed_source="auto_detect")[1] is None                         # lệch 2,24 voxel
    assert seg()[1] is None                                                              # click tay
    assert seg(seed_source="auto_detect", detector_model="caafdet-khac@1.0.0")[1] is None
    assert v2_client.post(f"{API}/studies/{st}/detect", json={"min_score": 0.9999}).json()["candidates"] == []
    assert seg(seed_source="auto_detect")[1] is None                                     # lượt quét mới ghi đè danh sách


def test_auto_detect_without_previous_scan_still_segments(v2_client, phantom, seen_opts):
    st = upload(v2_client, phantom)["study_id"]
    body = {"click": {"z": 40, "y": 64, "x": 70}, "seed_source": "auto_detect"}
    assert v2_client.post(f"{API}/studies/{st}/segmentations", json=body).status_code == 201
    d = v2_client.app.state.store.get(st).dir / "last_detect.json"
    for text in ("", "{hong"):
        d.write_text(text, encoding="utf-8")
        assert v2_client.post(f"{API}/studies/{st}/segmentations", json=body).status_code == 201
    d.write_text(json.dumps({"detector_model": DET_LABEL, "candidates": [{"z": 40, "y": 64, "x": 70, "radius_mm": -1.0}]}), "utf-8")
    assert v2_client.post(f"{API}/studies/{st}/segmentations", json=body).status_code == 201
    assert [o.radius_mm for o in seen_opts] == [None] * 4


def test_last_detect_is_removed_with_study_and_not_exported(v2_client, phantom):
    import io
    import zipfile

    st = upload(v2_client, phantom)["study_id"]
    v2_client.post(f"{API}/studies/{st}/detect")
    d = v2_client.app.state.store.get(st).dir
    with zipfile.ZipFile(io.BytesIO(v2_client.get(f"{API}/studies/{st}/export-package").content)) as zf:
        assert not [n for n in zf.namelist() if "last_detect" in n]
    assert (d / "last_detect.json").is_file() and not list(d.glob("*.part"))
    assert v2_client.delete(f"{API}/studies/{st}").status_code == 204 and not d.exists()
