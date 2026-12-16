"""Phase 15.2–15.3 — mô hình SCPM-Net, gán nhãn Top-K + OHEM, `L_SIoU++` 3 miền, dataset 3D (SPECS Phụ lục C).

Phần NumPy chạy Local; các bài cần `torch` (shape mô hình, `L_SIoU++` dưới fp32/autocast, overfit khối cầu tổng hợp)
bị skip khi thiếu torch và phải chạy trên Colab L4 (`notebooks/14_colab_train_detect.ipynb`).
"""
from __future__ import annotations

import copy
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detect import losses as L  # noqa: E402
from src.detect import sphere as S  # noqa: E402
from src.detect.coords_3d import grid_centers  # noqa: E402
from src.detect.dataset_3d import DetectionDataset, apply_augment  # noqa: E402
from src.detect.det_config import load_det_config, make_det_run_name, validate_det_config  # noqa: E402
from src.detect.train_det import lr_at  # noqa: E402

CFG_DIR = ROOT / "configs" / "detect"
BASELINE = CFG_DIR / "scpm_baseline.yaml"
MODEL_CONFIGS = sorted(p for p in CFG_DIR.glob("*.yaml") if "model" in (p.read_text(encoding="utf-8")))

# 5 ca biên hình học của L_SIoU++ (Phụ lục C) — (tâm A, r_A, tâm B, r_B, giá trị giải tích)
V5 = 4 / 3 * math.pi * 125
LENS = 625 * math.pi / 12                         # thể tích thấu kính 2 cầu r = 5 cách 5
EDGE_CASES = {
    "trung_tam": ([0, 0, 0], 5.0, [0, 0, 0], 3.0, 1 - 27 / 125),                          # d = 0 (đồng tâm)
    "long_trong": ([0, 0, 0], 6.0, [1, 0, 0], 2.0, 1 + 1 / 9 - 8 / 216),                  # d < |ra − rb|
    "tiep_xuc_trong": ([0, 0, 0], 6.0, [4, 0, 0], 2.0, 1 + 4 / 12 - 8 / 216),             # d = |ra − rb|
    "cat_nhau": ([0, 0, 0], 5.0, [5, 0, 0], 5.0, 1 + 1 / 3 - LENS / (2 * V5 - LENS) + 1 / 3),
    "roi_nhau": ([0, 0, 0], 5.0, [20, 0, 0], 5.0, 2 / 3),                                  # d > ra + rb → RDR
}


def small_cfg(**model):
    cfg = load_det_config(BASELINE)
    cfg["model"].update({"channels": [8, 16, 16, 32], "blocks_per_stage": 1, **model})
    cfg["data"]["patch_size"] = 32
    return validate_det_config(cfg)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def test_baseline_config_values():
    cfg = load_det_config(BASELINE)
    assert cfg["labels"]["top_k"] == 7 and cfg["labels"]["ohem_ratio"] == 100
    assert cfg["loss"]["lambda_siou"] == 0.0 and cfg["loss"]["siou_clamp"] == 1e-5
    assert cfg["model"]["cls_bias_init"] == -2.19 and cfg["model"]["r_min_mm"] == 1.0
    assert cfg["train"]["batch_size"] * cfg["train"]["grad_accum"] == 24
    assert cfg["data"]["patch_size"] == 96
    assert cfg["data"]["norm_mode"] == "zscore" and list(cfg["data"]["hu_window"]) == [-1000, 400]   # Z3 (v3.12)


@pytest.mark.parametrize("key,value", [("model.channels", "[16,32,64]"), ("model.norm", "layernorm"),
                                        ("loss.cls_loss_mode", "bce"), ("data.patch_size", "90"),
                                        ("model.r_min_mm", "0"), ("model.gn_groups", "5"),
                                        ("data.norm_mode", "minmax"), ("data.hu_window", "[400,-1000]")])
def test_invalid_config_rejected(key, value):
    with pytest.raises((ValueError, KeyError)):
        load_det_config(BASELINE, [f"{key}={value}"])


def test_unknown_set_key_rejected():
    with pytest.raises(KeyError):
        load_det_config(BASELINE, ["model.not_a_key=1"])


def test_run_name_deterministic():
    base = load_det_config(BASELINE)
    cfg = copy.deepcopy(base)
    assert make_det_run_name(BASELINE, base, cfg, []) == "scpm_baseline_s42"
    cfg["train"]["epochs"], cfg["train"]["amp"] = 2, False
    n1 = make_det_run_name(BASELINE, base, cfg, ["loss.lambda_siou=2.0"])
    assert n1 == make_det_run_name(BASELINE, base, copy.deepcopy(cfg), ["loss.lambda_siou=2.0"])
    assert n1.startswith("scpm_baseline_s42__ep2-noamp-set-")
    with pytest.raises(ValueError):
        make_det_run_name(BASELINE, base, cfg, [], run_name="bad name/")


def test_paper_step_lr_schedule():
    tr = load_det_config(BASELINE)["train"]
    assert lr_at(tr, 0) == lr_at(tr, 19) == pytest.approx(1e-4)
    assert lr_at(tr, 20) == lr_at(tr, 79) == pytest.approx(1e-2)
    assert lr_at(tr, 80) == lr_at(tr, 149) == pytest.approx(1e-3)
    assert lr_at(tr, 150) == pytest.approx(1e-4)
    cos = dict(tr, scheduler="cosine")
    vals = [lr_at(cos, e) for e in range(tr["warmup_epochs"], tr["epochs"])]
    assert vals[0] == pytest.approx(1e-2) and all(a >= b for a, b in zip(vals, vals[1:]))


# ---------------------------------------------------------------------------
# Top-K Center-Points Matching + vùng bỏ qua + OHEM (Z6)
# ---------------------------------------------------------------------------
def test_topk_assigns_exactly_7_nearest_points():
    nod = np.array([[40.3, 50.1, 47.9, 6.0]])
    t = L.assign_targets((24, 24, 24), 4, nod)
    pos = t["label"] == 1
    assert pos.sum() == 7
    pts = grid_centers((24, 24, 24), 4).reshape(-1, 3)
    d = np.sqrt(((pts - nod[0, :3]) ** 2).sum(1))
    assert set(np.flatnonzero(pos.ravel())) == set(np.argsort(d, kind="stable")[:7])
    centers = (np.argwhere(pos) + 0.5 + t["offset"][:, pos].T) * 4
    assert np.abs(centers - nod[0, :3]).max() < 1e-5          # tâm tái tạo từ offset
    assert np.all(t["radius"][0][pos] == 6.0)
    assert np.allclose(t["center"][:, pos].T, nod[0, :3], atol=1e-5)


def test_ignore_zone_adapts_to_radius_and_excluded():
    small = L.assign_targets((24, 24, 24), 4, [[48, 48, 48, 2.0]])
    big = L.assign_targets((24, 24, 24), 4, [[48, 48, 48, 12.5]])
    assert (small["label"] == 1).sum() == (big["label"] == 1).sum() == 7
    assert (big["label"] == -1).sum() > (small["label"] == -1).sum() > 0
    pts = grid_centers((24, 24, 24), 4).reshape(-1, 3)
    d = np.sqrt(((pts - 48.0) ** 2).sum(1))
    lab = big["label"].ravel()
    assert np.all(lab[(d <= 12.5) & (lab != 1)] == -1) and np.all(lab[d > 12.5] != -1)
    # vùng annotations_excluded: bỏ qua trong max(r_ex, 1,5·R), không bao giờ ghi đè điểm dương
    ex = L.assign_targets((24, 24, 24), 4, [[48, 48, 48, 4.0]], ignored=[[20, 20, 20, 1.0], [48, 48, 48, 30.0]])
    de = np.sqrt(((pts - 20.0) ** 2).sum(1))
    assert np.all(ex["label"].ravel()[de <= 6.0] == -1)
    assert (ex["label"] == 1).sum() == 7


def test_two_close_nodules_each_get_own_points():
    t = L.assign_targets((24, 24, 24), 4, [[40, 40, 40, 5.0], [52, 40, 40, 5.0]])
    assert (t["nodule_id"] == 0).sum() == 7 and (t["nodule_id"] == 1).sum() == 7


@pytest.mark.parametrize("n_pos,expect", [(0, 100), (3, 300), (50, 4000)])
def test_ohem_keeps_exactly_N_hardest(n_pos, expect):
    rng = np.random.default_rng(1)
    label = np.zeros(4000, np.int8)
    label[:n_pos] = 1
    label[n_pos:n_pos + 50] = -1
    loss = rng.random(4000)
    keep = L.ohem_select_np(label, loss, 100)
    n_cand = int((label == 0).sum())
    assert keep.sum() == min(n_cand, expect) == L.ohem_count(n_cand, n_pos, 100)
    assert not keep[label != 0].any()
    neg = np.flatnonzero(label == 0)
    if keep.sum() < n_cand:
        assert loss[keep].min() >= loss[neg[~keep[neg]]].max()


# ---------------------------------------------------------------------------
# L_SIoU++ tham chiếu NumPy (Z1)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", list(EDGE_CASES))
def test_siou_pp_numpy_analytic(case):
    ca, ra, cb, rb, want = EDGE_CASES[case]
    got = float(S.siou_pp_loss(ca, ra, cb, rb))
    if case == "tiep_xuc_trong":       # d = |ra − rb| rơi đúng biên: η = arccos(1 − δ)/π ≈ 1,4e-3 khi d lệch eps
        assert got == pytest.approx(want, abs=2e-3)
    else:
        assert got == pytest.approx(want, rel=1e-6, abs=2e-6)
    assert np.isfinite(got)


def test_siou_symmetric_and_bounded():
    rng = np.random.default_rng(3)
    a, b = rng.uniform(-10, 10, (500, 3)), rng.uniform(-10, 10, (500, 3))
    ra, rb = rng.uniform(1, 8, 500), rng.uniform(1, 8, 500)
    s1, s2 = S.siou(a, ra, b, rb), S.siou(b, rb, a, ra)
    assert np.allclose(s1, s2) and np.all((s1 >= 0) & (s1 <= 1 + 1e-12))
    assert np.allclose(S.siou(a, ra, a, ra), 1.0, atol=1e-6)
    # thể tích giao liên tục qua biên lồng nhau / cắt nhau
    for d in (2.999999, 3.000001):
        assert S.intersection_volume(5.0, 2.0, d) == pytest.approx(S.sphere_volume(2.0), rel=1e-4)


# ---------------------------------------------------------------------------
# Dataset 3D (NumPy)
# ---------------------------------------------------------------------------
def _save_toy_npz(path, vol_hu):
    """`.npz` preproc_version 2 tối thiểu: `vol_hu` int16 + `hu_mean`/`hu_std` + hình học đơn vị."""
    from src.detect.coords_3d import PREPROC_VERSION, hu_stats

    m, s = hu_stats(vol_hu)
    shape = np.array(vol_hu.shape)
    np.savez_compressed(path, vol_hu=vol_hu.astype(np.int16), hu_mean=m, hu_std=s, orig_shape_zyx=shape,
                        orig_spacing_zyx=np.ones(3), resampled_shape_zyx=shape,
                        crop_zyx=np.array([0, shape[0], 0, shape[1], 0, shape[2]]), origin_xyz=np.zeros(3),
                        direction=np.eye(3).ravel(), spacing_1mm=np.array(1.0), preproc_version=np.int16(PREPROC_VERSION))


@pytest.fixture()
def toy_data(tmp_path):
    rng = np.random.default_rng(0)
    shape = (70, 90, 100)
    vol = rng.integers(-900, -840, shape).astype(np.int16)          # nhu mô phổi (HU)
    zz, yy, xx = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    nods = [(30.4, 40.2, 50.7, 5.0), (50.0, 60.0, 30.0, 4.0)]
    for z, y, x, r in nods:
        vol[((zz - z) ** 2 + (yy - y) ** 2 + (xx - x) ** 2) <= r ** 2] = 40
    _save_toy_npz(tmp_path / "s1.npz", vol)
    _save_toy_npz(tmp_path / "s2.npz", np.full((40, 50, 60), -1000, np.int16))
    tg = pd.DataFrame([{"scan_id": "s1", "patient_id": "p1", "z": z, "y": y, "x": x, "r_mm": r} for z, y, x, r in nods])
    tg.to_csv(tmp_path / "targets.csv", index=False)
    pd.DataFrame([{"scan_id": "s1", "patient_id": "p1", "z": 10, "y": 10, "x": 10, "r_mm": 3.0}]).to_csv(
        tmp_path / "ignored.csv", index=False)
    return tmp_path, nods


def test_dataset_positive_patch_contains_whole_nodule(toy_data):
    data_dir, nods = toy_data
    cfg = small_cfg()
    ds = DetectionDataset(data_dir, ["s1", "s2"], cfg, pos_fraction=1.0)
    for epoch in range(3):
        ds.set_epoch(epoch)
        it = ds[0]
        assert it["image"].shape == (1, 32, 32, 32) and it["image"].dtype == np.float32
        assert it["n_nodules"] >= 1
        for z, y, x, r in it["nodules"][: int(it["n_nodules"])]:
            assert all(r - 0.5 <= c <= 31 - r + 0.5 for c in (z, y, x)), (z, y, x, r)
        assert (it["label_s4"] == 1).sum() == 7 * int(it["n_nodules"])
    neg = ds[1]
    assert neg["n_nodules"] == 0 and not (neg["label_s4"] == 1).any()
    # tất định theo (seed, epoch, index)
    ds.set_epoch(5)
    a, b = ds[0], ds[0]
    assert np.array_equal(a["start"], b["start"]) and np.array_equal(a["image"], b["image"])


def test_dataset_coord_maps_and_two_levels(toy_data):
    data_dir, _ = toy_data
    cfg = small_cfg(coord_maps=True, two_level_head=True)
    it = DetectionDataset(data_dir, ["s1"], cfg, pos_fraction=1.0)[0]
    assert it["image"].shape == (4, 32, 32, 32)
    assert it["label_s4"].shape == (8, 8, 8) and it["label_s2"].shape == (16, 16, 16)
    assert it["offset_s2"].shape == (3, 16, 16, 16) and it["radius_s2"].shape == (1, 16, 16, 16)


@pytest.mark.parametrize("flips,k", list(itertools.product([(False, False, False), (True, False, True),
                                                             (True, True, True)], range(4))))
def test_augment_moves_centers_with_image(flips, k):
    P = 16
    x = np.zeros((1, P, P, P), np.float32)
    c = np.array([[3.0, 5.0, 11.0, 2.0]])
    x[0, 3, 5, 11] = 1.0
    out, (c2,) = apply_augment(x, [c], flips, k, P)
    assert out[0][tuple(c2[0, :3].astype(int))] == 1.0 and c2[0, 3] == 2.0


# ---------------------------------------------------------------------------
# torch (Colab L4) — skip Local
# ---------------------------------------------------------------------------
COMBOS = [dict(), dict(two_level_head=True), dict(coord_maps=True), dict(se_3d=True), dict(dilated_fusion=True),
          dict(norm="batchnorm"), dict(norm="instancenorm", act="relu", upsample="trilinear"),
          dict(two_level_head=True, coord_maps=True, se_3d=True, dilated_fusion=True)]


@pytest.mark.parametrize("cfg_path", MODEL_CONFIGS, ids=lambda p: p.stem)
@pytest.mark.parametrize("combo", COMBOS, ids=lambda c: "-".join(f"{k}={v}" for k, v in c.items()) or "yaml")
def test_model_output_shapes(cfg_path, combo):
    torch = pytest.importorskip("torch")
    from src.detect.det_config import in_channels, level_strides
    from src.detect.model import DetExportWrapper, build_model, output_names

    cfg = load_det_config(cfg_path)
    cfg["model"].update({"channels": [8, 16, 16, 32], **combo})
    cfg["data"]["patch_size"] = 32
    validate_det_config(cfg)
    model = build_model(cfg).eval()
    x = torch.rand(2, in_channels(cfg), 32, 32, 32)
    with torch.no_grad():
        out = model(x)
    assert [lv["stride"] for lv in out["levels"]] == level_strides(cfg)
    for lv in out["levels"]:
        G = 32 // lv["stride"]
        assert lv["prob"].shape == lv["logits"].shape == lv["radius"].shape == (2, 1, G, G, G)
        assert lv["offset"].shape == (2, 3, G, G, G)
        assert torch.all(lv["radius"] >= cfg["model"]["r_min_mm"])          # Z1: bán kính dương chặt
    flat = DetExportWrapper(model)(x)
    assert len(flat) == len(output_names(cfg)) == 3 * len(level_strides(cfg))
    with pytest.raises(ValueError):
        model(torch.rand(1, in_channels(cfg) + 1, 32, 32, 32))


def test_full_size_baseline_and_prior():
    torch = pytest.importorskip("torch")
    from src.detect.model import build_model, count_parameters, prior_prob

    cfg = load_det_config(BASELINE)
    model = build_model(cfg).eval()
    with torch.no_grad():
        out = model(torch.rand(1, 1, 96, 96, 96))
    lv = out["levels"][0]
    assert lv["prob"].shape == (1, 1, 24, 24, 24)
    assert abs(float(lv["prob"].mean()) - prior_prob(-2.19)) < 0.02       # bias -2,19 → p ≈ 0,1
    assert 0.5e6 < count_parameters(model) < 5e6


def _torch_case(torch, case, dtype=None, device="cpu"):
    ca, ra, cb, rb, _ = EDGE_CASES[case]
    t = lambda v: torch.tensor(v, dtype=dtype or torch.float32, device=device)  # noqa: E731
    a = t([ca]).requires_grad_(True)
    r = t([ra]).requires_grad_(True)
    return a, r, t([cb]), t([rb])


@pytest.mark.parametrize("case", list(EDGE_CASES))
def test_siou_pp_torch_matches_numpy_and_grad_finite_fp32(case):
    torch = pytest.importorskip("torch")
    a, r, b, rb = _torch_case(torch, case)
    loss = L.siou_pp_loss(a, r, b, rb)
    assert loss.dtype == torch.float32
    ca, ra, cb, rbb, _ = EDGE_CASES[case]
    # tiếp xúc trong: fp32 làm tròn d về đúng |ra − rb| (miền lồng, η = 0) còn fp64 ở miền cắt (η ≈ 1,4e-3)
    tol = 2e-3 if case == "tiep_xuc_trong" else 1e-5
    assert float(loss.detach()) == pytest.approx(float(S.siou_pp_loss(ca, ra, cb, rbb)), abs=tol)
    loss.sum().backward()
    grads = torch.cat([a.grad.ravel(), r.grad.ravel()])
    assert torch.isfinite(grads).all()
    assert grads.abs().sum() > 0, "đạo hàm phải khác 0"


@pytest.mark.parametrize("case", list(EDGE_CASES))
def test_siou_pp_grad_finite_under_autocast_fp16(case):
    torch = pytest.importorskip("torch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    a, r, b, rb = _torch_case(torch, case, dtype=torch.float16, device=device)
    try:
        ctx = torch.autocast(device_type=device, dtype=torch.float16)
    except RuntimeError:                                         # pragma: no cover — CPU cũ không có fp16 autocast
        ctx = torch.autocast(device_type=device, dtype=torch.bfloat16)
    with ctx:
        loss = L.siou_pp_loss(a, r, b, rb)
    assert loss.dtype == torch.float32                          # luôn fp32 bên trong
    loss.sum().backward()
    grads = torch.cat([a.grad.float().ravel(), r.grad.float().ravel()])
    assert torch.isfinite(loss).all() and torch.isfinite(grads).all()
    assert grads.abs().sum() > 0


def test_siou_pp_random_batch_no_nan():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    a = (torch.rand(4096, 3, generator=g) * 20).requires_grad_(True)
    r = (torch.rand(4096, generator=g) * 10 + 1).requires_grad_(True)
    b = a.detach().clone()
    b[::3] += torch.rand(b[::3].shape, generator=g) * 25        # đủ 3 miền + trùng tâm
    rb = torch.rand(4096, generator=g) * 10 + 1
    loss = L.siou_pp_loss(a, r, b, rb)
    loss.mean().backward()
    assert torch.isfinite(loss).all() and torch.isfinite(a.grad).all() and torch.isfinite(r.grad).all()


def test_detection_loss_ohem_and_parts(toy_data):
    torch = pytest.importorskip("torch")
    from torch.utils.data import default_collate

    from src.detect.model import build_model

    data_dir, _ = toy_data
    cfg = small_cfg(two_level_head=True)
    cfg["loss"]["lambda_siou"] = 2.0
    cfg["loss"]["cls_loss_mode"] = "refocal"
    ds = DetectionDataset(data_dir, ["s1", "s2"], cfg, pos_fraction=1.0)
    batch = default_collate([ds[0], ds[1]])
    model = build_model(cfg)
    loss_fn = L.DetectionLoss(cfg)
    out = model(batch["image"])
    total, parts = loss_fn(out, batch)
    assert torch.isfinite(total) and parts["n_pos"] == 7 * 2 * int(batch["n_nodules"].sum())
    assert parts["siou"] > 0 and parts["radius"] > 0 and parts["offset"] > 0
    total.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    # OHEM: đúng N điểm âm được giữ cho từng mẫu
    lv = out["levels"][0]
    label = batch["label_s4"].long()
    cls = L.focal_loss_elements(lv["logits"][:, 0], (label == 1).float())
    w = loss_fn.cls_weights(label, cls, torch.sigmoid(lv["logits"][:, 0]))
    for b in range(2):
        lab = label[b].reshape(-1)
        n_neg = int(((w[b] > 0) & (lab == 0)).sum())
        assert n_neg == L.ohem_count(int((lab == 0).sum()), int((lab == 1).sum()), 100)
        assert not bool(((w[b] > 0) & (lab == -1)).any())


def _two_sphere_batch(torch, cfg, centers):
    P = int(cfg["data"]["patch_size"])
    zz, yy, xx = np.meshgrid(*[np.arange(P)] * 3, indexing="ij")
    img = np.zeros((P, P, P), np.float32) + 0.05
    for z, y, x, r in centers:
        img[((zz - z) ** 2 + (yy - y) ** 2 + (xx - x) ** 2) <= r ** 2] = 0.8
    item = {"image": img[None], "n_nodules": np.int64(len(centers))}
    for R in (4, 2):
        t = L.assign_targets((P // R,) * 3, R, np.asarray(centers))
        item.update({f"label_s{R}": t["label"], f"offset_s{R}": t["offset"], f"radius_s{R}": t["radius"],
                     f"center_s{R}": t["center"]})
    nod = np.zeros((8, 4), np.float32)
    nod[: len(centers)] = centers
    item["nodules"] = nod
    return {k: torch.as_tensor(np.asarray(v))[None] for k, v in item.items()}


def test_overfit_two_synthetic_spheres_center_error_below_1p5mm():
    torch = pytest.importorskip("torch")
    from src.detect import froc
    from src.detect.model import build_model
    from src.detect.train_det import outputs_to_numpy, overfit_batch

    torch.manual_seed(0)
    cfg = small_cfg(channels=[8, 16, 16, 32])
    cfg["data"]["patch_size"] = 48
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    centers = [(13.3, 15.6, 30.2, 4.0), (33.7, 30.1, 14.6, 5.0)]
    batch = _two_sphere_batch(torch, cfg, centers)
    model = build_model(cfg).to(dev)
    res = overfit_batch(model, batch, L.DetectionLoss(cfg), cfg, 200, dev, lr=3e-3, log=lambda *_: None)
    with torch.no_grad():
        levels = outputs_to_numpy(model.eval()(batch["image"].to(dev)))
    p, r, o = levels[0]
    cands = froc.sphere_nms(froc.decode_window(p[0], r[0], o[0], 4, (0, 0, 0), 0.0, None, 48, 0.0), 0.2, 3.0, 2)
    assert len(cands) == 2
    for z, y, x, rad in centers:
        d = np.sqrt(((cands[:, :3] - (z, y, x)) ** 2).sum(1))
        assert d.min() < 1.5, f"lệch tâm {d.min():.2f} mm (top-1 {res['center_errors_mm']})"
        assert abs(cands[np.argmin(d), 3] - rad) < 1.5
    assert res["passed"]
