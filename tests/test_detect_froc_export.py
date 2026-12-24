"""Phase 15.4 — khớp chuẩn LUNA16, FROC/CPM, suy luận cửa sổ trượt, bundle Detector, mã đóng băng (SPECS Phụ lục C).

Phần NumPy chạy Local; đường ống thật `train_det → eval_det → export_det_bundle` (ONNX + cổng parity) cần
`torch` + `onnx` + `onnxruntime` và tự skip khi thiếu (chạy trên Colab L4 qua notebook 14).
"""
from __future__ import annotations

import ast
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "app" / "backend"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from src.detect import export_det_bundle as edb  # noqa: E402
from src.detect import froc  # noqa: E402
from src.detect.coords_3d import hu_stats  # noqa: E402
from src.detect.det_config import load_det_config  # noqa: E402

BASELINE = ROOT / "configs" / "detect" / "scpm_baseline.yaml"


def cand(z, y, x, r, s):
    return [z, y, x, r, s]


# ---------------------------------------------------------------------------
# Quy tắc khớp LUNA16
# ---------------------------------------------------------------------------
def test_many_predictions_on_one_nodule_count_one_tp_rest_fp():
    gts = np.array([[10, 10, 10, 4.0]])
    c = np.array([cand(10, 10, 10, 3, 0.9), cand(11, 10, 10, 3, 0.8), cand(12, 11, 10, 3, 0.7), cand(80, 80, 80, 2, .6)])
    m = froc.match_scan(c, gts)
    assert m["cand_status"].tolist() == [1, 0, 0, 0]
    assert m["gt_score"].tolist() == [0.9] and m["gt_cand"].tolist() == [0]
    # giao thức gốc noduleCADEvaluationLUNA16.py: trùng lặp bị bỏ qua
    assert froc.match_scan(c, gts, duplicates_as_fp=False)["cand_status"].tolist() == [1, -1, -1, 0]


def test_excluded_region_is_neither_tp_nor_fp():
    gts = np.array([[10, 10, 10, 4.0]])
    ign = np.array([[50, 50, 50, 5.0]])
    c = np.array([cand(50, 52, 50, 3, 0.95), cand(10, 10, 11, 3, 0.5), cand(50, 58, 50, 3, 0.4)])
    m = froc.match_scan(c, gts, ign)
    assert m["cand_status"].tolist() == [-1, 1, 0]
    ev = froc.evaluate_scans({"s": {"cands": c, "gts": gts, "ignored": ign, "patient_id": "p"}})
    assert [r["score"] for r in ev["fp"]] == [0.4] and ev["gt"][0]["score"] == 0.5


def test_hit_radius_is_max_of_r_gt_and_3mm():
    gts = np.array([[0, 0, 0, 1.5], [40, 0, 0, 6.0]])
    c = np.array([cand(2.9, 0, 0, 1, .9), cand(0, 3.1, 0, 1, .8), cand(45.9, 0, 0, 3, .7), cand(46.1, 0, 0, 3, .6)])
    H = froc.hit_matrix(c, gts)
    assert H[:, 0].tolist() == [True, False, False, False]
    assert H[:, 1].tolist() == [False, False, True, False]


# ---------------------------------------------------------------------------
# FROC / CPM — đường cong biết đáp án
# ---------------------------------------------------------------------------
def test_froc_seven_points_and_cpm_known_answer():
    gt = np.array([0.9, 0.8, 0.7, 0.4])
    fp = np.array([0.85, 0.75, 0.6, 0.5, 0.3, 0.2, 0.1, 0.05])
    # 8 scan → mỗi FP = 0,125 FP/scan. Điểm (fps, sens): (0,.25) (.125,.25)(.125,.5) (.25,.5)(.25,.75) (.375,.75)
    # (.5,.75)(.5,1) … → sens tại 0,125/0,25/0,5 = 0,5/0,75/1 (lấy điểm cao nhất khi trùng hoành độ), ≥ 1 FP/scan = 1
    score, sens = froc.cpm(gt, fp, 8)
    assert sens.tolist() == pytest.approx([0.5, 0.75, 1.0, 1.0, 1.0, 1.0, 1.0])
    assert score == pytest.approx(6.25 / 7)
    assert froc.FROC_FPS == (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


def test_missed_nodule_caps_sensitivity_and_interp_matches_numpy():
    gt = np.array([0.9, -np.inf, 0.3])
    fp = np.linspace(0.95, 0.01, 40)
    fps, sens, th = froc.froc_curve(gt, fp, 10)
    assert sens.max() == pytest.approx(2 / 3) and fps[0] == 0 and sens[0] == 0
    assert np.all(np.diff(fps) >= 0) and np.all(np.diff(sens) >= 0)
    assert np.allclose(froc.sens_at_fps(fps, sens), np.interp(froc.FROC_FPS, fps, sens))


def _toy_per_scan():
    rng = np.random.default_rng(0)
    per = {}
    for i in range(12):
        g = np.array([[20.0 + i, 30, 40, 5.0]])
        c = [cand(20.5 + i, 30, 40, 4.5, 0.5 + 0.04 * i)] + [cand(*rng.uniform(60, 100, 3), 3, rng.uniform(0, .6))
                                                              for _ in range(5)]
        per[f"s{i}"] = {"cands": np.array(c), "gts": g, "ignored": np.zeros((0, 4)), "patient_id": f"p{i // 2}"}
    per["neg"] = {"cands": np.array([cand(5, 5, 5, 3, 0.99)]), "gts": np.zeros((0, 4)), "ignored": np.zeros((0, 4)),
                  "patient_id": "pn"}
    return per


def test_summarize_recall_center_error_and_bootstrap():
    per = _toy_per_scan()
    s = froc.compute_froc(per, n_boot=200, seed=2024)
    assert s["n_scans"] == 13 and s["n_nodules"] == 12 and s["n_detected"] == 12
    assert s["recall@10"] == 1.0 and 0 < s["recall@1"] <= 1.0
    assert s["center_error_mm"]["mean"] == pytest.approx(0.5) and s["radius_error_mm"]["mean"] == pytest.approx(0.5)
    ci = s["cpm_ci95"]
    assert ci["low"] <= s["cpm"] <= ci["high"] and ci["n_boot"] == 200
    assert froc.bootstrap_cpm(s["_rows"], 200, 2024) == ci                   # tất định theo seed
    assert len(s["sens_at_fps"]) == 7


# ---------------------------------------------------------------------------
# Giải mã, Sphere NMS, suy luận cửa sổ trượt
# ---------------------------------------------------------------------------
def test_decode_window_exact_center_and_edge_band():
    G, R = 24, 4
    prob = np.zeros((G, G, G), np.float32)
    rad = np.full((G, G, G), 5.0, np.float32)
    off = np.zeros((3, G, G, G), np.float32)
    prob[10, 11, 12] = 0.9
    off[:, 10, 11, 12] = (0.25, -0.4, 0.1)
    c = froc.decode_window(prob, rad, off, R, (7, 0, 3), 0.05)
    assert c.shape == (1, 5)
    assert np.allclose(c[0, :3], (7 + (10.5 + 0.25) * 4, (11.5 - 0.4) * 4, 3 + (12.5 + 0.1) * 4))
    prob[1, 11, 12] = 0.8                                     # sát mặt z thấp của cửa sổ, mặt đó nằm trong khối
    inner = froc.decode_window(prob, rad, off, R, (64, 0, 0), 0.05, crop_shape=(300, 300, 300), edge_mm=8)
    border = froc.decode_window(prob, rad, off, R, (0, 0, 0), 0.05, crop_shape=(300, 300, 300), edge_mm=8)
    assert len(inner) == 1 and len(border) == 2               # mặt trùng biên khối thì giữ


def test_sphere_nms_merges_duplicates():
    c = np.array([cand(10, 10, 10, 5, .9), cand(11, 10, 10, 5, .8), cand(30, 10, 10, 5, .7), cand(31.5, 10, 10, 1, .6)])
    keep = froc.sphere_nms(c, 0.2, 3.0)
    assert keep[:, 4].tolist() == [0.9, 0.7]


def _sphere_nms_bruteforce(cands, siou_thresh=0.2, min_dist_mm=3.0, max_keep=None):
    """Bản đối chứng = `froc.sphere_nms` trước tối ưu: tính `SIoU` với mọi cầu còn sống."""
    from src.detect import sphere

    c = np.asarray(cands, np.float64).reshape(-1, 5)
    if not len(c):
        return c
    c = c[np.argsort(-c[:, 4], kind="stable")]
    alive = np.ones(len(c), bool)
    keep = []
    for i in range(len(c)):
        if not alive[i]:
            continue
        keep.append(i)
        if max_keep and len(keep) >= max_keep:
            break
        rest = np.flatnonzero(alive)
        rest = rest[rest > i]
        if not len(rest):
            continue
        d = np.sqrt(((c[rest, :3] - c[i, :3]) ** 2).sum(1))
        s = sphere.siou(c[rest, :3], c[rest, 3], c[i, :3], c[i, 3])
        kill = (s > siou_thresh) | (d <= np.maximum(np.maximum(c[rest, 3], c[i, 3]), min_dist_mm))
        alive[rest[kill]] = False
    return c[keep]


def _nms_cases(rng):
    """Ứng viên ngẫu nhiên: cụm dày (cắt nhau), cầu rời xa, cầu chạm nhau đúng `d = r_a + r_b`, cầu lồng nhau (cùng /
    gần cùng tâm), điểm trùng nhau (kiểm sắp xếp ổn định)."""
    n = int(rng.integers(5, 120))
    ctr = rng.uniform(0, 60, (n, 3))
    ctr[: n // 2] = rng.uniform(20, 26, (n // 2, 3))                       # cụm dày → cắt / lồng nhau
    r = rng.uniform(0.5, 12.0, n)
    s = np.round(rng.uniform(0.05, 1.0, n), 2)                             # có điểm trùng
    c = np.column_stack([ctr, r, s])
    extra = [cand(0, 0, 0, 2, .99), cand(5, 0, 0, 3, .98),                 # chạm nhau: d = 5 = 2 + 3
             cand(0, 40, 0, 1.5, .97), cand(0, 40, 4, 2.5, .96),           # chạm nhau: d = 4
             cand(50, 50, 50, 9, .95), cand(50, 50, 50, 2, .94),           # lồng nhau cùng tâm
             cand(50, 50, 52, 1, .93), cand(70, 70, 70, 4, .5), cand(90, 90, 90, 4, .5)]
    return np.concatenate([c, np.asarray(extra, np.float64)])


@pytest.mark.parametrize("seed", range(12))
def test_sphere_nms_prefilter_matches_bruteforce(seed):
    rng = np.random.default_rng(seed)
    c = _nms_cases(rng)
    for tau in (0.0, 0.05, 0.2, 0.5, 0.99, -0.1):
        for min_dist in (0.0, 3.0):
            for max_keep in (None, 1, 5, 100):
                got = froc.sphere_nms(c, tau, min_dist, max_keep)
                want = _sphere_nms_bruteforce(c, tau, min_dist, max_keep)
                assert got.shape == want.shape and np.array_equal(got, want), (seed, tau, min_dist, max_keep)
    assert froc.sphere_nms(np.zeros((0, 5))).shape == (0, 5)


def _infer_volume_per_window_ref(model_fn, vol_hu, strides, *, patch, sw_stride, coord, batch, norm_mode, hu_mean,
                                 hu_std, hu_window, score_thresh=0.05, edge_mm=8.0, nms_siou=0.2, nms_min_dist_mm=3.0,
                                 max_candidates=100):
    """Bản đối chứng = `froc.infer_volume` trước tối ưu: cắt cửa sổ (đệm -1000 HU) rồi chuẩn hóa từng cửa sổ."""
    from src.detect.coords_3d import coord_maps, extract_window, normalize_volume, sliding_window_grid

    starts = sliding_window_grid(vol_hu.shape, patch, sw_stride)
    cands = []
    for i in range(0, len(starts), int(batch)):
        chunk = starts[i:i + int(batch)]
        xs = []
        for s in chunk:
            img = normalize_volume(extract_window(vol_hu, s, patch), norm_mode, hu_mean=hu_mean, hu_std=hu_std,
                                   hu_window=hu_window)[None]
            xs.append(np.concatenate([img, coord_maps(s, vol_hu.shape, patch)]) if coord else img)
        outs = model_fn(np.stack(xs).astype(np.float32))
        for lv, R in zip(outs, strides):
            prob, rad, off = lv
            for b, s in enumerate(chunk):
                cands.append(froc.decode_window(prob[b], rad[b], off[b], int(R), s, score_thresh, vol_hu.shape, patch,
                                                edge_mm))
    allc = np.concatenate(cands) if cands else np.zeros((0, 5))
    return froc.sphere_nms(allc, nms_siou, nms_min_dist_mm, max_candidates)


@pytest.mark.parametrize("norm_mode,hu_mean,hu_std,hu_window", [
    ("zscore", -612.37, 391.9, (-1000.0, 400.0)), ("zscore", 13.0, 0.0, (-1000.0, 400.0)),
    ("window", None, None, (-1000.0, 400.0)), ("window", None, None, (-1350.0, 150.0))])
@pytest.mark.parametrize("coord", [False, True])
def test_infer_volume_whole_volume_norm_bit_identical(norm_mode, hu_mean, hu_std, hu_window, coord, tmp_path):
    rng = np.random.default_rng(7)
    shape = (70, 130, 101)                                        # không chia hết → cửa sổ cuối áp biên + khối nhỏ hơn
    vol = rng.integers(-1400, 2500, shape).astype(np.int16)      # cả HU ngoài cửa sổ [-1000, 400]
    vol[30, 60, 40] = 3000
    patch, strides = 32, [4, 8]
    seen_new, seen_ref = [], []
    base = _bright_voxel_model(strides, patch)

    def rec(store):
        def fn(x):
            store.append(x.copy())
            return base(x)
        return fn

    kw = dict(patch=patch, sw_stride=24, coord=coord, batch=3, norm_mode=norm_mode, hu_mean=hu_mean, hu_std=hu_std,
              hu_window=hu_window)
    got = froc.infer_volume(rec(seen_new), vol, strides, **kw)
    want = _infer_volume_per_window_ref(rec(seen_ref), vol, strides, **kw)
    assert len(seen_new) == len(seen_ref) > 1
    for a, b in zip(seen_new, seen_ref):                            # đầu vào mạng trùng từng bit (kể cả ±0.0)
        assert a.dtype == b.dtype == np.float32 and np.array_equal(a.view(np.uint32), b.view(np.uint32))
    assert np.array_equal(got, want)
    # nhận cả np.memmap (đường cache .npy)
    mm_path = tmp_path / "v.npy"
    np.save(mm_path, vol)
    mm = np.load(mm_path, mmap_mode="r")
    assert np.array_equal(froc.infer_volume(base, mm, strides, **kw), got)
    del mm


def test_evaluate_split_same_with_and_without_npy_cache(toy_detect_data, tmp_path, monkeypatch):
    from src.detect import coords_3d as c3
    from src.detect.det_config import level_strides
    from src.detect.eval_det import evaluate_split, infer_batch, infer_params

    d, _ = toy_detect_data
    cfg = load_det_config(BASELINE)
    fn = _bright_voxel_model(level_strides(cfg), int(cfg["data"]["patch_size"]))
    ids = ["scan4", "scan5"]
    monkeypatch.delenv(c3.NPY_CACHE_ENV, raising=False)
    s0, p0 = evaluate_split(fn, d, ids, cfg, infer_params(cfg), progress=False)
    monkeypatch.setenv(c3.NPY_CACHE_ENV, str(tmp_path / "npy_cache"))
    s1, p1 = evaluate_split(fn, d, ids, cfg, infer_params(cfg), progress=False)   # tạo cache (split test) khi cần
    cache = c3.npy_cache_dir(d)
    assert sorted(p.name for p in cache.glob("*.npy")) == ["scan4.npy", "scan5.npy"]
    s2, p2 = evaluate_split(fn, d, ids, cfg, infer_params(cfg), progress=False)   # đọc lại từ cache
    for p in (p1, p2):
        for sid in ids:
            assert np.array_equal(p[sid]["cands"], p0[sid]["cands"]) and len(p0[sid]["cands"])
            assert p[sid]["geometry"] == p0[sid]["geometry"]
    for s in (s1, s2):
        assert s["cpm"] == s0["cpm"] and s["recall@1"] == s0["recall@1"]
    assert infer_batch(type("D", (), {"type": "cuda"})()) == 8 and infer_batch(type("D", (), {"type": "cpu"})()) == 1


def _bright_voxel_model(strides, patch):
    """Mô hình giả: đỉnh `M_C` tại ô lưới chứa voxel sáng nhất của cửa sổ, offset chính xác, r = 5 mm."""
    def fn(x):
        outs = []
        for R in strides:
            G = patch // R
            B = x.shape[0]
            prob = np.full((B, 1, G, G, G), 0.01, np.float32)
            rad = np.full((B, 1, G, G, G), 5.0, np.float32)
            off = np.zeros((B, 3, G, G, G), np.float32)
            for b in range(B):
                img = x[b, 0]
                if img.max() < 0.9:
                    continue
                p = np.array(np.unravel_index(np.argmax(img), img.shape), np.float64)
                i = np.floor(p / R).astype(int)
                prob[b, 0, i[0], i[1], i[2]] = 0.95
                off[b, :, i[0], i[1], i[2]] = p / R - i - 0.5
            outs.append((prob, rad, off))
        return outs
    return fn


@pytest.mark.parametrize("shape,ctr", [((120, 150, 170), (37, 101, 88)), ((90, 96, 100), (70, 5, 50))])
def test_infer_volume_sliding_window_finds_single_center(shape, ctr):
    vol = np.full(shape, -1000, np.int16)                            # vol_hu: không khí, 1 voxel +400 HU
    vol[ctr] = 400
    c = froc.infer_volume(_bright_voxel_model([4], 96), vol, [4], patch=96, sw_stride=64, batch=2, norm_mode="window")
    assert len(c) == 1 and np.allclose(c[0, :3], ctr) and c[0, 4] == pytest.approx(0.95)


# ---------------------------------------------------------------------------
# Bundle Detector — phần không cần torch
# ---------------------------------------------------------------------------
def test_export_det_bundle_parser_and_lazy_torch():
    acts = [a for a in edb.build_parser()._actions if a.option_strings and a.dest != "help"]
    assert [a.option_strings[0] for a in acts] == ["--run-dir", "--ckpt", "--version", "--bundle-id", "--out-dir",
                                                   "--opset", "--parity-data", "--parity-n", "--sw-stride-cpu"]
    a = edb.build_parser().parse_args(["--run-dir", "r", "--version", "1.0.0"])
    assert (a.ckpt, a.parity_n, a.sw_stride_cpu, a.opset) == ("best", 16, 64, 17)
    for mod in ("src/detect/export_det_bundle.py", "src/detect/froc.py", "src/detect/coords_3d.py",
                "src/detect/eval_det.py", "src/detect/sphere.py", "src/detect/det_config.py"):
        tree = ast.parse((ROOT / mod).read_text(encoding="utf-8"))
        top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        names = {x.name for n in top for x in n.names} | {n.module for n in top if isinstance(n, ast.ImportFrom)}
        assert not any(str(n).startswith(("torch", "onnx", "src.detect.model")) for n in names), mod
    assert edb.default_bundle_id("luna16", "scpm_baseline") == "caafdet-luna16-scpm_baseline"


def test_detect_checkpoints_load_on_cpu():
    """Mọi `load_checkpoint` trong `src/detect/` nạp lên CPU (`map_location="cpu"`): nạp thẳng lên `cuda:0` đẩy cả trạng
    thái RNG lên GPU → `--resume` của `train_det` báo `RNG state must be a torch.ByteTensor` (lỗi trên Colab L4)."""
    calls = []
    for path in sorted((ROOT / "src" / "detect").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "load_checkpoint":
                kw = {k.arg: k.value for k in node.keywords}
                ml = kw.get("map_location")
                calls.append((path.name, isinstance(ml, ast.Constant) and ml.value == "cpu"))
    assert {n for n, _ in calls} >= {"train_det.py", "eval_det.py", "export_det_bundle.py"}
    assert all(ok for _, ok in calls), calls
    src = (ROOT / "src" / "detect" / "train_det.py").read_text(encoding="utf-8")
    assert 'to(dtype=torch.uint8, device="cpu")' in src and "restore_rng_state(st[\"rng\"])" in src


def test_restore_rng_state_accepts_non_cpu_byte_tensor():
    torch = pytest.importorskip("torch")
    from src.detect.train_det import restore_rng_state

    torch.manual_seed(7)
    np.random.seed(7)
    rng = {"torch": torch.get_rng_state().to(torch.int64), "numpy": np.random.get_state()}   # sai kiểu như sau map GPU
    want_t, want_n = torch.rand(3), np.random.rand(3)
    restore_rng_state(rng)
    assert torch.equal(torch.rand(3), want_t) and np.array_equal(np.random.rand(3), want_n)
    if torch.cuda.is_available():   # Colab L4: trạng thái RNG nằm trên cuda:0 như khi map_location=device
        restore_rng_state({"torch": rng["torch"].to(torch.uint8).cuda(), "numpy": rng["numpy"]})
        assert torch.equal(torch.rand(3), want_t)


def _levels(rng, B=3, G=24):
    prob = rng.uniform(0, 0.04, (B, 1, G, G, G)).astype(np.float32)
    for b in range(B):
        for k in range(6):
            prob[b, 0, 3 + 3 * k, 5 + 2 * k, 7 + k] = 0.9 - 0.1 * k
    rad = rng.uniform(2, 8, (B, 1, G, G, G)).astype(np.float32)
    off = rng.uniform(-0.4, 0.4, (B, 3, G, G, G)).astype(np.float32)
    return [(prob, rad, off)]


def test_parity_gate_thresholds():
    rng = np.random.default_rng(0)
    ref = _levels(rng)
    same = edb.det_parity_stats(ref, [tuple(a.copy() for a in ref[0])], [4], 96, 0.05, 0.2)
    assert edb.det_parity_ok(same) and same["topk_match_frac"] == 1.0 and same["n_windows"] == 3
    tiny = [tuple(a + 1e-5 for a in ref[0])]
    assert edb.det_parity_ok(edb.det_parity_stats(ref, tiny, [4], 96, 0.05, 0.2))
    p, r, o = (a.copy() for a in ref[0])
    p[0, 0, 0, 0, 0] += 2e-3
    assert not edb.det_parity_ok(edb.det_parity_stats(ref, [(p, r, o)], [4], 96, 0.05, 0.2))   # ΔM_C > 1e-3
    p, r, o = (a.copy() for a in ref[0])
    r[1, 0, 3, 5, 7] += 6e-3
    assert not edb.det_parity_ok(edb.det_parity_stats(ref, [(p, r, o)], [4], 96, 0.05, 0.2))   # ΔM_R > 5e-3 mm
    p, r, o = (a.copy() for a in ref[0])
    o[2, :, 3, 5, 7] += 0.05                                                                      # tâm Top-1 lệch 0,2 mm
    st = edb.det_parity_stats(ref, [(p, r, o)], [4], 96, 0.05, 0.2)
    assert st["topk_match_frac"] < 1.0 and not edb.det_parity_ok(st)


def test_parity_radius_only_on_candidate_cells():
    """`Z14`: ΔM_R ở ô nền (prob < ngưỡng) chỉ được ghi lại; ở ô ứng viên của một trong hai bản thì chặn bundle."""
    ref = _levels(np.random.default_rng(0))

    def stats(new, base=ref):
        return edb.det_parity_stats(base, [new], [4], 96, 0.05, 0.2)

    p, r, o = (a.copy() for a in ref[0])
    r[1, 0, 2, 2, 2] += 6e-3                                              # ô nền (prob ≤ 0,04)
    st = stats((p, r, o))
    assert edb.det_parity_ok(st) and st["max_abs_radius_mm"] > 5e-3 and st["max_abs_radius_cand_mm"] == 0.0
    assert st["n_cand_cells"] == 3 * 6
    # ô chỉ vượt ngưỡng ở bản ONNX vẫn được xét
    p0 = ref[0][0].copy()
    p0[1, 0, 2, 2, 2] = 0.0499
    p = p0.copy()
    p[1, 0, 2, 2, 2] = 0.0501
    st = stats((p, r, o), [(p0, ref[0][1], ref[0][2])])
    assert st["n_cand_cells"] == 3 * 6 + 1 and st["max_abs_radius_cand_mm"] > 5e-3 and not edb.det_parity_ok(st)
    # không có ô ứng viên → quay về mọi ô; NaN ở ô nền không được lọt
    low = [(np.full_like(ref[0][0], 0.01), ref[0][1], ref[0][2])]
    st = stats((low[0][0].copy(), r, o), low)
    assert st["n_cand_cells"] == 0 and st["max_abs_radius_cand_mm"] > 5e-3 and not edb.det_parity_ok(st)
    r = ref[0][1].copy()
    r[1, 0, 2, 2, 2] = np.nan
    assert not edb.det_parity_ok(stats((ref[0][0].copy(), r, o)))


def test_topk_match_rules():
    a = np.array([cand(1, 1, 1, 2, .9), cand(20, 1, 1, 2, .8)])
    assert edb.topk_match(a, a[::-1].copy())
    b = a.copy()
    b[1, 0] += 0.09
    assert edb.topk_match(a, b)
    b[1, 0] += 0.02
    assert not edb.topk_match(a, b)
    assert not edb.topk_match(a, a[:1])


@pytest.fixture()
def toy_detect_data(tmp_path):
    rng = np.random.default_rng(0)
    d = tmp_path / "detect_3d"
    d.mkdir()
    rows, scans = [], []
    for i in range(6):
        shape = (40 + 2 * i, 44, 48)
        vol = rng.integers(-900, -860, shape).astype(np.int16)
        zz, yy, xx = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
        c = (18.3 + i, 21.7, 24.2)
        vol[((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2) <= 16] = 40
        geom = {"orig_shape_zyx": np.array(shape), "orig_spacing_zyx": np.ones(3), "resampled_shape_zyx": np.array(shape),
                "crop_zyx": np.array([0, shape[0], 0, shape[1], 0, shape[2]]), "origin_xyz": np.zeros(3),
                "direction": np.eye(3).ravel(), "spacing_1mm": np.array(1.0)}
        m, s = hu_stats(vol)
        np.savez_compressed(d / f"scan{i}.npz", vol_hu=vol, hu_mean=m, hu_std=s, preproc_version=np.int16(2), **geom)
        rows.append({"scan_id": f"scan{i}", "patient_id": f"P{i}", "z": c[0], "y": c[1], "x": c[2], "r_mm": 4.0})
        scans.append({"scan_id": f"scan{i}", "patient_id": f"P{i}"})
    pd.DataFrame(rows).to_csv(d / "targets.csv", index=False)
    pd.DataFrame(scans).to_csv(d / "scans.csv", index=False)
    pd.DataFrame([{"scan_id": "scan1", "patient_id": "P1", "z": 5, "y": 5, "x": 5, "r_mm": 3.0}]).to_csv(
        d / "ignored.csv", index=False)
    split = {"train": ["scan0", "scan1", "scan2", "scan3"], "val": ["scan4"], "test": ["scan5"],
             "patients": {"train": ["P0", "P1", "P2", "P3"], "val": ["P4"], "test": ["P5"]}}
    (tmp_path / "split.json").write_text(json.dumps(split), encoding="utf-8")
    return d, tmp_path / "split.json"


def test_parity_windows_from_data_and_random(toy_detect_data):
    d, _ = toy_detect_data
    x, info = edb.parity_windows(d, 16, 32, coord=True)
    assert x.shape == (16, 4, 32, 32, 32) and x.dtype == np.float32
    assert sum(i["source"] == "nodule" for i in info) == 6 and sum(i["source"] == "random_window" for i in info) == 10
    xr, info_r = edb.parity_windows(None, 4, 32, coord=False)
    assert xr.shape == (4, 1, 32, 32, 32) and info_r[0]["source"] == "random"


def test_operating_threshold_from_val_froc(tmp_path):
    f = tmp_path / "froc.csv"
    pd.DataFrame({"fps": [0, 0.5, 0.9, 1.2, 3.0], "sens": [0, .5, .6, .7, .8],
                  "thresholds": [np.inf, .8, .6, .4, .2]}).to_csv(f, index=False)
    assert edb.operating_threshold(f) == (0.6, "val FROC @ 1 FP/scan")
    assert edb.operating_threshold(tmp_path / "missing.csv") == (edb.FALLBACK_SCORE_THRESH, "fallback")


REGISTRY_DETECT = ROOT / "app" / "models" / "registry_detect.yaml"
MODEL_STORE = ROOT / "models"


def _registry_detect_entries() -> list[dict]:
    from caafseg.bundle import load_registry

    assert REGISTRY_DETECT.is_file(), "thiếu app/models/registry_detect.yaml (Z9)"
    return load_registry(REGISTRY_DETECT)


def test_registry_detect_schema_and_single_production():
    """`registry_detect.yaml` (Z9): cùng lược đồ `registry.yaml` + `task: detect`, tối đa 1 `production`."""
    from caafseg.bundle import ID_RE, SEMVER_RE, validate_registry

    entries = _registry_detect_entries()
    assert entries and validate_registry(entries) == []
    assert validate_registry(entries, require_production=True) == []          # đúng một production (D3 v2.0.0 từ Phase 20.3)
    for e in entries:
        assert set(e) == {"id", "version", "uri", "sha256", "task", "stage"}, e
        assert e["task"] == "detect" and str(e["id"]).startswith("caafdet-") and ID_RE.match(e["id"])
        assert SEMVER_RE.match(str(e["version"])) and e["uri"] == f"file://{e['id']}/{e['version']}"
    assert sum(e["stage"] == "production" for e in entries) <= 1
    # registry phân đoạn (CP-11) giữ nguyên: không có bundle detect nào lọt vào
    seg = yaml.safe_load((ROOT / "app" / "models" / "registry.yaml").read_text(encoding="utf-8"))["bundles"]
    assert not any(str(e["id"]).startswith("caafdet-") or e.get("task") == "detect" for e in seg)


def test_registry_detect_matches_local_bundles():
    """Bundle có mặt ở `models/` (Local; CI không có trọng số → skip): `sha256(SHA256SUMS)` khớp registry, mọi tệp khớp
    `SHA256SUMS`, `bundle.yaml` đúng id / version / `task: detect`."""
    from caafseg.bundle import bundle_digest, uri_to_path, verify_bundle

    checked = 0
    for e in _registry_detect_entries():
        d = uri_to_path(e["uri"], MODEL_STORE)
        if not d.is_dir():
            continue
        assert verify_bundle(d) == {}, e["id"]
        assert bundle_digest(d) == e["sha256"], e["id"]
        meta = yaml.safe_load((d / "bundle.yaml").read_text(encoding="utf-8"))
        assert (meta["id"], str(meta["version"]), meta["task"]) == (e["id"], str(e["version"]), "detect")
        rt = meta["runtime"]
        assert int(rt["max_batch"]) >= 1 and int(rt["sw_stride_cpu"]) == int(meta["sw_stride_cpu"])
        checked += 1
    if not checked:
        pytest.skip("models/caafdet-* không có ở máy này (bundle không theo dõi bằng git)")


def test_resolve_train_lung_box_version(tmp_path):
    """Z8: khóa trong `preprocess_3d_summary.json` của đúng tập huấn luyện → mặc định theo tập → báo lỗi, không đoán."""
    f = edb.resolve_train_lung_box_version
    summ = tmp_path / "preprocess_3d_summary.json"
    assert f("luna16") == 1 and f("lidc") == 2
    assert f("luna16", tmp_path) == 1                                  # không có tệp (Colab chỉ chép tệp trong manifest)
    summ.write_text(json.dumps({"dataset": "luna16"}), encoding="utf-8")
    assert f("luna16", tmp_path) == 1                                  # tệp hiện hành chưa ghi khóa
    summ.write_text(json.dumps({"dataset": "luna16", "lung_box_version": 2}), encoding="utf-8")
    assert f("luna16", tmp_path) == 2                                  # dữ liệu dựng lại, tự khai → ưu tiên
    assert f("lidc", tmp_path) == 2
    summ.write_text(json.dumps({"dataset": "lidc", "lung_box_version": 2}), encoding="utf-8")
    assert f("luna16", tmp_path) == 1                                  # --parity-data trỏ sang tập khác → không lấy
    summ.write_text(json.dumps({"dataset": "luna16", "lung_box_version": 9}), encoding="utf-8")
    with pytest.raises(ValueError, match="lung_box_version"):
        f("luna16", tmp_path)
    with pytest.raises(ValueError, match="lung_box_version"):
        f("tap_la")


def test_bundle_meta_and_sha256sums(tmp_path):
    from caafseg.bundle import bundle_digest, verify_bundle

    cfg = load_det_config(BASELINE)
    run = tmp_path / "run"
    (run / "eval_det_luna16_val_best").mkdir(parents=True)
    (run / "config_resolved.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (run / "eval_det_luna16_val_best" / "results.json").write_text(json.dumps(
        {"dataset": "luna16", "split": "val", "params": {"sw_stride": 64},
         "metrics": {"cpm": 0.8, "cpm_ci95": {"low": 0.7, "high": 0.9}, "recall@1": 0.6}}), encoding="utf-8")
    metrics, dirs = edb.collect_det_eval(run, "best")
    assert metrics["luna16_val"]["cpm"] == 0.8 and metrics["luna16_val"]["sw_stride"] == 64
    meta = edb.build_det_bundle_meta(bundle_id="caafdet-luna16-scpm_baseline", version="1.0.0", run_dir=run,
                                     ckpt="best", cfg=cfg, git_commit="abc", opset=17, parity={"passed": True},
                                     latency_ms=None, metrics=metrics, sw_stride_cpu=64, score_thresh=0.5,
                                     score_source="fallback")
    for k, v in {"task": "detect", "interface_version": 1, "preproc_version": 2, "storage_dtype": "int16",
                 "norm_mode": "zscore", "in_channels": 1,
                 "patch_size_3d": [96, 96, 96], "sw_stride_cpu": 64, "nms_siou_thresh": 0.2,
                 "default_score_thresh": 0.5}.items():
        assert meta[k] == v, k
    assert [o["name"] for o in meta["interface"]["outputs"]] == ["prob_s4", "radius_s4", "offset_s4"]
    pre = meta["preprocessing"]
    assert pre["preproc_version"] == 2 and pre["storage_dtype"] == "int16" and pre["norm_mode"] == "zscore"
    assert pre["hu_window"] == [-1000.0, 400.0] and pre["pad_value_hu"] == -1000 and "pad_value_u8" not in pre
    assert pre["lung_box_version"] == 1                     # Z8: dữ liệu huấn luyện luna16 dùng hộp phổi bản 1
    for ds, given, want in (("lidc", None, 2), ("luna16", 2, 2)):
        m = edb.build_det_bundle_meta(bundle_id="b", version="1.0.0", run_dir=run, ckpt="best",
                                      cfg={**cfg, "dataset": ds}, git_commit="abc", opset=17, parity={},
                                      latency_ms=None, metrics={}, sw_stride_cpu=64, score_thresh=0.5,
                                      score_source="fallback", lung_box_version=given)
        assert m["preprocessing"]["lung_box_version"] == want, (ds, given)
    cfg_w = load_det_config(BASELINE, ["data.norm_mode=window"])
    meta_w = edb.build_det_bundle_meta(bundle_id="b", version="1.0.0", run_dir=run, ckpt="best", cfg=cfg_w,
                                       git_commit="abc", opset=17, parity={}, latency_ms=None, metrics={},
                                       sw_stride_cpu=64, score_thresh=0.5, score_source="fallback")
    assert meta_w["norm_mode"] == meta_w["preprocessing"]["norm_mode"] == "window"
    bdir = tmp_path / "bundle"
    bdir.mkdir()
    (bdir / "model.onnx").write_bytes(b"onnx-placeholder")
    (bdir / "weights.pt").write_bytes(b"weights")
    digest = edb.write_det_bundle_files(bdir, meta, run, dirs)
    lines = (bdir / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    listed = dict(reversed(ln.split("  ", 1)) for ln in lines)
    assert set(listed) == {"bundle.yaml", "config_resolved.yaml", "eval/eval_det_luna16_val_best/results.json",
                           "model.onnx", "weights.pt"}
    for rel, h in listed.items():
        assert hashlib.sha256((bdir / rel).read_bytes()).hexdigest() == h
    assert digest == hashlib.sha256((bdir / "SHA256SUMS").read_bytes()).hexdigest() == bundle_digest(bdir)
    assert verify_bundle(bdir) == {}
    (bdir / "weights.pt").write_bytes(b"tampered")
    assert "weights.pt" in verify_bundle(bdir)
    assert "task: detect" in edb.registry_detect_line(meta, digest)


# ---------------------------------------------------------------------------
# Đường ống thật (torch + onnx + onnxruntime) — Colab
# ---------------------------------------------------------------------------
def test_resume_mutable_allows_num_workers_not_numerics():
    """Không cần torch: run D1 đã lưu `num_workers: 4` (trước commit 523b2a2) phải --resume được với YAML hiện tại
    (`num_workers: 6`); khóa đổi dữ liệu / quỹ đạo (augment, patch_size, lr, seed…) vẫn bị chặn."""
    import copy

    from src.detect.train_det import RESUME_MUTABLE, config_diff

    cfg = load_det_config(ROOT / "configs" / "detect" / "scpm_se_coord_refocal.yaml")
    saved = copy.deepcopy(cfg)
    saved["data"]["num_workers"] = 4
    assert config_diff(saved, cfg) == [("data", "num_workers")]
    assert set(config_diff(saved, cfg)) <= RESUME_MUTABLE
    for key in (("data", "augment"), ("data", "patch_size"), ("data", "pos_fraction"), ("train", "lr"),
                ("train", "batch_size"), ("seed",)):
        assert key not in RESUME_MUTABLE, key


def test_train_det_npy_cache_same_losses_and_val_every_resume(toy_detect_data, tmp_path, monkeypatch):
    """Cần torch (Colab): train_det có / không `DET_NPY_CACHE` cho cùng loss + val_cpm; DataLoader 2 worker đọc mmap;
    `--resume` chấp nhận `train.val_every` + `data.num_workers` khác run đã lưu ([A])."""
    pytest.importorskip("torch")
    from src.detect import coords_3d as c3
    from src.detect import train_det

    d, split = toy_detect_data

    def args(out, epochs, val_every, workers):
        sets = {"model.channels": "[8,16,16,32]", "model.blocks_per_stage": 1, "data.patch_size": 32,
                "train.progress_bar": "false", "eval.sw_stride": 16, "train.warmup_epochs": 0,
                "train.val_every": val_every, "data.num_workers": workers}
        return ["--config", str(BASELINE), "--data-dir", str(d), "--splits", str(split), "--out-dir", str(out),
                "--epochs", str(epochs), "--batch-size", "2", "--lr", "0.003", "--no-amp",
                *[x for k, v in sets.items() for x in ("--set", f"{k}={v}")]]

    logs = {}
    for name, cache, workers in (("npz", None, 0), ("npy0", tmp_path / "c", 0), ("npy2", tmp_path / "c", 2)):
        if cache is None:
            monkeypatch.delenv(c3.NPY_CACHE_ENV, raising=False)
        else:
            monkeypatch.setenv(c3.NPY_CACHE_ENV, str(cache))
        assert train_det.main(args(tmp_path / name, 1, 1, workers)) == 0
        run = next((tmp_path / name / "luna16").iterdir())
        logs[name] = pd.read_csv(run / "train_log.csv")
    assert sorted(p.name for p in c3.npy_cache_dir(d).glob("*.npy")) == [f"scan{i}.npy" for i in range(5)]
    for k in ("train_loss", "val_cpm"):
        assert logs["npy0"][k].tolist() == pytest.approx(logs["npz"][k].tolist(), rel=1e-6, abs=1e-7)
    assert np.isfinite(logs["npy2"]["train_loss"]).all()
    # run đã lưu val_every 1, num_workers 2 → --resume với val_every 2, num_workers 0 được chấp nhận ([A])
    run = next((tmp_path / "npy2" / "luna16").iterdir())
    assert train_det.main(args(tmp_path / "npy2", 2, 2, 0) + ["--resume", "--run-name", run.name]) == 0
    assert pd.read_csv(run / "train_log.csv")["epoch"].tolist() == [1, 2]


def test_train_eval_export_pipeline(toy_detect_data, tmp_path, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from caafseg.bundle import verify_bundle

    from src.detect import eval_det, train_det

    d, split = toy_detect_data
    out = tmp_path / "exp"
    sets = ["--set", "model.channels=[8,16,16,32]", "--set", "model.blocks_per_stage=1", "--set", "data.patch_size=32",
            "--set", "data.num_workers=0", "--set", "train.progress_bar=false", "--set", "eval.sw_stride=16",
            "--set", "train.val_every=1", "--set", "train.warmup_epochs=0"]
    args = ["--config", str(BASELINE), "--data-dir", str(d), "--splits", str(split), "--out-dir", str(out),
            "--epochs", "2", "--batch-size", "2", "--grad-accum", "2", "--lr", "0.003", "--no-amp", *sets]
    assert train_det.main(args) == 0
    run = next((out / "luna16").iterdir())
    for f in ("config_resolved.yaml", "overrides.json", "commit.txt", "env.json", "train.log", "train_log.csv",
              "last.pt", "best.pt"):
        assert (run / f).is_file(), f
    log = pd.read_csv(run / "train_log.csv")
    assert log["epoch"].tolist() == [1, 2] and log["val_cpm"].notna().all() and np.isfinite(log["train_loss"]).all()
    # --resume chỉ cho đổi số epoch
    assert train_det.main(args[:args.index("--epochs") + 1] + ["3"] + args[args.index("--epochs") + 2:]
                          + ["--resume", "--run-name", run.name]) == 0
    assert pd.read_csv(run / "train_log.csv")["epoch"].tolist() == [1, 2, 3]
    with pytest.raises(SystemExit):
        train_det.main(args + ["--resume", "--run-name", run.name, "--set", "loss.lambda_siou=2.0"])
    # eval_det: val + test, thư mục kết quả đủ tệp
    assert eval_det.main(["--run-dir", str(run), "--data-dir", str(d), "--splits", str(split), "--ckpt", "best",
                          "--stride", "16", "--n-boot", "20"]) == 0
    for sp in ("val", "test"):
        ed = run / f"eval_det_luna16_{sp}_best"
        res = json.loads((ed / "results.json").read_text(encoding="utf-8"))
        assert 0.0 <= res["metrics"]["cpm"] <= 1.0 and len(res["metrics"]["sens_at_fps"]) == 7
        assert (ed / "froc.csv").is_file() and (ed / "per_nodule.csv").is_file() and (ed / "candidates.csv").is_file()
    # export: cổng parity + SHA256SUMS + thư mục bundle bất biến
    models = tmp_path / "models"
    rc = edb.main(["--run-dir", str(run), "--version", "1.0.0", "--out-dir", str(models), "--parity-data", str(d),
                   "--parity-n", "16", "--sw-stride-cpu", "64"])
    printed = capsys.readouterr().out
    assert rc == 0, printed
    bdir = models / "caafdet-luna16-scpm_baseline" / "1.0.0"
    for f in ("bundle.yaml", "model.onnx", "weights.pt", "config_resolved.yaml", "SHA256SUMS"):
        assert (bdir / f).is_file(), f
    assert verify_bundle(bdir) == {}
    meta = yaml.safe_load((bdir / "bundle.yaml").read_text(encoding="utf-8"))
    par = meta["runtime"]["parity"]
    assert meta["task"] == "detect" and meta["patch_size_3d"] == [32, 32, 32] and meta["sw_stride_cpu"] == 64
    assert par["passed"] and par["n_windows"] == 16 and par["max_abs_prob"] <= 1e-3
    assert par["max_abs_radius_cand_mm"] <= 5e-3 and par["topk_match_frac"] == 1.0 and par["n_nodule_windows"] == 6
    assert meta["postprocessing"]["default_score_thresh_source"] in (
        "fallback", "val FROC @ 1 FP/scan")
    assert edb.main(["--run-dir", str(run), "--version", "1.0.0", "--out-dir", str(models)]) == 1   # bất biến
    assert not [p for p in models.iterdir() if p.name.startswith(".")]                           # không rác tạm
    # --max-batches (smoke) và --overfit-steps của CLI
    base = ["--config", str(BASELINE), "--data-dir", str(d), "--splits", str(split), "--out-dir", str(out), *sets]
    assert train_det.main(base + ["--epochs", "1", "--max-batches", "1"]) == 0
    rc = train_det.main(base + ["--overfit-steps", "5", "--batch-size", "2"])
    ov = next((out / "luna16").glob("*__overfit")) / "overfit.json"
    res = json.loads(ov.read_text(encoding="utf-8"))
    assert rc == (0 if res["passed"] else 1) and len(res["center_errors_mm"]) == 2


@pytest.mark.parametrize("cfg_name", ["scpm_full_sioupp", "scpm_full_aug3d_cos", "scpm_official"])
def test_parity_two_level_head_coord_maps(cfg_name, toy_detect_data, tmp_path, capsys):
    """Cổng parity ONNX ↔ PyTorch cho mô hình D2 / D3 (`two_level_head + coord_maps`, 4 kênh vào, 6 đầu ra 24³ + 48³) và D4 (hai mức cùng
    bước lưới 2 → tên đầu ra không trùng)."""
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from caafseg.bundle import verify_bundle

    from src.detect import train_det

    d, split = toy_detect_data
    out = tmp_path / "exp"
    cfg_path = ROOT / "configs" / "detect" / f"{cfg_name}.yaml"
    sets = ["--set", "model.channels=[8,16,16,32]", "--set", "model.blocks_per_stage=1", "--set", "data.patch_size=32",
            "--set", "data.num_workers=0", "--set", "train.progress_bar=false", "--set", "eval.sw_stride=16",
            "--set", "train.val_every=1", "--set", "train.warmup_epochs=0"]
    args = ["--config", str(cfg_path), "--data-dir", str(d), "--splits", str(split), "--out-dir", str(out),
            "--epochs", "1", "--batch-size", "2", "--grad-accum", "1", "--lr", "0.003", "--no-amp", *sets]
    assert train_det.main(args) == 0
    run = next((out / "luna16").iterdir())
    models = tmp_path / "models"
    rc = edb.main(["--run-dir", str(run), "--version", "2.0.0", "--out-dir", str(models), "--parity-data", str(d),
                   "--parity-n", "16", "--sw-stride-cpu", "64"])
    printed = capsys.readouterr().out
    assert rc == 0, printed
    bdir = models / f"caafdet-luna16-{cfg_name}" / "2.0.0"
    assert verify_bundle(bdir) == {}
    meta = yaml.safe_load((bdir / "bundle.yaml").read_text(encoding="utf-8"))
    par = meta["runtime"]["parity"]
    assert meta["in_channels"] == 4 and par["passed"] and par["n_windows"] == 16
    assert par["max_abs_prob"] <= 1e-3 and par["max_abs_radius_cand_mm"] <= 5e-3 and par["topk_match_frac"] == 1.0
    import onnx

    names = [o.name for o in onnx.load(str(bdir / "model.onnx")).graph.output]
    assert len(set(names)) == 6 and meta["model"]["two_level_head"] is True
    assert names == [o["name"] for o in meta["interface"]["outputs"]]
    assert meta["strides"] == ([2, 2] if cfg_name == "scpm_official" else [4, 2])


def test_det_queue_is_torch_free_and_bundle_paths(tmp_path):
    """`src.detect.det_queue` (hàng đợi notebook 14) không import torch / onnx ở cấp module; đường bundle = export."""
    from src.detect import det_queue as Q

    tree = ast.parse((ROOT / "src" / "detect" / "det_queue.py").read_text(encoding="utf-8"))
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = {x.name for n in top for x in n.names} | {n.module for n in top if isinstance(n, ast.ImportFrom)}
    assert not any(str(n).startswith(("torch", "onnx", "src.detect.model")) for n in names)
    run = tmp_path / "exp" / "lidc" / "scpm_full_sioupp_s42"
    run.mkdir(parents=True)
    assert Q.bundle_dir(tmp_path / "models", run, "2.0.0") == tmp_path / "models" / "caafdet-lidc-scpm_full_sioupp" / "2.0.0"
    assert Q.bundle_dir("m", run, "2.0.0", "caafdet-x") == Path("m") / "caafdet-x" / "2.0.0"


# ---------------------------------------------------------------------------
# Mã đóng băng v3.3-phase8-freeze
# ---------------------------------------------------------------------------
FROZEN = ["src/models", "src/losses", "src/data/ct_utils.py", "src/data/preprocess_lidc.py",
          "src/data/preprocess_luna16.py", "src/data/pack_h5.py", "src/data/dataset.py", "src/train.py",
          "src/evaluate.py", "src/metrics.py"]
# Mô hình Phase 20 nằm cạnh các tệp đóng băng nhưng là tệp mới (SPECS §20.4); mọi tệp mới khác vẫn bị chặn
NEW_FILES_ALLOWED = {"src/models/rgsn_caaf.py"}


def _git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=60)


def test_frozen_files_unchanged_since_phase8_tag():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("không có git")
    tag = "v3.3-phase8-freeze"
    if _git("rev-parse", "--verify", "--quiet", f"{tag}^{{commit}}").returncode != 0:
        pytest.skip(f"repo không có tag {tag}")
    configs = [ln for ln in _git("ls-tree", "--name-only", tag, "configs/").stdout.splitlines() if ln.endswith(".yaml")]
    assert configs, "tag không có configs/*.yaml"
    paths = FROZEN + configs
    allow = [f":(exclude){f}" for f in sorted(NEW_FILES_ALLOWED)]
    assert _git("ls-tree", "-r", "--name-only", tag, "--", *sorted(NEW_FILES_ALLOWED)).stdout == ""   # đúng là tệp mới
    diff = _git("diff", "--numstat", tag, "--", *paths, *allow)
    assert diff.returncode == 0 and diff.stdout.strip() == "", f"tệp đóng băng bị sửa:\n{diff.stdout}"
    untracked = _git("ls-files", "--others", "--exclude-standard", "--", "src/models", "src/losses", *allow).stdout.strip()
    assert untracked == "", f"tệp mới trong thư mục đóng băng:\n{untracked}"
