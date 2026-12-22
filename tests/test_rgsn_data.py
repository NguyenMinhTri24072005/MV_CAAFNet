"""Kiểm thử Phase 20A — lõi lấy mẫu 2.5D, nhãn đa bác sĩ, tiền xử lý và đóng gói (`src.rgsn`, SPECS §20.2–20.4).

Chạy Local, không cần torch. Phần đầu-cuối dùng lại CT DICOM / `.mhd` / DICOM-SEG tổng hợp của `test_data.py`.
"""
from __future__ import annotations

import ast
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from test_data import DATA_CFG, UID_A1, index_dir, lidc_out, luna_out, raw  # noqa: F401 — fixture dùng chung

from src.data import preprocess_lidc
from src.data.ct_utils import crop_patch, window_hu
from src.data.pack_h5 import verify_manifest
from src.rgsn import pack_25d, preprocess_25d as P
from src.rgsn import sampling_25d as S
from src.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Hộp cắt & lấy mẫu
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("r, side", [(1.0, 24.0), (4.8, 24.0), (5.0, 25.0), (10.0, 50.0), (19.2, 96.0), (40.0, 96.0)])
def test_crop_side_formula(r, side):
    assert S.crop_side_mm(r) == pytest.approx(side)


@pytest.mark.parametrize("r", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_radius_rejected(r):
    with pytest.raises(ValueError):
        S.crop_side_mm(r)


def test_grid_is_cell_centred_in_mm():
    box = S.make_box(100.3, 80.7, (0.7, 0.5), 10.0)
    ys, xs = box.grid_px()
    for c, s, g in ((100.3, 0.7, ys), (80.7, 0.5, xs)):
        mm = (g - c) * s
        assert mm[0] == pytest.approx(-25 + 25 / 64) and mm[-1] == pytest.approx(25 - 25 / 64)
        assert np.allclose(np.diff(mm), 50 / 64)


def test_bilinear_reproduces_linear_field_and_window():
    """Trường HU tuyến tính theo mm phải được tái tạo chính xác, kể cả spacing dị hướng."""
    sy, sx = 0.8, 0.6
    yy, xx = np.mgrid[:200, :220]
    hu = (-600 + 4.0 * yy * sy - 3.0 * xx * sx).astype(np.float64)
    box = S.make_box(90.25, 110.5, (sy, sx), 8.0)
    out = S.sample_stack(np.stack([hu, hu + 10, hu + 20]), box)
    ys, xs = box.grid_px()
    ref = -600 + 4.0 * ys[:, None] * sy - 3.0 * xs[None, :] * sx
    assert out.shape == (3, 64, 64) and out.dtype == np.float32
    for c in range(3):
        assert np.allclose(out[c], window_hu(ref + 10 * c), atol=1e-6)


def test_padding_floor_and_clip():
    hu = np.full((3, 40, 40), 700, np.int16)
    hu[:, :, 20:] = -3024
    out = S.sample_stack(hu, S.make_box(0, 0, (1.0, 1.0), 10.0))
    assert out[:, 0, 0].max() == 0.0                      # ngoài ảnh = −1000 HU
    assert out[1, 40, 40] == 1.0                          # trên +400 HU bị kẹp
    assert S.sample_stack(hu, S.make_box(20, 30, (1.0, 1.0), 4.0))[:, :, 32:].max() == 0.0   # −3024 → −1000, không kéo nội suy


def test_fixed_branch_is_bit_exact_with_v1_patch():
    rng = np.random.default_rng(0)
    vol = rng.integers(-3000, 1500, (5, 90, 100)).astype(np.int16)
    for cy, cx in ((45.4, 50.6), (3.0, 97.0)):
        out = S.sample_slices(vol, 0, S.make_box(cy, cx, (0.7, 0.7), None))
        for c, z in enumerate((0, 0, 1)):                 # z = 0: lát z−1 bị kẹp về 0
            patch = crop_patch(np.maximum(vol[z], -1000), round(cy), round(cx), 64, -1000)
            assert np.array_equal(out[c], window_hu(patch))


def test_stack_indices_clamped():
    assert S.stack_indices(0, 9) == (0, 0, 1) and S.stack_indices(8, 9) == (7, 8, 8) and S.stack_indices(4, 9) == (3, 4, 5)
    with pytest.raises(IndexError):
        S.stack_indices(9, 9)


def disk(shape, cy, cx, r_mm, sy, sx):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return ((((yy - cy) * sy) ** 2 + ((xx - cx) * sx) ** 2) <= r_mm ** 2).astype(np.uint8)


@pytest.mark.parametrize("spacing", [(0.5, 0.5), (0.7, 0.7), (0.95, 0.95), (0.8, 0.6)])
@pytest.mark.parametrize("r, floor", [(1.5, 1.0), (2.5, 1.0), (4.0, 1.0), (7.0, 0.985), (15.0, 0.97), (24.0, 0.97)])
def test_roundtrip_dice_ceiling(spacing, r, floor):
    """Trần Dice khứ hồi (Phép đo 1): nốt < 10 mm không mất pixel nào, nốt lớn vẫn ≥ 97%."""
    sy, sx = spacing
    cy, cx = 150.37, 149.81
    m = disk((300, 300), cy, cx, r, sy, sx)
    rec = S.roundtrip_mask(m, S.make_box(cy, cx, spacing, r))
    assert 2 * (m & rec).sum() / (m.sum() + rec.sum()) >= floor


def test_paste_prob_geometry():
    box = S.make_box(50.2, 60.8, (0.7, 0.9), 6.0)          # L = 30 mm
    out = S.paste_prob(np.ones((64, 64)), box, (120, 130))
    ys, xs = np.nonzero(out)
    assert np.allclose(out[out > 0], 1.0)
    assert (np.abs((ys - 50.2) * 0.7) <= 15).all() and (np.abs((xs - 60.8) * 0.9) <= 15).all()
    assert len(ys) == (np.abs((np.arange(120) - 50.2) * 0.7) <= 15).sum() * (np.abs((np.arange(130) - 60.8) * 0.9) <= 15).sum()
    ramp = np.tile((np.arange(64) + 0.5) / 64, (64, 1)).T  # xác suất tăng tuyến tính theo y (mm)
    got = S.paste_prob(ramp, box, (120, 130))[40:61, 60]
    assert np.allclose(got, ((np.arange(40, 61) - 50.2) * 0.7 + 15) / 30, atol=1e-6)


def test_paste_prob_fixed_branch_and_image_border():
    p = np.random.default_rng(1).random((64, 64)).astype(np.float32)
    out = S.paste_prob(p, S.make_box(10, 95, (0.7, 0.7), None), (100, 100))
    assert np.array_equal(out[:42, 63:], p[22:, :37]) and out[42:].max() == 0
    near = S.paste_prob(p, S.make_box(2.0, 98.0, (0.7, 0.7), 10.0), (100, 100))
    assert near.shape == (100, 100) and near[0, 99] > 0


# ---------------------------------------------------------------------------
# Kênh tiên nghiệm
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("r", [2.0, 6.0, 15.0])
@pytest.mark.parametrize("dz", [0.0, -3.0, 7.9, 8.1, 40.0])
def test_prior_matches_formula(r, dz):
    box = S.make_box(50.3, 40.6, (0.7, 0.8), r)
    p = S.gaussian_prior(box, r, dz)
    side = S.crop_side_mm(r)
    for i in range(0, 64, 7):
        for j in range(0, 64, 7):
            dy, dx = ((i + 0.5) / 64 - 0.5) * side, ((j + 0.5) / 64 - 0.5) * side
            d = math.hypot(dy, dx)
            ref = max(math.exp(-d * d / (2 * r * r) - dz * dz / (2 * r * r)),
                      0.10 if abs(dz) <= 2 * r + 4 and d <= 1.5 * r else 0.0)
            assert p[i, j] == pytest.approx(ref, abs=1e-6)
    assert p.dtype == np.float32 and 0 <= p.min() and p.max() <= 1


def test_prior_floor_holds_until_propagation_ceiling():
    r = 3.0
    box = S.make_box(0, 0, (0.7, 0.7), r)
    inside, outside = S.gaussian_prior(box, r, 10.0), S.gaussian_prior(box, r, 10.01)      # trần 2·3 + 4 = 10 mm
    assert inside[31:33, 31:33].min() == pytest.approx(0.10) and outside.max() < 0.01
    assert S.max_half_extent_mm(r) == 10.0


def test_prior_is_zero_without_radius():
    assert not S.gaussian_prior(S.make_box(10, 10, (0.7, 0.7), None), None, 0.0).any()


# ---------------------------------------------------------------------------
# Nhãn đa bác sĩ
# ---------------------------------------------------------------------------
def test_soft_target_values_and_threshold_invariance():
    # Theo công thức §20.4: R = 4, v = 1 → 0,5 + (1 − 2 + 0,5)/5 = 0,40
    assert np.allclose(S.soft_target(np.arange(5), 4), [0, 0.40, 0.60, 0.80, 1])
    assert np.allclose(S.soft_target(np.arange(4), 3), [0, 0.375, 0.625, 1])
    for r in (1, 2, 3, 4):
        v = np.arange(r + 1)
        assert np.array_equal(S.soft_target(v, r) > 0.5, v >= math.ceil(r / 2))
        assert np.array_equal(S.consensus_mask(v, r), v >= preprocess_lidc.consensus_threshold(r, 0.5))
    for r in (1, 2):
        assert set(np.unique(S.soft_target(np.arange(r + 1), r))) == {0.0, 1.0}


@pytest.mark.parametrize("votes, r", [([0, 1], 5), ([0, 1], 0), ([0, 4], 3)])
def test_soft_target_rejects_merged_clusters_and_bad_votes(votes, r):
    with pytest.raises(ValueError):
        S.soft_target(np.array(votes), r)


@pytest.mark.parametrize("r_hat", [None, 3.0, 9.0, 25.0])
def test_sampled_votes_agree_with_sampled_consensus(r_hat):
    """Lấy mẫu phiếu rồi lấy ngưỡng = lấy ngưỡng rồi lấy mẫu, ở mọi mức; đích mềm vì vậy vẫn căn 0,5."""
    rng = np.random.default_rng(3)
    votes = sum(disk((200, 200), 100 + rng.normal(0, 3), 100 + rng.normal(0, 3), 7 + i, 0.7, 0.7) for i in range(4))
    box = S.make_box(100.4, 99.7, (0.7, 0.7), r_hat)
    v = S.sample_votes(votes, 4, box)
    for k in range(1, 5):
        assert np.array_equal(v >= k, S.sample_mask(votes >= k, box) > 0)
    assert np.array_equal(S.soft_target(v, 4) > 0.5, S.sample_mask(S.consensus_mask(votes, 4), box) > 0)


# ---------------------------------------------------------------------------
# Mô hình nhiễu
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("d, mu", [(5.0, 0.037), (6.0, 0.037), (8.0, -0.007), (10.5, -0.039), (20.0, -0.039), (25.0, -0.082)])
def test_radius_noise_distribution(d, mu):
    rng = np.random.default_rng(0)
    eps = np.log([S.noisy_radius(d / 2, rng) / (d / 2) for _ in range(20000)])
    assert np.median(eps) == pytest.approx(mu, abs=0.004)
    var = 0.95 * (0.12 ** 2 + mu ** 2) + 0.05 * 0.25 ** 2 - (0.95 * mu) ** 2
    assert eps.std() == pytest.approx(math.sqrt(var), rel=0.03)


def test_center_noise_distribution():
    rng = np.random.default_rng(0)
    d = np.stack([S.center_noise_mm(10.0, rng) for _ in range(20000)])
    assert np.allclose(d.std(axis=0), 0.95, rtol=0.03) and np.allclose(d.mean(axis=0), 0, atol=0.03)


# ---------------------------------------------------------------------------
# Split & chỉ mục
# ---------------------------------------------------------------------------
def write_split_json(path: Path, **lists) -> Path:
    path.write_text(json.dumps({"mode": "patient", "train": [], "val": [], "test": [], "dropped": [], **lists}), "utf-8")
    return path


def test_split_lock_rejects_patient_overlap_and_slice_mode(tmp_path):
    a, b = "LIDC-IDRI-0001_s00_n00_z001", "LIDC-IDRI-0001_s01_n00_z001"
    with pytest.raises(ValueError, match="nằm ở cả"):
        P.load_split_lock(write_split_json(tmp_path / "x.json", train=[a], test=[b]))
    with pytest.raises(ValueError, match="theo bệnh nhân"):
        P.load_split_lock(write_split_json(tmp_path / "y.json", train=[a], mode="slice"))


@pytest.mark.parametrize("sy, sx", [(0.46, 0.46), (0.7, 0.7), (0.977, 0.977), (0.8, 0.6), (0.5, 0.5)])
def test_crop_window_is_at_least_112_mm(sy, sx):
    s = P.crop_size_px(sy, sx)
    assert s % 2 == 0 and s * min(sy, sx) >= 112 - 1e-6 and (s - 2) * min(sy, sx) < 112


REAL = {"luna16": (11, 153), "lidc": (14, 173)}


@pytest.mark.parametrize("ds", list(REAL))
def test_real_index_split_and_merged_clusters(ds, tmp_path):
    """Trên chỉ mục thật: 0 bệnh nhân trùng giữa ba tập, đúng số cụm `R > 4` của SPECS §20.2 (không mở CT)."""
    split, seg = ROOT / "data" / "splits" / f"{ds}.json", ROOT / "data" / "index" / "seg_index.csv"
    if not (split.exists() and seg.exists()):
        pytest.skip("không có data/index hoặc data/splits (gitignore)")
    lock = P.load_split_lock(split)
    if ds == "luna16":                                     # annotations.csv nằm ở ổ dữ liệu gốc, ở đây không cần nội dung
        pd.DataFrame(columns=["seriesuid", "coordX", "coordY", "coordZ", "diameter_mm"]).to_csv(
            tmp_path / "annotations.csv", index=False)
    jobs = P.build_jobs(ds, tmp_path, tmp_path, seg.parent, lock, tmp_path, load_config(DATA_CFG))
    exc = [e for j in jobs for e in P.excluded_nodules(j)]
    assert (len(exc), sum(e["n_patches"] for e in exc)) == REAL[ds]
    pats = {s: {j["patient_id"] for j in jobs if j["split"] == s} for s in P.SPLITS}
    assert not (pats["train"] & pats["val"] or pats["train"] & pats["test"] or pats["val"] & pats["test"])
    assert sum(map(len, pats.values())) == len(lock.split_of_patient)


# ---------------------------------------------------------------------------
# Đầu-cuối trên DICOM / .mhd tổng hợp
# ---------------------------------------------------------------------------
def run_25d(ds, raw, index, interim, out: Path, extra=()):  # noqa: F811
    ids = pd.read_csv(interim / "patches.csv", dtype=str)["patch_id"].tolist()
    split = write_split_json(out / f"{ds}.json", train=ids)
    ct = raw["luna"] if ds == "luna16" else raw["lidc"]
    code = P.main(["--dataset", ds, "--raw-dir", str(ct), "--lidc-dir", str(raw["lidc"]), "--index-dir", str(index),
                   "--splits", str(split), "--out-dir", str(out / "int"), "--config", str(DATA_CFG), "--workers", "1", *extra])
    return code, split


@pytest.mark.parametrize("ds", ["lidc", "luna16"])
def test_end_to_end_matches_phase5(ds, raw, index_dir, lidc_out, luna_out, tmp_path):  # noqa: F811
    interim = lidc_out if ds == "lidc" else luna_out
    code, split = run_25d(ds, raw, index_dir, interim, tmp_path)
    assert code == 0
    m = pack_25d.pack(tmp_path / "int", split, tmp_path / "proc", tmp_path / "qc", interim)
    n = len(pd.read_csv(interim / "patches.csv"))
    assert m["summary"]["complete"] and m["qc"]["reference_phase5"] == {
        "dir": str(interim), "n_compared": n, "n_bit_exact": n, "all_ok": True}
    assert (tmp_path / "qc" / f"{ds}_samples.png").stat().st_size > 10_000
    assert verify_manifest(tmp_path / "proc") == {}

    with h5py.File(tmp_path / "proc" / "train.h5") as h5:
        idx = pack_25d.read_index(h5)
        assert idx["patch_id"].tolist() == sorted(idx["patch_id"])
        for row in idx.itertuples(index=False):
            b = pack_25d.read_block(h5, row.nodule_id)
            z_nod = len(b["votes"])
            assert b["hu"].shape == (z_nod + 2, row.s_crop, row.s_crop) and row.s_crop == 160
            assert row.dz_mm == pytest.approx((row.z - row.cz_3d) * row.sz)
            assert S.consensus_mask(b["votes"][row.local_k], row.num_raters).sum() == row.area_px
            if row.series_uid == UID_A1:                   # chồng 3 lát đúng (z−1, z, z+1) của CT gốc
                vol = np.maximum(raw["vol_a1"], -1000)
                y, x = -row.crop_y0, -row.crop_x0
                got = b["hu"][row.local_k:row.local_k + 3, y:y + 48, x:x + 48]
                assert np.array_equal(got, vol[list(S.stack_indices(row.z, len(vol)))])
        assert h5["nodules"][idx["nodule_id"][0]]["hu"].compression_opts == 4
    if ds == "lidc":
        a1 = idx[(idx["series_uid"] == UID_A1) & (idx["nodule_idx"] == 0)].iloc[0]
        assert a1["num_raters"] == 3 and a1["r_gt_mm"] == pytest.approx(a1["diameter_3d_mm"] / 2)
    else:
        assert np.allclose(idx["r_gt_mm"], 3.0)            # annotations.csv: d = 6 mm

    (tmp_path / "proc" / "val.h5").write_bytes(b"hong")
    assert "val.h5" in verify_manifest(tmp_path / "proc")


def test_resume_and_stale_split_are_detected(raw, index_dir, lidc_out, tmp_path, capsys):  # noqa: F811
    assert run_25d("lidc", raw, index_dir, lidc_out, tmp_path)[0] == 0
    stamp = (tmp_path / "int" / "by_scan" / UID_A1 / "blocks.npz").stat().st_mtime_ns
    assert run_25d("lidc", raw, index_dir, lidc_out, tmp_path)[0] == 0
    assert "0 scan mới, 2 đã có _DONE" in capsys.readouterr().out
    assert (tmp_path / "int" / "by_scan" / UID_A1 / "blocks.npz").stat().st_mtime_ns == stamp
    ids = pd.read_csv(lidc_out / "patches.csv", dtype=str)["patch_id"].tolist()
    other = write_split_json(tmp_path / "lidc.json", train=ids[:-1], dropped=ids[-1:])
    with pytest.raises(RuntimeError, match="split hoặc phiên bản mã khác"):
        P.merge_index(tmp_path / "int", P.load_split_lock(other))


def test_limit_requires_allow_partial(raw, index_dir, lidc_out, tmp_path):  # noqa: F811
    code, split = run_25d("lidc", raw, index_dir, lidc_out, tmp_path, ("--limit", "1"))
    assert code == 0
    with pytest.raises(RuntimeError, match="--allow-partial"):
        pack_25d.pack(tmp_path / "int", split, tmp_path / "proc")
    assert pack_25d.pack(tmp_path / "int", split, tmp_path / "proc", allow_partial=True)["summary"]["complete"] is False


def test_split_mismatch_is_an_error(raw, index_dir, lidc_out, tmp_path):  # noqa: F811
    """Split thiếu một lát dương mà không khai báo `dropped` → scan đó báo lỗi, không ghi kết quả."""
    fake = tmp_path / "interim"
    fake.mkdir()
    df = pd.read_csv(lidc_out / "patches.csv", dtype=str)
    df[df["patch_id"] != df["patch_id"].iloc[0]].to_csv(fake / "patches.csv", index=False)
    assert run_25d("lidc", raw, index_dir, fake, tmp_path)[0] == 1
    assert "split_mismatch" in (tmp_path / "int" / "errors.csv").read_text("utf-8")


def test_merged_cluster_is_excluded_and_listed(raw, index_dir, tmp_path, monkeypatch):  # noqa: F811
    """Cụm có 5 bác sĩ bị loại khỏi dữ liệu nhưng vẫn nằm trong `other`; scan chỉ còn cụm loại thì không mở CT."""
    idx = tmp_path / "index"
    shutil.copytree(index_dir, idx)
    seg = pd.read_csv(idx / "seg_index.csv", dtype=str)
    a1 = seg[(seg["ref_series_uid"] == UID_A1) & (seg["nodule_key"] == "Nodule 1")]
    pd.concat([seg, a1.iloc[:2]]).to_csv(idx / "seg_index.csv", index=False)          # 3 → 5 bác sĩ
    interim = tmp_path / "phase5"
    assert preprocess_lidc.main(["--raw-dir", str(raw["lidc"]), "--index-dir", str(idx), "--out-dir", str(interim),
                                 "--config", str(DATA_CFG), "--workers", "1"]) == 0
    code, split = run_25d("lidc", raw, idx, interim, tmp_path)
    s = json.loads((tmp_path / "int" / "preprocess_25d_summary.json").read_text("utf-8"))
    exc = s["excluded_r_gt_4"]
    assert code == 0 and s["complete"] and exc["n_clusters"] == 1
    assert exc["clusters"][0]["num_raters"] == 5 and exc["clusters"][0]["nodule_id"] == "LIDC-IDRI-0001_s00_n00"
    index = pd.read_csv(tmp_path / "int" / "index.csv")
    assert "LIDC-IDRI-0001_s00_n00" not in set(index["nodule_id"]) and index["num_raters"].max() <= 4
    assert pack_25d.pack(tmp_path / "int", split, tmp_path / "proc", tmp_path / "qc", interim)["qc"][
        "reference_phase5"]["all_ok"]

    job = next(j for j in P.build_jobs("lidc", raw["lidc"], raw["lidc"], idx, P.load_split_lock(split), tmp_path / "o",
                                       load_config(DATA_CFG)) if j["series_uid"] == UID_A1)
    monkeypatch.setattr(P, "read_scan", lambda job: pytest.fail("không được mở CT"))
    out = P.process_scan({**job, "wanted": {0: job["wanted"][0]}})
    assert out["ct_opened"] is False and out["n_patches"] == 0 and len(out["excluded"]) == 1


# ---------------------------------------------------------------------------
# Ràng buộc mã
# ---------------------------------------------------------------------------
DATA_MODULES = ("__init__", "sampling_25d", "preprocess_25d", "pack_25d", "eval_internal_click")


def test_rgsn_has_no_torch_and_sampling_needs_only_ct_utils():
    """Đường dữ liệu và lõi lấy mẫu (được chép vào image backend) không chạm torch, kể cả import lười."""
    for f in (ROOT / "src" / "rgsn" / f"{m}.py" for m in DATA_MODULES):
        names = [a.name for n in ast.walk(ast.parse(f.read_text("utf-8"))) if isinstance(n, ast.Import) for a in n.names]
        names += [n.module or "" for n in ast.walk(ast.parse(f.read_text("utf-8"))) if isinstance(n, ast.ImportFrom)]
        assert not [n for n in names if n.split(".")[0] == "torch" or n.startswith(("src.models", "src.losses"))], f.name
    code = ("import sys, src.rgsn.sampling_25d; "
            "print(sorted(m for m in sys.modules if m.startswith('src.') or m in ('torch', 'pandas', 'h5py', 'pydicom')))")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.stdout.strip() == "['src.data', 'src.data.ct_utils', 'src.rgsn', 'src.rgsn.sampling_25d']", r.stderr
