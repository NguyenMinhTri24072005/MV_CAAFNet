"""Kiểm thử Phase 20B — mô hình, dataset, huấn luyện, chấm, xuất bundle v2 và notebook 16 (SPECS §20.3–20.6).

Phần NumPy chạy ở `.venv` gốc. Nhánh torch / ONNX tự bỏ qua khi thiếu thư viện; chạy đủ bằng
`uv run --with torch --with onnx --with onnxruntime pytest tests/test_rgsn_model.py`, hoặc trên Colab.
"""
from __future__ import annotations

import ast
import copy
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from rgsn_helpers import make_nodule, write_dataset, write_h5
from scipy import ndimage

from src.data.ct_utils import crop_patch, window_hu
from src.rgsn import dataset_25d as D
from src.rgsn import sampling_25d as S
from src.utils import load_config

ROOT = Path(__file__).resolve().parents[1]
CFG_DIR = ROOT / "configs" / "rgsn"
LADDER = {   # tên config → (in_channels, mid_attn, scale_norm, prior, soft_target), SPECS §20.6
    "a1_fast_25d": (3, "caaf", False, False, False),
    "a2_scale_norm": (3, "caaf", True, False, False),
    "a3_gauss_prior": (4, "caaf", True, True, False),
    "a3_se_only": (4, "se", True, True, False),
    "a4_spatial_gate": (4, "spatial_gate", True, True, False),
    "a5_soft_rater": (4, "caaf", True, True, True),
}


def cfg_of(name: str, **data) -> dict:
    c = load_config(CFG_DIR / f"{name}.yaml")
    c["dataset"] = "luna16"
    c["data"].update(data)
    return c


@pytest.fixture(scope="module")
def data_root(tmp_path_factory) -> Path:
    return write_dataset(tmp_path_factory.mktemp("d25"))


@pytest.fixture(scope="module")
def train_h5(data_root) -> Path:
    return data_root / "luna16" / "train.h5"


# ---------------------------------------------------------------------------
# Cấu hình
# ---------------------------------------------------------------------------
def test_ladder_configs_match_spec():
    assert {p.stem for p in CFG_DIR.glob("a*.yaml")} == set(LADDER)
    for name, want in LADDER.items():
        c = cfg_of(name)
        d, m, t = c["data"], c["model"], c["train"]
        assert (m["in_channels"], m["mid_attn"], d["scale_norm"], d["prior"], c["loss"]["soft_target"]) == want, name
        assert (t["epochs"], t["batch_size"], t["optimizer"]["name"], t["optimizer"]["lr"]) == (100, 16, "adamw", 1e-4)
        assert t["scheduler"]["name"] == "cosine" and d["augment"] is True and c["eval"]["ckpt"] == "best"
        lo = c["loss"]
        assert (lo["name"], lo["hausdorff_mode"], lo["bce_weight"], lo["boundary_warmup_epochs"]) == (
            "dice+hausdorff", "karimi_sq", 0.2, 5)
        assert d["prior_dropout"] == 0.30 and d["fixed_jitter_px"] == 6
        D.check_data_cfg(c)


def test_yaml_noise_equals_locked_noise_model():
    """Bảng nhiễu trong YAML cho đúng từng bit kết quả của `sampling_25d` (Phép đo 2)."""
    nm = D.NoiseModel.from_cfg(cfg_of("a2_scale_norm")["data"]["noise"])
    a, b = np.random.default_rng(5), np.random.default_rng(5)
    for r in (1.7, 3.0, 4.2, 5.0, 8.0, 10.0, 14.0):
        for _ in range(40):
            assert nm.radius(r, a) == S.noisy_radius(r, b)
            assert np.array_equal(nm.center_mm(r, a), S.center_noise_mm(r, b))


@pytest.mark.parametrize("name, sect, key, value", [
    ("a3_gauss_prior", "model", "in_channels", 3), ("a1_fast_25d", "model", "in_channels", 1),
    ("a2_scale_norm", "data", "prior_dropout", 1.5), ("a2_scale_norm", "data", "other_nodules", "bo_qua"),
    ("a2_scale_norm", "data", "patch_size", 96)])
def test_invalid_data_config_rejected(name, sect, key, value):
    c = cfg_of(name)
    c[sect][key] = value
    with pytest.raises(ValueError):
        D.check_data_cfg(c)


def test_noise_bins_must_cover_every_diameter():
    n = cfg_of("a2_scale_norm")["data"]["noise"]
    for bins in ([[6.0, 0.0], [10.0, 0.0]], [[10.0, 0.0], [6.0, 0.0], [math.inf, 0.0]]):
        with pytest.raises(ValueError):
            D.NoiseModel.from_cfg({**n, "radius_mu_bins": bins})


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def test_a1_is_fixed_crop_bit_exact_with_v1_patch(train_h5):
    """A1: mọi mẫu cắt 64×64 px gốc, lát giữa trùng từng bit phép cắt + cửa sổ HU của `v1.0.0`; dịch tâm nguyên ≤ 6 px."""
    ds = D.Nodule25DDataset(train_h5, cfg_of("a1_fast_25d", augment=False), train=True)
    shifts = []
    for i, row in enumerate(ds.rows):
        dr, a = ds.draw(i), ds.arrays(i)
        assert not dr.guided and dr.r_hat is None and dr.box.fixed and a["image"].shape == (3, 64, 64)
        cy, cx = dr.box.center_px
        shifts.append((cy + row.crop_y0 - round(row.cy_3d), cx + row.crop_x0 - round(row.cx_3d)))
        hu = ds.blocks[row.nodule_id]["hu"][row.local_k:row.local_k + 3]
        for c in range(3):
            assert np.array_equal(a["image"][c], window_hu(crop_patch(np.maximum(hu[c], -1000), cy, cx, 64, -1000)))
    shifts = np.array(shifts)
    assert np.abs(shifts).max() <= 6 and len(np.unique(shifts, axis=0)) > 8


def test_guided_branch_frequency_and_channels(train_h5):
    ds = D.Nodule25DDataset(train_h5, cfg_of("a3_gauss_prior"), train=True)
    n_guided, n = 0, 0
    for ep in range(1, 31):
        ds.set_epoch(ep)
        for i in range(len(ds)):
            dr = ds.draw(i)
            n_guided, n = n_guided + dr.guided, n + 1
            assert (dr.box.side_mm == S.crop_side_mm(dr.r_hat)) if dr.guided else dr.box.fixed
    assert n_guided / n == pytest.approx(0.70, abs=0.05)
    ds.set_epoch(1)
    for i in range(len(ds)):
        dr, img = ds.draw(i), ds.arrays(i)["image"]
        assert img.shape == (4, 64, 64) and img.dtype == np.float32 and 0 <= img.min() and img.max() <= 1
        assert (img[3].max() > 0.05) == dr.guided or (dr.guided and abs(dr.dz_mm) > S.max_half_extent_mm(dr.r_hat))


def test_a2_uses_radius_without_prior_and_four_channel_variant_is_zero(train_h5):
    three = D.Nodule25DDataset(train_h5, cfg_of("a2_scale_norm"), branch="guided")
    c4 = cfg_of("a2_scale_norm")
    c4["model"]["in_channels"] = 4
    four = D.Nodule25DDataset(train_h5, c4, branch="guided")
    for i in range(0, len(three), 5):
        a, b = three.arrays(i)["image"], four.arrays(i)["image"]
        assert three.draw(i).guided and a.shape[0] == 3 and np.array_equal(a, b[:3]) and not b[3].any()


def test_val_draws_do_not_depend_on_epoch_seed_or_config(data_root):
    """Đường cong val mượt và ba seed được chấm trên cùng dữ liệu."""
    path = data_root / "luna16" / "val.h5"
    base = D.Nodule25DDataset(path, cfg_of("a3_gauss_prior"))
    other = cfg_of("a4_spatial_gate")
    other["seed"] = 7
    ds2 = D.Nodule25DDataset(path, other)
    ds2.set_epoch(33)
    for i in range(len(base)):
        a, b = base.arrays(i), ds2.arrays(i)
        assert a.pop("draw") == b.pop("draw") and all(np.array_equal(a[k], b[k]) for k in a)
    assert 0 < sum(base.draw(i).guided for i in range(len(base))) < len(base)
    g = D.Nodule25DDataset(path, cfg_of("a3_gauss_prior"), branch="guided")
    for i in range(len(base)):                                 # chế độ chấm `guided` dùng đúng r̃ của val lúc huấn luyện
        assert not base.draw(i).guided or base.draw(i) == g.draw(i)


def test_d4_is_applied_consistently(train_h5):
    """Ảnh, P, mask, đích mềm và EDT của mẫu có D4 đều bằng phép D4 của mẫu không D4; `dist` là EDT của chính `mask`."""
    aug = D.Nodule25DDataset(train_h5, cfg_of("a5_soft_rater"), train=True)
    raw = D.Nodule25DDataset(train_h5, cfg_of("a5_soft_rater", augment=False), train=True)
    ops = set()
    for i in range(len(aug)):
        a, b, op = aug.arrays(i), raw.arrays(i), aug.draw(i).op
        ops.add(op)
        for k in ("image", "mask", "target", "dist"):
            assert np.array_equal(a[k], D.d4_transform(b[k], op)), (k, op)
        if a["mask"].any():
            assert np.allclose(a["dist"][0], ndimage.distance_transform_edt(a["mask"][0] == 0), atol=1e-5)
    assert len(ops) >= 5


def test_soft_target_threshold_matches_binary_mask(train_h5):
    soft = D.Nodule25DDataset(train_h5, cfg_of("a5_soft_rater"), branch="guided")
    hard = D.Nodule25DDataset(train_h5, cfg_of("a3_gauss_prior"), branch="guided")
    seen = set()
    for i, row in enumerate(soft.rows):
        s, h = soft.arrays(i), hard.arrays(i)
        assert np.array_equal(s["mask"], h["mask"]) and np.array_equal(h["target"], h["mask"])
        assert np.array_equal(s["target"] > 0.5, s["mask"] > 0)
        if row.num_raters >= 3:
            seen |= set(np.round(np.unique(s["target"]).astype(np.float64), 3))
    assert {0.0, 0.4, 0.6, 0.8, 1.0, 0.375, 0.625} <= seen


def test_other_nodule_policy(tmp_path):
    p = tmp_path / "t.h5"
    write_h5(p, [make_nodule(1, 5.0, with_other=True)])
    pos = D.Nodule25DDataset(p, cfg_of("a1_fast_25d"))
    neg = D.Nodule25DDataset(p, cfg_of("a1_fast_25d", other_nodules="background"))
    i = len(pos) // 2
    extra = pos.arrays(i)["mask"] - neg.arrays(i)["mask"]
    assert extra.min() == 0 and extra.sum() > 10
    gt, other = pos.native_gt(i)
    assert gt.any() and other.any() and not (gt & other).any()


def test_native_dice_counts_target_outside_box_and_ignores_other(tmp_path):
    from src.rgsn.eval_25d import native_counts

    p = tmp_path / "t.h5"
    write_h5(p, [make_nodule(1, 5.0, with_other=True)])
    ds = D.Nodule25DDataset(p, cfg_of("a2_scale_norm", prior_dropout=0.0), branch="guided")
    i = len(ds) // 2
    a = ds.arrays(i)
    tp, fp, fn = native_counts(ds, i, a["mask"][0], 0.5)       # dự đoán hoàn hảo trên lưới, gồm cả nốt khác
    assert 2 * tp / (2 * tp + fp + fn) > 0.97
    gt, other = ds.native_gt(i)
    assert native_counts(ds, i, np.zeros((64, 64), np.float32), 0.5) == (0, 0, int(gt.sum()))
    _, fp_all, fn_all = native_counts(ds, i, np.ones((64, 64), np.float32), 0.5)
    inside = S.paste_prob(np.ones((64, 64)), ds.draw(i).box, gt.shape) > 0
    assert fn_all == 0 and fp_all == int((inside & ~gt & ~other).sum())


# ---------------------------------------------------------------------------
# Notebook 16
# ---------------------------------------------------------------------------
def test_queue_helpers_without_torch(tmp_path, monkeypatch):
    from src.rgsn import rgsn_queue as Q
    from src.utils import save_yaml

    j = Q.job_settings({"config": "c.yaml", "seed": 7}, {"seed": 42, "dataset": "luna16", "eval_splits": ["val"], "extra_set": None})
    assert (j["seed"], j["dataset"], j["extra_set"], j["eval_splits"]) == (7, "luna16", [], ["val"])
    for bad in ({"config": "c", "epoch": 3}, {"seed": 1}):
        with pytest.raises(KeyError):
            Q.job_settings(bad, {})
    assert [Q.train_state(s, 100) for s in (None, 0, 99, 100)] == ["fresh", "resume", "resume", "skip_done"]
    run = tmp_path / "e" / "luna16" / "a1_fast_25d_s7"
    assert Q.saved_epoch(run) is None
    run.mkdir(parents=True)
    c = cfg_of("a1_fast_25d")
    c["seed"] = 7
    save_yaml(c, run / "config_resolved.yaml")
    (run / "overrides.json").write_text(json.dumps({"config": "configs/rgsn/a1_fast_25d.yaml"}))
    (run / "train_log.csv").write_text("epoch,val_dice\n1,0.5\n2,0.7\n")
    (run / "last.pt").write_bytes(b"hong")
    (run / "best.pt").write_bytes(b"x")
    assert Q.saved_epoch(run) == 2
    assert not Q.eval_is_fresh(run, "val", "best")
    res = run / "eval_val_click_best" / "results.json"
    res.parent.mkdir()
    res.write_text(json.dumps({"native": {"dice_nodule_mean": 81.25}}))
    assert Q.eval_is_fresh(run, "val", "best") and Q.eval_is_fresh(run, "val", "best", ["guided", "click"])
    b = Q.bundle_dir(tmp_path / "m", run, "2.0.0")
    assert b.parent.name == "caafseg-luna16-a1_fast_25d-s7" and not Q.bundle_is_fresh(tmp_path / "m", run, "2.0.0", "best")
    b.mkdir(parents=True)
    (b / "SHA256SUMS").write_text("x")
    assert Q.bundle_is_fresh(tmp_path / "m", run, "2.0.0", "best")
    rows = Q.runs_summary(tmp_path / "e", tmp_path / "m")
    assert len(rows) == 1 and rows[0]["code"] == "A1" and rows[0]["val_click"] == 81.25 and rows[0]["best_val_dice"] == 70.0
    assert "| luna16 | A1 |" in Q.format_summary(rows) and "81.25" in Q.format_summary(rows)


def _notebook():
    nb = json.loads((ROOT / "notebooks" / "16_colab_train_rgsn.ipynb").read_text(encoding="utf-8"))
    return nb, ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_notebook_16_metadata_and_queue_samples():
    from src.rgsn.rgsn_queue import job_settings

    nb, codes = _notebook()
    assert nb["metadata"]["accelerator"] == "GPU" and nb["metadata"]["colab"]["gpuType"] == "L4"
    assert "machine_shape" not in nb["metadata"]["colab"]                                    # Standard RAM
    assert codes[-1].splitlines()[1] == "_AUTO_DISCONNECT = False"
    blocks, cur = [], None
    for ln in codes[0].splitlines():
        if ln.startswith("# RGSN_RUN_QUEUE = ["):
            cur = ["["]
        elif cur is not None:
            cur.append(ln[2:])
            if ln.strip() == "# ]":
                blocks.append(ast.literal_eval("\n".join(cur)))
                cur = None
    stems = [[Path(j["config"]).stem for j in b] for b in blocks]
    assert stems[0] + stems[1] == ["a1_fast_25d", "a2_scale_norm", "a3_gauss_prior", "a3_se_only", "a4_spatial_gate",
                                   "a5_soft_rater"]
    assert [(j.get("seed"), j.get("dataset")) for j in blocks[2]] == [(7, None), (123, None), (None, "lidc")]
    for j in sum(blocks, []):
        assert (ROOT / j["config"]).is_file() and job_settings(j, {})


def test_notebook_16_runs_fresh_resume_skip_and_survives_export_failure(tmp_path, monkeypatch):
    """Chạy thật cell danh sách job và cell hàng đợi với `run` giả."""
    monkeypatch.chdir(ROOT)
    _, codes = _notebook()
    g: dict = {"Path": Path, "json": json, "subprocess": subprocess}
    exec(codes[0], g)
    calls: list[list[str]] = []

    def fake_run(a):
        a = [str(x) for x in a]
        calls.append(a)
        if a[1] == "src.rgsn.export_bundle_v2" and "a2_scale_norm" in " ".join(a):
            raise subprocess.CalledProcessError(1, a)
        if a[1] == "src.rgsn.train_25d":                        # run_dir phải tồn tại cho các bước sau
            from src.rgsn.train_25d import build_parser
            from src.utils import prepare_run_config, save_yaml

            args = build_parser().parse_args(a[2:])
            _, cfg, name, ov = prepare_run_config(args)
            d = Path(args.out_dir) / args.dataset / name
            d.mkdir(parents=True, exist_ok=True)
            save_yaml(cfg, d / "config_resolved.yaml")
            (d / "overrides.json").write_text(json.dumps(ov))
            (d / "best.pt").write_bytes(b"x")

    g.update(run=fake_run, OUT_DIR=str(tmp_path / "e"), MODEL_OUT_DIR=str(tmp_path / "m"), DATA_DIR=str(tmp_path / "d"))
    g["RGSN_RUN_QUEUE"] = [{"config": f"configs/rgsn/{c}.yaml"} for c in ("a1_fast_25d", "a2_scale_norm", "a3_gauss_prior")]
    for name, n_ep in (("a2_scale_norm_s42", 40), ("a3_gauss_prior_s42", 100)):
        d = tmp_path / "e" / "luna16" / name
        d.mkdir(parents=True)
        (d / "train_log.csv").write_text("epoch\n" + "\n".join(map(str, range(1, n_ep + 1))) + "\n")
        (d / "last.pt").write_bytes(b"hong")
        (d / "best.pt").write_bytes(b"x")
        cfg = load_config(CFG_DIR / f"{name[:-4]}.yaml")
        (d / "config_resolved.yaml").write_text(yaml.safe_dump({**cfg, "dataset": "luna16"}))
    jobs_cell = next(c for c in codes if "def train_cmd" in c)
    queue_cell = next(c for c in codes if "def eval_args" in c)
    exec(jobs_cell, g)
    exec(queue_cell, g)
    mods = [c[1].rsplit(".", 1)[1] for c in calls]
    assert mods == ["train_25d", "eval_25d", "eval_25d", "export_bundle_v2"] * 2 + ["eval_25d", "eval_25d", "export_bundle_v2"]
    train = [c for c in calls if c[1].endswith("train_25d")]
    assert "--resume" not in train[0] and train[1][-1] == "--resume"
    assert g["FAILED_EXPORTS"] == ["a2_scale_norm_s42"] and len(g["DONE_RUNS"]) == 3
    from src.rgsn import eval_25d, export_bundle_v2

    for c in calls:                                             # mọi lệnh đều hợp lệ với parser thật
        if c[1].endswith("eval_25d"):
            eval_25d.build_parser().parse_args(c[2:])
        elif c[1].endswith("export_bundle_v2"):
            a = export_bundle_v2.build_parser().parse_args(c[2:])
            assert a.version == "2.0.0" and a.parity_data.endswith("luna16/val.h5") and a.tracked_propagation


# ---------------------------------------------------------------------------
# Mô hình & loss (cần torch)
# ---------------------------------------------------------------------------
SMALL = {"model.channels": [8, 16, 32, 64]}


def small_model(name: str):
    from src.models.rgsn_caaf import build_rgsn_model

    c = cfg_of(name)
    c["model"]["channels"] = SMALL["model.channels"]
    return build_rgsn_model(c), c


@pytest.mark.parametrize("name", list(LADDER))
def test_forward_shapes_and_every_parameter_gets_gradient(name):
    torch = pytest.importorskip("torch")
    from src.models.aaf import AAF
    from src.models.blocks import SEBlock
    from src.models.rgsn_caaf import GatedAttentionFusion, build_rgsn_model

    torch.manual_seed(0)
    model = build_rgsn_model(cfg_of(name))
    ch, attn = LADDER[name][:2]
    x = torch.rand(2, ch, 64, 64)
    out = model(x, return_intermediates=True)
    assert out["prob"].shape == out["logits"].shape == (2, 1, 64, 64)
    kind = {"caaf": AAF, "se": SEBlock, "spatial_gate": GatedAttentionFusion}[attn]
    assert isinstance(model.enc_attn1, SEBlock) and isinstance(model.enc_attn2, kind) and isinstance(model.enc_attn3, kind)
    assert [tuple(out["feats"][f"aaf{i}"].shape[1:]) for i in (1, 2, 3)] == [(32, 64, 64), (64, 32, 32), (128, 16, 16)]
    if attn == "caaf":
        assert out["w"].shape == (2, 2) and torch.allclose(out["w"].sum(1), torch.ones(2))
    else:
        assert out["w"] is None and model.aac is None
    out["logits"].square().mean().backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []
    with pytest.raises(RuntimeError):
        model(torch.rand(1, ch + 1, 64, 64))


def test_unknown_mode_and_channels_rejected():
    pytest.importorskip("torch")
    from src.models.rgsn_caaf import RGSNCAAFNet25D, build_rgsn_model

    with pytest.raises(ValueError, match="mid_attn"):
        RGSNCAAFNet25D(3, mid_attn="pam")
    with pytest.raises(ValueError, match="in_channels"):
        RGSNCAAFNet25D(1)
    with pytest.raises(ValueError, match="rgsn_caaf"):
        build_rgsn_model(load_config(ROOT / "configs" / "caaf_hausdorff.yaml"))


def test_spatial_gate_formula_and_initial_value():
    """`Y = X + Conv(G ⊙ GN(Õ_PA) + (1 − G) ⊙ GN(Õ_CA))`; lúc đầu `G ≈ 0,5`; hai nhánh cùng biên độ dù X bị nhân 100 lần."""
    torch = pytest.importorskip("torch")
    from src.models.attention import CAM, PAM
    from src.models.rgsn_caaf import GatedAttentionFusion

    torch.manual_seed(1)
    m, x = GatedAttentionFusion(64), torch.randn(2, 64, 16, 16)
    assert not [n for n, _ in m.named_parameters() if "gamma" in n] and list(m.norm_pa.parameters()) == []
    assert float(m.gate[-1].bias.detach()) == 0.0
    y, g = m(x), m.last_gate
    assert g.shape == (2, 1, 16, 16) and float((g - 0.5).abs().max()) < 0.05 and "last_gate" not in m.state_dict()
    o_pa, o_ca = m.pure_attention(x)
    pam, cam = PAM(64), CAM(64)                                 # khối đóng băng với γ = 1 cho Õ + X
    pam.load_state_dict({**m.pam.state_dict(), "gamma": torch.ones(1)})
    cam.load_state_dict({"gamma": torch.ones(1)})
    assert torch.allclose(pam(x) - x, o_pa, atol=1e-5) and torch.allclose(cam(x) - x, o_ca, atol=1e-5)
    a, b = m.norm_pa(o_pa), m.norm_ca(o_ca)
    assert torch.allclose(y, x + m.out_conv(g * a + (1 - g) * b), atol=1e-5)
    for z in (1.0, 100.0):
        p, c = m.pure_attention(x * z)
        assert float(m.norm_pa(p).std()) == pytest.approx(1.0, abs=0.02)
        assert float(m.norm_ca(c).std()) == pytest.approx(1.0, abs=0.02)


def test_spatial_gate_learns_spatial_pattern():
    """Không suy biến: cổng học được mục tiêu đòi chọn PA ở nửa trái và CA ở nửa phải (`std_xy` tăng mạnh)."""
    torch = pytest.importorskip("torch")
    from src.models.rgsn_caaf import GatedAttentionFusion, gate_stats

    torch.manual_seed(0)
    m, x = GatedAttentionFusion(32), torch.randn(4, 32, 16, 16)
    x[:, :8, :, :8] += 3.0
    with torch.no_grad():
        a, b = m.pure_attention(x)
        left = torch.zeros(1, 1, 16, 16)
        left[..., :8] = 1.0
        target = left * m.norm_pa(a) + (1 - left) * m.norm_ca(b)
    start = None
    opt = torch.optim.Adam(m.gate.parameters(), lr=0.01)
    for _ in range(60):
        a2, b2 = m.norm_pa(a), m.norm_ca(b)
        g = torch.sigmoid(m.gate(torch.cat([a2, b2], 1)))
        start = start or gate_stats({"gate": {"gate2": g}})
        loss = ((g * a2 + (1 - g) * b2 - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    end = gate_stats({"gate": {"gate2": g}})
    assert start["gate2_std_xy"] < 0.05 and end["gate2_std_xy"] > 0.3
    assert float(g[..., :8].mean()) > 0.8 and float(g[..., 8:].mean()) < 0.2


def _loss_batch(torch, rater_soft=True):
    v = np.zeros((2, 64, 64), np.uint8)
    yy, xx = np.mgrid[:64, :64]
    for r, k in ((12, 1), (10, 2), (8, 3), (6, 4)):
        v[:, (yy - 32) ** 2 + (xx - 30) ** 2 <= r * r] = k
    mask = S.consensus_mask(v, 4).astype(np.float32)
    dist = np.stack([D.edt_from_mask(m) for m in mask])
    t = S.soft_target(v, 4) if rater_soft else mask
    return {k: torch.from_numpy(a[:, None].copy()) for k, a in (("mask", mask), ("target", t), ("dist", dist))}


def test_soft_loss_reduces_to_frozen_loss_and_uses_soft_target():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from src.losses import BoundaryAwareLoss, dice_loss, hausdorff_edt_loss
    from src.rgsn.losses_25d import RGSNLoss

    c5, c3 = cfg_of("a5_soft_rater"), cfg_of("a3_gauss_prior")
    torch.manual_seed(0)
    out = {"logits": torch.randn(2, 1, 64, 64)}
    hard, soft = _loss_batch(torch, False), _loss_batch(torch)
    ref, ref_parts = BoundaryAwareLoss(c3)(out, hard, boundary_scale=0.6)
    for crit, batch in ((RGSNLoss(c3), soft), (RGSNLoss(c5), hard), (RGSNLoss(c5), {k: soft[k] for k in ("mask", "dist")})):
        got, parts = crit(out, batch, boundary_scale=0.6)     # đích = mặt nạ nhị phân → trùng loss đóng băng
        assert torch.allclose(got, ref) and set(parts) == set(ref_parts)
        assert all(parts[k] == pytest.approx(ref_parts[k], rel=1e-6) for k in parts)
    got, parts = RGSNLoss(c5)(out, soft, boundary_scale=0.6)
    p = torch.sigmoid(out["logits"])
    want = (dice_loss(p, soft["target"]) + 0.2 * F.binary_cross_entropy_with_logits(out["logits"], soft["target"])
            + 0.6 * hausdorff_edt_loss(p, soft["mask"], soft["dist"], mode="karimi_sq")[0])
    assert torch.allclose(got, want) and not torch.allclose(got, ref)
    assert parts["total"] == pytest.approx(parts["dice"] + parts["boundary_term"] + parts["bce_term"], rel=1e-5)


def test_soft_loss_gradient_pulls_logits_to_target():
    """Chỉ còn BCE mềm thì cực tiểu nằm ở `σ(z) = t`: gradient đổi dấu quanh đích."""
    torch = pytest.importorskip("torch")
    from src.rgsn.losses_25d import RGSNLoss

    c = copy.deepcopy(cfg_of("a5_soft_rater"))
    c["loss"].update({"lambda": 0.0, "bce_weight": 1.0})
    crit, b = RGSNLoss(c), _loss_batch(torch)
    mid = (b["target"] > 0) & (b["target"] < 1)
    for eps, sign in ((0.3, 1), (-0.3, -1)):
        z = (torch.logit(b["target"].clamp(1e-3, 1 - 1e-3)) + eps).requires_grad_()
        prob = torch.sigmoid(z)
        crit({"logits": z, "prob": prob}, b)[0].backward()
        bce_grad = (prob - b["target"]) / z.numel()
        assert torch.isfinite(z.grad).all() and bool((torch.sign(bce_grad[mid]) == sign).all())


# ---------------------------------------------------------------------------
# Huấn luyện → chấm → xuất → phục vụ (cần torch, onnx, onnxruntime)
# ---------------------------------------------------------------------------
def _train_args(name, root, out, *extra):
    return ["--config", str(CFG_DIR / f"{name}.yaml"), "--dataset", "luna16", "--data-dir", str(root), "--out-dir", str(out),
            "--batch-size", "8", "--set", "data.num_workers=0", "--set", "train.progress_bar=false",
            "--set", "model.channels=[8,16,32,64]", *extra]


@pytest.mark.parametrize("name", ["a3_gauss_prior", "a4_spatial_gate"])
def test_overfit_one_batch(name, data_root, tmp_path):
    torch = pytest.importorskip("torch")
    from src.rgsn import train_25d

    torch.set_num_threads(2)
    assert train_25d.main(_train_args(name, data_root, tmp_path, "--overfit-steps", "120", "--lr", "5e-3")) == 0
    assert not any(tmp_path.iterdir())


@pytest.fixture(scope="module")
def a4_run(data_root, tmp_path_factory):
    """Run A4 thu nhỏ: 2 epoch, rồi giả lập phiên chết sau khi ghi log và chạy tiếp tới epoch 3."""
    torch = pytest.importorskip("torch")
    import pandas as pd

    from src.rgsn import train_25d

    torch.set_num_threads(2)
    out = tmp_path_factory.mktemp("exp")
    assert train_25d.main(_train_args("a4_spatial_gate", data_root, out, "--run-name", "a4_s42", "--epochs", "2")) == 0
    run = out / "luna16" / "a4_s42"
    first = pd.read_csv(run / "train_log.csv")
    with pytest.raises(SystemExit, match="--resume"):
        train_25d.main(_train_args("a4_spatial_gate", data_root, out, "--run-name", "a4_s42", "--epochs", "3"))
    with open(run / "train_log.csv", "a", encoding="utf-8") as fh:
        fh.write("3," + "," * (len(first.columns) - 2) + "\n")
    with pytest.raises(SystemExit, match="lr"):
        train_25d.main(_train_args("a4_spatial_gate", data_root, out, "--run-name", "a4_s42", "--epochs", "3", "--lr", "0.1",
                                   "--resume"))
    assert train_25d.main(_train_args("a4_spatial_gate", data_root, out, "--run-name", "a4_s42", "--epochs", "3",
                                      "--resume")) == 0
    return run, first


def test_train_log_resume_and_checkpoints(a4_run):
    import pandas as pd
    import torch

    from src.rgsn.rgsn_queue import saved_epoch
    from src.rgsn.train_25d import GATE_COLUMNS, log_columns
    from src.train import LOG_COLUMNS

    run, first = a4_run
    df = pd.read_csv(run / "train_log.csv")
    assert list(df.columns) == log_columns() and log_columns()[:len(LOG_COLUMNS)] == LOG_COLUMNS
    assert df["epoch"].tolist() == [1, 2, 3] and np.allclose(df["val_dice"][:2], first["val_dice"])
    assert df[GATE_COLUMNS].notna().all().all() and (df["gate2_std_xy"] > 0).all() and (df["gate3_std_xy"] > 0).all()
    assert df["train_guided_frac"].between(0.3, 1.0).all()
    last = torch.load(run / "last.pt", weights_only=False)
    best = torch.load(run / "best.pt", weights_only=False)
    assert last["epoch"] == 3 == saved_epoch(run) and best["best_val_dice"] == pytest.approx(df["val_dice"].max())
    assert best["epoch"] == int(df.loc[df["val_dice"].idxmax(), "epoch"])
    assert [p.name for p in run.glob("*.tmp")] == []
    assert json.loads((run / "env.json").read_text("utf-8"))["data"]["train"]["complete"] is True


def test_eval_writes_grid_and_native_metrics(a4_run, data_root):
    import pandas as pd

    from src.rgsn import eval_25d

    run, _ = a4_run
    res = eval_25d.evaluate_run(run, data_root, split="test", save_preds=True)
    assert set(res) == {"guided", "click"}
    for mode in res:
        d = run / f"eval_test_{mode}_best"
        df, js = pd.read_csv(d / "per_patch_metrics.csv"), json.loads((d / "results.json").read_text("utf-8"))
        assert (df["guided"] == (mode == "guided")).all() and df["r_hat_mm"].notna().all() == (mode == "guided")
        assert js["native"]["dice_patch_mean"] == pytest.approx(100 * df["dice_native"].mean())
        assert js["native"]["n_nodules"] == 2 and js["mode"] == mode and (d / "preds.npz").is_file()
        assert js["metrics"]["dice"]["mean"] == pytest.approx(100 * df["dice"].mean())
    a = pd.read_csv(run / "eval_test_guided_best" / "per_patch_metrics.csv")
    eval_25d.evaluate_run(run, data_root, split="test", modes=["guided"], batch_size=5)
    b = pd.read_csv(run / "eval_test_guided_best" / "per_patch_metrics.csv")
    assert np.allclose(a["dice_native"], b["dice_native"], atol=0.02)      # chấm lại cho cùng hộp cắt
    assert np.array_equal(a["r_hat_mm"], b["r_hat_mm"])


@pytest.fixture(scope="module")
def v2_bundles(a4_run, data_root, tmp_path_factory):
    """Bundle v2 của A4 (đã huấn luyện thử) và của A1, A3, A3-SE (trọng số khởi tạo)."""
    for mod in ("onnx", "onnxruntime"):
        pytest.importorskip(mod)
    import torch

    from src.rgsn.export_bundle_v2 import export_bundle
    from src.utils import save_json, save_yaml

    store, exp = tmp_path_factory.mktemp("models"), tmp_path_factory.mktemp("init")
    runs = {"a4_spatial_gate": a4_run[0]}
    for name in ("a1_fast_25d", "a3_gauss_prior", "a3_se_only"):
        torch.manual_seed(3)
        model, cfg = small_model(name)
        run = exp / "luna16" / f"{name}_s42"
        run.mkdir(parents=True)
        torch.save({"epoch": 1, "model": model.state_dict(), "cfg": cfg}, run / "best.pt")
        save_yaml(cfg, run / "config_resolved.yaml")
        save_json({"config": f"configs/rgsn/{name}.yaml"}, run / "overrides.json")
        runs[name] = run
    return {n: export_bundle(r, "2.0.0", out_dir=store, parity_data=data_root / "luna16" / "val.h5", parity_n=12)
            for n, r in runs.items()}


def test_export_v2_parity_and_meta(v2_bundles):
    for name, res in v2_bundles.items():
        ch, attn, scale, prior, _ = LADDER[name]
        meta = yaml.safe_load((Path(res["bundle_dir"]) / "bundle.yaml").read_text(encoding="utf-8"))
        assert res["parity"]["passed"] and res["parity"]["max_abs_diff"] <= 1e-3 and res["parity"]["bin_agree"] >= 0.9999
        assert meta["interface"]["interface_version"] == 2 and meta["interface"]["in_channels"] == ch
        assert meta["interface"]["input"]["shape"] == ["N", ch, 64, 64] and meta["model"]["mid_attn"] == attn
        assert meta["scale_norm"] == {"enabled": scale, "alpha": 5.0, "l_min_mm": 24.0, "l_max_mm": 96.0, "grid": 64}
        assert meta["prior"]["enabled"] is prior and meta["prior"]["floor"] == 0.10
        post = meta["postprocessing"]
        assert post["tracked_propagation"] is True and post["adaptive_extent"] is True
        assert post["centroid_jump_factor"] == 0.5 and post["threshold"] == 0.5
        assert b"\r" not in (Path(res["bundle_dir"]) / "SHA256SUMS").read_bytes()


def test_export_is_immutable_and_failed_parity_leaves_nothing(a4_run, tmp_path, monkeypatch):
    for mod in ("onnx", "onnxruntime"):
        pytest.importorskip(mod)
    from src.rgsn import export_bundle_v2 as X

    args = ["--run-dir", str(a4_run[0]), "--version", "2.0.0", "--out-dir", str(tmp_path), "--parity-n", "2",
            "--centroid-jump-factor", "0.75", "--no-adaptive-extent"]
    with monkeypatch.context() as m:
        m.setattr(X.V1, "PARITY_MAX_ABS", 0.0)
        m.setattr(X.V1, "parity_ok", lambda s: False)
        assert X.main(args) == 1 and not list(tmp_path.iterdir())
    assert X.main(args) == 0
    assert X.main(args) == 1                                    # đã có → không ghi đè
    meta = yaml.safe_load(next(tmp_path.rglob("bundle.yaml")).read_text(encoding="utf-8"))
    assert meta["postprocessing"]["centroid_jump_factor"] == 0.75 and meta["postprocessing"]["adaptive_extent"] is False


@pytest.fixture
def caafseg_path():
    p = str(ROOT / "app" / "backend")
    sys.path.insert(0, p)
    yield
    sys.path.remove(p)


@pytest.mark.parametrize("name", ["a1_fast_25d", "a3_gauss_prior", "a4_spatial_gate", "a3_se_only"])
@pytest.mark.parametrize("radius", [None, 6.0])
def test_segment_matches_torch_reference(name, radius, v2_bundles, caafseg_path):
    """`segment()` với bundle v2 thật trùng bản tính lại bằng PyTorch: cùng đầu vào, cùng phép dán, cùng mặt nạ tại lát click."""
    import torch

    from caafseg.bundle import load_bundle
    from caafseg.io import Volume
    from caafseg.segment import SegmentError, SegmentOptions, segment
    from src.models.rgsn_caaf import build_rgsn_model

    b = load_bundle(v2_bundles[name]["bundle_dir"])
    sp = (1.25, 0.8, 0.6)
    zz, yy, xx = np.meshgrid(*[np.arange(n) for n in (24, 110, 120)], indexing="ij")
    hu = np.where(((zz - 12) * sp[0]) ** 2 + ((yy - 52) * sp[1]) ** 2 + ((xx - 60) * sp[2]) ** 2 <= 36, 0, -800).astype(np.int16)
    vol = Volume(hu, sp, (0.0, 0.0, 0.0), (1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0), {"format": "test"})

    cfg = load_config(Path(v2_bundles[name]["bundle_dir"]) / "config_resolved.yaml")
    model = build_rgsn_model(cfg)
    model.load_state_dict(torch.load(Path(v2_bundles[name]["bundle_dir"]) / "weights.pt"))
    model.eval()
    ch, _, scale, prior, _ = LADDER[name]
    zs = [11, 12, 13]
    box = S.make_box(52, 60, sp[1:], radius if scale else None)
    x = np.stack([np.concatenate([S.sample_slices(hu, z, box)] + (
        [S.gaussian_prior(box, radius if prior else None, (z - 12) * sp[0])[None]] if ch == 4 else [])) for z in zs])
    with torch.no_grad():
        p = model(torch.from_numpy(x))["prob"][:, 0].numpy()
    ref = np.stack([S.paste_prob(q, box, hu.shape[1:]) for q in p])
    thr = float(np.quantile(ref[1][ref[1] > 0], 0.9))           # trọng số chưa học: chọn ngưỡng để mặt nạ không rỗng
    try:
        res = segment(vol, (12, 52, 60), b, SegmentOptions(radius_mm=radius, z_range=(11, 13), recenter_iters=0, threshold=thr,
                                                         tracked_propagation=False, keep_largest_near_click=False))
    except SegmentError:
        pytest.fail("mặt nạ tham chiếu không rỗng nhưng segment báo rỗng")
    diff = res.mask[11:14].astype(bool) != (ref >= thr)
    assert diff.mean() < 1e-4 and (np.abs(ref[diff] - thr) < 1e-4).all()
    assert res.info["input_25d"]["side_mm"] == (30.0 if radius and scale else None)
    assert res.model == b.label


def test_modules_import_without_torch():
    code = ("import sys; sys.modules['torch'] = None; "
            "import src.rgsn.train_25d as t, src.rgsn.eval_25d as e, src.rgsn.export_bundle_v2 as x, src.rgsn.rgsn_queue, "
            "src.rgsn.dataset_25d; t.build_parser(); e.build_parser(); x.build_parser(); print('ok')")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.stdout.strip() == "ok", r.stderr
