"""Hàm mất mát — SPECS §4.2, Phụ lục C (cần torch).

Ca dịch 1 pixel (tính tay): G = ô vuông 4×4 tại hàng 10–13, cột 10–13 trên ảnh 64×64; P = G dịch phải 1 cột.
- Dice: TP = 12, |P| = |G| = 16 → L = 1 − 24/32 = 0.25.
- Laplacian: P − G = +1 ở cột 14, −1 ở cột 10 (mỗi thanh 4 pixel, cách xa nhau). Với một thanh dọc 4 pixel,
  Σ|K * thanh| = (2+3+3+2) [chính thanh] + 8 [2 cột kề] + 2 [trên/dưới] = 20 → tổng 40 → mean = 40/4096.
- Hausdorff: cột 14 của P cách G 1 px → d_PG = 4/16; cột 10 của G cách P 1 px → d_GP = 4/16 → 0.5
  (cả `soft_pg_detach_gp` và `bidir_soft`); `karimi_sq` = 8 pixel lệch × (1 + 0) / 4096.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scipy import ndimage  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.compute_edt import edt_from_mask  # noqa: E402
from src.losses import (  # noqa: E402
    HAUSDORFF_MODES, LOSS_NAMES, BoundaryAwareLoss, LaplacianLoss, SobelLoss, dice_loss, hausdorff_edt_loss,
)
from src.losses.sobel import SOBEL_X, SOBEL_Y  # noqa: E402
from src.utils import load_config  # noqa: E402

EMPTY = 90.51


def square(row: int = 10, col: int = 10, size: int = 4) -> np.ndarray:
    m = np.zeros((64, 64), np.float32)
    m[row: row + size, col: col + size] = 1
    return m


def batch(*masks: np.ndarray) -> tuple:
    g = torch.from_numpy(np.stack(masks)[:, None])
    d = torch.from_numpy(np.stack([edt_from_mask(m, EMPTY) for m in masks])[:, None])
    return g, d


@pytest.fixture
def shifted():
    g, d = batch(square())
    p = torch.from_numpy(square(col=11)[None, None])
    return p, g, d


def test_identical_binary_gives_zero():
    g, d = batch(square(), square(30, 20, 7))
    assert dice_loss(g, g).item() < 1e-5
    assert SobelLoss()(g, g).item() == 0.0
    assert LaplacianLoss()(g, g).item() == 0.0
    for mode in HAUSDORFF_MODES:
        loss, stats = hausdorff_edt_loss(g, g, d, EMPTY, mode)
        assert loss.item() == pytest.approx(0.0, abs=1e-6), mode
        assert stats["empty_pred_frac"] == 0.0


def test_one_pixel_shift_by_hand(shifted):
    p, g, d = shifted
    assert dice_loss(p, g).item() == pytest.approx(0.25, abs=1e-6)
    assert LaplacianLoss()(p, g).item() == pytest.approx(40 / 4096, abs=1e-7)
    for mode in ("soft_pg_detach_gp", "bidir_soft"):
        loss, stats = hausdorff_edt_loss(p, g, d, EMPTY, mode)
        assert loss.item() == pytest.approx(0.5, abs=1e-5), mode
        assert stats["d_pg"] == pytest.approx(0.25, abs=1e-5) and stats["d_gp"] == pytest.approx(0.25, abs=1e-5)
    loss, _ = hausdorff_edt_loss(p, g, d, EMPTY, "karimi_sq")
    assert loss.item() == pytest.approx(8 / 4096, abs=1e-7)


def test_sobel_matches_numpy_reference(shifted):
    p, g, _ = shifted

    def mag(x):
        gx = ndimage.correlate(x, np.array(SOBEL_X), mode="constant")
        gy = ndimage.correlate(x, np.array(SOBEL_Y), mode="constant")
        return np.sqrt(gx ** 2 + gy ** 2 + 1e-8)

    ref = np.mean(np.abs(mag(p[0, 0].numpy().astype(np.float64)) - mag(g[0, 0].numpy().astype(np.float64))))
    assert SobelLoss()(p, g).item() == pytest.approx(ref, rel=1e-5)
    assert ref > 0


@pytest.mark.parametrize("fill", [0.0, 1.0])
def test_constant_prediction_is_finite(fill):
    g, d = batch(square(), np.zeros((64, 64), np.float32))
    p = torch.full_like(g, fill)
    assert math.isfinite(dice_loss(p, g).item())
    assert math.isfinite(SobelLoss()(p, g).item()) and math.isfinite(LaplacianLoss()(p, g).item())
    for mode in HAUSDORFF_MODES:
        loss, stats = hausdorff_edt_loss(p, g, d, EMPTY, mode)
        assert math.isfinite(loss.item()) and all(math.isfinite(v) for v in stats.values()), mode
        assert stats["empty_pred_frac"] == (1.0 if fill == 0.0 else 0.0)


def test_empty_prediction_uses_empty_value():
    g, d = batch(square())
    loss, stats = hausdorff_edt_loss(torch.zeros_like(g), g, d, EMPTY, "soft_pg_detach_gp")
    assert stats["d_pg"] == pytest.approx(0.0) and stats["d_gp"] == pytest.approx(EMPTY, rel=1e-6)
    assert loss.item() == pytest.approx(EMPTY, rel=1e-6)
    _, stats7 = hausdorff_edt_loss(torch.zeros_like(g), g, d, 7.0, "soft_pg_detach_gp")
    assert stats7["d_gp"] == pytest.approx(7.0, rel=1e-6)


def test_invalid_hausdorff_mode(shifted):
    p, g, d = shifted
    with pytest.raises(ValueError):
        hausdorff_edt_loss(p, g, d, EMPTY, "max")


@pytest.fixture
def cfg():
    return load_config(ROOT / "configs" / "base.yaml")


def test_base_yaml_default_hausdorff_mode_is_bidir_soft(cfg):
    assert cfg["loss"]["hausdorff_mode"] == "bidir_soft"  # [F] N2/A9
    assert cfg["loss"]["hausdorff_mode"] in HAUSDORFF_MODES


@pytest.mark.parametrize("name", LOSS_NAMES)
def test_bal_parts_and_total(cfg, name, shifted):
    p, g, d = shifted
    cfg["loss"]["name"] = name
    cfg["loss"]["lambda"] = 0.7
    assert cfg["loss"]["bce_weight"] == 0.2  # base.yaml [F] P6-BUG1 (CP6-FIX-v3)
    crit = BoundaryAwareLoss(cfg)
    logits = torch.logit(p.clamp(1e-4, 1 - 1e-4))
    out = {"logits": logits, "prob": torch.sigmoid(logits)}
    total, parts = crit(out, {"mask": g, "dist": d})
    assert set(parts) >= {"dice", "boundary", "bce", "boundary_scale", "total", "d_pg", "d_gp", "empty_pred_frac"}
    assert total.dtype == torch.float32 and total.dim() == 0
    assert parts["boundary_scale"] == 1.0  # mặc định
    expected_bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, g).item()
    assert parts["bce"] == pytest.approx(expected_bce, rel=1e-6) and parts["bce"] > 0
    assert parts["total"] == pytest.approx(
        parts["dice"] + 0.7 * parts["boundary"] + cfg["loss"]["bce_weight"] * parts["bce"], rel=1e-6
    )
    # phần đóng góp thực: total = dice + boundary_term + bce_term
    assert parts["boundary_term"] == pytest.approx(0.7 * parts["boundary"], rel=1e-6)
    assert parts["bce_term"] == pytest.approx(cfg["loss"]["bce_weight"] * parts["bce"], rel=1e-6)
    assert parts["total"] == pytest.approx(parts["dice"] + parts["boundary_term"] + parts["bce_term"], rel=1e-6)
    if name == "dice":
        assert parts["boundary"] == 0.0
    if name == "dice+hausdorff":
        assert all(math.isfinite(parts[k]) for k in ("d_pg", "d_gp", "empty_pred_frac"))
    else:
        assert all(math.isnan(parts[k]) for k in ("d_pg", "d_gp", "empty_pred_frac"))

    # bce_weight = 0.0 → quay về đúng [P] Eq. 14 (bce vẫn được log nhưng không cộng vào total)
    cfg["loss"]["bce_weight"] = 0.0
    total0, parts0 = BoundaryAwareLoss(cfg)(out, {"mask": g, "dist": d})
    assert parts0["total"] == pytest.approx(parts0["dice"] + 0.7 * parts0["boundary"], rel=1e-6)
    assert parts0["bce"] == pytest.approx(parts["bce"], rel=1e-6)
    assert total0.item() < total.item()


def test_bal_bce_from_prob_only(cfg, shifted):
    """Không có logits → BCE tính trên prob đã kẹp [1e-6, 1 − 1e-6] (hữu hạn kể cả khi prob nhị phân 0/1)."""
    p, g, d = shifted
    cfg["loss"]["name"] = "dice+hausdorff"
    total, parts = BoundaryAwareLoss(cfg)({"prob": p}, {"mask": g, "dist": d})
    expected = torch.nn.functional.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), g).item()
    assert parts["bce"] == pytest.approx(expected, rel=1e-6) and math.isfinite(total.item())


def test_bal_missing_new_keys_backward_compatible(cfg, shifted):
    """Config rút gọn cũ không có `bce_weight` / `boundary_warmup_epochs` → tắt cả hai (Eq. 14 thuần)."""
    p, g, d = shifted
    cfg["loss"]["name"] = "dice+hausdorff"
    del cfg["loss"]["bce_weight"], cfg["loss"]["boundary_warmup_epochs"]
    crit = BoundaryAwareLoss(cfg)
    assert crit.bce_weight == 0.0 and crit.boundary_warmup_epochs == 0
    assert crit.warmup_scale(1) == 1.0
    _, parts = crit({"prob": p}, {"mask": g, "dist": d})
    assert parts["total"] == pytest.approx(parts["dice"] + parts["boundary"], rel=1e-6)


def test_bal_rejects_negative_new_keys(cfg):
    cfg["loss"]["name"] = "dice+hausdorff"
    for key, bad in (("boundary_warmup_epochs", -1), ("bce_weight", -0.1)):
        bad_cfg = {**cfg, "loss": {**cfg["loss"], key: bad}}
        with pytest.raises(ValueError):
            BoundaryAwareLoss(bad_cfg)


def test_bal_warmup_scale_and_boundary_scale(cfg, shifted):
    p, g, d = shifted
    cfg["loss"]["name"] = "dice+hausdorff"
    crit = BoundaryAwareLoss(cfg)
    assert crit.boundary_warmup_epochs == 5
    assert [crit.warmup_scale(e) for e in (1, 2, 3, 4, 5)] == pytest.approx([0.2, 0.4, 0.6, 0.8, 1.0])
    assert crit.warmup_scale(10) == 1.0 and crit.warmup_scale(100) == 1.0
    assert crit.warmup_scale(0) == 0.0  # kẹp dưới
    cfg_dice = {**cfg, "loss": {**cfg["loss"], "name": "dice"}}
    crit_dice = BoundaryAwareLoss(cfg_dice)
    assert all(crit_dice.warmup_scale(e) == 1.0 for e in (1, 3, 5, 10))  # dice không có thành phần biên
    cfg_off = {**cfg, "loss": {**cfg["loss"], "boundary_warmup_epochs": 0}}
    assert all(BoundaryAwareLoss(cfg_off).warmup_scale(e) == 1.0 for e in (1, 3, 5, 10))

    logits = torch.logit(p.clamp(1e-4, 1 - 1e-4))
    b = {"mask": g, "dist": d}
    _, full = crit({"logits": logits}, b)
    _, warm = crit({"logits": logits}, b, boundary_scale=0.2)
    assert warm["boundary_scale"] == 0.2 and full["boundary_scale"] == 1.0
    assert warm["boundary"] == pytest.approx(full["boundary"], rel=1e-6)  # giá trị biên thô không đổi
    bce = cfg["loss"]["bce_weight"] * warm["bce"]
    assert warm["total"] == pytest.approx(warm["dice"] + 0.2 * cfg["loss"]["lambda"] * warm["boundary"] + bce, rel=1e-6)
    assert full["total"] - warm["total"] == pytest.approx(0.8 * cfg["loss"]["lambda"] * full["boundary"], rel=1e-5)


@pytest.mark.parametrize("z_g, min_ratio_g", [(-15.0, 10.0), (-25.0, 1e4)])
def test_bce_anchor_prevents_dead_sigmoid_vanishing_grad(cfg, z_g, min_ratio_g):
    """ISSUE-CP6-01: nốt nhỏ G bị đẩy vào vùng bão hòa (z = z_g) + 1 đốm FP cô lập (z = +5, TP ≈ 0).

    Nền đã bị dập tắt hẳn (z = −30) để khối xác suất nền không che hiệu ứng. Tính tay với `bidir_soft`:
    - Không BCE, trên G: ∂L/∂P ≈ −(0.40 dice + 5.03 d_PG + ~1.4 d_GP) nhân σ'(z_g) → ≈ 2e-6 (z_g = −15), ≈ 1e-10 (−25).
    - Không BCE, tại FP: SoftDice (inter ≈ 0) và d_PG (bất biến tỷ lệ) cho ∂L/∂P ≈ 1.1e-5, nhân σ'(5) → ≈ 8e-8.
    - Có BCE (α = 0.1): ∂/∂z = α(σ(z) − G)/HW ≈ −2.44e-5 trên G và +2.43e-5 tại FP, KHÔNG phụ thuộc độ sâu bão hòa
      → tỷ lệ cải thiện trên G tăng theo hàm mũ khi z_g giảm (~12× ở −15, ~2.5e5× ở −25); tại FP ~300×.
    """
    cfg["loss"]["name"] = "dice+hausdorff"
    assert cfg["loss"]["hausdorff_mode"] == "bidir_soft"
    g_np = square(30, 30, 2)  # nốt nhỏ 2×2 = 4 px
    fp = (30, 36)  # đốm FP cách G 5 px
    g, d = batch(g_np)
    in_g = torch.from_numpy(g_np[None, None] > 0)

    def grads(bce_weight: float) -> tuple[torch.Tensor, float]:
        c = {**cfg, "loss": {**cfg["loss"], "bce_weight": bce_weight}}
        z = torch.full((1, 1, 64, 64), -30.0)
        z[in_g] = z_g
        z[0, 0, fp[0], fp[1]] = 5.0
        z.requires_grad_(True)
        total, parts = BoundaryAwareLoss(c)({"logits": z}, {"mask": g, "dist": d})
        assert parts["empty_pred_frac"] == 0.0 and math.isfinite(parts["total"])  # P_b = {FP}, không rỗng
        total.backward()
        return z.grad[in_g], float(z.grad[0, 0, fp[0], fp[1]])

    g0_on_g, g0_fp = grads(0.0)
    g1_on_g, g1_fp = grads(cfg["loss"]["bce_weight"])  # mặc định base.yaml = 0.2
    # Không neo BCE: sigmoid bão hòa → đạo hàm trên nốt thật suy biến; đốm FP gần như bất biến
    assert g0_on_g.abs().max().item() < 1e-5
    assert abs(g0_fp) < 1e-6
    # Có neo BCE: kéo G lên (grad âm → gradient descent tăng z) và kéo FP xuống (grad dương)
    assert (g1_on_g < 0).all() and g1_on_g.abs().min().item() > 4e-5
    assert g1_fp > 4e-5
    assert g1_on_g.abs().min().item() > min_ratio_g * g0_on_g.abs().max().item()
    assert g1_fp > 200 * abs(g0_fp)


def test_bal_fp32_under_autocast(cfg, shifted):
    p, g, d = shifted
    cfg["loss"]["name"] = "dice+sobel"
    crit = BoundaryAwareLoss(cfg)
    logits = torch.logit(p.clamp(1e-4, 1 - 1e-4)).to(torch.bfloat16)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        total, _ = crit({"logits": logits}, {"mask": g.to(torch.bfloat16), "dist": d})
    assert total.dtype == torch.float32


def test_bal_rejects_unknown_names(cfg):
    cfg["loss"]["name"] = "dice+focal"
    with pytest.raises(ValueError):
        BoundaryAwareLoss(cfg)
    cfg["loss"]["name"] = "dice+hausdorff"
    cfg["loss"]["hausdorff_mode"] = "max"
    with pytest.raises(ValueError):
        BoundaryAwareLoss(cfg)


def test_kernels_are_non_persistent_buffers():
    assert SobelLoss().state_dict() == {} and LaplacianLoss().state_dict() == {}
    assert {n for n, _ in SobelLoss().named_buffers()} == {"kx", "ky"}
