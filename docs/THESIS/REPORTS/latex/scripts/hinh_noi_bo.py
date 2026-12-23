"""Hình 5.1 (đường cong huấn luyện), 5.2 (bản đồ sai khác), 5.3 (FROC), 5.4 (minh họa RGSN và mô hình 2D gốc). Chạy qua `sinh_noi_bo.py` hoặc riêng."""
import sys

import h5py
import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from dung_chung import GEN, ROOT  # noqa: E402

sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import nhom_dong_thuan as N  # noqa: E402
from report_detect_ablation import DETECTORS, RULES, load_run  # noqa: E402
from src.detect import froc  # noqa: E402

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "mathtext.fontset": "stix", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "xtick.color": "#333333", "ytick.color": "#333333", "axes.linewidth": 0.8})
BLUE, ORANGE, AQUA, VIOLET, GRAY = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#8a8a8a"
vn = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def save(fig, name, dpi=300):
    fig.savefig(GEN / f"{name}.png", dpi=dpi)
    if name in ("fig_5_1_duong_cong_huan_luyen", "fig_5_3_froc"):
        fig.savefig(GEN / f"{name}.pdf")
    plt.close(fig)
    print("→", name)


def grid(a):
    a.grid(axis="y", color="#e5e5e5", lw=0.6)
    a.set_axisbelow(True)


# ---------- Hình 5.1 ----------
RUNS = [("luna16/baseline_resunetpp_s42", "ResUNet++ (SE)", GRAY, ":"), ("luna16/caaf_dice_s42", "CAAF + Dice", ORANGE, "--"),
        ("luna16/caaf_hausdorff_s42", "CAAF + Hausdorff", AQUA, "-."), ("rgsn/luna16/a3_gauss_prior_s42", "RGSN, A3", BLUE, "-")]
fig, ax = plt.subplots(1, 2, figsize=(6.1, 2.9), sharex=True)
for run, lab, c, ls in RUNS:
    d = pd.read_csv(ROOT / "experiments" / run / "train_log.csv")
    ax[0].plot(d.epoch, 100 * (1 - d.train_dice_loss), color=c, ls=ls, lw=1.5, label=lab)
    ax[1].plot(d.epoch, 100 * d.val_dice, color=c, ls=ls, lw=1.5, label=lab)
for a, t in zip(ax, ("Tập huấn luyện", "Tập kiểm định")):
    a.set(title=t, xlabel="Epoch", ylim=(40, 100), xlim=(0, 100))
    a.title.set_fontsize(10)
    grid(a)
ax[0].set_ylabel("Dice (%)")
fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=1.6)
fig.legend(*ax[0].get_legend_handles_labels(), ncols=4, frameon=False, fontsize=9, loc="lower center", handlelength=2.2, columnspacing=1.3)
save(fig, "fig_5_1_duong_cong_huan_luyen")

# ---------- Hình 5.2: ba lát theo phân vị Dice của CAAF + Dice, chọn tự động ----------
CF = [("caaf_dice_s42", "CAAF + Dice"), ("caaf_hausdorff_s42", "CAAF + Hausdorff")]
P = {r: np.load(ROOT / f"experiments/luna16/{r}/eval_test_last/preds.npz") for r, _ in CF}
M = {r: pd.read_csv(ROOT / f"experiments/luna16/{r}/eval_test_last/per_patch_metrics.csv").set_index("patch_id") for r, _ in CF}
big = M["caaf_dice_s42"]
big = big[big.gt_area >= big.gt_area.median()].sort_values(["dice"], kind="stable")
pick = [(q, big.index[round(q / 100 * (len(big) - 1))]) for q in (90, 50, 10)]
with h5py.File(ROOT / "data/processed/luna16/test.h5") as f:
    ids = {b.decode(): i for i, b in enumerate(f["patch_id"][:])}
    img = {p: (f["image"][ids[p], 0], f["mask"][ids[p], 0] > 0) for _, p in pick}
TP, FP, FN = (0.0, 0.72, 0.58), (0.96, 0.45, 0.19), (0.15, 0.49, 0.88)
fig, ax = plt.subplots(3, 4, figsize=(6.1, 5.35))
for i, (q, pid) in enumerate(pick):
    im, gt = img[pid]
    im = np.clip(im, 0, 1)
    ax[i, 0].imshow(im, cmap="gray", vmin=0, vmax=1)
    ax[i, 1].imshow(im, cmap="gray", vmin=0, vmax=1)
    ax[i, 1].contour(gt, [0.5], colors=["#f2a600"], linewidths=1.2)
    for a, (r, lab) in zip(ax[i, 2:], CF):
        j = int(np.nonzero(P[r]["patch_id"] == pid)[0][0])
        pr = P[r]["pred_bin"][j] > 0
        rgb = np.repeat(im[..., None], 3, 2)
        for m, c in ((pr & gt, TP), (pr & ~gt, FP), (~pr & gt, FN)):
            rgb[m] = 0.35 * rgb[m] + 0.65 * np.array(c)
        a.imshow(rgb)
        dice = M[r].loc[pid, "dice"]
        assert abs(dice - 2 * (pr & gt).sum() / (pr.sum() + gt.sum())) < 1e-6
        a.set_xlabel(f"Dice {100 * dice:.1f}%".replace(".", ","), fontsize=9)
    ax[i, 0].set_ylabel(f"Phân vị {q}%", fontsize=9)
for a in ax.flat:
    a.set(xticks=[], yticks=[])
    for s in a.spines.values():
        s.set_visible(False)
for a, t in zip(ax[0], ("Ảnh CT", "Mặt nạ chuẩn", *[x for _, x in CF])):
    a.set_title(t, fontsize=10)
fig.subplots_adjust(left=0.05, right=0.99, top=0.95, bottom=0.09, hspace=0.17, wspace=0.06)
fig.legend([Patch(color=TP), Patch(color=FP), Patch(color=FN)], ["Dương đúng", "Dương sai (thừa)", "Âm sai (thiếu)"], ncols=3, frameon=False, fontsize=9, loc="lower center")
save(fig, "fig_5_2_ban_do_sai_khac")

# ---------- Hình 5.3 ----------
truth = N.su_that("luna16", "test", "4")                    # nốt 4/4 bác sĩ; nốt ít bác sĩ hơn được bỏ qua
ref = N.khoi_det("luna16", "test", "4")["runs"]
STY = {"D0": (ORANGE, "-", 1.5), "D1": (GRAY, ":", 1.4), "D2": (AQUA, "--", 1.5), "D3": (BLUE, "-", 2.2), "D4": (VIOLET, "-.", 1.5)}
fig, a = plt.subplots(figsize=(5.6, 3.5))
pts = np.array(froc.FROC_FPS)
for d, run, _ in DETECTORS:
    per, _ = load_run(ROOT / "experiments/detect/luna16" / run, "eval_det_luna16_test_best", truth)
    ev = froc.evaluate_scans(per, **RULES["project"])
    fps, sens, _ = froc.froc_curve([r["score"] for r in ev["gt"]], [r["score"] for r in ev["fp"]], ev["n_scans"])
    s = froc.sens_at_fps(fps, sens)
    assert np.allclose(s, [ref[d]["rules"]["project"]["sens_at_fps"][str(float(x))] for x in pts]), d
    x = np.geomspace(0.125, 8, 200)
    c, ls, lw = STY[d]
    cpm = f"{100 * ref[d]['rules']['project']['cpm']:.2f}".replace(".", ",")
    a.plot(x, 100 * np.interp(x, fps, sens), color=c, ls=ls, lw=lw, label=f"{d} (CPM {cpm}%)")
    a.plot(pts, 100 * s, ls="", marker="o", ms=3.4, color=c)
a.set_xscale("log", base=2)
a.set_xticks(pts, ["1/8", "1/4", "1/2", "1", "2", "4", "8"])
a.minorticks_off()
a.set(xlabel="Số dương tính giả trung bình mỗi ca", ylabel="Độ nhạy (%)", ylim=(65, 100), xlim=(0.12, 8.4))
grid(a)
a.legend(frameon=False, fontsize=9, loc="lower right")
fig.tight_layout()
save(fig, "fig_5_3_froc")

# ---------- Hình 5.4 ----------
MASKS = GEN / "mat_na_5_4"
TAGS = [t for t in ("nho", "vua", "lon") if (MASKS / f"{t}.npz").is_file()]
if len(TAGS) == 3:
    GT, C0, C3 = "#f2c200", "#f47230", "#3aa0ff"
    fig, ax = plt.subplots(3, 3, figsize=(5.6, 5.95))
    for r, tag in enumerate(TAGS):
        z, HALF = np.load(MASKS / f"{tag}.npz"), (14.0, 20.0, 28.0)[r]
        im = np.clip((z["hu"].astype(np.float32) + 1000) / 1400, 0, 1)
        c, sp = z["center"], z["spacing"]
        dsc = {k: 200 * float((z[k] & z["gt"]).sum()) / float(z[k].sum() + z["gt"].sum()) for k in ("A0", "A3")}
        for j, (axis, name) in enumerate(((0, "Mặt cắt ngang"), (1, "Mặt cắt đứng ngang"), (2, "Mặt cắt đứng dọc"))):
            a, (v, h) = ax[r, j], [i for i in range(3) if i != axis]
            ext = [(-0.5 - c[h]) * sp[h], (im.shape[h] - 0.5 - c[h]) * sp[h], (im.shape[v] - 0.5 - c[v]) * sp[v], (-0.5 - c[v]) * sp[v]]
            a.imshow(np.take(im, c[axis], axis), cmap="gray", vmin=0, vmax=1, extent=ext, interpolation="bilinear")
            X, Y = (np.arange(im.shape[h]) - c[h]) * sp[h], (np.arange(im.shape[v]) - c[v]) * sp[v]
            for k, col, ls in (("gt", GT, "solid"), ("A0", C0, "dashed"), ("A3", C3, "solid")):
                m = np.take(z[k], c[axis], axis)
                if m.any():
                    a.contour(X, Y, m, [0.5], colors=[col], linewidths=1.1, linestyles=ls)
            a.set(xlim=(-HALF, HALF), ylim=(HALF, -HALF) if axis == 0 else (-HALF, HALF), xticks=[], yticks=[], facecolor="black")
            for s in a.spines.values():
                s.set_visible(False)
            if r == 0:
                a.set_title(name, fontsize=10)
        ax[r, 0].plot([0.9 * HALF - 10, 0.9 * HALF], [0.88 * HALF] * 2, color="white", lw=2)
        ax[r, 0].text(0.9 * HALF - 5, 0.82 * HALF, "10 mm", color="white", ha="center", va="bottom", fontsize=8)
        ax[r, 0].set_ylabel(f"Nốt {float(z['d_mm']):.1f} mm\nRGSN: {dsc['A3']:.1f}%   2D gốc: {dsc['A0']:.1f}%".replace(".", ","), fontsize=9)
    fig.legend([Line2D([], [], color=GT, lw=1.6), Line2D([], [], color=C0, lw=1.6, ls="--"), Line2D([], [], color=C3, lw=1.6)],
               ["Mặt nạ chuẩn", "CAAF-ResUNet 2D (A0)", "RGSN-CAAFNet-2.5D (A3)"], ncols=3, frameon=False, fontsize=9, loc="lower center")
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=0.4, w_pad=0.4)
    save(fig, "fig_5_4_dinh_tinh_noi_bo")
else:
    print("bỏ qua fig_5_4: chạy tinh_mat_na_5_4.py trước")
