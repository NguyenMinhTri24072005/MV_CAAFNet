"""Chấm một run `RGSN-CAAFNet-2.5D` trên `val` / `test` theo từng lát — SPECS §20.6.

    python -m src.rgsn.eval_25d --run-dir "$DRIVE_ROOT/experiments/rgsn/luna16/a3_gauss_prior_s42" \
        --data-dir /content/processed_25d [--split val|test] [--modes guided click]

Hai chế độ: `guided` (có `(c̃, r̃)` nhiễu theo `data.noise`, mô phỏng điểm gợi ý của Detector) và `click` (cắt cố định
`64×64` px, dịch `±6` px, `P = 0`, mô phỏng click tay). Cấu hình không dùng bán kính (A1) chỉ có `click`. Hộp cắt tất định theo
`(eval.noise_seed, patch_id)` nên mọi cấu hình được chấm trên cùng các hộp.

Mỗi chế độ ghi `<run_dir>/eval_<split>_<mode>_<ckpt>/`:
- `per_patch_metrics.csv`: cột của `src.evaluate` (trên lưới `64×64`) + `dice_native`, `tp/fp/fn_native`, `guided`, `r_hat_mm`,
  `r_gt_mm`, `nodule_id`;
- `results.json`: như `src.evaluate`, thêm khối `native`;
- `preds.npz` khi có `--save-preds`.

**Dice khung gốc** (`dice_native`): xác suất được dán về lưới pixel gốc bằng `paste_prob`, áp ngưỡng rồi so với **toàn bộ** mặt nạ
đồng thuận của nốt đích, phần nằm ngoài hộp cắt tính là FN; pixel của nốt khác bị bỏ khỏi phép đếm. Vì lưới `64×64` của A1 và
A2..A5 có tỷ lệ khác nhau, chỉ số này mới là chỉ số so sánh giữa các cấu hình. `native.dice_nodule_mean` gộp các lát dương của
từng nốt trước khi tính.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from src.rgsn.dataset_25d import Nodule25DDataset, make_loader, split_path
from src.rgsn.sampling_25d import paste_prob
from src.utils import DATASETS, RESOLVED_CONFIG_NAME, _positive_int, load_config, save_json

MODES = ("guided", "click")
SIZE_BANDS = ((0.0, 6.0), (6.0, 10.0), (10.0, 20.0), (20.0, float("inf")))      # đường kính 2·r_gt, mm


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Chấm RGSN-CAAFNet-2.5D theo lát, trên lưới 64×64 và khung gốc (SPECS §20.6)")
    p.add_argument("--run-dir", required=True, help="Thư mục run (config_resolved.yaml, <ckpt>.pt)")
    p.add_argument("--data-dir", default="data/processed_25d", help="Thư mục chứa <dataset>/<split>.h5")
    p.add_argument("--dataset", choices=DATASETS, default=None, help="Mặc định theo config của run")
    p.add_argument("--ckpt", choices=("last", "best"), default=None, help="Mặc định eval.ckpt (best)")
    p.add_argument("--split", choices=("val", "test"), default="val", help="Chọn mô hình chỉ trên val")
    p.add_argument("--modes", nargs="+", choices=MODES, default=None, help="Mặc định mọi chế độ mà cấu hình hỗ trợ")
    p.add_argument("--batch-size", type=_positive_int, default=None, help="Mặc định train.batch_size")
    p.add_argument("--save-preds", action=argparse.BooleanOptionalAction, default=False, help="Ghi preds.npz")
    return p


def eval_dir_name(split: str, mode: str, ckpt: str) -> str:
    return f"eval_{split}_{mode}_{ckpt}"


def supported_modes(cfg: dict[str, Any]) -> tuple[str, ...]:
    return MODES if cfg["data"]["scale_norm"] or cfg["data"]["prior"] else ("click",)


def native_counts(ds: Nodule25DDataset, i: int, prob: np.ndarray, threshold: float) -> tuple[int, int, int]:
    """`(tp, fp, fn)` ở khung pixel gốc của lát `i`."""
    gt, other = ds.native_gt(i)
    pred = paste_prob(prob, ds.draw(i).box, gt.shape) >= threshold
    keep = ~other | gt
    return int((pred & gt).sum()), int((pred & ~gt & keep).sum()), int((~pred & gt).sum())


def _dice(tp, fp, fn):
    return 2.0 * tp / (2.0 * tp + fp + fn)


def native_summary(df) -> dict[str, Any]:
    """Tổng hợp Dice khung gốc: theo lát, theo nốt (gộp lát), theo bệnh nhân (trung bình nốt), theo dải đường kính."""
    g = df.groupby("nodule_id").agg(patient_id=("patient_id", "first"), r=("r_gt_mm", "first"), tp=("tp_native", "sum"),
                                    fp=("fp_native", "sum"), fn=("fn_native", "sum"))
    g["dice"] = _dice(g["tp"], g["fp"], g["fn"])
    d = 2 * g["r"]
    return {
        "dice_patch_mean": 100 * float(df["dice_native"].mean()),
        "dice_nodule_mean": 100 * float(g["dice"].mean()), "n_nodules": int(len(g)),
        "dice_patient_mean": 100 * float(g.groupby("patient_id")["dice"].mean().mean()),
        "n_patients": int(g["patient_id"].nunique()),
        "dice_global": 100 * float(_dice(g["tp"].sum(), g["fp"].sum(), g["fn"].sum())),
        "pred_gt_ratio": float((g["tp"] + g["fp"]).sum() / (g["tp"] + g["fn"]).sum()),
        "per_diameter_mm": {f"{lo:g}-{hi:g}": {"n_nodules": int(m.sum()),
                                               "dice_nodule_mean": 100 * float(g.loc[m, "dice"].mean()) if m.any() else None}
                            for lo, hi in SIZE_BANDS for m in [(d >= lo) & (d < hi)]},
    }


def evaluate_run(run_dir, data_dir="data/processed_25d", dataset=None, ckpt=None, split="val", modes=None, batch_size=None,
                 save_preds=False) -> dict[str, dict[str, Any]]:
    import torch

    from src.evaluate import per_patch_table, predict, write_eval_outputs
    from src.models.rgsn_caaf import build_rgsn_model
    from src.rgsn.losses_25d import RGSNLoss
    from src.utils import load_checkpoint

    run_dir = Path(run_dir)
    cfg = load_config(run_dir / RESOLVED_CONFIG_NAME)
    dataset, ckpt = dataset or cfg["dataset"], ckpt or cfg["eval"]["ckpt"]
    ok = supported_modes(cfg)
    skipped = [m for m in modes or ok if m not in ok]
    if skipped:
        print(f"bỏ qua chế độ {skipped}: cấu hình không dùng bán kính")
    thr = float(cfg["eval"]["threshold"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = load_checkpoint(run_dir / f"{ckpt}.pt", map_location="cpu")
    model = build_rgsn_model(cfg).to(device)
    model.load_state_dict(state["model"])
    amp, criterion = bool(cfg["train"]["amp"]) and device.type == "cuda", RGSNLoss(cfg).to(device)
    results = {}
    for mode in (m for m in modes or ok if m in ok):
        ds = Nodule25DDataset(split_path(data_dir, dataset, split), cfg, branch=mode)
        pred = predict(model, make_loader(ds, cfg, batch_size), device, amp, desc=f"Eval {split}/{mode}",
                       progress=bool(cfg["train"]["progress_bar"]), criterion=criterion)
        prob = pred["prob"][:, 0]
        df = per_patch_table(pred["prob"], pred["mask"], pred["patch_id"], pred["patient_id"], pred["w"], thr)
        tp, fp, fn = np.array([native_counts(ds, i, p, thr) for i, p in enumerate(prob)], dtype=np.int64).T
        draws = [ds.draw(i) for i in range(len(ds))]
        df = df.assign(dice_native=_dice(tp, fp, fn), tp_native=tp, fp_native=fp, fn_native=fn,
                       guided=[int(d.guided) for d in draws], r_hat_mm=[np.nan if d.r_hat is None else d.r_hat for d in draws],
                       r_gt_mm=ds.index["r_gt_mm"].to_numpy(), nodule_id=ds.index["nodule_id"].to_numpy())
        out = run_dir / eval_dir_name(split, mode, ckpt)
        meta = {"run": run_dir.name, "dataset": dataset, "split": split, "mode": mode, "ckpt": ckpt,
                "epoch": int(state["epoch"]), "model": cfg["model"]["name"], "mid_attn": cfg["model"]["mid_attn"],
                "seed": int(cfg["seed"]), "noise_seed": int(cfg["eval"]["noise_seed"])}
        res = write_eval_outputs(out, df, meta, prob if save_preds else None, thr, loss=pred["loss"])
        res["native"] = native_summary(df)
        save_json(res, out / "results.json")
        results[mode] = res
    return results


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    res = evaluate_run(a.run_dir, a.data_dir, a.dataset, a.ckpt, a.split, a.modes, a.batch_size, a.save_preds)
    for mode, r in res.items():
        n = r["native"]
        print(f"{r['dataset']}/{r['run']} [{r['split']}, {mode}, {r['ckpt']}, epoch {r['epoch']}] {r['n']} lát | Dice lưới 64×64 "
              f"{r['metrics']['dice']['mean']:.2f} | khung gốc: lát {n['dice_patch_mean']:.2f}, nốt {n['dice_nodule_mean']:.2f} "
              f"(n={n['n_nodules']}), BN {n['dice_patient_mean']:.2f} (n={n['n_patients']}) | Pred/GT {n['pred_gt_ratio']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
