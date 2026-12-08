"""Đánh giá ngoại viện (inference-only) một run đã ký trên tập NSCLC-Radiogenomics — SPECS §10.4, OPEN_ISSUES X6/X8.

    python -m src.evaluate_external --run-dir "$DRIVE_ROOT/experiments/luna16/caaf_hausdorff_s42" \
        --data-dir /content/processed [--ext-dataset nsclc] [--ckpt last|best] [--batch-size 32] \
        [--save-preds | --no-save-preds]

Tệp mới, không sửa `src/evaluate.py` (code freeze `v3.3-phase8-freeze`): gọi lại nguyên `evaluate.predict`,
`evaluate.per_patch_table`, `evaluate.write_eval_outputs`, `build_model`, `BoundaryAwareLoss` (scale 1,0) như
`evaluate_run`; chỉ khác nguồn dữ liệu `<data-dir>/<ext-dataset>/test.h5` và thư mục ghi
`<run-dir>/eval_ext-<ext-dataset>_<ckpt>/` (`per_patch_metrics.csv`, `results.json`, `preds.npz`).

- **Không có `--threshold`**: luôn dùng `eval.threshold` trong `config_resolved.yaml` của run (SPECS §10.0.1, X6).
- `results.json` có `dataset = <ext-dataset>` và `train_dataset = <dataset của run>` (khóa của `meta`).
- Từ chối mọi thư mục đích dạng `eval_test_*` / `eval_val_*` (không ghi đè kết quả đã ký ở CP-9) và run `__s1-slice`
  (huấn luyện trên split có rò rỉ bệnh nhân, SPECS §10.4).
Phần kiểm tra đường dẫn/CLI không cần torch; torch chỉ được import khi chạy mô hình.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.evaluate import format_loss_line, format_summary_line, per_patch_table, predict, write_eval_outputs
from src.utils import RESOLVED_CONFIG_NAME, load_config

EXT_DATASETS = ("nsclc",)
EXT_SPLIT = "test"                         # tập ngoại viện chỉ có test.h5
FORBIDDEN_PREFIXES = ("eval_test_", "eval_val_")
EXCLUDED_RUN_SUFFIXES = ("__s1-slice",)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="Thư mục run đã ký (chứa config_resolved.yaml, last.pt)")
    parser.add_argument("--data-dir", default="data/processed", help="Thư mục chứa <ext-dataset>/test.h5")
    parser.add_argument("--ext-dataset", choices=EXT_DATASETS, default="nsclc", help="Tập ngoại viện")
    parser.add_argument("--ckpt", choices=("last", "best"), default=None, help="Mặc định eval.ckpt trong config")
    parser.add_argument("--batch-size", type=int, default=None, help="Mặc định train.batch_size")
    parser.add_argument("--save-preds", action=argparse.BooleanOptionalAction, default=True, help="Ghi preds.npz")
    return parser


def ext_eval_dir_name(ext_dataset: str, ckpt: str) -> str:
    return f"eval_ext-{ext_dataset}_{ckpt}"


def assert_external_target(out_dir: str | Path) -> Path:
    """Chỉ cho phép ghi vào `eval_ext-*`; mọi `eval_test_*` / `eval_val_*` bị từ chối (SPECS §10.0.4, X8)."""
    out_dir = Path(out_dir)
    name = out_dir.name
    if name.startswith(FORBIDDEN_PREFIXES) or not name.startswith("eval_ext-"):
        raise ValueError(f"từ chối ghi vào {name!r}: đánh giá ngoại viện chỉ được ghi vào eval_ext-<ds>_<ckpt>/ "
                         "(không ghi đè eval_test_* / eval_val_* đã ký ở CP-9)")
    return out_dir


def assert_allowed_run(run_dir: str | Path) -> Path:
    run_dir = Path(run_dir)
    if run_dir.name.endswith(EXCLUDED_RUN_SUFFIXES):
        raise ValueError(f"run {run_dir.name} bị loại khỏi đánh giá ngoại viện (split có rò rỉ bệnh nhân, SPECS §10.4)")
    return run_dir


def read_manifest(data_dir: str | Path, ext_dataset: str) -> dict[str, Any]:
    """`manifest.json` của tập ngoại viện: kiểm tra đúng tên tập, trả SHA-256 của `test.h5` để ghi vết."""
    path = Path(data_dir) / ext_dataset / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"thiếu {path} — chạy preprocess_nsclc + pack_h5 (SPECS §10.2–10.3) trước")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("dataset") != ext_dataset:
        raise ValueError(f"{path}: dataset = {manifest.get('dataset')!r}, cần {ext_dataset!r}")
    info = manifest.get("files", {}).get(f"{EXT_SPLIT}.h5") or {}
    if not info.get("n"):
        raise ValueError(f"{path}: {EXT_SPLIT}.h5 rỗng hoặc không có trong manifest")
    return {"data_sha256": info.get("sha256"), "data_n": int(info["n"]), "data_git_commit": manifest.get("git_commit")}


def evaluate_external(
    run_dir: str | Path,
    data_dir: str | Path = "data/processed",
    ext_dataset: str = "nsclc",
    ckpt: str | None = None,
    batch_size: int | None = None,
    save_preds: bool = True,
) -> dict[str, Any]:
    if ext_dataset not in EXT_DATASETS:
        raise ValueError(f"ext_dataset phải thuộc {EXT_DATASETS}, nhận {ext_dataset!r}")
    run_dir = assert_allowed_run(run_dir)
    cfg = load_config(run_dir / RESOLVED_CONFIG_NAME)
    ckpt = ckpt or cfg["eval"]["ckpt"]
    out_dir = assert_external_target(run_dir / ext_eval_dir_name(ext_dataset, ckpt))
    threshold = float(cfg["eval"]["threshold"])  # cố định theo run, không có cờ ghi đè (X6)
    data_info = read_manifest(data_dir, ext_dataset)

    import torch
    from torch.utils.data import DataLoader

    from src.data.dataset import H5SegDataset
    from src.losses import BoundaryAwareLoss
    from src.models import build_model
    from src.utils import load_checkpoint

    batch_size = int(batch_size or cfg["train"]["batch_size"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = load_checkpoint(run_dir / f"{ckpt}.pt", map_location="cpu")
    model = build_model(cfg).to(device)
    model.load_state_dict(state["model"])
    ds = H5SegDataset(Path(data_dir) / ext_dataset / f"{EXT_SPLIT}.h5", augment=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=int(cfg["data"].get("num_workers", 0)),
                        pin_memory=device.type == "cuda")
    amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    criterion = BoundaryAwareLoss(cfg).to(device)
    pred = predict(model, loader, device, amp, desc=f"Ext {ext_dataset}/{ckpt}",
                   progress=bool(cfg["train"].get("progress_bar", True)), criterion=criterion)
    df = per_patch_table(pred["prob"], pred["mask"], pred["patch_id"], pred["patient_id"], pred["w"], threshold)
    meta = {
        "run": run_dir.name,
        "dataset": ext_dataset,
        "train_dataset": cfg["dataset"],
        "split": EXT_SPLIT,
        "external": True,
        "ckpt": ckpt,
        "epoch": int(state.get("epoch", -1)),
        "model": cfg["model"]["name"],
        "aaf_mode": cfg["aaf"]["mode"] if cfg["model"]["name"] == "caaf_resunet" else None,
        "loss": cfg["loss"]["name"],
        "seed": int(cfg["seed"]),
        **data_info,
    }
    prob = pred["prob"][:, 0] if save_preds else None
    return write_eval_outputs(out_dir, df, meta, prob, threshold, loss=pred["loss"])


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    res = evaluate_external(args.run_dir, args.data_dir, args.ext_dataset, args.ckpt, args.batch_size, args.save_preds)
    m = res["metrics"]
    fmt = lambda k: f"{m[k]['mean']:.2f} ± {m[k]['std']:.2f}" if m[k]["mean"] is not None and m[k]["std"] is not None else "—"  # noqa: E731
    w = f" | w1 {res['mean_w1']:.3f} w2 {res['mean_w2']:.3f}" if res["mean_w1"] is not None else ""
    print(f"{res['train_dataset']}/{res['run']} → {res['dataset']} [{res['ckpt']}, epoch {res['epoch']}] n={res['n']} | "
          f"Dice {fmt('dice')} | IoU {fmt('iou')} | Sens {fmt('sensitivity')} | Miss {fmt('miss_rate')} | "
          f"Spec {fmt('specificity')}{w}")
    print("  " + format_summary_line(res))
    loss_line = format_loss_line(res)
    if loss_line:
        print("  " + loss_line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
