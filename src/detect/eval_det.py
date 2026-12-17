"""Đánh giá Detector: suy luận cửa sổ trượt toàn khối + FROC/CPM chuẩn LUNA16 — SPECS §15.4, OPEN_ISSUES `Z10`, `Z12`.

    uv run python -m src.detect.eval_det --run-dir experiments/detect/luna16/scpm_baseline_s42 \
        [--data-dir data/detect_3d/luna16] [--splits data/splits/detect_luna16.json] [--dataset luna16] [--ckpt best] \
        [--stride 64] [--score-thresh 0.05] [--nms-siou 0.2] [--n-boot 1000] [--seed 2024] [--out-dir <run-dir>]

Chấm mọi split không phải `train` có trong tệp split (`luna16`: `val`, `test`; `nsclc`: `test`) → thư mục
`<out-dir>/eval_det_<dataset>_<split>_<ckpt>/`:
- `results.json`: CPM + KTC 95% bootstrap theo bệnh nhân, sensitivity tại 7 mốc `0,125 … 8 FP/scan`, Recall@Top-K
  (`K = 1, 3, 5, 10`), sai số tâm / bán kính (mm) trên nốt trúng, tham số suy luận, thời gian/scan;
- `candidates.csv` (mỗi ứng viên sau Sphere NMS: tọa độ `crop_1mm`, voxel nguyên trên khối gốc LPS, tọa độ thế giới,
  trạng thái `TP/FP/ignored`), `per_nodule.csv`, `froc.csv`.
Vùng `annotations_excluded` (`ignored.csv`) không tính TP/FP. Chỉ chọn checkpoint / ngưỡng trên `val` (`Z12`).
Đặt `DET_NPY_CACHE` (thư mục đĩa local) → đọc scan qua cache `.npy` mmap dùng chung với `train_det` (scan chưa có, ví dụ
split `test`, được giải nén khi cần; đĩa không đủ → đọc `.npz`). Suy luận `batch = 8` cửa sổ trên CUDA, `1` trên CPU.
`torch` chỉ import khi chạy thật (`main`), phần chấm điểm dùng được với mọi `model_fn` (PyTorch hoặc ONNX Runtime).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.detect import froc
from src.detect.coords_3d import Geometry3D, ensure_npy_cache, load_scan_volume, read_manifest_files
from src.detect.dataset_3d import group_spheres, read_table
from src.detect.det_config import in_channels, level_strides, load_det_config
from src.utils import RESOLVED_CONFIG_NAME, progress_iter, save_json

SPLITS_EVAL = {"luna16": ("val", "test"), "lidc": ("val", "test"), "nsclc": ("test",)}
INFER_BATCH_CUDA = 8              # [A] số cửa sổ 96³ mỗi lượt suy luận trên GPU (CPU: 1)


def infer_batch(device) -> int:
    return INFER_BATCH_CUDA if device.type == "cuda" else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Đánh giá FROC/CPM của Detector SCPM-Net (SPECS §15.4)")
    p.add_argument("--run-dir", required=True, help="Thư mục run (config_resolved.yaml, best.pt / last.pt)")
    p.add_argument("--data-dir", default=None, help="Thư mục .npz + targets.csv (mặc định data/detect_3d/<dataset>)")
    p.add_argument("--splits", default=None, help="Tệp split (mặc định data/splits/detect_<dataset>.json)")
    p.add_argument("--dataset", default=None, choices=list(SPLITS_EVAL), help="Tập chấm (mặc định = tập huấn luyện)")
    p.add_argument("--ckpt", default="best", choices=["best", "last"], help="Checkpoint (mặc định best theo val_cpm)")
    p.add_argument("--stride", type=int, default=None, help="Bước cửa sổ trượt (mặc định eval.sw_stride của config)")
    p.add_argument("--score-thresh", type=float, default=None, help="Ngưỡng điểm ứng viên (mặc định eval.score_thresh)")
    p.add_argument("--nms-siou", type=float, default=None, help="Ngưỡng SIoU của Sphere NMS (mặc định eval.nms_siou)")
    p.add_argument("--n-boot", type=int, default=None, help="Số lần bootstrap theo bệnh nhân (mặc định eval.n_boot)")
    p.add_argument("--seed", type=int, default=None, help="Seed bootstrap (mặc định eval.boot_seed = 2024)")
    p.add_argument("--out-dir", default=None, help="Thư mục ghi eval_det_* (mặc định = --run-dir)")
    return p


def infer_params(cfg: dict, stride: int | None = None, score_thresh: float | None = None,
                 nms_siou: float | None = None) -> dict[str, Any]:
    ev = cfg["eval"]
    return {"patch": int(cfg["data"]["patch_size"]), "sw_stride": int(stride or ev["sw_stride"]),
            "coord": in_channels(cfg) == 4,
            "score_thresh": float(ev["score_thresh"] if score_thresh is None else score_thresh),
            "edge_mm": float(ev["edge_mm"]), "nms_siou": float(ev["nms_siou"] if nms_siou is None else nms_siou),
            "nms_min_dist_mm": float(ev["nms_min_dist_mm"]), "max_candidates": int(ev["max_candidates"]),
            "norm_mode": str(cfg["data"]["norm_mode"]), "hu_window": [float(v) for v in cfg["data"]["hu_window"]]}


def evaluate_split(model_fn: Callable, data_dir: str | Path, scan_ids: list[str], cfg: dict, params: dict,
                   n_boot: int = 0, seed: int = 2024, max_scans: int | None = None, progress: bool = True,
                   batch: int = 1) -> tuple[dict[str, Any], dict[str, dict]]:
    """Suy luận + chấm một danh sách scan; trả `(summary, per_scan)` (per_scan có `cands`, `gts`, `ignored`, hình học)."""
    data_dir = Path(data_dir)
    tg = read_table(data_dir / "targets.csv")
    gts = group_spheres(tg)
    ign = group_spheres(read_table(data_dir / "ignored.csv"))
    pid = dict(zip(tg["scan_id"].astype(str), tg["patient_id"].astype(str))) if len(tg) else {}
    scans_csv = data_dir / "scans.csv"
    if scans_csv.is_file():
        sc = pd.read_csv(scans_csv, dtype={"scan_id": str, "patient_id": str})
        pid.update(dict(zip(sc["scan_id"], sc["patient_id"])))
    ids = list(scan_ids)[: max_scans] if max_scans else list(scan_ids)
    strides = level_strides(cfg)
    npy_cache = ensure_npy_cache(data_dir, ids)          # None khi không đặt DET_NPY_CACHE / thiếu đĩa → .npz
    man = read_manifest_files(data_dir) if npy_cache is not None else None
    per_scan: dict[str, dict] = {}
    t0 = time.time()
    for sid in progress_iter(ids, desc="eval_det", unit="scan", enabled=progress, leave=False, mininterval=2.0):
        sc = load_scan_volume(data_dir / f"{sid}.npz", npy_cache, man)
        geom = sc.geometry
        cands = froc.infer_volume(model_fn, sc.vol_hu, strides, batch=batch, hu_mean=sc.hu_mean, hu_std=sc.hu_std,
                                  **params)
        del sc                                           # đóng mmap trước scan kế tiếp
        per_scan[sid] = {"cands": cands, "gts": gts.get(sid, np.zeros((0, 4))), "ignored": ign.get(sid, np.zeros((0, 4))),
                         "patient_id": pid.get(sid, sid), "geometry": geom}
    summ = froc.summarize(per_scan, float(cfg["eval"]["hit_min_mm"]), n_boot=int(n_boot), seed=int(seed))
    summ["seconds_per_scan"] = round((time.time() - t0) / max(len(ids), 1), 3)
    return summ, per_scan


def candidate_table(per_scan: dict[str, dict], hit_min_mm: float = 3.0) -> pd.DataFrame:
    rows = []
    names = {1: "TP", 0: "FP", -1: "ignored"}
    for sid, d in per_scan.items():
        c = np.asarray(d["cands"]).reshape(-1, 5)
        if not len(c):
            continue
        m = froc.match_scan(c, d["gts"], d["ignored"], hit_min_mm)
        geom: Geometry3D = d["geometry"]
        orig = geom.crop_to_orig_int(c[:, :3])
        world = geom.crop_to_world(c[:, :3])
        for k in range(len(c)):
            rows.append({"scan_id": sid, "patient_id": d["patient_id"], "rank": k + 1, "z": c[k, 0], "y": c[k, 1],
                         "x": c[k, 2], "r_mm": c[k, 3], "diameter_mm": 2 * c[k, 3], "score": c[k, 4],
                         "status": names[int(m["cand_status"][k])], "orig_z": int(orig[k, 0]),
                         "orig_y": int(orig[k, 1]), "orig_x": int(orig[k, 2]), "world_x": world[k, 0],
                         "world_y": world[k, 1], "world_z": world[k, 2]})
    return pd.DataFrame(rows)


def write_eval_outputs(out: Path, summ: dict, per_scan: dict, meta: dict) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    curve = summ.pop("_curve")
    rows = summ.pop("_rows")
    pd.DataFrame(curve).to_csv(out / "froc.csv", index=False)
    pd.DataFrame(rows["gt"]).to_csv(out / "per_nodule.csv", index=False)
    candidate_table(per_scan, meta.get("hit_min_mm", 3.0)).to_csv(out / "candidates.csv", index=False)
    save_json({**meta, "metrics": summ}, out / "results.json")
    return out


def torch_model_fn(model, device, amp: bool = False):
    """Bọc mô hình PyTorch thành `model_fn` NumPy cho `froc.infer_volume`."""
    import torch

    def fn(x: np.ndarray):
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=bool(amp) and device.type == "cuda"):
            out = model(torch.from_numpy(x).to(device))
        return [(lv["prob"].float().cpu().numpy(), lv["radius"].float().cpu().numpy(),
                 lv["offset"].float().cpu().numpy()) for lv in out["levels"]]

    return fn


def load_model_from_run(run_dir: str | Path, ckpt: str, device):
    from src.detect.model import build_model
    from src.utils import load_checkpoint

    run_dir = Path(run_dir)
    cfg = load_det_config(run_dir / RESOLVED_CONFIG_NAME)
    state = load_checkpoint(run_dir / f"{ckpt}.pt", map_location="cpu")
    model = build_model(cfg)
    model.load_state_dict(state["model"])
    return cfg, model.to(device).eval(), state


def main(argv: list[str] | None = None) -> int:
    import torch

    args = build_parser().parse_args(argv)
    run_dir = Path(args.run_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg, model, state = load_model_from_run(run_dir, args.ckpt, device)
    ds = args.dataset or cfg.get("dataset", "luna16")
    data_dir = Path(args.data_dir or f"data/detect_3d/{ds}")
    splits = Path(args.splits or f"data/splits/detect_{ds}.json")
    params = infer_params(cfg, args.stride, args.score_thresh, args.nms_siou)
    n_boot = int(cfg["eval"]["n_boot"] if args.n_boot is None else args.n_boot)
    seed = int(cfg["eval"]["boot_seed"] if args.seed is None else args.seed)
    out_root = Path(args.out_dir) if args.out_dir else run_dir
    js = json.loads(splits.read_text(encoding="utf-8"))
    fn = torch_model_fn(model, device, bool(cfg["train"]["amp"]))
    for split in SPLITS_EVAL[ds]:
        ids = [str(s) for s in js.get(split, [])]
        if not ids:
            continue
        summ, per_scan = evaluate_split(fn, data_dir, ids, cfg, params, n_boot, seed, batch=infer_batch(device))
        meta = {"dataset": ds, "split": split, "ckpt": args.ckpt, "epoch": state.get("epoch"),
                "run_dir": run_dir.as_posix(), "splits": splits.as_posix(),
                "splits_sha256": js.get("content_sha256"), "params": params,
                "hit_min_mm": float(cfg["eval"]["hit_min_mm"]), "n_boot": n_boot, "boot_seed": seed,
                "device": str(device)}
        out = write_eval_outputs(out_root / f"eval_det_{ds}_{split}_{args.ckpt}", summ, per_scan, meta)
        ci = summ.get("cpm_ci95", {})
        print(f"[eval_det] {ds}/{split} ({len(ids)} scan): CPM {summ['cpm']:.4f} "
              f"[{ci.get('low', float('nan')):.4f}, {ci.get('high', float('nan')):.4f}] | "
              f"sens {', '.join(f'{k}:{v:.3f}' for k, v in summ['sens_at_fps'].items())} | "
              f"R@1 {summ['recall@1']:.3f} R@5 {summ['recall@5']:.3f} | tâm lệch TB "
              f"{summ['center_error_mm']['mean']:.2f} mm → {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
