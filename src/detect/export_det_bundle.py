"""Xuất Detector bundle ONNX từ một run `train_det` — SPECS §15.4, OPEN_ISSUES `Z7`, `Z9`.

    uv run python -m src.detect.export_det_bundle --run-dir experiments/detect/luna16/scpm_baseline_s42 --version 1.0.0 \
        [--ckpt best] [--bundle-id caafdet-luna16-scpm_baseline] [--out-dir models] [--opset 17] \
        [--parity-data data/detect_3d/luna16] [--parity-n 16] [--sw-stride-cpu 64]

Bundle `<out-dir>/caafdet-<train_ds>-<config>/<X.Y.Z>/`:
    bundle.yaml  model.onnx  weights.pt  config_resolved.yaml  eval/<eval_det_*>/results.json  SHA256SUMS
- `model.onnx`: `DetExportWrapper` trả `(prob_s4, radius_s4, offset_s4[, prob_s2, …])`, trục batch động, đầu vào
  `x float32 [N, C_in, 96, 96, 96]` (`vol_hu` int16 chuẩn hóa theo `norm_mode`, `C_in = 4` khi `coord_maps`).
- **Cổng parity** trên `--parity-n` (16) cửa sổ 3D thật lấy từ `--parity-data` (nửa quanh nốt trong `targets.csv`, nửa
  ngẫu nhiên trong khối): `max|ΔM_C| ≤ 1e-3` trên mọi ô, `max|ΔM_R| ≤ 5e-3 mm` trên các ô có thể thành ứng viên
  (`M_C ≥ eval.score_thresh` ở PyTorch hoặc ONNX — `Z14`; mức lệch trên mọi ô vẫn ghi ở `max_abs_radius_mm`), và Top-5
  sau Sphere NMS của mỗi cửa sổ trùng 100% (cùng số ứng viên, mỗi tâm PyTorch có tâm ONNX lệch `< 0,1 mm`). Không đạt →
  xóa thư mục tạm, không ghi bundle, mã 1.
- `bundle.yaml`: `task: detect`, `interface_version: 1`, `preproc_version: 2` (`storage_dtype: int16`, `norm_mode`), `in_channels`, `patch_size_3d`,
  `sw_stride_cpu`, `nms_siou_thresh`, `default_score_thresh` (ngưỡng điểm đạt `1 FP/scan` trên `val` nếu đã chạy
  `eval_det`, ngược lại `0,5` [A]); `SHA256SUMS` + mã băm bundle như §11.1; in dòng `registry_detect.yaml` mẫu.
`torch`/`onnx`/`onnxruntime` chỉ import lười trong `export_det_bundle()`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import inspect
import json
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.detect import froc
from src.detect.coords_3d import (HU_WINDOW, LUNG_BOX_VERSIONS, PAD_HU_I16, PREPROC_VERSION, coord_maps, extract_window,
                                  load_scan_npz, normalize_volume)
from src.detect.det_config import in_channels, level_strides, level_tags, model_arch
from src.export_bundle import ID_RE, SEMVER_RE, config_stem, sha256_file, write_sha256sums
from src.utils import REPO_ROOT, RESOLVED_CONFIG_NAME, load_config

TASK = "detect"
INTERFACE_VERSION = 1
PARITY_MAX_PROB = 1e-3
PARITY_MAX_RADIUS_MM = 5e-3      # chỉ xét ô ứng viên (Z14)
PARITY_TOPK = 5
PARITY_CENTER_TOL_MM = 0.1
DEFAULT_SW_STRIDE_CPU = 64        # [A] Z7
DEFAULT_MAX_BATCH = 1             # [A] Z7
FALLBACK_SCORE_THRESH = 0.5       # [A] khi chưa có eval_det trên val
OPERATING_FPS = 1.0               # [A] ngưỡng mặc định của UI = điểm FROC 1 FP/scan trên val (Z12: chỉ chọn trên val)
LICENSE = "Mã nguồn & trọng số dùng cho nghiên cứu; dữ liệu huấn luyện LUNA16 / LIDC-IDRI theo giấy phép TCIA (CC BY 3.0)."
INTENDED_USE = "Gợi ý vị trí nốt phổi (tâm, bán kính) trên CT ngực để bác sĩ duyệt, cho nghiên cứu / giảng dạy."
DISCLAIMER = "Công cụ nghiên cứu, không phải thiết bị y tế, không dùng cho chẩn đoán."


# Z8: phiên bản hộp phổi của dữ liệu huấn luyện hiện hành (preprocess_3d_summary.json chưa ghi khóa lung_box_version):
# luna16 = 1 (873/888 ca tạo trước commit 41c3e17, 15 ca chạy bù sau đó là bản 2), lidc = 2 (chạy lại toàn bộ sau 41c3e17).
TRAIN_LUNG_BOX_VERSION = {"luna16": 1, "lidc": 2}
SUMMARY_NAME = "preprocess_3d_summary.json"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Xuất Detector bundle ONNX (SPECS §15.4)")
    p.add_argument("--run-dir", required=True, help="Thư mục run train_det (config_resolved.yaml, <ckpt>.pt)")
    p.add_argument("--ckpt", default="best", choices=["best", "last"], help="Checkpoint nguồn (mặc định best)")
    p.add_argument("--version", required=True, help="Phiên bản semver X.Y.Z của bundle")
    p.add_argument("--bundle-id", default=None, help="Mặc định caafdet-<dataset>-<config_stem>")
    p.add_argument("--out-dir", default="models", help="MODEL_STORE (mặc định models/)")
    p.add_argument("--opset", type=int, default=17, help="ONNX opset (mặc định 17)")
    p.add_argument("--parity-data", default=None, help="Thư mục .npz + targets.csv (mặc định data/detect_3d/<dataset>)")
    p.add_argument("--parity-n", type=int, default=16, help="Số cửa sổ 3D kiểm parity (mặc định 16)")
    p.add_argument("--sw-stride-cpu", type=int, default=DEFAULT_SW_STRIDE_CPU,
                   help="Bước cửa sổ trượt khi suy luận CPU ghi vào bundle.yaml (mặc định 64, Z7)")
    return p


# ---------------------------------------------------------------------------
# Hàm không cần torch (test được ở Local)
# ---------------------------------------------------------------------------
def default_bundle_id(dataset: str, stem: str) -> str:
    return f"caafdet-{dataset}-{stem}".lower()


def resolve_train_lung_box_version(train_dataset: str, data_dir: str | Path | None = None) -> int:
    """Phiên bản hộp phổi của tập huấn luyện, ghi vào `bundle.yaml` để đường phục vụ cắt đúng như lúc train (`Z8`).

    Ưu tiên khóa `lung_box_version` trong `<data_dir>/preprocess_3d_summary.json` (chỉ khi tệp đó đúng là của
    `train_dataset`); không có → `TRAIN_LUNG_BOX_VERSION`. Tập lạ hoặc giá trị không hợp lệ → `ValueError`, không đoán."""
    ds = str(train_dataset)
    path = Path(data_dir) / SUMMARY_NAME if data_dir else None
    version = None
    if path is not None and path.is_file():
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("dataset") == ds:
            version = summary.get("lung_box_version")
    if version is None:
        version = TRAIN_LUNG_BOX_VERSION.get(ds)
    if version not in LUNG_BOX_VERSIONS:
        raise ValueError(f"không xác định được lung_box_version của tập huấn luyện {ds!r} (nhận {version!r}, "
                         f"cần thuộc {LUNG_BOX_VERSIONS}) — ghi khóa này vào {SUMMARY_NAME}")
    return int(version)


def parity_windows(data_dir: str | Path | None, n: int, patch: int, coord: bool, seed: int = 0,
                   norm_mode: str = "zscore", hu_window=HU_WINDOW) -> tuple[np.ndarray, list[dict]]:
    """`(x [n, C, P, P, P] float32, info)`: nửa cửa sổ quanh nốt (`targets.csv`), nửa ngẫu nhiên, chuẩn hóa đúng
    `norm_mode` của run; thiếu dữ liệu → khối ngẫu nhiên (ghi `source: random`)."""
    rng = np.random.default_rng(int(seed))
    n = int(n)
    C = 4 if coord else 1
    data_dir = Path(data_dir) if data_dir else None
    paths = {p.stem: p for p in data_dir.glob("*.npz")} if data_dir and data_dir.is_dir() else {}
    scans = sorted(paths)
    if not scans:
        x = rng.random((n, C, patch, patch, patch), dtype=np.float32)
        return x, [{"source": "random"} for _ in range(n)]
    tg_path = data_dir / "targets.csv"
    tg = pd.read_csv(tg_path, dtype={"scan_id": str}) if tg_path.is_file() else pd.DataFrame()
    tg = tg[tg["scan_id"].isin(scans)] if len(tg) else tg
    n_pos = min(n // 2, len(tg))
    picks: list[tuple[str, np.ndarray | None]] = []
    if n_pos:
        rows = tg.iloc[np.sort(rng.choice(len(tg), n_pos, replace=False))]
        picks += [(str(r.scan_id), np.array([r.z, r.y, r.x], np.float64)) for r in rows.itertuples()]
    picks += [(str(scans[int(rng.integers(len(scans)))]), None) for _ in range(n - n_pos)]
    xs, info = [], []
    cache: dict = {}
    for sid, ctr in picks:
        if sid not in cache:
            cache[sid] = load_scan_npz(paths[sid])
        sc = cache[sid]
        vol = sc.vol_hu
        if ctr is not None:
            start = np.rint(ctr - (patch - 1) / 2.0 + rng.integers(-8, 9, 3)).astype(np.int64)
        else:
            start = np.array([int(rng.integers(0, max(s - patch, 0) + 1)) for s in vol.shape], np.int64)
        img = normalize_volume(extract_window(vol, start, patch), norm_mode, hu_mean=sc.hu_mean, hu_std=sc.hu_std,
                               hu_window=hu_window)[None]
        xs.append(np.concatenate([img, coord_maps(start, vol.shape, patch)]) if coord else img)
        info.append({"source": "nodule" if ctr is not None else "random_window", "scan_id": sid,
                     "start": start.tolist()})
    return np.stack(xs).astype(np.float32), info


def window_topk(levels: list[tuple[np.ndarray, np.ndarray, np.ndarray]], b: int, strides, patch: int,
                score_thresh: float, nms_siou: float, nms_min_dist: float, k: int = PARITY_TOPK) -> np.ndarray:
    c = [froc.decode_window(p[b], r[b], o[b], int(R), (0, 0, 0), score_thresh, None, patch, 0.0)
         for (p, r, o), R in zip(levels, strides)]
    return froc.sphere_nms(np.concatenate(c), nms_siou, nms_min_dist, k)


def topk_match(a: np.ndarray, b: np.ndarray, tol_mm: float = PARITY_CENTER_TOL_MM) -> bool:
    """Hai tập Top-K trùng 100%: cùng số ứng viên và mỗi tâm của `a` có một tâm riêng của `b` lệch `< tol_mm`."""
    a, b = np.asarray(a).reshape(-1, 5), np.asarray(b).reshape(-1, 5)
    if len(a) != len(b):
        return False
    used = np.zeros(len(b), bool)
    for row in a:
        d = np.sqrt(((b[:, :3] - row[:3]) ** 2).sum(1))
        d[used] = np.inf
        j = int(np.argmin(d)) if len(d) else -1
        if j < 0 or d[j] >= tol_mm:
            return False
        used[j] = True
    return True


def det_parity_stats(ref, new, strides, patch: int, score_thresh: float, nms_siou: float,
                     nms_min_dist: float = 3.0) -> dict[str, Any]:
    """So sánh đầu ra PyTorch (`ref`) và ONNX (`new`) — list theo mức các bộ `(prob, radius, offset)`.

    Bán kính có hai số đo (`Z14`): `max_abs_radius_mm` trên mọi ô (chỉ ghi lại) và `max_abs_radius_cand_mm` trên ô có
    `prob ≥ score_thresh` ở ít nhất một bản (dùng cho cổng — ô dưới ngưỡng bị `decode_window` loại nên bán kính ở đó
    không vào kết quả nào). Không có ô ứng viên nào → `max_abs_radius_cand_mm` lấy mức lệch trên mọi ô."""
    d_prob = max(float(np.max(np.abs(np.asarray(r[0], np.float64) - np.asarray(n[0], np.float64))))
                 for r, n in zip(ref, new))
    d_rad = max(float(np.max(np.abs(np.asarray(r[1], np.float64) - np.asarray(n[1], np.float64))))
                for r, n in zip(ref, new))
    cand = []
    for r, n in zip(ref, new):
        m = (np.asarray(r[0]) >= score_thresh) | (np.asarray(n[0]) >= score_thresh)
        cand.append(np.abs(np.asarray(r[1], np.float64)[m] - np.asarray(n[1], np.float64)[m]))
    cand = np.concatenate(cand)
    d_rad_cand = float(cand.max()) if cand.size else d_rad
    d_off = max(float(np.max(np.abs(np.asarray(r[2], np.float64) - np.asarray(n[2], np.float64))))
                for r, n in zip(ref, new))
    nb = int(np.shape(ref[0][0])[0])
    match = [topk_match(window_topk(ref, b, strides, patch, score_thresh, nms_siou, nms_min_dist),
                        window_topk(new, b, strides, patch, score_thresh, nms_siou, nms_min_dist)) for b in range(nb)]
    return {"n_windows": nb, "max_abs_prob": d_prob, "max_abs_radius_mm": d_rad,
            "max_abs_radius_cand_mm": d_rad_cand, "n_cand_cells": int(cand.size), "max_abs_offset": d_off,
            "topk": PARITY_TOPK, "topk_match_frac": float(np.mean(match)) if match else float("nan"),
            "score_thresh": float(score_thresh)}


def det_parity_ok(stats: dict[str, Any]) -> bool:
    return bool(stats["max_abs_prob"] <= PARITY_MAX_PROB and stats["max_abs_radius_cand_mm"] <= PARITY_MAX_RADIUS_MM
                and np.isfinite(stats["max_abs_radius_mm"]) and stats["topk_match_frac"] == 1.0)


def operating_threshold(froc_csv: str | Path | None, fps_target: float = OPERATING_FPS,
                        fallback: float = FALLBACK_SCORE_THRESH) -> tuple[float, str]:
    """Ngưỡng điểm thấp nhất mà FROC `val` còn `≤ fps_target` FP/scan → `(thresh, nguồn)`."""
    if not froc_csv or not Path(froc_csv).is_file():
        return float(fallback), "fallback"
    df = pd.read_csv(froc_csv)
    ok = df[(df["fps"] <= fps_target) & np.isfinite(df["thresholds"])]
    if not len(ok):
        return float(fallback), "fallback"
    return float(ok["thresholds"].min()), f"val FROC @ {fps_target:g} FP/scan"


def collect_det_eval(run_dir: str | Path, ckpt: str) -> tuple[dict[str, Any], list[Path]]:
    """Gom `eval_det_<ds>_<split>_<ckpt>/results.json` → `metrics` (CPM, KTC, sens, recall) + danh sách thư mục."""
    run_dir = Path(run_dir)
    metrics: dict[str, Any] = {}
    dirs = sorted(d for d in run_dir.glob(f"eval_det_*_{ckpt}") if (d / "results.json").is_file())
    for d in dirs:
        js = json.loads((d / "results.json").read_text(encoding="utf-8"))
        m = js.get("metrics", {})
        key = f"{js.get('dataset', '?')}_{js.get('split', '?')}"
        metrics[key] = {k: m.get(k) for k in ("cpm", "cpm_ci95", "sens_at_fps", "recall@1", "recall@3", "recall@5",
                                               "recall@10", "n_scans", "n_nodules", "center_error_mm")}
        metrics[key]["sw_stride"] = js.get("params", {}).get("sw_stride")
    return metrics, dirs


def build_det_bundle_meta(*, bundle_id: str, version: str, run_dir: Path, ckpt: str, cfg: dict, git_commit: str,
                          opset: int, parity: dict, latency_ms: dict | None, metrics: dict, sw_stride_cpu: int,
                          score_thresh: float, score_source: str,
                          lung_box_version: int | None = None) -> dict[str, Any]:
    if lung_box_version is None:
        lung_box_version = resolve_train_lung_box_version(cfg.get("dataset"))
    try:
        source_run = run_dir.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        source_run = "/".join(run_dir.resolve().parts[-3:])
    C = in_channels(cfg)
    P = int(cfg["data"]["patch_size"])
    strides = level_strides(cfg)
    outputs = []
    for R, tag in zip(strides, level_tags(cfg)):
        G = P // R
        outputs += [{"name": f"prob_{tag}", "dtype": "float32", "shape": ["N", 1, G, G, G], "description": "M_C sau sigmoid"},
                    {"name": f"radius_{tag}", "dtype": "float32", "shape": ["N", 1, G, G, G], "description": "M_R (mm)"},
                    {"name": f"offset_{tag}", "dtype": "float32", "shape": ["N", 3, G, G, G],
                     "description": f"M_O (đơn vị lưới, tâm = ws + (i + 0,5 + Δ)·{R})"}]
    ev = cfg["eval"]
    norm_mode = str(cfg["data"]["norm_mode"])
    hu_window = [float(v) for v in cfg["data"]["hu_window"]]
    norm_desc = ("(vol_hu − hu_mean) / max(hu_std, 1e-6) theo khối phổi" if norm_mode == "zscore"
                 else f"clip(vol_hu, {hu_window[0]:g}, {hu_window[1]:g}) → [0, 1]")
    return {
        "id": bundle_id, "version": version, "task": TASK,
        "created": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit, "source_run": source_run, "ckpt": ckpt, "train_dataset": cfg.get("dataset"),
        "model": {"name": cfg["model"]["name"], "arch": model_arch(cfg), "channels": list(cfg["model"]["channels"]),
                  "coord_maps": bool(cfg["model"]["coord_maps"]), "se_3d": bool(cfg["model"]["se_3d"]),
                  "dilated_fusion": bool(cfg["model"]["dilated_fusion"]),
                  "two_level_head": bool(cfg["model"]["two_level_head"]), "seed": int(cfg["seed"])},
        "license": LICENSE, "intended_use": INTENDED_USE, "disclaimer": DISCLAIMER,
        "interface_version": INTERFACE_VERSION, "preproc_version": PREPROC_VERSION, "storage_dtype": "int16",
        "norm_mode": norm_mode, "in_channels": C,
        "patch_size_3d": [P, P, P], "strides": strides,
        "sw_stride_cpu": int(sw_stride_cpu), "nms_siou_thresh": float(ev["nms_siou"]),
        "default_score_thresh": float(score_thresh),
        "interface": {"input": {"name": "x", "dtype": "float32", "shape": ["N", C, P, P, P],
                                "description": f"{norm_desc} (vol_hu int16 HU nguyên bản, 1 mm³, LPS, hộp phổi)"
                                               + ("; kênh 1–3 tọa độ tương đối hộp phổi" if C == 4 else "")},
                      "outputs": outputs},
        "preprocessing": {"orientation": "LPS", "spacing_mm": 1.0, "hu_floor": -1000, "lung_box_margin_mm": 20,
                          "preproc_version": PREPROC_VERSION, "storage_dtype": "int16", "norm_mode": norm_mode,
                          "hu_window": hu_window, "hu_std_min": 1e-6, "pad_value_hu": PAD_HU_I16,
                          "module": "src.detect.coords_3d", "normalize": "src.detect.coords_3d.normalize_volume",
                          # Z8: phiên bản hộp phổi của dữ liệu huấn luyện — caafseg.detect dùng đúng bản này khi phục vụ
                          "lung_box_version": int(lung_box_version)},
        "postprocessing": {"local_max_kernel": 3, "nms_siou_thresh": float(ev["nms_siou"]),
                           "nms_min_dist_mm": float(ev["nms_min_dist_mm"]), "edge_mm": float(ev["edge_mm"]),
                           "max_candidates": int(ev["max_candidates"]), "default_score_thresh": float(score_thresh),
                           "default_score_thresh_source": score_source},
        "metrics": metrics,
        "runtime": {"onnx_opset": int(opset), "parity": parity, "latency_ms": latency_ms,
                    "sw_stride_cpu": int(sw_stride_cpu), "max_batch": DEFAULT_MAX_BATCH},
    }


def registry_detect_line(meta: dict, digest: str) -> str:
    return (f"- {{id: {meta['id']}, version: \"{meta['version']}\", uri: \"file://{meta['id']}/{meta['version']}\", "
            f"sha256: {digest}, task: detect, stage: candidate}}")


def write_det_bundle_files(tmp_dir: Path, meta: dict, run_dir: Path, eval_dirs: list[Path]) -> str:
    """Ghi `bundle.yaml`, chép `config_resolved.yaml` + `eval/*/results.json`, rồi `SHA256SUMS` → mã băm bundle."""
    (tmp_dir / "bundle.yaml").write_text(yaml.safe_dump(meta, sort_keys=False, allow_unicode=True), encoding="utf-8")
    shutil.copy2(run_dir / RESOLVED_CONFIG_NAME, tmp_dir / RESOLVED_CONFIG_NAME)
    for d in eval_dirs:
        dst = tmp_dir / "eval" / d.name
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("results.json", "froc.csv"):
            if (d / name).is_file():
                shutil.copy2(d / name, dst / name)
    return write_sha256sums(tmp_dir)


# ---------------------------------------------------------------------------
# Phần cần torch / onnxruntime
# ---------------------------------------------------------------------------
def export_onnx(wrapper, path: Path, cfg: dict, opset: int) -> list[str]:
    import torch

    from src.detect.model import output_names

    P = int(cfg["data"]["patch_size"])
    names = output_names(cfg)
    dummy = torch.zeros(2, in_channels(cfg), P, P, P, dtype=torch.float32)
    axes = {"x": {0: "N"}, **{n: {0: "N"} for n in names}}
    kwargs: dict[str, Any] = dict(input_names=["x"], output_names=names, opset_version=int(opset), dynamic_axes=axes,
                                  do_constant_folding=True)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(wrapper, (dummy,), str(path), **kwargs)
    return names


def torch_levels(wrapper, x: np.ndarray, n_levels: int, batch: int = 2) -> list[tuple]:
    import torch

    outs = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            outs.append([t.float().numpy() for t in wrapper(torch.from_numpy(x[i:i + batch]))])
    flat = [np.concatenate([o[j] for o in outs]) for j in range(3 * n_levels)]
    return [tuple(flat[3 * k:3 * k + 3]) for k in range(n_levels)]


def onnx_session(path: Path):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def onnx_levels(sess, x: np.ndarray, names: list[str], batch: int = DEFAULT_MAX_BATCH) -> list[tuple]:
    outs = [sess.run(names, {"x": x[i:i + batch]}) for i in range(0, len(x), batch)]
    flat = [np.concatenate([o[j] for o in outs]) for j in range(len(names))]
    return [tuple(flat[3 * k:3 * k + 3]) for k in range(len(names) // 3)]


def measure_latency(sess, x: np.ndarray, names: list[str], reps: int = 3) -> dict[str, Any]:
    xb = x[:1]
    sess.run(names, {"x": xb})
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        sess.run(names, {"x": xb})
        ts.append((time.perf_counter() - t0) * 1000.0)
    return {"device": f"CPU {platform.processor() or platform.machine()}", "n_threads": "mặc định ORT",
            "per_window_bs1": round(float(np.median(ts)), 1)}


def export_det_bundle(run_dir: str | Path, version: str, ckpt: str = "best", bundle_id: str | None = None,
                      out_dir: str | Path = "models", opset: int = 17, parity_data: str | Path | None = None,
                      parity_n: int = 16, sw_stride_cpu: int = DEFAULT_SW_STRIDE_CPU) -> dict[str, Any]:
    if not SEMVER_RE.match(str(version)):
        raise ValueError(f"--version phải theo semver X.Y.Z, nhận {version!r}")
    run_dir = Path(run_dir)
    cfg = load_config(run_dir / RESOLVED_CONFIG_NAME)
    ds = cfg.get("dataset", "luna16")
    bundle_id = bundle_id or default_bundle_id(ds, config_stem(run_dir))
    if not ID_RE.match(bundle_id):
        raise ValueError(f"--bundle-id không hợp lệ (chữ thường, số, '._-'): {bundle_id!r}")
    pdata = parity_data if parity_data is not None else Path("data/detect_3d") / ds
    lung_box_version = resolve_train_lung_box_version(ds, pdata)
    import torch

    from src.detect.model import DetExportWrapper, build_model
    from src.utils import git_commit, load_checkpoint

    dest = Path(out_dir) / bundle_id / version
    if dest.exists():
        raise FileExistsError(f"bundle đã tồn tại: {dest} — tăng --version (bundle bất biến)")
    state = load_checkpoint(run_dir / f"{ckpt}.pt", map_location="cpu")
    model = build_model(cfg)
    model.load_state_dict(state["model"])
    wrapper = DetExportWrapper(model.eval()).eval()
    strides = level_strides(cfg)
    P = int(cfg["data"]["patch_size"])
    ev = cfg["eval"]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{bundle_id}-{version}-", dir=out_dir))
    try:
        names = export_onnx(wrapper, tmp / "model.onnx", cfg, opset)
        x, info = parity_windows(pdata, parity_n, P, in_channels(cfg) == 4, norm_mode=str(cfg["data"]["norm_mode"]),
                                 hu_window=tuple(cfg["data"]["hu_window"]))
        sess = onnx_session(tmp / "model.onnx")
        stats = det_parity_stats(torch_levels(wrapper, x, len(strides)), onnx_levels(sess, x, names), strides, P,
                                 float(ev["score_thresh"]), float(ev["nms_siou"]), float(ev["nms_min_dist_mm"]))
        stats["data"] = Path(pdata).as_posix() if info[0].get("source") != "random" else "random"
        stats["n_nodule_windows"] = sum(i.get("source") == "nodule" for i in info)
        stats["passed"] = det_parity_ok(stats)
        print(f"[parity] {stats}")
        if not stats["passed"]:
            raise RuntimeError(f"parity KHÔNG đạt (max|ΔM_C| ≤ {PARITY_MAX_PROB}, max|ΔM_R| ở ô ứng viên ≤ {PARITY_MAX_RADIUS_MM} mm, "
                               f"Top-{PARITY_TOPK} trùng 100%): {stats}")
        latency = measure_latency(sess, x, names)
        torch.save({k: v.detach().cpu() for k, v in state["model"].items()}, tmp / "weights.pt")
        metrics, eval_dirs = collect_det_eval(run_dir, ckpt)
        thr, src = operating_threshold(run_dir / f"eval_det_{ds}_val_{ckpt}" / "froc.csv")
        meta = build_det_bundle_meta(bundle_id=bundle_id, version=version, run_dir=run_dir, ckpt=ckpt, cfg=cfg,
                                     git_commit=git_commit(), opset=opset, parity=stats, latency_ms=latency,
                                     metrics=metrics, sw_stride_cpu=sw_stride_cpu, score_thresh=thr, score_source=src,
                                     lung_box_version=lung_box_version)
        meta["source_commit"] = (run_dir / "commit.txt").read_text(encoding="utf-8").strip() \
            if (run_dir / "commit.txt").is_file() else None
        digest = write_det_bundle_files(tmp, meta, run_dir, eval_dirs)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp.rename(dest)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    line = registry_detect_line(meta, digest)
    print(f"Đã ghi bundle: {dest}\nsha256 (SHA256SUMS): {digest}\nDòng registry_detect.yaml mẫu:\n  {line}")
    return {"bundle_dir": str(dest), "sha256": digest, "parity": stats, "registry_line": line,
            "sha256_sums": sha256_file(dest / "SHA256SUMS")}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        export_det_bundle(args.run_dir, args.version, args.ckpt, args.bundle_id, args.out_dir, args.opset,
                          args.parity_data, args.parity_n, args.sw_stride_cpu)
    except (RuntimeError, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
