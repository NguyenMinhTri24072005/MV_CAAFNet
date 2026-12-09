"""Xuất model bundle ONNX từ một run đã huấn luyện (SPECS §11.1–11.2, OPEN_ISSUES I4 / Y2, Y10).

    uv run python -m src.export_bundle --run-dir experiments/lidc/caaf_hausdorff_s42 --version 1.0.0 \
        [--ckpt last] [--bundle-id caafseg-lidc-caaf_hausdorff] [--out-dir models] [--opset 17] \
        [--parity-data data/processed/nsclc/test.h5] [--parity-n 256]

Cần torch + onnx + onnxruntime (chạy Colab hoặc CI có torch CPU); torch chỉ import lười trong `export_bundle()` nên
`build_parser()` và các hàm ghi bundle dùng được ở Local (contract test, test đơn vị).

Bundle `<out-dir>/<bundle-id>/<version>/`:
    bundle.yaml  model.onnx  weights.pt  config_resolved.yaml  eval/<eval_dir>/results.json  SHA256SUMS
- `model.onnx`: `ExportWrapper` trả `(prob, w)` thay cho dict, trục batch động, đầu vào `x float32 [N, 1, 64, 64]`.
- **Cổng parity** trên `--parity-n` patch thật: `max |prob_onnx − prob_torch| ≤ 1e-3` và tỷ lệ pixel nhị phân trùng
  `≥ 99,99%` (ngưỡng `eval.threshold`). Không đạt → không ghi bundle (thư mục tạm bị xóa), mã thoát 1.
- `weights.pt` = `last.pt["model"]` (state_dict, bỏ trạng thái optimizer); `SHA256SUMS` = `"<sha256>  <tệp>"` sắp theo
  đường dẫn; **mã băm bundle** = SHA-256 của `SHA256SUMS` (khớp `caafseg.bundle.bundle_digest`).
- In dòng `registry.yaml` mẫu với `stage: candidate`. Chỉ dùng trên mã đóng băng (import `src.models`, không sửa).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import inspect
import json
import platform
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.utils import RESOLVED_CONFIG_NAME, REPO_ROOT, load_config

INTERFACE_VERSION = 1
PREPROC_VERSION = 1
# [F] Y20: 1e-4 → 1e-3 (2026-12-09). Sai số làm tròn fp32 giữa ORT CPU và PyTorch CPU ở mô hình có PAM (softmax trên
# 4.096 vị trí) đo được 9,4e-5–1,1e-4 với bin_agree = 1,0; mặt nạ do điều kiện nhị phân (giữ nguyên ≥ 99,99%) quyết định.
PARITY_MAX_ABS = 1e-3
PARITY_MIN_AGREE = 0.9999
DEFAULT_MAX_BATCH = 8
SUMS_NAME = "SHA256SUMS"
SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,127}$")   # khớp caafseg.bundle.ID_RE
PREPROC_KEYS = ("patch_size", "hu_floor", "hu_window", "pad_value_hu", "resample_mm", "center_mode")
# [A] Miền đã kiểm định = tiêu chí chọn ca NSCLC Phase 10 (độ dày / khoảng cách lát ≤ 2,5 mm, đường kính 2D ≤ 30 mm);
# spacing trong mặt phẳng lấy từ patches.csv của --parity-data nếu có.
DOMAIN_DEFAULT = {"slice_thickness_mm": [0.0, 2.5], "slice_spacing_mm": [0.0, 2.5], "diameter_mm": [0.0, 30.0]}
LICENSE = "Mã nguồn & trọng số dùng cho nghiên cứu; dữ liệu huấn luyện LIDC-IDRI / LUNA16 theo giấy phép TCIA (CC BY 3.0)."
INTENDED_USE = ("Phân đoạn bán tự động nốt phổi ≤ 30 mm trên CT ngực axial từ một điểm click, cho nghiên cứu / giảng dạy.")
DISCLAIMER = "Công cụ nghiên cứu, không phải thiết bị y tế, không dùng cho chẩn đoán."


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Xuất model bundle ONNX (SPECS §11.2)")
    p.add_argument("--run-dir", required=True, help="Thư mục run (có config_resolved.yaml, <ckpt>.pt)")
    p.add_argument("--ckpt", default="last", choices=["last", "best"], help="Checkpoint nguồn (mặc định last)")
    p.add_argument("--version", required=True, help="Phiên bản semver X.Y.Z của bundle")
    p.add_argument("--bundle-id", default=None, help="Mặc định caafseg-<dataset>-<config_stem>")
    p.add_argument("--out-dir", default="models", help="MODEL_STORE (mặc định models/)")
    p.add_argument("--opset", type=int, default=17, help="ONNX opset (mặc định 17)")
    p.add_argument("--parity-data", default="data/processed/nsclc/test.h5", help="Tệp .h5 có dataset `image` cho parity")
    p.add_argument("--parity-n", type=int, default=256, help="Số patch kiểm parity (mặc định 256)")
    return p


# ---------------------------------------------------------------------------
# Hàm không cần torch (test được ở Local)
# ---------------------------------------------------------------------------
def config_stem(run_dir: str | Path) -> str:
    """Tên cấu hình gốc của run: `overrides.json["config"]` (ví dụ `configs/caaf_hausdorff.yaml` → `caaf_hausdorff`)."""
    run_dir = Path(run_dir)
    ov = run_dir / "overrides.json"
    if ov.is_file():
        cfg = json.loads(ov.read_text(encoding="utf-8")).get("config")
        if cfg:
            return Path(cfg).stem
    name = run_dir.name.split("__")[0]
    return name.rsplit("_s", 1)[0] if "_s" in name else name


def default_bundle_id(dataset: str, stem: str) -> str:
    return f"caafseg-{dataset}-{stem}".lower()


def parity_stats(p_ref: np.ndarray, p_new: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    a = np.asarray(p_ref, dtype=np.float32)
    b = np.asarray(p_new, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"shape khác nhau: {a.shape} vs {b.shape}")
    agree = float(((a >= threshold) == (b >= threshold)).mean()) if a.size else 1.0
    return {"n_patches": int(a.shape[0]), "max_abs_diff": float(np.abs(a - b).max()) if a.size else 0.0,
            "bin_agree": agree, "threshold": float(threshold)}


def parity_ok(stats: dict[str, float], max_abs: float = PARITY_MAX_ABS, min_agree: float = PARITY_MIN_AGREE) -> bool:
    return stats["max_abs_diff"] <= max_abs and stats["bin_agree"] >= min_agree


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def write_sha256sums(bundle_dir: str | Path) -> str:
    """Ghi `SHA256SUMS` cho mọi tệp (trừ chính nó), trả mã băm bundle = SHA-256 của `SHA256SUMS`."""
    bundle_dir = Path(bundle_dir)
    lines = []
    for p in sorted(bundle_dir.rglob("*"), key=lambda q: q.relative_to(bundle_dir).as_posix()):
        rel = p.relative_to(bundle_dir).as_posix()
        if p.is_file() and rel != SUMS_NAME:
            lines.append(f"{sha256_file(p)}  {rel}")
    (bundle_dir / SUMS_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sha256_file(bundle_dir / SUMS_NAME)


def preprocessing_block(data_cfg_path: str | Path = REPO_ROOT / "configs" / "data.yaml") -> dict[str, Any]:
    common = yaml.safe_load(Path(data_cfg_path).read_text(encoding="utf-8"))["common"]
    block = {"preproc_version": PREPROC_VERSION, **{k: common[k] for k in PREPROC_KEYS}}
    block["orientation"] = ("LPS: trục mảng (Z, Y, X) theo (S, P, L), direction đơn vị — như LUNA16 .mhd hướng đơn vị / "
                            "LIDC IOP [1,0,0,0,1,0]; ca nằm sấp được lật về hướng này (P1-BUG2)")
    return block


def collect_eval(run_dir: str | Path, ckpt: str) -> tuple[dict[str, Any], list[Path]]:
    """Khối `metrics` (summary của mọi `eval_*_<ckpt>/results.json`) và danh sách thư mục để chép vào `eval/`."""
    run_dir = Path(run_dir)
    metrics, dirs = {}, []
    for d in sorted(run_dir.glob(f"eval_*_{ckpt}")):
        rj = d / "results.json"
        if not rj.is_file():
            continue
        res = json.loads(rj.read_text(encoding="utf-8"))
        summ = res.get("summary") or {}
        dice = (res.get("metrics") or {}).get("dice") or {}
        metrics[d.name] = {
            "dataset": res.get("dataset"),
            "split": res.get("split"),
            "dice_patch_mean": dice.get("mean") if isinstance(dice, dict) else dice,
            "dice_patient_mean": summ.get("dice_patient_mean"),
            "dice_global": summ.get("dice_global"),
            "n_patients": summ.get("n_patients"),
            "report": f"eval/{d.name}/results.json",
        }
        dirs.append(d)
    return metrics, dirs


def domain_block(parity_data: str | Path | None) -> dict[str, Any]:
    dom: dict[str, Any] = {k: list(v) for k, v in DOMAIN_DEFAULT.items()}
    dom["spacing_yx_mm"] = None
    if parity_data:
        csv = Path(parity_data).parent / "patches.csv"
        if csv.is_file():
            import pandas as pd

            df = pd.read_csv(csv, usecols=lambda c: c in {"spacing_x", "spacing_y"})
            if len(df):
                vals = pd.concat([df[c] for c in df.columns])
                dom["spacing_yx_mm"] = [round(float(vals.min()), 4), round(float(vals.max()), 4)]
                dom["source"] = f"{csv.parent.name}/patches.csv + tiêu chí chọn ca NSCLC Phase 10"
    return dom


def build_bundle_meta(*, bundle_id: str, version: str, run_dir: Path, ckpt: str, cfg: dict, git_commit: str,
                      opset: int, parity: dict, latency_ms: dict | None, metrics: dict, domain: dict,
                      preprocessing: dict) -> dict[str, Any]:
    try:
        source_run = run_dir.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        source_run = "/".join(run_dir.resolve().parts[-3:])
    return {
        "id": bundle_id,
        "version": version,
        "created": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit,
        "source_run": source_run,
        "ckpt": ckpt,
        "train_dataset": cfg["dataset"],
        "model": {"name": cfg["model"]["name"], "aaf_mode": cfg["aaf"]["mode"], "loss": cfg["loss"]["name"],
                  "seed": int(cfg["seed"])},
        "license": LICENSE,
        "intended_use": INTENDED_USE,
        "disclaimer": DISCLAIMER,
        "interface": {
            "interface_version": INTERFACE_VERSION,
            "input": {"name": "x", "dtype": "float32", "shape": ["N", 1, 64, 64],
                      "description": "HU đã floor, cắt patch, cửa sổ về [0, 1] (preprocessing)"},
            "outputs": [{"name": "prob", "dtype": "float32", "shape": ["N", 1, 64, 64], "description": "sau sigmoid"},
                        {"name": "w", "dtype": "float32", "shape": ["N", 2], "optional": True,
                         "description": "trọng số AAC (w1 PA, w2 CA); hằng với mô hình không adaptive"}],
        },
        "preprocessing": preprocessing,
        "postprocessing": {
            "threshold": float(cfg["eval"]["threshold"]),
            "propagation": {"stop_after_empty": 1, "max_half_extent_mm": 20.0, "recenter_iters": 1,
                            "component": "3D 26-liên thông chứa / gần điểm click nhất"},
        },
        "metrics": metrics,
        "domain": domain,
        "runtime": {"onnx_opset": int(opset), "parity": parity, "latency_ms": latency_ms,
                    "max_batch": DEFAULT_MAX_BATCH},
    }


def registry_line(meta: dict, digest: str) -> str:
    return (f"- {{id: {meta['id']}, version: \"{meta['version']}\", uri: \"file://{meta['id']}/{meta['version']}\", "
            f"sha256: {digest}, stage: candidate}}")


def write_bundle_files(tmp_dir: Path, meta: dict, run_dir: Path, eval_dirs: list[Path]) -> str:
    """Ghi `bundle.yaml`, chép `config_resolved.yaml` + `eval/`, rồi `SHA256SUMS` (model.onnx / weights.pt đã có sẵn)."""
    (tmp_dir / "bundle.yaml").write_text(yaml.safe_dump(meta, sort_keys=False, allow_unicode=True), encoding="utf-8")
    shutil.copy2(run_dir / RESOLVED_CONFIG_NAME, tmp_dir / RESOLVED_CONFIG_NAME)
    for d in eval_dirs:
        dst = tmp_dir / "eval" / d.name
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(d / "results.json", dst / "results.json")
    return write_sha256sums(tmp_dir)


def read_parity_images(path: str | Path, n: int) -> np.ndarray:
    import h5py

    with h5py.File(path, "r") as f:
        total = int(f["image"].shape[0])
        if total == 0:
            raise ValueError(f"{path} không có patch nào")
        idx = np.unique(np.linspace(0, total - 1, min(int(n), total)).round().astype(int))
        return np.asarray(f["image"][idx], dtype=np.float32)


# ---------------------------------------------------------------------------
# Phần cần torch
# ---------------------------------------------------------------------------
def make_export_wrapper(model):
    import torch

    class ExportWrapper(torch.nn.Module):
        """`ResUNetFamily` trả dict → bộ `(prob, w)`; `w` hằng (0,5/0,5 hoặc theo mode) khi mô hình không có AAC."""

        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            out = self.inner(x)
            w = out.get("w")
            if w is None:
                w = torch.full((x.shape[0], 2), 0.5, dtype=x.dtype, device=x.device) + 0.0 * x.mean(dim=(1, 2, 3))[:, None]
            return out["prob"], w

    return ExportWrapper(model)


def export_onnx(wrapper, path: Path, opset: int) -> None:
    import torch

    dummy = torch.zeros(2, 1, 64, 64, dtype=torch.float32)
    kwargs: dict[str, Any] = dict(input_names=["x"], output_names=["prob", "w"], opset_version=int(opset),
                                  dynamic_axes={"x": {0: "N"}, "prob": {0: "N"}, "w": {0: "N"}}, do_constant_folding=True)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False   # exporter TorchScript: hỗ trợ dynamic_axes ổn định
    torch.onnx.export(wrapper, (dummy,), str(path), **kwargs)


def torch_probs(wrapper, x: np.ndarray, batch: int = 32) -> np.ndarray:
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(wrapper(torch.from_numpy(x[i:i + batch]))[0].float().numpy())
    return np.concatenate(out)


def onnx_session(path: Path):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def onnx_probs(sess, x: np.ndarray, batch: int = DEFAULT_MAX_BATCH) -> np.ndarray:
    return np.concatenate([sess.run(["prob"], {"x": x[i:i + batch]})[0] for i in range(0, len(x), batch)])


def measure_latency(sess, x: np.ndarray, reps: int = 5) -> dict[str, Any]:
    out = {"device": f"CPU {platform.processor() or platform.machine()}", "n_threads": "mặc định ORT"}
    for bs in (1, DEFAULT_MAX_BATCH):
        xb = x[:bs] if len(x) >= bs else np.repeat(x[:1], bs, axis=0)
        sess.run(["prob"], {"x": xb})
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            sess.run(["prob"], {"x": xb})
            ts.append((time.perf_counter() - t0) * 1000.0 / bs)
        out[f"per_patch_bs{bs}"] = round(float(np.median(ts)), 2)
    return out


def export_bundle(run_dir: str | Path, version: str, ckpt: str = "last", bundle_id: str | None = None,
                  out_dir: str | Path = "models", opset: int = 17, parity_data: str | Path | None = None,
                  parity_n: int = 256) -> dict[str, Any]:
    if not SEMVER_RE.match(str(version)):
        raise ValueError(f"--version phải theo semver X.Y.Z, nhận {version!r}")
    run_dir = Path(run_dir)
    cfg = load_config(run_dir / RESOLVED_CONFIG_NAME)
    bundle_id = bundle_id or default_bundle_id(cfg["dataset"], config_stem(run_dir))
    if not ID_RE.match(bundle_id):
        raise ValueError(f"--bundle-id không hợp lệ (chữ thường, số, '._-'): {bundle_id!r}")
    import torch  # lười: chỉ cần khi thực sự xuất

    from src.models import build_model
    from src.utils import git_commit, load_checkpoint

    dest = Path(out_dir) / bundle_id / version
    if dest.exists():
        raise FileExistsError(f"bundle đã tồn tại: {dest} — tăng --version (bundle bất biến)")
    state = load_checkpoint(run_dir / f"{ckpt}.pt", map_location="cpu")
    model = build_model(cfg)
    model.load_state_dict(state["model"])
    model.eval()
    wrapper = make_export_wrapper(model).eval()
    threshold = float(cfg["eval"]["threshold"])

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{bundle_id}-{version}-", dir=out_dir))
    try:
        export_onnx(wrapper, tmp / "model.onnx", opset)
        x = read_parity_images(parity_data, parity_n) if parity_data else np.random.default_rng(0).random(
            (int(parity_n), 1, 64, 64), dtype=np.float32)
        sess = onnx_session(tmp / "model.onnx")
        stats = parity_stats(torch_probs(wrapper, x), onnx_probs(sess, x), threshold)
        stats["data"] = Path(parity_data).as_posix() if parity_data else "random"
        stats["passed"] = parity_ok(stats)
        print(f"[parity] {stats}")
        if not stats["passed"]:
            raise RuntimeError(f"parity KHÔNG đạt (max|Δ| ≤ {PARITY_MAX_ABS}, bin_agree ≥ {PARITY_MIN_AGREE}): {stats}")
        latency = measure_latency(sess, x)
        torch.save({k: v.detach().cpu() for k, v in state["model"].items()}, tmp / "weights.pt")
        metrics, eval_dirs = collect_eval(run_dir, ckpt)
        meta = build_bundle_meta(bundle_id=bundle_id, version=version, run_dir=run_dir, ckpt=ckpt, cfg=cfg,
                                 git_commit=git_commit(), opset=opset, parity=stats, latency_ms=latency,
                                 metrics=metrics, domain=domain_block(parity_data), preprocessing=preprocessing_block())
        meta["source_commit"] = (run_dir / "commit.txt").read_text(encoding="utf-8").strip() \
            if (run_dir / "commit.txt").is_file() else None
        digest = write_bundle_files(tmp, meta, run_dir, eval_dirs)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp.rename(dest)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    line = registry_line(meta, digest)
    print(f"Đã ghi bundle: {dest}\nsha256 (SHA256SUMS): {digest}\nDòng registry.yaml mẫu:\n  {line}")
    return {"bundle_dir": str(dest), "sha256": digest, "parity": stats, "registry_line": line}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        export_bundle(args.run_dir, args.version, args.ckpt, args.bundle_id, args.out_dir, args.opset,
                      args.parity_data, args.parity_n)
    except (RuntimeError, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
