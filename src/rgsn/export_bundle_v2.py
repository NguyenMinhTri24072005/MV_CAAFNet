"""Xuất bundle ONNX `interface_version: 2` của `RGSN-CAAFNet-2.5D` — SPECS §20.4, §20.6.

    python -m src.rgsn.export_bundle_v2 --run-dir "$DRIVE_ROOT/experiments/rgsn/luna16/a3_gauss_prior_s42" --version 2.0.0 \
        --out-dir "$DRIVE_ROOT/models" --parity-data /content/processed_25d/luna16/val.h5 [--centroid-jump-factor 0.5]

Cùng bố cục thư mục, cổng parity và `SHA256SUMS` với `src.export_bundle` (dùng lại các hàm của module đó). `bundle.yaml` thêm:

- `interface`: `interface_version: 2`, `in_channels: 3 | 4`, `channels` (ý nghĩa từng kênh);
- `scale_norm`: `{enabled, alpha, l_min_mm, l_max_mm, grid}` — hộp `L = clip(alpha·r̂, l_min, l_max)` mm; tắt, hoặc không có `r̂`,
  thì cắt cố định `64×64` px gốc;
- `prior`: `{enabled, floor, floor_z_scale, floor_z_margin_mm, floor_xy_scale}`;
- `postprocessing`: `{threshold, tracked_propagation, centroid_jump_factor, adaptive_extent}` (§20.5).

Các hằng số hình học lấy thẳng từ `sampling_25d`; phía phục vụ đối chiếu lại khi nạp và từ chối bundle có hằng số khác.
torch và onnx chỉ import khi thực sự xuất.
"""
from __future__ import annotations

import argparse
import inspect
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from src import export_bundle as V1
from src.rgsn import sampling_25d as S
from src.utils import RESOLVED_CONFIG_NAME, load_config

INTERFACE_VERSION, PREPROC_VERSION = 2, 2
CHANNELS = ("ct_z-1", "ct_z", "ct_z+1", "gaussian_prior")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Xuất bundle ONNX interface_version 2 (SPECS §20.4)")
    p.add_argument("--run-dir", required=True, help="Thư mục run của train_25d")
    p.add_argument("--ckpt", default="best", choices=["last", "best"], help="Checkpoint nguồn (chọn theo val)")
    p.add_argument("--version", required=True, help="Phiên bản semver X.Y.Z, ví dụ 2.0.0")
    p.add_argument("--bundle-id", default=None, help="Mặc định caafseg-<dataset>-<config>, thêm -s<seed> khi seed ≠ 42")
    p.add_argument("--out-dir", default="models", help="MODEL_STORE")
    p.add_argument("--opset", type=int, default=17, help="ONNX opset")
    p.add_argument("--parity-data", default=None, help="Tệp .h5 2.5D (val) cho cổng parity; bỏ trống = đầu vào ngẫu nhiên")
    p.add_argument("--parity-n", type=int, default=256, help="Số mẫu kiểm parity")
    p.add_argument("--tracked-propagation", action=argparse.BooleanOptionalAction, default=True,
                   help="Bật quy tắc dừng bám thành phần liên thông (§20.5)")
    p.add_argument("--centroid-jump-factor", type=float, default=0.5, help="δ đã khóa trên val ở bước A0+stop")
    p.add_argument("--adaptive-extent", action=argparse.BooleanOptionalAction, default=True,
                   help="Trần bán trục dọc 2,0·r̂ + 4,0 mm khi có r̂")
    return p


# ---------------------------------------------------------------------------
# bundle.yaml (không cần torch)
# ---------------------------------------------------------------------------
def default_bundle_id(cfg: dict[str, Any], run_dir: str | Path) -> str:
    """Seed khác 42 và biến thể `--set` có id riêng, nên ba seed của cùng cấu hình không ghi đè nhau."""
    name = Path(run_dir).name
    tail = name.split("__", 1)[1] if "__" in name else ""
    parts = [V1.config_stem(run_dir), *([f"s{cfg['seed']}"] if int(cfg["seed"]) != 42 else []), *([tail] if tail else [])]
    return V1.default_bundle_id(cfg["dataset"], "-".join(parts))


def scale_norm_block(enabled: bool) -> dict[str, Any]:
    return {"enabled": bool(enabled), "alpha": S.SCALE_ALPHA, "l_min_mm": S.L_MIN_MM, "l_max_mm": S.L_MAX_MM, "grid": S.GRID}


def prior_block(enabled: bool) -> dict[str, Any]:
    return {"enabled": bool(enabled), "floor": S.PRIOR_FLOOR, "floor_z_scale": S.FLOOR_Z_SCALE,
            "floor_z_margin_mm": S.FLOOR_Z_MARGIN_MM, "floor_xy_scale": S.FLOOR_XY_SCALE}


def build_meta(cfg: dict[str, Any], *, tracked: bool = True, jump_factor: float = 0.5, adaptive: bool = True,
               **common: Any) -> dict[str, Any]:
    """`common` là các tham số của `src.export_bundle.build_bundle_meta` trừ `cfg` và `preprocessing`."""
    if not (np.isfinite(jump_factor) and jump_factor > 0):
        raise ValueError(f"--centroid-jump-factor phải > 0, nhận {jump_factor}")
    ch = int(cfg["model"]["in_channels"])
    meta = V1.build_bundle_meta(cfg=cfg, preprocessing={**V1.preprocessing_block(), "preproc_version": PREPROC_VERSION},
                                **common)
    m, d = cfg["model"], cfg["data"]
    meta["model"] = {"name": m["name"], "mid_attn": m["mid_attn"], "loss": cfg["loss"]["name"],
                     "soft_target": bool(cfg["loss"]["soft_target"]), "seed": int(cfg["seed"])}
    iface = meta["interface"]
    iface.update(interface_version=INTERFACE_VERSION, in_channels=ch, channels=list(CHANNELS[:ch]))
    iface["input"].update(shape=["N", ch, S.GRID, S.GRID],
                          description="3 lát CT (z−1, z, z+1) đã cửa sổ HU về [0, 1]" + (" + kênh tiên nghiệm P" if ch == 4 else ""))
    meta["scale_norm"], meta["prior"] = scale_norm_block(d["scale_norm"]), prior_block(d["prior"])
    meta["postprocessing"].update(tracked_propagation=bool(tracked), centroid_jump_factor=float(jump_factor),
                                  adaptive_extent=bool(adaptive))
    return meta


def finalize_sums(bundle_dir: Path) -> str:
    """Ghi lại `SHA256SUMS` với xuống dòng LF (Windows ghi CRLF) rồi trả mã băm bundle."""
    sums = bundle_dir / V1.SUMS_NAME
    sums.write_bytes(sums.read_bytes().replace(b"\r\n", b"\n"))
    return V1.sha256_file(sums)


def parity_inputs(cfg: dict[str, Any], path: str | Path | None, n: int) -> tuple[np.ndarray, list[float] | None]:
    """`n` đầu vào cách đều từ `.h5` (nhánh `mixed`: cả mẫu có và không có r̂), hoặc ngẫu nhiên khi không có dữ liệu;
    kèm khoảng spacing trong mặt phẳng của tập đó cho khối `domain`."""
    ch = int(cfg["model"]["in_channels"])
    if path is None:
        return np.random.default_rng(0).random((int(n), ch, S.GRID, S.GRID), dtype=np.float32), None
    from src.rgsn.dataset_25d import Nodule25DDataset

    ds = Nodule25DDataset(path, cfg)
    idx = np.unique(np.linspace(0, len(ds) - 1, min(int(n), len(ds))).round().astype(int))
    sp = ds.index[["sy", "sx"]].to_numpy()
    return (np.stack([ds.arrays(i)["image"] for i in idx]).astype(np.float32),
            [round(float(sp.min()), 4), round(float(sp.max()), 4)])


# ---------------------------------------------------------------------------
# Phần cần torch
# ---------------------------------------------------------------------------
def export_onnx(wrapper, path: Path, in_channels: int, opset: int) -> None:
    import torch

    kwargs: dict[str, Any] = dict(input_names=["x"], output_names=["prob", "w"], opset_version=int(opset),
                                  dynamic_axes={k: {0: "N"} for k in ("x", "prob", "w")}, do_constant_folding=True)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False                              # exporter TorchScript, giống src.export_bundle
    torch.onnx.export(wrapper, (torch.zeros(2, in_channels, S.GRID, S.GRID),), str(path), **kwargs)


def export_bundle(run_dir: str | Path, version: str, ckpt: str = "best", bundle_id: str | None = None,
                  out_dir: str | Path = "models", opset: int = 17, parity_data: str | Path | None = None,
                  parity_n: int = 256, tracked: bool = True, jump_factor: float = 0.5, adaptive: bool = True) -> dict[str, Any]:
    if not V1.SEMVER_RE.match(str(version)):
        raise ValueError(f"--version phải theo semver X.Y.Z, nhận {version!r}")
    run_dir = Path(run_dir)
    cfg = load_config(run_dir / RESOLVED_CONFIG_NAME)
    bundle_id = bundle_id or default_bundle_id(cfg, run_dir)
    if not V1.ID_RE.match(bundle_id):
        raise ValueError(f"--bundle-id không hợp lệ: {bundle_id!r}")
    dest = Path(out_dir) / bundle_id / version
    if dest.exists():
        raise FileExistsError(f"bundle đã tồn tại: {dest} — tăng --version (bundle bất biến)")

    import torch

    from src.models.rgsn_caaf import build_rgsn_model
    from src.utils import git_commit, load_checkpoint

    state = load_checkpoint(run_dir / f"{ckpt}.pt", map_location="cpu")
    model = build_rgsn_model(cfg)
    model.load_state_dict(state["model"])
    wrapper = V1.make_export_wrapper(model.eval()).eval()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{bundle_id}-{version}-", dir=out_dir))
    try:
        export_onnx(wrapper, tmp / "model.onnx", model.in_channels, opset)
        (x, spacing), sess = parity_inputs(cfg, parity_data, parity_n), V1.onnx_session(tmp / "model.onnx")
        stats = V1.parity_stats(V1.torch_probs(wrapper, x), V1.onnx_probs(sess, x), float(cfg["eval"]["threshold"]))
        stats["data"] = "random" if parity_data is None else "/".join(Path(parity_data).parts[-2:])
        stats["passed"] = V1.parity_ok(stats)
        print(f"[parity] {stats}")
        if not stats["passed"]:
            raise RuntimeError(f"parity KHÔNG đạt (max|Δ| ≤ {V1.PARITY_MAX_ABS}, bin_agree ≥ {V1.PARITY_MIN_AGREE}): {stats}")
        torch.save({k: v.detach().cpu() for k, v in state["model"].items()}, tmp / "weights.pt")
        metrics, eval_dirs = V1.collect_eval(run_dir, ckpt)
        meta = build_meta(cfg, tracked=tracked, jump_factor=jump_factor, adaptive=adaptive, bundle_id=bundle_id,
                          version=version, run_dir=run_dir, ckpt=ckpt, git_commit=git_commit(), opset=opset, parity=stats,
                          latency_ms=V1.measure_latency(sess, x), metrics=metrics,
                          domain={**V1.domain_block(None), "spacing_yx_mm": spacing})
        commit = run_dir / "commit.txt"
        meta["source_commit"] = commit.read_text(encoding="utf-8").strip() if commit.is_file() else None
        V1.write_bundle_files(tmp, meta, run_dir, eval_dirs)
        digest = finalize_sums(tmp)
        del sess                                              # Windows không đổi tên được thư mục khi phiên còn mở tệp
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp.rename(dest)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    line = V1.registry_line(meta, digest)
    print(f"Đã ghi bundle: {dest}\nsha256 (SHA256SUMS): {digest}\nDòng registry.yaml mẫu:\n  {line}")
    return {"bundle_dir": str(dest), "sha256": digest, "parity": stats, "registry_line": line, "meta": meta}


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        export_bundle(a.run_dir, a.version, a.ckpt, a.bundle_id, a.out_dir, a.opset, a.parity_data, a.parity_n,
                      a.tracked_propagation, a.centroid_jump_factor, a.adaptive_extent)
    except (RuntimeError, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
