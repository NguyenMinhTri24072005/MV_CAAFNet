"""Đánh giá theo kịch bản người dùng: CT nguyên khối + click có sai lệch → mặt nạ 3D (SPECS §11.5, PLAN 11.5).

    cd app/backend
    uv run python -X utf8 -m caafseg.eval.click_eval --raw-dir ../../data/NSCLC-Radiogenomics \
        --model-store ../../models [--model id@version] [--jitter-px 0 3 6] [--repeats 3] [--seed 2024] \
        [--n-boot 10000] [--out-dir ../../reports/external]

- Dữ liệu: các BN trong `nsclc_selected.csv` (Phase 10, 66 BN), CT đọc từ DICOM gốc bằng `caafseg.io` (đúng đường dùng
  của sản phẩm), mặt nạ thật từ SEG bằng chính hàm đã đóng băng của Phase 10 (`read_ct_series`, `read_seg_frames`,
  `lidc_reader_slices`). Lưới voxel của hai đường đọc được đối chiếu (cùng shape, cùng HU) trước khi chấm.
- Click: trọng tâm 2D (làm tròn) của lát GT có diện tích lớn nhất, cộng nhiễu đều liên tục trên ô vuông
  `[-j, j]²` rồi làm tròn (`j ∈ --jitter-px`), tất định theo `(seed, chỉ_số_BN, j, lần_lặp)`; `j = 0` tất định nên
  chỉ chạy 1 lần. Click bị kẹp vào trong ảnh.
- Chỉ số mỗi lần chạy: Dice 3D, IoU 3D, sai số thể tích tương đối, sai số đường kính 2D lớn nhất (mm), `|Δz_min|`,
  `|Δz_max|` (lát), thất bại (không thấy nốt / mặt nạ rỗng → Dice = IoU = 0, các sai số khác bỏ trống), số lát dương
  tính giả ngoài khối u (dự đoán dương, GT rỗng), giây/ca (chỉ phần `segment`, không gồm đọc ảnh). Gộp theo BN = trung bình
  qua các lần lặp; KTC 95% bootstrap percentile theo BN (`src.external_report.bootstrap_mean_ci`).
- Đầu ra: `<out-dir>/click_eval.md`, `click_eval.json`, `click_eval_runs.csv` (mỗi dòng một lần chạy, không PHI ngoài
  mã BN của bộ dữ liệu công khai).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from caafseg import _ctutils  # noqa: F401 — đưa gốc repo vào sys.path để import src.*
from caafseg.bundle import Bundle, load_model
from caafseg.io import read_volume
from caafseg.measure import measure
from caafseg.segment import SegmentError, SegmentOptions, segment

METRICS = ["dice_3d", "iou_3d", "rel_volume_err", "abs_rel_volume_err", "diam_2d_err_mm", "abs_diam_2d_err_mm",
           "z_min_err", "z_max_err", "failure", "fp_slices", "has_fp_slice", "seconds"]
PCT_METRICS = {"dice_3d", "iou_3d", "rel_volume_err", "abs_rel_volume_err", "failure", "has_fp_slice"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Đánh giá click → mặt nạ 3D trên NSCLC (SPECS §11.5)")
    p.add_argument("--raw-dir", required=True, help="Thư mục NSCLC-Radiogenomics (có CT/, SEG/)")
    p.add_argument("--selected", default=None, help="Danh sách ca (mặc định <raw-dir>/nsclc_selected.csv)")
    p.add_argument("--model-store", default="models", help="MODEL_STORE chứa bundle (+ registry.yaml)")
    p.add_argument("--model", default=None, help="id@version hoặc thư mục bundle (mặc định bundle production)")
    p.add_argument("--jitter-px", type=int, nargs="+", default=[0, 3, 6], help="Các mức nhiễu click (px)")
    p.add_argument("--repeats", type=int, default=3, help="Số lần lặp mỗi mức nhiễu > 0")
    p.add_argument("--seed", type=int, default=2024, help="Seed nhiễu click và bootstrap")
    p.add_argument("--n-boot", type=int, default=10000, help="Số mẫu bootstrap theo bệnh nhân")
    p.add_argument("--out-dir", default="reports/external", help="Thư mục báo cáo")
    return p


# ---------------------------------------------------------------------------
# Hàm thuần (test đơn vị)
# ---------------------------------------------------------------------------
def gt_click(gt: np.ndarray) -> tuple[int, int, int]:
    """Lát có diện tích GT lớn nhất (lát nhỏ nhất nếu hòa) + trọng tâm 2D làm tròn."""
    areas = gt.reshape(gt.shape[0], -1).sum(1)
    if not areas.any():
        raise ValueError("mặt nạ thật rỗng")
    z = int(np.argmax(areas))
    ys, xs = np.nonzero(gt[z])
    return z, int(round(float(ys.mean()))), int(round(float(xs.mean())))


def jitter_click(click, jitter: int, seed: int, case_idx: int, rep: int, shape) -> tuple[int, int, int]:
    z, y, x = click
    if jitter <= 0:
        return int(z), int(y), int(x)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(case_idx), int(jitter), int(rep)]))
    dy, dx = rng.uniform(-jitter, jitter, size=2)
    return (int(z), int(np.clip(round(y + dy), 0, shape[1] - 1)), int(np.clip(round(x + dx), 0, shape[2] - 1)))


def compare_masks(pred: np.ndarray | None, gt: np.ndarray, spacing_zyx) -> dict[str, float]:
    g = np.asarray(gt) > 0
    nan = float("nan")
    if pred is None or not np.asarray(pred).any():
        return {"dice_3d": 0.0, "iou_3d": 0.0, "rel_volume_err": nan, "abs_rel_volume_err": nan,
                "diam_2d_err_mm": nan, "abs_diam_2d_err_mm": nan, "z_min_err": nan, "z_max_err": nan,
                "failure": 1.0, "fp_slices": 0.0, "has_fp_slice": 0.0}
    p = np.asarray(pred) > 0
    inter = float((p & g).sum())
    sp, sg = float(p.sum()), float(g.sum())
    dice = 2 * inter / (sp + sg)
    iou = inter / float((p | g).sum())
    d2p = _ctutils.compute_nodule_diameters(p, spacing_zyx)[1]
    d2g = _ctutils.compute_nodule_diameters(g, spacing_zyx)[1]
    zp = np.nonzero(p.any(axis=(1, 2)))[0]
    zg_any = g.any(axis=(1, 2))
    zg = np.nonzero(zg_any)[0]
    fp = int((p.any(axis=(1, 2)) & ~zg_any).sum())
    return {"dice_3d": dice, "iou_3d": iou, "rel_volume_err": (sp - sg) / sg, "abs_rel_volume_err": abs(sp - sg) / sg,
            "diam_2d_err_mm": d2p - d2g, "abs_diam_2d_err_mm": abs(d2p - d2g),
            "z_min_err": float(abs(int(zp[0]) - int(zg[0]))), "z_max_err": float(abs(int(zp[-1]) - int(zg[-1]))),
            "failure": 0.0, "fp_slices": float(fp), "has_fp_slice": float(fp > 0)}


def summarize(runs: list[dict[str, Any]], n_boot: int, seed: int) -> dict[str, Any]:
    """Gộp theo BN (trung bình qua lần lặp) rồi trung bình + KTC 95% bootstrap theo BN, cho từng mức nhiễu."""
    import pandas as pd

    from src.external_report import bootstrap_mean_ci

    df = pd.DataFrame(runs)
    out: dict[str, Any] = {}
    for j, g in df.groupby("jitter_px", sort=True):
        per_pat = g.groupby("patient_id")[METRICS].mean(numeric_only=True)
        block: dict[str, Any] = {"n_patients": int(len(per_pat)), "n_runs": int(len(g))}
        for m in METRICS:
            v = per_pat[m].to_numpy(dtype=np.float64)
            fin = v[np.isfinite(v)]
            lo, hi = bootstrap_mean_ci(fin, n_boot=n_boot, seed=seed)
            block[m] = {"mean": float(fin.mean()) if len(fin) else None, "ci95": [lo, hi],
                        "median": float(np.median(fin)) if len(fin) else None, "n": int(len(fin))}
        sec = g["seconds"].to_numpy(dtype=np.float64)
        block["seconds_p95"] = float(np.percentile(sec, 95)) if len(sec) else None
        out[str(int(j))] = block
    return out


def phase10_reference(bundle: Bundle) -> dict[str, Any] | None:
    for key, val in (bundle.meta.get("metrics") or {}).items():
        if str(key).startswith("eval_ext-nsclc"):
            return {"eval_dir": key, **val}
    return None


def _fmt(block: dict, m: str) -> str:
    b = block[m]
    if b["mean"] is None:
        return "—"
    k = 100.0 if m in PCT_METRICS else 1.0
    lo, hi = b["ci95"]
    ci = f" [{lo * k:.1f}, {hi * k:.1f}]" if lo is not None else ""
    return f"{b['mean'] * k:.{1 if k == 100 else 2}f}{ci}"


def render_md(summary: dict, meta: dict) -> str:
    rows = [("Dice 3D (%)", "dice_3d"), ("IoU 3D (%)", "iou_3d"), ("Sai số thể tích tương đối (%)", "rel_volume_err"),
            ("|Sai số thể tích| (%)", "abs_rel_volume_err"), ("Sai số đường kính 2D max (mm)", "diam_2d_err_mm"),
            ("|Sai số đường kính 2D| (mm)", "abs_diam_2d_err_mm"), ("|Δz_min| (lát)", "z_min_err"),
            ("|Δz_max| (lát)", "z_max_err"), ("Tỷ lệ thất bại (%)", "failure"),
            ("Ca có lát dương tính giả (%)", "has_fp_slice"), ("Số lát dương tính giả / ca", "fp_slices"),
            ("Giây / ca (segment, CPU)", "seconds")]
    js = list(summary)
    lines = [
        "# Đánh giá click → mặt nạ 3D trên NSCLC-Radiogenomics (SPECS §11.5)",
        "",
        f"- Mô hình: `{meta['model']}` (sha256 bundle `{meta['bundle_sha256'][:12]}…`), ngưỡng {meta['threshold']}",
        f"- {meta['n_patients']} BN đọc từ DICOM gốc; mặt nạ thật từ SEG (1 người vẽ, Stanford). "
        f"Click = trọng tâm 2D lát GT lớn nhất + nhiễu đều `[-j, j]²`, seed {meta['seed']}, {meta['repeats']} lần lặp/mức (`j = 0`: 1 lần).",
        f"- Lan truyền: `stop_after_empty = {meta['options']['stop_after_empty']}`, "
        f"`max_half_extent_mm = {meta['options']['max_half_extent_mm']}`, `recenter_iters = {meta['options']['recenter_iters']}`.",
        f"- Gộp theo BN, KTC 95% bootstrap percentile theo BN ({meta['n_boot']} mẫu). CPU: {meta['cpu']}.",
        "",
        "| Chỉ số | " + " | ".join(f"jitter {j} px" for j in js) + " |",
        "|---|" + "---|" * len(js),
    ]
    for label, m in rows:
        lines.append(f"| {label} | " + " | ".join(_fmt(summary[j], m) for j in js) + " |")
    lines.append(f"| Giây / ca p95 | " + " | ".join(
        f"{summary[j]['seconds_p95']:.2f}" if summary[j]["seconds_p95"] is not None else "—" for j in js) + " |")
    ref = meta.get("phase10")
    lines += ["", "## So với Phase 10 (patch-level, tâm thật)", ""]
    if ref:
        lines.append(f"- Phase 10 `{ref['eval_dir']}`: Dice theo BN (trung bình Dice 2D các patch) = "
                     f"{ref.get('dice_patient_mean')}%; Dice gộp = {ref.get('dice_global')}%.")
        lines.append("- Chênh lệch giữa Dice 3D ở `jitter 0` và Phase 10 gồm cả khác biệt định nghĩa (Dice 3D trên khối vs "
                     "trung bình Dice 2D theo patch) lẫn phần do quy trình (lan truyền lát, định tâm lại, thành phần liên "
                     "thông); chênh lệch giữa các mức jitter là phần do sai lệch click.")
    else:
        lines.append("- Bundle không có số liệu `eval_ext-nsclc_*` trong khối `metrics`.")
    if meta.get("errors"):
        lines += ["", "## Ca không đọc được", ""] + [f"- `{e['patient_id']}`: {e['error']}" for e in meta["errors"]]
    lines += ["", "> Công cụ nghiên cứu, không phải thiết bị y tế, không dùng cho chẩn đoán. Mô hình triển khai được chọn "
              "trên chính NSCLC (§11.6) nên con số ở đây lạc quan do chọn lọc.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
def load_case(raw: Path, row: dict) -> tuple[Any, np.ndarray]:
    """`(Volume caafseg, mặt nạ GT uint8 cùng lưới)`; kiểm tra hai đường đọc cùng lưới voxel."""
    from src.data.preprocess_lidc import lidc_reader_slices, read_ct_series, read_seg_frames
    from src.data.preprocess_nsclc import find_seg_file

    ct_dir = raw / "CT" / f"{row['patient_id']}__{row['ref_ct_uid']}"
    vol = read_volume(ct_dir)
    ct = read_ct_series(ct_dir)
    if tuple(ct.vol_zyx.shape) != vol.shape or not np.array_equal(np.rint(ct.vol_zyx).astype(np.int16), vol.hu):
        raise ValueError("lưới voxel caafseg.io khác read_ct_series (hướng / thứ tự lát)")
    gt = np.zeros(vol.shape, dtype=np.uint8)
    for k, m in lidc_reader_slices(read_seg_frames(find_seg_file(raw, row)), ct).items():
        gt[k] = m
    return vol, gt


def run_click_eval(raw_dir: str | Path, selected: str | Path | None = None, model_store: str | Path = "models",
                   model: str | None = None, jitter_px=(0, 3, 6), repeats: int = 3, seed: int = 2024,
                   n_boot: int = 10000, out_dir: str | Path = "reports/external",
                   options: SegmentOptions | None = None, limit: int | None = None) -> dict[str, Any]:
    from src.data.preprocess_nsclc import load_selected

    raw = Path(raw_dir)
    sel = load_selected(selected or raw / "nsclc_selected.csv")
    if limit:
        sel = sel.head(int(limit))
    bundle = load_model(model_store, model)
    opts = options or SegmentOptions()
    runs, errors = [], []
    for ci, row in enumerate(sel.to_dict("records")):
        pid = str(row["patient_id"])
        try:
            vol, gt = load_case(raw, row)
        except Exception as exc:  # noqa: BLE001 — ghi lại rồi bỏ qua ca
            errors.append({"patient_id": pid, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[{ci + 1}/{len(sel)}] {pid}: LỖI {exc}", flush=True)
            continue
        base = gt_click(gt)
        for j in jitter_px:
            for r in range(1 if int(j) == 0 else int(repeats)):
                click = jitter_click(base, int(j), seed, ci, r, vol.shape)
                t0 = time.perf_counter()
                try:
                    res = segment(vol, click, bundle, opts)
                    pred, flags, err = res.mask, res.flags, None
                except SegmentError as exc:
                    pred, flags, err = None, [], str(exc)
                sec = time.perf_counter() - t0
                rec = {"patient_id": pid, "jitter_px": int(j), "repeat": r, "click_zyx": list(click),
                       "gt_click_zyx": list(base), **compare_masks(pred, gt, vol.spacing_zyx), "seconds": sec,
                       "flags": ";".join(flags), "error": err}
                runs.append(rec)
        dj0 = next((x["dice_3d"] for x in runs if x["patient_id"] == pid and x["jitter_px"] == min(jitter_px)), float("nan"))
        print(f"[{ci + 1}/{len(sel)}] {pid}: Dice3D(j={min(jitter_px)}) = {dj0 * 100:.1f}%", flush=True)
    if not runs:
        raise RuntimeError(f"không chạy được ca nào: {errors[:3]}")
    summary = summarize(runs, n_boot, seed)
    meta = {
        "created": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": bundle.label, "bundle_sha256": bundle.digest, "threshold": bundle.threshold,
        "n_patients": len({r["patient_id"] for r in runs}), "n_selected": int(len(sel)),
        "jitter_px": [int(j) for j in jitter_px], "repeats": int(repeats), "seed": int(seed), "n_boot": int(n_boot),
        "options": {"stop_after_empty": opts.stop_after_empty, "max_half_extent_mm": opts.max_half_extent_mm,
                    "recenter_iters": opts.recenter_iters},
        "cpu": f"{platform.processor() or platform.machine()} ({platform.system()})",
        "phase10": phase10_reference(bundle), "errors": errors,
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    pd.DataFrame(runs).to_csv(out / "click_eval_runs.csv", index=False)
    payload = {"meta": meta, "summary": summary}
    (out / "click_eval.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default),
                                         encoding="utf-8")
    (out / "click_eval.md").write_text(render_md(summary, meta), encoding="utf-8")
    print(f"Đã ghi {out / 'click_eval.md'}, click_eval.json, click_eval_runs.csv")
    return payload


def _json_default(o):
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return str(o)


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    run_click_eval(a.raw_dir, a.selected, a.model_store, a.model, a.jitter_px, a.repeats, a.seed, a.n_boot, a.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
