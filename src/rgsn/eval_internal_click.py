"""Phase 20 — đường cơ sở 3D nội bộ `A0` / `A0+stop` từ một điểm click (SPECS §20.6, PLAN 20.1).

Chạy ở gốc repo bằng môi trường của backend (ONNX Runtime CPU, không torch):

    uv run --project app/backend python -X utf8 -m src.rgsn.eval_internal_click \
        --luna16-dir D:/.../LUNA16 --lidc-dir D:/.../LIDC-IDRI

- Dữ liệu: CT + DICOM-SEG gốc của các scan thuộc `luna16 val`, `luna16 test`, `lidc test`, đọc bằng `preprocess_25d.read_scan`
  (hàm đóng băng; tập nốt được đối chiếu với split; cụm `R > 4` bị loại). Không đọc tập `train` và không chạm NSCLC.
- Click = trọng tâm 2D (làm tròn) của lát đồng thuận có diện tích lớn nhất, giống `click_eval` với `jitter = 0`.
- `A0` = bundle production với tùy chọn mặc định. `A0+stop` = cùng trọng số, bật §20.5, ở hai chế độ:
  `click` (không có r̂) và `radius` (có `r̃` nhiễu theo Phép đo 2, §20.3 mục 3; `--radius-repeats` lần rút mỗi nốt). Chế độ
  `radius` giữ nguyên điểm click để chênh lệch chỉ do bán kính và quy tắc dừng.
- `δ ∈ {0,5; 0,75; 1,0}` được chọn trên **`luna16 val`** theo Dice 3D trung bình của hai chế độ, rồi khóa; hai tập `test` chỉ chạy
  `A0` và `A0+stop` với đúng δ đã khóa.
- Gộp: lần rút → nốt → bệnh nhân; KTC 95% bootstrap theo bệnh nhân.
- Resume theo scan (`--cache-dir`), kết quả cũ chỉ được dùng khi cùng bundle, split, seed và danh sách biến thể.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np

from src.data.ct_utils import save_csv_atomic, save_json_atomic, save_text_atomic
from src.rgsn import preprocess_25d as P25
from src.rgsn.sampling_25d import MAX_RATERS, max_half_extent_mm, noisy_radius
from src.utils import git_commit, load_config

EVAL_VERSION = 1
DELTAS = (0.5, 0.75, 1.0)
MODES = ("click", "radius")
VAL, TESTS = ("luna16", "val"), (("luna16", "test"), ("lidc", "test"))
STEM = "baseline_internal_click_eval"
METRICS = ["dice_3d", "iou_3d", "rel_volume_err", "abs_rel_volume_err", "diam_2d_err_mm", "abs_diam_2d_err_mm",
           "z_min_err", "z_max_err", "failure", "fp_slices", "has_fp_slice", "hit_ceiling"]
XY_MARGIN_PX = 100       # patch 64 px quanh tâm đã dịch tối đa 32 px không bao giờ chạm mép vùng cắt


# ---------------------------------------------------------------------------
# Biến thể
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Variant:
    name: str                       # "A0" | "A0+stop"
    mode: str = "none"              # "none" (A0) | "click" | "radius"
    delta: float | None = None

    @property
    def key(self) -> str:
        return self.name if self.delta is None else f"{self.name}|{self.mode}|{self.delta:g}"


def variants_for(deltas) -> list[Variant]:
    return [Variant("A0")] + [Variant("A0+stop", m, float(d)) for m in MODES for d in deltas]


def options_for(v: Variant, radius_mm: float | None):
    from caafseg.segment import SegmentOptions

    if v.delta is None:
        return SegmentOptions()
    return SegmentOptions(radius_mm=radius_mm if v.mode == "radius" else None, tracked_propagation=True,
                          adaptive_extent=True, centroid_jump_factor=v.delta)


def nodule_rng(seed: int, nodule_id: str) -> np.random.Generator:
    """Bộ sinh số riêng của từng nốt, không phụ thuộc thứ tự chạy."""
    return np.random.default_rng([int(seed), int.from_bytes(hashlib.sha256(nodule_id.encode()).digest()[:8], "little")])


# ---------------------------------------------------------------------------
# Chạy một nốt
# ---------------------------------------------------------------------------
class CachedModel:
    """Bọc bundle, nhớ xác suất theo nội dung patch: các biến thể của cùng một nốt chỉ suy luận một lần."""

    def __init__(self, bundle):
        self.prep, self.threshold, self.domain = bundle.prep, bundle.threshold, bundle.domain
        self.label, self.postprocessing = bundle.label, bundle.postprocessing
        self._predict, self._cache = bundle.model.predict, {}
        self.model = SimpleNamespace(predict=self.predict, max_batch=bundle.model.max_batch)

    def clear(self) -> None:
        self._cache.clear()

    def predict(self, x: np.ndarray):
        keys = [hashlib.blake2b(p.tobytes(), digest_size=16).digest() for p in x]
        todo = [i for i, k in enumerate(keys) if k not in self._cache]
        if todo:
            prob = np.asarray(self._predict(x[todo])[0], dtype=np.float32)
            self._cache.update({keys[i]: p for i, p in zip(todo, prob)})
        return np.stack([self._cache[k] for k in keys]), None


def crop_case(hu: np.ndarray, gt: np.ndarray, gt_z0: int, click, spacing_zyx, extent_mm: float):
    """Khối nhỏ quanh nốt cho cùng kết quả `segment` với cả khối, nhanh hơn nhiều: `(Volume, gt, click)` cục bộ."""
    from caafseg.io import Volume

    nz, h, w = hu.shape
    z, y, x = click
    dz = int(math.ceil(extent_mm / spacing_zyx[0])) + 2
    ys, xs = np.nonzero(gt.any(axis=0))
    z_lo, z_hi = max(min(z - dz, gt_z0), 0), min(max(z + dz + 1, gt_z0 + len(gt)), nz)
    y_lo, y_hi = max(min(y - XY_MARGIN_PX, int(ys[0])), 0), min(max(y + XY_MARGIN_PX, int(ys[-1]) + 1), h)
    x_lo, x_hi = max(min(x - XY_MARGIN_PX, int(xs.min())), 0), min(max(x + XY_MARGIN_PX, int(xs.max()) + 1), w)
    sub = np.ascontiguousarray(hu[z_lo:z_hi, y_lo:y_hi, x_lo:x_hi])
    g = np.zeros(sub.shape, dtype=np.uint8)
    g[gt_z0 - z_lo:gt_z0 - z_lo + len(gt)] = gt[:, y_lo:y_hi, x_lo:x_hi]
    vol = Volume(sub, tuple(spacing_zyx), (0.0, 0.0, 0.0), (1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0), {"format": "internal"})
    return vol, g, (z - z_lo, y - y_lo, x - x_lo)


def run_nodule(model: CachedModel, scan: P25.Scan, nod: P25.Nodule, nodule_id: str, variants: list[Variant], seed: int,
               radius_repeats: int) -> list[dict[str, Any]]:
    from caafseg.eval.click_eval import compare_masks, gt_click
    from caafseg.segment import SegmentError, segment

    model.clear()
    gt = nod.cmask.astype(np.uint8)
    zc, yc, xc = gt_click(gt)
    click = (zc + nod.z0, yc, xc)
    r_gt = nod.diameter_mm / 2.0
    rng = nodule_rng(seed, nodule_id)
    radii = [noisy_radius(r_gt, rng) for _ in range(radius_repeats)]
    extent = max([options_for(variants[0], None).max_half_extent_mm] + [max_half_extent_mm(r) for r in radii])
    vol, g, c = crop_case(scan.hu, gt, nod.z0, click, scan.spacing_zyx, extent)
    rows = []
    for v in variants:
        for rep, r in enumerate(radii if v.mode == "radius" else [None]):
            try:
                res = segment(vol, c, model, options_for(v, r))
                pred, flags, err = res.mask, res.flags, None
            except SegmentError as exc:
                pred, flags, err = None, [], str(exc)
            m = compare_masks(pred, g, vol.spacing_zyx)
            rows.append({"nodule_id": nodule_id, "variant": v.name, "mode": v.mode, "delta": v.delta, "repeat": rep,
                         "radius_mm": r, "r_gt_mm": r_gt, "num_raters": nod.num_raters, "click_z": click[0],
                         "click_y": click[1], "click_x": click[2], **m,
                         "hit_ceiling": float("max_half_extent_reached" in flags), "error": err})
    return rows


# ---------------------------------------------------------------------------
# Chạy một tập, resume theo scan
# ---------------------------------------------------------------------------
@dataclass
class Settings:
    raw_dirs: dict[str, Path]
    index_dir: Path
    splits_dir: Path
    cache_dir: Path
    seed: int = 2024
    radius_repeats: int = 5
    limit: int | None = None
    cfg: dict = field(default_factory=dict)


def _prefetch(jobs: list[dict]) -> Iterator[tuple[dict, Any]]:
    """Đọc trước đúng một scan ở luồng nền trong lúc đang suy luận (ổ cứng cơ vẫn chỉ có một luồng đọc)."""
    def load(job):
        try:
            scan = P25.read_scan(job)
            P25.check_against_split(job, scan)
            return scan
        except Exception as exc:  # noqa: BLE001 — ghi lỗi của scan rồi đi tiếp
            return exc

    with ThreadPoolExecutor(max_workers=1) as pool:
        nxt = pool.submit(load, jobs[0]) if jobs else None
        for i, job in enumerate(jobs):
            scan = nxt.result()
            nxt = pool.submit(load, jobs[i + 1]) if i + 1 < len(jobs) else None
            yield job, scan


def run_split(bundle, dataset: str, split: str, variants: list[Variant], st: Settings) -> tuple[list[dict], dict]:
    """Mọi dòng kết quả của một tập + thống kê (`errors`, `excluded`)."""
    lock = P25.load_split_lock(st.splits_dir / f"{dataset}.json")
    out = st.cache_dir / f"{dataset}_{split}"
    jobs = P25.build_jobs(dataset, st.raw_dirs[dataset], st.raw_dirs["lidc"], st.index_dir, lock, out, st.cfg, st.limit,
                          (split,))
    key = {"eval_version": EVAL_VERSION, "bundle": bundle.digest, "splits": lock.sha256, "seed": st.seed,
           "radius_repeats": st.radius_repeats, "variants": [v.key for v in variants]}
    fingerprint = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    rows, todo, excluded, errors = [], [], [], []
    for job in jobs:
        bad = P25.excluded_nodules(job)
        excluded += bad
        job["bad_ids"] = {e["nodule_id"] for e in bad}
        job["cache"] = out / f"{job['series_uid']}.json"
        if len(bad) == len(job["wanted"]):
            continue
        if job["cache"].exists():
            old = json.loads(job["cache"].read_text(encoding="utf-8"))
            if old["fingerprint"] == fingerprint:
                rows += old["rows"]
                continue
        todo.append(job)
    print(f"{dataset} {split}: {len(jobs)} scan, {len(jobs) - len(todo)} đã có, {len(todo)} cần chạy", flush=True)
    model, t0 = CachedModel(bundle), time.time()
    for i, (job, scan) in enumerate(_prefetch(todo), 1):
        if isinstance(scan, Exception):
            errors.append({"series_uid": job["series_uid"], "patient_id": job["patient_id"],
                           "error": f"{type(scan).__name__}: {scan}"})
            print(f"  [{i}/{len(todo)}] {job['patient_id']}: LỖI {scan}", flush=True)
            continue
        new = []
        for nod in scan.nodules:
            nid = P25.make_nodule_id(job["patient_id"], job["scan_idx"], nod.nodule_idx)
            if nod.nodule_idx in job["wanted"] and nid not in job["bad_ids"]:
                base = {"dataset": dataset, "split": split, "patient_id": job["patient_id"], "series_uid": job["series_uid"]}
                new += [{**base, **r} for r in run_nodule(model, scan, nod, nid, variants, st.seed, st.radius_repeats)]
        save_json_atomic(job["cache"], {"fingerprint": fingerprint, "key": key, "rows": new})
        rows += new
        a0 = [r["dice_3d"] for r in new if r["variant"] == "A0"]
        eta = (time.time() - t0) / i * (len(todo) - i)
        print(f"  [{i}/{len(todo)}] {job['patient_id']}: {len(a0)} nốt, Dice 3D A0 = {100 * np.mean(a0):.1f}% "
              f"(còn ~{eta / 60:.0f} phút)", flush=True)
    return rows, {"n_scans": len(jobs), "errors": errors, "excluded_r_gt_4": excluded}


# ---------------------------------------------------------------------------
# Gộp & chọn δ
# ---------------------------------------------------------------------------
def patient_table(rows: list[dict]):
    """`DataFrame` chỉ số theo bệnh nhân (trung bình lần rút → nốt → bệnh nhân)."""
    import pandas as pd

    df = pd.DataFrame(rows)
    per_nodule = df.groupby(["patient_id", "nodule_id"])[METRICS].mean()
    return per_nodule.groupby("patient_id").mean()


def summarize_variant(rows: list[dict], n_boot: int, seed: int) -> dict[str, Any]:
    from src.external_report import bootstrap_mean_ci

    tab = patient_table(rows)
    out: dict[str, Any] = {"n_patients": len(tab), "n_nodules": len({r["nodule_id"] for r in rows}), "n_runs": len(rows)}
    for m in METRICS:
        v = tab[m].to_numpy(dtype=np.float64)
        v = v[np.isfinite(v)]
        lo, hi = bootstrap_mean_ci(v, n_boot, seed)
        out[m] = {"mean": float(v.mean()) if len(v) else None, "ci95": [lo, hi], "n": int(len(v))}
    return out


def by_variant(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(Variant(r["variant"], r["mode"], r["delta"]).key, []).append(r)
    return out


def summarize_rows(rows: list[dict], n_boot: int, seed: int) -> dict[str, Any]:
    """`{khóa_biến_thể: {..., "vs_A0": kiểm định ghép cặp Dice theo bệnh nhân}}`."""
    from src.external_report import patient_paired_test

    groups = by_variant(rows)
    base = patient_table(groups["A0"])["dice_3d"]
    out = {}
    for key, g in groups.items():
        out[key] = summarize_variant(g, n_boot, seed)
        if key != "A0" and len(base) > 1:
            out[key]["vs_A0"] = patient_paired_test(patient_table(g)["dice_3d"], base, n_boot, seed)
    return out


def select_delta(rows: list[dict], deltas=DELTAS) -> tuple[float, dict[str, dict[str, float]]]:
    """δ có Dice 3D (theo bệnh nhân) trung bình hai chế độ cao nhất; bằng nhau thì lấy δ nhỏ hơn."""
    groups = by_variant(rows)
    table = {}
    for d in deltas:
        t = {m: float(patient_table(groups[Variant("A0+stop", m, float(d)).key])["dice_3d"].mean()) for m in MODES}
        table[f"{d:g}"] = {**t, "mean": sum(t.values()) / len(MODES)}
    best = max(deltas, key=lambda d: (round(table[f"{d:g}"]["mean"], 12), -d))
    return float(best), table


# ---------------------------------------------------------------------------
# Báo cáo
# ---------------------------------------------------------------------------
REPORT_ROWS = [("Dice 3D (%)", "dice_3d", 100, 2), ("IoU 3D (%)", "iou_3d", 100, 2),
               ("Sai số thể tích (%)", "rel_volume_err", 100, 1), ("\\|Sai số thể tích\\| (%)", "abs_rel_volume_err", 100, 1),
               ("Sai số đường kính 2D (mm)", "diam_2d_err_mm", 1, 2), ("\\|Δz_min\\| (lát)", "z_min_err", 1, 2),
               ("\\|Δz_max\\| (lát)", "z_max_err", 1, 2), ("Lát dương tính giả / nốt", "fp_slices", 1, 2),
               ("Chạm trần lan truyền (%)", "hit_ceiling", 100, 1), ("Thất bại (%)", "failure", 100, 1)]


def _cell(b: dict, k: int, nd: int) -> str:
    if b["mean"] is None:
        return "—"
    lo, hi = b["ci95"]
    return f"{b['mean'] * k:.{nd}f}" + (f" [{lo * k:.{nd}f}; {hi * k:.{nd}f}]" if lo is not None else "")


def render_table(summary: dict[str, Any], delta: float) -> list[str]:
    cols = [("A0", "A0"), ("A0+stop, click tay", Variant("A0+stop", "click", delta).key),
            ("A0+stop, có r̃", Variant("A0+stop", "radius", delta).key)]
    lines = ["| Chỉ số | " + " | ".join(c for c, _ in cols) + " |", "|---|---|---|---|"]
    lines += [f"| {label} | " + " | ".join(_cell(summary[k][m], s, nd) for _, k in cols) + " |"
              for label, m, s, nd in REPORT_ROWS]
    diffs = []
    for _, k in cols[1:]:
        t = summary[k].get("vs_A0")
        if not t or t["diff_ci95"][0] is None:
            diffs.append("—")
            continue
        mean = 100 * (summary[k]["dice_3d"]["mean"] - summary["A0"]["dice_3d"]["mean"])
        p = t.get("wilcoxon_p")
        diffs.append(f"{mean:+.2f} [{t['diff_ci95'][0]:+.2f}; {t['diff_ci95'][1]:+.2f}]"
                     + (f", p = {p:.3g}" if p is not None and math.isfinite(p) else ""))
    return lines + ["| Δ Dice so với A0 (điểm %, Wilcoxon) | — | " + " | ".join(diffs) + " |"]


def render_md(payload: dict[str, Any]) -> str:
    m, delta = payload["meta"], payload["locked_delta"]
    lines = ["# Đường cơ sở 3D nội bộ từ điểm click: `A0` và `A0+stop` (SPECS §20.6)", ""]
    if m["limit"]:
        lines += [f"> **Bản chạy thử `--limit {m['limit']}`: số liệu không dùng để báo cáo hay chọn δ.**", ""]
    lines += [
        f"- Mô hình: `{m['model']}`, ngưỡng {m['threshold']}, ONNX Runtime CPU. Sinh lúc {m['created']}, commit `{m['git_commit'][:7]}`.",
        "- Đọc CT + DICOM-SEG gốc. Mặt nạ thật = đồng thuận ≥ 50% bác sĩ của từng cụm nốt, bỏ cụm có hơn 4 bác sĩ.",
        "- Click = trọng tâm lát đồng thuận lớn nhất, giống nhau ở mọi biến thể. Chế độ có `r̃` lấy bán kính thật cộng nhiễu "
        f"Phép đo 2, {m['radius_repeats']} lần rút mỗi nốt; tâm không cộng nhiễu.",
        f"- Gộp theo nốt rồi theo bệnh nhân. KTC 95% bootstrap theo bệnh nhân ({m['n_boot']} mẫu, seed {m['seed']}).", "",
        f"## Chọn δ trên LUNA16 val → **δ = {delta:g}** (đã khóa trước khi chạy hai tập test)", "",
        "| δ | Click tay | Có r̃ | Trung bình |", "|---|---|---|---|"]
    lines += [f"| {d} | {100 * t['click']:.3f} | {100 * t['radius']:.3f} | {100 * t['mean']:.3f} |"
              for d, t in payload["delta_sweep_val_dice"].items()]
    titles = {"luna16_val": "LUNA16 val (tập dùng để chọn δ)", "luna16_test": "LUNA16 test", "lidc_test": "LIDC-IDRI test"}
    for key, block in payload["splits"].items():
        s = block["summary"]
        base = key.removesuffix("_unseen")
        title = titles[base] + ("" if key == base else ", chỉ bệnh nhân không thuộc train/val của mô hình")
        lines += ["", f"## {title}", "", f"{s['A0']['n_patients']} bệnh nhân, {s['A0']['n_nodules']} nốt.", ""]
        if block.get("note"):
            lines += [block["note"], ""]
        lines += render_table(s, delta)
        if block.get("errors"):
            lines += ["", "Scan lỗi:"] + [f"- `{e['patient_id']}`: {e['error']}" for e in block["errors"]]
    return "\n".join(lines + [""])


# ---------------------------------------------------------------------------
def training_patients(bundle, splits_dir: Path) -> tuple[str | None, set[str]]:
    """Bệnh nhân `train` + `val` của bộ dữ liệu đã huấn luyện bundle (đọc từ `bundle.yaml`)."""
    ds = str(bundle.meta.get("train_dataset") or "")
    if ds not in P25.DATASETS:
        ds = next((d for d in P25.DATASETS if f"-{d}-" in bundle.id), "")
    if not ds:
        return None, set()
    lock = P25.load_split_lock(splits_dir / f"{ds}.json")
    return ds, {p for p, s in lock.split_of_patient.items() if s in ("train", "val")}


def run_eval(bundle, st: Settings, out_dir: str | Path, n_boot: int = 10000, deltas=DELTAS) -> dict[str, Any]:
    blocks: dict[str, Any] = {}
    all_rows, info = run_split(bundle, *VAL, variants_for(deltas), st)
    if info["errors"]:
        raise RuntimeError(f"luna16 val còn {len(info['errors'])} scan lỗi — chưa được khóa δ: {info['errors'][:3]}")
    delta, sweep = select_delta(all_rows, deltas)
    print(f"Khóa δ = {delta:g} từ luna16 val: {sweep}", flush=True)
    blocks["luna16_val"] = {"summary": summarize_rows(all_rows, n_boot, st.seed), **info}
    train_ds, seen = training_patients(bundle, st.splits_dir)
    for ds, split in TESTS:
        rows, info = run_split(bundle, ds, split, variants_for([delta]), st)
        all_rows = all_rows + rows
        block: dict[str, Any] = {"summary": summarize_rows(rows, n_boot, st.seed), **info}
        n_pat = len({r["patient_id"] for r in rows})
        n_seen = len({r["patient_id"] for r in rows} & seen)
        block["n_patients_in_model_train_val"] = n_seen
        blocks[f"{ds}_{split}"] = block
        if n_seen:
            block["note"] = (f"{n_seen}/{n_pat} bệnh nhân của tập này thuộc train/val của mô hình (huấn luyện trên {train_ds}), "
                             "nên bảng dưới đây không phải đánh giá trên bệnh nhân mới; xem bảng kế tiếp.")
            unseen = [r for r in rows if r["patient_id"] not in seen]
            if unseen:
                blocks[f"{ds}_{split}_unseen"] = {"summary": summarize_rows(unseen, n_boot, st.seed)}
    payload = {
        "meta": {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_commit": git_commit(), "eval_version": EVAL_VERSION,
                 "model": bundle.label, "bundle_sha256": bundle.digest, "threshold": bundle.threshold, "seed": st.seed,
                 "radius_repeats": st.radius_repeats, "n_boot": n_boot, "limit": st.limit, "max_raters": MAX_RATERS,
                 "model_train_dataset": train_ds},
        "locked_delta": delta, "delta_selected_on": "luna16_val", "delta_sweep_val_dice": sweep, "splits": blocks,
    }
    out = Path(out_dir)
    stem = STEM + (f"_limit{st.limit}" if st.limit else "")
    save_csv_atomic(out / f"{stem}.csv", all_rows)
    save_json_atomic(out / f"{stem}.json", payload)
    save_text_atomic(out / f"{stem}.md", render_md(payload))
    print(f"Đã ghi {out / stem}.md, .json, .csv", flush=True)
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Đường cơ sở 3D nội bộ A0 / A0+stop từ điểm click (SPECS §20.6)")
    p.add_argument("--luna16-dir", required=True, help="Thư mục LUNA16 gốc (.mhd)")
    p.add_argument("--lidc-dir", required=True, help="Thư mục LIDC-IDRI gốc (CT + SEG DICOM)")
    p.add_argument("--index-dir", default="data/index")
    p.add_argument("--splits-dir", default="data/splits", help="Thư mục chứa luna16.json, lidc.json")
    p.add_argument("--config", default="configs/data.yaml", help="Config dữ liệu đã đóng băng (chỉ đọc)")
    p.add_argument("--model-store", default="models", help="MODEL_STORE chứa bundle")
    p.add_argument("--model", default=None, help="id@version (mặc định bundle production)")
    p.add_argument("--out-dir", default="reports/rgsn", help="Thư mục báo cáo")
    p.add_argument("--cache-dir", default="experiments/rgsn/internal_click", help="Kết quả từng scan để resume")
    p.add_argument("--radius-repeats", type=int, default=5, help="Số lần rút r̃ mỗi nốt")
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--limit", type=int, default=None, help="Chỉ chạy N scan mỗi tập (chạy thử, tên tệp có hậu tố)")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    from caafseg.bundle import load_model

    st = Settings({"luna16": Path(a.luna16_dir), "lidc": Path(a.lidc_dir)}, Path(a.index_dir), Path(a.splits_dir),
                  Path(a.cache_dir), a.seed, a.radius_repeats, a.limit, load_config(a.config))
    payload = run_eval(load_model(a.model_store, a.model), st, a.out_dir, a.n_boot)
    return 1 if any(b.get("errors") for b in payload["splits"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())
