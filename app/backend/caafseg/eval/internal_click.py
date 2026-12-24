"""Dice 3D từ một điểm bấm trên tập `test` nội bộ, cho nhiều bộ phân đoạn: bằng chứng cổng G1 của `evaluate_bundle` (SPECS §14.2).

    PYTHONPATH=app/backend:. python -m caafseg.eval.internal_click --models <ứng viên> <production> \\
        --luna16-dir <LUNA16> --lidc-dir <LIDC-IDRI> --out <kết quả>.csv

Mọi mô hình chạy trên cả LUNA16 test và LIDC-IDRI test, cùng CT gốc, cùng điểm bấm (tâm lát có nốt lớn nhất, không có bán kính), cùng cách
chấm với `src.rgsn.eval_internal_click`; thiết lập lan truyền lấy từ `bundle.yaml`. Mỗi ca chụp chỉ đọc một lần. Có cache theo ca và theo mã
băm của bundle nên chạy lại là chạy tiếp. Cột `seg` ghi `id@version`, để `evaluate_bundle` lọc đúng mô hình khi bảng có nhiều mô hình.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from caafseg.bundle import load_model  # noqa: E402

DATASETS = ("luna16", "lidc")


def run_scan(bundles: dict[str, Any], job: dict[str, Any], scan: Any, seed: int = 2024) -> dict[str, list[dict[str, Any]]]:
    """`{id@version: các dòng}` của một ca chụp."""
    from src.rgsn import eval_internal_click as E
    from src.rgsn import preprocess_25d as P25

    out: dict[str, list[dict[str, Any]]] = {}
    for label, bundle in bundles.items():
        out[label] = []
        for nod in scan.nodules:
            nid = P25.make_nodule_id(job["patient_id"], job["scan_idx"], nod.nodule_idx)
            if nod.nodule_idx in job["wanted"] and nid not in job["bad_ids"]:
                r = E.run_nodule(bundle, scan, nod, nid, [E.Variant("A0")], seed, 0)[0]           # A0 = thiết lập mặc định của bundle
                out[label].append({"dataset": job["dataset"], "split": "test", "patient_id": job["patient_id"], "nodule_id": nid,
                                   "num_raters": nod.num_raters, "seg": label, "dice_3d": r["dice_3d"], "iou_3d": r["iou_3d"],
                                   "failure": r["failure"], "error": r["error"]})
    return out


def run_dataset(models: dict[str, Any], ds: str, a: argparse.Namespace) -> list[dict[str, Any]]:
    from src.rgsn import eval_internal_click as E
    from src.rgsn import preprocess_25d as P25
    from src.utils import load_config

    lock = P25.load_split_lock(Path(a.splits_dir) / f"{ds}.json")
    raw = {"luna16": a.luna16_dir, "lidc": a.lidc_dir}[ds]
    jobs = P25.build_jobs(ds, Path(raw), Path(a.lidc_dir), Path(a.index_dir), lock, Path(a.cache_dir), load_config(a.config), a.limit, ("test",))
    wrapped = {k: E.CachedModel(b) for k, b in models.items()}
    rows, todo = [], []
    for job in jobs:
        job["bad_ids"] = {e["nodule_id"] for e in P25.excluded_nodules(job)}
        job["need"] = {}
        for label, b in models.items():
            c = Path(a.cache_dir) / b.digest[:16] / f"{ds}_{lock.sha256[:8]}" / f"{job['series_uid']}.json"
            if c.is_file():
                rows += json.loads(c.read_text(encoding="utf-8"))
            else:
                job["need"][label] = c
        if job["need"] and len(job["bad_ids"]) < len(job["wanted"]):
            todo.append(job)
    print(f"{ds}: {len(jobs)} ca, cần chạy {len(todo)}", flush=True)
    t0, errors = time.time(), 0
    for i, (job, scan) in enumerate(E._prefetch(todo), 1):
        if isinstance(scan, Exception):
            errors += 1
            print(f"  LỖI {job['patient_id']}: {type(scan).__name__}: {scan}", flush=True)
            continue
        for label, new in run_scan({k: wrapped[k] for k in job["need"]}, job, scan).items():
            c = job["need"][label]
            c.parent.mkdir(parents=True, exist_ok=True)
            tmp = c.with_suffix(".tmp")
            tmp.write_text(json.dumps(new, ensure_ascii=False), encoding="utf-8")
            tmp.replace(c)
            rows += new
        if i % 10 == 0 or i == len(todo):
            print(f"  [{i}/{len(todo)}] còn ~{(time.time() - t0) / i * (len(todo) - i) / 60:.0f} phút", flush=True)
    if errors:
        raise SystemExit(f"[LỖI] {ds}: {errors} ca không đọc được; sửa rồi chạy lại (có cache).")
    return rows


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Dice 3D nội bộ từ một điểm bấm cho nhiều bộ phân đoạn (cổng G1, SPECS §14.2)")
    p.add_argument("--models", nargs="+", required=True, metavar="ID@VERSION")
    p.add_argument("--luna16-dir", required=True, help="Thư mục LUNA16 gốc (.mhd)")
    p.add_argument("--lidc-dir", required=True, help="Thư mục LIDC-IDRI gốc (CT + SEG DICOM)")
    p.add_argument("--model-store", default="models")
    p.add_argument("--index-dir", default="data/index")
    p.add_argument("--splits-dir", default="data/splits")
    p.add_argument("--config", default="configs/data.yaml")
    p.add_argument("--cache-dir", default="experiments/rgsn/internal_click_models")
    p.add_argument("--out", required=True, help="CSV cho --internal-candidate / --internal-baseline")
    p.add_argument("--limit", type=int, default=None, help="Chạy thử N ca mỗi tập; kết quả không dùng để duyệt")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    models = {b.label: b for b in (load_model(a.model_store, m) for m in a.models)}
    df = pd.DataFrame([r for ds in DATASETS for r in run_dataset(models, ds, a)])
    df = df.sort_values(["dataset", "seg", "patient_id", "nodule_id"], kind="stable")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.groupby(["dataset", "seg"]).agg(benh_nhan=("patient_id", "nunique"), not_=("nodule_id", "nunique"), dice_3d=("dice_3d", "mean")).to_string())
    print(f"→ {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
