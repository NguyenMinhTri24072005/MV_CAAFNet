"""Dựng gói kết quả demo (CT + ground truth + kết quả AI) từ các ca NSCLC-Radiogenomics (SPECS §11.3 `package`).

    cd app/backend
    uv run python -X utf8 -m caafseg.eval.demo_package --raw-dir "D:/.../DATASET/NSCLC-Radiogenomics" \
        [--patients R01-108 R01-120 | --n 3] [--model-store ../../models] [--model id@version] [--no-ai] \
        [--out-dir ../../data/demo_packages]

Mỗi ca thành một tệp `demo_<patient_id>.zip` đúng định dạng gói v1 (`package.json` + `SHA256SUMS`), mở được bằng ô tải lên
duy nhất của ứng dụng (backend tự nhận diện gói) hoặc `POST /api/v1/studies/import-package`. Trong gói:

- `s001` — **ground truth**: mặt nạ SEG gốc của bộ dữ liệu (R01/Stanford, bán tự động, 1 người đọc), `origin = manual`,
  `source = external_import`, số đo tính lại bằng `caafseg.measure`.
- `s002` — **kết quả AI** (bỏ bằng `--no-ai`): mô hình (mặc định bundle production) chạy tại click = trọng tâm lát GT
  lớn nhất (`click_eval.gt_click`, không nhiễu), `origin = ai`.

Đọc CT + SEG bằng đúng đường của đánh giá 11.5 (`click_eval.load_case`: CT qua `caafseg.io`, SEG qua các hàm Phase 10 đã
đóng băng, đối chiếu cùng lưới voxel). Mỗi gói được đọc lại bằng `read_package` (6 bước kiểm tra) trước khi báo xong.

Gói chứa ảnh CT thật (dữ liệu công khai đã ẩn danh của TCIA; header đã bỏ khi ghi NIfTI) → mặc định ghi vào
`data/demo_packages/` ở gốc repo (đã gitignore), KHÔNG commit. Ghi chú chỉ chứa mã ca công khai của bộ dữ liệu.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from caafseg import __version__
from caafseg.edit import mask_to_slices, new_ai_record, new_manual_record
from caafseg.eval.click_eval import compare_masks, gt_click, load_case
from caafseg.io import Volume
from caafseg.package import PackageSegment, read_package, write_package
from caafseg.segment import SegmentError, SegmentOptions, domain_flags, segment

GT_NOTE = ("Ground truth NSCLC-Radiogenomics, ca {pid}: mặt nạ SEG gốc của bộ dữ liệu (R01/Stanford, bán tự động, "
           "1 người đọc). Dùng để so với kết quả AI; không phải chẩn đoán.")
AI_NOTE = "Kết quả AI tại click = trọng tâm lát ground truth lớn nhất (z={z}, y={y}, x={x}), không nhiễu."


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Dựng gói demo CT + ground truth + AI từ NSCLC-Radiogenomics")
    p.add_argument("--raw-dir", required=True, help="Thư mục NSCLC-Radiogenomics (có CT/, SEG/, nsclc_selected.csv)")
    p.add_argument("--selected", default=None, help="Danh sách ca (mặc định <raw-dir>/nsclc_selected.csv)")
    p.add_argument("--patients", nargs="+", default=None, help="Mã ca, ví dụ R01-108 R01-120")
    p.add_argument("--n", type=int, default=3,
                   help="Khi không có --patients: số ca trải đều theo đường kính 2D (nhỏ → lớn)")
    p.add_argument("--model-store", default="../../models", help="MODEL_STORE chứa bundle (+ registry.yaml)")
    p.add_argument("--model", default=None, help="id@version hoặc thư mục bundle (mặc định bundle production)")
    p.add_argument("--no-ai", action="store_true", help="Chỉ đóng gói CT + ground truth, không chạy mô hình")
    p.add_argument("--out-dir", default="../../data/demo_packages", help="Thư mục ghi gói .zip (ngoài git)")
    return p


def pick_cases(sel, patients: list[str] | None, n: int):
    """`--patients` theo đúng thứ tự đã cho; nếu không, `n` ca trải đều theo `diameter_2d_mm` (nhỏ nhất → lớn nhất)."""
    if patients:
        missing = sorted(set(patients) - set(sel["patient_id"].astype(str)))
        if missing:
            raise SystemExit(f"không có trong danh sách ca: {', '.join(missing)}")
        return sel.set_index(sel["patient_id"].astype(str)).loc[list(patients)].reset_index(drop=True)
    s = sel.sort_values(["diameter_2d_mm", "patient_id"]).reset_index(drop=True)
    n = max(1, min(int(n), len(s)))
    idx = sorted({int(round(i)) for i in np.linspace(0, len(s) - 1, n)})
    return s.iloc[idx].reset_index(drop=True)


@dataclass
class DemoResult:
    path: Path
    n_slices_ct: int
    gt_volume_mm3: float
    ai_volume_mm3: float | None
    dice_3d: float | None
    ai_error: str | None
    warnings: list[str]


def build_demo_package(volume: Volume, gt: np.ndarray, out_zip: str | Path, case_id: str, bundle: Any = None,
                       options: SegmentOptions | None = None) -> DemoResult:
    """Ghi gói `out_zip` (GT `s001` + AI `s002` nếu có `bundle`) rồi đọc lại bằng `read_package` để tự kiểm."""
    gt = (np.asarray(gt) > 0).astype(np.uint8)
    if gt.shape != volume.shape:
        raise ValueError(f"mặt nạ GT {gt.shape} khác lưới CT {volume.shape}")
    gt_rec, gt_mask = new_manual_record("s001", mask_to_slices(gt), volume.shape, volume.hu, volume.spacing_zyx,
                                        note=GT_NOTE.format(pid=case_id), source="external_import")
    segs = [PackageSegment(gt_rec, gt_mask)]
    ai_vol = dice = ai_err = None
    domain: list[str] = []
    if bundle is not None:
        click = gt_click(gt)
        try:
            res = segment(volume, click, bundle, options or SegmentOptions())
            ai_rec = new_ai_record("s002", res)
            ai_rec.note = AI_NOTE.format(z=click[0], y=click[1], x=click[2])
            segs.append(PackageSegment(ai_rec, res.mask))
            ai_vol = float(res.measurements.get("volume_mm3") or 0.0)
            dice = float(compare_masks(res.mask, gt, volume.spacing_zyx)["dice_3d"])
        except SegmentError as exc:                 # không thấy nốt → gói chỉ có GT, vẫn dùng được để demo
            ai_err = str(exc)
        dom = getattr(bundle, "domain", None) or {}
        domain = domain_flags(volume, {}, {k: v for k, v in dom.items() if k != "diameter_mm"})
    out_zip = Path(out_zip)
    with tempfile.TemporaryDirectory(prefix="demo_", dir=out_zip.parent if out_zip.parent.exists() else None) as tmp:
        write_package(out_zip, volume.hu, volume.spacing_zyx, volume.origin_xyz, volume.direction, segs,
                      app_version=__version__, source_format=volume.meta.get("source_format"),
                      domain_warnings=domain, workdir=tmp)
        back = read_package(out_zip, tmp)           # tự kiểm: 6 bước của import-package
    if back.warnings:
        raise RuntimeError(f"gói {out_zip.name} đọc lại có cảnh báo: {back.warnings}")
    return DemoResult(out_zip, int(volume.shape[0]), float(gt_rec.measurements.get("volume_mm3") or 0.0), ai_vol, dice,
                      ai_err, list(back.warnings))


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    from caafseg.bundle import load_model
    from src.data.preprocess_nsclc import load_selected       # gốc repo đã vào sys.path qua caafseg._ctutils

    raw = Path(a.raw_dir)
    sel = pick_cases(load_selected(a.selected or raw / "nsclc_selected.csv"), a.patients, a.n)
    bundle = None if a.no_ai else load_model(a.model_store, a.model)
    if bundle is not None:
        print(f"Mô hình: {bundle.label}")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, failed = [], 0
    for i, row in enumerate(sel.to_dict("records"), 1):
        pid = str(row["patient_id"])
        try:
            vol, gt = load_case(raw, row)
            r = build_demo_package(vol, gt, out / f"demo_{pid}.zip", pid, bundle)
        except Exception as exc:  # noqa: BLE001 — báo rồi sang ca khác
            failed += 1
            print(f"[{i}/{len(sel)}] {pid}: LỖI {type(exc).__name__}: {exc}", flush=True)
            continue
        ai = ("không chạy" if bundle is None else f"lỗi AI: {r.ai_error}" if r.ai_error
              else f"AI {r.ai_volume_mm3:.0f} mm³, Dice 3D {(r.dice_3d or 0.0) * 100:.1f}%")
        mb = r.path.stat().st_size / 2**20
        print(f"[{i}/{len(sel)}] {pid}: {r.path.name} ({mb:.1f} MB, {r.n_slices_ct} lát) — GT {r.gt_volume_mm3:.0f} mm³, "
              f"{ai}", flush=True)
        rows.append(r)
    print(f"Xong: {len(rows)} gói trong {out.resolve()}" + (f", {failed} ca lỗi" if failed else ""))
    return 0 if rows and not failed else 1


if __name__ == "__main__":
    sys.exit(main())
