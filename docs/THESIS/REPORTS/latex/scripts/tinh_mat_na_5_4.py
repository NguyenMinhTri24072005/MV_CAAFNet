"""Mặt nạ của ba nốt LUNA16 (tập kiểm thử) cho Hình 5.4: mô hình 2D gốc A0 và RGSN A3, chạy CPU bằng bundle ONNX.

Chọn nốt theo quy tắc cố định không phụ thuộc kết quả: nốt có đường kính trung vị của mỗi dải 6 - <10, 10 - <20 và >= 20 mm. Cả hai mô
hình nhận điểm bấm tại tâm mặt nạ chuẩn; A3 nhận thêm bán kính chuẩn.

    app/backend/.venv/Scripts/python.exe -X utf8 docs/THESIS/REPORTS/latex/scripts/tinh_mat_na_5_4.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(ROOT), str(ROOT / "app/backend")]

from caafseg.bundle import load_model  # noqa: E402
from caafseg.eval.click_eval import compare_masks, gt_click  # noqa: E402
from caafseg.segment import SegmentOptions, segment  # noqa: E402
from src.utils import load_config  # noqa: E402
from src.rgsn import eval_internal_click as E  # noqa: E402

P25 = E.P25
SPEC = {"A0": "caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0", "A3": "caafseg-luna16-a3_gauss_prior@2.0.0"}
OUT = Path(__file__).resolve().parents[1] / "generated/mat_na_5_4"
d = pd.read_csv(ROOT / "reports/rgsn/baseline_internal_click_eval.csv")
d = d[(d.dataset == "luna16") & (d.split == "test") & (d.variant == "A0")]
pick = {}
for tag, lo, hi in (("nho", 6, 10), ("vua", 10, 20), ("lon", 20, 1e9)):
    x = d[(2 * d.r_gt_mm >= lo) & (2 * d.r_gt_mm < hi)].sort_values(["r_gt_mm", "nodule_id"]).reset_index(drop=True)
    pick[tag] = x.iloc[len(x) // 2]
raw = json.loads((ROOT / "data/interim_25d/luna16/preprocess_25d_summary.json").read_text(encoding="utf-8"))
lock = P25.load_split_lock(ROOT / "data/splits/luna16.json")
jobs = P25.build_jobs("luna16", Path(raw["raw_dir"]), Path(raw["lidc_dir"]), ROOT / "data/index", lock, OUT, load_config(str(ROOT / "configs/data.yaml")), None, ("test",))
models = {k: load_model(ROOT / "models", s) for k, s in SPEC.items()}
OUT.mkdir(parents=True, exist_ok=True)
for tag, row in pick.items():
    job = next(j for j in jobs if j["series_uid"] == row.series_uid)
    scan = P25.read_scan(job)
    P25.check_against_split(job, scan)
    nod = next(n for n in scan.nodules if P25.make_nodule_id(job["patient_id"], job["scan_idx"], n.nodule_idx) == row.nodule_id)
    gt = nod.cmask.astype(np.uint8)
    zc, yc, xc = gt_click(gt)
    r = nod.diameter_mm / 2
    vol, g, c = E.crop_case(scan.hu, gt, nod.z0, (zc + nod.z0, yc, xc), scan.spacing_zyx, max(20.0, 2 * r + 4) + 25)
    out = {}
    for k, b in models.items():
        out[k] = segment(vol, c, b, SegmentOptions(radius_mm=r if k == "A3" else None)).mask.astype(np.uint8)
        print(tag, row.nodule_id, f"{2 * r:.1f} mm", k, f"Dice 3D {compare_masks(out[k], g, vol.spacing_zyx)['dice_3d']:.4f}", f"(CSV A0 {row.dice_3d:.4f})" if k == "A0" else "", flush=True)
    np.savez_compressed(OUT / f"{tag}.npz", hu=vol.hu, gt=g, center=np.array(np.nonzero(g)).mean(1).round().astype(int), spacing=np.array(vol.spacing_zyx), d_mm=2 * r,
                        nodule_id=row.nodule_id, **out)
