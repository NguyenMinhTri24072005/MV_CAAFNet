"""Tính lại mặt nạ của 3 ca NSCLC cho Hình 5.6 (D3 → S4, S5) trên CPU và đối chiếu với tier3_runs.csv của Colab.

Chọn ca theo quy tắc cố định, không chọn tay: trong các ca S5 trúng ở assisted_top5 trên NSCLC, lấy ca có Dice 3D cao nhất,
trung vị (phần tử n//2 sau khi sắp giảm dần) và thấp nhất.

    app/backend/.venv/Scripts/python.exe -X utf8 docs/THESIS/REPORTS/latex/scripts/tinh_mat_na_5_6.py <thư mục kết quả> <thư mục tạm>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(ROOT), str(ROOT / "app/backend")]

from caafseg.bundle import load_bundle  # noqa: E402
from caafseg.detect import detect, load_detector_bundle  # noqa: E402
from caafseg.eval.click_eval import compare_masks  # noqa: E402
from caafseg.eval.e2e_eval import TIER1_MAX_CANDIDATES, TIER1_MIN_SCORE  # noqa: E402
from caafseg.segment import SegmentOptions, segment  # noqa: E402
from src.rgsn import clinical_eval_suite as C  # noqa: E402


def main(src: Path, tmp: Path) -> None:
    t3 = pd.read_csv(src / "tier3_runs.csv")
    n = t3[(t3.dataset == "nsclc") & (t3.protocol == "assisted_top5")]
    hit = n[(n.system == "S5") & (n.hit > 0)].sort_values(["dice_3d", "patient_id"], ascending=[False, True]).reset_index(drop=True)
    pick = {"cao": hit.patient_id[0], "trungvi": hit.patient_id[len(hit) // 2], "thap": hit.patient_id[len(hit) - 1]}
    print(pick, flush=True)
    det_dirs, seg_dirs = C.model_dirs(ROOT / "models", ROOT / "models_bench")
    det = load_detector_bundle(det_dirs["D3"])
    seg = {"S4": load_bundle(seg_dirs["v1"]), "S5": load_bundle(seg_dirs["a3_luna16"])}
    sources = {s.case_id: s for s in C.nsclc_sources(ROOT / "data/NSCLC-Radiogenomics")}
    tmp.mkdir(parents=True, exist_ok=True)
    for tag, cid in pick.items():
        t0 = time.time()
        case = sources[cid].load()
        f = tmp / f"{cid}_D3.json"                     # quét CPU mất nhiều phút mỗi ca nên lưu lại ngay
        if not f.is_file():
            r = detect(case.vol, det, min_score=TIER1_MIN_SCORE, max_candidates=TIER1_MAX_CANDIDATES)
            f.write_text(json.dumps([{"rank": c.cid, "zyx": c.zyx, "score": c.score, "diameter_mm": c.diameter_mm, "world_xyz": c.world_xyz}
                                     for c in r.candidates]), encoding="utf-8")
        cands = {"candidates": json.loads(f.read_text(encoding="utf-8"))}
        seed = next(x for x in C.tier3_seeds(C.case_record(case), cands, det.default_score_thresh) if x["protocol"] == "assisted_top5")
        t = case.targets[0]
        gt = np.zeros(case.vol.shape, np.uint8)
        gt[tuple(slice(a, a + m) for a, m in zip(t.start, t.mask.shape))] = t.mask
        out = {"gt": gt}
        for k, b in seg.items():
            out[k] = segment(case.vol, tuple(seed["click"]), b, SegmentOptions(radius_mm=seed["radius_mm"])).mask.astype(np.uint8)
            m, ref = compare_masks(out[k], gt, case.vol.spacing_zyx), n[(n.system == k) & (n.patient_id == cid)].iloc[0]
            print(f"{tag} {cid} {k}: Dice {m['dice_3d']:.4f} (Colab {ref.dice_3d:.4f}) | hạng {seed['rank']} ({ref['rank']:.0f}) | "
                  f"r {seed['radius_mm']:.3f} ({ref.radius_mm:.3f}) | Pred/GT {out[k].sum() / gt.sum():.3f}", flush=True)
        c = np.array(np.nonzero(gt)).mean(1).round().astype(int)
        half = np.ceil(32 / np.array(case.vol.spacing_zyx)).astype(int)
        lo, hi = np.maximum(c - half, 0), np.minimum(c + half + 1, case.vol.shape)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        np.savez_compressed(tmp / f"{tag}.npz", hu=case.vol.hu[sl], center=c - lo, spacing=case.vol.spacing_zyx, case_id=cid, d_mm=t.d_mm,
                            click=np.array(seed["click"]) - lo, **{k: v[sl] for k, v in out.items()})
        print(f"  {time.time() - t0:.0f} giây", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
