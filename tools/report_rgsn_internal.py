"""Phase 20.2 — Bảng tổng hợp nội bộ RGSN-CAAFNet-2.5D: A0, A0+stop, bậc thang A1..A5, A3 × 3 seed, A3 LIDC (SPECS §20.6).

Công cụ hậu kiểm (ngoài hợp đồng notebook, không cần GPU hay torch):

    uv run python -X utf8 tools/report_rgsn_internal.py [--exp-root experiments/rgsn] \
        [--baseline reports/rgsn/baseline_internal_click_eval.json] [--out-dir reports/rgsn] [--ckpt best]

Sinh `<out-dir>/ablation_internal_25d.{md,json}`. Hai thước đo khác nhau và không so trực tiếp với nhau:
- A0 và A0+stop: Dice **3D** của cả mặt nạ sau khi lan truyền từ một cú click, trung bình theo bệnh nhân;
- A1..A5: Dice **khung gốc theo nốt**, gộp TP/FP/FN của các lát có nốt, chưa qua lan truyền.
Kiểm định A2 vs A1, A3 vs A2, A3 vs A1: Wilcoxon signed-rank ghép cặp theo nốt và theo bệnh nhân, Holm trong từng họ.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rgsn.clinical_stats import clean, paired_family  # noqa: E402

RUNS = (
    ("A1", "luna16/a1_fast_25d_s42", "3 lát 2.5D + Fast-CAAF, khung cố định 64×64 px"),
    ("A2", "luna16/a2_scale_norm_s42", "A1 + chuẩn hóa tỷ lệ theo bán kính"),
    ("A3", "luna16/a3_gauss_prior_s42", "A2 + kênh tiên nghiệm Gauss"),
    ("A3-SE", "luna16/a3_se_only_s42", "A3, thay khối chú ý giữa bằng SE"),
    ("A4", "luna16/a4_spatial_gate_s42", "A3 + cổng không gian"),
    ("A5", "luna16/a5_soft_rater_s42", "A3 + nhãn mềm theo số bác sĩ"),
)
SEEDS = {42: "luna16/a3_gauss_prior_s42", 7: "luna16/a3_gauss_prior_s7", 123: "luna16/a3_gauss_prior_s123"}
LIDC_RUN = "lidc/a3_gauss_prior_s42"
EVALS = ("val_guided", "val_click", "test_guided", "test_click")
BANDS = ("0-6", "6-10", "10-20", "20-inf")
BAND_LABEL = {"0-6": "< 6 mm", "6-10": "6 – < 10 mm", "10-20": "10 – < 20 mm", "20-inf": "≥ 20 mm"}
PAIRS = (("A2", "A1"), ("A3", "A2"), ("A3", "A1"))
BASE_KEYS = {"A0": "A0", "A0+stop (click)": "A0+stop|click|{d}", "A0+stop (bán kính)": "A0+stop|radius|{d}"}
BASE_SPLITS = {"luna16_val": "LUNA16 val", "luna16_test": "LUNA16 test", "lidc_test": "LIDC test",
               "lidc_test_unseen": "LIDC test, bệnh nhân chưa gặp khi train"}
DASH = "—"


def nodule_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Dice khung gốc của từng nốt (gộp lát) trong [0, 1]; cùng công thức với `eval_25d.native_summary`."""
    g = df.groupby("nodule_id").agg(patient_id=("patient_id", "first"), tp=("tp_native", "sum"), fp=("fp_native", "sum"),
                                    fn=("fn_native", "sum"))
    den = 2 * g["tp"] + g["fp"] + g["fn"]
    g["dice"] = np.where(den > 0, 2 * g["tp"] / den.where(den > 0, 1), 1.0)
    return g


def load_run(run_dir: Path, ckpt: str) -> dict[str, dict[str, Any]]:
    out = {}
    for ev in EVALS:
        d = run_dir / f"eval_{ev}_{ckpt}"
        if not (d / "results.json").is_file():
            continue
        res = json.loads((d / "results.json").read_text(encoding="utf-8"))
        g = nodule_scores(pd.read_csv(d / "per_patch_metrics.csv", dtype={"patch_id": str, "patient_id": str, "nodule_id": str}))
        nat = res["native"]
        if abs(100 * g["dice"].mean() - nat["dice_nodule_mean"]) > 1e-9 or len(g) != nat["n_nodules"]:
            raise ValueError(f"{d}: tính lại từ per_patch_metrics.csv lệch results.json")
        out[ev] = {"epoch": res["epoch"], "native": nat, "_nodule": g["dice"], "_patient": g.groupby("patient_id")["dice"].mean()}
    return out


def tests(runs: dict[str, dict]) -> list[dict[str, Any]]:
    """Hai câu hỏi trên từng tập: A2/A3 dùng bán kính (cách dùng thiết kế) và A2/A3 chỉ có click (cùng thông tin với A1)."""
    out = []
    for split in ("val", "test"):
        for mode in ("guided", "click"):
            pick = {n: r.get(f"{split}_{'click' if n == 'A1' else mode}") for n, r in runs.items() if n in ("A1", "A2", "A3")}
            for unit in ("nodule", "patient"):
                scores = {n: e[f"_{unit}"] for n, e in pick.items() if e}
                for t in paired_family(scores, PAIRS):
                    t["n_units"] = t.pop("n_patients")
                    out.append({"split": split, "mode": mode, **t, "unit_of_analysis": unit})
    return out


def collect(exp_root: Path, baseline: Path, ckpt: str) -> dict[str, Any]:
    base = json.loads(baseline.read_text(encoding="utf-8"))
    delta = base["locked_delta"]
    a0 = {sp: {lab: {"n_patients": s["n_patients"], "n_nodules": s["n_nodules"], "dice_3d": s["dice_3d"],
                     "abs_rel_volume_err": s["abs_rel_volume_err"], "vs_A0": s.get("vs_A0")}
               for lab, k in BASE_KEYS.items() if (s := b["summary"].get(k.format(d=f"{delta:g}")))}
          for sp, b in base["splits"].items()}
    runs = {n: load_run(exp_root / r, ckpt) for n, r, _ in RUNS}
    missing = [n for n, r in runs.items() if not r]
    if missing:
        raise FileNotFoundError(f"thiếu kết quả của {missing} dưới {exp_root}")
    seeds = {s: load_run(exp_root / r, ckpt) for s, r in SEEDS.items()}
    agg = {}
    for ev in EVALS:
        v = {s: r[ev]["native"]["dice_nodule_mean"] for s, r in seeds.items() if ev in r}
        x = np.array(list(v.values()), float)
        agg[ev] = {"per_seed": v, "mean": float(x.mean()), "std": float(x.std(ddof=1)) if len(x) > 1 else None, "n": len(x)}

    def public(r: dict) -> dict:
        return {ev: {k: v for k, v in e.items() if not k.startswith("_")} for ev, e in r.items()}

    return {"locked_delta": delta, "baseline_3d": a0, "ladder": {n: public(r) for n, r in runs.items()}, "a3_seeds": agg,
            "lidc_a3": public(load_run(exp_root / LIDC_RUN, ckpt)), "tests": tests(runs)}


# ---------------------------------------------------------------------------
def _f(v: float | None, nd: int = 2) -> str:
    return DASH if v is None else f"{v:.{nd}f}"


def _table(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows])


def _ladder_cells(r: dict) -> list[str]:
    return [_f(r[ev]["native"]["dice_nodule_mean"]) if ev in r else DASH for ev in EVALS]


def _bands(r: dict, ev: str) -> list[str]:
    b = r[ev]["native"]["per_diameter_mm"]
    return [f"{_f(b[k]['dice_nodule_mean'])} ({b[k]['n_nodules']})" for k in BANDS]


def render_markdown(data: dict[str, Any], ckpt: str) -> str:
    lad, sd = data["ladder"], data["a3_seeds"]
    head_ev = ["val, có r̂", "val, chỉ click", "test, có r̂", "test, chỉ click"]
    parts = [
        "# Kết quả nội bộ RGSN-CAAFNet-2.5D (Phase 20.2)",
        f"Sinh tự động bởi `tools/report_rgsn_internal.py` lúc {time.strftime('%Y-%m-%d %H:%M')}, checkpoint `{ckpt}`, chia theo bệnh nhân.",
        "**Hai thước đo, không so trực tiếp giữa mục 1 và mục 2.** Mục 1 là Dice 3D của cả mặt nạ sau khi lan truyền từ một cú click, trung bình "
        "theo bệnh nhân. Mục 2 trở đi là Dice trên lưới ảnh gốc theo nốt, chỉ gộp các lát có nốt và chưa qua lan truyền. So sánh đầu cuối giữa "
        "`v1.0.0` và RGSN nằm ở đánh giá ngoại viện (PLAN 20.2b).",
        "**Hai chế độ.** *Có r̂*: mô hình nhận tâm và bán kính có nhiễu mô phỏng theo sai số của Detector. *Chỉ click*: chỉ nhận tâm. A1 không "
        "dùng bán kính nên chỉ có chế độ click.",
        f"## 1. Mốc A0 và A0+stop (δ = {data['locked_delta']:g}), Dice 3D (%)",
        "A0 là mô hình đang dùng (`caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0`). δ khóa trên LUNA16 val."]
    rows = []
    for sp, lab in BASE_SPLITS.items():
        for n, s in data["baseline_3d"].get(sp, {}).items():
            d, v = s["dice_3d"], s["vs_A0"]
            p = v and v.get("wilcoxon_p_holm", v.get("wilcoxon_p"))
            rows.append([lab if n == "A0" else "", n, f"{s['n_nodules']} / {s['n_patients']}",
                         f"{100 * d['mean']:.2f} [{100 * d['ci95'][0]:.2f}; {100 * d['ci95'][1]:.2f}]",
                         f"{v['mean_diff']:+.2f}" if v else DASH, f"{p:.3g}" if p is not None else DASH])
    parts.append(_table(["Tập", "Cấu hình", "Nốt / bệnh nhân", "Dice 3D [KTC 95%]", "Δ so với A0", "Wilcoxon p"], rows))
    n = {sp: lad["A1"][f"{sp}_click"]["native"] for sp in ("val", "test")}
    parts += [
        "## 2. Bậc thang A1..A5 trên LUNA16, Dice theo nốt (%)",
        f"Seed 42. Val {n['val']['n_nodules']} nốt / {n['val']['n_patients']} bệnh nhân; test {n['test']['n_nodules']} nốt / "
        f"{n['test']['n_patients']} bệnh nhân.",
        _table(["Mã", "Khác biệt", *head_ev], [[f"**{c}**", d, *_ladder_cells(lad[c])] for c, _, d in RUNS]),
        "## 3. A3 với 3 seed trên LUNA16, Dice theo nốt (%)",
        _table(["Seed", *head_ev], [[str(s), *(_f(sd[ev]["per_seed"].get(s)) for ev in EVALS)] for s in SEEDS]
               + [["**mean ± std**", *(f"**{sd[ev]['mean']:.2f} ± {_f(sd[ev]['std'])}**" for ev in EVALS)]])]
    best = max((r["val_guided"]["native"]["dice_nodule_mean"] for r in lad.values() if "val_guided" in r))
    worst = min((r["val_guided"]["native"]["dice_nodule_mean"] for r in lad.values() if "val_guided" in r))
    parts.append(f"A2..A5 chênh nhau tối đa {best - worst:.2f} điểm % trên val (có r̂), so với độ lệch chuẩn {_f(sd['val_guided']['std'])} giữa 3 seed của A3. "
                 "Với 1 seed cho mỗi cấu hình khác, chưa đủ cơ sở để xếp hạng A2..A5.")
    parts += [
        "## 4. A3 trên LIDC-IDRI, Dice theo nốt (%)",
        _table(["Chế độ", "Nốt / bệnh nhân", "Dice theo nốt", "Dice theo bệnh nhân", "Dice toàn cục", "Pred/GT"],
               [[h, f"{e['n_nodules']} / {e['n_patients']}", _f(e["dice_nodule_mean"]), _f(e["dice_patient_mean"]), _f(e["dice_global"]),
                 _f(e["pred_gt_ratio"], 3)] for ev, h in zip(EVALS, head_ev) if ev in data["lidc_a3"] for e in [data["lidc_a3"][ev]["native"]]]),
        "## 5. Phân rã theo đường kính trên test, Dice theo nốt (%)", "Trong ngoặc là số nốt."]
    rows = []
    for c, _, _ in RUNS:
        for ev, m in (("test_guided", "có r̂"), ("test_click", "chỉ click")):
            if ev in lad[c]:
                rows.append([f"LUNA16 {c}", m, *_bands(lad[c], ev)])
    rows += [["LIDC A3", m, *_bands(data["lidc_a3"], ev)] for ev, m in (("test_guided", "có r̂"), ("test_click", "chỉ click")) if ev in data["lidc_a3"]]
    parts.append(_table(["Mô hình", "Chế độ", *(BAND_LABEL[b] for b in BANDS)], rows))
    parts.append("## 6. Kiểm định ghép cặp A2 vs A1, A3 vs A2, A3 vs A1\n\nWilcoxon signed-rank hai phía; Holm trong từng nhóm 3 phép so. Hàng *có r̂* so A2/A3 "
                 "dùng bán kính với A1 dùng click, nên gồm cả lợi ích của thông tin bán kính. Hàng *chỉ click* so ở cùng đầu vào.")
    rows = [[{"val": "val", "test": "test"}[t["split"]], {"guided": "có r̂", "click": "chỉ click"}[t["mode"]], f"{t['a']} vs {t['b']}",
             f"{'nốt' if t['unit_of_analysis'] == 'nodule' else 'bệnh nhân'} (n = {t['n_units']})",
             f"{t['mean_diff']:+.2f} [{t['diff_ci95'][0]:+.2f}; {t['diff_ci95'][1]:+.2f}]", f"{t['wilcoxon_p']:.3g}", f"{t['wilcoxon_p_holm']:.3g}"]
            for t in data["tests"]]
    parts.append(_table(["Tập", "Chế độ", "So sánh", "Đơn vị", "Δ Dice [KTC 95%]", "p", "p Holm"], rows))
    sig = [t for t in data["tests"] if t["split"] == "test" and t["unit_of_analysis"] == "patient" and t["wilcoxon_p_holm"] < 0.05]
    parts.append("**Trên test, mức bệnh nhân:** " + ("; ".join(
        f"{t['a']} vs {t['b']} ({'có r̂' if t['mode'] == 'guided' else 'chỉ click'}) {t['mean_diff']:+.2f} điểm %, p Holm = {t['wilcoxon_p_holm']:.3g}"
        for t in sig) + "." if sig else "không có chênh lệch nào đạt p Holm < 0,05."))
    return "\n\n".join(parts) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Bảng tổng hợp nội bộ RGSN-CAAFNet-2.5D (PLAN 20.2, SPECS §20.6)")
    p.add_argument("--exp-root", default="experiments/rgsn")
    p.add_argument("--baseline", default="reports/rgsn/baseline_internal_click_eval.json")
    p.add_argument("--out-dir", default="reports/rgsn")
    p.add_argument("--ckpt", default="best", choices=("best", "last"))
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    data, out = collect(Path(a.exp_root), Path(a.baseline), a.ckpt), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ablation_internal_25d.md").write_text(render_markdown(data, a.ckpt), encoding="utf-8")
    payload = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "ckpt": a.ckpt, "runs": {n: r for n, r, _ in RUNS}, "seeds": SEEDS,
               "lidc_run": LIDC_RUN, **data}
    (out / "ablation_internal_25d.json").write_text(json.dumps(clean(payload), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"→ {out / 'ablation_internal_25d.md'}, .json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
