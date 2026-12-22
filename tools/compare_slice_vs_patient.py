"""Phase 18.4 — Báo cáo đối chứng công bằng: chia theo lát (S1) vs theo bệnh nhân vs bài báo — SPECS §Phase 18.

Công cụ hậu kiểm (ngoài hợp đồng notebook): chỉ đọc `results.json` / `per_patch_metrics.csv` của các run và các tệp
split, không cần GPU hay torch.

    uv run python -X utf8 tools/compare_slice_vs_patient.py [--exp-root experiments] [--data-root data] \
        [--out-dir reports] [--ckpt last]

Đọc, với mỗi dataset `luna16` / `lidc` và mỗi cấu hình có run chuẩn `{config}_s{seed}`:
- `<exp-root>/<ds>/{config}_s{seed}/eval_test_<ckpt>/` (theo bệnh nhân, Phase 8) và
  `<exp-root>/<ds>/{config}_s{seed}__s1-slice/eval_test_<ckpt>/` (theo lát, Phase 8C/18);
- `<data-root>/splits/<ds>.json` và `<data-root>/splits_s1_slice/<ds>.json` (mức rò rỉ, patch test chung).

Sinh:
- `<out-dir>/compare_slice_vs_patient.md` — bảng 3 cột (Theo bệnh nhân | Theo lát | Bài báo) + độ phồng, chỉ số phụ,
  so sánh ghép cặp trên patch test chung, thứ hạng cấu hình;
- `<out-dir>/stats/compare_slice_vs_patient.json` — toàn bộ số liệu đủ độ chính xác (đối chiếu `< 1e-12`);
- `<out-dir>/figures/slice_vs_patient_dice.png` — biểu đồ dumbbell Dice theo bệnh nhân → theo lát, kèm Dice bài báo.

Quy tắc chống rò rỉ (SPECS §18): checkpoint `*__s1-slice` chỉ để đối chứng học thuật với bài báo, không đưa lên
`app/models/registry.yaml`, không chấm NSCLC; kết quả chuẩn y khoa vẫn là cột theo bệnh nhân.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.report import DS_LABEL, PAPER_T5, PAPER_T6, paper_dice  # noqa: E402

DATASETS = ("luna16", "lidc")
SLICE_SUFFIX = "s1-slice"
# Thứ tự hàng: ablation khối chú ý (Table 7) → PCAM + boundary (Table 6) → CAAF + loss (Table 5, cầu nối caaf_dice)
CONFIG_ORDER = (
    "baseline_resunetpp", "pa_resunet", "ca_resunet", "pcam_dice", "pcam_sobel", "pcam_laplacian", "pcam_hausdorff",
    "caaf_dice", "caaf_sobel", "caaf_laplacian", "caaf_hausdorff",
)
CONFIG_LABEL = {
    "baseline_resunetpp": "ResUNet++ (SE)", "pa_resunet": "Position (PA)", "ca_resunet": "Channel (CA)",
    "pcam_dice": "PCAM + Dice", "pcam_sobel": "PCAM + Sobel", "pcam_laplacian": "PCAM + Laplacian",
    "pcam_hausdorff": "PCAM + Hausdorff", "caaf_dice": "CAAF + Dice", "caaf_sobel": "CAAF + Sobel",
    "caaf_laplacian": "CAAF + Laplacian", "caaf_hausdorff": "CAAF + Hausdorff",
}
MODES = ("patient", "slice")
DISPLAY = ("slice", "patient")   # thứ tự cột theo SPECS §18.4: Theo lát | Theo bệnh nhân | Bài báo gốc
SEED_CONFIG, SEEDS = "caaf_hausdorff", (7, 42, 123)   # mốc dao động giữa seed (Phase 8B, chia theo bệnh nhân)
MODE_LABEL = {"patient": "Theo bệnh nhân", "slice": "Theo lát"}
SPLIT_DIR = {"patient": "splits", "slice": "splits_s1_slice"}
DASH = "—"
_Z_RE = re.compile(r"_z\d{3}$")
# Màu (skill dataviz, palette mặc định): before → after = 1 hue, 2 sắc độ; bài báo = mốc tham chiếu trung tính
C_PATIENT, C_SLICE, C_PAPER, C_LINK = "#9cc4f2", "#257de0", "#404040", "#b8b8b8"


# ---------------------------------------------------------------------------
# Thu thập
# ---------------------------------------------------------------------------
def nodule_of(patch_id: str) -> str:
    """`<patient>_sNN_nNN_zNNN` → `<patient>_sNN_nNN` (gom các lát của cùng nốt)."""
    return _Z_RE.sub("", str(patch_id))


def run_name(config: str, seed: int, mode: str) -> str:
    return f"{config}_s{seed}" + (f"__{SLICE_SUFFIX}" if mode == "slice" else "")


def load_eval(run_dir: Path, ckpt: str) -> dict | None:
    """`{"results", "per_patch", "commit"}` của `eval_test_<ckpt>`, hoặc None nếu run chưa đánh giá."""
    ev = run_dir / f"eval_test_{ckpt}"
    if not (ev / "results.json").exists():
        return None
    pp = ev / "per_patch_metrics.csv"
    commit = run_dir / "commit.txt"
    return {
        "results": json.loads((ev / "results.json").read_text(encoding="utf-8")),
        "per_patch": pd.read_csv(pp, dtype={"patch_id": str, "patient_id": str}) if pp.exists() else None,
        "commit": commit.read_text(encoding="utf-8").strip()[:7] if commit.exists() else None,
    }


def configs_for(exp_root: Path, ds: str, seed: int) -> list[str]:
    """Cấu hình có run chuẩn theo bệnh nhân `{config}_s{seed}`, theo `CONFIG_ORDER`."""
    have = {p.name for p in (exp_root / ds).glob(f"*_s{seed}") if p.is_dir()} if (exp_root / ds).is_dir() else set()
    return [c for c in CONFIG_ORDER if f"{c}_s{seed}" in have]


def leak_stats(data_root: Path, ds: str) -> dict | None:
    """Mức rò rỉ của mỗi cách chia + số patch test chung giữa 2 cách chia (None nếu thiếu tệp split)."""
    paths = {m: data_root / SPLIT_DIR[m] / f"{ds}.json" for m in MODES}
    if not all(p.exists() for p in paths.values()):
        return None
    out: dict[str, Any] = {}
    tests = {}
    for m, p in paths.items():
        s = json.loads(p.read_text(encoding="utf-8"))
        train_nod = {nodule_of(x) for x in s["train"]}
        test = [str(x) for x in s["test"]]
        tests[m] = set(test)
        st = s.get("stats", {})
        out[m] = {
            "n_train": len(s["train"]),
            "n_val": len(s["val"]),
            "n_test": len(test),
            "n_test_nodules": len({nodule_of(x) for x in test}),
            "n_test_patients": st.get("test", {}).get("n_patients"),
            "test_patch_nodule_in_train_frac": float(np.mean([nodule_of(x) in train_nod for x in test])) if test else None,
            "patient_overlap_train_test": st.get("patient_overlap", {}).get("train_test"),
        }
    common = tests["patient"] & tests["slice"]
    out["common_test"] = {"n_patches": len(common), "n_nodules": len({nodule_of(x) for x in common})}
    return out


def paired_common(pp_patient: pd.DataFrame | None, pp_slice: pd.DataFrame | None) -> dict | None:
    """Dice của 2 mô hình trên cùng các patch test chung; Δ = theo lát − theo bệnh nhân (theo patch và theo nốt).

    Wilcoxon chỉ tính trên Δ trung bình theo nốt (các lát cùng nốt tương quan, xem quy ước thống kê).
    """
    if pp_patient is None or pp_slice is None:
        return None
    a = pp_patient.set_index("patch_id")["dice"]
    b = pp_slice.set_index("patch_id")["dice"]
    ids = sorted(set(a.index) & set(b.index))
    if not ids:
        return None
    df = pd.DataFrame({"patient": a.loc[ids].to_numpy(float), "slice": b.loc[ids].to_numpy(float)}, index=ids)
    df["nodule"] = [nodule_of(i) for i in ids]
    nod = df.groupby("nodule")[["patient", "slice"]].mean()
    d_nod = (nod["slice"] - nod["patient"]).to_numpy()
    p = None
    if len(d_nod) >= 5 and np.any(d_nod != 0):
        from scipy import stats

        p = float(stats.wilcoxon(d_nod).pvalue)
    return {
        "n_patches": len(ids),
        "n_nodules": int(len(nod)),
        "dice_patient": 100.0 * float(df["patient"].mean()),
        "dice_slice": 100.0 * float(df["slice"].mean()),
        "delta_patch": 100.0 * float((df["slice"] - df["patient"]).mean()),
        "delta_nodule": 100.0 * float(d_nod.mean()),
        "wilcoxon_p_nodule": p,
    }


def _metric(res: dict | None, name: str) -> tuple[float | None, float | None]:
    if res is None:
        return None, None
    m = res.get("metrics", {}).get(name) or {}
    return m.get("mean"), m.get("std")


def _summary(res: dict | None, name: str) -> float | None:
    return None if res is None else res.get("summary", {}).get(name)


def collect(exp_root: Path, data_root: Path, ckpt: str = "last", seed: int = 42) -> dict:
    """Toàn bộ số liệu báo cáo (đủ độ chính xác) cho 2 dataset."""
    out: dict[str, Any] = {}
    for ds in DATASETS:
        rows = []
        for cfg in configs_for(exp_root, ds, seed):
            ev = {m: load_eval(exp_root / ds / run_name(cfg, seed, m), ckpt) for m in MODES}
            row: dict[str, Any] = {"config": cfg, "label": CONFIG_LABEL.get(cfg, cfg)}
            for m in MODES:
                res = ev[m]["results"] if ev[m] else None
                d_mean, d_std = _metric(res, "dice")
                row[m] = None if res is None else {
                    "run": run_name(cfg, seed, m),
                    "commit": ev[m]["commit"],
                    "epoch": res.get("epoch"),
                    "n": res.get("n"),
                    "dice": d_mean, "dice_std": d_std,
                    "iou": _metric(res, "iou")[0],
                    "sensitivity": _metric(res, "sensitivity")[0],
                    "specificity": _metric(res, "specificity")[0],
                    "dice_global": _summary(res, "dice_global"),
                    "dice_patient_mean": _summary(res, "dice_patient_mean"),
                    "n_patients": _summary(res, "n_patients"),
                    "pred_gt_ratio": _summary(res, "pred_gt_ratio"),
                    "dice_lt_50": _summary(res, "dice_lt_50"),
                    "empty_pred": _summary(res, "empty_pred"),
                }
            ref = PAPER_T5.get((ds, cfg)) or PAPER_T6.get((ds, cfg))
            row["paper"] = {"dice": paper_dice(ds, cfg), "dice_std": ref["dice"][1] if ref else None}
            p, s, pa = (row["patient"] or {}).get("dice"), (row["slice"] or {}).get("dice"), row["paper"]["dice"]
            row["inflation"] = None if p is None or s is None else s - p
            row["gap_slice_paper"] = None if s is None or pa is None else s - pa
            row["gap_patient_paper"] = None if p is None or pa is None else p - pa
            row["common"] = paired_common(
                ev["patient"]["per_patch"] if ev["patient"] else None,
                ev["slice"]["per_patch"] if ev["slice"] else None,
            )
            rows.append(row)
        out[ds] = {"rows": rows, "leak": leak_stats(data_root, ds), "summary": summarize(rows),
                   "seed_variance": seed_variance(exp_root, ds, ckpt)}
    return out


def seed_variance(exp_root: Path, ds: str, ckpt: str) -> dict | None:
    """Dice của `SEED_CONFIG` qua các seed (chia theo bệnh nhân) — mốc nhiễu để đọc khác biệt giữa cấu hình."""
    vals = {}
    for sd in SEEDS:
        ev = load_eval(exp_root / ds / run_name(SEED_CONFIG, sd, "patient"), ckpt)
        if ev is not None:
            vals[sd] = _metric(ev["results"], "dice")[0]
    if len(vals) < 2:
        return None
    v = np.array(list(vals.values()), dtype=float)
    return {"seeds": list(vals), "dice": vals, "n": len(v), "mean": float(v.mean()), "std": float(v.std(ddof=1)),
            "range": float(v.max() - v.min())}


def _rank(values: dict[str, float]) -> dict[str, int]:
    """Hạng giảm dần (1 = Dice cao nhất)."""
    order = sorted(values, key=lambda k: -values[k])
    return {k: i + 1 for i, k in enumerate(order)}


def summarize(rows: list[dict]) -> dict:
    """Độ phồng trung bình, khoảng cách tới bài báo và tương quan thứ hạng giữa 2 cách chia."""
    full = [r for r in rows if r["inflation"] is not None]
    out: dict[str, Any] = {"n_configs": len(rows), "n_with_slice": len(full)}
    if full:
        inf = np.array([r["inflation"] for r in full])
        out.update(inflation_mean=float(inf.mean()), inflation_min=float(inf.min()), inflation_max=float(inf.max()))
        dice = {m: {r["config"]: r[m]["dice"] for r in full} for m in MODES}
        out["rank"] = {m: _rank(dice[m]) for m in MODES}
        spread = {m: float(max(dice[m].values()) - min(dice[m].values())) for m in MODES}
        out["spread"] = spread
        if len(full) >= 3:
            from scipy import stats

            keys = list(dice["patient"])
            rho = stats.spearmanr([dice["patient"][k] for k in keys], [dice["slice"][k] for k in keys])
            out["spearman_rho"] = float(rho.statistic)
            out["spearman_p"] = float(rho.pvalue)
    for m in MODES:
        gaps = [r[f"gap_{m}_paper"] for r in rows if r.get(f"gap_{m}_paper") is not None]
        if gaps:
            out[f"gap_{m}_paper"] = {
                "n": len(gaps), "mean": float(np.mean(gaps)), "min": float(np.min(gaps)), "max": float(np.max(gaps)),
                "n_above_paper": int(sum(g > 0 for g in gaps)),
            }
    with_paper = {r["config"]: r["paper"]["dice"] for r in rows if r["paper"]["dice"] is not None}
    if with_paper:
        out["paper_rank"] = _rank(with_paper)
    return out


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------
def _f(v: float | None, nd: int = 2) -> str:
    return DASH if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


def _ms(mean: float | None, std: float | None, nd: int = 2) -> str:
    if mean is None:
        return DASH
    return f"{mean:.{nd}f}" if std is None else f"{mean:.{nd}f} ± {std:.{nd}f}"


def _d(v: float | None, nd: int = 2) -> str:
    return DASH if v is None else f"{v:+.{nd}f}"


def _p(v: float | None) -> str:
    return DASH if v is None else f"{v:.3g}"


def _pct(v: float | None) -> str:
    return DASH if v is None else f"{100 * v:.1f}%"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def _pair(row: dict, key: str, nd: int = 2, scale: float = 1.0) -> str:
    vals = []
    for m in DISPLAY:
        v = (row[m] or {}).get(key)
        vals.append(DASH if v is None else f"{scale * v:.{nd}f}")
    return " / ".join(vals)


def section_protocol(data: dict) -> str:
    rows = []
    for ds in DATASETS:
        lk = data[ds]["leak"]
        if lk is None:
            rows.append([DS_LABEL[ds], DASH, DASH, DASH, DASH, DASH, DASH])
            continue
        for m in DISPLAY:
            s = lk[m]
            rows.append([
                DS_LABEL[ds], MODE_LABEL[m], f"{s['n_train']} / {s['n_val']} / {s['n_test']}",
                str(s["n_test_nodules"]), str(s["n_test_patients"] if s["n_test_patients"] is not None else DASH),
                _pct(s["test_patch_nodule_in_train_frac"]),
                f"{lk['common_test']['n_patches']} patch / {lk['common_test']['n_nodules']} nốt" if m == DISPLAY[0] else "",
            ])
    return "## 1. Giao thức và mức rò rỉ\n\n" + _table(
        ["Dataset", "Cách chia", "Train / Val / Test (patch)", "Nốt trong test", "Bệnh nhân trong test",
         "Patch test có nốt nằm trong train", "Test chung 2 cách chia"], rows)


def section_dice(ds: str, block: dict, ckpt: str, num: int) -> str:
    rows = []
    for r in block["rows"]:
        p, s = r["patient"], r["slice"]
        rows.append([
            r["label"],
            _ms(s and s["dice"], s and s["dice_std"]) if s else f"{DASH} (chưa có run)",
            _ms(p and p["dice"], p and p["dice_std"]),
            _ms(r["paper"]["dice"], r["paper"]["dice_std"]),
            _d(r["gap_slice_paper"]), _d(r["gap_patient_paper"]), _d(r["inflation"]),
            f"`{(s or {}).get('commit') or DASH}` / `{(p or {}).get('commit') or DASH}`",
        ])
    return f"## {num}. {DS_LABEL[ds]} — Dice (%) theo 3 cột (`{ckpt}`, n = 1200 patch mỗi cột)\n\n" + _table(
        ["Cấu hình", "Theo lát", "Theo bệnh nhân", "Bài báo gốc", "Δ lát − bài báo", "Δ BN − bài báo",
         "Độ phồng (lát − BN)", "Commit lát / BN"], rows)


def section_extra(ds: str, block: dict) -> str:
    rows = [[
        r["label"], _pair(r, "iou"), _pair(r, "sensitivity"), _pair(r, "dice_patient_mean"), _pair(r, "dice_global"),
        _pair(r, "pred_gt_ratio", 3), _pair(r, "dice_lt_50", 0), _pair(r, "empty_pred", 0),
    ] for r in block["rows"]]
    return f"### {DS_LABEL[ds]} — chỉ số phụ (Theo lát / Theo bệnh nhân)\n\n" + _table(
        ["Cấu hình", "IoU (%)", "Sensitivity (%)", "Dice TB theo BN (%)", "Dice gộp (%)", "Pred/GT",
         "Dice < 50 (patch)", "Dự đoán rỗng"], rows)


def section_common(ds: str, block: dict) -> str:
    rows = []
    for r in block["rows"]:
        c = r["common"]
        if c is None:
            rows.append([r["label"], DASH, DASH, DASH, DASH, DASH, DASH])
            continue
        rows.append([
            r["label"], f"{c['n_patches']} / {c['n_nodules']}", _f(c["dice_patient"]), _f(c["dice_slice"]),
            _d(c["delta_patch"]), _d(c["delta_nodule"]), _p(c["wilcoxon_p_nodule"]),
        ])
    return f"### {DS_LABEL[ds]}\n\n" + _table(
        ["Cấu hình", "Patch / nốt chung", "Dice mô hình BN (%)", "Dice mô hình lát (%)", "Δ theo patch",
         "Δ theo nốt", "Wilcoxon p (theo nốt)"], rows)


def section_rank(ds: str, block: dict) -> str:
    sm = block["summary"]
    if "rank" not in sm:
        return f"### {DS_LABEL[ds]}\n\nChưa đủ run theo lát để xếp hạng."
    paper_rank = sm.get("paper_rank", {})
    rows = [[
        r["label"], str(sm["rank"]["slice"].get(r["config"], DASH)), str(sm["rank"]["patient"].get(r["config"], DASH)),
        str(paper_rank.get(r["config"], DASH)),
    ] for r in block["rows"] if r["inflation"] is not None]
    head = (f"Spearman ρ giữa 2 cách chia = **{_f(sm.get('spearman_rho'), 3)}** (p = {_p(sm.get('spearman_p'))}, "
            f"n = {sm['n_with_slice']} cấu hình). Biên độ Dice giữa các cấu hình: theo bệnh nhân "
            f"{_f(sm['spread']['patient'])} điểm, theo lát {_f(sm['spread']['slice'])} điểm.")
    sv = block.get("seed_variance")
    if sv:
        head += (f" Mốc nhiễu: cùng cấu hình `{SEED_CONFIG}` chia theo bệnh nhân, {sv['n']} seed "
                 f"({', '.join(map(str, sv['seeds']))}) cho Dice {_f(sv['mean'])} ± {_f(sv['std'])} "
                 f"(biên độ {_f(sv['range'])} điểm).")
    return f"### {DS_LABEL[ds]}\n\n{head}\n\n" + _table(
        ["Cấu hình", "Hạng theo lát", "Hạng theo bệnh nhân", "Hạng trong bài báo (trong số có số liệu)"], rows)


def section_summary(data: dict) -> str:
    lines = []
    for ds in DATASETS:
        sm = data[ds]["summary"]
        if not sm.get("n_with_slice"):
            lines.append(f"- **{DS_LABEL[ds]}:** chưa có run theo lát ({sm['n_configs']} cấu hình theo bệnh nhân).")
            continue
        g = {m: sm.get(f"gap_{m}_paper") for m in MODES}
        gap_txt = "; ".join(
            f"{MODE_LABEL[m].lower()} lệch bài báo trung bình {_d(g[m]['mean'])} điểm "
            f"({g[m]['n_above_paper']}/{g[m]['n']} cấu hình cao hơn bài báo)"
            for m in MODES if g[m]
        )
        lines.append(
            f"- **{DS_LABEL[ds]}** ({sm['n_with_slice']}/{sm['n_configs']} cấu hình có đủ 2 cách chia): chia theo lát "
            f"làm Dice phồng trung bình **{_d(sm['inflation_mean'])}** điểm (từ {_d(sm['inflation_min'])} đến "
            f"{_d(sm['inflation_max'])}); {gap_txt}."
        )
    return "## Tóm tắt số liệu\n\n" + "\n".join(lines)


def render_markdown(data: dict, ckpt: str, seed: int, figure_rel: str | None) -> str:
    created = time.strftime("%Y-%m-%d %H:%M")
    intro = (
        f"Sinh tự động bởi `tools/compare_slice_vs_patient.py` lúc {created} — checkpoint `{ckpt}`, seed {seed}, "
        "split `test`. Đơn vị %, std `ddof=1`; `—` = chưa có run hoặc bài báo không công bố.\n\n"
        "**Giao thức.** Hai cột của dự án dùng **cùng mã đóng băng `v3.3-phase8-freeze`** (`93ea34b`; tệp đóng băng "
        "không đổi dòng nào ở `d371089`, `1e59e3f`, `c8fa15e`; 2 run Phase 7 ở `b609fe5` chỉ thiếu phần log bổ sung, số học như nhau), cùng "
        "cấu hình `[P]` (StepLR 30/0,1, không augmentation, λ = 1, 100 epoch), cùng cỡ test 1200 patch; **chỉ khác "
        "cách chia tập**: theo lát (`make_splits --mode slice`, xáo ngẫu nhiên từng patch như cách bài báo nhiều khả "
        "năng đã làm — **đối chứng công bằng với bài báo**) và theo bệnh nhân (`--mode patient`, 0% rò rỉ — **chuẩn y "
        "khoa, kết quả chính của dự án**). Run theo lát **chỉ dùng đối chứng học thuật**: không đưa "
        "lên ứng dụng, không chấm NSCLC.\n\n"
        "**Đọc bảng.** *Độ phồng* = Dice theo lát − Dice theo bệnh nhân trên **hai tập test khác nhau**; mục 4 đo lại "
        "trên **đúng các patch test chung** của hai cách chia (ghép cặp, cô lập ảnh hưởng của rò rỉ). Kiểm định chỉ làm "
        "ở mức nốt vì các lát cùng nốt tương quan."
    )
    parts = [f"# Đối chứng công bằng: chia theo lát vs theo bệnh nhân vs bài báo (Phase 18.4)\n\n{intro}",
             section_summary(data)]
    if figure_rel:
        parts.append(f"![Dice theo bệnh nhân → theo lát, kèm bài báo]({figure_rel})")
    parts.append(section_protocol(data))
    parts += [section_dice(ds, data[ds], ckpt, i + 2) for i, ds in enumerate(DATASETS)]
    parts.append("## 4. Độ phồng trên đúng các patch test chung (ghép cặp)\n\n"
                 "Cùng một patch được chấm bởi mô hình train theo bệnh nhân (chưa từng thấy nốt đó) và mô hình train theo "
                 "lát (đã thấy các lát khác của nốt đó trong train). Δ = lát − bệnh nhân.")
    parts += [section_common(ds, data[ds]) for ds in DATASETS]
    parts.append("## 5. Chỉ số phụ")
    parts += [section_extra(ds, data[ds]) for ds in DATASETS]
    parts.append("## 6. Thứ hạng cấu hình\n\n"
                 "Kết luận của bài báo dựa trên thứ tự giữa các cấu hình; bảng này kiểm tra thứ tự đó có giữ nguyên khi "
                 "đổi cách chia hay không.")
    parts += [section_rank(ds, data[ds]) for ds in DATASETS]
    return "\n\n".join(parts) + "\n"


# ---------------------------------------------------------------------------
# Hình
# ---------------------------------------------------------------------------
def render_figure(data: dict, out_path: Path, ckpt: str) -> str | None:
    """Dumbbell: mỗi cấu hình một hàng; chấm nhạt = theo bệnh nhân, chấm đậm = theo lát, hình thoi rỗng = bài báo."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    blocks = [(ds, data[ds]["rows"]) for ds in DATASETS if data[ds]["rows"]]
    if not blocks:
        return None
    vals = [v for _, rows in blocks for r in rows
            for v in ((r["patient"] or {}).get("dice"), (r["slice"] or {}).get("dice"), r["paper"]["dice"]) if v is not None]
    lo, hi = math.floor(min(vals)) - 1, math.ceil(max(vals)) + 2.5
    n_max = max(len(rows) for _, rows in blocks)
    fig, axes = plt.subplots(1, len(blocks), figsize=(6.2 * len(blocks), 0.42 * n_max + 1.9), squeeze=False)
    for ax, (ds, rows) in zip(axes[0], blocks):
        ys = np.arange(len(rows))[::-1] + (n_max - len(rows))   # cùng khoảng cách hàng ở mọi panel, canh trên
        for y, r in zip(ys, rows):
            p, s, pa = (r["patient"] or {}).get("dice"), (r["slice"] or {}).get("dice"), r["paper"]["dice"]
            if p is not None and s is not None:
                ax.plot([p, s], [y, y], color=C_LINK, lw=2, zorder=1, solid_capstyle="round")
            if p is not None:
                ax.scatter(p, y, s=70, color=C_PATIENT, edgecolor="white", linewidth=1.5, zorder=3)
            if s is not None:
                ax.scatter(s, y, s=70, color=C_SLICE, edgecolor="white", linewidth=1.5, zorder=4)
            if pa is not None:
                ax.scatter(pa, y, s=60, marker="D", facecolor="none", edgecolor=C_PAPER, linewidth=1.4, zorder=5)
            note = _d(r["inflation"], 1) if r["inflation"] is not None else "chờ run theo lát"
            ax.text(hi - 0.1, y, note, ha="right", va="center", fontsize=8, color="#333333")
        ax.set_yticks(ys, [r["label"] for r in rows], fontsize=8.5)
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.7, n_max - 0.3)
        ax.set_xlabel(f"Dice (%) — test 1200 patch, ckpt {ckpt}", fontsize=8.5)
        ax.set_title(DS_LABEL[ds], fontsize=10, loc="left")
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=8, colors="#555555")
        ax.tick_params(axis="y", length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#bbbbbb")
        ax.text(hi - 0.1, n_max - 0.45, "lát − BN", ha="right", va="center", fontsize=7.5, color="#666666")
    handles = [
        Line2D([], [], marker="o", ls="", color=C_PATIENT, markersize=8, label="Theo bệnh nhân (0% rò rỉ, chuẩn)"),
        Line2D([], [], marker="o", ls="", color=C_SLICE, markersize=8, label="Theo lát (có rò rỉ)"),
        Line2D([], [], marker="D", ls="", markerfacecolor="none", markeredgecolor=C_PAPER, markersize=7,
               label="Bài báo (Table 5–7)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Dice: chia theo bệnh nhân → chia theo lát, đối chiếu bài báo (Phase 18.4)", fontsize=10.5, y=1.06)
    fig.tight_layout(w_pad=4.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path.as_posix()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp-root", default="experiments", help="Thư mục experiments/ (chứa luna16/, lidc/)")
    parser.add_argument("--data-root", default="data", help="Thư mục data/ (splits/, splits_s1_slice/) — để đo rò rỉ")
    parser.add_argument("--out-dir", default="reports", help="Nơi ghi báo cáo, stats/ và figures/")
    parser.add_argument("--ckpt", default="last", choices=("last", "best"), help="Checkpoint (bảng chính dùng last)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    exp_root, data_root, out_dir = Path(args.exp_root), Path(args.data_root), Path(args.out_dir)
    seed = 42
    data = collect(exp_root, data_root, args.ckpt, seed)
    fig_path = out_dir / "figures" / f"slice_vs_patient_dice{'' if args.ckpt == 'last' else '_' + args.ckpt}.png"
    fig = render_figure(data, fig_path, args.ckpt)
    md_name = f"compare_slice_vs_patient{'' if args.ckpt == 'last' else '_' + args.ckpt}.md"
    fig_rel = fig_path.relative_to(out_dir).as_posix() if fig else None
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / md_name).write_text(render_markdown(data, args.ckpt, seed, fig_rel), encoding="utf-8")
    stats_path = out_dir / "stats" / md_name.replace(".md", ".json")
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(
        json.dumps({"ckpt": args.ckpt, "seed": seed, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), **data},
                   ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    for ds in DATASETS:
        sm = data[ds]["summary"]
        print(f"{DS_LABEL[ds]}: {sm['n_with_slice']}/{sm['n_configs']} cấu hình đủ 2 cách chia"
              + (f", độ phồng TB {sm['inflation_mean']:+.2f}" if sm.get("n_with_slice") else ""))
    print(f"→ {out_dir / md_name}, {stats_path}" + (f", {fig}" if fig else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
