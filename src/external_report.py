"""Phân tích & báo cáo kiểm định ngoại viện NSCLC-Radiogenomics — SPECS §10.5, OPEN_ISSUES X2–X7.

    python -m src.external_report --exp-root experiments --ext-dataset nsclc --ckpt last --seed 42 \
        --selected data/NSCLC-Radiogenomics/nsclc_selected.csv --n-boot 10000 --boot-seed 2024 \
        --out-dir reports/external

Phân tích hậu kỳ, không cần torch: chỉ đọc `<exp-root>/<ds>/<run>/eval_ext-<ext>_<ckpt>/{per_patch_metrics.csv,
results.json, preds.npz}` (do `src.evaluate_external` ghi) và `eval_test_<ckpt>/per_patch_metrics.csv` (Δ nội bộ).
**Đơn vị thống kê là bệnh nhân** (X7): Dice của một bệnh nhân = trung bình Dice các patch của bệnh nhân đó.

Đầu ra trong `--out-dir` (hậu tố `_<ckpt>_s<seed>` khi khác cặp mặc định `last`/`42`):
- `nsclc_table.md` — bảng chính (Dice theo BN + KTC 95% bootstrap theo BN, metric theo patch, Dice gộp, Pred/GT,
  tỷ lệ rỗng, Δ so với test nội bộ), phân tích khám phá, biến thiên seed, kiểm định, sơ đồ loại trừ, hạn chế
- `nsclc_strata.md` — phân tầng mô tả (đường kính, kernel, thuốc cản quang, độ dày lát), không kiểm định
- `stats/*.json` — Wilcoxon ghép cặp (chính) + paired t theo BN, hiệu chỉnh Holm trong từng nhóm
  (`H1` = `caaf_hausdorff` vs `baseline_resunetpp` cho LUNA16 và LIDC; `secondary`; `exploratory` chỉ LUNA16)
- `figures/*.png` — dotplot Dice theo BN, Dice theo đường kính, diffmap 6 ca của `caaf_hausdorff` LUNA16
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.preprocess_nsclc import (
    SEALED_N_PATIENTS,
    SEALED_SELECTED_SHA256,
    load_selected,
    sha256_file,
)
from src.stats_test import paired_test
from src.utils import save_json

MAIN_CONFIGS = ("baseline_resunetpp", "pa_resunet", "ca_resunet", "pcam_dice", "caaf_dice", "caaf_sobel",
                "caaf_laplacian", "caaf_hausdorff")
TRAIN_DATASETS = ("luna16", "lidc")
DS_LABEL = {"luna16": "LUNA16", "lidc": "LIDC-IDRI"}
EXPLORATORY_SUFFIXES = ("imp-karimi-aug-cos", "s3-lam-0.2", "s3-karimi-sq")
SEED_VARIANTS = (7, 123)
EXCLUDED_SUFFIXES = ("s1-slice",)
COLLECTION_PATIENTS = 211           # số BN của collection nsclc_radiogenomics trên IDC (SPECS §10.1)
SPEC_FLOW = (211, 144, 139, 139, 83, 66)  # C0 → C5 theo SPECS §10.1 (để đối chiếu)
DEFAULT_DATA_DIR = Path("data/processed")  # nơi có <ext>/test.h5 (chỉ dùng cho diffmap)
DIAMETER_BINS = ((10.0, 15.0, "[10,15)"), (15.0, 20.0, "[15,20)"), (20.0, 30.0 + 1e-9, "[20,30]"))
DASH = "—"
LIMITATIONS = [
    "Ground truth chỉ do **1 người vẽ bán tự động** (ePAD / 3D Slicer), trong khi nhãn LIDC-IDRI/LUNA16 là đồng thuận "
    "≥ 50% của tới 4 bác sĩ → khác định nghĩa biên; không so sánh Dice ngoại viện với giới hạn liên người đọc của LIDC (X2).",
    "Chỉ **1 nơi** (Stanford, nhóm `R01`, đa số máy GE) → chưa đại diện cho đa trung tâm.",
    "Khối u NSCLC (10–29 mm) lớn hơn phân bố huấn luyện (trung vị LUNA16 8,8 mm) → lệch miền kích thước (X3).",
    "Đã loại khối u > 30 mm hoặc không lọt khung 64×64 quanh trọng tâm 3D (C4, C5) → kết quả **không** đại diện cho "
    "mọi khối u NSCLC; patch luôn cắt quanh trọng tâm mặt nạ thật (như nội bộ) nên không đo được lỗi định vị.",
    "Thông tin thuốc cản quang thiếu ở 34/66 ca (ô trống = **không rõ**, không suy ra \"không tiêm\") (X5).",
    "Ngưỡng 0,5, `ckpt = last` và 16 run seed 42 cố định trước khi chạy; `best`, seed 7/123, `imp-karimi-aug-cos` và "
    "`S3` chỉ là phân tích phụ/khám phá, không thay kết luận chính (X6).",
]


# ---------------------------------------------------------------------------
# Thống kê theo bệnh nhân
# ---------------------------------------------------------------------------
def patient_scores(df: pd.DataFrame, metric: str = "dice") -> pd.Series:
    """Trung bình `metric` (thang [0, 1]) các patch của từng bệnh nhân, bỏ NaN; chỉ mục = patient_id đã sắp xếp."""
    if "patient_id" not in df.columns or metric not in df.columns:
        raise KeyError(f"cần cột patient_id và {metric!r}")
    s = df.assign(patient_id=df["patient_id"].astype(str)).groupby("patient_id")[metric].mean()
    return s.sort_index().astype(float)


def bootstrap_mean_ci(values: Any, n_boot: int = 10000, seed: int = 2024, alpha: float = 0.05) -> tuple[float, float] | tuple[None, None]:
    """KTC (1 − alpha) percentile của trung bình, lấy mẫu lại có hoàn lại theo bệnh nhân; tất định theo `seed`."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0 or n_boot <= 0:
        return None, None
    rng = np.random.default_rng(int(seed))
    means = np.empty(int(n_boot), dtype=np.float64)
    chunk = 2000
    for i in range(0, int(n_boot), chunk):
        k = min(chunk, int(n_boot) - i)
        means[i:i + k] = v[rng.integers(0, len(v), size=(k, len(v)))].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def holm(pvals: list[float | None]) -> list[float | None]:
    """Hiệu chỉnh Holm–Bonferroni (step-down, đơn điệu, chặn 1); giữ None/NaN ở nguyên vị trí và không tính vào m."""
    idx = [i for i, p in enumerate(pvals) if p is not None and math.isfinite(float(p))]
    order = sorted(idx, key=lambda i: float(pvals[i]))
    m = len(order)
    out: list[float | None] = [None] * len(pvals)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * float(pvals[i])))
        out[i] = running
    return out


def patient_paired_test(a: pd.Series, b: pd.Series, n_boot: int = 10000, seed: int = 2024) -> dict[str, Any]:
    """Wilcoxon signed-rank + paired t theo bệnh nhân (dùng lại `stats_test.paired_test`, thang %), kèm KTC Δ."""
    if set(a.index) != set(b.index):
        raise ValueError(f"hai mô hình không cùng tập bệnh nhân: a={len(a)}, b={len(b)}, "
                         f"chung={len(set(a.index) & set(b.index))}")
    da = pd.DataFrame({"patch_id": a.index.astype(str), "dice": a.to_numpy(dtype=float)})
    db = pd.DataFrame({"patch_id": b.index.astype(str), "dice": b.to_numpy(dtype=float)})
    res = paired_test(da, db, "dice")
    diff = 100.0 * (a - b.reindex(a.index)).to_numpy(dtype=float)
    lo, hi = bootstrap_mean_ci(diff, n_boot, seed)
    res.update(unit_of_analysis="patient", n_patients=res.pop("n"), diff_ci95=[lo, hi],
               n_a_better=int((diff > 0).sum()), n_b_better=int((diff < 0).sum()), n_ties=int((diff == 0).sum()),
               primary="wilcoxon_p")
    return res


# ---------------------------------------------------------------------------
# Thu thập kết quả
# ---------------------------------------------------------------------------
def ext_dir(run_dir: Path, ext: str, ckpt: str) -> Path:
    return run_dir / f"eval_ext-{ext}_{ckpt}"


def collect(exp_root: str | Path, ext: str, ckpt: str) -> dict[tuple[str, str], dict[str, Any]]:
    """`{(dataset, run): {...}}` cho mọi run có `eval_ext-<ext>_<ckpt>/per_patch_metrics.csv` (bỏ run `__s1-slice`)."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for csv in sorted(Path(exp_root).glob(f"*/*/eval_ext-{ext}_{ckpt}/per_patch_metrics.csv")):
        run_dir = csv.parent.parent
        if run_dir.name.partition("__")[2] in EXCLUDED_SUFFIXES:
            continue
        df = pd.read_csv(csv, dtype={"patch_id": str, "patient_id": str})
        res_path = csv.parent / "results.json"
        res = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}
        internal = run_dir / f"eval_test_{ckpt}" / "per_patch_metrics.csv"
        out[(run_dir.parent.name, run_dir.name)] = {
            "run_dir": run_dir,
            "per_patch": df,
            "patient": patient_scores(df),
            "results": res,
            "internal_patient": (patient_scores(pd.read_csv(internal, dtype={"patch_id": str, "patient_id": str}))
                                 if internal.exists() else None),
        }
    return out


def comparisons(seed: int) -> list[dict[str, Any]]:
    """Danh sách so sánh khai báo trước (SPECS §10.5): `group` ∈ {H1, secondary, exploratory}, A vs B."""
    s = f"_s{seed}"
    comps = [{"group": "H1", "a": (ds, f"caaf_hausdorff{s}"), "b": (ds, f"baseline_resunetpp{s}"),
              "label": f"{DS_LABEL[ds]}: caaf_hausdorff vs baseline_resunetpp"} for ds in TRAIN_DATASETS]
    for ds in TRAIN_DATASETS:
        comps.append({"group": "secondary", "a": (ds, f"caaf_dice{s}"), "b": (ds, f"pcam_dice{s}"),
                      "label": f"{DS_LABEL[ds]}: caaf_dice vs pcam_dice (AAC)"})
        comps.append({"group": "secondary", "a": (ds, f"caaf_hausdorff{s}"), "b": (ds, f"caaf_dice{s}"),
                      "label": f"{DS_LABEL[ds]}: caaf_hausdorff vs caaf_dice (Hausdorff)"})
    for cfg in MAIN_CONFIGS:
        comps.append({"group": "secondary", "a": ("lidc", f"{cfg}{s}"), "b": ("luna16", f"{cfg}{s}"),
                      "label": f"{cfg}: huấn luyện LIDC-IDRI vs LUNA16"})
    base = f"caaf_hausdorff{s}"
    comps += [
        {"group": "exploratory", "a": ("luna16", f"{base}__imp-karimi-aug-cos"), "b": ("luna16", base),
         "label": "LUNA16: imp-karimi-aug-cos vs caaf_hausdorff"},
        {"group": "exploratory", "a": ("luna16", f"{base}__imp-karimi-aug-cos"), "b": ("luna16", f"baseline_resunetpp{s}"),
         "label": "LUNA16: imp-karimi-aug-cos vs baseline_resunetpp"},
        {"group": "exploratory", "a": ("luna16", f"{base}__s3-lam-0.2"), "b": ("luna16", base),
         "label": "LUNA16: s3-lam-0.2 vs caaf_hausdorff"},
        {"group": "exploratory", "a": ("luna16", f"{base}__s3-karimi-sq"), "b": ("luna16", base),
         "label": "LUNA16: s3-karimi-sq vs caaf_hausdorff"},
    ]
    return comps


def run_comparisons(found: dict, seed: int, n_boot: int, boot_seed: int) -> list[dict[str, Any]]:
    """Chạy các so sánh có đủ 2 run; Holm riêng từng nhóm (trên Wilcoxon — kiểm định chính — và trên t)."""
    rows = []
    for comp in comparisons(seed):
        a, b = found.get(comp["a"]), found.get(comp["b"])
        row = {**comp, "a": "/".join(comp["a"]), "b": "/".join(comp["b"])}
        if a is None or b is None:
            row["skipped"] = "thiếu " + ", ".join("/".join(k) for k, v in ((comp["a"], a), (comp["b"], b)) if v is None)
        else:
            row.update(patient_paired_test(a["patient"], b["patient"], n_boot, boot_seed))
        rows.append(row)
    for group in ("H1", "secondary", "exploratory"):
        members = [r for r in rows if r["group"] == group and "skipped" not in r]
        for key in ("wilcoxon_p", "p"):
            for r, adj in zip(members, holm([r.get(key) for r in members])):
                r[f"{key}_holm"] = adj
        for r in members:
            r["holm_family_size"] = len(members)
    return rows


# ---------------------------------------------------------------------------
# Định dạng
# ---------------------------------------------------------------------------
def _f(v: float | None, nd: int = 2) -> str:
    return DASH if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{nd}f}"


def _p(v: float | None) -> str:
    return DASH if v is None else f"{v:.3g}"


def _ci(mean: float | None, lo: float | None, hi: float | None) -> str:
    return DASH if mean is None else f"{mean:.2f} [{_f(lo)}, {_f(hi)}]"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _metric(res: dict, name: str) -> str:
    m = (res.get("metrics") or {}).get(name) or {}
    if m.get("mean") is None:
        return DASH
    return f"{m['mean']:.2f} ± {m['std']:.2f}" if m.get("std") is not None else f"{m['mean']:.2f}"


def summarize_run(item: dict, n_boot: int, boot_seed: int) -> dict[str, Any]:
    """Dice theo BN (%) + KTC 95%, Dice BN của test nội bộ và Δ."""
    pat = 100.0 * item["patient"].to_numpy(dtype=float)
    lo, hi = bootstrap_mean_ci(pat, n_boot, boot_seed)
    internal = item["internal_patient"]
    int_mean = float(100.0 * internal.mean()) if internal is not None and len(internal) else None
    mean = float(pat.mean()) if len(pat) else None
    return {"dice_patient": mean, "ci": (lo, hi), "n_patients": int(len(pat)), "internal": int_mean,
            "delta": None if mean is None or int_mean is None else mean - int_mean}


def run_row(label_ds: str, label_run: str, item: dict, n_boot: int, boot_seed: int) -> list[str]:
    s = summarize_run(item, n_boot, boot_seed)
    res = item["results"]
    summ = res.get("summary") or {}
    return [label_ds, label_run, _ci(s["dice_patient"], *s["ci"]), _metric(res, "dice"), _metric(res, "iou"),
            _metric(res, "sensitivity"), _f(summ.get("dice_global")), _f(summ.get("pred_gt_ratio"), 3),
            _f(summ.get("empty_pred_pct"), 1), _f(s["internal"]),
            DASH if s["delta"] is None else f"{s['delta']:+.2f}"]


RUN_HEADER = ["Huấn luyện", "Mô hình", "Dice theo BN (KTC 95%)", "Dice patch", "IoU patch", "Sens patch",
              "Dice gộp", "Pred/GT", "Rỗng (%)", "Dice BN test nội bộ", "Δ (ngoại − nội)"]


def stats_table(rows: list[dict], group: str) -> str:
    body = []
    for r in rows:
        if r["group"] != group:
            continue
        if "skipped" in r:
            body.append([r["label"], DASH, DASH, DASH, DASH, DASH, DASH, f"bỏ qua ({r['skipped']})"])
            continue
        lo, hi = r["diff_ci95"]
        body.append([r["label"], f"{r['mean_diff']:+.2f}", f"[{_f(lo)}, {_f(hi)}]", _p(r["wilcoxon_p"]),
                     _p(r.get("wilcoxon_p_holm")), _p(r["p"]), _p(r.get("p_holm")),
                     f"{r['n_used']} ({r['n_a_better']}/{r['n_b_better']}/{r['n_ties']})"])
    if not body:
        return "_Không có so sánh._"
    return _table(["So sánh (A vs B)", "Δ TB A − B (điểm %)", "KTC 95% Δ", "Wilcoxon p", "p Holm", "t-test p",
                   "p Holm (t)", "n BN (A>B / A<B / =)"], body)


# ---------------------------------------------------------------------------
# Phân tầng & sơ đồ loại trừ
# ---------------------------------------------------------------------------
def strata_labels(selected: pd.DataFrame) -> pd.DataFrame:
    """Nhãn phân tầng mô tả của từng bệnh nhân (chỉ mục = patient_id)."""
    df = selected.set_index(selected["patient_id"].astype(str))
    d = df["diameter_2d_mm"].astype(float)
    diam = pd.Series(DASH, index=df.index)
    for lo, hi, lab in DIAMETER_BINS:
        diam[(d >= lo) & (d < hi)] = lab
    kern = df.get("ct_kernel", pd.Series("", index=df.index)).fillna("").astype(str).str.upper()
    maker = df.get("ct_manufacturer", pd.Series("", index=df.index)).fillna("").astype(str).str.upper()
    kernel = pd.Series("khác", index=df.index)
    kernel[kern == "LUNG"] = "LUNG"
    kernel[kern == "STANDARD"] = "STANDARD"
    kernel[kern.isin(["BONE", "BONEPLUS"])] = "BONE/BONEPLUS"
    kernel[kern.str.match(r"^B\d") & maker.str.contains("SIEMENS")] = "Siemens B*"
    contrast_raw = df.get("ct_contrast", pd.Series(None, index=df.index))
    contrast = pd.Series("không rõ", index=df.index)
    contrast[contrast_raw.notna() & (contrast_raw.astype(str).str.strip() != "")] = "có ghi"
    thick = df.get("ct_thickness_mm", pd.Series(np.nan, index=df.index)).astype(float)
    thickness = pd.Series(DASH, index=df.index)
    thickness[thick <= 1.25] = "≤ 1,25 mm"
    thickness[thick > 1.25] = "2,5 mm"
    return pd.DataFrame({"Đường kính 2D (mm)": diam, "Kernel": kernel, "Thuốc cản quang": contrast,
                         "Độ dày lát": thickness})


STRATA_ORDER = {
    "Đường kính 2D (mm)": [lab for _, _, lab in DIAMETER_BINS],
    "Kernel": ["LUNG", "STANDARD", "BONE/BONEPLUS", "Siemens B*", "khác"],
    "Thuốc cản quang": ["có ghi", "không rõ"],
    "Độ dày lát": ["≤ 1,25 mm", "2,5 mm"],
}


def strata_doc(found: dict, selected: pd.DataFrame, seed: int, n_boot: int, boot_seed: int, ckpt: str, ext: str) -> str:
    labels = strata_labels(selected)
    parts = [f"# Phân tầng mô tả — {ext.upper()} (`ckpt = {ckpt}`, seed {seed})",
             "", "Dice theo bệnh nhân (%) trong từng tầng, KTC 95% bootstrap theo bệnh nhân "
             f"(`n_boot = {n_boot}`, `boot_seed = {boot_seed}`). **Chỉ mô tả, không kiểm định** (SPECS §10.5); "
             "tầng nhỏ có KTC rất rộng.", ""]
    for var, order in STRATA_ORDER.items():
        levels = [lv for lv in order if (labels[var] == lv).any()]
        if not levels:
            continue
        header = ["Huấn luyện", "Mô hình"] + [f"{lv} (n={int((labels[var] == lv).sum())})" for lv in levels]
        body = []
        for ds in TRAIN_DATASETS:
            for cfg in MAIN_CONFIGS:
                item = found.get((ds, f"{cfg}_s{seed}"))
                if item is None:
                    continue
                pat = item["patient"]
                cells = []
                for lv in levels:
                    ids = labels.index[labels[var] == lv]
                    v = 100.0 * pat.reindex(ids).dropna().to_numpy(dtype=float)
                    lo, hi = bootstrap_mean_ci(v, n_boot, boot_seed)
                    cells.append(_ci(float(v.mean()) if len(v) else None, lo, hi))
                body.append([DS_LABEL[ds], cfg] + cells)
        parts += [f"## {var}", "", _table(header, body) if body else "_Chưa có kết quả._", ""]
    return "\n".join(parts) + "\n"


def exclusion_flow(selected_path: Path, selected: pd.DataFrame) -> list[tuple[str, int | None]]:
    """Sơ đồ loại trừ (STARD/CONSORT); tính lại từ `nsclc_seg_survey.csv` nếu có, ngược lại dùng số của SPECS §10.1."""
    survey_path = selected_path.parent / "nsclc_seg_survey.csv"
    labels = ["Collection `nsclc_radiogenomics` (IDC)", "C0–C1: có SEG khối u người vẽ trên CT, 1 segment, không rỗng",
              "C2: độ dày & khoảng cách lát ≤ 2,5 mm, thể tích đều lát", "C3: ≥ 3 lát dương tính",
              "C4: đường kính 2D ≤ 30 mm", "C5: lọt khung 64×64 quanh trọng tâm 3D, lề ≥ 5 px"]
    if not survey_path.is_file():
        return list(zip(labels, SPEC_FLOW))
    sv = pd.read_csv(survey_path, dtype={"patient_id": str}, encoding="utf-8-sig")
    ok = sv[(sv.get("error").fillna("").astype(str) == "") & (sv["n_segments"].fillna(1) == 1)]
    counts: list[int | None] = [COLLECTION_PATIENTS, ok["patient_id"].nunique()]
    geo = ok[(ok["ct_thickness_mm"].astype(float) <= 2.5) & (ok["ct_slice_spacing_mm"].astype(float) <= 2.5)
             & ok["ct_regular_3d"].astype(str).str.lower().isin(["true", "1"])]
    counts.append(geo["patient_id"].nunique())
    c3 = geo[geo["n_slices"] >= 3]
    counts.append(c3["patient_id"].nunique())
    c4 = c3[c3["diameter_2d_mm"].astype(float) <= 30.0]
    counts.append(c4["patient_id"].nunique())
    c5 = c4[c4["fit_margin_px"].astype(float) >= 5]
    counts.append(c5["patient_id"].nunique())
    return list(zip(labels, counts))


# ---------------------------------------------------------------------------
# Hình
# ---------------------------------------------------------------------------
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_patient_dotplot(found: dict, seed: int, path: Path, title: str) -> Path | None:
    plt = _plt()
    keys = [(ds, f"{cfg}_s{seed}") for ds in TRAIN_DATASETS for cfg in MAIN_CONFIGS if (ds, f"{cfg}_s{seed}") in found]
    if not keys:
        return None
    fig, ax = plt.subplots(figsize=(max(8.0, 0.65 * len(keys)), 4.2))
    rng = np.random.default_rng(0)
    for i, key in enumerate(keys):
        v = 100.0 * found[key]["patient"].to_numpy(dtype=float)
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=7, alpha=0.7,
                   c="tab:blue" if key[0] == "luna16" else "tab:orange")
        ax.hlines(v.mean(), i - 0.3, i + 0.3, colors="black", lw=1.4)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([f"{DS_LABEL[d]}\n{r.rsplit('_s', 1)[0]}" for d, r in keys], rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("Dice theo bệnh nhân (%)")
    ax.set_ylim(-2, 102)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_dice_vs_diameter(found: dict, selected: pd.DataFrame, seed: int, path: Path, title: str) -> Path | None:
    plt = _plt()
    diam = selected.set_index(selected["patient_id"].astype(str))["diameter_2d_mm"].astype(float)
    keys = [(ds, f"{cfg}_s{seed}") for ds in TRAIN_DATASETS for cfg in ("baseline_resunetpp", "caaf_hausdorff")
            if (ds, f"{cfg}_s{seed}") in found]
    if not keys:
        return None
    fig, axes = plt.subplots(1, len(TRAIN_DATASETS), figsize=(10, 3.8), sharey=True, squeeze=False)
    for j, ds in enumerate(TRAIN_DATASETS):
        ax = axes[0, j]
        for cfg, color in (("baseline_resunetpp", "tab:gray"), ("caaf_hausdorff", "tab:red")):
            item = found.get((ds, f"{cfg}_s{seed}"))
            if item is None:
                continue
            pat = item["patient"]
            ax.scatter(diam.reindex(pat.index), 100.0 * pat, s=12, alpha=0.75, c=color, label=cfg)
        for lo, _, _ in DIAMETER_BINS[1:]:
            ax.axvline(lo, color="gray", ls=":", lw=0.8)
        ax.set_title(f"Huấn luyện {DS_LABEL[ds]}", fontsize=9)
        ax.set_xlabel("Đường kính 2D tương đương (mm)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower left")
    axes[0, 0].set_ylabel("Dice theo bệnh nhân (%)")
    axes[0, 0].set_ylim(-2, 102)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def diffmap_cases(item: dict, k: int = 2) -> list[tuple[str, str]]:
    """`k` BN tốt nhất, `k` quanh trung vị, `k` kém nhất; mỗi BN lấy patch có diện tích GT lớn nhất."""
    pat = item["patient"].sort_values(kind="stable")
    n = len(pat)
    if n == 0:
        return []
    mid = n // 2
    picks = list(pat.index[-k:][::-1]) + list(pat.index[max(0, mid - k // 2): max(0, mid - k // 2) + k]) + list(pat.index[:k])
    seen, out = set(), []
    df = item["per_patch"]
    for pid, tag in zip(picks, ["tốt nhất"] * k + ["trung vị"] * k + ["kém nhất"] * k):
        if pid in seen:
            continue
        seen.add(pid)
        sub = df[df["patient_id"].astype(str) == pid].sort_values(["gt_area", "patch_id"], ascending=[False, True])
        out.append((str(sub["patch_id"].iloc[0]), f"{tag} · BN {pid} · Dice BN {100 * pat[pid]:.1f}%"))
    return out


def plot_external_diffmap(item: dict, ext: str, ckpt: str, data_dir: Path, path: Path, title: str) -> Path | None:
    """Diffmap (CT, GT, dự đoán, TP/TN/FP/FN) dùng lại `visualize.diff_rgb` / `load_split_images`."""
    from src.visualize import diff_rgb, load_split_images

    preds = ext_dir(item["run_dir"], ext, ckpt) / "preds.npz"
    if not preds.is_file() or not (data_dir / ext / "test.h5").is_file():
        return None
    cases = diffmap_cases(item)
    ids = [c[0] for c in cases]
    with np.load(preds) as z:
        pos = {str(p): i for i, p in enumerate(z["patch_id"])}
        pred = np.stack([z["pred_bin"][pos[p]] for p in ids])
    img, gt = load_split_images(data_dir, ext, "test", ids)
    plt = _plt()
    fig, axes = plt.subplots(len(ids), 4, figsize=(8.4, 2.2 * len(ids)), squeeze=False)
    for r, (pid, label) in enumerate(cases):
        panels = [(img[r], "gray", "CT"), (gt[r], "gray", "GT"), (pred[r], "gray", "Dự đoán"),
                  (diff_rgb(pred[r], gt[r]), None, "TP lục · TN lam · FP đỏ · FN vàng")]
        for c, (data, cmap, head) in enumerate(panels):
            ax = axes[r, c]
            scale = {"cmap": cmap, "vmin": 0, "vmax": 1} if cmap else {}
            ax.imshow(data, interpolation="nearest", **scale)
            ax.set_title(head if r == 0 else "", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[r, 0].set_ylabel(label.replace(" · ", "\n"), fontsize=6.5)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Báo cáo
# ---------------------------------------------------------------------------
def generate(exp_root: str | Path = "experiments", ext: str = "nsclc", ckpt: str = "last", seed: int = 42,
             selected: str | Path = "data/NSCLC-Radiogenomics/nsclc_selected.csv", n_boot: int = 10000,
             boot_seed: int = 2024, out_dir: str | Path = "reports/external",
             data_dir: str | Path = DEFAULT_DATA_DIR, figures: bool = True) -> dict[str, Any]:
    out_dir = Path(out_dir)
    tag = "" if (ckpt, int(seed)) == ("last", 42) else f"_{ckpt}_s{seed}"
    stats_dir = out_dir / f"stats{tag}"
    fig_dir = out_dir / "figures"
    stats_dir.mkdir(parents=True, exist_ok=True)
    selected_path = Path(selected)
    sel = load_selected(selected_path)
    sha = sha256_file(selected_path)
    found = collect(exp_root, ext, ckpt)
    patients = set(sel["patient_id"].astype(str))
    for key, item in found.items():
        if set(item["patient"].index) != patients:
            raise ValueError(f"{'/'.join(key)}: tập bệnh nhân ({len(item['patient'])}) khác danh sách chọn "
                             f"({len(patients)}) — chạy lại evaluate_external trên đúng test.h5")
    comps = run_comparisons(found, int(seed), int(n_boot), int(boot_seed))
    for r in comps:
        if "skipped" in r:
            continue
        name = f"{r['group']}__{r['a'].replace('/', '-')}__vs__{r['b'].replace('/', '-')}_dice.json"
        save_json({**r, "ext_dataset": ext, "ckpt": ckpt, "n_boot": int(n_boot), "boot_seed": int(boot_seed)},
                  stats_dir / name)
    save_json({"ext_dataset": ext, "ckpt": ckpt, "seed": int(seed), "n_boot": int(n_boot), "boot_seed": int(boot_seed),
               "comparisons": comps}, stats_dir / "summary.json")

    s = f"_s{seed}"
    main_rows = [run_row(DS_LABEL[ds], cfg, found[(ds, f"{cfg}{s}")], n_boot, boot_seed)
                 for ds in TRAIN_DATASETS for cfg in MAIN_CONFIGS if (ds, f"{cfg}{s}") in found]
    explo_rows = [run_row("LUNA16", f"caaf_hausdorff{s}__{suf}", found[("luna16", f"caaf_hausdorff{s}__{suf}")],
                          n_boot, boot_seed)
                  for suf in EXPLORATORY_SUFFIXES if ("luna16", f"caaf_hausdorff{s}__{suf}") in found]
    seed_vals = {}
    for sd in (*SEED_VARIANTS, int(seed)):
        item = found.get(("luna16", f"caaf_hausdorff_s{sd}"))
        if item is not None:
            seed_vals[sd] = float(100.0 * item["patient"].mean())
    flow = exclusion_flow(selected_path, sel)
    missing = [f"{ds}/{cfg}{s}" for ds in TRAIN_DATASETS for cfg in MAIN_CONFIGS if (ds, f"{cfg}{s}") not in found]

    figs: list[str] = []
    if figures and found:
        fig_dir.mkdir(parents=True, exist_ok=True)
        cands = [
            plot_patient_dotplot(found, int(seed), fig_dir / f"dotplot_patient_dice_{ext}_{ckpt}_s{seed}.png",
                                 f"Dice theo bệnh nhân trên {ext.upper()} (n = {len(patients)}), ckpt {ckpt}, seed {seed}"),
            plot_dice_vs_diameter(found, sel, int(seed), fig_dir / f"dice_vs_diameter_{ext}_{ckpt}_s{seed}.png",
                                  f"Dice theo bệnh nhân và đường kính khối u ({ext.upper()}, ckpt {ckpt})"),
        ]
        item = found.get(("luna16", f"caaf_hausdorff{s}"))
        if item is not None:
            cands.append(plot_external_diffmap(item, ext, ckpt, Path(data_dir),
                                               fig_dir / f"diffmap_luna16_caaf_hausdorff{s}_{ext}_{ckpt}.png",
                                               f"luna16/caaf_hausdorff{s} → {ext.upper()} [{ckpt}]: tốt nhất / trung vị / kém nhất"))
        figs = [p.as_posix() for p in cands if p is not None]

    seal_line = ("khớp niêm phong SPECS §10.1" if sha == SEALED_SELECTED_SHA256
                 else f"**⚠ KHÁC niêm phong** `{SEALED_SELECTED_SHA256}` — chỉ là phân tích phụ")
    n_patches = int(len(next(iter(found.values()))["per_patch"])) if found else 0
    parts = [
        f"# Kiểm định ngoại viện — {ext.upper()}-Radiogenomics (`ckpt = {ckpt}`, seed {seed})",
        "",
        f"Sinh bởi `src.external_report` lúc {time.strftime('%Y-%m-%d %H:%M')}. Suy luận thuần (không huấn luyện lại, "
        f"ngưỡng `eval.threshold` = 0,5 của từng run). {len(patients)} bệnh nhân / {n_patches} patch "
        f"(`nsclc_selected.csv` SHA-256 `{sha[:16]}…`, {seal_line}). **Đơn vị thống kê là bệnh nhân**: Dice BN = trung "
        f"bình Dice các patch của BN, rồi trung bình {len(patients)} BN; KTC 95% bootstrap theo BN "
        f"(`n_boot = {n_boot}`, `boot_seed = {boot_seed}`). Metric theo patch (mean ± std, %) chỉ để tham khảo. "
        "Δ = Dice BN ngoại viện − Dice BN trên test nội bộ của cùng run (`eval_test_<ckpt>`).",
        "",
        "## 1. Bảng chính (16 run seed 42 của Table 5–7)",
        "",
        _table(RUN_HEADER, main_rows) if main_rows else "_Chưa có kết quả `eval_ext-*` nào._",
    ]
    if missing:
        parts += ["", f"Chưa có kết quả cho {len(missing)} run: " + ", ".join(f"`{m}`" for m in missing) + "."]
    parts += ["", "## 2. Kiểm định ghép cặp theo bệnh nhân", "",
              "Wilcoxon signed-rank là kiểm định chính, paired t-test để đối chiếu; Δ = A − B (điểm %, > 0 là A tốt hơn). "
              "Holm hiệu chỉnh **trong từng nhóm**.", "",
              "### 2.1 Giả thuyết chính H1 (khai báo trước, Holm trên 2 kiểm định)", "", stats_table(comps, "H1"), "",
              "### 2.2 So sánh phụ (Holm trong nhóm)", "", stats_table(comps, "secondary"), "",
              "### 2.3 Khám phá — chỉ LUNA16 (Holm riêng nhóm; không thay kết luận chính)", "",
              stats_table(comps, "exploratory"), "",
              "## 3. Phân tích khám phá", "",
              _table(RUN_HEADER, explo_rows) if explo_rows else "_Chưa có run khám phá nào được đánh giá._", ""]
    if seed_vals:
        vals = np.array(list(seed_vals.values()))
        sd_txt = f"{vals.mean():.2f} ± {vals.std(ddof=1):.2f}" if len(vals) > 1 else f"{vals.mean():.2f}"
        parts += ["**Biến thiên seed** (`luna16/caaf_hausdorff`, Dice BN, không kiểm định): "
                  + ", ".join(f"s{k} {v:.2f}" for k, v in sorted(seed_vals.items())) + f" → mean ± std {sd_txt}.", ""]
    parts += ["## 4. Sơ đồ chọn ca (STARD/CONSORT)", "",
              _table(["Bước", "Số bệnh nhân còn lại"], [[lab, DASH if n is None else str(n)] for lab, n in flow]), ""]
    if flow and flow[-1][1] != len(sel):
        parts += [f"⚠ Bước cuối ({flow[-1][1]}) khác số ca trong danh sách chọn ({len(sel)}).", ""]
    if len(sel) != SEALED_N_PATIENTS:
        parts += [f"⚠ Danh sách chọn có {len(sel)} BN, khác {SEALED_N_PATIENTS} BN đã niêm phong.", ""]
    parts += ["## 5. Hạn chế (bắt buộc)", "", *[f"- {t}" for t in LIMITATIONS], "",
              "## 6. Tệp kèm theo", "",
              f"- Phân tầng mô tả: `nsclc_strata{tag}.md`",
              f"- Kiểm định: `stats{tag}/*.json` (`summary.json` gộp)",
              *[f"- Hình: `{Path(p).name}`" for p in figs], ""]
    table_path = out_dir / f"nsclc_table{tag}.md"
    table_path.write_text("\n".join(parts), encoding="utf-8")
    strata_path = out_dir / f"nsclc_strata{tag}.md"
    strata_path.write_text(strata_doc(found, sel, int(seed), int(n_boot), int(boot_seed), ckpt, ext), encoding="utf-8")
    return {"table": table_path.as_posix(), "strata": strata_path.as_posix(), "stats_dir": stats_dir.as_posix(),
            "figures": figs, "n_runs": len(found), "missing_main": missing,
            "n_comparisons": sum("skipped" not in r for r in comps)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp-root", default="experiments", help="Gốc experiments/<ds>/<run>/eval_ext-*")
    parser.add_argument("--ext-dataset", default="nsclc", choices=("nsclc",), help="Tập ngoại viện")
    parser.add_argument("--ckpt", default="last", choices=("last", "best"), help="Checkpoint (chính: last)")
    parser.add_argument("--seed", type=int, default=42, help="Seed của các run chính")
    parser.add_argument("--selected", default="data/NSCLC-Radiogenomics/nsclc_selected.csv",
                        help="Danh sách ca đã niêm phong (phân tầng, sơ đồ loại trừ)")
    parser.add_argument("--n-boot", type=int, default=10000, help="Số lần bootstrap theo bệnh nhân")
    parser.add_argument("--boot-seed", type=int, default=2024, help="Seed bootstrap (tất định)")
    parser.add_argument("--out-dir", default="reports/external", help="Thư mục báo cáo")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = generate(args.exp_root, args.ext_dataset, args.ckpt, args.seed, args.selected, args.n_boot, args.boot_seed,
                   args.out_dir)
    print(f"{out['n_runs']} run có eval_ext, {out['n_comparisons']} so sánh → {out['table']}, {out['strata']}, "
          f"{out['stats_dir']}/; {len(out['figures'])} hình")
    if out["missing_main"]:
        print(f"  chưa có {len(out['missing_main'])}/16 run chính: {', '.join(out['missing_main'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
