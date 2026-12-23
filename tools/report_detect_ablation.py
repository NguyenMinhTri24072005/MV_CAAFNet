"""Phase 19.2 / 19B.3 — Bảng đối chứng Detector D0..D4 và đối chiếu bài SCPM-Net, MedIA 2022 (SPECS §19.2, §19B.3).

Công cụ hậu kiểm (ngoài hợp đồng notebook, không cần GPU hay torch). Đọc `results.json` + `candidates.csv` của từng run và nốt thật ở
`<data-dir>/<dataset>/{targets,ignored}.csv`:

    uv run python -X utf8 tools/report_detect_ablation.py [--exp-root experiments/detect/luna16] [--data-dir data/detect_3d] \
        [--splits-dir data/splits] [--out-dir reports/detect] [--n-boot 10000] [--seed 2024]

Sinh `<out-dir>/ablation_scpm.{md,json}` với CPM theo hai luật chấm:
- luật dự án: trúng khi `d ≤ max(r_gt, 3 mm)`, ứng viên trùng tính FP. Giá trị tính lại phải trùng `results.json` (`< 1e-12`), sai thì dừng;
- luật LUNA16 gốc: trúng khi `d ≤ r_gt`, bỏ qua ứng viên trùng.
ΔCPM so với `D0` dùng bootstrap ghép cặp theo bệnh nhân. Lượt chấm D4 bước cửa sổ 24 mm (thư mục `eval_det_luna16_test_best_s24`) được thêm
vào khi có.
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

from src.detect import froc  # noqa: E402
from src.external_report import holm  # noqa: E402
from src.rgsn.clinical_stats import clean, compare_cpm, paired_family, patient_cpm, per_patient_scores  # noqa: E402

DETECTORS = (
    ("D0", "scpm_baseline_s42", "Lưới 24³, Focal + OHEM, không SIoU"),
    ("D1", "scpm_se_coord_refocal_s42", "D0 + SE + bản đồ tọa độ + gộp giãn nở + Re-Focal"),
    ("D2", "scpm_full_sioupp_s42", "D1 + hai mức 24³ và 48³ + L_SIoU++, kênh gấp 1,5"),
    ("D3", "scpm_full_aug3d_cos_s42", "D2 + tăng cường 3D + lịch cosine"),
    ("D4", "scpm_official_s42", "Kiến trúc theo mã chính thức của tác giả (Phase 19B)"),
)
DATASETS = (("luna16", "val"), ("luna16", "test"), ("nsclc", "test"))
DS_LABEL = {"luna16_val": "LUNA16 val", "luna16_test": "LUNA16 test", "nsclc_test": "NSCLC (ngoại viện)"}
RULES = {"project": {"hit_min_mm": 3.0, "duplicates_as_fp": True}, "luna16": {"hit_min_mm": 0.0, "duplicates_as_fp": False}}
RULE_LABEL = {"project": "luật dự án", "luna16": "luật LUNA16 gốc"}
S24 = "eval_det_luna16_test_best_s24"
# Sensitivity (%) tại 1 / 2 / 8 FP/scan, chép từ Table 1–4 của Luo et al., MedIA 2022 (arXiv 2104.05215v2, trang 11 và 13)
PAPER_TABLES = (
    ("Table 1", "Baseline + OHEM + Focal Loss", (89.3, 90.2, 91.5), "D0"),
    ("Table 1", "Baseline + OHEM + Re-Focal Loss", (91.2, 92.4, 92.5), "D1"),
    ("Table 2", "không SE, không CA", (86.8, 89.4, 90.4), "D0"),
    ("Table 2", "CPM-Net (SE + CA, gộp hai mức)", (91.2, 92.4, 92.5), "D1"),
    ("Table 3", "CPM-Net + L_SIoU++ (SCPM-Net)", (92.3, 92.7, 94.8), "D2"),
    ("Table 3", "CPM-Net + L_SIoU++ (SCPM-Net)", (92.3, 92.7, 94.8), "D4"),
    ("Table 4", "Ours (SCPM-Net)", (92.3, 92.7, 94.8), "D3"),
    ("Table 4", "Ours (SCPM-Net)", (92.3, 92.7, 94.8), "D4"),
)
PAPER_T5 = {"fps": froc.FROC_FPS, "sens": (74.3, 82.9, 88.9, 92.2, 93.9, 95.8, 96.4), "cpm": 89.2}
DASH = "—"


def spheres(path: Path, ids: set[str]) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    df = pd.read_csv(path, dtype={"scan_id": str, "patient_id": str})
    df = df[df["scan_id"].isin(ids)]
    return ({s: g[["z", "y", "x", "r_mm"]].to_numpy(float) for s, g in df.groupby("scan_id")},
            dict(zip(df["scan_id"], df["patient_id"])))


def load_truth(data_dir: Path, splits_dir: Path, ds: str, split: str) -> dict[str, dict[str, Any]]:
    """`{scan: {gts, ignored, patient_id}}` cho mọi scan của split, kể cả scan không có nốt."""
    ids = [str(s) for s in json.loads((splits_dir / f"detect_{ds}.json").read_text(encoding="utf-8"))[split]]
    gts, _ = spheres(data_dir / ds / "targets.csv", set(ids))
    ign, _ = spheres(data_dir / ds / "ignored.csv", set(ids))
    sc = pd.read_csv(data_dir / ds / "scans.csv", dtype={"scan_id": str, "patient_id": str})
    pid = dict(zip(sc["scan_id"], sc["patient_id"]))
    empty = np.zeros((0, 4))
    return {s: {"gts": gts.get(s, empty), "ignored": ign.get(s, empty), "patient_id": pid[s]} for s in ids}


def load_run(run_dir: Path, folder: str, truth: dict[str, dict]) -> tuple[dict[str, dict], dict[str, Any]] | None:
    d = run_dir / folder
    if not (d / "results.json").is_file():
        return None
    c = pd.read_csv(d / "candidates.csv", dtype={"scan_id": str})
    if set(c["scan_id"]) - set(truth):
        raise ValueError(f"{d}: candidates.csv có scan không thuộc split")
    by = {s: g.sort_values("rank")[["z", "y", "x", "r_mm", "score"]].to_numpy(float) for s, g in c.groupby("scan_id")}
    per_scan = {s: {**t, "cands": by.get(s, np.zeros((0, 5)))} for s, t in truth.items()}
    return per_scan, json.loads((d / "results.json").read_text(encoding="utf-8"))


def score_run(per_scan: dict, res: dict, where: str) -> dict[str, Any]:
    """Tóm tắt theo hai luật; luật dự án phải khớp `results.json` đã chấm trên GPU."""
    out = {}
    for rule, kw in RULES.items():
        s = froc.summarize(per_scan, n_boot=0, **kw)
        s.pop("_curve")
        s.pop("_rows")
        out[rule] = s
    ref, got = res["metrics"], out["project"]
    diff = max([abs(got["cpm"] - ref["cpm"])] + [abs(got["sens_at_fps"][k] - v) for k, v in ref["sens_at_fps"].items()]
               + [abs(got[f"recall@{k}"] - ref[f"recall@{k}"]) for k in froc.TOPK_RECALL])
    if diff > 1e-12 or got["n_nodules"] != ref["n_nodules"] or got["n_scans"] != ref["n_scans"]:
        raise ValueError(f"{where}: tính lại từ candidates.csv lệch results.json ({diff:.3g})")
    return {"rules": out, "max_diff_vs_results_json": diff, "params": res["params"], "epoch": res["epoch"]}


def collect(exp_root: Path, data_dir: Path, splits_dir: Path, n_boot: int, seed: int) -> dict[str, Any]:
    out: dict[str, Any] = {"datasets": {}}
    for ds, split in DATASETS:
        truth, key = load_truth(data_dir, splits_dir, ds, split), f"{ds}_{split}"
        runs = {}
        for name, run, _ in DETECTORS:
            got = load_run(exp_root / run, f"eval_det_{key}_best", truth)
            if got:
                runs[name] = got
        if key == "luna16_test" and (got := load_run(exp_root / "scpm_official_s42", S24, truth)):
            runs["D4 (bước 24)"] = got
        block = {"n_scans": len(truth), "n_nodules": int(sum(len(t["gts"]) for t in truth.values())),
                 "n_patients": len({t["patient_id"] for t in truth.values()}),
                 "runs": {n: score_run(ps, res, f"{n} {key}") for n, (ps, res) in runs.items()}, "bootstrap": {}, "wilcoxon": {}}
        for rule, kw in RULES.items():
            pp = {n: per_patient_scores(ps, **kw) for n, (ps, _) in runs.items()}
            cmp = compare_cpm(pp, "D0", n_boot, seed)
            main = [n for n in cmp if n != "D0"]
            for n, p in zip(main, holm([cmp[n]["p_boot"] for n in main])):
                cmp[n]["p_boot_holm"] = p
            block["wilcoxon"][rule] = paired_family({n: patient_cpm(p) for n, p in pp.items()}, [(n, "D0") for n in main], n_boot, seed)
            block["bootstrap"][rule] = cmp
        out["datasets"][key] = block
    val = out["datasets"]["luna16_val"]["runs"]
    out["selected_by_val_cpm"] = max(val, key=lambda n: val[n]["rules"]["project"]["cpm"])
    return out


# ---------------------------------------------------------------------------
def _pc(v: float | None, nd: int = 2) -> str:
    return DASH if v is None else f"{100 * v:.{nd}f}"


def _ci(b: list, sign: bool = False) -> str:
    return "" if b[0] is None else f" [{100 * b[0]:{'+' if sign else ''}.2f}; {100 * b[1]:{'+' if sign else ''}.2f}]"


def _table(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows])


def _fp(x: float) -> str:
    return f"{x:.3g}"


def render_markdown(data: dict[str, Any], n_boot: int, seed: int) -> str:
    ds_all, win = data["datasets"], data["selected_by_val_cpm"]
    s24 = "D4 (bước 24)" in ds_all["luna16_test"]["runs"]
    parts = [
        "# Detector D0..D4 và đối chiếu bài SCPM-Net (Phase 19.2, 19B.3)",
        f"Sinh tự động bởi `tools/report_detect_ablation.py` lúc {time.strftime('%Y-%m-%d %H:%M')}. Mọi số tính lại từ `candidates.csv`; luật dự "
        "án đã được đối chiếu với `results.json` chấm trên GPU (lệch ≤ 1e-12). "
        f"KTC 95% và ΔCPM: bootstrap ghép cặp theo bệnh nhân, {n_boot} mẫu, seed {seed}.",
        "- **Luật dự án:** trúng khi `d ≤ max(r_gt, 3 mm)`; ứng viên thứ hai trúng cùng một nốt tính là FP.\n"
        "- **Luật LUNA16 gốc:** trúng khi `d ≤ r_gt`; bỏ qua ứng viên trùng. Dùng để đặt cạnh số của bài báo.\n"
        "- **CPM** là trung bình sensitivity tại 0,125; 0,25; 0,5; 1; 2; 4; 8 FP/scan.",
        "**Cách gọi tên.** `D0..D3` là các bộ phát hiện *xây dựng dựa trên* SCPM-Net: cùng công thức loss và siêu tham số chính nhưng khác kiến "
        "trúc (SPECS §19B.0). Chỉ `D4` theo kiến trúc trong mã của tác giả.",
        "## 1. Cấu hình", _table(["Mã", "Run", "Khác biệt chính"], [[f"**{n}**", f"`{r}`", d] for n, r, d in DETECTORS]),
        f"Chọn theo CPM trên LUNA16 val: **{win}**. Tập test và NSCLC không tham gia lựa chọn."]
    parts.append("## 2. CPM theo hai luật")
    for key, b in ds_all.items():
        rows = []
        for n, r in b["runs"].items():
            cell = [f"**{n}**"]
            for rule in RULES:
                c = b["bootstrap"][rule][n]
                cell += [_pc(c["cpm"]) + _ci(c["ci95"]),
                         DASH if c["delta"] is None else f"{100 * c['delta']:+.2f}{_ci(c['delta_ci95'], True)}, p = {c['p_boot_holm']:.3g}"]
            rows.append(cell)
        parts.append(f"### {DS_LABEL[key]} ({b['n_scans']} scan, {b['n_nodules']} nốt, {b['n_patients']} bệnh nhân)\n\n" + _table(
            ["Mã", "CPM luật dự án (%)", "ΔCPM so với D0", "CPM luật LUNA16 (%)", "ΔCPM so với D0"], rows))
    parts.append("`p` là p-value bootstrap hai phía, hiệu chỉnh Holm trong từng bảng và từng luật.")
    rows = [[DS_LABEL[key], f"{t['a']} vs D0", str(t["n_patients"]), f"{t['mean_diff']:+.2f} [{t['diff_ci95'][0]:+.2f}; {t['diff_ci95'][1]:+.2f}]",
             f"{t['wilcoxon_p']:.3g}", f"{t['wilcoxon_p_holm']:.3g}"] for key, b in ds_all.items() for t in b["wilcoxon"]["project"]]
    parts.append("### Wilcoxon signed-rank ghép cặp theo bệnh nhân (luật dự án)\n\nMỗi bệnh nhân có nốt được gán phần đóng góp CPM của mình (tỷ lệ nốt trúng, "
                 "trung bình 7 mốc FP/scan). Với NSCLC, trung bình của đại lượng này đúng bằng CPM.\n\n"
                 + _table(["Tập", "So sánh", "n", "Δ [KTC 95%] (điểm %)", "Wilcoxon p", "p Holm"], rows))
    parts.append("## 3. FROC, Recall@K và sai số định vị (luật dự án)")
    for key, b in ds_all.items():
        rows = []
        for n, r in b["runs"].items():
            s = r["rules"]["project"]
            rows.append([f"**{n}**", *(_pc(v, 1) for v in s["sens_at_fps"].values()), *(_pc(s[f"recall@{k}"], 1) for k in froc.TOPK_RECALL),
                         f"{s['center_error_mm']['mean']:.2f}", f"{s['radius_error_mm']['mean']:.2f}", f"{s['n_detected']}/{s['n_nodules']}"])
        parts.append(f"### {DS_LABEL[key]}\n\n" + _table(
            ["Mã", *(f"S@{_fp(f)}" for f in froc.FROC_FPS), *(f"R@{k}" for k in froc.TOPK_RECALL), "Lệch tâm (mm)", "Sai số r (mm)", "Nốt trúng"], rows))

    t = ds_all["luna16_test"]["runs"]

    def sens(n: str, rule: str, f: float) -> str:
        return _pc(t[n]["rules"][rule]["sens_at_fps"][str(f)], 1)

    rows = [[tab, mod, " / ".join(f"{v:.1f}" for v in vals), f"**{n}**", " / ".join(sens(n, "luna16", f) for f in (1.0, 2.0, 8.0)),
             " / ".join(sens(n, "project", f) for f in (1.0, 2.0, 8.0))] for tab, mod, vals, n in PAPER_TABLES if n in t]
    parts += [
        "## 4. Đối chiếu Table 1–4 của bài báo",
        "Sensitivity (%) tại 1 / 2 / 8 FP/scan trên LUNA16. Mỗi dòng ghép cấu hình của bài với cấu hình **gần nhất** của dự án; đây không phải phép "
        "so ngang hàng vì giao thức khác nhau (mục 5).",
        _table(["Bảng", "Cấu hình của bài", "Bài báo", "Dự án", "Luật LUNA16", "Luật dự án"], rows),
        "## 5. Đối chiếu Table 5 và khác biệt giao thức",
        _table(["Nguồn", *(f"S@{_fp(f)}" for f in froc.FROC_FPS), "CPM"],
               [["SCPM-Net, bài báo (10-fold)", *(f"{v:.1f}" for v in PAPER_T5["sens"]), f"{PAPER_T5['cpm']:.1f}"]]
               + [[f"{n}, luật LUNA16", *(_pc(v, 1) for v in r["rules"]["luna16"]["sens_at_fps"].values()), _pc(r["rules"]["luna16"]["cpm"], 1)]
                  for n, r in t.items()]),
        _table(["Khía cạnh", "Bài báo", "Dự án"], [
            ["Chia dữ liệu", "Table 1–4: 9 tập con train, 1 tập con kiểm định; Table 5: 10-fold", "1 lần chia cố định theo bệnh nhân 575 / 129 / 184 scan"],
            ["Dữ liệu train", "khoảng 799 scan mỗi fold", "575 scan"],
            ["Bước cửa sổ khi suy luận", "24 mm", "64 mm" + ("; có thêm một lượt D4 bước 24 mm" if s24 else "; lượt D4 bước 24 mm chạy ở PLAN 20.2b, chưa có số")],
            ["Số seed", "không nêu", "1 (seed 42)"]]),
        "## 6. Giới hạn",
        "- Mỗi cấu hình có 1 seed. Bootstrap theo bệnh nhân không bao gồm dao động do huấn luyện lại.\n"
        "- D2 so với D1 đổi cùng lúc số mức đầu ra, L_SIoU++ và số kênh, nên không tách được đóng góp riêng của L_SIoU++.\n"
        "- NSCLC chỉ có một khối u đích mỗi bệnh nhân. Nốt thật khác, nếu có, bị tính là FP."]
    return "\n\n".join(parts) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Bảng đối chứng Detector D0..D4 và bài SCPM-Net (SPECS §19.2, §19B.3)")
    p.add_argument("--exp-root", default="experiments/detect/luna16", help="Thư mục chứa các run Detector")
    p.add_argument("--data-dir", default="data/detect_3d", help="Thư mục chứa <dataset>/targets.csv, ignored.csv, scans.csv")
    p.add_argument("--splits-dir", default="data/splits", help="Thư mục chứa detect_<dataset>.json")
    p.add_argument("--out-dir", default="reports/detect")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=2024)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    data = collect(Path(a.exp_root), Path(a.data_dir), Path(a.splits_dir), a.n_boot, a.seed)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ablation_scpm.md").write_text(render_markdown(data, a.n_boot, a.seed), encoding="utf-8")
    payload = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_boot": a.n_boot, "seed": a.seed, "rules": RULES,
               "detectors": {n: {"run": r, "note": d} for n, r, d in DETECTORS},
               "paper": {"tables_1_4": [{"table": t, "module": m, "sens_at_1_2_8": v, "matched": n} for t, m, v, n in PAPER_TABLES],
                         "table_5": PAPER_T5}, **data}
    (out / "ablation_scpm.json").write_text(json.dumps(clean(payload), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"→ {out / 'ablation_scpm.md'}, .json; chọn theo val: {data['selected_by_val_cpm']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
