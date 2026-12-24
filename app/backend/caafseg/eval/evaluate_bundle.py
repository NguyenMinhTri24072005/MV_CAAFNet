"""Quyết định thăng hạng một bundle ứng viên theo sáu cổng G1–G6 (PLAN 14.1, SPECS §14.1–14.2). Không cần torch.

    PYTHONPATH=app/backend:. python -m caafseg.eval.evaluate_bundle --kind seg --candidate <id>@<version> \\
        --clinical-dir reports/clinical --internal-candidate <csv> --internal-baseline <csv> --ops <json>

So **ghép cặp** ứng viên với bundle `production` cùng loại, giữ nguyên bundle còn lại của cặp, từ các kết quả đã chạy:
- `--clinical-dir`: thư mục báo cáo của `src.rgsn.clinical_eval_suite` có cả hai mô hình (`clinical_eval.json`, `tier1_candidates.csv`,
  `tier2_runs.csv`, `tier3_runs.csv`, `targets.csv`, `cases.csv`). `--run-suite` chạy bộ đánh giá đó cho đúng hai mô hình trước khi chấm (nên
  dùng Colab GPU, cần `--nsclc-dir` và `--lndb-dir`).
- `--internal-candidate`, `--internal-baseline`: kết quả tập `test` nội bộ. `seg`: CSV có cột `dataset, patient_id, nodule_id, dice_3d`, đủ
  `luna16` và `lidc`. `det`: thư mục `eval_det_luna16_test_*` của `src.detect.eval_det`.
- `--ops`: JSON số đo vận hành trên máy tham chiếu: `segment_p95_s` (seg); `peak_rss_mb`, `max_detect_s` (det).

Thiếu bằng chứng cho cổng nào thì cổng đó **không đạt**. Ghi `promotion_report.md` + `promotion.json` vào `<out-dir>/<id>/<version>/`; chỉ có số
tổng hợp, không có dữ liệu từng nốt của LNDb (`CC BY-NC-ND 4.0`). Mã thoát 0 = đạt cả sáu cổng, 1 = không đạt.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from caafseg.bundle import BundleError, bundle_digest, load_registry, verify_bundle  # noqa: E402
from caafseg.detect import load_detect_registry, production_entry  # noqa: E402

SCHEMA_VERSION = 1
GATES = ("G1", "G2", "G3", "G4", "G5", "G6")
MARGIN_PT = -1.0                    # không kém hơn: cận dưới KTC 95% của hiệu ghép cặp phải lớn hơn −1 điểm %
SEGMENT_P95_MAX_S = 15.0            # SLO §13.6
RSS_MAX_MB = 2.2 * 1024
DETECT_MAX_S = 324.0                # hạn chờ 360 s trừ 10%
PROTOCOL = "assisted_top5"
# Mọi phép kiểm bắt buộc của từng loại; `validate_promotions` dùng để chặn báo cáo bị cắt bớt
REQUIRED = {
    "seg": {"G1": ["Dice 3D trên LUNA16 test", "Dice 3D trên LIDC-IDRI test"],
            "G2": ["LNDb Tầng 2, bấm lệch 0 px", "LNDb Tầng 2, bấm lệch 6 px"],
            "G3": ["Dice 3D ghép nối, LNDb toàn tập"],
            "G4": ["Dice 3D ghép nối, NSCLC", "Tỷ lệ phân đoạn thất bại, NSCLC"],
            "G5": ["Mô hình ONNX khớp bản gốc", "Thời gian phân đoạn p95"],
            "G6": ["SHA256SUMS khớp mọi tệp", "Có model card nêu đúng phiên bản"]},
    "det": {"G1": ["CPM trên LUNA16 test"],
            "G2": ["CPM trên LNDb, ca có từ hai bác sĩ đọc", "Recall@5 trên LNDb, ca có từ hai bác sĩ đọc"],
            "G3": ["Dice 3D ghép nối, LNDb toàn tập", "Tỷ lệ bỏ sót, LNDb toàn tập"],
            "G4": ["Recall@5 trên NSCLC", "Dice 3D ghép nối, NSCLC", "Tỷ lệ bỏ sót, NSCLC"],
            "G5": ["Mô hình ONNX khớp bản gốc", "Bộ nhớ đỉnh của cặp mô hình", "Lượt quét lâu nhất"],
            "G6": ["SHA256SUMS khớp mọi tệp", "Có model card nêu đúng phiên bản"]},
}
CRITERIA: dict[str, Any] = {
    "spec": "SPECS §14.2", "margin_pt": MARGIN_PT, "segment_p95_max_s": SEGMENT_P95_MAX_S, "peak_rss_max_mb": RSS_MAX_MB,
    "detect_max_s": DETECT_MAX_S, "protocol": PROTOCOL,
}


# ---------------------------------------------------------------------------
# Phép so
# ---------------------------------------------------------------------------
def check(name: str, passed: bool | None, **values: Any) -> dict[str, Any]:
    """`passed=None` = thiếu bằng chứng → tính là không đạt."""
    return {"name": name, "passed": bool(passed), "missing": passed is None, **values}


def checked_digest(bundle_dir: Path) -> str:
    """Kiểm SHA-256 của từng tệp rồi mới trả mã băm của bundle (`bundle_digest` một mình chỉ băm danh sách)."""
    if bad := verify_bundle(bundle_dir):
        raise BundleError("bundle không toàn vẹn: " + "; ".join(f"{k}: {v}" for k, v in bad.items()))
    return bundle_digest(bundle_dir)


def per_patient(df: pd.DataFrame, col: str, nodule: str = "target_id") -> pd.Series:
    """Lần lặp → nốt → bệnh nhân, giống `clinical_eval_suite.per_patient`."""
    return df.groupby(["patient_id", nodule])[col].mean().groupby("patient_id").mean().sort_index()


def dice_check(name: str, new: pd.Series, old: pd.Series, n_boot: int, seed: int) -> dict[str, Any]:
    """Không kém hơn về Dice 3D theo bệnh nhân (điểm %)."""
    from src.external_report import patient_paired_test

    if not len(new) or not len(old):
        return check(name, None, reason="không có số liệu")
    if sorted(new.index) != sorted(old.index):
        return check(name, None, reason="hai mô hình không cùng tập bệnh nhân")
    t = patient_paired_test(new, old, n_boot, seed)
    lo, hi = t["diff_ci95"]
    p = 1.0 if t["n_ties"] == t["n_patients"] else t["wilcoxon_p"]
    return check(name, lo is not None and lo > MARGIN_PT, unit="điểm %", new=100 * float(new.mean()), old=100 * float(old.mean()),
                 delta=t["mean_diff"], ci95=[lo, hi], n_patients=t["n_patients"], wilcoxon_p=p)


def cpm_check(name: str, new: dict, old: dict, n_boot: int, seed: int, positive_ok: bool = False) -> dict[str, Any]:
    """Không kém hơn về CPM (điểm %); `positive_ok`: hiệu dương cũng đạt (G1 của bộ phát hiện, như §17.3)."""
    from src.rgsn.clinical_stats import compare_cpm

    if sorted(new) != sorted(old):
        return check(name, None, reason="hai mô hình không cùng tập bệnh nhân")
    r = compare_cpm({"old": old, "new": new}, "old", n_boot, seed)["new"]
    lo, hi = (None if v is None else 100 * v for v in r["delta_ci95"])
    d = 100 * r["delta"]
    return check(name, lo is not None and (lo > MARGIN_PT or (positive_ok and d > 0)), unit="điểm %", new=100 * r["cpm"],
                 old=100 * (r["cpm"] - r["delta"]), delta=d, ci95=[lo, hi], n_patients=r["n_patients"])


def not_lower(name: str, new: float | None, old: float | None, unit: str = "điểm %", lower_is_better: bool = False) -> dict[str, Any]:
    if new is None or old is None or not (math.isfinite(new) and math.isfinite(old)):
        return check(name, None, reason="không có số liệu")
    ok = new <= old + 1e-9 if lower_is_better else new >= old - 1e-9
    return check(name, ok, unit=unit, new=new, old=old, delta=new - old)


# ---------------------------------------------------------------------------
# Kết quả ngoại viện
# ---------------------------------------------------------------------------
class Clinical:
    """Đọc thư mục báo cáo của `clinical_eval_suite` và tìm khóa của từng mô hình theo `id@version`."""

    def __init__(self, folder: Path):
        rep = json.loads((folder / "clinical_eval.json").read_text(encoding="utf-8"))
        self.design = rep["design"]
        self.missing_cases = rep.get("missing") or []
        self.cases, self.targets, self.t1, self.t2, self.t3 = (
            pd.read_csv(folder / f"{n}.csv", dtype={"case_id": str, "patient_id": str})
            for n in ("cases", "targets", "tier1_candidates", "tier2_runs", "tier3_runs"))
        self.agr3 = set(self.targets.loc[self.targets["agr_level"] == 3, "target_id"])

    def key(self, kind: str, label: str) -> str:
        table = self.design["detectors" if kind == "det" else "segmentors"]
        for k, (i, v) in table.items():
            if f"{i}@{v}" == label:
                return k
        raise SystemExit(f"[LỖI] {label} không có trong báo cáo ngoại viện. Chạy lại với --run-suite.")

    def system(self, det: str, seg: str) -> str:
        d, s = self.key("det", det), self.key("seg", seg)
        for k, pair in self.design["systems"].items():
            if list(pair) == [d, s]:
                return k
        raise SystemExit(f"[LỖI] Báo cáo ngoại viện không có hệ thống ghép {det} + {seg}. Chạy lại với --run-suite.")

    def tier2(self, seg: str, ds: str, jitter: int) -> pd.Series:
        d = self.t2
        return per_patient(d[(d["dataset"] == ds) & (d["segmentor"] == self.key("seg", seg)) & (d["jitter_px"] == jitter)], "dice_3d")

    def tier3(self, det: str, seg: str, ds: str, col: str = "dice_3d", view: str = "all") -> pd.Series:
        d = self.t3
        d = d[(d["dataset"] == ds) & (d["system"] == self.system(det, seg)) & (d["protocol"] == PROTOCOL)]
        if view == "agr3":
            d = d[d["target_id"].isin(self.agr3)]
        elif view == "multi":
            d = d[d["n_readers"] >= 2]
        return per_patient(d, col)

    def _scans(self, ds: str, min_readers: int) -> pd.DataFrame:
        return self.cases[(self.cases["dataset"] == ds) & (self.cases["n_readers"] >= min_readers)]

    def detections(self, det: str, ds: str, min_readers: int = 1) -> dict[str, dict]:
        """Điểm TP / FP theo bệnh nhân, quy tắc khớp của dự án. Ở cả hai tập mỗi bệnh nhân có đúng một ca chụp."""
        scans = self._scans(ds, min_readers)
        d = self.t1[(self.t1["dataset"] == ds) & (self.t1["detector"] == self.key("det", det))]
        by_case = {c: g for c, g in d.groupby("case_id")}
        out = {}
        for r in scans.itertuples():
            g = by_case.get(r.case_id)
            tp = [] if g is None else [float(v) for v in g.loc[g["status_project"] == "TP", "score"]]
            fp = [] if g is None else [float(v) for v in g.loc[g["status_project"] == "FP", "score"]]
            out[r.case_id] = {"gt_scores": tp + [None] * (int(r.n_targets) - len(tp)), "fp_scores": fp, "n_scans": 1}
        return out

    def recall_at(self, det: str, ds: str, k: int, min_readers: int = 1) -> float | None:
        scans = self._scans(ds, min_readers)
        n = int(scans["n_targets"].sum())
        d = self.t1
        hit = ((d["dataset"] == ds) & (d["detector"] == self.key("det", det)) & (d["status_project"] == "TP") & (d["rank"] <= k)
               & d["case_id"].isin(set(scans["case_id"]))).sum()
        return 100.0 * float(hit) / n if n else None


def run_suite(kind: str, candidate: str, baseline: str, partner: str, a: argparse.Namespace) -> None:
    """Chạy bộ đánh giá ngoại viện cho đúng hai mô hình cần so. Giao thức, điểm bấm và cách chấm giữ nguyên, chỉ thay danh sách mô hình."""
    from src.rgsn import clinical_eval_suite as suite

    def split(label: str) -> tuple[str, str]:
        i, v = label.split("@")
        return i, v

    if kind == "det":
        suite.DETECTORS, suite.SEGMENTORS = {"D0": split(baseline), "D1": split(candidate)}, {"base": split(partner)}
        suite.SYSTEMS, suite.TIER2_PAIRS = {"OLD": ("D0", "base"), "NEW": ("D1", "base")}, ()
    else:
        suite.DETECTORS, suite.SEGMENTORS = {"D0": split(partner)}, {"base": split(baseline), "cand": split(candidate)}
        suite.SYSTEMS, suite.TIER2_PAIRS = {"OLD": ("D0", "base"), "NEW": ("D0", "cand")}, (("cand", "base"),)
    suite.BEST_DETECTOR, suite.BENCH_ONLY, suite.TIER3_PAIRS = "D0", (), (("NEW", "OLD"),)
    suite.SEG_LABEL = {k: f"{i}@{v}" for k, (i, v) in suite.SEGMENTORS.items()}
    if not (a.nsclc_dir and a.lndb_dir and a.cache_dir):
        raise SystemExit("[LỖI] --run-suite cần --nsclc-dir, --lndb-dir và --cache-dir")
    rc = suite.main(["--nsclc-dir", a.nsclc_dir, "--lndb-dir", a.lndb_dir, "--model-store", a.model_store, "--cache-dir", a.cache_dir,
                     "--out-dir", a.clinical_dir, "--n-boot", str(a.n_boot), "--seed", str(a.seed),
                     "--ref-dir", str(Path(a.cache_dir) / "khong_doi_chieu")])      # số NSCLC cũ thuộc mô hình khác
    if rc:
        raise SystemExit("[LỖI] Bộ đánh giá ngoại viện còn ca lỗi hoặc thiếu; sửa xong rồi chạy lại (có cache).")


# ---------------------------------------------------------------------------
# Kết quả nội bộ
# ---------------------------------------------------------------------------
def internal_seg(path: str | None, ds: str) -> pd.Series:
    if not path:
        return pd.Series(dtype=float)
    df = pd.read_csv(path, dtype={"patient_id": str, "nodule_id": str})
    if "split" in df:
        df = df[df["split"] == "test"]
    if {"det", "seg"} <= set(df):                                  # ghep.csv của báo cáo: chỉ lấy lượt bấm đúng tâm
        df = df[df["det"] == "click"]
    return per_patient(df[df["dataset"] == ds], "dice_3d", "nodule_id")


def internal_det(path: str | None) -> dict[str, dict] | None:
    if not path or not (Path(path) / "candidates.csv").is_file():
        return None
    d = Path(path)
    cand, gt = (pd.read_csv(d / f"{n}.csv", dtype={"patient_id": str, "scan_id": str}) for n in ("candidates", "per_nodule"))
    owner = dict(pd.concat([cand, gt])[["scan_id", "patient_id"]].drop_duplicates().itertuples(index=False, name=None))
    want = json.loads((d / "results.json").read_text(encoding="utf-8")).get("n_scans")
    if want is not None and int(want) != len(owner):
        raise SystemExit(f"[LỖI] {d}: {len(owner)} ca có dữ liệu, results.json ghi {want}")
    out: dict[str, dict] = {p: {"gt_scores": [], "fp_scores": [], "n_scans": 0} for p in sorted(set(owner.values()))}
    for p in owner.values():
        out[p]["n_scans"] += 1
    for p, s in gt[["patient_id", "score"]].itertuples(index=False):
        out[p]["gt_scores"].append(float(s) if np.isfinite(s) else None)
    for p, s in cand.loc[cand["status"] == "FP", ["patient_id", "score"]].itertuples(index=False):
        out[p]["fp_scores"].append(float(s))
    return out


# ---------------------------------------------------------------------------
# Sáu cổng
# ---------------------------------------------------------------------------
def evaluate(kind: str, candidate: str, baseline: str, partner: str, clinical: Clinical, bundle_dir: Path, *, internal_new: str | None,
             internal_old: str | None, ops: dict[str, Any], model_card: Path | None, n_boot: int = 10000, seed: int = 2024) -> dict[str, Any]:
    import yaml

    checked_digest(bundle_dir)                             # tệp bị sửa / thiếu / thừa → dừng ngay
    nb = (n_boot, seed)
    gates: dict[str, list[dict]] = {g: [] for g in GATES}
    pair_new, pair_old = ((candidate, partner), (baseline, partner)) if kind == "det" else ((partner, candidate), (partner, baseline))
    if clinical.missing_cases:
        gates["G2"].append(check("Đủ mọi ca ngoại viện", False, reason=f"thiếu {len(clinical.missing_cases)} ca"))
    if kind == "seg":
        for ds, name in (("luna16", "LUNA16"), ("lidc", "LIDC-IDRI")):
            gates["G1"].append(dice_check(f"Dice 3D trên {name} test", internal_seg(internal_new, ds), internal_seg(internal_old, ds), *nb))
        for j in (0, 6):
            gates["G2"].append(dice_check(f"LNDb Tầng 2, bấm lệch {j} px", clinical.tier2(candidate, "lndb", j), clinical.tier2(baseline, "lndb", j), *nb))
    else:
        new, old = internal_det(internal_new), internal_det(internal_old)
        gates["G1"].append(cpm_check("CPM trên LUNA16 test", new, old, *nb, positive_ok=True) if new and old
                           else check("CPM trên LUNA16 test", None, reason="không có số liệu"))
        gates["G2"].append(cpm_check("CPM trên LNDb, ca có từ hai bác sĩ đọc", clinical.detections(candidate, "lndb", 2),
                                     clinical.detections(baseline, "lndb", 2), *nb))
        gates["G2"].append(not_lower("Recall@5 trên LNDb, ca có từ hai bác sĩ đọc", clinical.recall_at(candidate, "lndb", 5, 2),
                                     clinical.recall_at(baseline, "lndb", 5, 2)))
        gates["G4"].append(not_lower("Recall@5 trên NSCLC", clinical.recall_at(candidate, "nsclc", 5), clinical.recall_at(baseline, "nsclc", 5)))
    for g, ds, name in (("G3", "lndb", "LNDb toàn tập"), ("G4", "nsclc", "NSCLC")):
        gates[g].append(dice_check(f"Dice 3D ghép nối, {name}", clinical.tier3(*pair_new, ds), clinical.tier3(*pair_old, ds), *nb))
        col, what = ("miss", "Tỷ lệ bỏ sót") if kind == "det" else ("failure", "Tỷ lệ phân đoạn thất bại")
        if kind == "det" or ds == "nsclc":
            new_rate, old_rate = (100 * float(clinical.tier3(*p, ds, col).mean()) for p in (pair_new, pair_old))
            gates[g].append(not_lower(f"{what}, {name}", new_rate, old_rate, lower_is_better=True))

    meta = yaml.safe_load((bundle_dir / "bundle.yaml").read_text(encoding="utf-8"))
    gates["G5"].append(check("Mô hình ONNX khớp bản gốc", ((meta.get("runtime") or {}).get("parity") or {}).get("passed") is True))

    def limit(name: str, key: str, top: float, unit: str) -> dict:
        v = ops.get(key)
        return check(name, None if v is None else float(v) <= top, unit=unit, new=v, limit=round(top, 1), **({"reason": f"thiếu {key} trong --ops"} if v is None else {}))

    if kind == "seg":
        gates["G5"].append(limit("Thời gian phân đoạn p95", "segment_p95_s", SEGMENT_P95_MAX_S, "s"))
    else:
        gates["G5"].append(limit("Bộ nhớ đỉnh của cặp mô hình", "peak_rss_mb", RSS_MAX_MB, "MB"))
        gates["G5"].append(limit("Lượt quét lâu nhất", "max_detect_s", DETECT_MAX_S, "s"))

    digest = bundle_digest(bundle_dir)
    gates["G6"].append(check("SHA256SUMS khớp mọi tệp", True, sha256=digest))              # đã kiểm từng tệp ở đầu hàm
    gates["G6"].append(check("Có model card nêu đúng phiên bản", bool(model_card and model_card.is_file()
                                                                 and all(x in model_card.read_text(encoding="utf-8") for x in candidate.split("@")))))
    out: dict[str, dict[str, Any]] = {g: {"passed": all(c["passed"] for c in cs) and bool(cs), "checks": cs} for g, cs in gates.items()}
    side = [dice_check(f"Dice 3D ghép nối LNDb, {n}", clinical.tier3(*pair_new, "lndb", view=v), clinical.tier3(*pair_old, "lndb", view=v), *nb)
            for v, n in (("agr3", "nốt 3/3 bác sĩ đồng thuận"), ("multi", "ca có từ hai bác sĩ đọc"))]
    # "tốt hơn" chỉ được nói khi p Holm < 0,05 trong họ các phép so Dice của báo cáo này
    from src.external_report import holm

    fam = [c for g in out.values() for c in g["checks"] if c.get("wilcoxon_p") is not None]
    for c, p in zip(fam, holm([c["wilcoxon_p"] for c in fam])):
        c["p_holm"], c["better"] = p, bool(p < 0.05 and c["delta"] > 0)
    return {"schema_version": SCHEMA_VERSION, "kind": kind, "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "candidate": candidate, "sha256": digest, "baseline": baseline, "partner": partner, "criteria": CRITERIA,
            "n_boot": n_boot, "seed": seed, "gates": out, "companion": side, "ops": ops, "passed": all(g["passed"] for g in out.values())}


def render(rep: dict[str, Any]) -> str:
    def f(v: Any, sign: bool = False) -> str:
        return "—" if v is None else f"{v:+.2f}".replace(".", ",") if sign else f"{v:.2f}".replace(".", ",")

    def row(c: dict) -> str:
        ci = c.get("ci95")
        state = "Thiếu số liệu" if c["missing"] else "Đạt" if c["passed"] else "**Không đạt**"
        lim = f" (tối đa {f(c['limit'])})" if "limit" in c else ""
        return (f"| {c['name']} | {f(c.get('new'))} | {f(c.get('old'))}{lim} | {f(c.get('delta'), True)} | "
                f"{'—' if not ci or ci[0] is None else f'[{f(ci[0], True)}; {f(ci[1], True)}]'} | {state} |")

    head = "| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |\n|---|---|---|---|---|---|"
    lines = [f"# Báo cáo thăng hạng: {rep['candidate']}", "",
             f"**Kết luận: {'ĐẠT cả sáu cổng' if rep['passed'] else 'KHÔNG ĐẠT — không được lên production'}.**", "",
             f"- Loại: {'bộ phát hiện' if rep['kind'] == 'det' else 'bộ phân đoạn'}; so với `{rep['baseline']}`; ghép với `{rep['partner']}`.",
             f"- SHA-256: `{rep['sha256']}`. Tạo lúc {rep['created']}, bootstrap {rep['n_boot']} lần, seed {rep['seed']}.",
             f"- Đây là lượt thứ {rep.get('lndb_use', 1)} dùng LNDb để duyệt mô hình. Càng nhiều lượt, LNDb càng kém độc lập (SPECS §14.5).",
             f"- *Không kém hơn* = cận dưới KTC 95% của chênh lệch lớn hơn {f(rep['criteria']['margin_pt'])} điểm %.", ""]
    for g in GATES:
        lines += [f"## {g} — {'Đạt' if rep['gates'][g]['passed'] else 'Không đạt'}", "", head, *map(row, rep["gates"][g]["checks"]), ""]
    better = [c["name"] for g in rep["gates"].values() for c in g["checks"] if c.get("better")]
    lines += ["## Nhóm in kèm (không quyết định)", "", head, *map(row, rep["companion"]), "",
              "Mô hình mới tốt hơn có ý nghĩa thống kê (p Holm < 0,05) ở: " + ("; ".join(better) if better else "không phép so nào") + ".", "",
              "> Công cụ nghiên cứu, không phải thiết bị y tế, không dùng cho chẩn đoán.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Chấm sáu cổng thăng hạng của một bundle ứng viên (SPECS §14.2)")
    p.add_argument("--kind", required=True, choices=("seg", "det"), help="seg = bộ phân đoạn, det = bộ phát hiện")
    p.add_argument("--candidate", required=True, help="id@version của ứng viên")
    p.add_argument("--baseline", default=None, help="id@version đang dùng (mặc định production cùng loại)")
    p.add_argument("--partner", default=None, help="id@version của mô hình còn lại trong cặp (mặc định production)")
    p.add_argument("--model-store", default="models")
    p.add_argument("--clinical-dir", default="reports/clinical", help="Báo cáo ngoại viện có cả hai mô hình")
    p.add_argument("--run-suite", action="store_true", help="Chạy bộ đánh giá ngoại viện cho hai mô hình trước khi chấm")
    p.add_argument("--nsclc-dir", default=None, help="Chỉ dùng với --run-suite")
    p.add_argument("--lndb-dir", default=None, help="Chỉ dùng với --run-suite")
    p.add_argument("--cache-dir", default=None, help="Chỉ dùng với --run-suite")
    p.add_argument("--internal-candidate", default=None, help="Kết quả test nội bộ của ứng viên")
    p.add_argument("--internal-baseline", default=None, help="Kết quả test nội bộ của mô hình đang dùng")
    p.add_argument("--ops", default=None, help="JSON số đo vận hành trên máy tham chiếu")
    p.add_argument("--model-card", default=None, help="Mặc định app/models/MODEL_CARD_<id>_v<version>.md")
    p.add_argument("--out-dir", default=None, help="Mặc định app/models/promotions hoặc promotions_detect")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=2024)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    reg = REPO_ROOT / "app" / "models"

    def production(kind: str) -> str:
        e = production_entry((load_detect_registry if kind == "det" else load_registry)(reg / ("registry_detect.yaml" if kind == "det" else "registry.yaml")))
        if e is None:
            raise SystemExit(f"[LỖI] registry chưa có {kind} production")
        return f"{e['id']}@{e['version']}"

    baseline = a.baseline or production(a.kind)
    partner = a.partner or production("seg" if a.kind == "det" else "det")
    if a.candidate == baseline:
        raise SystemExit("[LỖI] Ứng viên trùng mô hình đang dùng.")
    if a.run_suite:
        run_suite(a.kind, a.candidate, baseline, partner, a)
    bid, version = a.candidate.split("@")
    out_root = Path(a.out_dir) if a.out_dir else reg / ("promotions_detect" if a.kind == "det" else "promotions")
    rep = evaluate(a.kind, a.candidate, baseline, partner, Clinical(Path(a.clinical_dir)), Path(a.model_store) / bid / version,
                   internal_new=a.internal_candidate, internal_old=a.internal_baseline,
                   ops=json.loads(Path(a.ops).read_text(encoding="utf-8")) if a.ops else {},
                   model_card=Path(a.model_card) if a.model_card else reg / f"MODEL_CARD_{bid}_v{version}.md", n_boot=a.n_boot, seed=a.seed)
    out = out_root / bid / version
    rep["lndb_use"] = 1 + sum(p.parent != out for r in ("promotions", "promotions_detect") for p in (reg / r).glob("*/*/promotion.json"))
    out.mkdir(parents=True, exist_ok=True)
    from src.rgsn.clinical_stats import clean

    (out / "promotion.json").write_text(json.dumps(clean(rep), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    (out / "promotion_report.md").write_text(render(rep), encoding="utf-8", newline="\n")
    for g in GATES:
        print(f"{g}: {'đạt' if rep['gates'][g]['passed'] else 'KHÔNG ĐẠT'} — " + "; ".join(
            f"{c['name']} {'✓' if c['passed'] else '✗'}" for c in rep["gates"][g]["checks"]))
    print(f"{'ĐẠT' if rep['passed'] else 'KHÔNG ĐẠT'} → {out / 'promotion_report.md'}")
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
