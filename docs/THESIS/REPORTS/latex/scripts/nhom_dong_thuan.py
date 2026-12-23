"""Lọc kết quả nội bộ theo số bác sĩ đồng thuận (SPECS §20.7c). Chỉ đọc CSV/JSON nguồn; hàm nào cũng đối chiếu được với số toàn tập đã kiểm toán.

Nhóm: "4" = nốt 4/4 bác sĩ (n_readers >= 4 ở dữ liệu 2D và phát hiện, num_raters == 4 ở dữ liệu 2.5D); "all" = toàn tập; "1", "2", "3" = x/4 bác sĩ.
"""
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

from dung_chung import ROOT, doc_json

sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "tools")) if p not in sys.path]
from report_detect_ablation import DETECTORS, RULES, S24, load_run, load_truth  # noqa: E402
from src.detect import froc  # noqa: E402
from src.external_report import holm  # noqa: E402
from src.rgsn.clinical_stats import compare_cpm, paired_family, patient_cpm, per_patient_scores  # noqa: E402

B, SEED = 10000, 2024
W = ["world_x", "world_y", "world_z"]


def chon(r, g):
    """Mặt nạ chọn theo số bác sĩ; nhóm 4 gồm cả cụm gộp có trên 4 lượt khoanh."""
    r = np.asarray(r, float)
    return np.ones(len(r), bool) if g == "all" else np.minimum(r, 4) == int(g)


# ---------- 2D ----------
@lru_cache(None)
def doc_gia(ds, bcbic=False):
    return pd.read_csv(ROOT / f"data/interim/{ds}{'_bcbic' if bcbic else ''}/patches.csv", usecols=["patch_id", "n_readers"]).set_index("patch_id").n_readers


@lru_cache(None)
def bang_2d(ds, run):
    d = pd.read_csv(ROOT / "experiments" / ds / run / "eval_test_last/per_patch_metrics.csv")
    d["R"] = doc_gia(ds, "bcbic" in run).reindex(d.patch_id).values
    assert d.R.notna().all(), run
    d["nod"] = d.patch_id.str.replace(r"_z\d+(_c\d+)?$", "", regex=True)
    return d


def so_2d(ds, run, g="4"):
    d = bang_2d(ds, run)
    d = d[chon(d.R, g)]
    m = lambda c: 100 * d[c].mean()  # noqa: E731
    return {"n": len(d), "n_nod": d.nod.nunique(), "n_bn": d.patient_id.nunique(), "dice": m("dice"), "dice_std": 100 * d.dice.std(ddof=1), "iou": m("iou"),
            "sensitivity": m("sensitivity"), "pred_gt_ratio": d.pred_area.sum() / d.gt_area.sum()}


def bn_2d(ds, run, g="4"):
    """Dice trung bình lát → nốt → bệnh nhân, đúng quy ước của Chương 2."""
    d = bang_2d(ds, run)
    return d[chon(d.R, g)].groupby(["patient_id", "nod"]).dice.mean().groupby(level=0).mean()


# ---------- phát hiện ----------
@lru_cache(None)
def doc_gia_det(ds):
    """Số bác sĩ của từng nốt đích trên tập kiểm thử. LUNA16 không ghi số bác sĩ nên tra sang nốt LIDC gần nhất trong cùng ca (tâm phải nằm trong nốt)."""
    t = pd.read_csv(ROOT / f"data/detect_3d/{ds}/targets.csv", dtype={"scan_id": str})
    t = t[t.split == "test"].reset_index(drop=True)
    if ds == "lidc":
        return t.assign(R=t.n_readers)
    li = pd.concat([pd.read_csv(ROOT / f"data/detect_3d/lidc/{f}.csv", dtype={"scan_id": str})[["scan_id", *W, "n_readers"]] for f in ("targets", "ignored")])
    li = {s: (g[W].to_numpy(float), g.n_readers.to_numpy()) for s, g in li.groupby("scan_id")}
    R = []
    for s, x, y, z, r in t[["scan_id", *W, "r_mm"]].itertuples(index=False):
        p, n = li[s]
        d = np.sqrt(((p - np.array([x, y, z])) ** 2).sum(1))
        assert d.min() <= max(r, 3.0), (s, d.min())
        R.append(n[d.argmin()])
    return t.assign(R=R)


@lru_cache(None)
def su_that(ds, split, g):
    """Nốt đích của nhóm g; mọi nốt có ít bác sĩ hơn chuyển sang danh sách bỏ qua (không tính TP, không phạt FP)."""
    truth = load_truth(ROOT / "data/detect_3d", ROOT / "data/splits", ds, split)
    if g == "all":
        return truth
    assert split == "test"
    t = doc_gia_det(ds)
    keep = dict(tuple(t.assign(k=chon(t.R, g)).groupby("scan_id")))
    out = {}
    for s, v in truth.items():
        k = keep[s].k.to_numpy(bool) if s in keep else np.zeros(0, bool)
        assert len(k) == len(v["gts"]) and (not len(k) or np.array_equal(keep[s][["z", "y", "x", "r_mm"]].to_numpy(float), v["gts"]))
        out[s] = {**v, "gts": v["gts"][k], "ignored": np.vstack([v["ignored"], v["gts"][~k]])}
    return out


def nap_det(ds, split, g):
    truth = su_that(ds, split, g)
    if ds == "lidc":
        return {"D0": load_run(ROOT / "experiments/detect/lidc/scpm_baseline_s42", f"eval_det_lidc_{split}_best", truth)[0]}
    runs = {n: load_run(ROOT / "experiments/detect/luna16" / r, f"eval_det_luna16_{split}_best", truth)[0] for n, r, _ in DETECTORS}
    if split == "test":
        runs["D4 (bước 24)"] = load_run(ROOT / "experiments/detect/luna16/scpm_official_s42", S24, truth)[0]
    return runs


@lru_cache(None)
def khoi_det(ds, split, g, n_boot=B):
    """Khối cùng cấu trúc với `ablation_scpm.json` (runs / bootstrap / wilcoxon)."""
    runs = nap_det(ds, split, g)
    truth = su_that(ds, split, g)
    b = {"n_scans": len(truth), "n_nodules": sum(len(t["gts"]) for t in truth.values()), "runs": {n: {"rules": {}} for n in runs}, "bootstrap": {}, "wilcoxon": {}}
    for rule, kw in RULES.items():
        for n, ps in runs.items():
            b["runs"][n]["rules"][rule] = {k: v for k, v in froc.summarize(ps, n_boot=0, **kw).items() if k[0] != "_"}
        pp = {n: per_patient_scores(ps, **kw) for n, ps in runs.items()}
        cmp = compare_cpm(pp, "D0", n_boot, SEED)
        main = [n for n in cmp if n != "D0"]
        for n, p in zip(main, holm([cmp[n]["p_boot"] for n in main])):
            cmp[n]["p_boot_holm"] = p
        b["bootstrap"][rule] = cmp
        b["wilcoxon"][rule] = paired_family({n: patient_cpm(p) for n, p in pp.items()}, [(n, "D0") for n in main], n_boot, SEED)
    return b


# ---------- A0 và quy tắc dừng: click 3D ----------
@lru_cache(None)
def _click():
    return pd.read_csv(ROOT / "reports/rgsn/baseline_internal_click_eval.csv", dtype={"nodule_id": str})


def khoi_click(tap, g="4"):
    """Dice 3D và chỉ số phụ theo bệnh nhân của A0, A0+stop (click), A0+stop (bán kính). tap: luna16_val, luna16_test, lidc_test, lidc_test_unseen."""
    d = _click()
    ds, split = tap.split("_")[:2]
    d = d[(d.dataset == ds) & (d.split == split)]
    if tap.endswith("unseen"):
        seen = {p.rsplit("_", 3)[0] for k in ("train", "val") for p in doc_json("data/splits/luna16.json")[k]}
        d = d[~d.patient_id.isin(seen)]
    d = d[chon(d.num_raters, g)]
    out = {}
    for name, q in (("A0", d[d.variant == "A0"]), ("A0+stop (click)", d[(d.variant != "A0") & (d["mode"] == "click") & (d.delta == 0.5)]),
                    ("A0+stop (bán kính)", d[(d.variant != "A0") & (d["mode"] == "radius") & (d.delta == 0.5)])):
        n = q.groupby(["patient_id", "nodule_id"])[["dice_3d", "abs_rel_volume_err", "fp_slices"]].mean()
        out[name] = {"nod": n, "bn": n.groupby(level=0).mean()}
    return out


# ---------- RGSN trên các lát có nốt ----------
@lru_cache(None)
def _idx25(ds):
    return pd.read_csv(ROOT / f"data/interim_25d/{ds}/index.csv", dtype={"nodule_id": str}).drop_duplicates("nodule_id").set_index("nodule_id")


@lru_cache(None)
def bang_25(ds, run, split, mode):
    d = pd.read_csv(ROOT / f"experiments/rgsn/{ds}/{run}/eval_{split}_{mode}_best/per_patch_metrics.csv", dtype={"nodule_id": str})
    n = d.groupby(["patient_id", "nodule_id"])[["tp_native", "fp_native", "fn_native"]].sum()
    n["dice"] = 2 * n.tp_native / (2 * n.tp_native + n.fp_native + n.fn_native)
    ix = _idx25(ds).loc[n.index.get_level_values("nodule_id")]
    return n.assign(R=ix.num_raters.values, d=2 * ix.r_gt_mm.values, n_lat=d.groupby(["patient_id", "nodule_id"]).size())


DAI = [("0-6", 0, 6), ("6-10", 6, 10), ("10-20", 10, 20), ("20-inf", 20, np.inf)]


def so_25(ds, run, split, mode, g="4"):
    n = bang_25(ds, run, split, mode)
    n = n[chon(n.R, g)]
    s = n[["tp_native", "fp_native", "fn_native"]].sum()
    return {"dice_nodule_mean": 100 * n.dice.mean(), "n_nodules": len(n), "n_lat": int(n.n_lat.sum()), "dice_patient_mean": 100 * n.dice.groupby(level=0).mean().mean(), "n_patients": n.index.get_level_values(0).nunique(),
            "dice_global": 100 * 2 * s.tp_native / (2 * s.tp_native + s.fp_native + s.fn_native), "pred_gt_ratio": (s.tp_native + s.fp_native) / (s.tp_native + s.fn_native),
            "per_diameter_mm": {k: {"n_nodules": int(((n.d >= lo) & (n.d < hi)).sum()), "dice_nodule_mean": 100 * n.dice[(n.d >= lo) & (n.d < hi)].mean()} for k, lo, hi in DAI}}


def bn_25(ds, run, split, mode, g="4", nod=False):
    n = bang_25(ds, run, split, mode)
    n = n.dice[chon(n.R, g)]
    return n.droplevel(0).sort_index() if nod else n.groupby(level=0).mean()


# ---------- ghép nối hai giai đoạn nội bộ ----------
HT = {"luna16": {"S1": ("D0", "v1"), "S4": ("D3", "v1"), "S5": ("D3", "rgsn")}, "lidc": {"S1-LIDC": ("D0", "v1"), "S5-LIDC": ("D0", "rgsn")}}
CAP = {"luna16": [("S5", "S1"), ("S5", "S4"), ("S4", "S1")], "lidc": [("S5-LIDC", "S1-LIDC")]}


@lru_cache(None)
def _ghep(ds):
    return pd.read_csv(ROOT / f"experiments/rgsn/internal_e2e/{ds}/ghep.csv", dtype={"nodule_id": str})


def ghep(ds, ht, k, g="4"):
    """Bảng nốt: dice (bỏ sót = 0), miss. Gợi ý trúng có hạng > K coi như bỏ sót."""
    det, seg = HT[ds][ht]
    d = _ghep(ds)
    d = d[(d.det == det) & (d.seg == seg) & chon(d.num_raters, g)].set_index(["patient_id", "nodule_id"]).sort_index()
    ok = d["rank"].le(k)
    return pd.DataFrame({"dice": d.dice_3d.where(ok, 0.0), "miss": 1.0 - ok, "hit_dice": d.dice_3d.where(ok), "d": d.d_mm})


def click_rgsn(ds, g="4"):
    d = _ghep(ds)
    d = d[(d.det == "click") & (d.seg == "rgsn") & chon(d.num_raters, g)]
    return d.set_index(["patient_id", "nodule_id"]).dice_3d.sort_index()
