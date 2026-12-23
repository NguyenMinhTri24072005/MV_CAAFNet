"""Sinh số liệu, bảng và hình ngoại viện (Mục 5.5 LNDb, Mục 5.6 NSCLC-Radiogenomics, Phụ lục B) từ `reports/clinical/`. Không con số nào gõ tay.

Giao thức SPECS §20.7c: thước đo chính trên LNDb là nốt 3/3 bác sĩ (`agr_level == 3`); nhóm ít bác sĩ hơn, nhóm từ hai bác sĩ và toàn tập nằm ở Phụ lục B.
Tầng 1 trên LNDb chỉ dùng số tính được chính xác: FROC/CPM ở mức ca chụp, và tỷ lệ trúng của nốt 3/3 lấy từ `tier3_runs.csv`.

Script tự gộp lần lặp → nốt → bệnh nhân từ CSV, rồi đối chiếu với `clinical_eval.json` ở các nhóm JSON có sẵn (lệch quá 1e-12 thì dừng).

    .venv/Scripts/python.exe -X utf8 docs/THESIS/REPORTS/latex/scripts/sinh_muc_5_5.py
"""
import hashlib
import json
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from dung_chung import GEN, ROOT, Ghi, SoLieu, best, bold, ci, group, num, pval  # noqa: E402

sys.path.insert(0, str(ROOT))
from src.rgsn.clinical_stats import compare_cpm, mean_block, paired_family, patient_cpm  # noqa: E402

SRC, MASKS = ROOT / "reports/clinical", GEN / "mat_na_5_6"
RAW = (SRC / "clinical_eval.json").read_bytes()
assert hashlib.sha256(RAW).hexdigest() == "0f28f5295a6a2c6c9db0211be43d5763bc94f360c48f8dc8c1f99c75a875cebb"
R = json.loads(RAW)
G, S, B, SEED = Ghi("sinh_muc_5_5.py"), SoLieu(), 10000, 2024
CA, TG, C1, T2, T3 = (pd.read_csv(SRC / f"{f}.csv") for f in ("cases", "targets", "tier1_candidates", "tier2_runs", "tier3_runs"))
AGR = TG.set_index(["dataset", "target_id"]).agr_level
for T in (T2, T3):
    T["agr"] = AGR.reindex(pd.MultiIndex.from_frame(T[["dataset", "target_id"]])).to_numpy()
SHORT = {"bcbic_caaf": "CAAF (BCBIC)", "bcbic_pa": "PA (BCBIC)", "v1": "CAAF v1.0.0", "a3_luna16": "RGSN (LUNA16)", "a3_lidc": "RGSN (LIDC)"}
NGAN = {"bcbic_caaf": "CAAF-B", "bcbic_pa": "PA-B", "v1": "v1", "a3_luna16": "RGSN-L16", "a3_lidc": "RGSN-LIDC"}      # tên ngắn cho bảng nhiều cột
SEG, SYS = list(SHORT), R["design"]["systems"]
P2, P3 = ([tuple(p) for p in R["design"][k]] for k in ("tier2_pairs", "tier3_pairs"))
DET = ["D0", "D1", "D2", "D3", "D4"]
PROTO = {"top1": "auto_top1", "top3": "assisted_top3", "top5": "assisted_top5", "top10": "assisted_top10"}
PLAB = {"top1": "Auto Top-1", "top3": "Assisted Top-3", "top5": "Assisted Top-5", "top10": "Assisted Top-10"}
# khóa nhóm → (tập, các mức đồng thuận, nhãn, khóa tương ứng trong JSON)
NH = {"lndb3": ("lndb", (3,), "3/3 bác sĩ", None), "lndb2": ("lndb", (2,), "2 bác sĩ", None), "lndb1": ("lndb", (1,), "Ca một bác sĩ đọc", None), "ge2": ("lndb", (2, 3), "Từ 2 bác sĩ", "lndb_multi"),
      "lndb": ("lndb", (1, 2, 3), "Toàn tập", "lndb"), "nsclc": ("nsclc", (1,), "", "nsclc")}
LN5 = ("lndb1", "lndb2", "lndb3", "ge2", "lndb")


def loc(T, g):
    ds, a, *_ = NH[g]
    return T[(T.dataset == ds) & T.agr.isin(a)]


# ============================ gộp số ============================
M2 = ["dice_3d", "abs_rel_volume_err", "abs_diam_2d_err_mm", "failure", "fp_slices"]
K2, K3, TEST2, TEST3 = {}, {}, {}, {}
for g, (_, _, _, js) in NH.items():
    for j in (0, 3, 6):
        q = loc(T2, g)
        n = q[q.jitter_px == j].groupby(["segmentor", "patient_id", "target_id"])[M2].mean()
        bn = n.groupby(level=[0, 1]).mean()
        for s in SEG:
            K2[g, j, s] = {"nod": n.loc[s], "bn": bn.loc[s]}
            if js:
                ref = R["tier2"][js]["jitter"][str(j)]["segmentors"][s]
                assert all(abs(bn.loc[s][m].mean() - ref[m]["mean"]) < 1e-12 for m in M2), (g, j, s)
        TEST2[g, j] = paired_family({s: bn.loc[s].dice_3d for s in SEG}, P2, B, SEED)
        if js:
            assert all(abs(x["wilcoxon_p_holm"] - y["wilcoxon_p_holm"]) < 1e-12 for x, y in zip(TEST2[g, j], R["tier2"][js]["jitter"][str(j)]["tests"]))
    for p, pn in PROTO.items():
        q = loc(T3, g)
        q = q[q.protocol == pn].set_index(["system", "patient_id", "target_id"])[["dice_3d", "miss", "abs_rel_volume_err"]].sort_index()
        if q.empty:                                          # NSCLC-Radiogenomics không chạy Top-10
            continue
        q["hit"] = q.dice_3d.where(q.miss == 0)
        bn = q.groupby(level=[0, 1]).mean()
        for s in SYS:
            K3[g, p, s] = {"nod": q.loc[s], "bn": bn.loc[s]}
            if js:
                ref = R["tier3"][js]["protocols"][pn]["systems"][s]
                assert abs(bn.loc[s].dice_3d.mean() - ref["dice_3d"]["mean"]) < 1e-12 and abs(bn.loc[s].miss.mean() - ref["miss"]["mean"]) < 1e-12 and abs(bn.loc[s].hit.mean() - ref["dice_hit"]["mean"]) < 1e-12
        TEST3[g, p] = paired_family({s: bn.loc[s].dice_3d for s in SYS}, P3, B, SEED)
        if js:
            assert all(abs(x["wilcoxon_p_holm"] - y["wilcoxon_p_holm"]) < 1e-12 for x, y in zip(TEST3[g, p], R["tier3"][js]["protocols"][pn]["tests"]))
print("đối chiếu Tầng 2, 3 với clinical_eval.json: khớp < 1e-12")


def ngoac(v):
    return mean_block(v, B, SEED)["ci95"]


for g in NH:
    v = K2[g, 0, "v1"]
    S.int(f"nh.{g}.not", len(v["nod"]), "targets.csv")
    S.int(f"nh.{g}.bn", len(v["bn"]))
    S.num(f"nh.{g}.dtv", TG[(TG.dataset == NH[g][0]) & TG.agr_level.isin(NH[g][1])].d_mm.median(), 1)
for (g, j, s), v in K2.items():
    K = f"t2.{g}.{j}.{s}"
    S.num(K + ".dice", v["bn"].dice_3d.mean(), 2, 100, src="tier2_runs.csv")
    S.put(K + ".ci", ci(ngoac(v["bn"].dice_3d), 2, 100), ci(ngoac(v["bn"].dice_3d), 2, 100, en=True))
    S.num(K + ".not", v["nod"].dice_3d.mean(), 2, 100)
    S.num(K + ".dv", v["bn"].abs_rel_volume_err.mean(), 1, 100)
    S.num(K + ".dvtv", v["bn"].abs_rel_volume_err.median(), 1, 100)
    S.num(K + ".loi", v["bn"].failure.mean(), 1, 100)
for (g, j), ts in TEST2.items():
    for t in ts:
        S.test(f"t2.{g}.{j}.{t['a']}-{t['b']}", t)
for (g, p, s), v in K3.items():
    K = f"t3.{g}.{p}.{s}"
    S.num(K + ".dice", v["bn"].dice_3d.mean(), 2, 100, src="tier3_runs.csv")
    S.put(K + ".ci", ci(ngoac(v["bn"].dice_3d), 2, 100), ci(ngoac(v["bn"].dice_3d), 2, 100, en=True))
    S.num(K + ".not", v["nod"].dice_3d.mean(), 2, 100)
    S.num(K + ".sot", v["bn"].miss.mean(), 1, 100)
    S.num(K + ".sotn", v["nod"].miss.mean(), 1, 100)
    S.num(K + ".trung", v["bn"].hit.mean(), 2, 100)
for (g, p), ts in TEST3.items():
    for t in ts:
        S.test(f"t3.{g}.{p}.{t['a']}-{t['b']}", t)

# ============================ Tầng 1 ============================
NT = TG.groupby(["dataset", "case_id"]).size()


def diem(ds, det, cases):
    """Điểm TP / FP theo ca; số nốt sót = số nốt đích trừ số TP. Mỗi bệnh nhân có một ca."""
    q = C1[(C1.dataset == ds) & (C1.detector == det)]
    tp, fp = (q[q.status_project == k].groupby("case_id").score.apply(list) for k in ("TP", "FP"))
    out = {}
    for c in cases:
        a, n = tp.get(c, []), int(NT.get((ds, c), 0))
        assert len(a) <= n
        out[c] = {"gt_scores": a + [None] * (n - len(a)), "fp_scores": fp.get(c, []), "n_scans": 1}
    return out


L = CA[CA.dataset == "lndb"]
for key, js in (("ge2", "lndb_multi"), ("lndb", "lndb"), ("nsclc", "nsclc")):
    b = R["tier1"][js]
    for k in ("n_scans", "n_targets", "n_scans_with_targets"):
        S.int(f"t1.{key}.{k}", b[k], "clinical_eval.json")
    pr, lu = b["rules"]["project"], b["rules"]["luna16"]
    cs = sorted((L if key == "lndb" else L[L.n_readers >= 2] if key == "ge2" else CA[CA.dataset == "nsclc"]).case_id)
    for d in DET:
        v = pr["detectors"][d]
        tl = diem("nsclc" if key == "nsclc" else "lndb", d, cs)
        assert abs(compare_cpm({"D0": tl}, "D0", 0)["D0"]["cpm"] - v["cpm"]) < 1e-12, (key, d)      # tái lập từ CSV
        K = f"t1.{key}.{d}"
        S.num(K + ".cpm", v["cpm"], 2, 100, src="clinical_eval.json")
        S.put(K + ".cpm.ci", ci(v["bootstrap"]["ci95"], 2, 100), ci(v["bootstrap"]["ci95"], 2, 100, en=True))
        for r in (1, 3, 5, 10):
            S.num(K + f".r{r}", v[f"recall@{r}"], 1, 100)
        S.num(K + ".max", v["max_sensitivity"], 1, 100)
        if d != "D0":
            S.num(K + ".dcpm", v["bootstrap"]["delta"], 2, 100, True)
            S.num(K + ".dcpm.do", abs(v["bootstrap"]["delta"]), 2, 100)
            S.put(K + ".dcpm.ci", ci(v["bootstrap"]["delta_ci95"], 2, 100, True), ci(v["bootstrap"]["delta_ci95"], 2, 100, True, True))
    for t in pr["tests"]:
        S.test(f"t1.{key}.{t['a']}-D0", t)


def dong_t1(js):
    b = R["tier1"][js]
    V = [b["rules"]["project"]["detectors"][d] for d in DET]
    lu = [b["rules"]["luna16"]["detectors"][d]["cpm"] for d in DET]
    p = {t["a"]: pval(t["wilcoxon_p_holm"], rel=False) for t in b["rules"]["project"]["tests"]}
    cols = [[num(v["cpm"], 2, 100) for v in V], [ci(v["bootstrap"]["ci95"], 1, 100) for v in V], [num(x, 2, 100) for x in lu]]
    marks = [best([100 * v["cpm"] for v in V]), [False] * 5, best([100 * x for x in lu])]
    for r in (1, 3, 5, 10):
        cols.append([num(v[f"recall@{r}"], 1, 100) for v in V])
        marks.append(best([100 * v[f"recall@{r}"] for v in V], nd=1))
    for m in ("center_error_mm", "radius_error_mm"):
        cols.append([num(v[m]["mean"]) for v in V])
        marks.append(best([v[m]["mean"] for v in V], False))
    cols.append([p.get(d, "--") for d in DET])
    marks.append([False] * 5)
    return [" & ".join([d] + bold([c[i] for c in cols], [m[i] for m in marks])) + r"\\" for i, d in enumerate(DET)]


HT1 = (r"& \multicolumn{2}{c}{\textbf{CPM (\%)}} & \textbf{CPM} & \multicolumn{4}{c}{\textbf{Recall@$K$ (\%)}} & \multicolumn{2}{c}{\textbf{Sai số (mm)}} & \textbf{$p$}\\"
       "\n" r"\cmidrule(lr){2-3}\cmidrule(lr){5-8}\cmidrule(lr){9-10}" "\n" r"\textbf{Mã} & TB & KTC 95\% & LUNA16 & 1 & 3 & 5 & 10 & tâm & b.kính & \textbf{Holm}\\")
GT1 = (r"CPM tính theo luật trúng của đề tài; cột ``CPM LUNA16'' dùng luật gốc $d\le r_{\text{gt}}$. Sai số tính trên các nốt trúng. "
       r"$p$~Holm: so CPM theo bệnh nhân với D0. Chữ đậm: giá trị tốt nhất trong nhóm.")
m_, a_ = R["tier1"]["lndb_multi"], R["tier1"]["lndb"]
rows = group(f"Ca có từ hai bác sĩ đọc: {m_['n_scans']} ca, {m_['n_targets']} nốt đồng thuận", 11, True) + dong_t1("lndb_multi")
rows += group(f"Toàn tập: {a_['n_scans']} ca, {a_['n_targets']} nốt đích", 11) + dong_t1("lndb")
G.table("tab_5_8_tang_1", "Tầng 1 trên LNDb: kết quả ở mức ca chụp của năm bộ phát hiện", "tab:tang-1", "lcccccccccc", HT1, rows, GT1, size=r"\scriptsize", sep="1.5pt")

# ca có đủ ba bác sĩ đọc: tính từ CSV
C3 = sorted(L[L.n_readers == 3].case_id)
pp = {d: diem("lndb", d, C3) for d in DET}
CB = compare_cpm(pp, "D0", B, SEED)
WB = {t["a"]: t for t in paired_family({d: patient_cpm(v) for d, v in pp.items()}, [(d, "D0") for d in DET[1:]], B, SEED)}
S.int("t1.r3.n_scans", len(C3), "cases.csv, n_readers == 3")
S.int("t1.r3.n_targets", sum(len(v["gt_scores"]) for v in pp["D0"].values()))
for d in DET:
    S.num(f"t1.r3.{d}.cpm", CB[d]["cpm"], 2, 100, src="tier1_candidates.csv")
    S.num(f"t1.r3.{d}.max", np.mean([x is not None for v in pp[d].values() for x in v["gt_scores"]]), 1, 100)
    if d != "D0":
        S.test(f"t1.r3.{d}-D0", WB[d])
rows = []
for js in ("lndb", "lndb_multi", None):
    if js:
        b = R["tier1"][js]
        V = {d: b["rules"]["project"]["detectors"][d]["bootstrap"] | {"cpm": b["rules"]["project"]["detectors"][d]["cpm"], "max": b["rules"]["project"]["detectors"][d]["max_sensitivity"]} for d in DET}
        W, n, nn, ten = {t["a"]: t for t in b["rules"]["project"]["tests"]}, b["n_scans"], b["n_targets"], "Toàn tập" if js == "lndb" else "Ca có từ hai bác sĩ đọc"
    else:
        V = {d: CB[d] | {"max": np.mean([x is not None for v in pp[d].values() for x in v["gt_scores"]])} for d in DET}
        W, n, nn, ten = WB, len(C3), sum(len(v["gt_scores"]) for v in pp["D0"].values()), "Ca có đủ ba bác sĩ đọc"
    rows += group(f"{ten}: {n} ca, {nn} nốt", 7, not rows)
    rows += [" & ".join([d, num(V[d]["cpm"], 2, 100), ci(V[d]["ci95"], 2, 100), num(V[d]["max"], 1, 100), num(V[d]["delta"], 2, 100, True) if d != "D0" else "--", ci(V[d]["delta_ci95"], 2, 100, True) if d != "D0" else "--",
                         pval(W[d]["wilcoxon_p_holm"], rel=False) if d != "D0" else "--"]) + r"\\" for d in DET]
G.table("tab_b_4a_tang_1_nhom", "Tầng 1 trên LNDb theo số bác sĩ đọc ca chụp", "tab:b-tang-1", "lcccccc", r"\textbf{Mã} & CPM (\%) & KTC 95\% & Độ nhạy tối đa & $\Delta$ so với D0 & KTC 95\% & $p$ Holm\\", rows,
        r"Độ nhạy tối đa (\%): tỷ lệ nốt có ít nhất một ứng viên trúng trong 100 ứng viên đầu có điểm từ 0,05. $\Delta$ tính bằng điểm phần trăm.", size=r"\scriptsize", sep="3pt")

HR = {"D0": "S1", "D3": "S5", "D4": "S7"}
assert all(K3["lndb3", p, "S5"]["nod"].miss.equals(K3["lndb3", p, s]["nod"].miss) for p in PROTO for s in ("S2", "S3", "S4", "S6"))      # cùng bộ phát hiện D3
rows, TR = [], {}
for d, s in HR.items():
    TR[d] = [1 - K3["lndb3", p, s]["nod"].miss for p in PROTO]
al = {i: max(TR[d][i].mean() for d in HR) for i in range(4)}
for d in HR:
    rows.append(f"{d} & " + " & ".join(bold([f"{int(v.sum())}/{len(v)} ({num(v.mean(), 1, 100)})" for v in TR[d]], [v.mean() == al[i] for i, v in enumerate(TR[d])])) + r"\\")
    for p, v in zip(PROTO, TR[d]):
        S.num(f"tr.{d}.{p}", v.mean(), 1, 100, src="tier3_runs.csv, nốt 3/3")
        S.int(f"tr.{d}.{p}.n", int(v.sum()))
G.table("tab_5_8b_ti_le_trung", "Số nốt 3/3 được bắt trúng trong các gợi ý đầu trên LNDb", "tab:ti-le-trung", "lcccc", r"\textbf{Mã} & Top-1 & Top-3 & Top-5 & Top-10\\", rows,
        r"Số nốt trúng trên tổng số nốt 3/3, trong ngoặc là tỷ lệ (\%). Gợi ý phải vượt ngưỡng hiển thị của giao diện. Chữ đậm: giá trị cao nhất.", sep="6pt")

# ============================ Tầng 2 ============================
HT2 = (r"& \multicolumn{5}{c}{\textbf{Dice 3D (\%) theo độ lệch điểm bấm}} & $|\Delta\mathcal{V}|$ & $|\Delta d|$ & \textbf{Lát} & \textbf{Thất} & \textbf{$p$}\\" "\n" r"\cmidrule(lr){2-6}" "\n"
       r"\textbf{Bộ phân đoạn} & 0 px & KTC 95\% & 0 px, nốt & 3 px & 6 px & (\%) & (mm) & \textbf{thừa} & \textbf{bại} & \textbf{Holm}\\")
GT2 = (r"Trung bình theo bệnh nhân, riêng cột ``0 px, nốt'' tính theo nốt. $|\Delta\mathcal{V}|$: sai số thể tích tuyệt đối tương đối; $|\Delta d|$: sai số đường kính 2D tuyệt đối; hai cột này bỏ qua nốt thất bại. "
       r"Thất bại (\%): mặt nạ rỗng. Năm cột cuối tính ở độ lệch 0~px; $p$~Holm: so Dice 3D với RGSN (LUNA16). Chữ đậm: giá trị tốt nhất.")


def dong_t2(g):
    bn = {j: [K2[g, j, s]["bn"] for s in SEG] for j in (0, 3, 6)}
    p = {(t["b"] if t["a"] == "a3_luna16" else t["a"]): pval(t["wilcoxon_p_holm"], rel=False) for t in TEST2[g, 0] if "a3_luna16" in (t["a"], t["b"])}
    f = lambda vs, nd=2, k=100, hi=True, on=True: ([num(v, nd, k) for v in vs], best([k * v for v in vs], hi, nd) if on else [False] * 5)  # noqa: E731
    C = [f([x.dice_3d.mean() for x in bn[0]]), ([ci(ngoac(x.dice_3d), 1, 100) for x in bn[0]], [False] * 5), f([K2[g, 0, s]["nod"].dice_3d.mean() for s in SEG]),
         f([x.dice_3d.mean() for x in bn[3]]), f([x.dice_3d.mean() for x in bn[6]]), f([x.abs_rel_volume_err.mean() for x in bn[0]], 1, 100, False), f([x.abs_diam_2d_err_mm.mean() for x in bn[0]], 2, 1, False),
         f([x.fp_slices.mean() for x in bn[0]], 2, 1, on=False), f([x.failure.mean() for x in bn[0]], 1, 100, on=False), ([p.get(s, "--") for s in SEG], [False] * 5)]
    return [" & ".join([SHORT[s]] + bold([c[0][i] for c in C], [c[1][i] for c in C])) + r"\\" for i, s in enumerate(SEG)]


G.table("tab_5_9_tang_2", rf"Tầng 2 trên LNDb, nốt 3/3 ({len(K2['lndb3', 0, 'v1']['nod'])} nốt, {len(K2['lndb3', 0, 'v1']['bn'])} bệnh nhân): năm bộ phân đoạn với điểm bấm tại tâm nốt, không có bán kính", "tab:tang-2",
        "lcccccccccc", HT2, dong_t2("lndb3"), GT2, size=r"\scriptsize", sep="1.5pt")

# ============================ Tầng 3 ============================
def dong_t3(g, ps):
    rows = []
    for s in SYS:
        c = []
        for p in ps:
            for i, (lay, nd, hi) in enumerate(((lambda v: v["bn"].miss.mean(), 1, False), (lambda v: v["bn"].dice_3d.mean(), 2, True), (lambda v: v["nod"].dice_3d.mean(), 2, True))):
                if g == "nsclc" and i == 2:
                    continue
                al = [round(100 * lay(K3[g, p, x]), nd) for x in SYS]
                v = 100 * lay(K3[g, p, s])
                c += bold([num(v, nd)], [round(v, nd) == (max if hi else min)(al)])
        rows.append(f"{s} & {SYS[s][0]} + {(SHORT if g == 'nsclc' else NGAN)[SYS[s][1]]} & " + " & ".join(c) + r"\\")
    return rows


def dau_t3(ps, w):
    n = len(ps)
    return ("&" + "".join(rf" & \multicolumn{{{w}}}{{c}}{{\textbf{{{PLAB[p]}}}}}" for p in ps) + r"\\" "\n" + "".join(rf"\cmidrule(lr){{{3 + w * i}-{2 + w * (i + 1)}}}" for i in range(n)) + "\n"
            r"\textbf{Mã} & \textbf{Hệ thống}" + (" & sót & BN & nốt" if w == 3 else " & sót & Dice") * n + r"\\")


G.table("tab_5_10_tang_3", rf"Tầng 3 trên LNDb, nốt 3/3: tỷ lệ bỏ sót và Dice 3D của bảy hệ thống ghép nối (\%)", "tab:tang-3", "ll" + "c" * 12, dau_t3(PROTO, 3), dong_t3("lndb3", PROTO),
        r"v1: CAAF v1.0.0; hậu tố L16 và LIDC chỉ tập huấn luyện của RGSN; CAAF-B và PA-B là hai mô hình huấn luyện theo giao thức cắt dịch tâm (BCBIC). Nốt bị bỏ sót có Dice bằng 0. BN: Dice 3D trung bình theo bệnh nhân; nốt: trung bình theo nốt; tỷ lệ bỏ sót tính theo bệnh nhân. Chữ đậm: giá trị tốt nhất.", size=r"\scriptsize", sep="1pt")

PAIRS = [("S5", "S1"), ("S5", "S4"), ("S5", "S2"), ("S5", "S3"), ("S5", "S7"), ("S4", "S1")]
lay = lambda ts, a, b: next(t for t in ts if (t["a"], t["b"]) == (a, b))  # noqa: E731
rows = []
for a, b in PAIRS:
    c = []
    for g in ("lndb3", "ge2", "lndb"):
        t = lay(TEST3[g, "top5"], a, b)
        c += bold([num(t["mean_diff"], 2, 1, True)], [t["wilcoxon_p_holm"] < 0.05]) + [ci(t["diff_ci95"], 1, 1, True), pval(t["wilcoxon_p_holm"], rel=False)]
    rows.append(f"{a}--{b} & " + " & ".join(c) + r"\\")
G.table("tab_5_11_kiem_dinh_tang_3", r"Tầng 3 trên LNDb, Assisted Top-5: chênh lệch Dice 3D ở ba nhóm nốt", "tab:kiem-dinh-tang-3", "lccccccccc",
        "".join(rf" & \multicolumn{{3}}{{c}}{{\textbf{{{t}}} ({len(K3[g, 'top5', 'S5']['bn'])} BN)}}" for g, t in (("lndb3", "Nốt 3/3"), ("ge2", "Từ 2 bác sĩ"), ("lndb", "Toàn tập"))) + r"\\" "\n"
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}" "\n" r"\textbf{Phép so}" + r" & $\Delta$ & KTC 95\% & $p$ Holm" * 3 + r"\\", rows,
        r"$\Delta$ tính theo bệnh nhân, đơn vị điểm phần trăm, dương là hệ thống viết trước tốt hơn; chữ đậm khi $p$~Holm $<0{,}05$. Kiểm định Wilcoxon, hiệu chỉnh Holm trên tám phép so khai báo trước trong từng nhóm nốt. "
        r"S5 và S1 khác nhau ở cả hai giai đoạn; S5 và S7, S4 và S1 chỉ khác bộ phát hiện; các cặp còn lại chỉ khác phần phân đoạn. Các giao thức khác nằm ở Bảng~\ref{tab:b-kiem-dinh}.", size=r"\scriptsize", sep="1.5pt")

# ============================ Mục 5.6: NSCLC-Radiogenomics ============================
G.table("tab_5_12_nsclc_tang_1", "Tầng 1 trên NSCLC-Radiogenomics", "tab:nsclc-tang-1", "lcccccccccc", HT1, dong_t1("nsclc"), GT1, size=r"\scriptsize", sep="1.5pt")
G.table("tab_5_13_nsclc_tang_2", "Tầng 2 trên NSCLC-Radiogenomics: điểm bấm tại tâm khối u, không có bán kính", "tab:nsclc-tang-2", "lcccccccccc", HT2, dong_t2("nsclc"),
        r"Ký hiệu như Bảng~\ref{tab:tang-2}. Mỗi bệnh nhân có một khối u, nên trung bình theo nốt và theo bệnh nhân trùng nhau.", size=r"\scriptsize", sep="1.5pt")
G.table("tab_5_14_nsclc_tang_3", r"Tầng 3 trên NSCLC-Radiogenomics: tỷ lệ bỏ sót và Dice 3D (\%)", "tab:nsclc-tang-3", "llcccccc", dau_t3(["top1", "top3", "top5"], 2), dong_t3("nsclc", ["top1", "top3", "top5"]),
        r"Khối u bị bỏ sót có Dice bằng 0. Chữ đậm: giá trị tốt nhất.", size=r"\scriptsize", sep="3pt")

# ============================ Phụ lục B ============================
rows = []
for tang, muc in (("Tầng 2, điểm bấm lệch 0 px", [(("t2", 0, s), SHORT[s]) for s in SEG]), ("Tầng 3, Assisted Top-5", [(("t3", "top5", s), f"{s}: {SYS[s][0]} + {SHORT[SYS[s][1]]}") for s in SYS])):
    rows += group(tang, 6, not rows)
    for (t, k, s), la in muc:
        rows.append(la + " & " + " & ".join(num((K2 if t == "t2" else K3)[g, k, s]["bn"].dice_3d.mean(), 2, 100) for g in LN5) + r"\\")
    if tang[5] == "3":
        rows.append(r"Tỷ lệ bỏ sót khi dùng D3 & " + " & ".join(num(K3[g, "top5", "S5"]["bn"].miss.mean(), 1, 100) for g in LN5) + r"\\")
G.table("tab_b_4_ngoai_vien_phan_tang", r"LNDb theo mức đồng thuận: Dice 3D trung bình theo bệnh nhân (\%)", "tab:b-phan-tang", "lccccc",
        "& " + " & ".join(rf"\textbf{{{NH[g][2]}}}" for g in LN5) + r"\\" "\n" + r"\quad Số nốt / số bệnh nhân & " + " & ".join(f"{len(K2[g, 0, 'v1']['nod'])} / {len(K2[g, 0, 'v1']['bn'])}" for g in LN5) + r"\\" "\n"
        + r"\quad Đường kính trung vị (mm) & " + " & ".join(num(TG[(TG.dataset == "lndb") & TG.agr_level.isin(NH[g][1])].d_mm.median(), 1) for g in LN5) + r"\\", rows,
        r"Cột ``Ca một bác sĩ đọc'' gồm nốt ở các ca chỉ có một người đọc, nên không có thông tin đồng thuận, khác với nốt bị người khác bác bỏ.", size=r"\scriptsize", sep="3pt")

rows, DB = [], [("dưới 6 mm", 0, 6), ("6 đến dưới 10 mm", 6, 10), ("10 đến dưới 20 mm", 10, 20), ("từ 20 mm", 20, 1e9)]
dm = TG[TG.dataset == "lndb"].set_index("target_id").d_mm
for la, lo, hi in DB:
    c = []
    for g in ("lndb1", "lndb2", "lndb3"):
        x = {s: K2[g, 0, s]["nod"].dice_3d.droplevel(0) for s in ("v1", "a3_luna16")}
        d = dm.reindex(x["v1"].index)
        m = ((d >= lo) & (d < hi)).to_numpy()
        c += [str(int(m.sum())), num(x["v1"][m].mean(), 2, 100), num(x["a3_luna16"][m].mean(), 2, 100)]
        for s in x:
            S.num(f"kt.{g}.{lo}.{s}", x[s][m].mean(), 1, 100, src="tier2_runs.csv, 0 px, theo nốt")
        S.int(f"kt.{g}.{lo}.n", int(m.sum()))
    rows.append(la + " & " + " & ".join(c) + r"\\")
G.table("tab_b_4b_duong_kinh_dong_thuan", r"LNDb theo đường kính và mức đồng thuận: Dice 3D theo nốt ở Tầng 2 (\%), điểm bấm lệch 0 px", "tab:b-duong-kinh", "lccccccccc",
        r"& \multicolumn{3}{c}{\textbf{Ca một bác sĩ đọc}} & \multicolumn{3}{c}{\textbf{2 bác sĩ}} & \multicolumn{3}{c}{\textbf{3/3 bác sĩ}}\\" "\n" r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}" "\n"
        r"\textbf{Đường kính}" + " & Nốt & CAAF & RGSN" * 3 + r"\\", rows, r"CAAF: CAAF-ResUNet 2D v1.0.0; RGSN: cấu hình A3 huấn luyện trên LUNA16.", size=r"\scriptsize", sep="3pt")
rows = []
for lab, x in zip([d[0] for d in DB], R["tier2"]["nsclc"]["per_diameter"].values()):
    if x["n_targets"]:
        v = [100 * x["dice_3d"][s] for s in SEG]
        rows.append(" & ".join([lab, str(x["n_targets"])] + bold([num(a) for a in v], best(v))) + r"\\")
G.table("tab_b_4c_nsclc_duong_kinh", "NSCLC-Radiogenomics, Tầng 2: Dice 3D (\\%) theo dải đường kính, điểm bấm lệch 0 px", "tab:b-nsclc-dk", "lcccccc",
        r"\textbf{Đường kính} & \textbf{Số ca} & " + " & ".join(rf"\textbf{{{SHORT[s]}}}" for s in SEG) + r"\\", rows, size=r"\scriptsize", sep="2pt")

BA = (("lndb3", "Nốt 3/3"), ("ge2", "Từ 2 bác sĩ"), ("lndb", "Toàn tập"))
def bang_kd(name, caption, label, T, muc, cap_, ten_cap):  # noqa: E302
    rows = []
    for k, la in muc:
        for i, (a, b) in enumerate(cap_):
            c = []
            for g, _ in BA:
                t = lay(T[g, k], a, b)
                c += [num(t["mean_diff"], 2, 1, True), ci(t["diff_ci95"], 1, 1, True), pval(t["wilcoxon_p_holm"], rel=False)]
            rows.append(" & ".join([la if i == 0 else "", ten_cap(a, b), *c]) + (r"\\*" if i < len(cap_) - 1 else r"\\\addlinespace[2pt]"))
    H = r"\textbf{Mức}" + r" & \textbf{Phép so}" + "".join(rf" & \multicolumn{{3}}{{c}}{{\textbf{{{t}}}}}" for _, t in BA) + r"\\" "\n" r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}" "\n&" + r" & $\Delta$ & KTC 95\% & $p$ Holm" * 3 + r"\\"
    G.longtable(name, caption, label, "llccccccccc", H, rows, size=r"\fontsize{7.2}{8.8}\selectfont", sep="1.3pt")
bang_kd("tab_b_5_ngoai_vien_kiem_dinh", "LNDb, Tầng 3: toàn bộ phép so khai báo trước về Dice 3D (điểm phần trăm)", "tab:b-kiem-dinh", TEST3, list(PLAB.items()), P3, lambda a, b: f"{a}--{b}")
bang_kd("tab_b_5a_tang_2_kiem_dinh", "LNDb, Tầng 2: toàn bộ phép so khai báo trước về Dice 3D (điểm phần trăm)", "tab:b-kiem-dinh-t2", TEST2, [(j, f"Lệch {j} px") for j in (0, 3, 6)], P2, lambda a, b: f"{NGAN[a]} -- {NGAN[b]}")
rows = []
for i, (a, b) in enumerate(P3):
    c = []
    for p in ("top1", "top3", "top5"):
        t = lay(TEST3["nsclc", p], a, b)
        c += bold([num(t["mean_diff"], 2, 1, True)], [t["wilcoxon_p_holm"] < 0.05]) + [ci(t["diff_ci95"], 1, 1, True), pval(t["wilcoxon_p_holm"], rel=False)]
    rows.append(f"{a} so với {b} & " + " & ".join(c) + r"\\")
G.table("tab_b_5b_nsclc_kiem_dinh", "NSCLC-Radiogenomics, Tầng 3: các phép so khai báo trước về Dice 3D (điểm phần trăm)", "tab:b-nsclc-kd", "lccccccccc",
        "".join(rf" & \multicolumn{{3}}{{c}}{{\textbf{{{PLAB[p]}}}}}" for p in ("top1", "top3", "top5")) + r"\\" "\n" r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}" "\n" r"\textbf{Phép so}" + r" & $\Delta$ & KTC 95\% & $p$ Holm" * 3 + r"\\",
        rows, r"Chữ đậm khi $p$~Holm $<0{,}05$.", size=r"\scriptsize", sep="2pt")


def ghi_so():
    G.write("so_lieu_5_5.tex", S.tex())


ghi_so()

# ============================ Hình 5.5 ============================
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "mathtext.fontset": "stix", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "xtick.color": "#333333", "ytick.color": "#333333", "axes.linewidth": 0.8})
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.1, 3.35), sharey=True, gridspec_kw={"width_ratios": [1.15, 1]})
gs = ["lndb1", "lndb2", "lndb3"]
for i, (s, c, lab, h) in enumerate([("bcbic_caaf", AQUA, "CAAF (BCBIC)", "//"), ("v1", ORANGE, "CAAF v1.0.0", None), ("a3_luna16", BLUE, "RGSN (LUNA16)", None)]):
    v = np.array([100 * K2[g, 0, s]["bn"].dice_3d.mean() for g in gs])
    e = np.abs(np.array([[100 * x for x in ngoac(K2[g, 0, s]["bn"].dice_3d)] for g in gs]).T - v)
    xs = np.arange(3) + (i - 1) * 0.27
    a1.bar(xs, v, 0.25, color=c, label=lab, edgecolor="white", linewidth=0.6, hatch=h, yerr=e, error_kw=dict(lw=0.8, capsize=2, ecolor="#333333"))
    for x, y in zip(xs, v):
        a1.text(x, 3, f"{y:.0f}", ha="center", va="bottom", fontsize=8, color="#1a1a1a", bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.85))
a1.set_xticks(range(3), [f"{t}\n($n$ = {len(K2[g, 0, 'v1']['nod'])} nốt)" for g, t in zip(gs, ("Ca một\nbác sĩ đọc", "2 bác sĩ\n", "3/3 bác sĩ\n"))], fontsize=9)
a1.set_title("(a) Tầng 2, theo mức đồng thuận", fontsize=10)
for s, c, lab, mk, dx in [("S5", BLUE, "S5: D3 + RGSN", "o", 0.06), ("S4", "#7a5cc4", "S4: D3 + CAAF v1.0.0", "^", 0), ("S1", ORANGE, "S1: D0 + CAAF v1.0.0", "s", -0.06)]:
    m = np.array([100 * K3["lndb3", p, s]["bn"].dice_3d.mean() for p in PROTO])
    e = np.abs(np.array([[100 * x for x in ngoac(K3["lndb3", p, s]["bn"].dice_3d)] for p in PROTO]).T - m)
    a2.errorbar(np.arange(4) + dx, m, e, color=c, marker=mk, ms=4.5, lw=1.5, capsize=2, elinewidth=0.9, label=lab)
a2.set_xticks(range(4), ["Top-1", "Top-3", "Top-5", "Top-10"], fontsize=9)
a2.set_xlabel("Số gợi ý được duyệt")
a2.set_title("(b) Tầng 3, nốt 3/3", fontsize=10)
for a in (a1, a2):
    a.set(ylim=(0, 100), yticks=range(0, 101, 20))
    a.grid(axis="y", color="#e5e5e5", lw=0.6)
    a.set_axisbelow(True)
    a.tick_params(labelleft=True)
a1.set_ylabel("Dice 3D (%)")
a1.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncols=3, handlelength=1.3, columnspacing=0.8, handletextpad=0.4)
a2.legend(frameon=False, fontsize=8, loc="lower right", handlelength=1.6)
fig.tight_layout(w_pad=1.4)
fig.savefig(GEN / "fig_5_5_lndb.pdf", bbox_inches="tight", pad_inches=0.03)
fig.savefig(GEN / "fig_5_5_lndb.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
plt.close(fig)
print("→ fig_5_5")

# ============================ Hình 5.6 ============================
TAGS = {"cao": "Cao nhất", "trungvi": "Trung vị", "thap": "Thấp nhất"}
if all((MASKS / f"{t}.npz").is_file() for t in TAGS):
    GT, C4, C5 = "#f2c200", "#f47230", "#3aa0ff"
    HALF = 25.0                                        # mm mỗi phía tính từ trọng tâm nốt
    fig, ax = plt.subplots(3, 3, figsize=(5.6, 5.95))
    for r, (tag, lab) in enumerate(TAGS.items()):
        z = np.load(MASKS / f"{tag}.npz")
        img = np.clip((z["hu"].astype(np.float32) + 1000) / 1400, 0, 1)
        c, sp = z["center"], z["spacing"]
        dsc = {k: 200 * float((z[k] & z["gt"]).sum()) / float(z[k].sum() + z["gt"].sum()) for k in ("S4", "S5")}
        S.num(f"h56.{tag}.S4", dsc["S4"], 1)
        S.num(f"h56.{tag}.S5", dsc["S5"], 1)
        S.num(f"h56.{tag}.d", float(z["d_mm"]), 1)
        for k in ("S4", "S5"):
            S.num(f"h56.{tag}.{k}.tt", float(z[k].sum()) / float(z["gt"].sum()))
        for j, (axis, name) in enumerate(((0, "Mặt cắt ngang"), (1, "Mặt cắt đứng ngang"), (2, "Mặt cắt đứng dọc"))):
            a, (v, h) = ax[r, j], [i for i in range(3) if i != axis]
            ext = [(-0.5 - c[h]) * sp[h], (img.shape[h] - 0.5 - c[h]) * sp[h], (img.shape[v] - 0.5 - c[v]) * sp[v], (-0.5 - c[v]) * sp[v]]
            a.imshow(np.take(img, c[axis], axis), cmap="gray", vmin=0, vmax=1, extent=ext, interpolation="bilinear")
            X, Y = (np.arange(img.shape[h]) - c[h]) * sp[h], (np.arange(img.shape[v]) - c[v]) * sp[v]
            for k, col, ls in (("gt", GT, "solid"), ("S4", C4, "dashed"), ("S5", C5, "solid")):
                m = np.take(z[k], c[axis], axis)
                if m.any():
                    a.contour(X, Y, m, [0.5], colors=[col], linewidths=1.1, linestyles=ls)
            a.set(xlim=(-HALF, HALF), ylim=(HALF, -HALF) if axis == 0 else (-HALF, HALF), xticks=[], yticks=[])
            for sp_ in a.spines.values():
                sp_.set_visible(False)
            if r == 0:
                a.set_title(name, fontsize=10)
        ax[r, 0].set_ylabel(f"{lab}\nS5: {dsc['S5']:.1f}%   S4: {dsc['S4']:.1f}%".replace(".", ","), fontsize=9)
    ax[2, 0].plot([12, 22], [22, 22], color="white", lw=2)
    ax[2, 0].text(17, 20.5, "10 mm", color="white", ha="center", va="bottom", fontsize=8)
    fig.legend([Line2D([], [], color=GT, lw=1.6), Line2D([], [], color=C4, lw=1.6, ls="--"), Line2D([], [], color=C5, lw=1.6)],
               ["Mặt nạ chuẩn", "S4: D3 + CAAF v1.0.0", "S5: D3 + RGSN"], ncols=3, frameon=False, fontsize=9, loc="lower center")
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=0.4, w_pad=0.4)
    fig.savefig(GEN / "fig_5_6_dinh_tinh_ngoai_vien.png", dpi=300)
    print("→ fig_5_6")
    ghi_so()
else:
    print("bỏ qua fig_5_6: chưa có mặt nạ (chạy tinh_mat_na_5_6.py trước)")
