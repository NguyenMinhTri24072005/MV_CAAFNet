"""Sinh số liệu, bảng và hình nội bộ (PLAN Phase 22): Chương 3, 4, Mục 5.1-5.4, Phụ lục B (nội bộ), Hình 5.1-5.4 và `so_lieu.tex`.

Thước đo chính trên tập kiểm thử là nốt 4/4 bác sĩ (SPECS §20.7c, `nhom_dong_thuan.py`); số toàn tập đi kèm trong bảng hoặc ở Phụ lục B.

Mọi số đọc từ JSON / CSV / YAML đã kiểm toán, hoặc trích bằng biểu thức chính quy từ SPECS.md (không khớp thì dừng). Mục 5.5 do
`sinh_muc_5_5.py` lo. Hình 5.4 cần mặt nạ của `tinh_mat_na_5_4.py`.

    .venv/Scripts/python.exe -X utf8 docs/THESIS/REPORTS/latex/scripts/sinh_noi_bo.py [--khong-hinh]
"""
import json
import sys

import h5py
import numpy as np
import pandas as pd
import yaml

from dung_chung import GEN, ROOT, Ghi, SoLieu, Trich, best, bold, ci, doc_json, group, nghin, num, pm, pval

sys.path.insert(0, str(ROOT))
import nhom_dong_thuan as N  # noqa: E402
from src.external_report import holm  # noqa: E402
from src.rgsn.clinical_stats import mean_block, paired_family  # noqa: E402

G, S = Ghi("sinh_noi_bo.py"), SoLieu()
SPEC = Trich("docs/PLANNING/SPECS.md")
B, SEED = 10000, 2024


def cfg_yaml(p):
    return yaml.safe_load((ROOT / p).read_text(encoding="utf-8"))


# ============================ nguồn ============================
BC, SV = doc_json("reports/stats/bcbic_summary.json"), doc_json("reports/stats/compare_slice_vs_patient.json")
DT, RG = doc_json("reports/detect/ablation_scpm.json"), doc_json("reports/rgsn/ablation_internal_25d.json")
CK = doc_json("reports/rgsn/baseline_internal_click_eval.json")
SP = {d: doc_json(f"data/splits/{d}.json") for d in ("luna16", "lidc")}
DS = doc_json("data/splits/detect_luna16.json")["stats"]
P25 = {d: doc_json(f"data/interim_25d/{d}/preprocess_25d_summary.json") for d in ("luna16", "lidc")}
BCD = doc_json("data/interim/luna16_bcbic/bcbic_summary.json")
LN = pd.read_csv(ROOT / "reports/clinical/cases.csv").query("dataset == 'lndb'")
LT = pd.read_csv(ROOT / "reports/clinical/targets.csv").query("dataset == 'lndb'")
NS = pd.read_csv(ROOT / "data/NSCLC-Radiogenomics/nsclc_selected.csv")
BASE, RBASE = cfg_yaml("configs/base.yaml"), cfg_yaml("configs/rgsn/base_rgsn.yaml")
DEXP, REXP, LEXP = ROOT / "experiments/detect/luna16", ROOT / "experiments/rgsn", ROOT / "experiments"
DRUN = {k: v["run"] for k, v in DT["detectors"].items()}
DCFG = {k: yaml.safe_load((DEXP / r / "config_resolved.yaml").read_text(encoding="utf-8")) for k, r in DRUN.items()}
DENV = {k: json.loads((DEXP / r / "env.json").read_text(encoding="utf-8")) for k, r in DRUN.items()}
DETS, RUNS = ["D0", "D1", "D2", "D3", "D4"], RG["runs"]
CFGS = [("baseline_resunetpp", "ResUNet++ (SE)"), ("pa_resunet", "PA-ResUNet"), ("ca_resunet", "CA-ResUNet"), ("pcam_dice", "PCAM + Dice"),
        ("pcam_sobel", "PCAM + Sobel"), ("pcam_laplacian", "PCAM + Laplacian"), ("pcam_hausdorff", "PCAM + Hausdorff"), ("caaf_dice", "CAAF + Dice"),
        ("caaf_sobel", "CAAF + Sobel"), ("caaf_laplacian", "CAAF + Laplacian"), ("caaf_hausdorff", "CAAF + Hausdorff")]


def patch_table(ds, run, ev="eval_test_last"):
    return pd.read_csv(LEXP / ds / run / ev / "per_patch_metrics.csv")


def bn_mean(ds, run):
    """Dice trung bình lát → nốt → bệnh nhân, đúng quy ước Mục 2.10."""
    d = patch_table(ds, run)
    nod = d.groupby(["patient_id", d.patch_id.str.rsplit("_", n=1).str[0]])["dice"].mean()
    return nod.groupby(level=0).mean()


# ============================ kiểm hằng số viết trong công thức ============================
SN = cfg_yaml("models/caafseg-luna16-a3_gauss_prior/2.0.0/bundle.yaml")
assert SN["scale_norm"] == {"enabled": True, "alpha": 5.0, "l_min_mm": 24.0, "l_max_mm": 96.0, "grid": 64}
assert SN["prior"] == {"enabled": True, "floor": 0.1, "floor_z_scale": 2.0, "floor_z_margin_mm": 4.0, "floor_xy_scale": 1.5}
assert SN["postprocessing"]["centroid_jump_factor"] == RG["locked_delta"] == 0.5
_n = RBASE["data"]["noise"]
assert (RBASE["data"]["prior_dropout"], RBASE["data"]["fixed_jitter_px"]) == (0.30, 6)
assert (_n["radius_sigma"], _n["radius_tail_sigma"], _n["radius_tail_prob"], _n["center_base_mm"], _n["center_per_mm"]) == (0.12, 0.25, 0.05, 0.45, 0.05)
assert [m for _, m in _n["radius_mu_bins"]] == [0.037, -0.007, -0.039, -0.082]
assert (BASE["loss"]["bce_weight"], BASE["loss"]["boundary_warmup_epochs"], BASE["loss"]["lambda"]) == (0.2, 5, 1.0)

# ============================ Chương 3: dữ liệu ============================
nod = {d: {k: len({p.rsplit("_", 1)[0] for p in SP[d][k]}) for k in ("train", "val", "test")} for d in SP}
pat = {d: pd.read_csv(ROOT / f"data/interim/{d}/patches.csv", usecols=["patch_id", "patient_id", "diameter_mm", "n_readers"]) for d in SP}
nscan = {"luna16": len(pd.read_csv(ROOT / "data/index/luna16_scans.csv")), "lidc": len(pd.read_csv(ROOT / "data/index/ct_scans.csv"))}
assert nscan["luna16"] == sum(DS[k]["n_scans"] for k in ("train", "val", "test"))
for d in SP:
    S.int(f"dl.{d}.scan", nscan[d], "data/index")
    S.int(f"dl.{d}.lat", SP[d]["n_total"], f"data/splits/{d}.json")
    S.int(f"dl.{d}.bn", pat[d].patient_id.nunique(), f"data/interim/{d}/patches.csv")
    for k in ("train", "val", "test"):
        S.int(f"dl.{d}.{k}.lat", SP[d]["stats"][k]["n_patches"])
        S.int(f"dl.{d}.{k}.bn", SP[d]["stats"][k]["n_patients"])
        S.int(f"dl.{d}.{k}.not", nod[d][k])
        S.int(f"dl25.{d}.{k}.not", P25[d]["per_split"][k]["n_nodules"])
        S.int(f"dl25.{d}.{k}.bn", P25[d]["per_split"][k]["n_patients"])
    S.int(f"dl25.{d}.loai", P25[d]["excluded_r_gt_4"]["n_clusters"], "cụm R > 4")
for k in ("train", "val", "test"):
    S.int(f"dld.{k}.scan", DS[k]["n_scans"], "data/splits/detect_luna16.json")
    S.int(f"dld.{k}.not", DS[k]["n_nodules"])
S.int("dld.not", sum(DS[k]["n_nodules"] for k in ("train", "val", "test")))
S.int("bc.mau", BCD["n_patches"], "bcbic_summary.json")
S.int("bc.not", BCD["n_patches"] // BCD["bcbic"]["n_crops"])
S.int("bc.ban", BCD["bcbic"]["n_crops"])
NF = [int(x) for x in Trich("README.md")(r"Sơ đồ loại trừ \((\d+) → (\d+) → (\d+) → (\d+) → (\d+)\)", n=5)]
assert NF[-1] == len(NS)
for i, v in enumerate(NF):
    S.int(f"loc.nsclc.{i}", v, "README.md mục 6.3")
S.num("loc.nsclc.dmin", NS.diameter_2d_mm.min(), 1)
S.num("loc.nsclc.dmax", NS.diameter_2d_mm.max(), 1)
for k, v in (("ca", len(LN)), ("bn", LT.case_id.nunique()), ("not", len(LT)), ("ge2.ca", (LN.n_readers >= 2).sum()), ("ge2.not", (LT.agr_level >= 2).sum()), ("ge2.bn", LT[LT.agr_level >= 2].case_id.nunique()),
             ("r3.ca", (LN.n_readers == 3).sum()), ("r1.ca", (LN.n_readers == 1).sum()), ("a1.not", (LT.agr_level == 1).sum()), ("a2.not", (LT.agr_level == 2).sum()), ("a3.not", (LT.agr_level == 3).sum()),
             ("a3.bn", LT[LT.agr_level == 3].case_id.nunique())):
    S.int(f"ln.{k}", v, "reports/clinical/{cases,targets}.csv")
assert LT[LT.agr_level == 1].n_readers.max() == 1      # nốt một bác sĩ đều thuộc ca chỉ có một bác sĩ đọc
for k, q in (("", LT), (".a3", LT[LT.agr_level == 3])):
    S.num(f"ln.dtv{k}", q.d_mm.median(), 1)
S.num("ln.nho", (LT.d_mm < 6).mean(), 0, 100, src="tỷ lệ nốt LNDb dưới 6 mm")
S.int("loc.tong", len(NS) + len(LN))

G.table("tab_3_1_vai_tro_du_lieu", "Vai trò của bốn bộ dữ liệu trong đề tài", "tab:vai-tro-du-lieu", r"P{3.3cm}P{2.1cm}P{3.6cm}L",
        r"\textbf{Bộ dữ liệu} & \textbf{Số ca dùng} & \textbf{Nhãn} & \textbf{Vai trò}\\", [
            rf"LUNA16~\cite{{setio2017luna16}} & {nghin(nscan['luna16'])} ca chụp & Tâm và đường kính nốt; mặt nạ ánh xạ từ LIDC-IDRI & Huấn luyện, chọn mô hình và kiểm thử nội bộ cho cả phát hiện và phân đoạn\\", r"\addlinespace",
            rf"LIDC-IDRI~\cite{{armato2011lidc}} & {nghin(nscan['lidc'])} ca chụp & Đường biên của tối đa bốn bác sĩ & Huấn luyện và kiểm thử nội bộ cho phân đoạn, độc lập với LUNA16\\", r"\addlinespace",
            rf"LNDb~\cite{{pedrosa2019lndb}} & {len(LN)} ca chụp & Mặt nạ riêng của một đến ba bác sĩ & Đánh giá ngoại viện chính, cùng bài toán nốt phổi\\", r"\addlinespace",
            rf"NSCLC-Radiogenomics~\cite{{bakr2018nsclc}} & {len(NS)} bệnh nhân & Một mặt nạ khối u bán tự động & Kiểm nghiệm mở rộng trên khối u ung thư phổi\\"], sep="4pt")

rows = []
for d, lab in (("luna16", "LUNA16"), ("lidc", "LIDC-IDRI")):
    st, p5 = SP[d]["stats"], P25[d]["per_split"]
    rows += group(f"{lab}, phân đoạn 2D", 4, d == "luna16")
    rows += [f"{n} & " + " & ".join(nghin(f(k)) for k in ("train", "val", "test")) + r"\\" for n, f in (
        ("Lát có nốt", lambda k: st[k]["n_patches"]), ("Nốt", lambda k: nod[d][k]), ("Bệnh nhân", lambda k: st[k]["n_patients"]))]
    r4 = pat[d][pat[d].n_readers >= 4].assign(n=lambda x: x.patch_id.str.rsplit("_", n=1).str[0])
    rows.append(r"\quad Nốt 4/4 & " + " & ".join(nghin(r4.n[r4.patch_id.isin(set(SP[d][k]))].nunique()) for k in ("train", "val", "test")) + r"\\")
    rows += group(f"{lab}, dữ liệu cửa sổ rộng cho RGSN-CAAFNet-2.5D", 4)
    rows += [f"{n} & " + " & ".join(nghin(p5[k][f]) for k in ("train", "val", "test")) + r"\\" for n, f in (
        ("Lát có nốt", "n_patches"), ("Nốt", "n_nodules"), ("Bệnh nhân", "n_patients"))]
    ix = pd.read_csv(ROOT / f"data/interim_25d/{d}/index.csv", usecols=["nodule_id", "split", "num_raters"]).drop_duplicates("nodule_id")
    rows.append(r"\quad Nốt 4/4 & " + " & ".join(nghin(((ix.split == k) & (ix.num_raters == 4)).sum()) for k in ("train", "val", "test")) + r"\\")
rows += group("LUNA16, phát hiện 3D", 4) + [f"{n} & " + " & ".join(nghin(DS[k][f]) for k in ("train", "val", "test")) + r"\\" for n, f in (
    ("Ca chụp", "n_scans"), ("Ca có nốt", "n_positive_scans"), ("Nốt", "n_nodules"))]
rows.append(rf"\quad Nốt 4/4 & -- & -- & {(N.doc_gia_det('luna16').R >= 4).sum()}\\")
G.table("tab_3_2_chia_tap", "Chia tập tách biệt theo bệnh nhân cho ba loại dữ liệu huấn luyện", "tab:chia-tap", "lccc",
        r"& \textbf{Huấn luyện} & \textbf{Kiểm định} & \textbf{Kiểm thử}\\", rows,
        r"Nốt 4/4: cả bốn bác sĩ cùng đánh dấu. Dữ liệu của LUNA16 không ghi số bác sĩ, nên với bài toán phát hiện, số này được tra từ LIDC-IDRI cho tập kiểm thử.", size=r"\small", sep="6pt")

# ---------- Bảng 3.3 ----------
m, l, t = BASE["model"], BASE["loss"], BASE["train"]
v1 = (lambda x: num(x, 1) if x != int(x) else str(int(x)))
rows = group("Kiến trúc", 4, True) + [
    rf"Số kênh các tầng & {', '.join(map(str, m['channels']))} & Bài báo & --\\",
    rf"Tốc độ giãn nở của ASPP & {', '.join(map(str, m['aspp']['rates']))} & Bài báo & Không có nhánh gộp toàn cục, theo sơ đồ gốc\\",
    rf"Lưới gộp của AAC & ${m['aac']['pool_size']}\times{m['aac']['pool_size']}$ & Bài báo & Tính một lần từ tầng đầu, dùng chung cho ba khối AAF\\",
    rf"Nhánh tắt của khối dư & Conv ${m['shortcut_kernel']}\times{m['shortcut_kernel']}$ & Bổ sung & Giảm răng cưa khi bước trượt bằng 2\\",
    rf"Truy vấn và khóa của PAM & $C/{m['attention']['pam_reduction']}$ kênh & Bổ sung & Theo DANet; $\gamma$ khởi tạo bằng 0\\",
    r"Kết nối tắt & Lấy trước khối chú ý & Bổ sung & Nhánh giải mã nhận đặc trưng chưa qua chú ý\\"]
rows += group("Hàm mất mát", 4) + [
    rf"Trọng số biên $\lambda$ & {v1(l['lambda'])} & Bài báo & --\\",
    r"Dạng mất mát Hausdorff & Khả vi hai chiều & Hiệu chỉnh & Có đạo hàm cho cả vùng thừa và vùng thiếu, công thức~\eqref{eq:hd-bidir}\\",
    rf"Neo BCE, hệ số $\alpha$ & {num(l['bce_weight'], 1)} & Hiệu chỉnh & Giữ đạo hàm khi hàm sigmoid bão hòa (Mục~\ref{{sec:on-dinh}})\\",
    rf"Khởi động biên & {l['boundary_warmup_epochs']} epoch & Hiệu chỉnh & Tránh mất mát biên lấn át ở đầu quá trình huấn luyện\\"]
rows += group("Huấn luyện và đánh giá", 4) + [
    rf"Bộ tối ưu, tốc độ học & AdamW, $10^{{-4}}$ & Bài báo & Suy giảm trọng số {num(t['optimizer']['weight_decay'], 2)} là giá trị bổ sung\\",
    rf"Lịch tốc độ học & Giảm 10 lần mỗi {t['scheduler']['step_size']} epoch & Bài báo & {t['epochs']} epoch\\",
    rf"Kích thước lô & {t['batch_size']} & Bổ sung & --\\",
    r"Điểm lưu dùng để báo cáo & Epoch cuối & Bổ sung & Bài báo không dùng tập kiểm định riêng\\",
    rf"Ngưỡng nhị phân & {num(BASE['eval']['threshold'], 1)} & Bổ sung & --\\"]
rows += group("Dữ liệu", 4) + [
    r"Cửa sổ HU & $[-1000,\,400]$ & Bổ sung & Giữ khoảng cách điểm ảnh gốc\\",
    r"Tâm khung cắt & Trọng tâm 3D của nốt & Bổ sung & Cùng một tâm cho mọi lát của nốt\\"]
assert t["optimizer"]["lr"] == 1e-4 and t["scheduler"]["gamma"] == 0.1 and BASE["eval"]["ckpt"] == "last"
G.table("tab_3_3_thong_so_phuc_dung", "Các thông số chính khi phục dựng CAAF-ResUNet và nguồn gốc của từng thông số", "tab:thong-so-phuc-dung", r"P{3.9cm}P{3.5cm}P{1.75cm}L",
        r"\textbf{Thông số} & \textbf{Giá trị dùng} & \textbf{Nguồn} & \textbf{Ghi chú}\\", rows,
        "Bài báo: lấy từ văn bản, công thức hoặc hình của~\\cite{pham2025caaf}. Bổ sung: bài báo không nêu, đề tài tự chọn. Hiệu chỉnh: thay đổi so với công thức gốc để đạo hàm hoạt động đúng.", sep="4pt")

# ---------- Bảng 3.4 ----------
yes = r"$\checkmark$"
def dm(k, f):  # noqa: E302
    return f(DCFG[k])
def grid(c):  # noqa: E302
    return r"$48^3$ (hai đầu)" if c["model"].get("arch") == "cpmnet" else r"$24^3$, $48^3$" if c["model"]["two_level_head"] else r"$24^3$"
def rr(name, f):  # noqa: E302
    return f"{name} & " + " & ".join(f(DCFG[k]) for k in DETS) + r"\\"
flag = (lambda f: lambda c: yes if f(c) else "--")
rows = [rr("Khung mạng", lambda c: "FPN" if c["model"].get("arch") == "cpmnet" else "Chữ U"),
        rr("Số kênh các tầng", lambda c: "/".join(map(str, c["model"]["channels"]))), rr("Lưới đầu ra", grid),
        rr("Bản đồ tọa độ", flag(lambda c: c["model"]["coord_maps"])), rr("Khối SE 3D", flag(lambda c: c["model"]["se_3d"])),
        rr("Gộp giãn nở (SAC)", flag(lambda c: c["model"]["dilated_fusion"])),
        rr("Mất mát phân loại", lambda c: {"focal": "Focal", "refocal": "Re-Focal"}[c["loss"]["cls_loss_mode"]]),
        rr(r"$\lambda_s$ của SIoU++", lambda c: v1(c["loss"]["lambda_siou"])), rr("Tăng cường 3D", flag(lambda c: c["data"]["augment"])),
        rr("Lịch tốc độ học", lambda c: {"paper_step": "Bậc thang", "cosine": "Cosine"}[c["train"]["scheduler"]]),
        rr("Số epoch", lambda c: str(c["train"]["epochs"])),
        "Số tham số (triệu) & " + " & ".join(num(DENV[k]["n_params"] / 1e6) for k in DETS) + r"\\"]
G.table("tab_3_4_cau_hinh_detector", "Cấu hình của năm bộ phát hiện 3D", "tab:cau-hinh-detector", "lccccc",
        " & ".join([""] + [rf"\textbf{{{k}}}" for k in DETS]) + r"\\", rows,
        "Cả năm cấu hình dùng chung dữ liệu, cách chia tập, hạt giống ngẫu nhiên, gán nhãn Top-7, OHEM và bộ tối ưu SGD.", sep="3pt")
for k in DETS:
    S.num(f"det.{k}.thamso", DENV[k]["n_params"] / 1e6, 2, src=f"{DRUN[k]}/env.json")

# ---------- Bảng 3.5: trần khứ hồi ----------
QC = {d: doc_json(f"reports/rgsn/qc/{d}_qc.json")["roundtrip_dice_pct"] for d in ("luna16", "lidc")}
BINS = [("0-4", "< 4"), ("4-6", "4 – < 6"), ("6-10", "6 – < 10"), ("10-20", "10 – < 20"), ("20-inf", r"$\ge$ 20")]
rows = []
for d, lab in (("lidc", "LIDC-IDRI"), ("luna16", "LUNA16")):
    rows += group(f"{lab}: {nghin(QC[d]['all']['n'])} nốt", 4, d == "lidc")
    rows += [f"{b if b[0] != '<' else '$<$' + b[1:]} & {nghin(x['n'])} & {num(x['mean'])} & {num(x['p5'])}".replace("– <", "đến dưới") + r"\\"
             for k, b in BINS for x in [QC[d]["per_diameter_mm"][k]]]
    rows += [rf"\textbf{{Tất cả}} & {nghin(QC[d]['all']['n'])} & \textbf{{{num(QC[d]['all']['mean'])}}} & {num(QC[d]['all']['p5'])}\\"]
    S.num(f"khuhoi.{d}", QC[d]["all"]["mean"], src=f"reports/rgsn/qc/{d}_qc.json")
    S.num(f"khuhoi.{d}.lon", QC[d]["per_diameter_mm"]["20-inf"]["mean"])
G.table("tab_3_5_tran_khu_hoi", r"Giới hạn trên của Dice khi đưa mặt nạ chuẩn qua khung $64\times64$ chuẩn hóa tỷ lệ rồi khôi phục về lưới gốc", "tab:tran-khu-hoi", "lccc",
        r"\textbf{Đường kính (mm)} & \textbf{Số nốt} & \textbf{Dice trung bình (\%)} & \textbf{Phân vị 5\% (\%)}\\", rows, size=r"\small", sep="6pt")

# ---------- chẩn đoán (Mục 3.5) ----------
ck = pd.read_csv(ROOT / "reports/external/click_eval_runs.csv")
hit = ck["flags"].fillna("").str.contains("max_half_extent_reached")
j0 = ck[ck.jitter_px == 0].set_index("patient_id")
dgt = NS.set_index("patient_id").diameter_2d_mm.reindex(j0.index)
SRC = "reports/external/click_eval_runs.csv"
S.num("cd.dice", j0.dice_3d.mean(), 1, 100, src=SRC)
S.num("cd.dv", -j0.rel_volume_err.mean(), 1, 100, src=SRC)
S.num("cd.dd", -j0.diam_2d_err_mm.mean(), 2, src=SRC)
S.num("cd.dtb", dgt.mean(), 1, src=SRC)
S.num("cd.r", np.log1p(j0.rel_volume_err).corr(np.log((dgt + j0.diam_2d_err_mm) / dgt)), 2, src="tương quan Pearson trên thang log")
S.int("cd.cham", int(hit.sum()), SRC)
S.int("cd.luot", len(ck), SRC)
S.num("cd.champt", hit.mean(), 0, 100, src=SRC)
for k, x in (("cham", ck[hit]), ("khong", ck[~hit])):
    S.num(f"cd.{k}.dice", x.dice_3d.mean(), 1, 100, src=SRC)
    S.num(f"cd.{k}.fp", x.fp_slices.mean(), 2, src=SRC)
tr = pat["lidc"].assign(n=pat["lidc"].patch_id.str.rsplit("_", n=1).str[0])
S.num("cd.dtrain", tr[tr.n.isin({p.rsplit("_", 1)[0] for p in SP["lidc"]["train"]})].groupby("n").diameter_mm.max().median(), 1, src="trung vị đường kính 2D lớn nhất của nốt, LIDC train")
S.num("cd.dnsclc", NS.diameter_2d_mm.median(), 1, src="nsclc_selected.csv")
ea = Trich("reports/detect/e2e_baseline_v1.0.0.md")(r"\| `assisted_top5` \| ([\d.]+) \| [\d.]+ \| [\d.]+ \| ([\d.]+) \| [\d.]+ \| ([\d.]+) \| [-\d.]+ \| ([\d.]+) \|", n=4)   # số kiểu Anh: Trich bỏ dấu chấm, chia lại 10
assert abs(ea[0] + ea[3] - 1000) < 1.5
for k, v in zip(("sot", "seg", "tong"), ea[1:]):
    S.num(f"cd.{k}", v / 10, 1, src="e2e_baseline_v1.0.0.md, Assisted Top-5")
S.num("cd.pam", SPEC(r"chiếm tới \*\*`(\d+)%`\*\* tổng khối lượng tính toán"), 0, src="SPECS 20.1")
S.num("cd.luoi1", SPEC(r"trần Dice chỉ đạt `([\d,]+)%`"), 1, src="SPECS 20.2")
S.num("cd.luoi1.v", SPEC(r"nốt `< 4 mm` mất `−(\d+)%` thể tích"), 0, src="SPECS 20.2")
S.int("cd.pd2.n", SPEC(r"\(`n = (\d+)` lượt trúng"), "SPECS 20.3")
a = SPEC(r"tỷ lệ cắt cụt \*\*`< 0,5%`\*\* trên cả hai tập \(`([\d,]+)%` train / `([\d,]+)%` val\)", n=2)
S.num("cd.cut.train", a[0], src="SPECS 20.5")
S.num("cd.cut.val", a[1], src="SPECS 20.5")
S.num("cd.halfz.p95", SPEC(r"\(`p95 = ([\d,]+)`, `p99"), src="SPECS 20.5")
S.num("cd.halfz.max", SPEC(r"`p99 = [\d,]+`, `max = ([\d,]+)`"), src="SPECS 20.5")

# ============================ Chương 4 ============================
o, dopt = cfg_yaml("experiments/rgsn/luna16/a3_gauss_prior_s42/config_resolved.yaml"), DCFG["D3"]
rows = [
    r"Đầu vào & $1\times64\times64$ & $1$ hoặc $4\times96^3$ & $3$ hoặc $4\times64\times64$\\",
    rf"Bộ tối ưu & AdamW & SGD, momen {num(dopt['train']['momentum'], 1)} & AdamW\\",
    rf"Tốc độ học lớn nhất & $10^{{-4}}$ & $10^{{-2}}$ & $10^{{-4}}$\\",
    rf"Suy giảm trọng số & {num(BASE['train']['optimizer']['weight_decay'], 2)} & $10^{{-4}}$ & {num(o['train']['optimizer']['weight_decay'], 2)}\\",
    rf"Lịch tốc độ học & Giảm 10 lần mỗi {BASE['train']['scheduler']['step_size']} epoch & Khởi động {dopt['train']['warmup_epochs']} epoch; bậc thang (D0--D2, D4) hoặc cosine (D3) & Cosine\\",
    rf"Kích thước lô & {BASE['train']['batch_size']} & {dopt['train']['batch_size']}, tích lũy đạo hàm {dopt['train']['grad_accum']} bước & {o['train']['batch_size']}\\",
    rf"Số epoch & {BASE['train']['epochs']} & {DCFG['D0']['train']['epochs']} (D0--D3), {DCFG['D4']['train']['epochs']} (D4) & {o['train']['epochs']}\\",
    r"Tăng cường dữ liệu & Không & Không (D0--D2, D4); lật, xoay $90^\circ$, co giãn, dịch HU, nhiễu (D3) & Lật và xoay $90^\circ$\\",
    r"Hàm mất mát & Dice, biên, BCE theo~\eqref{eq:seg-total} & Phân loại, bán kính, độ lệch, SIoU++ theo~\eqref{eq:det-total} & Dice, biên~\eqref{eq:karimi}, BCE\\",
    r"Độ chính xác số & fp32 & Hỗn hợp fp16, mất mát ở fp32 & fp32\\",
    r"Chọn điểm lưu & Epoch cuối & CPM cao nhất trên tập kiểm định & Dice cao nhất trên tập kiểm định\\",
    rf"Hạt giống ngẫu nhiên & 42; thêm 7 và 123 cho CAAF + Hausdorff & 42 & 42; thêm 7 và 123 cho A3\\"]
assert dopt["train"]["lr"] == 0.01 and dopt["train"]["weight_decay"] == 1e-4 and o["train"]["optimizer"]["lr"] == 1e-4 and not o["train"]["amp"]
assert dopt["train"]["amp"] and o["loss"]["hausdorff_mode"] == "karimi_sq" and dopt["seed"] == 42 and sorted(map(int, RG["seeds"])) == [7, 42, 123]
G.table("tab_4_1_sieu_tham_so", "Tham số huấn luyện của ba họ mô hình", "tab:sieu-tham-so", r"P{2.9cm}P{3.5cm}LP{3.4cm}",
        r"\textbf{Tham số} & \textbf{CAAF-ResUNet} & \textbf{Bộ phát hiện D0--D4} & \textbf{RGSN-CAAFNet-2.5D}\\", rows, sep="4pt")

API = doc_json("app/backend/openapi.json")
VI = [("POST", "/api/v1/studies", "Tải ca chụp hoặc gói kết quả, tạo phiên làm việc"), ("GET", "/api/v1/studies/{study_id}/slices/{z}", "Ảnh một lát theo cửa sổ HU"),
      ("POST", "/api/v1/studies/{study_id}/detect", "Quét gợi ý nốt, trả về danh sách ứng viên"),
      ("POST", "/api/v1/studies/{study_id}/segmentations", "Phân đoạn 3D từ một điểm, kèm bán kính nếu có"),
      ("PATCH", "/api/v1/studies/{study_id}/segmentations/{sid}", "Lưu chỉnh sửa theo lát, có kiểm tra phiên bản"),
      ("GET", "/api/v1/studies/{study_id}/segmentations/{sid}", "Mặt nạ, số đo và nguồn gốc của mặt nạ"),
      ("GET", "/api/v1/studies/{study_id}/export-package", "Tải gói kết quả của ca"), ("POST", "/api/v1/studies/import-package", "Mở lại gói kết quả đã lưu"),
      ("DELETE", "/api/v1/studies/{study_id}", "Xóa phiên và mọi dữ liệu của phiên"), ("GET", "/api/v1/info", "Phiên bản và mô hình đang phục vụ"),
      ("POST", "/api/v1/admin/reload-detect-registry", "Nạp lại bộ phát hiện theo danh mục mô hình"), ("GET", "/readyz", "Kiểm tra dịch vụ đã sẵn sàng")]
assert all(me.lower() in API["paths"][p] for me, p, _ in VI)
VI.insert(11, ("POST", "/api/v1/admin/reload-registry", "Nạp lại bộ phân đoạn theo danh mục mô hình"))
assert "/admin/reload-registry" in (ROOT / "app/backend/caafseg_api/routers/admin.py").read_text(encoding="utf-8")
esc = (lambda p: p.replace("/api/v1", "").replace("_", r"\_").replace("{", r"\{").replace("}", r"\}"))
G.table("tab_4_2_api", "Các điểm truy cập chính của máy chủ", "tab:api", r"P{1.6cm}P{7.9cm}L", r"\textbf{Lệnh} & \textbf{Đường dẫn} & \textbf{Chức năng}\\",
        [rf"{me} & \texttt{{{esc(p)}}} & {d}\\" for me, p, d in VI], r"Các đường dẫn, trừ \texttt{/readyz}, có tiền tố \texttt{/api/v1}. Hai lệnh nạp lại mô hình cần mã quản trị.", sep="4pt")
S.int("api.n", sum(len(x) for x in API["paths"].values()), "app/backend/openapi.json")

KT = doc_json("reports/app/test_summary_v2.0.0.json")
rows = [rf"{x['ten']} & {x['noi_dung']} & {nghin(x['dat'])} & {nghin(x['bo_qua'])} & {nghin(x['loi'])}\\" + r"\addlinespace" for x in KT["bo_kiem_thu"]]
tong = {k: sum(x[k] for x in KT["bo_kiem_thu"]) for k in ("dat", "bo_qua", "loi")}
rows += [r"\midrule", rf"\textbf{{Tổng}} & & \textbf{{{nghin(tong['dat'])}}} & {nghin(tong['bo_qua'])} & {nghin(tong['loi'])}\\"]
G.table("tab_4_3_kiem_thu", f"Kết quả kiểm thử tự động ngày {KT['ngay']}", "tab:kiem-thu", r"P{3.5cm}LC{1.2cm}C{1.4cm}C{1cm}",
        r"\textbf{Bộ kiểm thử} & \textbf{Nội dung} & \textbf{Đạt} & \textbf{Bỏ qua} & \textbf{Lỗi}\\", rows,
        "Bài bỏ qua ở phần nghiên cứu cần PyTorch, thư viện không cài trên máy cục bộ; nhóm bài này chạy trên Google Colab. Bài bỏ qua ở máy chủ gồm các lượt quét toàn khối ngoài ca nhỏ nhất, và hai bài đối chiếu cần tệp xác suất không được lưu khi đánh giá RGSN.", sep="4pt")
for k, v in tong.items():
    S.int(f"kt.{k}", v, "reports/app/test_summary_v2.0.0.json")
IS = Trich("docs/ISSUES/CP6_ISSUE_REPORT_2026-11-30.md")
S.num("od.ket", IS(r"\*\*`([\d.]+)%`\*\* \| \*\*`\+0\.0028`\*\*") / 100, 2, src="CP6_ISSUE_REPORT, bước 800")
S.num("od.tile", IS(r"lớn gấp `([\d.]+) lần`") / 10, 1, src="CP6_ISSUE_REPORT")
S.num("od.sau", Trich("README.md")(r"cho `([\d,]+) %` \(seed 42\)"), 2, src="README.md mục 3.3")
assert (S.d["od.ket"][0], S.d["od.tile"][0]) == ("87,46", "20,7")

# RAM, thay nóng, tốc độ CPU
R16, R20 = doc_json("reports/detect/phase16_rss_v1.0.0.json"), doc_json("reports/detect/phase20_rss_v2.0.0.json")
CPU, HS = doc_json("reports/app/cpu_latency_v2.0.0.json"), doc_json("reports/app/hotswap_rehearsal_v2.0.0.json")
for k, r in (("v1", R16), ("v2", R20)):
    S.num(f"ram.{k}", max(s["peak_lifetime_mb"] for s in r["stages"]), 0, src=f"phase{16 if k == 'v1' else 20}_rss")
    S.num(f"ram.{k}.gb", max(s["peak_lifetime_mb"] for s in r["stages"]) / 1024, 2)
    S.num(f"quet.{k}.min", min(x["detect_s"] for x in r["runs"]) / 60, 1)
    S.num(f"quet.{k}.max", max(x["detect_s"] for x in r["runs"]) / 60, 1)
assert max(s["peak_lifetime_mb"] for s in R20["stages"]) <= 2252.8
assert HS["passed"], "diễn tập thay nóng chưa đạt"
rl = [x for s_ in HS["steps"] for x in s_.get("reload", [])]
assert HS["n_background_failed"] == 0
S.int("hs.muc", len(HS["checks"]), "hotswap_rehearsal_v2.0.0.json")
S.int("hs.yeucau", HS["n_background_requests"])
S.num("hs.trao", max(x["seconds"] for x in rl if x["swapped"]), 1)
S.int("hs.lantrao", sum(x["swapped"] for x in rl))
for x in CPU["segment"] + CPU["detect"]:
    S.num(f"cpu.{x['ma']}", x["ms_median"], 1 if x["ms_median"] < 1000 else 0, src="cpu_latency_v2.0.0.json")
ms = {x["ma"]: x["ms_median"] for x in CPU["segment"] + CPU["detect"]}
TS = CPU["ratio_median_per_round"]
S.num("cpu.nhanh", TS["A0/A3"], 1)
S.num("cpu.cham", TS["D3/D0"], 1)
par = SN["runtime"]["parity"]
S.put("par.seg", rf"${par['max_abs_diff'] * 1e6:.1f}\times10^{{-6}}$".replace(".", "{,}"), src="bundle.yaml của RGSN A3")
S.int("par.n", par["n_patches"])
dpar = cfg_yaml("models/caafdet-luna16-scpm_full_aug3d_cos/2.0.0/bundle.yaml")["runtime"]["parity"]
S.put("par.det", rf"${dpar['max_abs_prob'] * 1e4:.1f}\times10^{{-4}}$".replace(".", "{,}"), src="bundle.yaml của D3")
assert dpar["topk_match_frac"] == par["bin_agree"] == 1.0

# ============================ 5.2 CAAF-ResUNet ============================
br = {r["config"]: r for r in BC["rows"]}
sr = {d: {r["config"]: r for r in SV[d]["rows"]} for d in ("luna16", "lidc")}
def paper(ds, c):  # noqa: E302
    p = sr[ds].get(c, {}).get("paper") or {}
    return p.get("dice"), p.get("dice_std")
def show(m_, s_=None):  # noqa: E302
    return "--" if m_ is None else num(m_) if s_ is None else pm(m_, s_)
GT = {"bn": "", "lat": "__s1-slice", "bc": "__bcbic-rand"}
def D2(ds, c, p, g="4"):  # noqa: E302
    return N.so_2d(ds, f"{c}_s42{GT[p]}", g)
LCF = [c for c, _ in CFGS if c in sr["lidc"]]
for ds in ("luna16", "lidc"):                          # số toàn tập tính lại phải trùng báo cáo đã kiểm toán
    for c in (c for c, _ in CFGS if c in sr[ds]):
        assert abs(D2(ds, c, "bn", "all")["dice"] - sr[ds][c]["patient"]["dice"]) < 1e-9 and abs(D2(ds, c, "lat", "all")["dice"] - sr[ds][c]["slice"]["dice"]) < 1e-9
        assert ds == "lidc" or abs(D2(ds, c, "bc", "all")["dice"] - br[c]["bcbic_rand"]["dice"]) < 1e-9
CACH = (lambda i: r"\addlinespace[2pt]" if i in (2, 6) else "")  # noqa: E731
rows = []
for i, (c, lab) in enumerate(CFGS):
    L16 = [D2("luna16", c, p, g)["dice"] for p in ("lat", "bc") for g in ("4", "all")]
    LI = [D2("lidc", c, "lat", g)["dice"] for g in ("4", "all")] if c in LCF else [None] * 2
    rows.append(" & ".join([lab, *map(show, L16), show(paper("luna16", c)[0]), *map(show, LI), show(paper("lidc", c)[0])]) + r"\\" + CACH(i))
n4 = {(d, p): D2(d, "caaf_dice", p)["n"] for d, p in (("luna16", "lat"), ("luna16", "bc"), ("lidc", "lat"), ("luna16", "bn"), ("lidc", "bn"))}
G.table("tab_5_1a_caaf_giao_thuc", r"Dice theo lát (\%) dưới hai giao thức chia ngẫu nhiên và số công bố", "tab:caaf-giao-thuc", "lcccccccc",
        r"& \multicolumn{5}{c}{\textbf{LUNA16}} & \multicolumn{3}{c}{\textbf{LIDC-IDRI}}\\" "\n" r"\cmidrule(lr){2-6}\cmidrule(lr){7-9}" "\n"
        r"& \multicolumn{2}{c}{Theo lát} & \multicolumn{2}{c}{Cắt dịch tâm} & Bài & \multicolumn{2}{c}{Theo lát} & Bài\\" "\n"
        r"\textbf{Cấu hình} & \textbf{4/4} & Toàn tập & \textbf{4/4} & Toàn tập & báo & \textbf{4/4} & Toàn tập & báo\\", rows,
        rf"Cột 4/4 gồm các mẫu kiểm thử có đủ bốn bác sĩ đồng thuận: {n4['luna16', 'lat']} lát và {n4['luna16', 'bc']} mẫu cắt dịch tâm trên LUNA16, {n4['lidc', 'lat']} lát trên LIDC-IDRI. "
        r"Toàn tập: 1.200 mẫu. ``Cắt dịch tâm'': giao thức BCBIC theo~\cite{lai2025pcam}, chia ngẫu nhiên theo mẫu. Số công bố của~\cite{pham2025caaf} tính trên toàn tập kiểm thử của bài báo, "
        r"không tách theo số bác sĩ. Dấu --: không có cấu hình hoặc không được công bố.", size=r"\scriptsize", sep="2pt")
def rng(key, vals):  # noqa: E302
    S.num(key + ".min", min(vals))
    S.num(key + ".max", max(vals))
SRC2 = "per_patch_metrics.csv lọc theo n_readers trong patches.csv"
for g in ("4", "all"):
    for p in ("lat", "bc", "bn"):
        v = [D2("luna16", c, p, g)["dice"] - paper("luna16", c)[0] for c, _ in CFGS if paper("luna16", c)[0]]
        S.num(f"caaf.lech.{p}.{g}.tb", np.mean(v), 2, 1, True, SRC2)
        S.num(f"caaf.lech.{p}.{g}.min", min(v), 2, 1, True)
        S.num(f"caaf.lech.{p}.{g}.max", max(v), 2, 1, True)
        rng(f"caaf.{p}.luna16.{g}", [D2("luna16", c, p, g)["dice"] for c, _ in CFGS])
        if p != "bc":
            rng(f"caaf.{p}.lidc.{g}", [D2("lidc", c, p, g)["dice"] for c in LCF])
    v = [D2("lidc", c, "lat", g)["dice"] - paper("lidc", c)[0] for c in LCF if paper("lidc", c)[0]]
    S.num(f"caaf.lech.lidc.{g}.tb", np.mean(v), 2, 1, True, SRC2)
    S.num(f"caaf.lech.lidc.{g}.min", min(v), 2, 1, True)
    S.num(f"caaf.lech.lidc.{g}.max", max(v), 2, 1, True)
    rng(f"caaf.bc.khac.{g}", [D2("luna16", c, "bc", g)["dice"] for c, _ in CFGS if "hausdorff" not in c])
    rng(f"caaf.giao.{g}", [D2("luna16", c, "bc", g)["dice"] - D2("luna16", c, "bn", g)["dice"] for c, _ in CFGS])
    for p in ("lat", "bc", "bn"):
        S.num(f"caaf.hd.{p}.{g}", D2("luna16", "caaf_hausdorff", p, g)["dice"])
        assert max(CFGS, key=lambda c: D2("luna16", c[0], p, g)["dice"])[0] != "caaf_hausdorff"      # lời văn: CAAF + Hausdorff không đứng đầu trên LUNA16
S.int("caaf.lech.n", len([1 for c, _ in CFGS if paper("luna16", c)[0]]))
S.int("caaf.lech.nlidc", len([1 for c in LCF if paper("lidc", c)[0]]))
S.num("caaf.paper.hd", paper("luna16", "caaf_hausdorff")[0])
S.num("caaf.paper.lidc.hd", paper("lidc", "caaf_hausdorff")[0])
for (d, p), v in n4.items():
    S.int(f"caaf.n4.{d}.{p}", v)

rows = []
for i, (c, lab) in enumerate(CFGS):
    cells = [lab]
    for d in ("luna16", "lidc"):
        if c in sr[d]:
            r, a = D2(d, c, "bn"), D2(d, c, "bn", "all")
            cells += [pm(r["dice"], r["dice_std"]), num(r["sensitivity"]), num(r["pred_gt_ratio"], 3), num(a["dice"])]
        else:
            cells += ["--"] * 4
    rows.append(" & ".join(cells) + r"\\" + CACH(i))
q4 = {d: D2(d, "caaf_dice", "bn") for d in ("luna16", "lidc")}
G.table("tab_5_1b_caaf_benh_nhan", "Kết quả phục dựng khi chia tách biệt theo bệnh nhân", "tab:caaf-benh-nhan", "lcccccccc",
        r"& \multicolumn{4}{c}{\textbf{LUNA16}} & \multicolumn{4}{c}{\textbf{LIDC-IDRI}}\\" "\n" r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}" "\n"
        r"& \multicolumn{3}{c}{\textbf{Nốt 4/4}} & Toàn tập & \multicolumn{3}{c}{\textbf{Nốt 4/4}} & Toàn tập\\" "\n"
        r"\textbf{Cấu hình} & Dice (\%) & Sens. & Pred/GT & Dice & Dice (\%) & Sens. & Pred/GT & Dice\\", rows,
        rf"Trung bình (và độ lệch chuẩn của Dice) theo lát. Nhóm 4/4 gồm {q4['luna16']['n']} lát của {q4['luna16']['n_nod']} nốt trên LUNA16 và {q4['lidc']['n']} lát của {q4['lidc']['n_nod']} nốt trên LIDC-IDRI; "
        r"toàn tập là 1.200 lát. Sensitivity (Sens.) tính bằng \%. Ba cấu hình PCAM với mất mát biên không được huấn luyện trên LIDC-IDRI.", size=r"\scriptsize", sep="2pt")
for d in ("luna16", "lidc"):
    for g in ("4", "all"):
        r = {c: D2(d, c, "bn", g) for c, _ in CFGS if c in sr[d]}
        S.num(f"caaf.{d}.{g}.bien", max(x["dice"] for x in r.values()) - min(x["dice"] for x in r.values()))
        for c in ("caaf_dice", "caaf_hausdorff"):
            S.num(f"caaf.{d}.{g}.{c}", r[c]["dice"])
            S.num(f"caaf.{d}.{g}.{c}.tt", r[c]["pred_gt_ratio"], 3)
            S.num(f"caaf.{d}.{g}.{c}.sens", r[c]["sensitivity"], 1)
for g in ("4", "all"):
    v = np.array([N.so_2d("luna16", f"caaf_hausdorff_s{s}", g)["dice"] for s in (42, 7, 123)])
    S.num(f"caaf.seed.{g}.std", v.std(ddof=1), src="ba hạt giống 42, 7, 123")
    S.num(f"caaf.seed.{g}.bien", np.ptp(v))
    S.num(f"caaf.imp.{g}", N.so_2d("luna16", "caaf_hausdorff_s42__imp-karimi-aug-cos", g)["dice"], src="run imp-karimi-aug-cos")
assert abs(np.std([N.so_2d("luna16", f"caaf_hausdorff_s{s}", "all")["dice"] for s in (42, 7, 123)], ddof=1) - SV["luna16"]["seed_variance"]["std"]) < 1e-9

# CAAF so với PCAM và cấu hình cải tiến, mức bệnh nhân, Wilcoxon + Holm
lab, CP = dict(CFGS), {}
for g in ("4", "all"):
    for d, ls in (("luna16", ("dice", "sobel", "laplacian", "hausdorff")), ("lidc", ("dice",))):
        P = [(f"caaf_{x}", f"pcam_{x}") for x in ls]
        CP[g, d] = paired_family({n: N.bn_2d(d, f"{n}_s42", g) for p in P for n in p}, P, B, SEED)
        for t_ in CP[g, d]:
            S.test(f"cp.{g}.{d}.{t_['a'].split('_')[1]}", t_, "Wilcoxon theo bệnh nhân, Holm trong từng tập")
    IM = paired_family({"imp": N.bn_2d("luna16", "caaf_hausdorff_s42__imp-karimi-aug-cos", g), "hd": N.bn_2d("luna16", "caaf_hausdorff_s42", g), "se": N.bn_2d("luna16", "baseline_resunetpp_s42", g)},
                       [("imp", "hd"), ("imp", "se")], B, SEED)
    S.test(f"imp.{g}.hd", IM[0])
    S.test(f"imp.{g}.se", IM[1])
rows = []
for g, gl in (("4", "nốt 4/4"), ("all", "toàn tập")):
    for d, name in (("luna16", "LUNA16"), ("lidc", "LIDC-IDRI")):
        rows += group(f"{name}, {gl}: {CP[g, d][0]['n_patients']} bệnh nhân", 7, not rows)
        rows += [" & ".join([lab[t_["a"]].split("+ ")[1], num(t_["mean_a"]), num(t_["mean_b"]), num(t_["mean_diff"], 2, 1, True), ci(t_["diff_ci95"], 2, 1, True),
                             pval(t_["wilcoxon_p"], rel=False), pval(t_["wilcoxon_p_holm"], rel=False)]) + r"\\" for t_ in CP[g, d]]
G.table("tab_b_1b_caaf_pcam", "So sánh trộn chú ý thích nghi (CAAF) với trộn tĩnh (PCAM) theo bệnh nhân", "tab:b-caaf-pcam", "lcccccc",
        r"\textbf{Mất mát} & CAAF & PCAM & $\Delta$ & KTC 95\% & $p$ Wilcoxon & $p$ Holm\\", rows,
        r"Dice (\%) lấy trung bình theo lát, nốt rồi bệnh nhân. $\Delta$: điểm phần trăm, dương nghĩa là CAAF cao hơn. Hiệu chỉnh Holm trong từng tập dữ liệu và nhóm nốt.")

# ---------- Phụ lục B: CAAF-ResUNet ----------
MUC = {"1": "1/4", "2": "2/4", "3": "3/4", "4": r"\textbf{4/4}", "all": "Toàn tập"}
rows = [" & ".join([la] + [num(D2("luna16", c, p, g)["dice"]) for p in ("bn", "lat", "bc") for g in ("3", "4", "all")]) + r"\\" + CACH(i) for i, (c, la) in enumerate(CFGS)]
rows += [r"\midrule", " & ".join(["Số mẫu"] + [nghin(D2("luna16", "caaf_dice", p, g)["n"]) for p in ("bn", "lat", "bc") for g in ("3", "4", "all")]) + r"\\"]
G.table("tab_b_1d_caaf_dong_thuan_luna16", r"Dice theo lát (\%) trên LUNA16 theo số bác sĩ đồng thuận", "tab:b-caaf-dt-luna16", "lccccccccc",
        r"& \multicolumn{3}{c}{\textbf{Theo bệnh nhân}} & \multicolumn{3}{c}{\textbf{Theo lát}} & \multicolumn{3}{c}{\textbf{Cắt dịch tâm}}\\" "\n"
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}" "\n" r"\textbf{Cấu hình} & " + " & ".join([MUC[g] for g in ("3", "4", "all")] * 3) + r"\\", rows,
        r"LUNA16 chỉ gồm nốt có từ ba bác sĩ đánh dấu.", size=r"\scriptsize", sep="2pt")
GS = ("1", "2", "3", "4", "all")
rows = [" & ".join([la] + [num(D2("lidc", c, p, g)["dice"]) for p in ("bn", "lat") for g in GS]) + r"\\" for c, la in CFGS if c in LCF]
rows += [r"\midrule", " & ".join(["Số lát"] + [nghin(D2("lidc", "caaf_dice", p, g)["n"]) for p in ("bn", "lat") for g in GS]) + r"\\"]
G.table("tab_b_1e_caaf_dong_thuan_lidc", r"Dice theo lát (\%) trên LIDC-IDRI theo số bác sĩ đồng thuận", "tab:b-caaf-dt-lidc", "lcccccccccc",
        r"& \multicolumn{5}{c}{\textbf{Theo bệnh nhân}} & \multicolumn{5}{c}{\textbf{Theo lát}}\\" "\n" r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}" "\n"
        r"\textbf{Cấu hình} & " + " & ".join([MUC[g] for g in GS] * 2) + r"\\", rows, size=r"\scriptsize", sep="2pt")
rows = []
for i, (c, la) in enumerate(CFGS):
    rows.append(" & ".join([la] + [f(br[c][k]) for k in ("patient", "slice", "bcbic_rand") for f in (
        lambda x: pm(x["dice"], x["dice_std"], 1), lambda x: num(x["iou"], 1), lambda x: num(x["sensitivity"], 1), lambda x: num(x["pred_gt_ratio"]))]) + r"\\" + CACH(i))
G.table("tab_b_1_caaf_chi_so_phu", "Chỉ số của mười một cấu hình trên toàn tập kiểm thử LUNA16 theo ba giao thức dữ liệu", "tab:b-caaf-phu", "lcccccccccccc",
        r"& \multicolumn{4}{c}{\textbf{Theo bệnh nhân}} & \multicolumn{4}{c}{\textbf{Theo lát}} & \multicolumn{4}{c}{\textbf{Cắt dịch tâm}}\\" "\n"
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}" "\n" r"\textbf{Cấu hình} & " + " & ".join(["Dice & IoU & Sens. & P/G"] * 3) + r"\\", rows,
        r"Trung bình theo 1.200 mẫu, kèm độ lệch chuẩn của Dice. Dice, IoU và Sensitivity (Sens.) tính bằng \%, P/G là tỉ số diện tích Pred/GT. Cột ``Cắt dịch tâm'' chia ngẫu nhiên theo mẫu.", size=r"\tiny", sep="1pt")
rows = []
for c, la in CFGS:
    b = br[c]["bcbic_pat"]
    if b:
        a4 = N.so_2d("luna16", f"{c}_s42__bcbic-pat", "4")
        rows.append(" & ".join([la, num(a4["dice"]), pm(b["dice"], b["dice_std"]), num(b["sensitivity"]), num(b["pred_gt_ratio"], 3), num(D2("luna16", c, "bc")["dice"]), pm(br[c]["bcbic_rand"]["dice"], br[c]["bcbic_rand"]["dice_std"])]) + r"\\")
G.table("tab_b_1c_bcbic_benh_nhan", "Giao thức cắt dịch tâm khi chia theo bệnh nhân, đặt cạnh cách chia ngẫu nhiên theo mẫu", "tab:b-bcbic", "lcccccc",
        r"& \multicolumn{4}{c}{\textbf{Chia theo bệnh nhân}} & \multicolumn{2}{c}{\textbf{Chia theo mẫu}}\\" "\n" r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}" "\n"
        r"\textbf{Cấu hình} & Dice 4/4 & Dice toàn tập & Sens. & Pred/GT & Dice 4/4 & Dice toàn tập\\", rows,
        "Hai cách chia dùng cùng một bộ mẫu. Bốn cấu hình đại diện được huấn luyện thêm với cách chia theo bệnh nhân.", size=r"\scriptsize")

# ============================ 5.3 bộ phát hiện ============================
D24 = "D4 (bước 24)"
KD = {"val": DT["datasets"]["luna16_val"], "test": DT["datasets"]["luna16_test"], "t4": N.khoi_det("luna16", "test", "4"), "l4": N.khoi_det("lidc", "test", "4"), "lall": N.khoi_det("lidc", "test", "all")}
_kt = N.khoi_det("luna16", "test", "all", 200)
assert max(abs(_kt["runs"][d]["rules"][r]["cpm"] - KD["test"]["runs"][d]["rules"][r]["cpm"]) for d in _kt["runs"] for r in ("project", "luna16")) < 1e-12
def dval(ds, d, rule="project"):  # noqa: E302
    return KD[ds]["runs"][d]["rules"][rule], KD[ds]["bootstrap"][rule][d]
def dong_det(ds, dets=DETS):  # noqa: E302
    b = KD[ds]
    V = [dval(ds, d) for d in dets]
    p = {t_["a"]: t_ for t_ in b["wilcoxon"]["project"]}
    k5 = [False] * len(dets)
    dam = len(dets) > 1
    cols = [[num(v["cpm"], 2, 100) for v, _ in V], [ci(q["ci95"], 1, 100) for _, q in V], [num(q["delta"], 2, 100, True) if q["delta"] is not None else "--" for _, q in V]]
    marks = [best([100 * v["cpm"] for v, _ in V]) if dam else k5, k5, k5]
    for r in (1, 3, 5, 10):
        cols.append([num(v[f"recall@{r}"], 1, 100) for v, _ in V])
        marks.append(best([100 * v[f"recall@{r}"] for v, _ in V], nd=1) if dam else k5)
    for e in ("center_error_mm", "radius_error_mm"):
        cols.append([num(v[e]["mean"]) for v, _ in V])
        marks.append(best([v[e]["mean"] for v, _ in V], False) if dam else k5)
    cols.append([pval(p[d]["wilcoxon_p_holm"], rel=False) if d in p else "--" for d in dets])
    marks.append(k5)
    for d in dets:
        v, q = dval(ds, d)
        vl, ql = dval(ds, d, "luna16")
        k = f"d.{ds}.{d}"
        S.num(k + ".cpm", v["cpm"], 2, 100, src="ablation_scpm.json" if ds in ("val", "test") else "candidates.csv, nốt dưới 4 bác sĩ chuyển sang bỏ qua")
        S.put(k + ".cpm.ci", ci(q["ci95"], 2, 100), ci(q["ci95"], 2, 100, en=True))
        S.num(k + ".luna", vl["cpm"], 2, 100)
        S.int(k + ".trung", v["n_detected"])
        S.num(k + ".tam", v["center_error_mm"]["mean"])
        S.num(k + ".bk", v["radius_error_mm"]["mean"])
        for r in (1, 3, 5, 10):
            S.num(k + f".r{r}", v[f"recall@{r}"], 1, 100)
        if q["delta"] is not None:
            for rule, z in (("", q), (".luna", ql)):
                S.num(k + rule + ".dcpm", z["delta"], 2, 100, True)
                S.num(k + rule + ".dcpm.do", abs(z["delta"]), 2, 100)
                S.put(k + rule + ".dcpm.ci", ci(z["delta_ci95"], 2, 100, True), ci(z["delta_ci95"], 2, 100, True, True))
                S.put(k + rule + ".pboot", pval(z["p_boot_holm"]), pval(z["p_boot_holm"], True))
            S.test(k + ".w", p[d])
    S.int(f"d.{ds}.not", b["n_nodules"])
    S.int(f"d.{ds}.ca", b["n_scans"])
    return [" & ".join([d] + bold([c[i] for c in cols], [x[i] for x in marks])) + r"\\" for i, d in enumerate(dets)]
rows = []
for ds, name in (("val", "LUNA16, tập kiểm định, toàn tập"), ("t4", r"LUNA16, tập kiểm thử, \textbf{nốt 4/4}"), ("test", "LUNA16, tập kiểm thử, toàn tập"), ("l4", r"LIDC-IDRI, tập kiểm thử, \textbf{nốt 4/4}, D0 huấn luyện trên LIDC-IDRI")):
    rows += group(f"{name}: {KD[ds]['n_scans']} ca chụp, {KD[ds]['n_nodules']} nốt", 11, ds == "val")
    rows += dong_det(ds, DETS if ds[0] != "l" else ["D0"])
dong_det("lall", ["D0"])
G.table("tab_5_2_detector", "Kết quả của các bộ phát hiện trên dữ liệu nội bộ", "tab:detector", "lcccccccccc",
        r"& \multicolumn{3}{c}{\textbf{CPM (\%)}} & \multicolumn{4}{c}{\textbf{Recall@$K$ (\%)}} & \multicolumn{2}{c}{\textbf{Sai số (mm)}} & \textbf{$p$}\\" "\n"
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-8}\cmidrule(lr){9-10}" "\n" r"\textbf{Mã} & TB & KTC 95\% & $\Delta$ & 1 & 3 & 5 & 10 & tâm & b.kính & \textbf{Holm}\\", rows,
        r"CPM theo luật trúng của đề tài. Ở nhóm 4/4, nốt có ít hơn bốn bác sĩ được bỏ qua: không tính trúng và không phạt dương tính giả. Toàn tập LUNA16 gồm nốt có từ ba bác sĩ. "
        r"$\Delta$: chênh lệch CPM so với D0 (điểm \%). $p$~Holm: Wilcoxon theo bệnh nhân so với D0. Sai số tính trên các nốt trúng. Chữ đậm: giá trị tốt nhất trong nhóm.",
        size=r"\scriptsize", sep="2pt")
for ds in ("test", "t4"):
    S.num(f"d.{ds}.D424.luna", dval(ds, D24, "luna16")[0]["cpm"], 2, 100, src="D4 bước 24 mm")

T5 = DT["paper"]["table_5"]
FPS = [str(float(f)) for f in T5["fps"]]
H = [r"$\tfrac18$", r"$\tfrac14$", r"$\tfrac12$", "1", "2", "4", "8"]
sel = [(d, d + (", bước 64 mm" if d == "D4" else "")) for d in DETS] + [(D24, "D4, bước 24 mm")]
MT = {}
rows = group("Công bố, kiểm chứng chéo 10 phần", 9, True) + ["SCPM-Net & " + " & ".join(num(x, 1) for x in T5["sens"]) + rf" & {num(T5['cpm'])}\\"]
for ds, name in (("t4", rf"Đề tài, \textbf{{nốt 4/4}}: {KD['t4']['n_nodules']} nốt"), ("test", f"Đề tài, toàn tập: {KD['test']['n_nodules']} nốt có từ ba bác sĩ")):
    mat = MT[ds] = np.array([[100 * dval(ds, d, "luna16")[0]["sens_at_fps"][f] for f in FPS] + [100 * dval(ds, d, "luna16")[0]["cpm"]] for d, _ in sel])
    rows += group(name, 9)
    for i, (d, la) in enumerate(sel):
        c = [num(x, 1) for x in mat[i, :-1]] + [num(mat[i, -1])]
        rows.append(f"{la} & " + " & ".join(bold(c, [round(x, 2) == round(m_, 2) for x, m_ in zip(mat[i], mat.max(0))])) + r"\\")
tr_ = Trich("reports/detect/ablation_scpm.md")
S.int("scpm.train", tr_(r"khoảng (\d+) scan mỗi fold"), "ablation_scpm.md mục 5")
S.num("scpm.cpm", T5["cpm"], 1)
for ds in ("t4", "test"):                                    # lời văn: D3 cao hơn số công bố ở cả bảy mốc, chênh nhất ở 1/8
    d3p = MT[ds][DETS.index("D3"), :-1] - np.array(T5["sens"])
    assert (d3p > 0).all() and d3p.argmax() == 0
    S.num(f"d.{ds}.D3.hon18", d3p[0], 1)
G.table("tab_5_3_detector_bai_bao", r"Độ nhạy (\%) theo số dương tính giả mỗi ca, chấm bằng luật gốc của LUNA16", "tab:detector-bai-bao", "lcccccccc",
        r"\textbf{Bộ phát hiện} & \multicolumn{7}{c}{\textbf{Số dương tính giả mỗi ca (FP/ca)}} & \textbf{CPM}\\" "\n" r"\cmidrule(lr){2-8}" "\n & " + " & ".join(H) + r" & (\%)\\", rows,
        rf"Toàn tập tương ứng với tiêu chí chọn nốt của bài báo~\cite{{luo2022scpm}}; nhóm 4/4 là tập con chặt hơn. Điều kiện hai bên khác nhau: bài báo có khoảng {int(tr_(r'khoảng (\d+) scan mỗi fold'))} ca huấn luyện mỗi phần và bước cửa sổ 24~mm; "
        rf"đề tài chia cố định một lần với {DS['train']['n_scans']} ca huấn luyện, bước cửa sổ 64~mm trừ dòng cuối mỗi nhóm. Chữ đậm: giá trị cao nhất trong nhóm.", size=r"\scriptsize", sep="3pt")

rows = []
for ds, name in (("val", "LUNA16, tập kiểm định, toàn tập"), ("t4", "LUNA16, tập kiểm thử, nốt 4/4"), ("test", "LUNA16, tập kiểm thử, toàn tập")):
    b = KD[ds]
    rows += group(name, 7, ds == "val")
    for rule, rl in (("project", "Đề tài"), ("luna16", "LUNA16")):
        for i, t_ in enumerate(b["wilcoxon"][rule]):
            q = b["bootstrap"][rule][t_["a"]]
            rows.append(" & ".join([rl if i == 0 else "", t_["a"].replace("(bước 24)", "bước 24 mm") + " so với D0", num(q["delta"], 2, 100, True), ci(q["delta_ci95"], 2, 100, True),
                                    pval(q["p_boot_holm"], rel=False), num(t_["mean_diff"], 2, 1, True), pval(t_["wilcoxon_p_holm"], rel=False)]) + r"\\")
G.table("tab_b_2_detector_kiem_dinh", "Kiểm định các bộ phát hiện so với D0 theo hai luật chấm", "tab:b-detector", "llccccc",
        r"& & \multicolumn{3}{c}{\textbf{Bootstrap trên CPM}} & \multicolumn{2}{c}{\textbf{Wilcoxon theo bệnh nhân}}\\" "\n" r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}" "\n"
        r"\textbf{Luật} & \textbf{Phép so} & $\Delta$ & KTC 95\% & $p$ Holm & $\Delta$ & $p$ Holm\\", rows,
        r"Đơn vị điểm phần trăm. Kiểm định Wilcoxon chỉ gồm bệnh nhân có nốt, nên $\Delta$ khác nhẹ so với chênh lệch CPM. Ở nhóm 4/4, hai luật chấm cho kết quả gần như trùng nhau.", size=r"\scriptsize")
rows, prev = [], None
for x in DT["paper"]["tables_1_4"]:
    v = dval("test", x["matched"], "luna16")[0]["sens_at_fps"]
    mod = {"không SE, không CA": "CPM-Net, không có SE và tọa độ", "CPM-Net (SE + CA, gộp hai mức)": "CPM-Net đầy đủ", "Ours (SCPM-Net)": "SCPM-Net"}.get(x["module"], x["module"])
    mod = mod.replace("L_SIoU++ (SCPM-Net)", "SIoU++")
    tb = x["table"].replace("Table", "Bảng")
    rows.append(" & ".join([tb if tb != prev else "", mod, " / ".join(num(z, 1) for z in x["sens_at_1_2_8"]), x["matched"], " / ".join(num(v[f], 1, 100) for f in ("1.0", "2.0", "8.0"))]) + r"\\")
    prev = tb
G.table("tab_b_2b_doi_chieu", r"Độ nhạy (\%) tại 1 / 2 / 8 FP/ca: các bảng loại trừ của SCPM-Net và cấu hình gần nhất của đề tài", "tab:b-doi-chieu", "llclc",
        r"\multicolumn{3}{l}{\textbf{Bài báo}~\cite{luo2022scpm}} & \multicolumn{2}{l}{\textbf{Đề tài}}\\" "\n" r"\cmidrule(lr){1-3}\cmidrule(lr){4-5}" "\n" r"Bảng & Cấu hình & Độ nhạy & Mã & Độ nhạy\\", rows,
        "Tính trên toàn tập kiểm thử LUNA16. Hai bên dùng cách chia dữ liệu khác nhau, nên bảng chỉ có giá trị tham khảo.")

# ============================ 5.4 RGSN ============================
SETS = [("luna16_val", "LUNA16, tập kiểm định"), ("luna16_test", "LUNA16, tập kiểm thử"), ("lidc_test", "LIDC-IDRI, tập kiểm thử"),
        ("lidc_test_unseen", "LIDC-IDRI, bệnh nhân A0 chưa gặp khi huấn luyện")]
VAR = [("A0", "A0", "A0"), ("A0+stop (click)", "A0 + quy tắc dừng, chỉ có điểm bấm", "A0+stop|click|0.5"), ("A0+stop (bán kính)", "A0 + quy tắc dừng, có bán kính", "A0+stop|radius|0.5")]
def bang_stop(g, sets, name, caption, label, note):  # noqa: E302
    rows = []
    for ds, ten in sets:
        gg = "all" if ds == "luna16_val" else g
        x = N.khoi_click(ds, gg)
        ts = dict(zip([v[0] for v in VAR[1:]], paired_family({k: v["bn"].dice_3d for k, v in x.items()}, [(v[0], "A0") for v in VAR[1:]], B, SEED)))
        if gg == "all":                                       # đối chiếu với báo cáo đã kiểm toán
            for v, _, key in VAR:
                ref, ck_ = RG["baseline_3d"][ds][v], CK["splits"][ds]["summary"][key]
                assert abs(ref["dice_3d"]["mean"] - x[v]["bn"].dice_3d.mean()) < 1e-9 and abs(ck_["fp_slices"]["mean"] - x[v]["bn"].fp_slices.mean()) < 1e-9
                assert v == "A0" or abs(ts[v]["wilcoxon_p"] - ref["vs_A0"]["wilcoxon_p"]) < 1e-12
        rows += group(f"{ten}, {'toàn tập' if gg == 'all' else r'nốt 4/4'}: {len(x['A0']['nod'])} nốt, {len(x['A0']['bn'])} bệnh nhân", 7, not rows)
        for (v, la, _), on in zip(VAR, best([100 * x[v]["bn"].dice_3d.mean() for v, _, _ in VAR])):
            bn, t_ = x[v]["bn"], ts.get(v)
            q = mean_block(bn.dice_3d, B, SEED)
            rows.append(" & ".join([la, *bold([num(q["mean"], 2, 100)], [on]), ci(q["ci95"], 1, 100), num(t_["mean_diff"], 2, 1, True) if t_ else "--",
                                    num(bn.abs_rel_volume_err.mean(), 1, 100), num(bn.fp_slices.mean()), pval(t_["wilcoxon_p_holm"], rel=False) if t_ else "--"]) + r"\\")
            k = f"stop.{'all' if gg == 'all' else '4'}.{ds}.{ {'A0': 'a0', 'A0+stop (click)': 'click', 'A0+stop (bán kính)': 'bk'}[v]}"
            if k not in S.d:
                S.num(k, q["mean"], 2, 100, src="baseline_internal_click_eval.csv")
                S.num(k + ".dv", bn.abs_rel_volume_err.mean(), 1, 100)
                S.num(k + ".fp", bn.fp_slices.mean(), 2)
                S.int(k + ".n", len(bn))
                if t_:
                    S.test(k + ".d", t_, "Holm trong 2 phép so của tập")
    G.table(name, caption, label, "lcccccc", r"\textbf{Cấu hình} & \textbf{Dice 3D (\%)} & KTC 95\% & $\Delta$ & $|\Delta\mathcal{V}|$ (\%) & \textbf{Lát thừa} & $p$ Holm\\", rows, note, size=r"\scriptsize", sep="3pt")
bang_stop("4", SETS, "tab_5_4_dung_lan_truyen", r"Ảnh hưởng của quy tắc dừng lan truyền lên mặt nạ 3D của mô hình CAAF-ResUNet 2D (A0)", "tab:dung-lan-truyen",
          r"Trung bình theo bệnh nhân. $\Delta$: chênh lệch Dice 3D so với A0 (điểm \%). $|\Delta\mathcal{V}|$: sai số thể tích tuyệt đối tương đối. Bán kính có nhiễu mô phỏng theo sai số của bộ phát hiện. "
          r"Tập kiểm định giữ toàn tập vì được dùng để chọn hệ số $\delta$. Kết quả kiểm thử trên toàn tập nằm ở Bảng~\ref{tab:b-dung}.")
bang_stop("all", SETS[1:], "tab_b_3c_dung_toan_tap", "Quy tắc dừng lan truyền: kết quả kiểm thử trên toàn tập", "tab:b-dung", r"Cách tính như Bảng~\ref{tab:dung-lan-truyen}. Toàn tập LIDC-IDRI gồm cả nốt chỉ có một hoặc hai bác sĩ khoanh.")
S.num("stop.val75", CK["splits"]["luna16_val"]["summary"]["A0+stop|click|0.75"]["dice_3d"]["mean"], 2, 100)
S.num("stop.val100", CK["splits"]["luna16_val"]["summary"]["A0+stop|click|1"]["dice_3d"]["mean"], 2, 100)

LAD = [("A1", "2.5D ba lát, Fast-CAAF, khung cố định"), ("A2", "A1 + chuẩn hóa tỷ lệ"), ("A3", "A2 + tiên nghiệm Gauss"), ("A3-SE", "A3, thay PAM và CAM bằng SE"), ("A4", "A3 + cổng không gian"),
       ("A5", "A3 + nhãn mềm đa bác sĩ")]
L, sd_ = RG["ladder"], RG["a3_seeds"]
RT = {k: v.split("/")[1] for k, v in RUNS.items()}
def lad(a_, sp, mode, g):  # noqa: E302
    x = N.so_25("luna16", RT[a_], sp, mode, g)
    assert g != "all" or abs(x["dice_nodule_mean"] - L[a_][f"{sp}_{mode}"]["native"]["dice_nodule_mean"]) < 1e-9, (a_, sp, mode)
    return x["dice_nodule_mean"]
def bnA(a_, mode, g, nod):  # noqa: E302
    return N.bn_25("luna16", RT[a_], "test", "click" if a_ == "A1" else mode, g, nod)      # A1 không nhận bán kính nên chỉ có chế độ bấm
COT = [("val.guided", "val", "guided", "all"), ("val.click", "val", "click", "all"), ("4.guided", "test", "guided", "4"), ("4.click", "test", "click", "4"), ("all.guided", "test", "guided", "all"), ("all.click", "test", "click", "all")]
T55 = {a_: {k: None if a_ == "A1" and r[1] == "guided" else lad(a_, *r) for k, *r in COT} for a_, _ in LAD}
mk = {k: best([T55[a_][k] for a_, _ in LAD]) for k, *_ in COT}
rows = [" & ".join([a_, la] + bold([num(T55[a_][k]) for k, *_ in COT], [mk[k][i] for k, *_ in COT])) + r"\\" for i, (a_, la) in enumerate(LAD)]
SD = {k: np.array([N.so_25("luna16", f"a3_gauss_prior_s{s}", sp, mode, g)["dice_nodule_mean"] for s in (42, 7, 123)]) for k, sp, mode, g in COT}
for k, rk in (("val.guided", "val_guided"), ("val.click", "val_click"), ("all.guided", "test_guided"), ("all.click", "test_click")):
    assert abs(SD[k].mean() - sd_[rk]["mean"]) < 1e-9 and abs(SD[k].std(ddof=1) - sd_[rk]["std"]) < 1e-9
rows += [r"\midrule", "A3 & Ba hạt giống ngẫu nhiên & " + " & ".join(pm(SD[k].mean(), SD[k].std(ddof=1)) for k, *_ in COT) + r"\\"]
n25 = {g: N.so_25("luna16", RT["A3"], "test", "guided", g) for g in ("4", "all")}
G.table("tab_5_5_bac_thang", r"Dice theo nốt (\%) của các cấu hình RGSN-CAAFNet-2.5D trên LUNA16", "tab:bac-thang", "lLcccccc",
        r"& & \multicolumn{2}{c}{\textbf{Kiểm định, toàn tập}} & \multicolumn{2}{c}{\textbf{Kiểm thử, nốt 4/4}} & \multicolumn{2}{c}{\textbf{Kiểm thử, toàn tập}}\\" "\n" r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}" "\n"
        r"\textbf{Mã} & \textbf{Khác biệt} & " + " & ".join([r"có $\hat{r}$ & chỉ bấm"] * 3) + r"\\", rows,
        rf"Tính trên lưới ảnh gốc, chỉ gồm các lát có nốt: {L['A3']['val_guided']['native']['n_nodules']} nốt kiểm định; {n25['4']['n_nodules']} nốt 4/4 và {n25['all']['n_nodules']} nốt toàn tập kiểm thử. "
        r"Cấu hình được chọn theo tập kiểm định. Có $\hat{r}$: tâm và bán kính có nhiễu mô phỏng. Sáu dòng đầu dùng hạt giống 42. Thước đo này khác Dice 3D ở Bảng~\ref{tab:dung-lan-truyen}.", size=r"\scriptsize", sep="2pt")
for a_, _ in LAD:
    for k, *_ in COT:
        if T55[a_][k] is not None:
            S.num(f"rg.{a_}.{k}", T55[a_][k], src="per_patch_metrics.csv của RGSN, lọc num_raters")
for k, *_ in COT:
    S.put(f"rg.seed.{k}", pm(SD[k].mean(), SD[k].std(ddof=1)), pm(SD[k].mean(), SD[k].std(ddof=1)).replace(",", "."))
S.num("rg.seed.std", SD["val.guided"].std(ddof=1))
vg = [T55[a_]["val.guided"] for a_, _ in LAD[1:]]
S.num("rg.bien", max(vg) - min(vg))
S.int("rg.n4.not", n25["4"]["n_nodules"])
S.int("rg.n4.bn", n25["4"]["n_patients"])
# kiểm định A1, A2, A3: toàn tập lấy từ báo cáo đã kiểm toán, nhóm 4/4 tính cùng cách
TS4 = []
for mode in ("guided", "click"):
    for unit in ("nodule", "patient"):
        s = {a_: bnA(a_, mode, "4", unit == "nodule") for a_ in ("A1", "A2", "A3")}
        ref = [t_ for t_ in RG["tests"] if (t_["split"], t_["mode"], t_["unit_of_analysis"]) == ("test", mode, unit)]
        P = [(t_["a"], t_["b"]) for t_ in ref]
        chk = paired_family({a_: bnA(a_, mode, "all", unit == "nodule") for a_ in s}, P, 100, SEED)
        assert max(abs(x["wilcoxon_p"] - y["wilcoxon_p"]) for x, y in zip(chk, ref)) < 1e-12, (mode, unit)
        for t_ in paired_family(s, P, B, SEED):
            TS4.append({**t_, "split": "test4", "mode": mode, "unit_of_analysis": unit})
for t_ in RG["tests"] + TS4:
    S.test(f"rt.{t_['split']}.{t_['mode']}.{'not' if t_['unit_of_analysis'] == 'nodule' else 'bn'}.{t_['a']}-{t_['b']}", t_)
rows = [" & ".join([{"val": "Kiểm định", "test": "Kiểm thử, toàn tập", "test4": "Kiểm thử, 4/4"}[t_["split"]], {"guided": r"Có $\hat{r}$", "click": "Chỉ bấm"}[t_["mode"]],
                    {"nodule": "Nốt", "patient": "Bệnh nhân"}[t_["unit_of_analysis"]] + f" ({t_['n_used']})", f"{t_['a']} so với {t_['b']}", num(t_["mean_diff"], 2, 1, True), ci(t_["diff_ci95"], 2, 1, True),
                    pval(t_["wilcoxon_p"], rel=False), pval(t_["wilcoxon_p_holm"], rel=False)]) + r"\\" for t_ in RG["tests"] + TS4]
G.longtable("tab_b_3_rgsn_kiem_dinh", "Kiểm định Wilcoxon các bước A1, A2 và A3 trên LUNA16", "tab:b-rgsn", "llllcccc",
            r"\textbf{Tập} & \textbf{Đầu vào} & \textbf{Đơn vị ($n$)} & \textbf{Phép so} & $\Delta$ & KTC 95\% & $p$ thô & $p$ Holm\\", rows)
HY, rows = {}, []
for k, sp, g, name in (("val", "val", "all", "Tập kiểm định, toàn tập"), ("t4", "test", "4", "Tập kiểm thử, nốt 4/4"), ("test", "test", "all", "Tập kiểm thử, toàn tập")):
    HY[k] = paired_family({a_: N.bn_25("luna16", RT[a_], sp, "guided", g) for a_ in ("A3", "A3-SE", "A4", "A5")}, [(a_, "A3") for a_ in ("A3-SE", "A4", "A5")], B, SEED)
    assert g == "4" or abs(HY[k][0]["mean_b"] - L["A3"][f"{sp}_guided"]["native"]["dice_patient_mean"]) < 1e-6
    for t_ in HY[k]:
        S.test(f"hy.{k}.{t_['a']}", t_, "bệnh nhân, Holm trong 3 phép so")
    rows += group(f"{name}: {HY[k][0]['n_patients']} bệnh nhân", 5, not rows)
    rows += [" & ".join([f"{t_['a']} so với A3", num(t_["mean_diff"], 2, 1, True), ci(t_["diff_ci95"], 2, 1, True), pval(t_["wilcoxon_p"], rel=False), pval(t_["wilcoxon_p_holm"], rel=False)]) + r"\\" for t_ in HY[k]]
G.table("tab_b_3b_gia_thuyet", r"Kiểm định A3-SE, A4 và A5 so với A3 khi có bán kính, theo bệnh nhân", "tab:b-gia-thuyet", "lcccc",
        r"\textbf{Phép so} & $\Delta$ & KTC 95\% & $p$ Wilcoxon & $p$ Holm\\", rows, r"$\Delta$: chênh lệch Dice (điểm \%).")

BD = [("0-6", r"$<$ 6"), ("6-10", "6 đến dưới 10"), ("10-20", "10 đến dưới 20"), ("20-inf", r"$\ge$ 20")]
def bang_a3(g, name, caption, label, note):  # noqa: E302
    rows = []
    for d, ten in (("luna16", "LUNA16"), ("lidc", "LIDC-IDRI")):
        x = {m_: N.so_25(d, "a3_gauss_prior_s42", "test", m_, g) for m_ in ("guided", "click")}
        if g == "all":
            for m_ in x:
                ref = (L["A3"] if d == "luna16" else RG["lidc_a3"])[f"test_{m_}"]["native"]
                assert abs(ref["dice_nodule_mean"] - x[m_]["dice_nodule_mean"]) < 1e-9 and abs(ref["dice_patient_mean"] - x[m_]["dice_patient_mean"]) < 1e-9
        a, c = x["guided"], x["click"]
        rows += group(f"{ten}: {a['n_nodules']} nốt, {a['n_patients']} bệnh nhân", 5, d == "luna16")
        for f, la in (("dice_nodule_mean", r"Dice theo nốt (\%)"), ("dice_patient_mean", r"Dice theo bệnh nhân (\%)"), ("dice_global", r"Dice gộp toàn nhóm (\%)")):
            rows.append(f"{la} & & {num(a[f])} & {num(c[f])}" + rf" & {num(a[f] - c[f], 2, 1, True)}\\")
        rows.append(rf"Pred/GT & & {num(a['pred_gt_ratio'], 3)} & {num(c['pred_gt_ratio'], 3)} & \\")
        for k, b in BD:
            u, v = a["per_diameter_mm"][k], c["per_diameter_mm"][k]
            rows.append(rf"\quad Đường kính {b} mm & {u['n_nodules']} & {num(u['dice_nodule_mean'])} & {num(v['dice_nodule_mean'])} & {num(u['dice_nodule_mean'] - v['dice_nodule_mean'], 2, 1, True)}\\")
            S.int(f"a3.{g}.{d}.n.{k.split('-')[0]}", u["n_nodules"])
        for m_, r in x.items():
            for f, s_, nd in (("dice_nodule_mean", "not", 2), ("dice_patient_mean", "bn", 2), ("dice_global", "gop", 2), ("pred_gt_ratio", "tt", 3)):
                S.num(f"a3.{g}.{d}.{m_}.{s_}", r[f], nd)
            for k, _ in BD:
                S.num(f"a3.{g}.{d}.{m_}.{k.split('-')[0]}", r["per_diameter_mm"][k]["dice_nodule_mean"])
    G.table(name, caption, label, "lcccc", r"\textbf{Chỉ số} & \textbf{Số nốt} & \textbf{Có $\hat{r}$} & \textbf{Chỉ bấm} & \textbf{Chênh lệch}\\", rows, note, sep="5pt")
bang_a3("4", "tab_5_6_rgsn_lidc", "Kết quả của cấu hình A3 trên nốt 4/4 của hai tập kiểm thử nội bộ", "tab:rgsn-lidc", r"Các dòng theo đường kính là Dice theo nốt (\%). Mỗi tập dùng một mô hình huấn luyện riêng. Kết quả toàn tập nằm ở Bảng~\ref{tab:b-a3-toan-tap}.")
bang_a3("all", "tab_b_3d_a3_toan_tap", "Kết quả của cấu hình A3 trên toàn tập kiểm thử nội bộ", "tab:b-a3-toan-tap", r"Cách tính như Bảng~\ref{tab:rgsn-lidc}.")
LX = [("luna16", "LUNA16", ("3", "4", "all")), ("lidc", "LIDC-IDRI", GS)]
rows = []
for d, ten, gs in LX:
    rows += group(ten, 7, d == "luna16")
    for g in gs:
        a, c = (N.so_25(d, "a3_gauss_prior_s42", "test", m_, g) for m_ in ("guided", "click"))
        rows.append(" & ".join([MUC[g], str(a["n_nodules"]), str(a["n_patients"]), num(a["dice_nodule_mean"]), num(a["dice_patient_mean"]), num(c["dice_nodule_mean"]), num(c["dice_patient_mean"])]) + r"\\")
        S.num(f"a3.muc.{d}.{g}", a["dice_nodule_mean"])
G.table("tab_b_3e_a3_dong_thuan", r"Dice (\%) của cấu hình A3 theo số bác sĩ đồng thuận", "tab:b-a3-dong-thuan", "lcccccc",
        r"& & & \multicolumn{2}{c}{\textbf{Có $\hat{r}$}} & \multicolumn{2}{c}{\textbf{Chỉ bấm}}\\" "\n" r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}" "\n" r"\textbf{Mức đồng thuận} & Nốt & Bệnh nhân & Theo nốt & Theo bệnh nhân & Theo nốt & Theo bệnh nhân\\", rows, sep="4pt")

# RGSN và A0 + quy tắc dừng, cùng điểm bấm, Dice 3D
SEEN = {p.rsplit("_", 3)[0] for k in ("train", "val") for p in SP["luna16"][k]}
for g in ("4", "all"):
    ts = []
    for d, tap in (("luna16", "luna16_test"), ("lidc", "lidc_test"), ("lidc", "lidc_test_unseen")):
        r = N.click_rgsn(d, g).groupby(level=0).mean()
        s = N.khoi_click(tap, g)["A0+stop (click)"]["bn"].dice_3d
        r = r.reindex(s.index)
        assert r.notna().all()
        ts.append(paired_family({"RGSN": r, "A0+stop": s}, [("RGSN", "A0+stop")], B, SEED)[0])
        S.num(f"cl.{g}.{tap}.rgsn", 100 * r.mean(), src="internal_e2e/ghep.csv, det = click")
    for (tap, t_), p in zip(zip(("luna16_test", "lidc_test", "lidc_test_unseen"), ts), holm([t_["wilcoxon_p"] for t_ in ts])):
        S.test(f"cl.{g}.{tap}.d", {**t_, "wilcoxon_p_holm": p}, "Holm trong 3 tập")

# ---------- ghép nối hai giai đoạn nội bộ ----------
KS = (1, 3, 5, 10)
KN = {1: "Auto Top-1", 3: "Assisted Top-3", 5: "Assisted Top-5", 10: "Assisted Top-10"}
MO = {"S1": "D0 + v1.0.0", "S4": "D3 + v1.0.0", "S5": "D3 + RGSN", "S1-LIDC": "D0 + v1.0.0", "S5-LIDC": "D0 + RGSN"}
rows, GH = [], {}
for d, ten in (("luna16", "LUNA16"), ("lidc", r"LIDC-IDRI, D0 huấn luyện trên LIDC-IDRI")):
    for g in ("4", "all"):
        for k in KS:
            o = GH[d, g, k] = {h: N.ghep(d, h, k, g) for h in N.HT[d]}
            for h, v in o.items():
                m_ = v.groupby(level=0)[["dice", "miss"]].mean().mean()
                key = f"gh.{g}.{h}.k{k}"
                q = mean_block(v.dice.groupby(level=0).mean(), B, SEED)
                S.num(key + ".bn", m_.dice, 2, 100, src=f"internal_e2e/{d}/ghep.csv")
                S.put(key + ".ci", ci(q["ci95"], 2, 100), ci(q["ci95"], 2, 100, en=True))
                S.num(key + ".not", v.dice.mean(), 2, 100)
                S.num(key + ".sot", m_.miss, 1, 100)
                S.num(key + ".sotn", v.miss.mean(), 1, 100)
                S.num(key + ".trung", v.hit_dice.groupby(level=0).mean().mean(), 2, 100)
            for t_ in paired_family({h: v.dice.groupby(level=0).mean() for h, v in o.items()}, N.CAP[d], B, SEED):
                S.test(f"ght.{g}.{d}.k{k}.{t_['a']}-{t_['b']}", t_, "Holm trong từng tập và giao thức")
                GH[d, g, k, t_["a"], t_["b"]] = t_
    v = GH[d, "4", 1][list(N.HT[d])[0]]
    rows += group(f"{ten}: {len(v)} nốt, {v.index.get_level_values(0).nunique()} bệnh nhân", 14, d == "luna16")
    for h in N.HT[d]:
        cells = []
        for k in KS:
            f = lambda u: (100 * u.miss.groupby(level=0).mean().mean(), 100 * u.dice.groupby(level=0).mean().mean(), 100 * u.dice.mean())  # noqa: E731
            al = [f(GH[d, "4", k][x]) for x in N.HT[d]]
            me = f(GH[d, "4", k][h])
            cells += bold([num(me[0], 1), num(me[1]), num(me[2])], [round(me[0], 1) == min(round(x[0], 1) for x in al), round(me[1], 2) == max(round(x[1], 2) for x in al), round(me[2], 2) == max(round(x[2], 2) for x in al)])
        rows.append(f"{h[:2]} & {MO[h]} & " + " & ".join(cells) + r"\\")
HD = "".join(rf" & \multicolumn{{3}}{{c}}{{\textbf{{{KN[k]}}}}}" for k in KS)
G.table("tab_5_7a_ghep_noi_bo", r"Hệ thống ghép nối trên nốt 4/4 của tập kiểm thử nội bộ: tỷ lệ bỏ sót và Dice 3D (\%)", "tab:ghep-noi-bo", "llcccccccccccc",
        "&" + HD + r"\\" "\n" r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){12-14}" "\n" r"\textbf{Mã} & \textbf{Hệ thống}" + " & sót & BN & nốt" * 4 + r"\\", rows,
        r"v1.0.0 là CAAF-ResUNet 2D. Trên LIDC-IDRI, RGSN được huấn luyện bằng LIDC-IDRI; lời văn gọi hai hệ thống này là S1-LIDC và S5-LIDC. Nốt bị bỏ sót có Dice bằng 0. BN: Dice 3D trung bình theo bệnh nhân; nốt: trung bình theo nốt; tỷ lệ bỏ sót tính theo bệnh nhân. Chữ đậm: giá trị tốt nhất trong tập.", size=r"\scriptsize", sep="1pt")
rows = []
for d, ten in (("luna16", "LUNA16"), ("lidc", "LIDC-IDRI")):
    rows += group(ten, 8, d == "luna16")
    for k in KS:
        for i, (a, b) in enumerate(N.CAP[d]):
            c = []
            for g in ("4", "all"):
                t_ = GH[d, g, k, a, b]
                c += bold([num(t_["mean_diff"], 2, 1, True)], [t_["wilcoxon_p_holm"] < 0.05]) + [ci(t_["diff_ci95"], 2, 1, True), pval(t_["wilcoxon_p_holm"], rel=False)]
            rows.append(" & ".join([KN[k] if i == 0 else "", f"{a.replace('-LIDC', '')} so với {b.replace('-LIDC', '')}", *c]) + r"\\")
n_ = {(d, g): GH[d, g, 1][list(N.HT[d])[0]].index.get_level_values(0).nunique() for d in N.HT for g in ("4", "all")}
G.table("tab_b_3f_ghep_kiem_dinh", "Ghép nối nội bộ: chênh lệch Dice 3D theo bệnh nhân", "tab:b-ghep-kiem-dinh", "llcccccc",
        r"& & \multicolumn{3}{c}{\textbf{Nốt 4/4}} & \multicolumn{3}{c}{\textbf{Toàn tập}}\\" "\n" r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}" "\n" r"\textbf{Giao thức} & \textbf{Phép so} & $\Delta$ & KTC 95\% & $p$ Holm & $\Delta$ & KTC 95\% & $p$ Holm\\", rows,
        rf"Số bệnh nhân: {n_['luna16', '4']} và {n_['luna16', 'all']} trên LUNA16, {n_['lidc', '4']} và {n_['lidc', 'all']} trên LIDC-IDRI. $\Delta$ tính bằng điểm phần trăm; chữ đậm khi $p$~Holm $<0{{,}}05$. Hiệu chỉnh Holm trong từng tập, nhóm nốt và giao thức.", size=r"\scriptsize", sep="2pt")
rows = []
for d, ten, gs in LX:
    rows += group(ten, 10, d == "luna16")
    for h in N.HT[d]:
        for i, g in enumerate(gs):
            v = {k: N.ghep(d, h, k, g) for k in KS}
            rows.append(" & ".join([h if i == 0 else "", MUC[g]] + [z for k in KS for z in (num(v[k].miss.groupby(level=0).mean().mean(), 1, 100), num(v[k].dice.groupby(level=0).mean().mean(), 2, 100))]) + r"\\")
G.table("tab_b_3g_ghep_dong_thuan", r"Ghép nối nội bộ theo số bác sĩ đồng thuận: tỷ lệ bỏ sót và Dice 3D theo bệnh nhân (\%)", "tab:b-ghep-dong-thuan", "llcccccccc",
        "&" + "".join(rf" & \multicolumn{{2}}{{c}}{{\textbf{{{KN[k]}}}}}" for k in KS) + r"\\" "\n" r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}" "\n" r"\textbf{Mã} & \textbf{Nhóm}" + " & sót & Dice" * 4 + r"\\", rows, size=r"\scriptsize", sep="2pt")

# ---------- Bảng 5.7 ----------
def sec(p):  # noqa: E302
    return float(pd.read_csv(p / "train_log.csv").seconds.median())
def gpu(p):  # noqa: E302
    return json.loads((p / "env.json").read_text(encoding="utf-8"))
SEGM = [("SE", "ResUNet++ (SE)", LEXP / "luna16/baseline_resunetpp_s42"), ("A0", "CAAF-ResUNet 2D", LEXP / "luna16/caaf_hausdorff_s42"), ("A3-SE", "RGSN, A3-SE", REXP / RUNS["A3-SE"]),
        ("A3", "RGSN, A3", REXP / RUNS["A3"])]
rows = group(r"Phân đoạn (đơn vị xử lý: một lát $64\times64$)", 5, True)
for ma, la, p in SEGM:
    e = gpu(p)
    assert e["gpu"] == "NVIDIA L4"
    rows.append(rf"{la} & {num(e['params']['total'] / 1e6)} & {num(sec(p), 1)} & {num(ms[ma], 1) if ma in ms else '--'} & --\\")
    S.num(f"ep.{ma}", sec(p), 1, src="trung vị cột seconds, train_log.csv")
    S.num(f"ts.{ma}", e["params"]["total"] / 1e6)
rows += group(r"Phát hiện (đơn vị xử lý: một cửa sổ $96^3$)", 5)
for d in DETS:
    s_ = sec(DEXP / DRUN[d])
    det = {"D0": R16, "D3": R20}.get(d)
    rows.append(rf"{d} & {num(DENV[d]['n_params'] / 1e6)} & {num(s_, 1)} & {nghin(round(ms[d]))} & {num(np.mean([x['detect_s'] for x in det['runs']]) / 60, 1) if det else '--'}\\")
    S.num(f"ep.{d}", s_, 1)
G.table("tab_5_7_hieu_nang", "Chi phí huấn luyện và suy luận", "tab:hieu-nang", "lcccc",
        r"& \textbf{Tham số} & \textbf{Huấn luyện} & \textbf{Suy luận CPU} & \textbf{Quét một ca}\\" "\n" r"\textbf{Mô hình} & (triệu) & (giây/epoch) & (ms/đơn vị) & (phút)\\", rows,
        rf"Huấn luyện trên GPU NVIDIA L4, trung vị theo epoch; với bộ phát hiện, số này không gồm lần chấm CPM trên tập kiểm định sau mỗi bốn epoch. Suy luận bằng ONNX Runtime trên {CPU['may']}, trung vị. Thời gian quét là trung bình của hai ca NSCLC-Radiogenomics dùng để đo bộ nhớ.", sep="4pt")
S.num("ep.nhanh", sec(LEXP / "luna16/caaf_hausdorff_s42") / sec(REXP / RUNS["A3"]), 1)

# ============================ macro cho Tóm lược, Chương 1, 6 ============================
MACRO = [("CpmDba", dval("t4", "D3")[0]["cpm"], 2, 100, "D3, LUNA16 kiểm thử, nốt 4/4"), ("CpmToan", dval("test", "D3")[0]["cpm"], 2, 100, "ablation_scpm.json, D3, toàn tập"),
         ("DiceLuna", SD["4.guided"].mean(), 2, 1, "A3 ba hạt giống, nốt 4/4"), ("DiceLunaStd", SD["4.guided"].std(ddof=1), 2, 1, "như trên, độ lệch chuẩn"),
         ("DiceLidc", N.so_25("lidc", "a3_gauss_prior_s42", "test", "guided", "4")["dice_nodule_mean"], 2, 1, "A3 LIDC-IDRI, nốt 4/4"),
         ("TranKhuHoi", QC["lidc"]["all"]["mean"], 2, 1, "reports/rgsn/qc/lidc_qc.json"),
         ("NhanhCpu", TS["A0/A3"], 1, 1, "reports/app/cpu_latency_v2.0.0.json: A0/A3 theo từng vòng"),
         ("NhanhGpu", sec(LEXP / "luna16/caaf_hausdorff_s42") / sec(REXP / RUNS["A3"]), 1, 1, "train_log.csv: caaf_hausdorff_s42 / a3_gauss_prior_s42")]
G.write("so_lieu.tex", "".join(f"\\newcommand{{\\sl{n}}}{{{num(v, nd, k)}}}\\newcommand{{\\en{n}}}{{{num(v, nd, k, en=True)}}} % {src}\n" for n, v, nd, k, src in MACRO) + S.tex())
print(len(S.d), "khóa;", {n: num(v, nd, k) for n, v, nd, k, _ in MACRO})

if "--khong-hinh" not in sys.argv:
    import hinh_noi_bo  # noqa: F401
