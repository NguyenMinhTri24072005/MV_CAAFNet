"""Sinh hồ sơ của mọi mô hình trong hai registry từ bundle và báo cáo JSON đã kiểm toán, không gõ tay con số.

    uv run python -X utf8 tools/make_model_cards_v2.py

- Cặp `production` v2.0.0 (PLAN 20.3) có hồ sơ đầy đủ: `reports/app/MODEL_CARD_v2.0.0.md` và `reports/detect/DETECTOR_CARD_v2.0.0.md`, kèm bản ở
  `app/models/` để giao diện liên kết tới.
- Mô hình còn lại có hồ sơ ngắn `app/models/MODEL_CARD_<id>_v<version>.md`, đúng tên mà `evaluate_bundle` (G6) và giao diện tìm. Tệp viết tay
  `MODEL_CARD_v1.0.0.md` giữ nguyên. Ứng viên mới: thêm mục vào registry rồi chạy lại lệnh này, sau đó bổ sung phần nhận xét nếu cần.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SEG, DET = "caafseg-luna16-a3_gauss_prior", "caafdet-luna16-scpm_full_aug3d_cos"


def js(p: str) -> dict:
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def yml(p: str) -> dict:
    return yaml.safe_load((ROOT / p).read_text(encoding="utf-8"))


def n(x, d=2, k=1.0, sign=False) -> str:
    return "—" if x is None else f"{x * k:{'+' if sign else ''}.{d}f}".replace(".", ",").replace("-", "−")


def ci(c, d=2, k=1.0, sign=False) -> str:
    c = [c["low"], c["high"]] if isinstance(c, dict) else c
    return f"[{n(c[0], d, k, sign)}; {n(c[1], d, k, sign)}]"


def p(x) -> str:
    return "< 0,001" if x < 1e-3 else n(x, 4)


def entry(reg: str, id_: str) -> dict:
    return next(b for b in yml(reg)["bundles"] if b["id"] == id_ and b["version"] == "2.0.0")


WARN = ("> **Cảnh báo mục đích sử dụng:** Công cụ nghiên cứu / giảng dạy, **không phải thiết bị y tế**, không dùng cho chẩn đoán hay quyết định "
        "điều trị lâm sàng.")


def ngoai_vien_seg() -> str:
    """Tầng 3, S5 = D3 + mô hình này, Assisted Top-5, Dice 3D theo bệnh nhân (bỏ sót = 0)."""
    import csv
    r = js("reports/clinical/clinical_eval.json")["tier3"]
    f = lambda k: r[k]["protocols"]["assisted_top5"]  # noqa: E731
    d = lambda k, s="S5": n(f(k)["systems"][s]["dice_3d"]["mean"], 2, 100)  # noqa: E731
    t = lambda k: next(x for x in f(k)["tests"] if (x["a"], x["b"]) == ("S5", "S1"))  # noqa: E731
    with open(ROOT / "reports/clinical/targets.csv", encoding="utf-8") as fh:
        ba = {x["target_id"] for x in csv.DictReader(fh) if x["dataset"] == "lndb" and int(x["agr_level"]) == 3}
    bn: dict[str, list[float]] = {}
    with open(ROOT / "reports/clinical/tier3_runs.csv", encoding="utf-8") as fh:
        for x in csv.DictReader(fh):
            if (x["dataset"], x["system"], x["protocol"]) == ("lndb", "S5", "assisted_top5") and x["target_id"] in ba:
                bn.setdefault(x["patient_id"], []).append(float(x["dice_3d"]))
    m3 = sum(sum(v) / len(v) for v in bn.values()) / len(bn)
    return (f"khi ghép với D3 (hệ thống S5) ở giao thức Assisted Top-5, Dice 3D theo bệnh nhân trên LNDb là {n(m3, 2, 100)}% ở nhóm {len(ba)} nốt 3/3 bác sĩ và {d('lndb')}% trên toàn tập; "
            f"trên NSCLC-Radiogenomics là {d('nsclc')}%. So với hệ thống cơ sở S1, chênh lệch là {n(t('lndb')['mean_diff'], 2, 1, True)} điểm trên toàn tập LNDb (p Holm {p(t('lndb')['wilcoxon_p_holm'])}) "
            f"và {n(t('nsclc')['mean_diff'], 2, 1, True)} điểm trên NSCLC-Radiogenomics (p Holm {p(t('nsclc')['wilcoxon_p_holm'])}); ở nhóm 3/3 bác sĩ, chênh lệch cùng chiều nhưng chưa có ý nghĩa thống kê. ").rstrip() + " Nguồn: `reports/clinical/`."


def ngoai_vien_det() -> str:
    r = js("reports/clinical/clinical_eval.json")["tier1"]
    c = lambda k, d: n(r[k]["rules"]["project"]["detectors"][d]["cpm"], 2, 100)  # noqa: E731
    h = lambda k: next(x for x in r[k]["rules"]["project"]["tests"] if x["a"] == "D3")["wilcoxon_p_holm"]  # noqa: E731
    return (f"CPM của D3 là {c('lndb', 'D3')}% trên toàn bộ LNDb (D0: {c('lndb', 'D0')}%, p Holm {p(h('lndb'))}), {c('lndb_multi', 'D3')}% ở các ca LNDb có từ hai bác sĩ đọc "
            f"(D0: {c('lndb_multi', 'D0')}%, p Holm {p(h('lndb_multi'))}) và {c('nsclc', 'D3')}% trên NSCLC-Radiogenomics (D0: {c('nsclc', 'D0')}%, p Holm {p(h('nsclc'))}). "
            "Báo cáo niên luận lấy nốt 4/4 bác sĩ của LUNA16 làm nhóm chính, nên CPM nội bộ ở đó cao hơn bảng trên. Nguồn: `reports/clinical/`.")


def seg_card() -> str:
    b, r = yml(f"models/{SEG}/2.0.0/bundle.yaml"), entry("app/models/registry.yaml", SEG)
    a, hs, cpu = js("reports/rgsn/ablation_internal_25d.json"), js("reports/app/hotswap_rehearsal_v2.0.0.json"), js("reports/app/cpu_latency_v2.0.0.json")
    qc, rss = js("reports/rgsn/qc/luna16_qc.json")["roundtrip_dice_pct"]["all"], js("reports/detect/phase20_rss_v2.0.0.json")
    L, sd, li = a["ladder"], a["a3_seeds"], a["lidc_a3"]
    ms = {x["ma"]: x["ms_median"] for x in cpu["segment"]}
    K = [("val_guided", "Kiểm định, có bán kính"), ("val_click", "Kiểm định, chỉ bấm"), ("test_guided", "Kiểm thử, có bán kính"), ("test_click", "Kiểm thử, chỉ bấm")]
    t = [x for x in a["tests"] if x["split"] == "test" and x["unit_of_analysis"] == "patient"]
    par, dom = b["runtime"]["parity"], b["domain"]
    o = [f"# Model Card — `{SEG}@2.0.0` (`{r['stage']}`)", "", WARN, ">",
         "> **Giao thức báo cáo:** bảng nội bộ dưới đây tính trên toàn tập kiểm thử. Báo cáo niên luận lấy nốt 4/4 bác sĩ (nội bộ) và 3/3 bác sĩ (LNDb) làm nhóm chính, nên con số ở đó cao hơn.", ">",
         "> **Đánh giá ngoại viện:** " + ngoai_vien_seg(), "", "---", "", "## 1. Định danh và truy vết", "", "| Thuộc tính | Giá trị |", "|---|---|",
         f"| `id@version` | `{SEG}@2.0.0` |", f"| `stage` (`app/models/registry.yaml`) | **`{r['stage']}`** |", f"| `sha256` (của `SHA256SUMS`) | `{r['sha256']}` |",
         f"| Run nguồn | `experiments/{b['source_run']}` (`ckpt = {b['ckpt']}`, `seed = {b['model']['seed']}`) |", f"| `source_commit` | `{b['source_commit']}` |",
         "| Tập huấn luyện | LUNA16, nhãn đồng thuận từ LIDC-IDRI, chia tập theo bệnh nhân |",
         "| Kiến trúc | RGSN-CAAFNet-2.5D, cấu hình A3: ba lát CT cộng kênh tiên nghiệm Gauss; Fast-CAAF (khối SE ở tầng 64×64, khối AAF ở 32×32 và 16×16) |",
         f"| Giao diện | `interface_version = {b['interface']['interface_version']}`, đầu vào `[N, 4, 64, 64]`, `preproc_version = {b['preprocessing']['preproc_version']}`, "
         f"cửa sổ HU `{b['preprocessing']['hu_window']}` |",
         f"| Khung cắt | cạnh `clip({b['scale_norm']['alpha']:g}·r̂, {b['scale_norm']['l_min_mm']:g}, {b['scale_norm']['l_max_mm']:g})` mm, đưa về lưới 64×64 rồi khôi phục về lưới gốc |",
         f"| Hậu xử lý | ngưỡng {n(b['postprocessing']['threshold'], 1)}; dừng lan truyền theo dõi thành phần liên thông, δ = {n(b['postprocessing']['centroid_jump_factor'], 1)}; "
         "nửa bề dày tối đa 2·r̂ + 4 mm khi có bán kính, 20 mm khi không có |",
         f"| ONNX | opset {b['runtime']['onnx_opset']}; sai khác xác suất so với PyTorch tối đa {par['max_abs_diff']:.1e} trên {par['n_patches']} mảnh ảnh, trùng nhị phân {n(par['bin_agree'], 0, 100)}% |",
         f"| Giấy phép | {b['license']} |", "", "## 2. Vì sao cấu hình này lên `production`", "",
         "- A3 gồm đủ ba thành phần: 2.5D, chuẩn hóa tỷ lệ và tiên nghiệm Gauss. Khi có bán kính, A3 cao hơn A1 có ý nghĩa thống kê theo bệnh nhân trên cả tập kiểm định "
         "lẫn kiểm thử. A3 so với A2 chỉ đạt trên tập kiểm thử; A2 so với A1 chưa đạt trên tập nào. Cấu hình được chọn trên tập kiểm định.",
         f"- A3-SE, A4 và A5 có Dice cách A3 không quá {n(max(abs(L[x]['val_guided']['native']['dice_nodule_mean'] - L['A3']['val_guided']['native']['dice_nodule_mean']) for x in ('A3-SE', 'A4', 'A5')))} "
         f"điểm trên tập kiểm định, trong khi độ lệch chuẩn giữa ba hạt giống của A3 là {n(sd['val_guided']['std'])}. Dữ liệu hiện có không xếp hạng được bốn cấu hình này; "
         "A3 được giữ vì là phương án đơn giản hơn A4 và A5, đồng thời giữ khối chú ý thích nghi của mô hình gốc.", "",
         "## 3. Hiệu năng nội bộ", "", "Dice theo nốt (%) tính trên lưới ảnh gốc, chỉ gồm lát có nốt.", "",
         "| Tập LUNA16 | A1 | A2 | **A3** | A3, ba hạt giống |", "|---|---:|---:|---:|---:|"]
    o += [f"| {la} | {n(L['A1'][k]['native']['dice_nodule_mean']) if k in L['A1'] else '—'} | {n(L['A2'][k]['native']['dice_nodule_mean']) if k in L['A2'] else '—'} | "
          f"**{n(L['A3'][k]['native']['dice_nodule_mean'])}** | {n(sd[k]['mean'])} ± {n(sd[k]['std'])} |" for k, la in K]
    o += ["", "Kiểm định Wilcoxon theo bệnh nhân trên tập kiểm thử, hiệu chỉnh Holm:", "", "| Phép so | Đầu vào | Δ Dice (điểm %) | KTC 95% | p Holm |", "|---|---|---:|---|---:|"]
    o += [f"| {x['a']} so với {x['b']} | {'có bán kính' if x['mode'] == 'guided' else 'chỉ bấm'} | {n(x['mean_diff'], 2, 1, True)} | {ci(x['diff_ci95'], 2, 1, True)} | {p(x['wilcoxon_p_holm'])} |" for x in t]
    g = L["A3"]["test_guided"]["native"]
    o += ["", f"Dice theo bệnh nhân {n(g['dice_patient_mean'])}%, Dice gộp {n(g['dice_global'])}%, Pred/GT {n(g['pred_gt_ratio'], 3)} "
          f"({g['n_nodules']} nốt, {g['n_patients']} bệnh nhân, có bán kính).", "", "| Đường kính (mm) | Số nốt | Có bán kính | Chỉ bấm |", "|---|---:|---:|---:|"]
    c = L["A3"]["test_click"]["native"]["per_diameter_mm"]
    o += [f"| {la} | {g['per_diameter_mm'][k]['n_nodules']} | {n(g['per_diameter_mm'][k]['dice_nodule_mean'])} | {n(c[k]['dice_nodule_mean'])} |"
          for k, la in (("0-6", "< 6"), ("6-10", "6 – < 10"), ("10-20", "10 – < 20"), ("20-inf", "≥ 20"))]
    LG = li["test_guided"]["native"]["per_diameter_mm"]["20-inf"]
    o += ["", f"Cùng kiến trúc huấn luyện trên LIDC-IDRI (`caafseg-lidc-a3_gauss_prior@2.0.0`, `candidate`): {n(li['test_guided']['native']['dice_nodule_mean'])}% có bán kính, "
          f"{n(li['test_click']['native']['dice_nodule_mean'])}% chỉ bấm.", "",
          f"Giới hạn trên do bước chuẩn hóa tỷ lệ: mặt nạ chuẩn đi qua khung 64×64 rồi khôi phục cho Dice {n(qc['mean'])}% trên {qc['n']} nốt LUNA16.", "",
          "## 4. Chi phí chạy", "", f"- {n(ms['A3'], 1)} ms/lát so với {n(ms['A0'], 1)} ms/lát của bundle v1.0.0, đo cùng lượt trên một máy ({cpu['may']}).",
          f"- RAM đỉnh của tiến trình khi chạy đủ luồng phát hiện → phân đoạn với cặp v2.0.0: {n(max(s['peak_lifetime_mb'] for s in rss['stages']), 0)} MB "
          "(trần 2,2 GB = 2.252,8 MB), nguồn `reports/detect/phase20_rss_v2.0.0.json`.", "", "## 5. Thay nóng và khôi phục", "",
          f"Diễn tập trên máy chủ thật: {sum(x['ok'] for x in hs['checks'])}/{len(hs['checks'])} mục đạt, {hs['n_background_requests']} request nền, {hs['n_background_failed']} lỗi "
          "(`reports/app/hotswap_rehearsal_v2.0.0.md`). Để khôi phục v1.0.0: đổi chỗ `production` và `archived` trong `app/models/registry.yaml`, rồi gọi "
          "`POST /api/v1/admin/reload-registry` với mã quản trị.", "", "## 6. Miền áp dụng và hạn chế", "",
          f"- **Miền:** CT ngực lát ngang, độ dày và khoảng cách lát ≤ {n(dom['slice_thickness_mm'][1], 1)} mm, spacing trong mặt phẳng {n(dom['spacing_yx_mm'][0], 3)}–{n(dom['spacing_yx_mm'][1], 3)} mm, "
          f"đường kính nốt ≤ {dom['diameter_mm'][1]:g} mm. Ca ngoài miền được gắn cờ cảnh báo.",
          "- **Nên có bán kính:** Dice thường thấp hơn khi chỉ có điểm bấm (bảng ở mục 3). Riêng nốt ≥ 20 mm chỉ có "
          f"{g['per_diameter_mm']['20-inf']['n_nodules']} nốt ở LUNA16 và {LG['n_nodules']} nốt ở LIDC-IDRI, nên chưa kết luận được cho dải này.",
          "- **Dice theo lát có nốt không phải Dice 3D** của toàn luồng bấm chuột: nó không tính các lát dự đoán thừa ngoài phạm vi nốt.",
          "- **Số đo:** thể tích và đường kính tính từ mặt nạ có thể tái lập, nhưng chưa được kiểm định lâm sàng, không thay thế RECIST, Fleischner hay Lung-RADS.", ""]
    return "\n".join(o)


def det_card() -> str:
    b, r = yml(f"models/{DET}/2.0.0/bundle.yaml"), entry("app/models/registry_detect.yaml", DET)
    a, cpu, rss = js("reports/detect/ablation_scpm.json"), js("reports/app/cpu_latency_v2.0.0.json"), js("reports/detect/phase20_rss_v2.0.0.json")
    r1 = js("reports/detect/phase16_rss_v1.0.0.json")
    env = {k: js(f"experiments/detect/luna16/{v['run']}/env.json")["n_params"] for k, v in a["detectors"].items()}
    ms = {x["ma"]: x["ms_median"] for x in cpu["detect"]}
    D, par = ["D0", "D1", "D2", "D3", "D4"], b["runtime"]["parity"]
    o = [f"# Detector Card — `{DET}@2.0.0` (`{r['stage']}`, ký hiệu D3)", "", WARN, "", "---", "", "## 1. Định danh và truy vết", "", "| Thuộc tính | Giá trị |", "|---|---|",
         f"| `id@version` | `{DET}@2.0.0` |", f"| `stage` (`app/models/registry_detect.yaml`) | **`{r['stage']}`** |", f"| `sha256` (của `SHA256SUMS`) | `{r['sha256']}` |",
         f"| Run nguồn | `experiments/{b['source_run']}` (`ckpt = {b['ckpt']}`, `seed = {b['model']['seed']}`) |", f"| `source_commit` | `{b['source_commit']}` |",
         "| Tập huấn luyện | LUNA16, chia theo bệnh nhân (`data/splits/detect_luna16.json`) |",
         f"| Kiến trúc | Mạng chữ U 3D một giai đoạn biểu diễn nốt bằng hình cầu, kênh {'/'.join(map(str, b['model']['channels']))}, lưới đầu ra 24³ và 48³, SE 3D, bản đồ tọa độ, gộp giãn nở, "
         f"Re-Focal, SIoU++; {n(env['D3'] / 1e6)} triệu tham số |",
         f"| Đầu vào | cửa sổ `[1, {b['in_channels']}, 96, 96, 96]`, 1 mm đẳng hướng, bước trượt {b['sw_stride_cpu']} mm |",
         f"| Hậu xử lý | SIoU-NMS ngưỡng {n(b['nms_siou_thresh'], 1)}; ngưỡng điểm mặc định {n(b['default_score_thresh'], 3)}, lấy tại 1 dương tính giả mỗi ca trên tập kiểm định |",
         f"| ONNX | opset {b['runtime']['onnx_opset']}; sai khác xác suất tối đa {par['max_abs_prob']:.1e}, bán kính {par['max_abs_radius_mm']:.1e} mm; Top-{par['topk']} trùng {n(par['topk_match_frac'], 0, 100)}% |",
         f"| Giấy phép | {b['license']} |", "", "## 2. Quan hệ với D4 (cấu hình tương đương bài báo)", "",
         f"- **D4** (`caafdet-luna16-scpm_official@2.0.0`, `candidate`, {n(env['D4'] / 1e6)} triệu tham số) dựng theo khung mạng CPM-Net mà bài báo SCPM-Net dùng. D4 là mốc để đối chiếu với bài báo.",
         "- **D3** là cấu hình mở rộng của đề tài: giữ các thành phần của SCPM-Net (SE, bản đồ tọa độ, SAC, Re-Focal, SIoU++), đặt trên khung chữ U nhiều kênh hơn, thêm tăng cường dữ liệu 3D và lịch tốc độ học cosine.",
         "- Không được gọi D3 là bản tái lập SCPM-Net. Chênh lệch D3 − D4 là tác động gộp của khung mạng, tăng cường dữ liệu và lịch học, không quy cho riêng một yếu tố.", "",
         "## 3. Kết quả trên LUNA16", ""]
    for ds, la in (("luna16_val", "Tập kiểm định (dùng để chọn cấu hình)"), ("luna16_test", "Tập kiểm thử")):
        x = a["datasets"][ds]
        bs, w = x["bootstrap"]["project"], {t["a"]: t for t in x["wilcoxon"]["project"]}
        o += [f"### {la}: {x['n_scans']} ca, {x['n_nodules']} nốt", "",
              "| Mã | CPM (%) | KTC 95% | Δ so với D0 | KTC 95% của Δ | p Holm (bootstrap) | p Holm (Wilcoxon) | Recall@1 / 5 / 10 (%) | Sai số tâm / bán kính (mm) |", "|---|---:|---|---:|---|---:|---:|---|---|"]
        for d in D:
            v, q = x["runs"][d]["rules"]["project"], bs[d]
            m = "**" if d == "D3" else ""
            o.append(f"| {m}{d}{m} | {m}{n(v['cpm'], 2, 100)}{m} | {ci(q['ci95'], 2, 100)} | " + (f"{n(q['delta'], 2, 100, True)} | {ci(q['delta_ci95'], 2, 100, True)} | {p(q['p_boot_holm'])} | {p(w[d]['wilcoxon_p_holm'])}"
                     if d != "D0" else "— | — | — | —") + f" | {n(v['recall@1'], 1, 100)} / {n(v['recall@5'], 1, 100)} / {n(v['recall@10'], 1, 100)} | {n(v['center_error_mm']['mean'])} / {n(v['radius_error_mm']['mean'])} |")
        o.append("")
    T = a["datasets"]["luna16_test"]
    q, w = T["bootstrap"]["project"]["D3"], next(t for t in T["wilcoxon"]["project"] if t["a"] == "D3")
    ql = T["bootstrap"]["luna16"]
    o += ["**Cách đọc:**", "",
          "- D3 có CPM kiểm định cao nhất và hơn D0 có ý nghĩa thống kê trên tập này. Đây là căn cứ chọn D3 cho `production`.",
          f"- Trên tập kiểm thử, D3 vẫn cao nhất ({n(T['runs']['D3']['rules']['project']['cpm'], 2, 100)}%) và khoảng tin cậy 95% của chênh lệch so với D0 không chứa 0, "
          f"nhưng sau hiệu chỉnh Holm p = {p(q['p_boot_holm'])} (bootstrap) và {p(w['wilcoxon_p_holm'])} (Wilcoxon). **Chưa đạt ngưỡng 0,05**, nên không được viết là khác biệt có ý nghĩa thống kê.",
          f"- Theo luật chấm gốc của LUNA16: D3 {n(T['runs']['D3']['rules']['luna16']['cpm'], 2, 100)}% (Δ {n(ql['D3']['delta'], 2, 100, True)}, p Holm {p(ql['D3']['p_boot_holm'])}); "
          f"D4 {n(T['runs']['D4']['rules']['luna16']['cpm'], 2, 100)}% với bước 64 mm và {n(T['runs']['D4 (bước 24)']['rules']['luna16']['cpm'], 2, 100)}% với bước 24 mm; "
          f"SCPM-Net công bố {n(a['paper']['table_5']['cpm'], 1)}% với kiểm chứng chéo 10 phần, nên hai bên không cùng điều kiện.", "", "## 4. Chi phí chạy", "",
          f"- CPU: {n(ms['D3'], 0)} ms mỗi cửa sổ 96³, so với {n(ms['D0'], 0)} ms của D0 và {n(ms['D4'], 0)} ms của D4, đo cùng lượt trên một máy ({cpu['may']}).",
          f"- Quét một ca NSCLC-Radiogenomics: {' và '.join(n(x['detect_s'] / 60, 1) for x in rss['runs'])} phút, so với {' và '.join(n(x['detect_s'] / 60, 1) for x in r1['runs'])} phút của D0 trên cùng hai ca. "
          "**Đây là cái giá của D3**: người dùng chờ lâu hơn, nhưng giao diện vẫn thao tác được trong lúc quét.",
          f"- RAM đỉnh trong chặng phát hiện: {n(max(rss['peak_detect_stage_mb']), 0)} MB; đỉnh cả đời tiến trình {n(max(s['peak_lifetime_mb'] for s in rss['stages']), 0)} MB (trần 2.252,8 MB)." if "peak_detect_stage_mb" in rss else
          f"- RAM đỉnh cả đời tiến trình: {n(max(s['peak_lifetime_mb'] for s in rss['stages']), 0)} MB (trần 2.252,8 MB).", "", "## 5. Miền áp dụng và hạn chế", "",
          "- Kết quả là **gợi ý vị trí** để người đọc phim duyệt từng ứng viên, không phải kết luận có hay không có nốt.",
          "- LUNA16 chỉ gồm nốt từ 3 mm và lát ≤ 2,5 mm; nốt nhỏ hơn hoặc lát dày hơn nằm ngoài miền huấn luyện.",
          "- Mỗi cấu hình mới huấn luyện một hạt giống, nên chưa tách được dao động do khởi tạo.",
          "- Ngoại viện: " + ngoai_vien_det(),
          "- Khôi phục D0: đổi chỗ `production` và `archived` trong `app/models/registry_detect.yaml`, rồi gọi `POST /api/v1/admin/reload-detect-registry`.", ""]
    return "\n".join(o)


DATA = {"luna16": "LUNA16", "lidc": "LIDC-IDRI", "nsclc": "NSCLC-Radiogenomics"}
KIND = {f"eval_{s}_{m}_best": t for s in ("val", "test") for m, t in (("guided", "có bán kính"), ("click", "chỉ bấm"))}


def short_card(e: dict) -> str:
    """Hồ sơ ngắn của một mục registry: định danh, kết quả ghi trong `bundle.yaml`, kết quả ngoại viện nếu mô hình có trong báo cáo."""
    b, det = yml(f"models/{e['id']}/{e['version']}/bundle.yaml"), e.get("task") == "detect"
    m, par, cl = b["model"], b["runtime"]["parity"], js("reports/clinical/clinical_eval.json")
    key = next((k for k, v in cl["design"]["detectors" if det else "segmentors"].items() if v == [e["id"], e["version"]]), None)
    pre = b["preprocessing"]
    o = [f"# {'Detector' if det else 'Model'} Card — `{e['id']}@{e['version']}`", "", WARN, "", "## 1. Định danh và truy vết", "", "| Thuộc tính | Giá trị |", "|---|---|",
         f"| `id@version` | `{e['id']}@{e['version']}`; trạng thái xem `app/models/{'registry_detect' if det else 'registry'}.yaml` |",
         f"| `sha256` (của `SHA256SUMS`) | `{e['sha256']}` |", f"| Run nguồn | `experiments/{b['source_run']}` (`ckpt = {b['ckpt']}`, `seed = {m['seed']}`) |",
         f"| `source_commit` | `{b['source_commit']}` |", f"| Tập huấn luyện | {DATA[b['train_dataset']]}, chia theo bệnh nhân |"]
    if det:
        on = [n_ for k, n_ in (("se_3d", "SE 3D"), ("coord_maps", "bản đồ tọa độ"), ("dilated_fusion", "gộp giãn nở"), ("two_level_head", "hai lưới đầu ra")) if m.get(k)]
        net = "khung mạng CPM-Net" if m.get("arch") == "cpmnet" else "mạng chữ U 3D"
        o += [f"| Kiến trúc | {net}, kênh {'/'.join(map(str, m['channels']))}; {', '.join(on) if on else 'không có khối bổ sung'} |",
              f"| Đầu vào | cửa sổ `[1, {b['in_channels']}, 96, 96, 96]`, 1 mm đẳng hướng, bước trượt {b['sw_stride_cpu']} mm |"]
        parity = f"sai khác xác suất tối đa {par['max_abs_prob']:.1e}"
    else:
        attn = m.get("aaf_mode") if m["name"] == "caaf_resunet" else m.get("mid_attn")
        o += [f"| Kiến trúc | `{m['name']}`{f', chú ý `{attn}`' if attn else ''}; hàm mất mát `{m['loss']}` |",
              f"| Giao diện | `interface_version = {b['interface'].get('interface_version', 1)}`, cửa sổ HU `{pre['hu_window']}` |"]
        parity = f"sai khác xác suất tối đa {par['max_abs_diff']:.1e} trên {par['n_patches']} mảnh ảnh"
    o += [f"| ONNX | opset {b['runtime']['onnx_opset']}; {parity} |", f"| Giấy phép | {b['license']} |", "", "## 2. Kết quả đã ghi trong bundle", ""]
    if det:
        o += ["| Tập | Số ca | Số nốt | CPM (%) | KTC 95% | Recall@5 (%) |", "|---|---:|---:|---:|---|---:|"]
        o += [f"| {DATA[k.rsplit('_', 1)[0]]} {k.rsplit('_', 1)[1]} | {v['n_scans']} | {v['n_nodules']} | {n(v['cpm'], 2, 100)} | {ci(v['cpm_ci95'], 2, 100)} | {n(v['recall@5'], 1, 100)} |"
              for k, v in b["metrics"].items()]
    else:
        o += ["Dice tính trên từng lát có nốt, không phải Dice 3D của toàn luồng bấm chuột.", "",
              "| Tập | Số bệnh nhân | Dice theo bệnh nhân (%) | Dice gộp (%) |", "|---|---:|---:|---:|"]
        o += [f"| {DATA[v['dataset']]} {v['split']}{f', {KIND[k]}' if k in KIND else ''} | {v['n_patients']} | {n(v['dice_patient_mean'])} | {n(v['dice_global'])} |"
              for k, v in b["metrics"].items() if "dice_patient_mean" in v]
    if key:
        o += ["", "## 3. Kết quả ngoại viện", ""]
        if det:
            r = {k: cl["tier1"][k]["rules"]["project"]["detectors"][key] for k in ("lndb_multi", "nsclc")}
            o += [f"CPM {n(r['lndb_multi']['cpm'], 2, 100)}% trên các ca LNDb có từ hai bác sĩ đọc và {n(r['nsclc']['cpm'], 2, 100)}% trên NSCLC-Radiogenomics."]
        else:
            r = {k: cl["tier2"][k]["jitter"]["0"]["segmentors"][key]["dice_3d"] for k in ("lndb", "nsclc")}
            o += [f"Bấm đúng tâm nốt, Dice 3D theo bệnh nhân là {n(r['lndb']['mean'], 2, 100)}% {ci(r['lndb']['ci95'], 2, 100)} trên LNDb và "
                  f"{n(r['nsclc']['mean'], 2, 100)}% {ci(r['nsclc']['ci95'], 2, 100)} trên NSCLC-Radiogenomics."]
        o += ["", "Nguồn: `reports/clinical/clinical_eval.json`."]
    o += ["", f"## {4 if key else 3}. Miền áp dụng và hạn chế", ""]
    if det:
        o += ["- Kết quả là **gợi ý vị trí** để người đọc phim duyệt, không phải kết luận có hay không có nốt.",
              "- LUNA16 và LIDC-IDRI ở đây chỉ gồm nốt từ 3 mm và lát ≤ 2,5 mm; nốt nhỏ hơn hoặc lát dày hơn nằm ngoài miền huấn luyện."]
    else:
        dom = b["domain"]
        o += [f"- CT ngực lát ngang, lát ≤ {n(dom['slice_thickness_mm'][1], 1)} mm, spacing trong mặt phẳng {n(dom['spacing_yx_mm'][0], 3)}–{n(dom['spacing_yx_mm'][1], 3)} mm, "
              f"nốt ≤ {dom['diameter_mm'][1]:g} mm. Ca ngoài miền được gắn cờ cảnh báo.",
              "- Thể tích và đường kính tính từ mặt nạ chưa được kiểm định lâm sàng, không thay thế RECIST, Fleischner hay Lung-RADS."]
    return "\n".join(o + [""])


def main() -> int:
    s, d = seg_card(), det_card()
    out = [("reports/app/MODEL_CARD_v2.0.0.md", s), ("app/models/MODEL_CARD_v2.0.0.md", s), ("reports/detect/DETECTOR_CARD_v2.0.0.md", d),
           (f"app/models/MODEL_CARD_{DET}_v2.0.0.md", d)]
    full = {(SEG, "2.0.0"), (DET, "2.0.0"), ("caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos", "1.0.0")}
    out += [(f"app/models/MODEL_CARD_{e['id']}_v{e['version']}.md", short_card(e)) for r in ("registry", "registry_detect")
            for e in yml(f"app/models/{r}.yaml")["bundles"] if (e["id"], e["version"]) not in full]
    for path, text in out:
        (ROOT / path).write_text(text, encoding="utf-8", newline="\n")
        print("→", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
