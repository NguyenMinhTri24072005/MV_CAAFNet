"""Phase 18B.5 — Báo cáo giao thức cắt dịch tâm BCBIC trên LUNA16 (SPECS §18B.5).

Công cụ hậu kiểm (ngoài hợp đồng notebook, không cần GPU hay torch), chỉ đọc `results.json` / `per_patch_metrics.csv`:

    uv run python -X utf8 tools/report_bcbic.py [--exp-root experiments] [--out-dir reports] [--ckpt last]

Với mỗi cấu hình trong 11 cấu hình LUNA16 (seed 42) đọc 4 run: `{cfg}_s42` (theo bệnh nhân, Phase 8), `{cfg}_s42__s1-slice`
(theo lát, Phase 18), `{cfg}_s42__bcbic-pat`, `{cfg}_s42__bcbic-rand` (Phase 18B), cạnh số của bài báo CAAF / [12].

Sinh `<out-dir>/compare_bcbic.md` và `<out-dir>/stats/bcbic_summary.json` (với `--ckpt best` thêm hậu tố `_best`):
- bảng 5 cột Dice; bảng IoU, Sensitivity, Pred/GT, số patch `Dice < 50`;
- Δ_leak = Dice(B-rand) − Dice(B-pat) cho các cấu hình có đủ hai run, theo patch, theo lát gốc (gom 10 bản `_cK`) và theo bệnh nhân;
- kiểm định ghép cặp chỉ ở mức lát gốc / bệnh nhân (giả định W7), Holm trong từng nhóm.

Checkpoint `__bcbic-*` không vào `app/models/registry.yaml`. Ngoại lệ duy nhất là 2 bundle trong `models_bench/` để chấm ngoại viện ở
PLAN 20.2b.
"""
from __future__ import annotations

import argparse
import json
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

from src.external_report import holm, patient_paired_test  # noqa: E402
from tools.compare_slice_vs_patient import (  # noqa: E402
    CONFIG_LABEL, CONFIG_ORDER, DASH, _d, _f, _metric, _ms, _p, _summary, _table, load_eval, paper_dice)

DATASET, SEED = "luna16", 42
PROTOCOLS = ("patient", "slice", "bcbic_pat", "bcbic_rand")
SUFFIX = {"patient": "", "slice": "__s1-slice", "bcbic_pat": "__bcbic-pat", "bcbic_rand": "__bcbic-rand"}
LABEL = {"patient": "Theo bệnh nhân (P8)", "slice": "Theo lát (P18)", "bcbic_pat": "B-pat", "bcbic_rand": "B-rand"}
UNITS = ("patch", "slice", "patient")
UNIT_LABEL = {"patch": "patch", "slice": "lát gốc", "patient": "bệnh nhân"}
# So sánh AAC thích nghi (CAAF) với PCAM tĩnh, cùng loss, trên cùng tập test B-rand
AAC_PAIRS = tuple((f"caaf_{x}", f"pcam_{x}") for x in ("dice", "sobel", "laplacian", "hausdorff"))
_CROP_RE = re.compile(r"_c\d+$")
ASSUMPTIONS = (
    ("W1", "Mỗi nốt lấy 1 lát chứa tâm annotation (`coordZ`); mặt nạ rỗng ở lát đó thì lấy lát gần nhất có mặt nạ."),
    ("W2", "Tâm gốc là tâm trong `annotations.csv` đổi sang voxel, không phải trọng tâm mặt nạ."),
    ("W3", "Độ lệch đều rời rạc trong `[-m, m]`, `m = 31 − r_px − 2`; nhận khi 100% mặt nạ nốt nằm trong khung."),
    ("W4", "10 độ lệch khác nhau cho mỗi lát, không ép có bản đúng tâm."),
    ("W5", "Mặt nạ đồng thuận ≥ 50% và tiền xử lý ảnh giữ nguyên như Phase 5."),
    ("W6", "Chia tập hai cách trên cùng dữ liệu: ngẫu nhiên theo mẫu (B-rand) và theo bệnh nhân (B-pat); test 1.200 mẫu."),
    ("W7", "Báo cáo theo patch, lát gốc và bệnh nhân; kiểm định ghép cặp chỉ ở mức lát gốc hoặc bệnh nhân."),
)


def source_slice(patch_id: str) -> str:
    """`<patient>_sNN_nNN_zNNN_cK` → `<patient>_sNN_nNN_zNNN` (lát gốc)."""
    return _CROP_RE.sub("", str(patch_id))


def unit_scores(pp: pd.DataFrame, unit: str) -> pd.Series:
    """Dice trong [0, 1] theo đơn vị thống kê; lát gốc và bệnh nhân lấy trung bình các patch của mình."""
    if unit == "patch":
        return pp.set_index("patch_id")["dice"].astype(float)
    key = pp["patient_id"].astype(str) if unit == "patient" else pp["patch_id"].map(source_slice)
    return pp.groupby(key.rename(unit))["dice"].mean().sort_index().astype(float)


def unit_block(pp: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    out = {}
    for u in UNITS:
        s = 100.0 * unit_scores(pp, u)
        out[u] = {"mean": float(s.mean()), "std": float(s.std(ddof=1)), "n": int(len(s))}
    return out


def leak_common(rand: pd.DataFrame, pat: pd.DataFrame) -> dict[str, Any] | None:
    """Hai mô hình trên đúng các patch có mặt trong cả hai tập test, gom về lát gốc / bệnh nhân rồi kiểm định (W7)."""
    ids = sorted(set(rand["patch_id"]) & set(pat["patch_id"]))
    if not ids:
        return None
    a, b = (d[d["patch_id"].isin(ids)] for d in (rand, pat))
    out: dict[str, Any] = {"n_patches": len(ids)}
    for u in ("slice", "patient"):
        out[u] = patient_paired_test(unit_scores(a, u), unit_scores(b, u))
        out[u]["unit_of_analysis"] = u
        out[u]["n_units"] = out[u].pop("n_patients")
    return out


def add_holm(tests: list[dict[str, Any]]) -> None:
    for t, p in zip(tests, holm([t["wilcoxon_p"] for t in tests])):
        t["wilcoxon_p_holm"] = p
        t["holm_family_size"] = len(tests)


def collect(exp_root: Path, ckpt: str = "last") -> dict[str, Any]:
    rows, evs = [], {}
    for cfg in CONFIG_ORDER:
        ev = {k: load_eval(exp_root / DATASET / f"{cfg}_s{SEED}{SUFFIX[k]}", ckpt) for k in PROTOCOLS}
        evs[cfg] = ev
        row: dict[str, Any] = {"config": cfg, "label": CONFIG_LABEL[cfg], "paper_dice": paper_dice(DATASET, cfg)}
        for k in PROTOCOLS:
            e = ev[k]
            if e is None:
                row[k] = None
                continue
            res = e["results"]
            mean, std = _metric(res, "dice")
            row[k] = {"run": f"{cfg}_s{SEED}{SUFFIX[k]}", "commit": e["commit"], "epoch": res["epoch"], "n": res["n"],
                      "dice": mean, "dice_std": std, "iou": _metric(res, "iou")[0], "sensitivity": _metric(res, "sensitivity")[0],
                      "pred_gt_ratio": _summary(res, "pred_gt_ratio"), "dice_lt_50": _summary(res, "dice_lt_50"),
                      "n_patients": _summary(res, "n_patients")}
            if k.startswith("bcbic"):
                row[k]["units"] = unit_block(e["per_patch"])
        rand, pat, ref = row["bcbic_rand"], row["bcbic_pat"], row["paper_dice"]
        row["gap_paper"] = {k: row[k]["dice"] - ref if row[k] and ref is not None else None for k in PROTOCOLS}
        row["leak"] = None
        if rand and pat:
            row["leak"] = {"delta": {u: rand["units"][u]["mean"] - pat["units"][u]["mean"] for u in UNITS},
                           "common_test": leak_common(ev["bcbic_rand"]["per_patch"], ev["bcbic_pat"]["per_patch"])}
        rows.append(row)
    for u in ("slice", "patient"):
        add_holm([r["leak"]["common_test"][u] for r in rows if r["leak"] and r["leak"]["common_test"]])

    aac: dict[str, list[dict[str, Any]]] = {u: [] for u in ("slice", "patient")}
    for a, b in AAC_PAIRS:
        ea, eb = evs[a]["bcbic_rand"], evs[b]["bcbic_rand"]
        if ea and eb:
            for u in aac:
                t = patient_paired_test(unit_scores(ea["per_patch"], u), unit_scores(eb["per_patch"], u))
                t["n_units"] = t.pop("n_patients")
                aac[u].append({"a": a, "b": b, **t, "unit_of_analysis": u})
    for tests in aac.values():
        add_holm(tests)
    return {"rows": rows, "aac_vs_pcam_bcbic_rand": aac, "summary": summarize(rows)}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def stat(vals):
        v = np.array([x for x in vals if x is not None], float)
        return {"n": int(len(v)), "mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())} if len(v) else None

    full = [r for r in rows if r["leak"]]
    out = {"n_configs": {k: sum(r[k] is not None for r in rows) for k in PROTOCOLS},
           "gap_paper": {k: stat([r["gap_paper"][k] for r in rows]) for k in PROTOCOLS},
           "delta_leak": {u: stat([r["leak"]["delta"][u] for r in full]) for u in UNITS},
           "pat_minus_patient": stat([r["bcbic_pat"]["dice"] - r["patient"]["dice"] for r in full if r["patient"]])}
    near = [r for r in full if r["paper_dice"] is not None]
    pat = sum(abs(r["gap_paper"]["bcbic_pat"]) < abs(r["gap_paper"]["bcbic_rand"]) for r in near)
    out["closer_to_paper"] = {"bcbic_pat": pat, "bcbic_rand": len(near) - pat} if near else None
    ranked = sorted((r for r in rows if r["bcbic_rand"]), key=lambda r: -r["bcbic_rand"]["dice"])
    out["rank_bcbic_rand"] = [r["config"] for r in ranked]
    return out


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------
def _cell(row: dict, k: str) -> str:
    return _ms(row[k]["dice"], row[k]["dice_std"]) if row[k] else DASH


def _rng(s: dict | None) -> str:
    return DASH if s is None else f"**{_d(s['mean'])}** điểm % (từ {_d(s['min'])} đến {_d(s['max'])}, n = {s['n']} cấu hình)"


def reading(s: dict[str, Any]) -> str:
    """Áp khung kết luận đã khóa ở SPECS §18B.5; câu chữ đi theo dấu của số liệu, không có con số gõ tay."""
    gr, gp, base = s["gap_paper"]["bcbic_rand"], s["gap_paper"]["bcbic_pat"], s["gap_paper"]["patient"]
    if not (gr and gp and base):
        return "Chưa đủ run để áp khung kết luận."
    if gr["mean"] >= 0:
        rand = "B-rand đạt và vượt mức bài báo"
    elif abs(gr["mean"]) < abs(base["mean"]):
        rand = "B-rand tiến gần mức bài báo hơn kết quả chia theo bệnh nhân"
    else:
        return ("Cả hai cách chia đều không tiến gần mức bài báo → theo khung đã khóa, nguyên nhân nằm ngoài giao thức dữ liệu.")
    text = (f"{rand} (chênh trung bình {_d(gr['mean'])} điểm %), còn B-pat chênh {_d(gp['mean'])} điểm % so với bài báo. Cùng dữ liệu, chỉ "
            f"đổi cách chia tập, Dice theo patch chênh trung bình {_d(s['delta_leak']['patch']['mean'])} điểm %. Theo khung đã khóa, "
            "**khoảng cách với bài báo chủ yếu do giao thức dữ liệu**.")
    if near := s.get("closer_to_paper"):
        text += (f" Trong {near['bcbic_pat'] + near['bcbic_rand']} cấu hình có đủ hai cách chia và có số của bài báo, số của bài báo nằm gần B-pat hơn ở "
                 f"{near['bcbic_pat']} cấu hình và gần B-rand hơn ở {near['bcbic_rand']} cấu hình. Vì vậy kết quả này cho thấy giao thức dữ liệu đủ sức tạo ra khoảng "
                 "cách, nhưng **không chứng minh** bài báo đã chia ngẫu nhiên theo mẫu.")
    if gr["mean"] > 0:
        text += (" B-rand cao hơn cả bài báo nên bản tái hiện này không trùng hoàn toàn với giao thức gốc: bài [12] không công bố mã, và "
                 "các giả định W1–W7 có thể khác lựa chọn của tác giả.")
    return text


def render_markdown(data: dict[str, Any], ckpt: str) -> str:
    rows, s = data["rows"], data["summary"]
    sizes = next((r for r in rows if r["leak"]), None)
    parts = [
        "# Giao thức cắt dịch tâm BCBIC trên LUNA16 (Phase 18B.5)",
        f"Sinh tự động bởi `tools/report_bcbic.py` lúc {time.strftime('%Y-%m-%d %H:%M')}, checkpoint `{ckpt}`, seed {SEED}, tập `test` 1.200 "
        f"mẫu. Đơn vị %, `±` là độ lệch chuẩn theo patch, `{DASH}` là không có run hoặc bài báo không công bố.",
        "**Các cột.** *Theo bệnh nhân* (Phase 8) là kết quả chính. *Theo lát* là Phase 18. *B-pat* và *B-rand* dùng cùng một bộ 11.820 mẫu "
        "BCBIC (1.182 nốt × 1 lát × 10 bản cắt), khác nhau duy nhất ở cách chia: theo bệnh nhân hoặc ngẫu nhiên theo mẫu như [12]. "
        "*Bài báo* là bài CAAF (Table 5–7); bốn dòng ResUNet++, PA, CA, PCAM + Dice trùng Table 2 của [12].",
        "## 1. Kết luận theo khung đã khóa trước khi chạy", reading(s),
        f"- Chênh so với bài báo: theo bệnh nhân {_rng(s['gap_paper']['patient'])}; theo lát {_rng(s['gap_paper']['slice'])}; "
        f"B-pat {_rng(s['gap_paper']['bcbic_pat'])}; B-rand {_rng(s['gap_paper']['bcbic_rand'])}.\n"
        f"- Δ_leak = B-rand − B-pat, theo patch: {_rng(s['delta_leak']['patch'])}.\n"
        f"- B-pat − *Theo bệnh nhân*: {_rng(s['pat_minus_patient'])}. Đây **không** phải ảnh hưởng của cách chia: test BCBIC chỉ gồm lát "
        "chứa tâm annotation, có thiết diện lớn và dễ hơn.",
        "## 2. Dice (%)",
        _table(["Cấu hình", *(LABEL[k] for k in PROTOCOLS), "Bài báo", "B-rand − bài báo", "Δ_leak (B-rand − B-pat)"],
               [[r["label"], *(_cell(r, k) for k in PROTOCOLS), _f(r["paper_dice"]), _d(r["gap_paper"]["bcbic_rand"]),
                 _d(r["leak"]["delta"]["patch"]) if r["leak"] else DASH] for r in rows]),
        f"B-pat chỉ chạy 4 cấu hình của đợt 1 (SPECS §18B.4); 7 cấu hình của đợt 2 chỉ có B-rand nên ô B-pat để `{DASH}`."]

    def extra(key: str, nd: int) -> list[list[str]]:
        return [[r["label"], *(_f((r[k] or {}).get(key), nd) for k in PROTOCOLS)] for r in rows]

    parts.append("## 3. Chỉ số phụ")
    for title, key, nd in (("IoU (%)", "iou", 2), ("Sensitivity (%)", "sensitivity", 2), ("Pred/GT", "pred_gt_ratio", 3),
                           ("Số patch có Dice < 50 (trên 1.200)", "dice_lt_50", 0)):
        parts.append(f"### {title}\n\n" + _table(["Cấu hình", *(LABEL[k] for k in PROTOCOLS)], extra(key, nd)))

    if sizes:
        n = {k: sizes[k]["units"] for k in ("bcbic_rand", "bcbic_pat")}
        parts.append("## 4. Δ_leak theo ba đơn vị thống kê\n\nCỡ mẫu test (patch / lát gốc / bệnh nhân): "
                     + "; ".join(f"{LABEL[k]} {' / '.join(str(n[k][u]['n']) for u in UNITS)}" for k in n) + ".")
        body = []
        for r in rows:
            if r["leak"]:
                for u in UNITS:
                    a, b = r["bcbic_rand"]["units"][u], r["bcbic_pat"]["units"][u]
                    body.append([r["label"] if u == "patch" else "", UNIT_LABEL[u], _ms(a["mean"], a["std"]), _ms(b["mean"], b["std"]),
                                 _d(r["leak"]["delta"][u])])
        parts.append(_table(["Cấu hình", "Đơn vị", "B-rand", "B-pat", "Δ_leak"], body))
        body, n_common = [], set()
        for r in rows:
            c = r["leak"] and r["leak"]["common_test"]
            if c:
                n_common.add(c["n_patches"])
                for u in ("slice", "patient"):
                    t = c[u]
                    body.append([r["label"] if u == "slice" else "", f"{UNIT_LABEL[u]} (n = {t['n_units']})", _f(t["mean_a"]), _f(t["mean_b"]),
                                 f"{_d(t['mean_diff'])} [{_d(t['diff_ci95'][0])}; {_d(t['diff_ci95'][1])}]", _p(t["wilcoxon_p"]),
                                 _p(t["wilcoxon_p_holm"])])
        if body:
            parts.append(f"### Ghép cặp trên đúng {'/'.join(map(str, sorted(n_common)))} mẫu có mặt trong cả hai tập test\n\nCùng một ảnh, mô hình B-rand đã "
                         "gặp các bản cắt khác của lát đó khi train, mô hình B-pat thì chưa.\n\n"
                         + _table(["Cấu hình", "Đơn vị", "Mô hình B-rand", "Mô hình B-pat", "Δ [KTC 95%]", "Wilcoxon p", "p Holm"], body))
    body = []
    for u in ("slice", "patient"):
        for t in data["aac_vs_pcam_bcbic_rand"][u]:
            body.append([f"{CONFIG_LABEL[t['a']]} vs {CONFIG_LABEL[t['b']]}", f"{UNIT_LABEL[u]} (n = {t['n_units']})",
                         f"{_d(t['mean_diff'])} [{_d(t['diff_ci95'][0])}; {_d(t['diff_ci95'][1])}]", _p(t["wilcoxon_p"]), _p(t["wilcoxon_p_holm"])])
    if body:
        parts.append("## 5. CAAF thích nghi và PCAM tĩnh trên B-rand\n\nCùng loss, cùng tập test. Dấu dương nghĩa là CAAF cao hơn.\n\n"
                     + _table(["So sánh", "Đơn vị", "Δ Dice [KTC 95%]", "Wilcoxon p", "p Holm"], body))
    parts += [
        "## 6. Giả định và giới hạn",
        "Đây là bản tái hiện theo mô tả của [12]; bài không công bố mã nguồn. Bảy giả định dưới đây được khóa trước khi dựng dữ liệu "
        "(commit `21fb3ce`) và không chỉnh theo kết quả test:\n\n" + "\n".join(f"- **{k}.** {v}" for k, v in ASSUMPTIONS),
        "- Mỗi cấu hình chỉ có 1 seed, nên chênh lệch vài phần mười điểm % giữa các cấu hình không đủ để xếp hạng mô hình.\n"
        "- Không mô phỏng bước huấn luyện hai giai đoạn 512×512 → 64×64 của [12], vì bài CAAF không nhắc tới.\n"
        "- Checkpoint `__bcbic-*` không vào `registry.yaml`, không dùng khởi tạo Phase 20. Hai bundle trong `models_bench/` chỉ để chấm "
        "ngoại viện ở PLAN 20.2b.",
        "[12] Lai, K.D.; Le, T.H.; Nguyen, T.T. *ResUNet Model Enhanced with Multiple Attention Mechanisms for Effective Pulmonary Nodule "
        "Segmentation in CT Images*. VNU J. Sci. Comput. Sci. Commun. Eng. 41(1), 2025, 1–29."]
    return "\n\n".join(parts) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Báo cáo giao thức BCBIC trên LUNA16 (SPECS §18B.5)")
    p.add_argument("--exp-root", default="experiments", help="Thư mục experiments/ (chứa luna16/)")
    p.add_argument("--out-dir", default="reports", help="Nơi ghi compare_bcbic.md và stats/bcbic_summary.json")
    p.add_argument("--ckpt", default="last", choices=("last", "best"), help="Checkpoint (bảng chính dùng last)")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    data, out, tag = collect(Path(a.exp_root), a.ckpt), Path(a.out_dir), "" if a.ckpt == "last" else f"_{a.ckpt}"
    if not data["summary"]["n_configs"]["bcbic_rand"]:
        print(f"LỖI: không thấy run __bcbic-rand nào có eval_test_{a.ckpt} dưới {a.exp_root}/{DATASET}", file=sys.stderr)
        return 1
    (out / "stats").mkdir(parents=True, exist_ok=True)
    md, js = out / f"compare_bcbic{tag}.md", out / "stats" / f"bcbic_summary{tag}.json"
    md.write_text(render_markdown(data, a.ckpt), encoding="utf-8")
    payload = {"ckpt": a.ckpt, "seed": SEED, "dataset": DATASET, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "assumptions": dict(ASSUMPTIONS), **data}
    js.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{data['summary']['n_configs']} → {md}, {js}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
