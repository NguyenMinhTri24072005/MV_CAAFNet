"""Tính lại số của một bundle rồi đối chiếu với nơi đã công bố (PLAN 14.1): `evaluate_bundle --reproduce`. Không cần torch.

Ba phép đối chiếu: (1) `bundle.yaml` với `eval/*/results.json` đóng gói trong bundle; (2) `eval/*/results.json` với số tính lại từ bảng từng lát
hoặc từng ứng viên của run nguồn; (3) `clinical_eval.json` với số mà `evaluate_bundle` tính từ bảng ngoại viện. Dung sai 1e-9.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterator

import pandas as pd
import yaml

from caafseg.eval.evaluate_bundle import Clinical, PROTOCOL, checked_digest, internal_det

TOL = 1e-9
Row = tuple[str, str, float | None, float | None]            # (nơi công bố, đại lượng, số đã công bố, số tính lại)


def seg_rows(name: str, packed: dict[str, Any], listed: dict[str, Any], run_dir: Path) -> Iterator[Row]:
    got = {"dice_patch_mean": packed["metrics"]["dice"]["mean"], "dice_patient_mean": packed["summary"]["dice_patient_mean"],
           "dice_global": packed["summary"]["dice_global"], "n_patients": packed["summary"]["n_patients"]}
    yield from ((f"bundle.yaml, {name}", k, listed.get(k), v) for k, v in got.items())
    f, src = run_dir / "per_patch_metrics.csv", f"eval/{name}"
    if not f.is_file():
        yield src, "bảng từng lát của run nguồn", None, None
        return
    d = pd.read_csv(f)
    yield src, "Dice theo lát (%)", got["dice_patch_mean"], 100 * float(d["dice"].mean())
    yield src, "Dice theo bệnh nhân (%)", got["dice_patient_mean"], 100 * float(d.groupby("patient_id")["dice"].mean().mean())
    yield src, "số bệnh nhân", got["n_patients"], d["patient_id"].nunique()
    if "native" in packed:
        t = d.groupby("nodule_id")[["tp_native", "fp_native", "fn_native"]].sum()
        dice = 2 * t["tp_native"] / (2 * t["tp_native"] + t["fp_native"] + t["fn_native"])
        yield src, "Dice theo nốt, lưới gốc (%)", packed["native"]["dice_nodule_mean"], 100 * float(dice.mean())


def det_rows(name: str, packed: dict[str, Any], listed: dict[str, Any], run_dir: Path, data_dir: Path) -> Iterator[Row]:
    from src.rgsn.clinical_stats import compare_cpm

    m = packed["metrics"]
    yield from ((f"bundle.yaml, {name}", k, listed.get(k), m[k]) for k in ("cpm", "recall@5", "n_scans", "n_nodules"))
    pp = internal_det(run_dir, data_dir, want=None)
    if pp is None:
        yield f"eval/{name}", "bảng ứng viên của run nguồn", None, None
        return
    yield f"eval/{name}", "CPM", m["cpm"], compare_cpm({"x": pp}, "x", 0)["x"]["cpm"]
    yield f"eval/{name}", "số ca", m["n_scans"], sum(p["n_scans"] for p in pp.values())
    yield f"eval/{name}", "số nốt", m["n_nodules"], sum(len(p["gt_scores"]) for p in pp.values())


def clinical_rows(kind: str, label: str, partner: str, c: Clinical) -> Iterator[Row]:
    from src.rgsn.clinical_stats import compare_cpm

    r = c.report
    if kind == "det":
        k = c.key("det", label)
        for view, ds, readers in (("lndb", "lndb", 1), ("lndb_multi", "lndb", 2), ("nsclc", "nsclc", 1)):
            pub = r["tier1"][view]["rules"]["project"]["detectors"][k]
            yield f"clinical_eval.json, Tầng 1, {view}", "CPM", pub["cpm"], compare_cpm({"x": c.detections(label, ds, readers)}, "x", 0)["x"]["cpm"]
            yield f"clinical_eval.json, Tầng 1, {view}", "Recall@5 (%)", 100 * pub["recall@5"], c.recall_at(label, ds, 5, readers)
    else:
        k = c.key("seg", label)
        for ds in ("lndb", "nsclc"):
            for j, block in r["tier2"][ds]["jitter"].items():
                yield (f"clinical_eval.json, Tầng 2, {ds}, lệch {j} px", "Dice 3D (%)", 100 * block["segmentors"][k]["dice_3d"]["mean"],
                       100 * float(c.tier2(label, ds, int(j)).mean()))
    det, seg = (label, partner) if kind == "det" else (partner, label)
    s = c.system(det, seg)
    for ds, view in (("lndb", "all"), ("lndb_multi", "multi"), ("nsclc", "all")):
        pub = r["tier3"][ds]["protocols"][PROTOCOL]["systems"][s]
        for col, what in (("dice_3d", "Dice 3D ghép nối (%)"), ("miss", "tỷ lệ bỏ sót (%)")):
            p = pub[col]["mean"] if isinstance(pub[col], dict) else pub[col]
            yield f"clinical_eval.json, Tầng 3, {ds}", what, 100 * p, 100 * float(c.tier3(det, seg, ds.split("_")[0], col, view).mean())


def compare(rows: Iterator[Row]) -> list[dict[str, Any]]:
    out = []
    for source, what, old, new in rows:
        ok = old is not None and new is not None and math.isclose(float(old), float(new), rel_tol=TOL, abs_tol=TOL)
        out.append({"source": source, "quantity": what, "published": old, "recomputed": new, "match": ok})
    return out


def reproduce(kind: str, label: str, partner: str, clinical: Clinical, store: Path, exp_root: Path, data_dir: Path, out_dir: Path) -> int:
    bid, ver = label.split("@")
    folder = store / bid / ver
    digest = checked_digest(folder)
    meta = yaml.safe_load((folder / "bundle.yaml").read_text(encoding="utf-8"))
    run = exp_root / meta["source_run"]

    def rows() -> Iterator[Row]:
        for d in sorted((folder / "eval").iterdir()):
            packed = json.loads((d / "results.json").read_text(encoding="utf-8"))
            if kind == "seg":
                yield from seg_rows(d.name, packed, meta["metrics"].get(d.name, {}), run / d.name)
            else:
                listed = meta["metrics"].get(f"{packed['dataset']}_{packed['split']}", {})
                yield from det_rows(d.name, packed, listed, run / d.name, data_dir)
        yield from clinical_rows(kind, label, partner, clinical)

    got = compare(rows())
    bad = [r for r in got if not r["match"]]
    rep = {"kind": kind, "bundle": label, "sha256": digest, "partner": partner, "tolerance": TOL, "n_checks": len(got), "n_mismatch": len(bad),
           "passed": not bad, "checks": got}

    def f(v: Any) -> str:
        return "—" if v is None else str(v) if isinstance(v, int) else f"{float(v):.6f}".rstrip("0").rstrip(".").replace(".", ",")

    lines = [f"# Đối chiếu lại số của {label}", "",
             f"**{len(got) - len(bad)}/{len(got)} số khớp (dung sai {TOL:g}).** Ghép với `{partner}`. SHA-256 `{digest}`.", "",
             "| Nơi công bố | Đại lượng | Đã công bố | Tính lại | Khớp |", "|---|---|---:|---:|---|"]
    lines += [f"| {r['source']} | {r['quantity']} | {f(r['published'])} | {f(r['recomputed'])} | {'có' if r['match'] else '**KHÔNG**'} |" for r in got]
    out = out_dir / bid / ver
    out.mkdir(parents=True, exist_ok=True)
    (out / "reproduce.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    (out / "reproduce.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    for r in bad:
        print(f"KHÔNG KHỚP {r['source']} — {r['quantity']}: {r['published']} / {r['recomputed']}")
    print(f"{len(got) - len(bad)}/{len(got)} số khớp → {out / 'reproduce.md'}")
    return 0 if not bad else 1
