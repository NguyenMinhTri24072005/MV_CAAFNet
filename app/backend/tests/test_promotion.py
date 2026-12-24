"""Duyệt mô hình mới (SPECS §14.1–14.2, §13.3): sáu cổng G1–G6 của `evaluate_bundle` và bộ kiểm PR `validate_promotions`.

Dữ liệu giả lập nhỏ; hai test cuối dùng báo cáo ngoại viện thật nếu có trên máy (không có trên CI thì tự bỏ qua)."""
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from caafseg.bundle import BundleError, bundle_digest
from caafseg.eval import evaluate_bundle as E
from caafseg.eval import validate_promotions as V

REPO = Path(__file__).resolve().parents[3]
SEG, SEG_NEW = "seg-old@1.0.0", "seg-new@2.0.0"
DET, DET_NEW = "det-old@1.0.0", "det-new@2.0.0"
N = 30


def make_bundle(root: Path, label: str, parity: bool = True) -> Path:
    bid, ver = label.split("@")
    d = root / bid / ver
    d.mkdir(parents=True)
    (d / "bundle.yaml").write_text(yaml.safe_dump({"id": bid, "version": ver, "runtime": {"parity": {"passed": parity}}}), encoding="utf-8")
    (d / "model.onnx").write_bytes(label.encode())
    (d / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((d / n).read_bytes()).hexdigest()}  {n}\n" for n in ("bundle.yaml", "model.onnx")),
                                  encoding="utf-8")
    return d


def make_clinical(out: Path, seg_shift: float = 0.0, det_shift: float = 0.0) -> Path:
    """Hai tập, mỗi bệnh nhân một ca một nốt. `*_shift` cộng vào Dice / điểm của mô hình mới."""
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    cases, targets, t1, t2, t3 = [], [], [], [], []
    for ds in ("lndb", "nsclc"):
        for i in range(N):
            cid, tid, readers = f"{ds}{i:03d}", f"{ds}{i:03d}_f1", 1 + i % 3 if ds == "lndb" else 1
            base = float(rng.uniform(0.5, 0.8))
            cases.append((ds, cid, readers, 1, 0, ""))
            targets.append((ds, cid, readers, tid, 9.0, float(readers) if ds == "lndb" else None, 1))
            for k, shift in (("D0", 0.0), ("D1", det_shift)):
                t1 += [(ds, cid, readers, k, 1, 0.9 + shift, 4.0, "TP", "TP"), (ds, cid, readers, k, 2, 0.3, 4.0, "FP", "FP")]
            for k, shift in (("a", 0.0), ("b", seg_shift)):
                for j in (0, 3, 6):
                    t2.append((ds, cid, readers, tid, 9.0, k, j, 0, base + shift, 0.0, 0.0, 0.0, 0.0, 0.0))
            for k, shift in (("S1", 0.0), ("S2", seg_shift), ("S3", det_shift)):
                t3.append((ds, cid, readers, tid, 9.0, k, "assisted_top5", 1.0, 0.0, 1, 0.0, 4.0, base + shift, 0.0, 0.0, 0.0, 0.0, 0.0))
    met = ["dice_3d", "iou_3d", "abs_rel_volume_err", "abs_diam_2d_err_mm", "failure", "fp_slices"]
    for name, rows, cols in (
        ("cases", cases, ["dataset", "case_id", "n_readers", "n_targets", "n_ignored", "flags"]),
        ("targets", targets, ["dataset", "case_id", "n_readers", "target_id", "d_mm", "agr_level", "n_seg"]),
        ("tier1_candidates", t1, ["dataset", "case_id", "n_readers", "detector", "rank", "score", "r_mm", "status_project", "status_luna16"]),
        ("tier2_runs", t2, ["dataset", "patient_id", "n_readers", "target_id", "d_mm", "segmentor", "jitter_px", "rep", *met]),
        ("tier3_runs", t3, ["dataset", "patient_id", "n_readers", "target_id", "d_mm", "system", "protocol", "hit", "miss", "rank", "dist_mm",
                            "radius_mm", *met])):
        pd.DataFrame(rows, columns=cols).to_csv(out / f"{name}.csv", index=False)
    design = {"detectors": {"D0": DET.split("@"), "D1": DET_NEW.split("@")}, "segmentors": {"a": SEG.split("@"), "b": SEG_NEW.split("@")},
              "systems": {"S1": ["D0", "a"], "S2": ["D0", "b"], "S3": ["D1", "a"]}}
    (out / "clinical_eval.json").write_text(json.dumps({"design": design, "missing": []}), encoding="utf-8")
    return out


def internal_csv(path: Path, shift: float = 0.0) -> str:
    rng = np.random.default_rng(1)
    pd.DataFrame([(ds, f"p{i}", f"n{i}", rng.uniform(0.6, 0.8) + shift) for ds in ("luna16", "lidc") for i in range(N)],
                 columns=["dataset", "patient_id", "nodule_id", "dice_3d"]).to_csv(path, index=False)
    return str(path)


def internal_det(folder: Path, score: float) -> str:
    folder.mkdir()
    pd.DataFrame([(f"s{i}", f"p{i}", c, s) for i in range(N) for c, s in (("TP", score), ("FP", 0.3))],
                 columns=["scan_id", "patient_id", "status", "score"]).to_csv(folder / "candidates.csv", index=False)
    pd.DataFrame([(f"s{i}", f"p{i}", score) for i in range(N)], columns=["scan_id", "patient_id", "score"]).to_csv(folder / "per_nodule.csv", index=False)
    (folder / "results.json").write_text(json.dumps({"n_scans": N}), encoding="utf-8")
    return str(folder)


def run(tmp: Path, kind: str = "seg", seg_shift=0.0, det_shift=0.0, inner=0.0, ops=None, card=True, parity=True, n_boot=200):
    new = SEG_NEW if kind == "seg" else DET_NEW
    bundle = make_bundle(tmp / "store", new, parity)
    clin = E.Clinical(make_clinical(tmp / "clinical", seg_shift, det_shift))
    if kind == "seg":
        old_i, new_i = internal_csv(tmp / "old.csv"), internal_csv(tmp / "new.csv", inner)
    else:
        old_i, new_i = internal_det(tmp / "old", 0.9), internal_det(tmp / "new", 0.9 + inner)
    ops = {"segment_p95_s": 9.0, "peak_rss_mb": 1800.0, "max_detect_s": 200.0} if ops is None else ops
    c = tmp / "card.md"
    if card:
        c.write_text(new.replace("@", " "), encoding="utf-8")
    return E.evaluate(kind, new, SEG if kind == "seg" else DET, DET if kind == "seg" else SEG, clin, bundle, internal_new=new_i,
                      internal_old=old_i, ops=ops, model_card=c, n_boot=n_boot)


def failed(rep) -> list[str]:
    return [g for g in E.GATES if not rep["gates"][g]["passed"]]


@pytest.mark.parametrize("kind", ["seg", "det"])
def test_equal_model_passes_and_covers_every_required_check(tmp_path, kind):
    rep = run(tmp_path, kind)
    assert rep["passed"], failed(rep)
    assert {g: [c["name"] for c in rep["gates"][g]["checks"]] for g in E.GATES} == E.REQUIRED[kind]
    assert not any(c.get("better") for g in rep["gates"].values() for c in g["checks"])       # bằng nhau thì không được nói "tốt hơn"
    assert "không phép so nào" in E.render(rep)


@pytest.mark.parametrize("kw, gate", [
    ({"seg_shift": -0.02}, ["G2", "G3", "G4"]), ({"inner": -0.02}, ["G1"]), ({"parity": False}, ["G5"]), ({"card": False}, ["G6"]),
    ({"ops": {}}, ["G5"]), ({"ops": {"segment_p95_s": 15.1}}, ["G5"]),
])
def test_each_seg_gate_blocks_on_its_own(tmp_path, kw, gate):
    rep = run(tmp_path, **kw)
    assert failed(rep) == gate and not rep["passed"]
    assert "KHÔNG ĐẠT" in E.render(rep)


@pytest.mark.parametrize("ops, ok", [({"peak_rss_mb": 1800, "max_detect_s": 324}, True), ({"peak_rss_mb": 1800, "max_detect_s": 325}, False),
                                     ({"peak_rss_mb": 2300, "max_detect_s": 200}, False), ({"max_detect_s": 200}, False)])
def test_det_operating_limits(tmp_path, ops, ok):
    assert run(tmp_path, "det", ops=ops)["gates"]["G5"]["passed"] is ok


def test_det_worse_model_is_blocked(tmp_path):
    # điểm nốt thật tụt dưới điểm dương tính giả → CPM giảm; ghép nối cũng giảm
    rep = run(tmp_path, "det", det_shift=-0.7, inner=-0.7)
    assert {"G1", "G2", "G3"} <= set(failed(rep))


def test_small_drop_inside_margin_passes_but_better_needs_holm(tmp_path):
    rep = run(tmp_path, seg_shift=-0.005, inner=0.03)
    assert rep["passed"]
    better = {c["name"] for g in rep["gates"].values() for c in g["checks"] if c.get("better")}
    assert better == {"Dice 3D trên LUNA16 test", "Dice 3D trên LIDC-IDRI test"}


def test_mismatched_patients_never_pass(tmp_path):
    a = pd.Series([0.7, 0.8], index=["p1", "p2"])
    c = E.dice_check("x", a, a.rename({"p2": "p3"}), 50, 1)
    assert not c["passed"] and c["missing"]


def test_tampered_bundle_is_refused(tmp_path):
    d = make_bundle(tmp_path, SEG_NEW)
    (d / "model.onnx").write_bytes(b"khac")
    with pytest.raises(BundleError, match="model.onnx"):
        E.evaluate("seg", SEG_NEW, SEG, DET, E.Clinical(make_clinical(tmp_path / "c")), d, internal_new=None, internal_old=None, ops={}, model_card=None,
                   n_boot=50)


# ------------------------------------------------------------------ bộ kiểm PR
@pytest.fixture()
def models(tmp_path):
    """`app/models` giả với ứng viên phân đoạn đã đạt và được đưa lên production."""
    rep = run(tmp_path, n_boot=10000)
    m = tmp_path / "models"
    folder = m / "promotions" / "seg-new" / "2.0.0"
    folder.mkdir(parents=True)

    def entry(label, stage, sha="0" * 64, **kw):
        i, v = label.split("@")
        return {"id": i, "version": v, "uri": f"file://{i}/{v}", "sha256": sha, "stage": stage, **kw}

    def save(rep=rep, seg=None, det=None):
        from src.rgsn.clinical_stats import clean

        r = clean(rep)
        (folder / "promotion.json").write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
        (folder / "promotion_report.md").write_text(E.render(r), encoding="utf-8")
        seg = seg or [entry(SEG, "archived"), entry(SEG_NEW, "production", rep["sha256"])]
        det = det or [entry(DET, "production", task="detect")]
        for n, es in (("registry.yaml", seg), ("registry_detect.yaml", det)):
            (m / n).write_text(yaml.safe_dump({"bundles": es}), encoding="utf-8")
        return V.validate(m)

    save.dir, save.folder, save.rep, save.entry = m, folder, rep, entry
    return save


@pytest.fixture(autouse=True)
def _grandfather(monkeypatch):
    monkeypatch.setitem(V.GRANDFATHERED, ("det-old", "1.0.0"), "0" * 64)


def test_valid_promotion_passes(models):
    assert models() == []


def test_missing_report_blocks_both_registries(models):
    assert models() == []
    errs = models(det=[models.entry(DET, "archived", task="detect"), models.entry(DET_NEW, "production", "1" * 64, task="detect")])
    assert any("det-new@2.0.0: thiếu promotion.json" in e for e in errs)
    models()
    shutil.rmtree(models.dir / "promotions")
    assert any("seg-new@2.0.0: thiếu promotion.json" in e for e in V.validate(models.dir))


def test_staging_also_needs_a_report(models):
    errs = models(det=[models.entry(DET, "production", task="detect"), models.entry(DET_NEW, "staging", "1" * 64, task="detect")])
    assert any("det-new@2.0.0: thiếu promotion.json" in e for e in errs)


def edit(rep, fn):
    r = json.loads(json.dumps(rep, default=float))
    fn(r)
    return r


@pytest.mark.parametrize("fn, msg", [
    (lambda r: r.update(passed=False), "passed = False"),
    (lambda r: r["gates"]["G3"]["checks"][0].update(ci95=[-1.19, -0.37]), "G3 KHÔNG ĐẠT"),             # sửa cờ nhưng số vẫn xấu
    (lambda r: r["gates"]["G2"]["checks"].pop(), "G2 thiếu phép kiểm"),
    (lambda r: r["gates"]["G5"]["checks"][1].update(new=99.0), "G5 KHÔNG ĐẠT"),
    (lambda r: r["criteria"].update(margin_pt=-5.0), "criteria"),
    (lambda r: r.update(n_boot=100), "n_boot"),
    (lambda r: r.update(partner="la@1.0.0"), "không có trong registry"),
    (lambda r: r.pop("gates"), "sai cấu trúc"),
])
def test_doctored_reports_are_blocked(models, fn, msg):
    bad = edit(models.rep, fn)
    if "gates" not in bad:
        assert models() == []
        (models.folder / "promotion.json").write_text(json.dumps(bad), encoding="utf-8")
        errs = V.validate(models.dir)
    else:
        errs = models(bad)
    assert any(msg in e for e in errs), errs


def test_wrong_digest_hand_edited_markdown_and_extra_files_are_blocked(models):
    assert any("sha256" in e for e in models(seg=[models.entry(SEG, "archived"), models.entry(SEG_NEW, "production", "2" * 64)]))
    assert models() == []
    md = models.folder / "promotion_report.md"
    md.write_text(md.read_text(encoding="utf-8").replace("ĐẠT", "Rất tốt"), encoding="utf-8")
    (models.folder / "lndb_tung_not.csv").write_text("x", encoding="utf-8")
    errs = V.validate(models.dir)
    assert any("không khớp promotion.json" in e for e in errs) and any("lndb_tung_not.csv" in e for e in errs)


def test_two_production_entries_are_blocked(models):
    assert models(seg=[models.entry(SEG, "production"), models.entry(SEG_NEW, "production", models.rep["sha256"])])


def test_https_bundle_is_downloaded_and_hashed(tmp_path):
    d = make_bundle(tmp_path, SEG_NEW)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for p in d.iterdir():
            z.write(p, p.name)
    e = {"id": "seg-new", "version": "2.0.0", "uri": "https://example.test/b.zip", "sha256": bundle_digest(d)}

    def opener(url, timeout):
        return io.BytesIO(buf.getvalue())

    assert V.check_download(e, opener) == []
    assert "khác registry" in V.check_download({**e, "sha256": "0" * 64}, opener)[0]
    assert "không tải" in V.check_download(e, lambda u, timeout: io.BytesIO(b"khong phai zip"))[0]


def test_repo_registries_are_valid_and_workflow_runs_the_validator():
    assert V.validate(REPO / "app" / "models", download=False) == []
    wf = yaml.safe_load((REPO / ".github" / "workflows" / "model-validate.yml").read_text(encoding="utf-8"))
    assert wf["permissions"] == {"contents": "read"}
    assert "app/models/**" in wf[True]["pull_request"]["paths"]
    assert any("caafseg.eval.validate_promotions" in s.get("run", "") for s in wf["jobs"]["validate"]["steps"])


# ------------------------------------------------------------------ số thật
CLIN = REPO / "reports" / "clinical"
STORE = REPO / "models"
real = pytest.mark.skipif(not (CLIN / "tier3_runs.csv").is_file() or not (STORE / "caafseg-lidc-a3_gauss_prior").is_dir(),
                          reason="cần báo cáo ngoại viện từng ca và MODEL_STORE thật")
LIDC, PROD_SEG = "caafseg-lidc-a3_gauss_prior@2.0.0", "caafseg-luna16-a3_gauss_prior@2.0.0"
PROD_DET, D1 = "caafdet-luna16-scpm_full_aug3d_cos@2.0.0", "caafdet-luna16-scpm_se_coord_refocal@2.0.0"


@real
def test_rehearsal_lidc_model_is_blocked_by_g3_and_matches_published_numbers():
    """SPECS §14.4: G3 phải chặn; số của cặp production và khoảng tin cậy trùng `clinical_eval.json`."""
    i, v = LIDC.split("@")
    rep = E.evaluate("seg", LIDC, PROD_SEG, PROD_DET, E.Clinical(CLIN), STORE / i / v, internal_new=None, internal_old=None, ops={}, model_card=None)
    pub = json.loads((CLIN / "clinical_eval.json").read_text(encoding="utf-8"))
    assert not rep["gates"]["G3"]["passed"] and rep["gates"]["G2"]["passed"] and rep["gates"]["G4"]["passed"]
    for gate, ds in (("G3", "lndb"), ("G4", "nsclc")):
        c, p = rep["gates"][gate]["checks"][0], pub["tier3"][ds]["protocols"]["assisted_top5"]
        t = next(t for t in p["tests"] if (t["a"], t["b"]) == ("S6", "S5"))
        assert c["old"] == pytest.approx(100 * p["systems"]["S5"]["dice_3d"]["mean"], abs=1e-6)
        assert c["delta"] == pytest.approx(t["mean_diff"], abs=1e-6) and c["ci95"] == pytest.approx(t["diff_ci95"], abs=1e-6)
    for j, c in zip(("0", "6"), rep["gates"]["G2"]["checks"]):
        s = pub["tier2"]["lndb"]["jitter"][j]["segmentors"]
        assert (c["new"], c["old"]) == pytest.approx((100 * s["a3_lidc"]["dice_3d"]["mean"], 100 * s["a3_luna16"]["dice_3d"]["mean"]), abs=1e-6)


@real
def test_det_cpm_and_recall_match_published_numbers():
    clin, pub = E.Clinical(CLIN), json.loads((CLIN / "clinical_eval.json").read_text(encoding="utf-8"))
    for view, ds, readers in (("lndb_multi", "lndb", 2), ("nsclc", "nsclc", 1)):
        block = pub["tier1"][view]["rules"]["project"]["detectors"]
        c = E.cpm_check("x", clin.detections(D1, ds, readers), clin.detections(PROD_DET, ds, readers), 200, 2024)
        assert (c["new"], c["old"]) == pytest.approx((100 * block["D1"]["cpm"], 100 * block["D3"]["cpm"]), abs=1e-6)
        assert clin.recall_at(PROD_DET, ds, 5, readers) == pytest.approx(100 * block["D3"]["recall@5"], abs=1e-6)
