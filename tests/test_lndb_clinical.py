"""Đánh giá ngoại viện 20.2b (SPECS §20.7): bộ chuyển đổi LNDb, thống kê theo bệnh nhân và bộ chấm 3 tầng. 0 torch, 0 ONNX.

Dữ liệu `.mhd` + `trainNodules_gt.csv` giả lập biết trước đáp án. Detector giả trả danh sách ứng viên cố định; Segmentor giả là phép ngưỡng cường độ.
"""
from __future__ import annotations

import hashlib
import http.server
import json
import math
import sys
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "app" / "backend"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
sitk = pytest.importorskip("SimpleITK")
pytest.importorskip("pydicom")

from src.detect import froc  # noqa: E402
from src.rgsn import clinical_eval_suite as C  # noqa: E402
from src.rgsn import clinical_stats as S  # noqa: E402
from src.rgsn import lndb_adapter as L  # noqa: E402

FLOOR = 14.137166941154067
SHAPE, SPACING = (40, 150, 160), (1.0, 0.7, 0.7)          # (z, y, x)
LPS, FLIPPED = np.eye(3), np.diag([-1.0, -1.0, 1.0])
A = math.radians(10)
OBLIQUE = np.array([[1, 0, 0], [0, math.cos(A), -math.sin(A)], [0, math.sin(A), math.cos(A)]])


# ---------------------------------------------------------------------------
# LNDb giả lập
# ---------------------------------------------------------------------------
def ball(center, r):
    zz, yy, xx = np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij")
    return sum(((g - c) * s) ** 2 for g, c, s in zip((zz, yy, xx), center, SPACING)) <= r ** 2


def write_mhd(path: Path, arr: np.ndarray, direction) -> "sitk.Image":
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(SPACING[::-1])
    img.SetOrigin((-50.0, 20.0, -300.0))
    img.SetDirection([float(v) for v in np.asarray(direction).ravel()])
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(path))
    return img


NODULES = {1: ((20, 60, 50), 5.0), 2: ((12, 100, 110), 4.0), 3: ((30, 40, 120), 4.0), 4: ((8, 30, 30), 1.0)}


def make_lndb(work: Path, direction=LPS, lndb_id=7, n_readers=3) -> dict:
    """Ca 3 bác sĩ. Nốt 1: 3 bác sĩ (mỗi người đánh số khác nhau); nốt 2: 2 bác sĩ; nốt 3: 1 bác sĩ; nốt 4: < 3 mm; tổn thương 5: không phải nốt."""
    name = L.case_name(lndb_id)
    m = {k: ball(c, r) for k, (c, r) in NODULES.items()}
    hu = np.full(SHAPE, -800, np.int16)
    for v in m.values():
        hu[v] = 0
    hu[0, :60, :60] = -1000
    img = write_mhd(work / "ct" / f"{name}.mhd", hu, direction)
    small = ball(NODULES[1][0], 3.0)                      # bác sĩ 3 vẽ nốt 1 nhỏ hơn hẳn → đồng thuận 2/3 vẫn là quả cầu lớn
    labels = {1: [(m[1], 1), (m[2], 2), (m[4], 4)], 2: [(m[1], 3), (m[3], 1), (m[4], 2)], 3: [(small, 2), (m[2], 1)]}
    for rad, items in labels.items():
        lab = np.zeros(SHAPE, np.uint8)
        for mask, v in items:
            lab[mask] = v
        raw = work / "raw" / f"{name}_rad{rad}.mhd"
        write_mhd(raw, lab, direction)
        L.compact_mask(raw, work / "masks" / f"{name}_rad{rad}.npz")

    def world(k):
        z, y, x = NODULES[k][0] if k in NODULES else (25, 80, 80)
        return img.TransformContinuousIndexToPhysicalPoint((float(x), float(y), float(z)))

    vol = {k: 4 / 3 * math.pi * r ** 3 for k, (_, r) in NODULES.items()}
    rows = [("1,2,3", "1,3,2", 1, 3, 1, vol[1]), ("1,3", "2,1", 2, 2, 1, vol[2]), ("2", "1", 3, 1, 1, vol[3]),
            ("1,2", "4,2", 4, 2, 1, FLOOR), ("3", "9", 5, 0, 0, FLOOR)]
    (work / "csv").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"LNDbID": lndb_id, "RadID": r, "RadFindingID": f, "FindingID": i, **dict(zip("xyz", world(i))), "AgrLevel": a, "Nodule": n,
                   "Volume": v, "Text": 5} for r, f, i, a, n, v in rows]).to_csv(work / "csv" / "trainNodules_gt.csv", index=False)
    pd.DataFrame({"LNDbID": [lndb_id], "RadN": [n_readers]}).to_csv(work / "csv" / "trainCTs.csv", index=False)
    return {"masks": m, "img": img}


def load(work: Path) -> L.Case:
    f, n = L.read_labels(work / "csv")
    return L.load_case(work, 7, f, n[7])


# ---------------------------------------------------------------------------
# Quy tắc nhãn
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n,need", [(1, 1), (2, 2), (3, 2), (4, 2)])
def test_required_agreement(n, need):
    assert L.required_agreement(n) == need and need >= math.ceil(n / 2)


def test_classify_findings_rules(tmp_path):
    make_lndb(tmp_path)
    f, n = L.read_labels(tmp_path / "csv")
    assert n == {7: 3}
    assert dict(zip(f["finding_id"], f["reason"])) == {1: "target", 2: "target", 3: "low_agreement", 4: "lt_3mm", 5: "non_nodule"}
    assert f.set_index("finding_id").loc[1, "rad_finding_ids"] == (1, 3, 2)
    assert f.set_index("finding_id").loc[1, "d_vol_mm"] == pytest.approx(10.0)
    gt = pd.read_csv(tmp_path / "csv" / "trainNodules_gt.csv", dtype={"RadID": str, "RadFindingID": str})
    single = L.classify_findings(gt, {7: 1}).set_index("finding_id")["reason"]
    assert single[3] == "target"                          # ca chỉ có 1 bác sĩ đọc: 1 phiếu là đủ


def test_volume_floor_is_not_a_target():
    """LNDb ghi đúng 14,137 mm³ cho mọi nốt < 3 mm: `V ≥ 14,137` sẽ nhận nhầm, phải lớn hơn hẳn."""
    assert L.V_FLOOR_MM3 == pytest.approx(FLOOR, rel=1e-12)
    row = {"LNDbID": 1, "RadID": "1", "RadFindingID": "1", "FindingID": 1, "x": 0, "y": 0, "z": 0, "AgrLevel": 1, "Nodule": 1}
    roles = [L.classify_findings(pd.DataFrame([{**row, "Volume": v}]), {1: 1})["role"][0] for v in (FLOOR, FLOOR + 1e-6, 14.5)]
    assert roles == ["ignored", "ignored", "target"]


def test_zero_filled_raw_is_rejected(tmp_path):
    """Giải nén dở để lại .raw đủ dung lượng nhưng phần sau toàn 0: phải báo lỗi, không được chấm."""
    make_lndb(tmp_path)
    raw = next((tmp_path / "ct").glob("*.raw"))
    b = bytearray(raw.read_bytes())
    b[len(b) // 2:] = bytes(len(b) - len(b) // 2)
    raw.write_bytes(b)
    f, n = L.read_labels(tmp_path / "csv")
    with pytest.raises(ValueError, match="giải nén chưa trọn"):
        L.load_case(tmp_path, 7, f, n[7])


@pytest.mark.parametrize("direction", [LPS, FLIPPED, OBLIQUE], ids=["lps", "flipped", "oblique"])
def test_load_case_geometry(tmp_path, direction):
    """Mặt nạ đồng thuận nằm đúng chỗ trên lưới `Volume` với cả ảnh lật trục và ảnh nghiêng 10°."""
    from caafseg.eval.e2e_eval import gt_sphere_from_mask

    ref = make_lndb(tmp_path, direction)
    case = load(tmp_path)
    assert case.flags == (["oblique_snapped"] if direction is OBLIQUE else [])
    assert [t.target_id for t in case.targets] == ["LNDb-0007_f001", "LNDb-0007_f002"] and [t.n_seg for t in case.targets] == [3, 2]
    flip = (slice(None), slice(None, None, -1), slice(None, None, -1)) if direction is FLIPPED else (slice(None),) * 3
    for t, k in zip(case.targets, (1, 2)):
        full = np.zeros(SHAPE, np.uint8)
        full[tuple(slice(a, a + n) for a, n in zip(t.start, t.mask.shape))] = t.mask
        assert np.array_equal(full > 0, ref["masks"][k][flip])
        np.testing.assert_allclose(t.sphere, gt_sphere_from_mask(case.vol, full), atol=1e-6)
        assert np.all(case.vol.hu[full > 0] == 0)
    assert case.ignored.shape == (3, 4)
    np.testing.assert_allclose(sorted(case.ignored[:, 3]), [4.0, 5.0, 5.0])
    # khoảng cách giữa nốt đích và vùng bỏ qua (mm) không đổi khi đưa ảnh nghiêng về trục gần nhất
    want = np.linalg.norm((np.array(NODULES[1][0]) - NODULES[3][0]) * SPACING)
    assert np.linalg.norm(case.targets[0].sphere[:3] - case.ignored[0, :3]) == pytest.approx(want, abs=0.05)


def test_mask_geometry_mismatch_is_rejected(tmp_path):
    make_lndb(tmp_path)
    p = tmp_path / "masks" / "LNDb-0007_rad1.npz"
    with np.load(p) as z:
        d = dict(z)
    np.savez_compressed(p, **{**d, "origin": d["origin"] + 1.0})
    with pytest.raises(ValueError, match="hình học khác CT"):
        load(tmp_path)


# ---------------------------------------------------------------------------
# Tải và giải nén
# ---------------------------------------------------------------------------
class RangeHandler(http.server.BaseHTTPRequestHandler):
    files: dict[str, bytes] = {}
    log: list[str | None] = []

    def do_GET(self):
        body, rng = self.files[self.path], self.headers.get("Range")
        self.log.append(rng)
        start = int(rng.split("=")[1].rstrip("-")) if rng else 0
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(body) - start))
        self.end_headers()
        self.wfile.write(body[start:])

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    RangeHandler.files, RangeHandler.log = {}, []
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", RangeHandler
    srv.shutdown()


def test_download_resumes_and_checks_md5(tmp_path, server, monkeypatch):
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    url, h = server
    data = bytes(range(256)) * 400
    h.files["/f"] = data
    md5 = hashlib.md5(data).hexdigest()
    (tmp_path / "f.part").write_bytes(data[:1000])
    assert L.download(f"{url}/f", tmp_path / "f", len(data), md5).read_bytes() == data and h.log == ["bytes=1000-"]
    L.download(f"{url}/f", tmp_path / "f", len(data), md5)
    assert len(h.log) == 1                                # đã có tệp đúng MD5: không tải lại
    with pytest.raises(RuntimeError, match="MD5"):
        L.download(f"{url}/f", tmp_path / "g", len(data), "0" * 32, tries=2)
    assert not (tmp_path / "g").exists()


def test_prepare_from_archives(tmp_path, server, monkeypatch):
    """Toàn bộ đường tải → giải nén → nén thưa → đọc nhãn, dùng .zip giả dạng gói .rar."""
    url, h = server
    src = tmp_path / "src"
    make_lndb(src)
    packs = {"trainset_csv.zip": [src / "csv" / "trainNodules_gt.csv", src / "csv" / "trainCTs.csv"],
             "masks.rar": sorted((src / "raw").iterdir()), "data0.rar": sorted((src / "ct").iterdir())}
    files = {}
    for name, members in packs.items():
        with zipfile.ZipFile(tmp_path / name, "w") as zf:
            for m in members:
                zf.write(m, f"masks/{m.name}" if name == "masks.rar" else m.name)
        body = (tmp_path / name).read_bytes()
        h.files[f"/{name}"] = body
        files[name] = {"url": f"{url}/{name}", "size": len(body), "md5": hashlib.md5(body).hexdigest()}
    h.files["/api"] = json.dumps({"files": [{"key": k, "size": v["size"], "checksum": "md5:" + v["md5"], "links": {"self": v["url"]}}
                                            for k, v in files.items()]}).encode()
    monkeypatch.setattr(L, "MD5", {})
    monkeypatch.setattr(L, "N_MASKS", 3)
    monkeypatch.setattr(L, "record_files", lambda real=L.record_files: real(f"{url}/api"))
    unzip = [sys.executable, "-c", "import sys,zipfile;zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])"]
    monkeypatch.setattr(L, "extract_commands", lambda a, o: [[sys.executable, "-c", "raise SystemExit(3)"], [*unzip, str(a), str(o)]])
    work = tmp_path / "work"
    assert L.prepare(work, parts=[0]) == {"n_ct": 1, "n_masks": 3}
    n = len(h.log)
    assert L.prepare(work, parts=[0]) == {"n_ct": 1, "n_masks": 3} and len(h.log) == n    # có dấu _DONE_: không làm lại
    assert not list((work / "archives").iterdir()) and L.list_cases(work) == [7]
    assert len(load(work).targets) == 2


def test_truncated_raw_is_detected(tmp_path):
    make_lndb(tmp_path)
    assert L.incomplete_mhd(tmp_path / "ct") == []
    raw = next((tmp_path / "ct").glob("*.raw"))
    raw.write_bytes(raw.read_bytes()[:-10])
    assert L.incomplete_mhd(tmp_path / "ct") == ["LNDb-0007.mhd"]


# ---------------------------------------------------------------------------
# Thống kê
# ---------------------------------------------------------------------------
def random_pp(rng, n=25, multi=True, ties=False):
    def score(k):
        s = rng.random(k)
        return (np.round(s, 1) if ties else s).tolist()
    return {f"P{i:02d}": {"gt_scores": [None if rng.random() < 0.2 else v for v in score(rng.integers(0, 4) if multi else 1)],
                          "fp_scores": score(rng.integers(0, 30)), "n_scans": 1} for i in range(n)}


@pytest.mark.parametrize("ties", [False, True])
def test_cpm_draws_equal_froc_cpm(ties):
    rng = np.random.default_rng(1)
    pp = random_pp(rng, ties=ties)
    pids = sorted(pp)
    draws = S.patient_draws(len(pids), 60, 3)
    got = S.cpm_draws(pp, pids, draws, chunk=7)
    for d, v in zip(draws, got):
        gt = np.array([-np.inf if s is None else s for i in d for s in pp[pids[i]]["gt_scores"]])
        fp = np.array([s for i in d for s in pp[pids[i]]["fp_scores"]])
        assert v == pytest.approx(froc.cpm(gt, fp, len(d))[0], abs=1e-12)


@pytest.mark.parametrize("ties", [False, True])
def test_patient_cpm_mean_is_cpm_for_single_nodule(ties):
    for seed in range(20):
        pp = random_pp(np.random.default_rng(seed), multi=False, ties=ties)
        gt = np.array([-np.inf if p["gt_scores"][0] is None else p["gt_scores"][0] for p in pp.values()])
        fp = np.array([s for p in pp.values() for s in p["fp_scores"]])
        assert S.patient_cpm(pp).mean() == pytest.approx(froc.cpm(gt, fp, len(pp))[0], abs=1e-12)


def test_compare_cpm_is_paired():
    pp = random_pp(np.random.default_rng(5))
    out = S.compare_cpm({"D0": pp, "D1": json.loads(json.dumps(pp))}, "D0", 200, 1)
    assert out["D1"]["delta"] == 0 and out["D1"]["delta_ci95"] == [0.0, 0.0] and out["D1"]["p_boot"] == 1.0
    with pytest.raises(ValueError, match="cùng tập bệnh nhân"):
        S.compare_cpm({"D0": pp, "D1": {k: v for k, v in list(pp.items())[1:]}}, "D0", 10)


def test_paired_family_holm_and_all_ties():
    a = pd.Series(np.linspace(0.5, 0.9, 12), index=[f"P{i:02d}" for i in range(12)])
    out = S.paired_family({"a": a, "b": a - 0.05, "c": a.copy()}, [("a", "b"), ("a", "c"), ("a", "missing")], 200)
    assert [t["b"] for t in out] == ["b", "c"] and out[0]["mean_diff"] == pytest.approx(5.0)
    assert out[1]["wilcoxon_p"] == 1.0 and out[0]["wilcoxon_p_holm"] == pytest.approx(2 * out[0]["wilcoxon_p"])


# ---------------------------------------------------------------------------
# Bộ chấm 3 tầng
# ---------------------------------------------------------------------------
def threshold_model(kind: str):
    """Segmentor giả: xác suất = sigmoid(50·(x − 0,5)) của lát giữa; `v2` dùng khung 2.5D chuẩn hóa tỷ lệ + bám thành phần."""
    from caafseg.preprocess import Preprocessing, Preprocessing25D

    ch = 0 if kind == "v1" else 1

    def predict(x):
        return 1.0 / (1.0 + np.exp(-50.0 * (x[:, ch] - 0.5))), None

    base = dict(hu_floor=-1000, hu_window=(-1000, 400), pad_value_hu=-1000, patch_size=64, resample_mm=None, center_mode="3d")
    if kind == "v1":
        return predict, Preprocessing(**base), 0.5
    return predict, Preprocessing25D(**{**base, "hu_window": (-1000.0, 400.0)}, preproc_version=2, in_channels=4, scale_norm=True, prior=True), 0.5


@pytest.mark.parametrize("kind", ["v1", "v2"])
@pytest.mark.parametrize("radius", [None, 5.0, 14.0])
def test_segment_job_equals_full_volume(tmp_path, kind, radius):
    from caafseg.eval.click_eval import compare_masks
    from caafseg.segment import SegmentOptions, segment

    make_lndb(tmp_path)
    case, model = load(tmp_path), threshold_model(kind)
    for t in case.targets:
        c = np.round(np.array(t.start) + np.array(t.mask.shape) / 2).astype(int) + [1, -3, 2]
        full = np.zeros(SHAPE, np.uint8)
        full[tuple(slice(a, a + n) for a, n in zip(t.start, t.mask.shape))] = t.mask
        want = compare_masks(segment(case.vol, tuple(int(v) for v in c), model, SegmentOptions(radius_mm=radius)).mask, full, SPACING)
        got = C.segment_job(case.vol, t, c, radius, model)
        assert got == pytest.approx({k: want[k] for k in C.SEG_METRICS}, nan_ok=True) and got["dice_3d"] > 0.5


@pytest.fixture
def suite(tmp_path, monkeypatch):
    """LNDb giả (ca 7, 2 nốt đích + 3 vùng bỏ qua) chạy qua `run_detect` → `run_segment` → `build_report` với mô hình giả."""
    import caafseg.detect as D

    make_lndb(tmp_path)
    sources = C.lndb_sources(tmp_path)
    case = sources[0].load()
    t1, t2 = case.targets
    calls = {"detect": 0, "segment": 0}

    def cand(world, score, d=9.0):
        idx = case.vol.to_sitk_geometry().TransformPhysicalPointToContinuousIndex([float(v) for v in world])
        return SimpleNamespace(cid=0, zyx=[int(round(v)) for v in reversed(idx)], score=score, diameter_mm=d, world_xyz=[float(v) for v in world])

    far = t1.sphere[:3] + [0, 0, 15.0]
    lists = {"D0": [cand(far, 0.95), cand(t1.sphere[:3], 0.9), cand(case.ignored[0, :3], 0.8)],             # hạng 1 trượt; bỏ sót nốt 2
             "D3": [cand(t1.sphere[:3], 0.99), cand(t1.sphere[:3] + [2.5, 0, 0], 0.9), cand(t2.sphere[:3], 0.85)]}
    lists |= {"D1": lists["D0"], "D2": lists["D3"], "D4": lists["D3"]}

    def fake_detect(vol, bundle, min_score, max_candidates, pre):
        assert pre == "pre" and max_candidates == 100
        calls["detect"] += 1
        return SimpleNamespace(candidates=lists[bundle.name], flags=[], n_windows=1)

    monkeypatch.setattr(D, "detect", fake_detect)
    monkeypatch.setattr(D, "preprocess", lambda vol, b: "pre")
    real = C.segment_job
    monkeypatch.setattr(C, "segment_job", lambda *a: calls.__setitem__("segment", calls["segment"] + 1) or real(*a))
    dets = {k: SimpleNamespace(name=k, lung_box_version=1) for k in C.DETECTORS}
    segs = {k: threshold_model("v2" if k.startswith("a3") else "v1") for k in C.SEGMENTORS}
    dk, sk, ms = {k: f"k{k}" for k in dets}, {k: f"k{k}" for k in segs}, {k: 0.5 for k in dets}

    def run(cache_dir="cache", det_keys=dk):
        cache = C.Cache(tmp_path / cache_dir)
        errs = C.run_detect(sources, dets, det_keys, cache, 2, 2) + C.run_segment(sources, segs, sk, det_keys, ms, cache, 2024, 2, 2)
        rep = C.build_report([(s.dataset, s.case_id) for s in sources], cache, det_keys, sk, ms, tmp_path / "out", 200, 2024,
                             {"commit": "x", "providers": "cpu"}, tmp_path / "none")
        return errs, rep
    return SimpleNamespace(run=run, calls=calls, out=tmp_path / "out", dk=dk, sources=sources, tmp=tmp_path)


def test_suite_three_tiers(suite):
    errs, rep = suite.run()
    assert errs == [] and rep["missing"] == [] and "nsclc" not in rep["tier1"]
    t1 = rep["tier1"]["lndb"]["rules"]
    assert rep["tier1"]["lndb"]["n_targets"] == 2 and rep["tier1"]["lndb"]["n_ignored"] == 3
    d0, d3 = (t1["project"]["detectors"][d] for d in ("D0", "D3"))
    assert d0["recall@1"] == 0 and d0["recall@3"] == 0.5 and d3["recall@3"] == 1.0
    c = pd.read_csv(suite.out / "tier1_candidates.csv")
    assert list(c.loc[c["detector"] == "D0", "status_project"]) == ["FP", "TP", "ignored"]            # vùng bỏ qua không thành FP
    # ứng viên trùng: luật dự án tính FP, luật LUNA16 bỏ qua
    assert list(c.loc[c["detector"] == "D3", "status_project"]) == ["TP", "FP", "TP"]
    assert list(c.loc[c["detector"] == "D3", "status_luna16"]) == ["TP", "ignored", "TP"]

    t2 = rep["tier2"]["lndb"]
    assert t2["n_patients"] == 1 and t2["n_targets"] == 2 and set(t2["jitter"]) == {"0", "3", "6"}
    runs = pd.read_csv(suite.out / "tier2_runs.csv")
    assert len(runs) == 2 * 7 * len(C.SEGMENTORS)
    for j, b in t2["jitter"].items():                    # tái tính từ CSV: lần lặp → nốt → bệnh nhân
        g = runs[(runs["jitter_px"] == int(j)) & (runs["segmentor"] == "v1")]
        want = g.groupby(["patient_id", "target_id"])["dice_3d"].mean().groupby("patient_id").mean().mean()
        assert b["segmentors"]["v1"]["dice_3d"]["mean"] == pytest.approx(want, abs=1e-12)

    p = rep["tier3"]["lndb"]["protocols"]
    assert set(p) == set(C.PROTOCOLS["lndb"])
    assert p["auto_top1"]["systems"]["S1"]["miss"]["mean"] == 1.0 and p["auto_top1"]["systems"]["S5"]["miss"]["mean"] == 0.5
    assert p["assisted_top3"]["systems"]["S1"]["miss"]["mean"] == 0.5 and p["assisted_top3"]["systems"]["S5"]["miss"]["mean"] == 0.0
    s1 = p["assisted_top3"]["systems"]["S1"]
    assert s1["dice_3d"]["mean"] == pytest.approx(0.5 * s1["dice_hit"]["mean"])                      # bỏ sót tính Dice = 0, gộp theo bệnh nhân
    assert "Tầng 3" in (suite.out / "clinical_eval.md").read_text(encoding="utf-8")


def test_suite_resumes_from_cache(suite):
    suite.run()
    first = dict(suite.calls)
    assert first["detect"] == len(C.DETECTORS)           # mỗi Detector quét mỗi ca đúng một lần
    suite.run()
    assert suite.calls == first
    suite.run(det_keys={**suite.dk, "D1": "bundle mới"})
    assert suite.calls["detect"] == first["detect"] + 1 and suite.calls["segment"] == first["segment"]


def test_broken_case_is_excluded_everywhere_and_reported(suite):
    def boom():
        raise ValueError("ảnh hỏng")

    suite.sources.append(C.Source("lndb", "LNDb-0999", boom))
    errs, rep = suite.run()
    assert [e["case_id"] for e in errs] == ["LNDb-0999"] and "ảnh hỏng" in errs[0]["error"]
    assert rep["missing"] == [{"dataset": "lndb", "case_id": "LNDb-0999", "stage": "detect"}]
    assert rep["tier1"]["lndb"]["n_scans"] == 1 and rep["tier2"]["lndb"]["n_targets"] == 2


def test_prefetch_keeps_order_and_isolates_errors():
    def f(x):
        if x == 3:
            raise RuntimeError("x")
        return x * x
    got = [(x, r, type(e).__name__ if e else None) for x, r, e in C.prefetch(range(6), f, 2)]
    assert got == [(0, 0, None), (1, 1, None), (2, 4, None), (3, None, "RuntimeError"), (4, 16, None), (5, 25, None)]


def test_locked_design():
    assert C.SYSTEMS == {"S1": ("D0", "v1"), "S2": ("D3", "bcbic_caaf"), "S3": ("D3", "bcbic_pa"), "S4": ("D3", "v1"), "S5": ("D3", "a3_luna16"),
                         "S6": ("D3", "a3_lidc"), "S7": ("D4", "a3_luna16")}
    assert C.JITTERS == (0, 3, 6) and C.PROTOCOLS["lndb"][-1] == "assisted_top10" and set(L.MD5) >= {f"data{i}.rar" for i in range(6)}
    reg = (ROOT / "app" / "models" / "registry.yaml").read_text(encoding="utf-8")
    assert "bcbic" not in reg                            # bundle đối chứng không bao giờ vào registry của ứng dụng


@pytest.mark.parametrize("kind", ["seg", "det"])
def test_promotion_run_suite_reuses_the_suite_with_two_models(request, monkeypatch, kind):
    """`evaluate_bundle --run-suite` (SPECS §14.1): chỉ thay danh sách mô hình; báo cáo sinh ra đọc được bằng `Clinical`."""
    from caafseg.eval import evaluate_bundle as E

    for name in ("DETECTORS", "SEGMENTORS", "SYSTEMS", "TIER2_PAIRS", "TIER3_PAIRS", "BENCH_ONLY", "BEST_DETECTOR", "SEG_LABEL"):
        monkeypatch.setattr(C, name, getattr(C, name))                  # hoàn nguyên sau test
    argv = []
    monkeypatch.setattr(C, "main", lambda a: argv.extend(a) or 0)
    new, old, partner = ("m-new@2.0.0", "m-old@1.0.0", "partner@1.0.0")
    a = E.build_parser().parse_args(["--kind", kind, "--candidate", new, "--nsclc-dir", "n", "--lndb-dir", "l", "--cache-dir", "c"])
    E.run_suite(kind, new, old, partner, a)
    C.build_parser().parse_args(argv)                                   # mọi cờ truyền đi đều có thật
    s = request.getfixturevalue("suite")
    errs, rep = s.run()
    assert errs == [] and rep["missing"] == []
    clin = E.Clinical(s.out)
    pair_new, pair_old = ((new, partner), (old, partner)) if kind == "det" else ((partner, new), (partner, old))
    for pair, name in ((pair_new, "NEW"), (pair_old, "OLD")):
        assert clin.tier3(*pair, "lndb").mean() == pytest.approx(rep["tier3"]["lndb"]["protocols"]["assisted_top5"]["systems"][name]["dice_3d"]["mean"])
    with pytest.raises(SystemExit, match="cần --nsclc-dir"):
        E.run_suite(kind, new, old, partner, E.build_parser().parse_args(["--kind", kind, "--candidate", new]))
