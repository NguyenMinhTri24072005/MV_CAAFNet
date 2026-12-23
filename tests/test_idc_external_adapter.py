"""RIDER Lung CT + NSCLC-Radiomics (SPECS §20.7b): chọn SEG, đọc đúng segment khối u, đặt mặt nạ lên lưới LPS, bộ chấm 3 tập. 0 torch, 0 mạng.

CT và DICOM-SEG đa cơ quan được sinh tại chỗ với đáp án biết trước."""
from __future__ import annotations

import json
import math
import sys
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
pydicom = pytest.importorskip("pydicom")

from pydicom.dataset import Dataset, FileMetaDataset  # noqa: E402
from pydicom.uid import ExplicitVRLittleEndian, generate_uid  # noqa: E402

from src.data.ct_utils import StageError  # noqa: E402
from src.rgsn import clinical_eval_suite as C  # noqa: E402
from src.rgsn import idc_external_adapter as I  # noqa: E402

SHAPE, SPACING = (24, 96, 104), (3.0, 0.8, 0.8)            # (z, y, x)
IOP = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
A = math.radians(10)
OBLIQUE = (1.0, 0.0, 0.0, 0.0, math.cos(A), math.sin(A))   # nghiêng 10° quanh trục x
CENTER, RADIUS = (11, 40, 60), 9.0


def ball(center, r):
    g = np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij")
    return sum(((a - c) * s) ** 2 for a, c, s in zip(g, center, SPACING)) <= r ** 2


def seq(**kw) -> list[Dataset]:
    d = Dataset()
    for k, v in kw.items():
        setattr(d, k, v)
    return [d]


def save(ds: Dataset, path: Path, sop_class: str) -> None:
    ds.SOPClassUID, meta = sop_class, FileMetaDataset()
    meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID, meta.TransferSyntaxUID = sop_class, ds.SOPInstanceUID, ExplicitVRLittleEndian
    ds.file_meta = meta
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(path, enforce_file_format=True)


def make_ct(work: Path, pid: str, iop=IOP) -> tuple[str, list[str], list[np.ndarray]]:
    """Chuỗi CT: khí −900 HU, cầu 40 HU tại `CENTER`; tệp được đặt tên ngược thứ tự lát để bộ đọc phải tự sắp."""
    hu = np.where(ball(CENTER, RADIUS), 40, -900).astype(np.int16)
    uid, study, sops, ipps = generate_uid(), generate_uid(), [], []
    normal = np.cross(iop[:3], iop[3:])
    for z in range(SHAPE[0]):
        d = Dataset()
        d.PatientID, d.Modality, d.SeriesInstanceUID, d.StudyInstanceUID, d.SOPInstanceUID = pid, "CT", uid, study, generate_uid()
        ipp = np.array([-40.0, 15.0, -200.0]) + z * SPACING[0] * normal
        d.ImagePositionPatient, d.ImageOrientationPatient = [round(float(v), 5) for v in ipp], [round(float(v), 8) for v in iop]
        d.PixelSpacing, d.SliceThickness, d.InstanceNumber = [SPACING[1], SPACING[2]], SPACING[0], z + 1
        d.Rows, d.Columns, d.SamplesPerPixel, d.PhotometricInterpretation = SHAPE[1], SHAPE[2], 1, "MONOCHROME2"
        d.BitsAllocated, d.BitsStored, d.HighBit, d.PixelRepresentation, d.RescaleSlope, d.RescaleIntercept = 16, 16, 15, 1, 1, -1000
        d.PixelData = (hu[z] + 1000).astype("<i2").tobytes()
        sops.append(d.SOPInstanceUID)
        ipps.append(ipp)
        save(d, work / "CT" / f"{pid}__{uid}" / f"{SHAPE[0] - z:03d}.dcm", "1.2.840.10008.5.1.4.1.1.2")
    return uid, sops, ipps


ORGANS = [("Lung", "Lung-Left", "SEMIAUTOMATIC", "Lung", ball((12, 40, 30), 22)), ("Neoplasm, Primary", "GTV-1", "MANUAL", "Neoplasm, Primary", ball(CENTER, RADIUS)),
          ("Heart", "Heart", "MANUAL", "Heart", ball((8, 70, 70), 14)), ("Neoplasm, Secondary", "GTV-2", "MANUAL", "Neoplasm, Secondary", ball((18, 20, 20), 6))]


def make_seg(path: Path, segments, ct_uid="1.2.3", sops=None, ipps=None, iop=IOP, pid="LUNG1-001", with_sop=True) -> str:
    """DICOM-SEG BINARY: mọi segment × mọi lát, lát xếp ngược thứ tự CT."""
    d = Dataset()
    d.PatientID, d.Modality, d.SeriesInstanceUID, d.StudyInstanceUID, d.SOPInstanceUID = pid, "SEG", generate_uid(), generate_uid(), generate_uid()
    d.ReferencedSeriesSequence = seq(SeriesInstanceUID=ct_uid)
    d.SegmentSequence, frames, groups = [], [], []
    for n, (label, desc, algo, code, mask) in enumerate(segments, 1):
        s = seq(SegmentNumber=n, SegmentLabel=label, SegmentDescription=desc, SegmentAlgorithmType=algo)[0]
        s.SegmentedPropertyTypeCodeSequence = seq(CodeValue="1", CodingSchemeDesignator="SCT", CodeMeaning=code)
        d.SegmentSequence.append(s)
        for z in reversed(range(SHAPE[0])):
            g = seq(SegmentIdentificationSequence=seq(ReferencedSegmentNumber=n))[0]
            if with_sop and sops:
                g.DerivationImageSequence = seq(SourceImageSequence=seq(ReferencedSOPClassUID="1.2.840.10008.5.1.4.1.1.2", ReferencedSOPInstanceUID=sops[z]))
            g.PlanePositionSequence = seq(ImagePositionPatient=[round(float(v), 5) for v in (ipps[z] if ipps else (0, 0, 3.0 * z))])
            groups.append(g)
            frames.append(mask[z])
    d.PerFrameFunctionalGroupsSequence = groups
    d.SharedFunctionalGroupsSequence = seq(PixelMeasuresSequence=seq(PixelSpacing=list(SPACING[1:]), SliceThickness=SPACING[0]),
                                           PlaneOrientationSequence=seq(ImageOrientationPatient=[round(float(v), 8) for v in iop]))
    d.Rows, d.Columns, d.NumberOfFrames, d.SamplesPerPixel, d.PhotometricInterpretation = SHAPE[1], SHAPE[2], len(frames), 1, "MONOCHROME2"
    d.BitsAllocated, d.BitsStored, d.HighBit, d.PixelRepresentation, d.SegmentationType = 1, 1, 0, 0, "BINARY"
    raw = np.packbits(np.stack(frames).ravel(), bitorder="little").tobytes()
    d.PixelData = raw + b"\0" * (len(raw) % 2)
    save(d, path if path.suffix else path / f"{pid}__{d.SeriesInstanceUID}" / "seg.dcm", "1.2.840.10008.5.1.4.1.1.66.4")
    return d.SeriesInstanceUID


def ct_info(uid: str, **kw) -> dict:
    return {"ct_size_mb": 1.0, "ct_n_files": SHAPE[0], "ct_desc": "", "ct_manufacturer": "X", "ct_thickness_mm": 3.0, "ct_slice_spacing_mm": 3.0,
            "ct_regular_3d": "True", "ct_pixel_spacing_mm": 0.8, "ct_kernel": "", "ct_kvp": 120.0, "ct_contrast": "", "ref_ct_uid": uid, **kw}


def make_cohort(work: Path, dataset: str, pids, iop=IOP, segments=ORGANS, with_sop=True) -> pd.DataFrame:
    rows = []
    for pid in pids:
        uid, sops, ipps = make_ct(work, pid, iop)
        su = make_seg(work / "SEG", segments, uid, sops, ipps, iop, pid, with_sop)
        rows.append(I.survey_one(work, {"patient_id": pid, "seg_uid": su, "seg_desc": "Segmentation", "total_segments": len(segments), **ct_info(uid)})
                    | ct_info(uid))
    survey = pd.DataFrame(rows)
    assert (survey["error"] == "").all(), survey["error"].tolist()
    sel, _ = I.select_cases(survey, {}, 3.0, 40.0, 3.05, 3)
    I.write_csv(sel, work / f"{dataset}_selected.csv")
    (work / f"{dataset}_selection_summary.json").write_text("{}", encoding="utf-8")
    return sel


# ---------------------------------------------------------------------------
# Segment khối u
# ---------------------------------------------------------------------------
def test_only_gtv1_frames_are_read(tmp_path):
    make_seg(tmp_path / "s.dcm", ORGANS)
    frames, (n, label, algo), ref = I.read_segment(tmp_path / "s.dcm")
    assert (n, label, algo, ref) == (2, "GTV-1", "MANUAL", "1.2.3")
    assert np.array_equal(frames.arr[::-1], ORGANS[1][4])                    # đúng từng voxel của GTV-1, không lẫn phổi / tim / GTV-2
    with pytest.raises(StageError, match="danh sách chọn"):
        I.read_segment(tmp_path / "s.dcm", 1)


def fake_seg(*segs):
    return SimpleNamespace(SegmentSequence=[seq(SegmentNumber=i, SegmentLabel=a, SegmentDescription=b, SegmentAlgorithmType=c,
                                                SegmentedPropertyTypeCodeSequence=seq(CodeMeaning=d))[0] for i, (a, b, c, d) in enumerate(segs, 1)])


@pytest.mark.parametrize("segs, want", [
    ([("Neoplasm, Primary", "GTVp_test_man", "MANUAL", "Neoplasm, Primary"), ("Neoplasm, Primary", "GTVp_test_auto", "AUTOMATIC", "Neoplasm, Primary")], (1, "GTVp_test_man", "MANUAL")),
    ([("Neoplasm, Primary", "GTVp_test_auto", "AUTOMATIC", "Neoplasm, Primary"), ("Neoplasm, Primary", "GTVp_test_man", "MANUAL", "Neoplasm, Primary")], (2, "GTVp_test_man", "MANUAL")),
    ([("lung", "lung", "SEMIAUTOMATIC", "Neoplasm")], (1, "lung", "SEMIAUTOMATIC")),          # RIDER Tumor Segmentation dự phòng
    ([("x", "GTV", "MANUAL", ""), ("x", "gtv-1", "MANUAL", "")], (2, "gtv-1", "MANUAL")),
    ([("x", "Heart", "MANUAL", "Heart"), ("x", "Tumor", "MANUAL", "")], (2, "Tumor", "MANUAL")),
])
def test_pick_segment(segs, want):
    assert I.pick_segment(fake_seg(*segs)) == want


@pytest.mark.parametrize("segs", [
    [("Neoplasm, Primary", "GTV-1", "AUTOMATIC", "Neoplasm, Primary")],
    [("Neoplasm", "GTV-2", "MANUAL", "Neoplasm"), ("LN", "LN4R", "MANUAL", "Neoplasm")],
    [("Lung", "Lung-Left", "SEMIAUTOMATIC", "Lung")],
    [("a", "Tumor", "MANUAL", "Neoplasm"), ("b", "Tumor", "MANUAL", "Neoplasm")],
    [("a", "GTV-node", "MANUAL", "Neoplasm")],
])
def test_no_or_ambiguous_primary_tumor_is_rejected(segs):
    with pytest.raises(StageError):
        I.pick_segment(fake_seg(*segs))


# ---------------------------------------------------------------------------
# Chọn chuỗi và tiêu chí
# ---------------------------------------------------------------------------
def test_pick_series_drops_retest_automatic_and_challenge():
    rows = [("P1", "RIDER-1_20190220_TEST", "AUTOMATIC,MANUAL", "ct1", "CT"), ("P1", "RIDER-1_20190220_RETEST", "AUTOMATIC,MANUAL", "ct2", "CT"),
            ("P1", "Tumor Segmentation", "SEMIAUTOMATIC", "ct0", "CT"),
            ("P2", "QIN CT challenge: alg01 run1 segmentation result", "SEMIAUTOMATIC", "ct3", "CT"),
            ("P2", "Tumor Segmentation", "SEMIAUTOMATIC", "ct5", "CT"), ("P2", "Tumor Segmentation", "SEMIAUTOMATIC", "ct4", "CT"),
            ("P2", "Tumor Segmentation", "SEMIAUTOMATIC", "ct6", "CT"),
            ("P3", "RIDER-3_20190220_RETEST", "MANUAL", "ct7", "CT"), ("P3", "Tumor Segmentation", "SEMIAUTOMATIC", "ct7", "CT"),
            ("P4", "RIDER-4_20190220_TEST", "AUTOMATIC", "ct8", "CT"), ("P5", "Tumor Segmentation", "MANUAL", "ct9", "PT"), ("P6", None, None, None, None)]
    seg = pd.DataFrame(rows, columns=["patient_id", "seg_desc", "algorithm_type", "ref_ct_uid", "ref_modality"])
    seg["seg_uid"], seg["total_segments"] = [f"s{i:02d}" for i in range(len(seg))], 1
    ct = pd.DataFrame({"ct_thickness_mm": [1.0, 1.25, 1.25, 1.25, 1.25, 1.25, 5.0, 1.25, 1.25]}, index=[f"ct{i}" for i in range(9)])
    out, flow = I.pick_series(seg, ct, "rider")
    assert dict(zip(out["patient_id"], out["ref_ct_uid"])) == {"P1": "ct1", "P2": "ct4"}      # ưu tiên TEST; dự phòng: mỏng nhất, UID nhỏ nhất
    assert [n for _, n in flow] == [6, 3, 2, 2]
    again, _ = I.pick_series(seg.sample(frac=1, random_state=3), ct, "rider")
    pd.testing.assert_frame_equal(out, again)                                                 # không phụ thuộc thứ tự dòng của chỉ mục


@pytest.mark.parametrize("kind, ok", [("AUTOMATIC", False), ("AUTOMATIC,AUTOMATIC", False), ("AUTOMATIC,MANUAL", True), ("SEMIAUTOMATIC", True), (None, True)])
def test_human_drawn(kind, ok):
    assert I.human_drawn(kind) is ok


def test_selection_criteria_and_overlap(tmp_path):
    base = {"seg_uid": "s", "seg_number": 2, "segment_label": "GTV-1", "segment_algorithm": "MANUAL", "seg_desc": "", "n_slices": 5, "diameter_2d_mm": 20.0,
            "diameter_3d_mm": 20.0, "error": ""}
    bad = [{}, {"diameter_2d_mm": 40.0}, {"diameter_2d_mm": 40.01}, {"diameter_2d_mm": 2.9}, {"n_slices": 2}, {"ct_thickness_mm": 5.0},
           {"ct_slice_spacing_mm": 3.2}, {"ct_regular_3d": "False"}, {"error": "hỏng"}, {"ct_slice_spacing_mm": np.nan}, {}, {}]
    df = pd.DataFrame([{**base, **ct_info(f"u{i}"), "patient_id": f"P{i:02d}", **b} for i, b in enumerate(bad)])
    known = {"LIDC-IDRI": ({"P10"}, set()), "NSCLC-Radiogenomics": (set(), {"u11"})}
    sel, flow = I.select_cases(df, known, 3.0, 40.0, 3.05, 3)
    assert list(sel["patient_id"]) == ["P00", "P01", "P09"] and [n for _, n in flow] == [11, 8, 7, 5, 4, 3]
    assert I.write_csv(sel, tmp_path / "a.csv") == I.write_csv(I.select_cases(df[::-1], known, 3.0, 40.0, 3.05, 3)[0], tmp_path / "b.csv")


def test_cli_flags():
    from src.rgsn.idc_external_adapter import build_parser

    a = build_parser().parse_args(["--dataset", "rider", "--work-dir", "w"])
    assert vars(a) == {"dataset": "rider", "work_dir": "w", "lidc_index": "data/index/ct_scans.csv", "nsclc_selected": "data/NSCLC-Radiogenomics/nsclc_selected.csv",
                       "min_diameter_mm": 3.0, "max_diameter_mm": 40.0, "max_slice_thickness_mm": 3.05, "min_slices": 3, "seg_batch_size": 32,
                       "ct_batch_size": 16, "dry_run": False}
    b = vars(C.build_parser().parse_args([]))
    assert len(b) == 16 and b["seg_parallel"] == 1 and {"nsclc_dir", "rider_dir", "radiomics_dir", "lndb_dir"} <= set(b)


# ---------------------------------------------------------------------------
# Đặt mặt nạ lên lưới LPS
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("iop, with_sop, flags", [(IOP, True, []), (IOP, False, []), (OBLIQUE, True, ["oblique_snapped"]),
                                                  ((-1.0, 0, 0, 0, -1.0, 0), True, [])])
def test_load_case_geometry(tmp_path, iop, with_sop, flags):
    make_cohort(tmp_path, "radiomics", ["LUNG1-001"], iop, with_sop=with_sop)
    case = I.idc_sources("radiomics", tmp_path)[0].load()
    assert (case.dataset, case.case_id, case.case_index, case.flags) == ("radiomics", "LUNG1-001", 0, flags)
    t = case.targets[0]
    gt = np.zeros(case.vol.shape, bool)
    gt[tuple(slice(a, a + n) for a, n in zip(t.start, t.mask.shape))] = t.mask
    assert np.array_equal(gt, case.vol.hu > 0)                                # mặt nạ trùng từng voxel với cầu trên CT
    assert case.vol.spacing_zyx == pytest.approx(SPACING, abs=1e-4)
    assert np.allclose(case.vol.index_to_world(np.argwhere(gt).mean(0)), t.sphere[:3])


def test_wrong_geometry_or_missing_slice_is_rejected(tmp_path):
    sel = make_cohort(tmp_path, "rider", ["RIDER-1"])
    row = sel.to_dict("records")[0]
    with pytest.raises(StageError, match="khác khảo sát"):
        I.load_case("rider", tmp_path, {**row, "diameter_2d_mm": 25.0}, 0)
    next((tmp_path / "CT").rglob("001.dcm")).unlink()
    with pytest.raises(StageError, match="đọc được 23 lát"):
        I.load_case("rider", tmp_path, row, 0)


# ---------------------------------------------------------------------------
# Bộ chấm với ba tập IDC
# ---------------------------------------------------------------------------
def test_tier2_click_index_per_dataset():
    rec = {"case_index": 5, "shape": SHAPE, "targets": [{"id": "RIDER-1", "click": list(CENTER)}]}
    a, b, c = (C.tier2_clicks({**rec, "dataset": d}, 2024) for d in ("nsclc", "rider", "radiomics"))
    assert a == b == c and len(a) == 7
    ln = C.tier2_clicks({**rec, "dataset": "lndb", "targets": [{"id": "LNDb-0005_f002", "click": list(CENTER)}]}, 2024)
    assert ln[0] == a[0] and ln != a                                          # LNDb giữ chỉ số riêng theo nốt nên cache cũ còn dùng được


def test_suite_reports_only_the_three_idc_cohorts(tmp_path, monkeypatch):
    import caafseg.detect as D
    from test_lndb_clinical import threshold_model

    cohorts = {"rider": ["RIDER-1", "RIDER-2"], "radiomics": ["LUNG1-001", "LUNG1-002"]}
    sources = []
    for ds, pids in cohorts.items():
        make_cohort(tmp_path / ds, ds, pids)
        sources += C.dataset_sources(ds, tmp_path / ds)
    first = sources[0].load()
    sources = [C.Source("nsclc", "R01-001", lambda: C.L.Case("nsclc", "R01-001", "R01-001", 0, first.vol, first.targets))] + sources

    def fake_detect(vol, b, min_score, max_candidates, pre):
        idx = [round(float(v)) for v in CENTER]
        return SimpleNamespace(candidates=[SimpleNamespace(cid=0, zyx=idx, score=0.9, diameter_mm=18.0, world_xyz=[float(v) for v in vol.index_to_world(idx)])],
                               flags=[], n_windows=1)

    monkeypatch.setattr(D, "detect", fake_detect)
    monkeypatch.setattr(D, "preprocess", lambda vol, b: "pre")
    dets = {k: SimpleNamespace(name=k, lung_box_version=1) for k in C.DETECTORS}
    segs = {k: threshold_model("v2" if k.startswith("a3") else "v1") for k in C.SEGMENTORS}
    dk, sk, ms = {k: k for k in dets}, {k: k for k in segs}, {k: 0.5 for k in dets}
    cache, out = C.Cache(tmp_path / "cache"), tmp_path / "out"
    assert C.run_detect(sources, dets, dk, cache, 2, 2) == [] and C.run_segment(sources, segs, sk, dk, ms, cache, 2024, 2) == []
    rep = C.build_report([(s.dataset, s.case_id) for s in sources], cache, dk, sk, ms, out, 200, 2024, {"commit": "x", "providers": "cpu"}, tmp_path / "none")
    assert rep["missing"] == []
    for t in ("tier1", "tier2", "tier3"):
        assert list(rep[t]) == ["nsclc", "rider", "radiomics"]
    assert rep["tier2"]["rider"]["n_patients"] == 2 and set(rep["tier3"]["radiomics"]["protocols"]) == {"auto_top1", "assisted_top3", "assisted_top5"}
    assert rep["tier3"]["rider"]["protocols"]["auto_top1"]["systems"]["S5"]["dice_3d"]["mean"] > 0.7
    dirs = {"nsclc": None, "rider": str(tmp_path / "rider"), "radiomics": str(tmp_path / "radiomics"), "lndb": None}
    assert len(C.copy_cohorts(dirs, out)) == 4
    files = sorted(p for p in out.rglob("*") if p.is_file())
    assert len(files) == 7 + 4
    for p in files:
        assert "lndb" not in p.read_text(encoding="utf-8").lower(), p.name
    md = (out / "clinical_eval.md").read_text(encoding="utf-8")
    assert md.startswith("# Đánh giá ngoại viện 3 tầng trên NSCLC-Radiogenomics, RIDER Lung CT và NSCLC-Radiomics (PLAN 20.2b)")
    assert json.loads((out / "clinical_eval.json").read_text(encoding="utf-8"))["design"]["protocols"].keys() == {"nsclc", "rider", "radiomics"}
