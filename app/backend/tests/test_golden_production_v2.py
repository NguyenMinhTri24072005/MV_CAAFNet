"""Golden cặp `production` Phase 20.3 (`D3@2.0.0` + `RGSN A3@2.0.0`) trên một ca LUNA16 thật nhỏ nhất: nạp theo registry,
quét cả ca, đối chiếu Top-5 với run PyTorch, rồi phân đoạn tại Top-1 kèm bán kính như API. Thiếu bundle / dữ liệu → bỏ qua."""
from __future__ import annotations

import numpy as np
import pytest
import yaml

from conftest import REPO_ROOT
from golden_cases import luna16_raw_dir, model_store

DET, SEG = "caafdet-luna16-scpm_full_aug3d_cos@2.0.0", "caafseg-luna16-a3_gauss_prior@2.0.0"
REF = REPO_ROOT / "experiments/detect/luna16/scpm_full_aug3d_cos_s42/eval_det_luna16_test_best/candidates.csv"
MODELS = REPO_ROOT / "app" / "models"


def _stages(name: str) -> dict[str, str]:
    reg = yaml.safe_load((MODELS / name).read_text(encoding="utf-8"))
    return {f"{e['id']}@{e['version']}": e["stage"] for e in reg["bundles"]}


def test_registries_point_to_v2_and_keep_v1():
    seg, det = _stages("registry.yaml"), _stages("registry_detect.yaml")
    assert [k for k, s in seg.items() if s == "production"] == [SEG]
    assert seg["caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0"] == "archived"
    assert seg["caafseg-lidc-a3_gauss_prior@2.0.0"] == "candidate"
    assert [k for k, s in det.items() if s == "production"] == [DET]
    assert det["caafdet-luna16-scpm_baseline@1.0.0"] == "archived"
    for k in ("se_coord_refocal", "full_sioupp", "official"):
        assert det[f"caafdet-luna16-scpm_{k}@2.0.0"] == "candidate"


@pytest.fixture(scope="module")
def services():
    from caafseg_api.services.detector import DetectorService
    from caafseg_api.services.models import ModelService

    store = model_store()
    if not all((store / s.replace("@", "/")).is_dir() for s in (DET, SEG)):
        pytest.skip("thiếu bundle v2.0.0 trong MODEL_STORE")
    seg, det = ModelService(store, MODELS / "registry.yaml"), DetectorService(store, MODELS / "registry_detect.yaml")
    assert seg.load_default() is not None and det.load_default() is not None, (seg.error, det.error)
    return seg, det


def test_production_pair_loads(services):
    seg, det = services
    assert seg.default.label == SEG and det.label == DET
    assert seg.default.interface_version == 2 and seg.default.in_channels == 4 and seg.default.threshold == 0.5
    assert det.default.strides == [4, 2] and det.default.lung_box_version == 1


def test_production_pair_detect_then_segment(services):
    import pandas as pd

    from caafseg.detect import detect
    from caafseg.io import read_volume
    from caafseg.segment import SegmentOptions, segment

    raw, scans, idx = luna16_raw_dir(), REPO_ROOT / "data/detect_3d/luna16/scans.csv", REPO_ROOT / "data/index/luna16_scans.csv"
    if raw is None or not raw.is_dir() or not all(p.is_file() for p in (scans, idx, REF)):
        pytest.skip("thiếu ảnh LUNA16 gốc hoặc candidates.csv của D3")
    ref = pd.read_csv(REF)
    top = ref[ref["rank"] == 1].set_index("scan_id")
    ix = pd.read_csv(idx).set_index("series_uid")
    sc = pd.read_csv(scans)
    sc = sc[sc["scan_id"].map(lambda s: s in top.index and top.loc[s, "status"] == "TP"
                              and str(ix.loc[s, "direction_is_identity"]) == "True")]
    sid = sc.assign(v=sc["crop_d"] * sc["crop_h"] * sc["crop_w"]).sort_values(["v", "scan_id"])["scan_id"].iloc[0]
    seg, det = services
    vol = read_volume(raw / str(ix.loc[sid, "mhd_rel_path"]))
    res = detect(vol, det.default, min_score=0.05, max_candidates=5)
    want = ref[ref["scan_id"] == sid].sort_values("rank").head(5)
    assert len(res.candidates) == len(want)
    for c, (_, r) in zip(res.candidates, want.iterrows()):               # tham chiếu PyTorch chạy fp16
        assert abs(c.score - r["score"]) <= 1e-3 and abs(c.diameter_mm / 2 - r["r_mm"]) <= 0.1
        assert np.linalg.norm(np.asarray(c.crop_zyx) - [r["z"], r["y"], r["x"]]) <= 0.5
    c1 = res.candidates[0]
    out = segment(vol, c1.zyx, seg.default, SegmentOptions(radius_mm=c1.diameter_mm / 2))
    mask = np.asarray(out.mask) > 0
    assert mask[tuple(c1.zyx)] and out.n_patches >= 2
    d_eq = 2 * (3 * mask.sum() * np.prod(vol.spacing_zyx) / (4 * np.pi)) ** (1 / 3)
    assert 0.6 <= d_eq / c1.diameter_mm <= 1.5                           # thể tích phù hợp với bán kính Detector báo
