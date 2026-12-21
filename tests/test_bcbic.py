"""Kiểm thử Phase 18B — cắt dịch tâm BCBIC (`src.data.make_bcbic`, SPECS §18B, Phụ lục C dòng P18B).

Chạy Local, không cần torch: CT + mask tổng hợp biết đáp án. Tệp đóng băng `v3.3-phase8-freeze` đã được
`tests/test_detect_froc_export.py::test_frozen_files_unchanged_since_phase8_tag` kiểm (make_bcbic chỉ import).
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from src.data import make_bcbic as B
from src.data.ct_utils import StageError, save_json_atomic
from src.data.make_splits import make_splits
from src.data.pack_h5 import pack
from src.data.preprocess_lidc import extract_scan_patches, merge_by_scan, save_scan_outputs
from src.data.preprocess_luna16 import MhdGeometry
from src.utils import load_config

ROOT = Path(__file__).resolve().parents[1]
BCBIC_YAML = ROOT / "configs" / "bcbic" / "luna16_bcbic.yaml"
DATA_CFG = load_config(ROOT / "configs" / "data.yaml")
COMMON = {**DATA_CFG["common"], "progress_bar": False}
BCFG = B.load_bcbic_config(BCBIC_YAML)
SPACING_XYZ = (0.7, 0.7, 1.5)
SHAPE_ZYX = (24, 128, 128)
ORIGIN_XYZ = (-50.0, 20.0, -300.0)
IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


# ---------------------------------------------------------------------------
# CT tổng hợp
# ---------------------------------------------------------------------------
def _geom() -> MhdGeometry:
    return MhdGeometry(ORIGIN_XYZ, SPACING_XYZ, IDENTITY, (SHAPE_ZYX[2], SHAPE_ZYX[1], SHAPE_ZYX[0]))


def _world(z: float, y: float, x: float) -> dict:
    sx, sy, sz = SPACING_XYZ
    return {"coordX": ORIGIN_XYZ[0] + x * sx, "coordY": ORIGIN_XYZ[1] + y * sy, "coordZ": ORIGIN_XYZ[2] + z * sz}


def _ellipsoid(center_zyx, diameter_mm: float) -> np.ndarray:
    sx, sy, sz = SPACING_XYZ
    zz, yy, xx = np.ogrid[: SHAPE_ZYX[0], : SHAPE_ZYX[1], : SHAPE_ZYX[2]]
    r = diameter_mm / 2.0
    cz, cy, cx = center_zyx
    d2 = ((zz - cz) * sz / r) ** 2 + ((yy - cy) * sy / r) ** 2 + ((xx - cx) * sx / r) ** 2
    return (d2 <= 1.0).astype(np.uint8)


def _scene(seed: int = 0, specs=((12, 60, 70, 8.0),)):
    """→ (vol HU float32, geom, nodules kiểu Phase 5, ann_rows). `specs` = [(z, y, x, diameter_mm)]."""
    rng = np.random.default_rng(seed)
    vol = rng.normal(-800.0, 60.0, SHAPE_ZYX).astype(np.float32)
    vol[:, :, :6] = -3024.0  # vùng ngoài khung quét → bị cắt đáy về -1000
    nodules, ann_rows = [], []
    for i, (z, y, x, dmm) in enumerate(specs):
        mask = _ellipsoid((z, y, x), dmm)
        vol[mask > 0] = rng.normal(30.0, 20.0, int(mask.sum()))
        ann_rows.append({**_world(z, y, x), "diameter_mm": dmm})
        nodules.append(
            {
                "nodule_idx": i,
                "n_readers": 4,
                "diameter_mm": dmm,
                "diameter_2d_mm": dmm,
                "cmask": mask,
                "extra": {"nodule_key": f"Nodule {i + 1}", "ann_idx": i, "match_dist_mm": 0.0, "diameter_3d_mm": dmm},
            }
        )
    return vol, _geom(), nodules, ann_rows


def _ids(pid: str = "LIDC-IDRI-0001", uid: str = "1.2.3.4") -> dict:
    return {"patient_id": pid, "series_uid": uid, "scan_idx": 0}


def _spacing_zyx():
    return (SPACING_XYZ[2], SPACING_XYZ[1], SPACING_XYZ[0])


def _bcbic(vol, geom, nodules, ann_rows, **ids):
    return B.extract_bcbic_patches(vol, geom, _spacing_zyx(), nodules, ann_rows, **(ids or _ids()),
                                   common=COMMON, bcfg=BCFG)


# ---------------------------------------------------------------------------
# Tham số
# ---------------------------------------------------------------------------
def test_repo_bcbic_config_is_locked_values():
    assert BCFG == {
        "n_crops": 10, "crop_size": 64, "slice_rule": "ann_center", "center_rule": "ann", "margin_px": 2,
        "max_tries": 100, "distinct_offsets": True, "include_centered": False, "seed": 2024,
    }
    text = BCBIC_YAML.read_text(encoding="utf-8")
    assert all(f"{k}:" in text for k in B.BCBIC_KEYS) and "[P]" in text and "[A]" in text


@pytest.mark.parametrize(
    "patch, err",
    [
        ({"extra_key": 1}, KeyError),
        ({"slice_rule": "max_area"}, ValueError),
        ({"center_rule": "mask"}, ValueError),
        ({"n_crops": 0}, ValueError),
        ({"crop_size": 63}, ValueError),
        ({"distinct_offsets": "yes"}, ValueError),
    ],
)
def test_load_bcbic_config_rejects_bad(tmp_path, patch, err):
    body = {**BCFG, **patch}
    lines = ["bcbic:"] + [f"  {k}: {json.dumps(v)}" for k, v in body.items()]
    p = tmp_path / "b.yaml"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(err):
        B.load_bcbic_config(p)


def test_load_bcbic_config_missing_key(tmp_path):
    p = tmp_path / "b.yaml"
    p.write_text("bcbic:\n  n_crops: 10\n", encoding="utf-8")
    with pytest.raises(KeyError):
        B.load_bcbic_config(p)


# ---------------------------------------------------------------------------
# Thuật toán W1–W4
# ---------------------------------------------------------------------------
def test_radius_and_max_offset_formula():
    assert B.radius_px(5.0, 0.7, 0.7) == math.ceil(5.0 / 1.4) == 4
    assert B.radius_px(5.0, 0.7, 0.5) == 5  # lấy spacing nhỏ hơn
    assert B.max_offset(64, 4, 2) == 64 // 2 - 1 - 4 - 2 == 25
    assert B.max_offset(64, 40, 2) == 0
    with pytest.raises(ValueError):
        B.radius_px(0.0, 0.7, 0.7)


def test_nodule_rng_deterministic_and_keyed():
    a = B.nodule_rng(2024, "1.2.3", "Nodule 1").integers(-20, 21, 50)
    b = B.nodule_rng(2024, "1.2.3", "Nodule 1").integers(-20, 21, 50)
    c = B.nodule_rng(2024, "1.2.3", "Nodule 2").integers(-20, 21, 50)
    d = B.nodule_rng(7, "1.2.3", "Nodule 1").integers(-20, 21, 50)
    assert np.array_equal(a, b) and not np.array_equal(a, c) and not np.array_equal(a, d)


def test_choose_slice_rule_w1():
    m = np.zeros((10, 8, 8), np.uint8)
    m[3, :2, :2] = 1          # diện tích 4
    m[7, :3, :3] = 1          # diện tích 9
    assert B.choose_slice(m, 3) == (3, 0)
    assert B.choose_slice(m, 4) == (3, -1)       # gần nhất
    assert B.choose_slice(m, 5) == (7, 2)        # hòa khoảng cách (3 và 7 cùng cách 2) → diện tích lớn hơn
    assert B.choose_slice(m, -4) == (3, 7)       # ngoài biên
    assert B.choose_slice(m, 99) == (7, -92)
    with pytest.raises(ValueError):
        B.choose_slice(np.zeros((3, 4, 4)), 1)


def test_mask_inside_matches_crop_convention():
    mask = np.zeros((100, 100), np.uint8)
    mask[40:50, 40:50] = 1
    # khung tâm (cy, cx) có góc trên-trái (cy − 32, cx − 32): chứa [40, 49] khi cy − 32 ≤ 40 và cy + 31 ≥ 49
    assert B.mask_inside(mask, 45, 45, 64, 2)
    assert B.mask_inside(mask, 72, 72, 64, 0) and not B.mask_inside(mask, 73, 72, 64, 0)
    assert B.mask_inside(mask, 70, 70, 64, 2) and not B.mask_inside(mask, 71, 70, 64, 2)
    assert B.mask_inside(mask, 18, 18, 64, 0) and not B.mask_inside(mask, 17, 18, 64, 0)
    assert B.mask_inside(np.zeros((5, 5)), 0, 0, 64, 2)


def test_sample_offsets_distinct_in_range():
    offs = B.sample_offsets(np.random.default_rng(1), 10, 10, lambda dy, dx: True)
    pairs = [(o["dy"], o["dx"]) for o in offs]
    assert len(set(pairs)) == 10
    assert all(-10 <= v <= 10 for p in pairs for v in p)
    assert not any(o["fallback"] or o["repeat"] for o in offs)
    again = B.sample_offsets(np.random.default_rng(1), 10, 10, lambda dy, dx: True)
    assert pairs == [(o["dy"], o["dx"]) for o in again]


def test_sample_offsets_rejects_outside_and_flags():
    offs = B.sample_offsets(np.random.default_rng(3), 10, 10, lambda dy, dx: dy >= 0 and dx >= 0)
    assert all(o["dy"] >= 0 and o["dx"] >= 0 for o in offs) and sum(o["n_reject_outside"] for o in offs) > 0
    m0 = B.sample_offsets(np.random.default_rng(3), 0, 4, lambda dy, dx: True, max_tries=5)
    assert [(o["dy"], o["dx"]) for o in m0] == [(0, 0)] * 4
    assert [o["repeat"] for o in m0] == [False, True, True, True] and not any(o["fallback"] for o in m0)
    never = B.sample_offsets(np.random.default_rng(3), 5, 3, lambda dy, dx: False, max_tries=5)
    assert all(o["fallback"] for o in never) and [o["repeat"] for o in never] == [False, True, True]
    small = B.sample_offsets(np.random.default_rng(3), 1, 10, lambda dy, dx: True, max_tries=50)
    assert len({(o["dy"], o["dx"]) for o in small}) == 9 and sum(o["repeat"] for o in small) == 1
    centered = B.sample_offsets(np.random.default_rng(3), 5, 3, lambda dy, dx: True, include_centered=True)
    assert (centered[0]["dy"], centered[0]["dx"]) == (0, 0)


def test_sample_offsets_marginally_uniform():
    m, n_nod = 5, 3000
    vals = np.concatenate(
        [[o["dx"] for o in B.sample_offsets(B.nodule_rng(2024, "u", str(i)), m, 10, lambda dy, dx: True)]
         for i in range(n_nod)]
    )
    counts = np.bincount(vals + m, minlength=2 * m + 1)
    expected = len(vals) / (2 * m + 1)
    assert np.all(np.abs(counts - expected) < 0.08 * expected), counts


# ---------------------------------------------------------------------------
# Cắt patch trên CT tổng hợp
# ---------------------------------------------------------------------------
def test_extract_bcbic_patches_synthetic():
    vol, geom, nodules, ann_rows = _scene(specs=((12, 60, 70, 8.0), (5, 30, 100, 5.0)))
    vol0, masks0 = vol.copy(), [n["cmask"].copy() for n in nodules]
    hu, mk, rows = _bcbic(vol, geom, nodules, ann_rows)
    assert np.array_equal(vol, vol0) and all(np.array_equal(n["cmask"], m) for n, m in zip(nodules, masks0))
    assert hu.shape == (20, 64, 64) and hu.dtype == np.int16 and mk.dtype == np.uint8
    meta = pd.DataFrame(rows)
    assert meta["patch_id"].is_unique
    assert meta.groupby("src_patch_id").size().tolist() == [10, 10]
    assert set(meta["patch_id"].str[-3:]) == {f"_c{k}" for k in range(10)}
    assert (meta["patch_id"].str[:-3] == meta["src_patch_id"]).all()
    first = meta[meta["nodule_idx"] == 0]
    assert (first["z"] == 12).all() and (first["z_ann"] == 12).all() and (first["z_shift"] == 0).all()
    assert (first["ann_cx"] == 70).all() and (first["ann_cy"] == 60).all()
    assert (meta["cx"] == meta["ann_cx"] + meta["dx"]).all() and (meta["cy"] == meta["ann_cy"] + meta["dy"]).all()
    assert meta["fully_inside"].all() and not meta["fallback"].any() and not meta["repeat"].any()
    r_px = B.radius_px(8.0, 0.7, 0.7)
    assert (first["r_px"] == r_px).all() and (first["m_px"] == B.max_offset(64, r_px, 2)).all()
    assert (meta["dx"].abs() <= meta["m_px"]).all() and (meta["dy"].abs() <= meta["m_px"]).all()
    # mask trong patch = trọn lát nốt (không nốt khác chồng lấp) và HU = ảnh đã cắt đáy
    for i, row in meta.iterrows():
        nod = nodules[int(row["nodule_idx"])]
        assert int(mk[i].sum()) == int(nod["cmask"][int(row["z"])].sum()) == int(row["area_union_px"])
        y0, x0 = int(row["cy"]) - 32 + 64, int(row["cx"]) - 32 + 64  # tọa độ trong ảnh đã pad 64 px bằng -1000
        padded = np.pad(np.maximum(vol[int(row["z"])], -1000.0), 64, constant_values=-1000.0)
        ref = padded[y0:y0 + 64, x0:x0 + 64]
        assert np.array_equal(hu[i], np.clip(np.rint(ref), -32768, 32767).astype(np.int16))


def test_extract_bcbic_independent_of_nodule_order_and_repeatable():
    vol, geom, nodules, ann_rows = _scene(specs=((12, 60, 70, 8.0), (5, 30, 100, 5.0)))
    hu1, mk1, rows1 = _bcbic(vol, geom, nodules, ann_rows)
    hu2, mk2, rows2 = _bcbic(vol, geom, nodules[::-1], ann_rows)
    pos = {r["patch_id"]: i for i, r in enumerate(rows2)}
    order = [pos[r["patch_id"]] for r in rows1]
    assert np.array_equal(hu1, hu2[order]) and np.array_equal(mk1, mk2[order])
    hu3, _, rows3 = _bcbic(vol, geom, nodules, ann_rows)
    assert np.array_equal(hu1, hu3) and [r["patch_id"] for r in rows1] == [r["patch_id"] for r in rows3]


def test_extract_bcbic_falls_back_to_nearest_slice_with_mask():
    vol, geom, nodules, ann_rows = _scene()
    ann_rows[0]["coordZ"] = ORIGIN_XYZ[2] + 20 * SPACING_XYZ[2]  # tâm annotation ở lát 20, nốt chỉ phủ ~[10, 14]
    _, _, rows = _bcbic(vol, geom, nodules, ann_rows)
    z = {r["z"] for r in rows}
    top = int(np.nonzero(nodules[0]["cmask"].reshape(SHAPE_ZYX[0], -1).any(1))[0].max())
    assert z == {top} and {r["z_shift"] for r in rows} == {top - 20}


def test_extract_bcbic_requires_native_spacing_and_matching_size():
    vol, geom, nodules, ann_rows = _scene()
    with pytest.raises(ValueError):
        B.extract_bcbic_patches(vol, geom, _spacing_zyx(), nodules, ann_rows, **_ids(),
                                common={**COMMON, "resample_mm": 1.0}, bcfg=BCFG)
    with pytest.raises(ValueError):
        B.extract_bcbic_patches(vol, geom, _spacing_zyx(), nodules, ann_rows, **_ids(),
                                common=COMMON, bcfg={**BCFG, "crop_size": 32})


# ---------------------------------------------------------------------------
# Khứ hồi Phase 5
# ---------------------------------------------------------------------------
def test_roundtrip_phase5_bit_exact_and_detects_change(tmp_path):
    vol, geom, nodules, ann_rows = _scene(specs=((12, 60, 70, 8.0), (5, 30, 100, 5.0)))
    hu, mk, rows = extract_scan_patches(vol, _spacing_zyx(), nodules, **_ids(), common=COMMON)
    save_scan_outputs(tmp_path / "src", hu, mk, rows, {"x": 1})
    assert B.roundtrip_phase5(tmp_path / "src", hu, mk, rows) == {"n_compared": len(rows), "ok": True}
    rev = list(range(len(rows)))[::-1]
    assert B.roundtrip_phase5(tmp_path / "src", hu[rev], mk[rev], [rows[i] for i in rev])["ok"]
    bad = hu.copy()
    bad[0, 0, 0] += 1
    with pytest.raises(StageError):
        B.roundtrip_phase5(tmp_path / "src", bad, mk, rows)
    with pytest.raises(StageError):
        B.roundtrip_phase5(tmp_path / "src", hu[1:], mk[1:], rows[1:])
    with pytest.raises(StageError):
        B.roundtrip_phase5(tmp_path / "missing", hu, mk, rows)
    assert B.roundtrip_phase5(tmp_path / "missing", hu[:0], mk[:0], []) == {"n_compared": 0, "ok": True}


def test_process_negative_scan_writes_done(tmp_path):
    job = {
        "series_uid": "9.9", "patient_id": "LIDC-IDRI-0009", "scan_idx": 0, "ann_rows": [], "seg_rows": [],
        "scan_dir": str(tmp_path / "by_scan" / "9.9"), "common_cfg": COMMON, "bcbic_cfg": BCFG,
    }
    s = B.process_bcbic_scan(job)
    assert s["n_patches"] == 0 and (tmp_path / "by_scan" / "9.9" / "_DONE").exists()


# ---------------------------------------------------------------------------
# Tương thích make_splits / pack_h5 + dấu vân tay
# ---------------------------------------------------------------------------
def _interim(tmp_path: Path, n_patients: int = 6) -> tuple[Path, pd.DataFrame, list[dict], pd.DataFrame]:
    out = tmp_path / "interim"
    summaries, src_rows = [], []
    for p in range(n_patients):
        vol, geom, nodules, ann_rows = _scene(seed=p, specs=((12, 60 + p, 70 - p, 6.0 + p),))
        ids = _ids(f"LIDC-IDRI-{p:04d}", f"1.2.{p}")
        hu, mk, rows = _bcbic(vol, geom, nodules, ann_rows, **ids)
        _, _, p5 = extract_scan_patches(vol, _spacing_zyx(), nodules, **ids, common=COMMON)
        src_rows += p5
        s = {"series_uid": ids["series_uid"], "n_annotations": 1, "roundtrip": {"n_compared": len(p5), "ok": True}}
        summaries.append(s)
        save_scan_outputs(out / "by_scan" / ids["series_uid"], hu, mk, rows, s)
    merge_by_scan(out, 64, progress=False)
    meta = pd.read_csv(out / "patches.csv", dtype=B.ID_DTYPES)
    return out, meta, summaries, pd.DataFrame(src_rows)


def test_make_splits_and_pack_h5_accept_bcbic_interim(tmp_path):
    out, meta, _, _ = _interim(tmp_path)
    assert len(meta) == 60 and meta["patch_id"].str.contains(r"_z\d{3}_c\d$").all()
    for mode in ("slice", "patient"):
        res = make_splits(meta, mode, 2024, 20, 0.1)
        if mode == "patient":
            assert res["stats"]["patient_overlap"] == {"train_val": 0, "train_test": 0, "val_test": 0}
        splits = tmp_path / mode / "luna16.json"
        save_json_atomic(splits, res)
        manifest = pack(out, splits, tmp_path / mode / "h5", {**DATA_CFG, "common": COMMON})
        assert manifest["files"]["test.h5"]["n"] == 20
        with h5py.File(tmp_path / mode / "h5" / "test.h5", "r") as f:
            img = f["image"][...]
            assert img.min() >= 0.0 and img.max() <= 1.0 and f["mask"].shape[0] == 20


def test_split_preview_leak_statistics(tmp_path):
    _, meta, _, _ = _interim(tmp_path)
    prev = B.split_preview(meta, {"seed": 2024, "test_patches": 20, "val_ratio": 0.1})
    assert prev["rand"]["n"]["test"] == prev["pat"]["n"]["test"] == 20
    assert prev["rand"]["test_patch_src_in_train_frac"] > 0.9  # B-rand: anh em cùng lát nằm trong train
    assert prev["pat"]["test_patch_src_in_train_frac"] == 0.0
    assert prev["pat"]["patient_overlap"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert "skipped" in B.split_preview(meta.head(5), {"seed": 2024, "test_patches": 20, "val_ratio": 0.1})


def test_fingerprints_on_synthetic(tmp_path):
    _, meta, summaries, src = _interim(tmp_path)
    fp = B.fingerprints(meta, src, BCFG, summaries)
    c = fp["counts"]
    assert c["n_nodules"] == c["n_nodules_src"] == 6 and c["same_nodules_as_phase5"]
    assert c["n_patches"] == c["n_patches_expected"] == 60 and c["all_nodules_have_n_crops"]
    assert fp["size_groups"]["ours_patches"] == {"lt5": 0, "5to10": 40, "ge10": 20}
    assert fp["roundtrip_phase5"]["all_ok"] and fp["roundtrip_phase5"]["n_patches_compared"] == len(src)
    assert fp["inside"]["fully_inside_frac"] == 1.0 and fp["inside"]["n_fallback"] == 0
    assert fp["offset_ks"]["clean"]["n"] == 120
    assert [B.size_group(d) for d in (4.99, 5.0, 9.99, 10.0)] == ["lt5", "5to10", "5to10", "ge10"]


# ---------------------------------------------------------------------------
# CLI & ràng buộc
# ---------------------------------------------------------------------------
def test_cli_has_exactly_nine_flags_of_appendix_a():
    flags = {s for a in B.build_parser()._actions for s in a.option_strings if s not in ("-h", "--help")}
    assert flags == {
        "--raw-dir", "--lidc-dir", "--index-dir", "--src-interim-dir", "--out-dir", "--config",
        "--bcbic-config", "--workers", "--limit",
    }


def test_make_bcbic_has_no_torch_and_only_imports_frozen_helpers():
    tree = ast.parse((ROOT / "src" / "data" / "make_bcbic.py").read_text(encoding="utf-8"))
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    mods |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not any(m and m.split(".")[0] == "torch" for m in mods)
    assert {"src.data.preprocess_luna16", "src.data.preprocess_lidc", "src.data.ct_utils"} <= mods
