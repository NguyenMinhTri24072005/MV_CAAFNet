"""Tiện ích test caafseg: CT DICOM tổng hợp, mô hình ONNX tổng hợp (không cần torch), bundle tạm.

Mô hình ONNX tổng hợp = "ngưỡng cường độ": `prob = sigmoid(K·(x − t))` với `x` đã cửa sổ HU về [0, 1]; mô mềm (HU ≈ 0,
x ≈ 0,71) → prob ≈ 1, nhu mô phổi (−800 HU, x ≈ 0,14) → prob ≈ 0. Nhờ vậy kết quả `segment` biết trước được.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

BACKEND = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND.parents[1]
for p in (str(BACKEND), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

CT_STORAGE = "1.2.840.10008.5.1.4.1.1.2"
LUNG_HU, NODULE_HU = -800, 0


def data_path(*parts) -> Path:
    return REPO_ROOT.joinpath(*parts)


# ---------------------------------------------------------------------------
# Khối & DICOM tổng hợp
# ---------------------------------------------------------------------------
def sphere_volume(shape=(40, 96, 96), centers=((20, 48, 48),), radii_mm=(6.0,), spacing_zyx=(1.0, 0.7, 0.7),
                  bg=LUNG_HU, fg=NODULE_HU) -> tuple[np.ndarray, np.ndarray]:
    zz, yy, xx = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    vol = np.full(shape, bg, dtype=np.int16)
    mask = np.zeros(shape, dtype=np.uint8)
    for (cz, cy, cx), r in zip(centers, radii_mm):
        d = np.sqrt(((zz - cz) * spacing_zyx[0]) ** 2 + ((yy - cy) * spacing_zyx[1]) ** 2 + ((xx - cx) * spacing_zyx[2]) ** 2)
        mask |= (d <= r).astype(np.uint8)
    vol[mask > 0] = fg
    vol[0, :2, :2] = -1000   # vài voxel khí để vượt kiểm tra "giống CT"
    return vol, mask


def make_volume(hu: np.ndarray, spacing_zyx=(1.0, 0.7, 0.7)):
    from caafseg.io import Volume

    return Volume(hu=hu.astype(np.int16), spacing_zyx=tuple(float(s) for s in spacing_zyx), origin_xyz=(0.0, 0.0, 0.0),
                  direction=(1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0), meta={"format": "test"})


def write_dicom_series(folder: Path, vol_hu: np.ndarray, spacing_zyx=(1.25, 0.7, 0.7), origin=(-100.0, -120.0, -50.0),
                       iop=(1, 0, 0, 0, 1, 0), modality="CT", z_positions=None, series_uid=None) -> Path:
    """Ghi series DICOM (tên tệp ngược thứ tự z). Ma trận hướng theo `iop`; pháp tuyến = hàng × cột."""
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    folder.mkdir(parents=True, exist_ok=True)
    n, rows, cols = vol_hu.shape
    sz, sy, sx = spacing_zyx
    row_dir, col_dir = np.asarray(iop[:3], float), np.asarray(iop[3:], float)
    normal = np.cross(row_dir, col_dir)
    series_uid = series_uid or generate_uid()
    study_uid = generate_uid()
    for k in range(n):
        pos = np.asarray(origin, float) + normal * (sz * k if z_positions is None else z_positions[k])
        ds = Dataset()
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CT_STORAGE
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.file_meta = meta
        ds.SOPClassUID = CT_STORAGE
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.PatientName = "BI_MAT^BENH_NHAN"
        ds.PatientID = "PHI-123456"
        ds.StudyDate = "20200101"
        ds.InstitutionName = "BENH VIEN BI MAT"
        ds.Modality = modality
        ds.Manufacturer = "TESTCO"
        ds.ConvolutionKernel = "B30f"
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.InstanceNumber = k + 1
        ds.Rows, ds.Columns = rows, cols
        ds.PixelSpacing = [sy, sx]
        ds.SliceThickness = sz
        ds.ImagePositionPatient = [float(v) for v in pos]
        ds.ImageOrientationPatient = [float(v) for v in iop]
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
        ds.PixelData = (vol_hu[k].astype(np.int32) + 1024).astype(np.int16).tobytes()
        ds.save_as(folder / f"BN_{n - k:04d}.dcm", enforce_file_format=True)
    return folder


def zip_dir(folder: Path, zip_path: Path) -> Path:
    import zipfile

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(folder.parent).as_posix())
    return zip_path


# ---------------------------------------------------------------------------
# Mô hình ONNX & bundle tổng hợp
# ---------------------------------------------------------------------------
def threshold_onnx(path: Path, k: float = 50.0, t: float = 0.5, w=(0.3, 0.7)) -> Path:
    import onnx
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 1, 64, 64])
    prob = helper.make_tensor_value_info("prob", TensorProto.FLOAT, ["N", 1, 64, 64])
    wout = helper.make_tensor_value_info("w", TensorProto.FLOAT, ["N", 2])
    c = lambda name, v: helper.make_tensor(name, TensorProto.FLOAT, [], [float(v)])  # noqa: E731
    nodes = [
        helper.make_node("Sub", ["x", "t"], ["xs"]),
        helper.make_node("Mul", ["xs", "k"], ["z"]),
        helper.make_node("Sigmoid", ["z"], ["prob"]),
        helper.make_node("ReduceMean", ["x"], ["m"], axes=[2, 3], keepdims=0),   # [N, 1]
        helper.make_node("Mul", ["m", "zero"], ["m0"]),
        helper.make_node("Add", ["m0", "w1"], ["a"]),
        helper.make_node("Add", ["m0", "w2"], ["b"]),
        helper.make_node("Concat", ["a", "b"], ["w"], axis=1),
    ]
    graph = helper.make_graph(nodes, "threshold", [x], [prob, wout],
                              initializer=[c("t", t), c("k", k), c("zero", 0.0), c("w1", w[0]), c("w2", w[1])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def bundle_meta(bundle_id="caafseg-test-threshold", version="0.0.1", **over) -> dict:
    from src.export_bundle import build_bundle_meta, preprocessing_block

    cfg = {"dataset": "luna16", "seed": 42, "model": {"name": "synthetic"}, "aaf": {"mode": "adaptive"},
           "loss": {"name": "dice"}, "eval": {"threshold": 0.5}}
    meta = build_bundle_meta(bundle_id=bundle_id, version=version, run_dir=REPO_ROOT / "experiments" / "x" / "y",
                             ckpt="last", cfg=cfg, git_commit="0" * 40, opset=17,
                             parity={"max_abs_diff": 0.0, "bin_agree": 1.0}, latency_ms=None,
                             metrics={"eval_ext-nsclc_last": {"dice_patient_mean": 60.0, "dice_global": 70.0}},
                             domain={"spacing_yx_mm": [0.5, 1.0], "slice_thickness_mm": [0.0, 2.5],
                                     "slice_spacing_mm": [0.0, 2.5], "diameter_mm": [0.0, 30.0]},
                             preprocessing=preprocessing_block())
    for k, v in over.items():
        meta[k] = v
    return meta


def write_test_bundle(store: Path, bundle_id="caafseg-test-threshold", version="0.0.1", meta=None, **onnx_kw) -> Path:
    from src.export_bundle import write_sha256sums

    d = store / bundle_id / version
    d.mkdir(parents=True, exist_ok=True)
    threshold_onnx(d / "model.onnx", **onnx_kw)
    meta = meta or bundle_meta(bundle_id, version)
    (d / "bundle.yaml").write_text(yaml.safe_dump(meta, sort_keys=False, allow_unicode=True), encoding="utf-8")
    write_sha256sums(d)
    return d


def write_registry(store: Path, entries: list[dict]) -> Path:
    path = store / "registry.yaml"
    path.write_text(yaml.safe_dump({"bundles": entries}, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture
def model_store(tmp_path):
    from caafseg.bundle import bundle_digest

    store = tmp_path / "models"
    d = write_test_bundle(store)
    write_registry(store, [{"id": "caafseg-test-threshold", "version": "0.0.1",
                            "uri": "file://caafseg-test-threshold/0.0.1", "sha256": bundle_digest(d),
                            "stage": "production"}])
    return store


@pytest.fixture
def bundle(model_store):
    from caafseg.bundle import load_model

    return load_model(model_store)


@pytest.fixture(autouse=True)
def _no_env_overrides(monkeypatch):
    for k in ("MAX_BATCH", "ORT_NUM_THREADS"):
        monkeypatch.delenv(k, raising=False)
    os.environ.setdefault("CAAFSEG_REPO_ROOT", str(REPO_ROOT))


# ---------------------------------------------------------------------------
# API (Phase 12): app FastAPI với bundle tổng hợp + thư mục phiên tạm
# ---------------------------------------------------------------------------
API = "/api/v1"


def write_ct_nifti(path: Path, hu: np.ndarray, spacing_zyx=(1.0, 0.7, 0.7), origin=(-20.0, -30.0, -40.0),
                   direction=(1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0)) -> Path:
    from caafseg.nifti import ct_image, write_nifti

    return write_nifti(ct_image(hu, spacing_zyx, origin, direction), path)


@pytest.fixture
def api_factory(tmp_path, model_store):
    """`make(**settings)` → `TestClient` đã chạy lifespan (nạp bundle, dọn phiên)."""
    from fastapi.testclient import TestClient

    from caafseg_api.main import create_app
    from caafseg_api.settings import Settings

    clients = []

    def make(**over):
        kw = {"model_store": model_store, "session_dir": tmp_path / "sessions", "purge_interval_s": 3600}
        kw.update(over)
        c = TestClient(create_app(Settings(**kw)))
        c.__enter__()
        clients.append(c)
        return c

    yield make
    for c in clients:
        c.__exit__(None, None, None)


@pytest.fixture
def client(api_factory):
    return api_factory()


@pytest.fixture
def ct_case(tmp_path):
    """CT NIfTI tổng hợp có 1 nốt cầu r = 6 mm tại (20, 48, 48)."""
    hu, mask = sphere_volume()
    return write_ct_nifti(tmp_path / "ct_in.nii.gz", hu), hu, mask


def upload(client, path: Path, name: str = "ct.nii.gz", expect: int = 201):
    with open(path, "rb") as f:
        r = client.post(f"{API}/studies", files={"files": (name, f)})
    assert r.status_code == expect, r.text
    return r.json()


@pytest.fixture
def log_lines():
    """Bắt log JSON của `caafseg_api` (đúng formatter thật)."""
    import io
    import logging

    from caafseg_api.observability import JsonFormatter, get_logger

    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    h.setFormatter(JsonFormatter())
    log = get_logger()
    log.addHandler(h)
    yield buf
    log.removeHandler(h)
