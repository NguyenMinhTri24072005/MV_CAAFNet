"""Tiện ích test Detector 3D (Phase 16): Detector ONNX tổng hợp (không cần torch) + phantom ngực có nốt cầu.

**Detector "trọng tâm khối đặc"** (đầu vào `norm_mode = window`: `x = (clip(HU, −1000, 400) + 1000) / 1400`):
- `w = Relu(x − 0,8)` chỉ khác 0 ở mô đặc > +120 HU (nốt +400 HU); mô mềm thành ngực (−100 HU → 0,64), nhu mô phổi
  (−800 HU) và đệm (−1000 HU) cho `w = 0`.
- `A = AveragePool₁₂(w)` (kernel 12³, bước 4, đệm 4 → lưới 24³; ô `i` phủ voxel `4i − 4 … 4i + 7`):
  `prob = sigmoid(K·(A − b))` cực đại duy nhất ở ô chứa trọn nốt cầu `r = 4 mm`.
- Độ lệch `Δ = (trọng tâm_w − (4i + 2)) / 4` (trọng tâm = `AvgPool(w·tọa_độ) / AvgPool(w)`), nên tâm giải mã
  `ws + (i + 0,5 + Δ)·4` = **đúng trọng tâm** của nốt trong cửa sổ — `froc.decode_window` tìm lại tâm chính xác.
- `radius = 4 mm` hằng số (`diameter_mm = 8`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

DET_ID = "caafdet-test-centroid"
NODULE_HU, BODY_HU, LUNG_HU, OUT_HU = 400, -100, -800, -1000
RADIUS_MM = 4.0


def centroid_detector_onnx(path: Path, patch: int = 96, stride: int = 4, kernel: int = 12, k: float = 300.0,
                           b: float = 0.015, t0: float = 0.8, radius: float = RADIUS_MM) -> Path:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    g = patch // stride
    pad = (kernel - stride) // 2
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 1, patch, patch, patch])
    outs = [helper.make_tensor_value_info(n, TensorProto.FLOAT, ["N", c, g, g, g])
            for n, c in (("prob_s4", 1), ("radius_s4", 1), ("offset_s4", 3))]
    c = lambda name, v: helper.make_tensor(name, TensorProto.FLOAT, [], [float(v)])  # noqa: E731
    inits = [c("t0", t0), c("k", k), c("b", b), c("eps", 1e-9), c("zero", 0.0), c("r0", radius), c("R", stride)]
    coords = np.arange(patch, dtype=np.float32)
    centers = (np.arange(g, dtype=np.float32) * stride + stride / 2.0)
    for ax, name in enumerate("zyx"):
        shape = [1, 1, 1, 1, 1]
        shape[2 + ax] = patch
        inits.append(numpy_helper.from_array(coords.reshape(shape), f"C{name}"))
        gshape = [1, 1, 1, 1, 1]
        gshape[2 + ax] = g
        inits.append(numpy_helper.from_array(centers.reshape(gshape), f"G{name}"))
    pool = dict(kernel_shape=[kernel] * 3, strides=[stride] * 3, pads=[pad] * 6, count_include_pad=1)
    nodes = [
        helper.make_node("Sub", ["x", "t0"], ["xs"]),
        helper.make_node("Relu", ["xs"], ["w"]),
        helper.make_node("AveragePool", ["w"], ["A"], **pool),
        helper.make_node("Sub", ["A", "b"], ["Ab"]),
        helper.make_node("Mul", ["Ab", "k"], ["z"]),
        helper.make_node("Sigmoid", ["z"], ["prob_s4"]),
        helper.make_node("Mul", ["prob_s4", "zero"], ["p0"]),
        helper.make_node("Add", ["p0", "r0"], ["radius_s4"]),
        helper.make_node("Add", ["A", "eps"], ["Ae"]),
    ]
    for name in "zyx":
        nodes += [
            helper.make_node("Mul", ["w", f"C{name}"], [f"w{name}"]),
            helper.make_node("AveragePool", [f"w{name}"], [f"A{name}"], **pool),
            helper.make_node("Div", [f"A{name}", "Ae"], [f"c{name}"]),
            helper.make_node("Sub", [f"c{name}", f"G{name}"], [f"d{name}"]),
            helper.make_node("Div", [f"d{name}", "R"], [f"o{name}"]),
        ]
    nodes.append(helper.make_node("Concat", ["oz", "oy", "ox"], ["offset_s4"], axis=1))
    graph = helper.make_graph(nodes, "centroid_detector", [x], outs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def detector_meta(bundle_id: str = DET_ID, version: str = "0.0.1", lung_box_version: int | None = 2,
                  score_thresh: float = 0.5) -> dict:
    pre = {"orientation": "LPS", "spacing_mm": 1.0, "hu_floor": -1000, "lung_box_margin_mm": 20,
           "preproc_version": 2, "storage_dtype": "int16", "norm_mode": "window", "hu_window": [-1000.0, 400.0],
           "hu_std_min": 1e-6, "pad_value_hu": -1000, "module": "src.detect.coords_3d"}
    if lung_box_version is not None:
        pre["lung_box_version"] = lung_box_version
    return {
        "id": bundle_id, "version": version, "task": "detect", "train_dataset": "synthetic",
        "interface_version": 1, "preproc_version": 2, "storage_dtype": "int16", "norm_mode": "window",
        "in_channels": 1, "patch_size_3d": [96, 96, 96], "strides": [4], "sw_stride_cpu": 64,
        "nms_siou_thresh": 0.2, "default_score_thresh": score_thresh,
        "interface": {"input": {"name": "x", "dtype": "float32", "shape": ["N", 1, 96, 96, 96]},
                      "outputs": [{"name": "prob_s4"}, {"name": "radius_s4"}, {"name": "offset_s4"}]},
        "preprocessing": pre,
        "postprocessing": {"local_max_kernel": 3, "nms_siou_thresh": 0.2, "nms_min_dist_mm": 3.0, "edge_mm": 8.0,
                           "max_candidates": 100, "default_score_thresh": score_thresh},
        "runtime": {"sw_stride_cpu": 64, "max_batch": 1},
        "disclaimer": "Công cụ nghiên cứu — bundle tổng hợp cho kiểm thử.",
    }


def write_detector_bundle(store: Path, bundle_id: str = DET_ID, version: str = "0.0.1", meta: dict | None = None,
                          **onnx_kw) -> Path:
    from src.export_bundle import write_sha256sums

    d = Path(store) / bundle_id / version
    d.mkdir(parents=True, exist_ok=True)
    centroid_detector_onnx(d / "model.onnx", **onnx_kw)
    meta = meta or detector_meta(bundle_id, version)
    (d / "bundle.yaml").write_text(yaml.safe_dump(meta, sort_keys=False, allow_unicode=True), encoding="utf-8")
    write_sha256sums(d)
    return d


def detect_registry_entry(bundle_dir: Path, stage: str = "production") -> dict:
    from caafseg.bundle import bundle_digest

    bid, ver = bundle_dir.parent.name, bundle_dir.name
    return {"id": bid, "version": ver, "uri": f"file://{bid}/{ver}", "sha256": bundle_digest(bundle_dir),
            "task": "detect", "stage": stage}


def write_detect_registry(path: Path, entries: list[dict]) -> Path:
    path.write_text(yaml.safe_dump({"bundles": entries}, sort_keys=False), encoding="utf-8")
    return path


def chest_phantom(shape=(80, 128, 128), spacing_zyx=(1.0, 1.0, 1.0), centers_mm=((40.0, 64.0, 70.0),),
                  radius_mm: float = RADIUS_MM, lung_frac=(0.18, 0.82), body_margin_mm: float = 6.0) -> np.ndarray:
    """Khối HU `int16` (Z, Y, X): ngoài cơ thể −1000, thành ngực −100, phổi −800 (dải Y/X `lung_frac`, mọi lát),
    nốt cầu +400 HU tâm `centers_mm` (mm tính từ tâm voxel 0, theo `spacing_zyx`)."""
    sp = np.asarray(spacing_zyx, np.float64)
    zz, yy, xx = np.meshgrid(*[np.arange(n) * s for n, s in zip(shape, sp)], indexing="ij")
    ext = (np.asarray(shape) - 1) * sp
    vol = np.full(shape, OUT_HU, np.int16)
    body = ((yy >= body_margin_mm) & (yy <= ext[1] - body_margin_mm) & (xx >= body_margin_mm)
            & (xx <= ext[2] - body_margin_mm))
    vol[body] = BODY_HU
    lo, hi = lung_frac
    lung = (yy >= lo * ext[1]) & (yy <= hi * ext[1]) & (xx >= lo * ext[2]) & (xx <= hi * ext[2])
    vol[lung] = LUNG_HU
    for c in centers_mm:
        d2 = (zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2
        vol[d2 <= radius_mm ** 2] = NODULE_HU
    return vol


def make_volume(hu: np.ndarray, spacing_zyx=(1.0, 1.0, 1.0), origin_xyz=(0.0, 0.0, 0.0)):
    from caafseg.io import Volume

    return Volume(hu=np.asarray(hu, np.int16), spacing_zyx=tuple(float(v) for v in spacing_zyx),
                  origin_xyz=tuple(float(v) for v in origin_xyz), direction=(1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0),
                  meta={"format": "test"})
