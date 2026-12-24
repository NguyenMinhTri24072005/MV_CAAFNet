"""Lõi suy luận Detector 3D phía phục vụ (SPECS §16.1; OPEN_ISSUES `Z7`, `Z8`, `Z9`, `Z10`) — **không phụ thuộc torch**.

Đường xử lý một ca (`detect`):
1. `caafseg.io.Volume` (đã ép LPS, HU `int16`) → `src.detect.coords_3d.preprocess_sitk_image` (một nguồn sự thật với
   tiền xử lý huấn luyện `preprocess_3d`, `Z8`): floor −1000 HU, resample `1 × 1 × 1 mm³`, hộp phổi + lề, `vol_hu int16`
   + `(hu_mean, hu_std)`. Phiên bản thuật toán hộp phổi lấy đúng bản bundle được huấn luyện (`lung_box_version`, xem
   `resolve_lung_box_version`) — sai phiên bản làm lệch `hu_mean`/`hu_std` (chuẩn hóa `zscore`) và lưới cửa sổ.
2. `src.detect.froc.infer_volume`: chuẩn hóa `norm_mode` của bundle, cửa sổ trượt `96³` bước `sw_stride_cpu`, phiên
   ONNX Runtime CPU dùng lại giữa các request, đỉnh cục bộ `3×3×3` + bỏ dải rìa + **3D Sphere NMS** (`Z10`). Không chép
   lại công thức tọa độ / NMS ở backend.
3. Ánh xạ ngược từng ứng viên `crop_1mm` → voxel nguyên `(z, y, x)` của `Volume` gốc bằng
   `coords_3d.Geometry3D.crop_to_orig_int` (`Z8`), kèm `score`, `diameter_mm = 2·r`, tọa độ thế giới.
4. Giải phóng khối `1 mm` và mọi mảng trung gian ngay khi xong (`Z7`); kết quả chỉ giữ danh sách ứng viên (vài KB).

Phiên ONNX Detector (`OnnxDetector`, `Z7`): `enable_cpu_mem_arena = False` (arena giữ lại vùng nhớ Conv3D tạm và phình
dần theo số lượt chạy — `reports/detect/cpu_benchmark_v1.0.0.md` mục 1: RSS nghỉ 540 → 79 MB), `intra_op_num_threads =
ORT_NUM_THREADS` (mặc định số vCPU), `inter_op_num_threads = 1`, lô `max_batch` của bundle (`DET_MAX_BATCH` ghi đè).

Bundle Detector (`task: detect`, SPECS §15.4) dùng **cùng chuẩn toàn vẹn** với bundle phân đoạn: `SHA256SUMS` +
`bundle_digest` của `caafseg.bundle`; quản lý bằng `registry_detect.yaml` riêng (`Z9`) — `registry.yaml` của `CP-11` giữ
nguyên. Thiếu registry / không có `production` / thiếu tệp → `DetectorError`, ứng dụng vẫn chạy (chỉ phân đoạn).

Công cụ nghiên cứu, không phải thiết bị y tế: gợi ý có thể bỏ sót nốt hoặc báo nhầm mạch máu (`Z11`).
"""
from __future__ import annotations

import gc
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from caafseg._ctutils import import_src
from caafseg.bundle import (ID_RE, SEMVER_RE, SUMS_NAME, BundleError, bundle_digest, load_registry, uri_to_path,
                            validate_registry, verify_bundle)
from caafseg.io import Volume
from caafseg.runtime import default_num_threads, provider_label, resolve_providers

coords_3d = import_src("src.detect.coords_3d")
froc = import_src("src.detect.froc")
infer_volume = froc.infer_volume          # Z10: cửa sổ trượt + đỉnh cục bộ + Sphere NMS (nguồn duy nhất)
sphere_nms = froc.sphere_nms
preprocess_sitk_image = coords_3d.preprocess_sitk_image

TASK = "detect"
REGISTRY_NAME = "registry_detect.yaml"
SUPPORTED_INTERFACE_VERSIONS = (1,)
SUPPORTED_PREPROC_VERSIONS = (2,)
DEFAULT_MAX_CANDIDATES = 10
MAX_CANDIDATES_LIMIT = 100
DECODE_SCORE_FLOOR = 0.05                # ngưỡng giải mã của eval_det / parity (min_score thấp hơn bị nâng lên mức này)
SPEC_RE = re.compile(r"^(?P<id>[a-z0-9][a-z0-9_.-]{0,127})@(?P<version>\d+\.\d+\.\d+)$")
# [A] Miền dữ liệu mặc định khi bundle không có khối `domain`: LUNA16 chỉ gồm CT lát ≤ 2,5 mm (bộ huấn luyện), NSCLC
# chọn ca ≤ 2,5 mm (Phase 10). Ngoài miền → cờ `out_of_domain:*` (chỉ cảnh báo, vẫn chạy).
DEFAULT_DOMAIN = {"slice_thickness_mm": [0.0, 2.5], "slice_spacing_mm": [0.0, 2.5]}
# Bundle v1.0.0 niêm phong ở CP-15 không khai báo `preprocessing.lung_box_version`. Phiên bản được xác minh bằng cách tái
# tạo `scans.csv` của dữ liệu huấn luyện từ ảnh gốc (chẩn đoán Z8, 2026-12-20; OPEN_ISSUES Z8):
#   - caafdet-luna16-scpm_baseline@1.0.0: `data/detect_3d/{luna16,nsclc}` trùng 100% thuật toán v1 (f35479e);
#   - caafdet-lidc-scpm_baseline@1.0.0:   `data/detect_3d/lidc` (chạy lại toàn bộ sau 41c3e17) trùng thuật toán v2.
# Khóa = mã băm bundle (SHA-256 của SHA256SUMS) nên chỉ áp đúng 2 bundle đã niêm phong; bundle mới phải tự khai báo
# (src.detect.export_det_bundle ghi `lung_box_version`), thiếu → từ chối nạp thay vì đoán.
LEGACY_LUNG_BOX_VERSION_BY_DIGEST = {
    "0a35ff28ffd86a28db172d690d6f1d8a10fe5c1d864312e2eb084a5f62d1beff": 1,
    "34707106c963765010f75557f2522ab0eb663d38358efe725a757cd223bf7aa3": 2,
}


class DetectorError(BundleError):
    """Bundle / registry Detector không dùng được (API: `503 detector_unavailable`)."""


# ---------------------------------------------------------------------------
# Bundle Detector
# ---------------------------------------------------------------------------
def default_max_batch(bundle_value: int | None = None) -> int:
    env = os.environ.get("DET_MAX_BATCH")
    if env and env.strip().isdigit() and int(env) > 0:
        return int(env)
    return int(bundle_value or 1)


def resolve_lung_box_version(meta: dict[str, Any], digest: str) -> int:
    v = (meta.get("preprocessing") or {}).get("lung_box_version")
    if v is None:
        v = LEGACY_LUNG_BOX_VERSION_BY_DIGEST.get(digest)
    if v is None:
        raise DetectorError("bundle detect thiếu preprocessing.lung_box_version (bundle mới phải khai báo, Z8)")
    if int(v) not in coords_3d.LUNG_BOX_VERSIONS:
        raise DetectorError(f"lung_box_version {v!r} không thuộc {coords_3d.LUNG_BOX_VERSIONS}")
    return int(v)


def check_detector_meta(meta: dict[str, Any]) -> None:
    """Kiểm hợp đồng `bundle.yaml` của Detector (SPECS §15.4); lỗi → `DetectorError`."""
    if not isinstance(meta, dict):
        raise DetectorError("bundle.yaml không phải mapping")
    if meta.get("task") != TASK:
        raise DetectorError(f"bundle không phải Detector (task = {meta.get('task')!r}, cần {TASK!r})")
    for key in ("id", "version", "interface", "preprocessing", "postprocessing", "strides", "patch_size_3d",
                "norm_mode", "in_channels", "default_score_thresh"):
        if key not in meta:
            raise DetectorError(f"bundle.yaml thiếu khóa {key!r}")
    if not ID_RE.match(str(meta["id"])):
        raise DetectorError(f"id bundle không hợp lệ: {meta['id']!r}")
    if not SEMVER_RE.match(str(meta["version"])):
        raise DetectorError(f"version phải theo semver X.Y.Z, nhận {meta['version']!r}")
    iv = int(meta.get("interface_version", -1))
    if iv not in SUPPORTED_INTERFACE_VERSIONS:
        raise DetectorError(f"interface_version {iv} không được hỗ trợ (hỗ trợ {SUPPORTED_INTERFACE_VERSIONS})")
    pv = int(meta.get("preproc_version", (meta["preprocessing"] or {}).get("preproc_version", -1)))
    if pv not in SUPPORTED_PREPROC_VERSIONS or pv != coords_3d.PREPROC_VERSION:
        raise DetectorError(f"preproc_version {pv} không được hỗ trợ (hỗ trợ {SUPPORTED_PREPROC_VERSIONS})")
    if str(meta.get("storage_dtype", "int16")) != "int16":
        raise DetectorError("storage_dtype phải là int16 (Z3)")
    if str(meta["norm_mode"]) not in coords_3d.NORM_MODES:
        raise DetectorError(f"norm_mode phải thuộc {coords_3d.NORM_MODES}")
    if int(meta["in_channels"]) not in (1, 4):
        raise DetectorError("in_channels phải là 1 hoặc 4")
    p = [int(v) for v in meta["patch_size_3d"]]
    strides = [int(s) for s in meta["strides"]]
    if len(p) != 3 or len(set(p)) != 1 or not strides or any(s <= 0 or p[0] % s for s in strides):
        raise DetectorError(f"patch_size_3d {p} / strides {strides} không hợp lệ")
    outs = (meta["interface"] or {}).get("outputs") or []
    if len(outs) != 3 * len(strides):
        raise DetectorError(f"interface.outputs cần {3 * len(strides)} đầu ra (prob, radius, offset mỗi mức)")
    thr = float(meta["default_score_thresh"])
    if not 0.0 < thr < 1.0:
        raise DetectorError(f"default_score_thresh không hợp lệ: {thr!r}")
    post = meta["postprocessing"] or {}
    for key in ("nms_siou_thresh", "nms_min_dist_mm", "edge_mm", "max_candidates"):
        if key not in post:
            raise DetectorError(f"postprocessing thiếu {key!r}")


@dataclass
class DetectorBundle:
    path: Path
    meta: dict[str, Any]
    digest: str
    lung_box_version: int
    _session: Any = field(default=None, repr=False)

    @property
    def id(self) -> str:
        return str(self.meta["id"])

    @property
    def version(self) -> str:
        return str(self.meta["version"])

    @property
    def label(self) -> str:
        return f"{self.id}@{self.version}"

    @property
    def patch(self) -> int:
        return int(self.meta["patch_size_3d"][0])

    @property
    def strides(self) -> list[int]:
        return [int(s) for s in self.meta["strides"]]

    @property
    def in_channels(self) -> int:
        return int(self.meta["in_channels"])

    @property
    def norm_mode(self) -> str:
        return str(self.meta["norm_mode"])

    @property
    def preprocessing(self) -> dict[str, Any]:
        return dict(self.meta.get("preprocessing") or {})

    @property
    def postprocessing(self) -> dict[str, Any]:
        return dict(self.meta.get("postprocessing") or {})

    @property
    def runtime(self) -> dict[str, Any]:
        return dict(self.meta.get("runtime") or {})

    @property
    def sw_stride(self) -> int:
        return int(self.runtime.get("sw_stride_cpu") or self.meta.get("sw_stride_cpu") or 64)

    @property
    def max_batch(self) -> int:
        return default_max_batch(self.runtime.get("max_batch"))

    @property
    def default_score_thresh(self) -> float:
        return float(self.meta["default_score_thresh"])

    @property
    def hu_window(self) -> tuple[float, float]:
        w = self.preprocessing.get("hu_window") or coords_3d.HU_WINDOW
        return float(w[0]), float(w[1])

    @property
    def domain(self) -> dict[str, Any]:
        return dict(self.meta.get("domain") or DEFAULT_DOMAIN)

    @property
    def session(self) -> "OnnxDetector":
        """Phiên ONNX (tạo lười, dùng lại giữa các request)."""
        if self._session is None:
            self._session = OnnxDetector(self.path / "model.onnx", self.meta, max_batch=self.max_batch)
        return self._session

    def close(self) -> None:
        """Bỏ phiên ONNX (khi tráo bundle); phiên đang chạy dở vẫn giữ tham chiếu riêng tới khi xong."""
        self._session = None


def load_detector_bundle(bundle_dir: str | Path, verify: bool = True,
                         expected_sha256: str | None = None) -> DetectorBundle:
    """Nạp bundle Detector: kiểm `SHA256SUMS` từng tệp (sai / thiếu / thừa → từ chối), đối chiếu mã băm với registry,
    kiểm hợp đồng `bundle.yaml`. Không tạo phiên ONNX (lười)."""
    bundle_dir = Path(bundle_dir)
    if not bundle_dir.is_dir():
        raise DetectorError("không tìm thấy thư mục bundle Detector")
    if verify:
        try:
            bad = verify_bundle(bundle_dir)
        except BundleError as exc:
            raise DetectorError(str(exc)) from exc
        if bad:
            raise DetectorError(f"bundle Detector không toàn vẹn: {bad}")
    digest = bundle_digest(bundle_dir) if (bundle_dir / SUMS_NAME).is_file() else ""
    if expected_sha256 and digest != expected_sha256:
        raise DetectorError(f"mã băm bundle {digest[:12]}… khác registry {expected_sha256[:12]}…")
    meta = yaml.safe_load((bundle_dir / "bundle.yaml").read_text(encoding="utf-8"))
    check_detector_meta(meta)
    return DetectorBundle(path=bundle_dir, meta=meta, digest=digest,
                          lung_box_version=resolve_lung_box_version(meta, digest))


# ---------------------------------------------------------------------------
# registry_detect.yaml (Z9)
# ---------------------------------------------------------------------------
def default_detect_registry_path(model_store: str | Path) -> Path | None:
    """`MODEL_STORE/registry_detect.yaml`, rồi `app/models/registry_detect.yaml` cạnh mã nguồn (None nếu không có)."""
    for cand in (Path(model_store) / REGISTRY_NAME, Path(__file__).resolve().parents[2] / "models" / REGISTRY_NAME):
        if cand.is_file():
            return cand
    return None


def load_detect_registry(path: str | Path | None) -> list[dict[str, Any]]:
    """Mục của `registry_detect.yaml`. Tệp không tồn tại / rỗng → `[]` (graceful degradation); sai lược đồ, nhiều hơn
    một `production` hoặc mục không phải `task: detect` → `DetectorError`."""
    if path is None or not Path(path).is_file():
        return []
    try:
        entries = load_registry(path)
    except (BundleError, OSError, yaml.YAMLError) as exc:
        raise DetectorError(f"{REGISTRY_NAME} không đọc được: {type(exc).__name__}") from exc
    errs = validate_registry(entries)
    errs += [f"mục {i}: task {e.get('task')!r} ≠ {TASK!r}" for i, e in enumerate(entries)
             if e.get("task", TASK) != TASK]
    if errs:
        raise DetectorError(f"{REGISTRY_NAME} không hợp lệ: {errs}")
    return entries


def production_entry(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    prod = [e for e in entries if e.get("stage") == "production"]
    return prod[0] if prod else None


def find_entry(entries: list[dict[str, Any]], spec: str) -> dict[str, Any] | None:
    m = SPEC_RE.match(spec or "")
    if not m:
        return None
    for e in entries:
        if e.get("id") == m["id"] and str(e.get("version")) == m["version"]:
            return e
    return None


def load_registry_entry(entry: dict[str, Any], model_store: str | Path) -> DetectorBundle:
    path = uri_to_path(str(entry["uri"]), model_store)
    if not path.is_dir():
        raise DetectorError(f"không tìm thấy thư mục bundle {entry['id']}@{entry['version']} trong MODEL_STORE")
    return load_detector_bundle(path, verify=True, expected_sha256=str(entry["sha256"]))


# ---------------------------------------------------------------------------
# Phiên ONNX Runtime (Z7)
# ---------------------------------------------------------------------------
class OnnxDetector:
    """Bọc `onnxruntime.InferenceSession` cho Detector; `__call__(x [B, C, P, P, P])` trả list theo mức
    `(prob, radius, offset)` — đúng hợp đồng `model_fn` của `froc.infer_volume`."""

    def __init__(self, path: str | Path, meta: dict[str, Any], max_batch: int = 1, num_threads: int | None = None):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.enable_cpu_mem_arena = False            # Z7: trả vùng nhớ Conv3D tạm cho hệ điều hành sau mỗi lượt chạy
        so.intra_op_num_threads = int(num_threads or default_num_threads())
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        self.path = Path(path)
        # ORT_PROVIDER=cuda (Colab GPU, Phase 17) → CUDA nếu có, ngược lại CPU như mặc định của ứng dụng
        self.session = ort.InferenceSession(str(self.path), so, providers=resolve_providers())
        self.providers = list(self.session.get_providers())
        self.ort_provider = provider_label(self.providers)
        self.options = so
        self.input_name = (meta.get("interface") or {}).get("input", {}).get("name") or self.session.get_inputs()[0].name
        declared = [str(o["name"]) for o in (meta.get("interface") or {}).get("outputs") or []]
        available = [o.name for o in self.session.get_outputs()]
        if declared and set(declared) <= set(available):
            self.output_names = declared
        else:
            self.output_names = available
        self.n_levels = len(meta["strides"])
        if len(self.output_names) != 3 * self.n_levels:
            raise DetectorError(f"model.onnx có {len(self.output_names)} đầu ra, cần {3 * self.n_levels}")
        self.max_batch = max(1, int(max_batch))
        self.num_threads = so.intra_op_num_threads
        self.n_windows = 0
        self.n_runs = 0
        self.seconds = 0.0

    def __call__(self, x: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        x = np.ascontiguousarray(x, dtype=np.float32)
        t0 = time.perf_counter()
        out = self.session.run(self.output_names, {self.input_name: x})
        self.seconds += time.perf_counter() - t0
        self.n_windows += len(x)
        self.n_runs += 1
        return [tuple(out[3 * k:3 * k + 3]) for k in range(self.n_levels)]  # type: ignore[misc]


def self_test(bundle: DetectorBundle) -> None:
    """Tự kiểm 1 cửa sổ `96³` giả (toàn khí đã chuẩn hóa): đúng shape từng mức, hữu hạn, `prob ∈ [0, 1]`, `r > 0`."""
    sess = bundle.session
    p = bundle.patch
    pad = coords_3d.normalize_volume(np.array([coords_3d.PAD_HU_I16], np.int16), bundle.norm_mode,
                                     hu_mean=-500.0, hu_std=500.0, hu_window=bundle.hu_window)[0]
    x = np.full((1, bundle.in_channels, p, p, p), pad, np.float32)
    outs = sess(x)
    sess.n_windows, sess.n_runs, sess.seconds = 0, 0, 0.0
    for (prob, rad, off), s in zip(outs, bundle.strides):
        g = p // s
        if tuple(np.shape(prob)) != (1, 1, g, g, g) or tuple(np.shape(rad)) != (1, 1, g, g, g) \
                or tuple(np.shape(off)) != (1, 3, g, g, g):
            raise DetectorError("bundle Detector không qua tự kiểm: sai shape đầu ra")
        if not (np.isfinite(prob).all() and np.isfinite(rad).all() and np.isfinite(off).all()):
            raise DetectorError("bundle Detector không qua tự kiểm: đầu ra không hữu hạn")
        if float(np.min(prob)) < 0 or float(np.max(prob)) > 1 or float(np.min(rad)) <= 0:
            raise DetectorError("bundle Detector không qua tự kiểm: prob ngoài [0, 1] hoặc bán kính ≤ 0")


# ---------------------------------------------------------------------------
# Phát hiện trên một Volume
# ---------------------------------------------------------------------------
@dataclass
class DetectCandidate:
    cid: int                                  # thứ hạng 1..K theo score giảm dần
    zyx: list[int]                            # voxel nguyên trên Volume gốc (LPS) — click gửi sang CAAF-ResUNet
    score: float
    diameter_mm: float
    crop_zyx: list[float] = field(default_factory=list)   # tâm liên tục trong khối crop 1 mm (mm)
    world_xyz: list[float] = field(default_factory=list)  # tọa độ thế giới LPS (mm)

    def to_dict(self) -> dict[str, Any]:
        return {"cid": self.cid, "zyx": list(self.zyx), "score": self.score, "diameter_mm": self.diameter_mm}


@dataclass
class DetectResult:
    model: str
    candidates: list[DetectCandidate]
    flags: list[str]
    min_score: float
    max_candidates: int
    elapsed_s: float
    n_windows: int
    crop_zyx: list[int]
    lung_box_version: int
    timings: dict[str, float] = field(default_factory=dict)


def domain_flags(volume: Volume, domain: dict[str, Any]) -> list[str]:
    from caafseg.segment import domain_flags as seg_domain_flags

    return seg_domain_flags(volume, {}, {k: v for k, v in domain.items() if k != "diameter_mm"})


def preprocess(volume: Volume, bundle: DetectorBundle):
    """Bước 1 của `detect`: `Volume` → `coords_3d.Preprocessed3D` theo đúng tham số + phiên bản hộp phổi của bundle
    (dùng chung với golden test để đối chiếu `preprocess_3d`)."""
    pp = bundle.preprocessing
    img = volume.to_sitk()
    try:
        return preprocess_sitk_image(img, spacing_mm=float(pp.get("spacing_mm", coords_3d.TARGET_SPACING_MM)),
                                     hu_floor=float(pp.get("hu_floor", coords_3d.HU_FLOOR)),
                                     pad_value=float(pp.get("pad_value_hu", coords_3d.PAD_HU)),
                                     margin_mm=float(pp.get("lung_box_margin_mm", coords_3d.MARGIN_MM)),
                                     lung_box_version=bundle.lung_box_version)
    finally:
        del img


def detect(volume: Volume, bundle: DetectorBundle, min_score: float | None = None,
           max_candidates: int | None = None, sw_stride: int | None = None, pre: Any = None,
           on_progress: Callable[[int, int], None] | None = None) -> DetectResult:
    """Phát hiện nốt trên toàn khối → Top-`max_candidates` ứng viên `score ≥ min_score` (mặc định
    `default_score_thresh` của bundle), ánh xạ về voxel nguyên của `volume`.

    Giải mã thẳng ở ngưỡng `max(min_score, 0.05)`: Sphere NMS sắp giảm theo score và một ứng viên chỉ bị loại bởi ứng
    viên điểm cao hơn, nên tập còn lại `≥ min_score` trùng hệt với giải mã ở 0,05 rồi lọc (cách của `eval_det`).

    `pre` = kết quả `preprocess(volume, bundle)` tính sẵn, để nhiều Detector cùng phiên bản hộp phổi dùng chung khi chấm hàng loạt.
    `on_progress(đã_xong, tổng)` được gọi sau tiền xử lý (0) và sau mỗi lô cửa sổ; không ảnh hưởng kết quả."""
    t0 = time.perf_counter()
    thr = bundle.default_score_thresh if min_score is None else float(min_score)
    if not 0.0 <= thr <= 1.0:
        raise ValueError("min_score phải thuộc [0, 1]")
    k = DEFAULT_MAX_CANDIDATES if max_candidates is None else int(max_candidates)
    if not 1 <= k <= MAX_CANDIDATES_LIMIT:
        raise ValueError(f"max_candidates phải thuộc [1, {MAX_CANDIDATES_LIMIT}]")
    post = bundle.postprocessing
    sess = bundle.session
    flags = domain_flags(volume, bundle.domain)
    if pre is None:
        pre = preprocess(volume, bundle)
    elif int(pre.lung_box_version) != bundle.lung_box_version:
        raise ValueError(f"pre dùng hộp phổi v{pre.lung_box_version}, bundle cần v{bundle.lung_box_version}")
    t_pre = time.perf_counter() - t0
    geom = pre.geometry
    if pre.lung_box.fallback:
        flags.append("lung_crop_fallback")
    w0, s0 = sess.n_windows, sess.seconds
    stride = int(sw_stride or bundle.sw_stride)
    model_fn: Any = sess
    if on_progress is not None:
        total = len(coords_3d.sliding_window_grid(pre.vol_hu.shape, bundle.patch, stride))
        done = 0

        def counted(x: np.ndarray):
            nonlocal done
            out = sess(x)
            done += len(x)
            on_progress(done, total)
            return out

        model_fn = counted
        on_progress(0, total)
    t1 = time.perf_counter()
    try:
        cands = infer_volume(model_fn, pre.vol_hu, bundle.strides, patch=bundle.patch,
                             sw_stride=stride, coord=bundle.in_channels == 4,
                             score_thresh=max(thr, DECODE_SCORE_FLOOR), edge_mm=float(post["edge_mm"]),
                             nms_siou=float(post["nms_siou_thresh"]), nms_min_dist_mm=float(post["nms_min_dist_mm"]),
                             max_candidates=int(post["max_candidates"]), batch=bundle.max_batch,
                             norm_mode=bundle.norm_mode, hu_mean=float(pre.hu_mean), hu_std=float(pre.hu_std),
                             hu_window=bundle.hu_window)
    finally:
        del pre                                  # Z7: khối 1 mm + vol_hu không sống quá lời gọi
        gc.collect()
    t_inf = time.perf_counter() - t1
    cands = np.asarray(cands, np.float64).reshape(-1, 5)
    cands = cands[cands[:, 4] >= thr][:k]
    zyx = geom.crop_to_orig_int(cands[:, :3]) if len(cands) else np.zeros((0, 3), np.int64)
    world = geom.crop_to_world(cands[:, :3]) if len(cands) else np.zeros((0, 3))
    out = [DetectCandidate(cid=i + 1, zyx=[int(v) for v in zyx[i]], score=round(float(c[4]), 6),
                           diameter_mm=round(2.0 * float(c[3]), 3), crop_zyx=[float(v) for v in c[:3]],
                           world_xyz=[float(v) for v in world[i]])
           for i, c in enumerate(cands)]
    return DetectResult(model=bundle.label, candidates=out, flags=flags, min_score=thr, max_candidates=k,
                        elapsed_s=round(time.perf_counter() - t0, 3), n_windows=sess.n_windows - w0,
                        crop_zyx=[int(v) for v in geom.crop_zyx], lung_box_version=bundle.lung_box_version,
                        timings={"preprocess_s": round(t_pre, 3), "infer_s": round(t_inf, 3),
                                 "onnx_s": round(sess.seconds - s0, 3)})


__all__ = ["DetectorBundle", "DetectorError", "DetectCandidate", "DetectResult", "OnnxDetector", "detect",
           "load_detector_bundle", "load_detect_registry", "preprocess", "default_detect_registry_path", "production_entry",
           "find_entry", "load_registry_entry", "self_test", "check_detector_meta", "resolve_lung_box_version",
           "infer_volume", "sphere_nms"]
