"""ONNX Runtime (CPU mặc định) cho model bundle — SPECS §11.3 `runtime`, OPEN_ISSUES Y7.

- Phiên `InferenceSession` dùng lại giữa các lời gọi; số luồng = `ORT_NUM_THREADS` (mặc định số vCPU).
- **Suy luận theo lô có trần** `max_batch` (mặc định 8, ghi trong `bundle.yaml.runtime.max_batch`; biến môi trường
  `MAX_BATCH` ghi đè): PAM ở 64×64 có ma trận attention 4.096 × 4.096 fp32 ≈ 64 MiB mỗi patch.
- Hợp đồng `interface_version: 1`: đầu vào `float32 [N, 1, 64, 64]` (đã cửa sổ HU về [0, 1]); đầu ra `prob float32
  [N, 1, 64, 64]` (sau sigmoid) và tùy chọn `w [N, 2]`. `interface_version: 2` chỉ khác số kênh đầu vào (3 hoặc 4); số
  kênh đọc từ chính `model.onnx`.
- **Execution provider** (Phase 17, đánh giá hàng loạt trên Colab GPU): biến môi trường tùy chọn `ORT_PROVIDER`
  (`"cpu"` mặc định | `"cuda"`). `"cuda"` chỉ có hiệu lực khi `CUDAExecutionProvider` có trong
  `ort.get_available_providers()` (gói `onnxruntime-gpu`); thiếu → rơi an toàn về CPU kèm cảnh báo. Không đặt biến →
  hành vi CPU như cũ (Docker / CI / ứng dụng web không đổi). Dùng chung cho `OnnxModel` (phân đoạn) và
  `caafseg.detect.OnnxDetector`.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

DEFAULT_MAX_BATCH = 8
ORT_PROVIDER_ENV = "ORT_PROVIDER"
ORT_PROVIDERS = ("cpu", "cuda")
CPU_EP = "CPUExecutionProvider"
CUDA_EP = "CUDAExecutionProvider"
log = logging.getLogger("caafseg.runtime")


def requested_provider(use_cuda: bool = False) -> str:
    """`"cuda"` nếu `ORT_PROVIDER=cuda` (hoặc `use_cuda=True`), ngược lại `"cpu"`; giá trị lạ → `"cpu"` + cảnh báo."""
    env = (os.environ.get(ORT_PROVIDER_ENV) or "").strip().lower()
    if env and env not in ORT_PROVIDERS:
        log.warning("ORT_PROVIDER=%r không hợp lệ (chỉ nhận %s) — dùng CPU", env, "/".join(ORT_PROVIDERS))
        env = "cpu"
    return "cuda" if (env == "cuda" or (use_cuda and env != "cpu")) else "cpu"


def resolve_providers(use_cuda: bool = False, available: list[str] | None = None) -> list[str]:
    """Danh sách provider cho `InferenceSession`: `["CUDAExecutionProvider", "CPUExecutionProvider"]` khi yêu cầu CUDA
    và CUDA có sẵn; mọi trường hợp khác `["CPUExecutionProvider"]` (CUDA được yêu cầu mà không có → cảnh báo nhẹ)."""
    if requested_provider(use_cuda) != "cuda":
        return [CPU_EP]
    if available is None:
        import onnxruntime as ort

        available = list(ort.get_available_providers())
    if CUDA_EP in available:
        return [CUDA_EP, CPU_EP]
    log.warning("ORT_PROVIDER=cuda nhưng onnxruntime không có CUDAExecutionProvider (%s) — rơi về CPU",
                ", ".join(available) or "không có provider")
    return [CPU_EP]


def provider_label(providers: list[str]) -> str:
    """`"cuda"` / `"cpu"` theo provider ĐẦU TIÊN thật sự được phiên dùng (`session.get_providers()`)."""
    return "cuda" if providers and providers[0] == CUDA_EP else "cpu"


def default_num_threads() -> int:
    env = os.environ.get("ORT_NUM_THREADS")
    if env and env.strip().isdigit() and int(env) > 0:
        return int(env)
    return max(1, os.cpu_count() or 1)


def resolve_max_batch(bundle_value: int | None = None) -> int:
    env = os.environ.get("MAX_BATCH")
    if env and env.strip().isdigit() and int(env) > 0:
        return int(env)
    return int(bundle_value or DEFAULT_MAX_BATCH)


class OnnxModel:
    """Bọc `onnxruntime.InferenceSession`; `predict` trả `(prob (N, H, W) float32, w (N, 2) | None)`."""

    def __init__(self, path: str | Path, max_batch: int | None = None, num_threads: int | None = None,
                 use_cuda: bool = False):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(num_threads or default_num_threads())
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        self.path = Path(path)
        self.session = ort.InferenceSession(str(self.path), so, providers=resolve_providers(use_cuda))
        self.providers = list(self.session.get_providers())
        self.ort_provider = provider_label(self.providers)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.in_channels = inp.shape[1] if len(inp.shape) == 4 and isinstance(inp.shape[1], int) else 1
        outs = [o.name for o in self.session.get_outputs()]
        self.prob_name = "prob" if "prob" in outs else outs[0]
        self.w_name = "w" if "w" in outs else None
        self.max_batch = resolve_max_batch(max_batch)
        self.num_threads = so.intra_op_num_threads
        self.n_patches = 0
        self.n_runs = 0

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f"đầu vào cần [N, {self.in_channels}, H, W], nhận {x.shape}")
        n = len(x)
        probs, ws = [], []
        names = [self.prob_name] + ([self.w_name] if self.w_name else [])
        for i in range(0, n, self.max_batch):
            out = self.session.run(names, {self.input_name: x[i:i + self.max_batch]})
            probs.append(np.asarray(out[0], dtype=np.float32).reshape(-1, *x.shape[2:]))
            if self.w_name:
                ws.append(np.asarray(out[1], dtype=np.float32).reshape(-1, 2))
            self.n_runs += 1
        self.n_patches += n
        prob = np.concatenate(probs) if probs else np.zeros((0, *x.shape[2:]), np.float32)
        w = (np.concatenate(ws) if ws else np.zeros((0, 2), np.float32)) if self.w_name else None
        return prob, w
