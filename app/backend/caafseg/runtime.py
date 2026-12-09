"""ONNX Runtime (CPU mặc định) cho model bundle — SPECS §11.3 `runtime`, OPEN_ISSUES Y7.

- Phiên `InferenceSession` dùng lại giữa các lời gọi; số luồng = `ORT_NUM_THREADS` (mặc định số vCPU).
- **Suy luận theo lô có trần** `max_batch` (mặc định 8, ghi trong `bundle.yaml.runtime.max_batch`; biến môi trường
  `MAX_BATCH` ghi đè): PAM ở 64×64 có ma trận attention 4.096 × 4.096 fp32 ≈ 64 MiB mỗi patch.
- Hợp đồng `interface_version: 1`: đầu vào `float32 [N, 1, 64, 64]` (đã cửa sổ HU về [0, 1]); đầu ra `prob float32
  [N, 1, 64, 64]` (sau sigmoid) và tùy chọn `w [N, 2]`.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

DEFAULT_MAX_BATCH = 8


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
        providers = ["CPUExecutionProvider"]
        if use_cuda and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        self.path = Path(path)
        self.session = ort.InferenceSession(str(self.path), so, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        outs = [o.name for o in self.session.get_outputs()]
        self.prob_name = "prob" if "prob" in outs else outs[0]
        self.w_name = "w" if "w" in outs else None
        self.max_batch = resolve_max_batch(max_batch)
        self.num_threads = so.intra_op_num_threads
        self.n_patches = 0
        self.n_runs = 0

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(f"đầu vào cần [N, 1, H, W], nhận {x.shape}")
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
