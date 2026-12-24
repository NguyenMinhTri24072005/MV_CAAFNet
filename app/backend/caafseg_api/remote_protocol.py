"""Giao thức giữa backend trên laptop và dịch vụ mô hình trên máy có GPU (SPECS §21.6).

Laptop gửi khối CT một lần cho mỗi ca, chia thành từng nhóm lát (slab) nén không mất dữ liệu, rồi gọi `detect` / `segment`
trên khối đã gửi. Chỉ có voxel và hình học được gửi đi; không có tên tệp, tag DICOM, mã ca hay tài khoản.
"""
from __future__ import annotations

import base64
import zlib
from typing import Any

import numpy as np

PROTOCOL_VERSION = 1
PREFIX = "/worker/v1"
SLAB_BYTES = 8 * 1024 ** 2          # dung lượng thô mỗi nhóm lát; 16 lát 512 × 512
MAX_SLAB_BYTES = 64 * 1024 ** 2
MIN_KEY_CHARS = 32


def slab_slices(shape_zyx: tuple[int, int, int]) -> int:
    """Số lát mỗi nhóm để dung lượng thô không quá `SLAB_BYTES` (ít nhất 1 lát)."""
    return max(1, SLAB_BYTES // (shape_zyx[1] * shape_zyx[2] * 2))


def slab_ranges(nz: int, slab: int) -> list[tuple[int, int]]:
    return [(a, min(a + slab, nz)) for a in range(0, nz, slab)]


def pack_slab(hu: np.ndarray) -> bytes:
    """int16 (n, Y, X) → sai khác theo hàng, tách byte thấp / cao, zlib mức 1. Khôi phục đúng từng voxel."""
    a = np.ascontiguousarray(hu, dtype="<i2").view("<u2")
    d = a.copy()
    d[:, :, 1:] -= a[:, :, :-1]                       # tràn số mod 2^16, cộng dồn lại vẫn đúng
    b = d.view(np.uint8).reshape(-1, 2)
    return zlib.compress(np.concatenate([b[:, 0], b[:, 1]]).tobytes(), 1)


def _inflate(data: bytes, size: int) -> bytes:
    """Giải nén đúng `size` byte; dữ liệu hỏng, thiếu hoặc nở quá kích thước đã khai báo → `ValueError`."""
    dec = zlib.decompressobj()
    try:
        raw = dec.decompress(data, size + 1)
    except zlib.error as exc:
        raise ValueError("dữ liệu nén bị hỏng") from exc
    if len(raw) != size or not dec.eof:
        raise ValueError("kích thước sau giải nén không khớp")
    return raw


def unpack_slab(data: bytes, shape: tuple[int, int, int]) -> np.ndarray:
    n = int(np.prod(shape))
    b = np.frombuffer(_inflate(data, 2 * n), np.uint8).reshape(2, n)
    d = b[0].astype(np.uint16) | (b[1].astype(np.uint16) << 8)
    return np.cumsum(d.reshape(shape), axis=2, dtype=np.uint16).view(np.int16)


def pack_mask(mask: np.ndarray) -> dict[str, Any]:
    """Mặt nạ 0/1 → hộp bao + bit nén, để gửi trong JSON."""
    m = np.asarray(mask) > 0
    if not m.any():
        return {"shape": list(m.shape), "bbox": None, "data": ""}
    bbox = []
    for k in range(3):
        idx = np.flatnonzero(m.any(axis=tuple(a for a in range(3) if a != k)))
        bbox.append([int(idx[0]), int(idx[-1]) + 1])
    crop = m[tuple(slice(a, b) for a, b in bbox)]
    data = zlib.compress(np.packbits(crop, axis=None).tobytes())
    return {"shape": list(m.shape), "bbox": bbox, "data": base64.b64encode(data).decode("ascii")}


def unpack_mask(obj: dict[str, Any], shape: tuple[int, int, int]) -> np.ndarray:
    if tuple(obj["shape"]) != tuple(shape):
        raise ValueError("mặt nạ trả về khác kích thước khối")
    out = np.zeros(shape, np.uint8)
    if obj["bbox"] is None:
        return out
    bbox = [(int(a), int(b)) for a, b in obj["bbox"]]
    if len(bbox) != 3 or any(not 0 <= a < b <= n for (a, b), n in zip(bbox, shape)):
        raise ValueError("hộp bao của mặt nạ nằm ngoài khối")
    crop = tuple(b - a for a, b in bbox)
    n = int(np.prod(crop))
    raw = np.frombuffer(_inflate(base64.b64decode(obj["data"]), (n + 7) // 8), np.uint8)
    out[tuple(slice(a, b) for a, b in bbox)] = np.unpackbits(raw, count=n).reshape(crop)
    return out
