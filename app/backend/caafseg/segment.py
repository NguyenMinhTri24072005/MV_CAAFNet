"""Click → mặt nạ 3D (SPECS §11.3 `segment`) — mô phỏng tâm 3D cố định của lúc huấn luyện (`center_mode: 3d`).

1. Cắt patch quanh điểm click trên lát `z0`, dự đoán; rỗng → `SegmentError("không thấy nốt tại điểm click")`.
2. Lan truyền với cùng tâm sang `z0 ± k` tới khi gặp `stop_after_empty` lát rỗng liên tiếp, chạm
   `max_half_extent_mm` hoặc biên khối; hoặc dùng `z_range` người dùng đặt. Mỗi hướng dự đoán từng khối `max_batch`
   lát rồi cắt tại lát dừng (các patch độc lập nên kết quả giống hệt dự đoán tuần tự).
3. Định tâm lại `recenter_iters` lần: tâm mới = trọng tâm trong mặt phẳng của mặt nạ 3D dự đoán; cắt lại mọi lát của
   dải đã biết quanh tâm mới và dự đoán (một lô). Nếu lát `z0` với tâm mới rỗng thì giữ kết quả trước.
4. Ngưỡng `prob >= threshold` (như `src.metrics`), ghép về khối, giữ thành phần liên thông 3D (26-liên thông) chứa
   điểm click hoặc gần nó nhất (mm).
5. Số đo `measure` + xác suất trung bình trong mặt nạ.
6. Cờ: `touches_patch_border`, `out_of_domain:<lý do>`, `max_half_extent_reached`.

Kiểm soát lan truyền dọc trục z (SPECS §20.5) — **tắt** trừ khi `SegmentOptions` hoặc `bundle.postprocessing` bật, nên
bundle `v1.0.0` cho kết quả trùng từng bit như trước:
- `adaptive_extent`: có `radius_mm` thì trần bán trục dọc là `2,0·r̂ + 4,0` mm, không có thì giữ `max_half_extent_mm`.
- `tracked_propagation`: ở `z0` chỉ giữ thành phần 8-liên thông chứa (hoặc gần nhất) điểm click; sang lát kế chỉ giữ hợp các
  thành phần chồng lấp mặt nạ lát trước **và** có trọng tâm lệch không quá `centroid_jump_factor · r_ref` (mm). `r_ref` là
  `radius_mm`, hoặc bán kính tương đương của mặt nạ ở `z0` khi click tay. Lát rỗng sau bước lọc được đếm như lát rỗng.
  Sau khi định tâm lại, mặt nạ được lọc lại đúng quy tắc này trên xác suất mới.

Bundle `interface_version: 2` (`RGSN-CAAFNet-2.5D`, §20.3–20.5) đi qua đúng các bước trên, chỉ khác lớp dự đoán
(`_Predictor25D`): đầu vào 3 lát (+ kênh Gauss), hộp `L(r̂)` khi có `radius_mm`, và xác suất `64×64` được dán về lưới pixel gốc
bằng `paste_prob` **trước** khi áp ngưỡng, bám thành phần và ghép khối.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy import ndimage

from caafseg.io import Volume
from caafseg.measure import CONNECTIVITY_3D, measure
from caafseg.preprocess import (Preprocessing, Preprocessing25D, make_model_input, make_model_input_25d, patch_window,
                                sampling_25d)

PredictFn = Callable[[np.ndarray], tuple[np.ndarray, Any]]
CONNECTIVITY_2D = np.ones((3, 3), dtype=bool)   # 8-liên thông
DEFAULT_JUMP_FACTOR = 0.5                       # δ khi cả tùy chọn lẫn bundle đều không khai báo


class SegmentError(ValueError):
    pass


@dataclass
class SegmentOptions:
    stop_after_empty: int = 1
    max_half_extent_mm: float = 20.0
    z_range: tuple[int, int] | None = None
    recenter_iters: int = 1
    threshold: float | None = None          # None = threshold của bundle
    keep_largest_near_click: bool = True    # bước 4 (tắt chỉ để gỡ lỗi)
    # Kiểm soát lan truyền z (§20.5); None = theo `bundle.postprocessing` (không khai báo → tắt)
    radius_mm: float | None = None          # r̂ từ Detector; None = click tay
    tracked_propagation: bool | None = None
    centroid_jump_factor: float | None = None   # δ; None = theo bundle, không khai báo → 0,5
    adaptive_extent: bool | None = None


@dataclass
class SegmentResult:
    mask: np.ndarray                        # uint8 (Z, Y, X) cùng lưới với Volume.hu
    zs: list[int]                           # các lát đã dự đoán (lần cuối)
    center_yx: tuple[int, int]              # tâm patch cuối cùng
    prob_patches: np.ndarray                # float32 (len(zs), S, S) ở pixel gốc quanh center_yx — lần dự đoán cuối
    measurements: dict[str, Any]
    flags: list[str]
    click_zyx: tuple[int, int, int]
    z_range: list[int] | None
    model: str | None = None
    seconds: float = 0.0
    n_patches: int = 0
    info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"model": self.model, "click_zyx": list(self.click_zyx), "z_range": self.z_range,
                "center_yx": list(self.center_yx), "measurements": self.measurements, "flags": list(self.flags),
                "seconds": round(self.seconds, 3), "n_patches": self.n_patches, "info": self.info}


# ---------------------------------------------------------------------------
class _Predictor:
    """Dự đoán + bộ đệm theo `(z, cy, cx)` để không dự đoán lại cùng một patch.

    `probs` trả xác suất trên **cửa sổ pixel gốc** `size × size` có pixel `(cy, cx)` nằm ở `size // 2`. `edges` là
    `(hàng đầu, hàng cuối, cột đầu, cột cuối)` của vùng mạng thực sự nhìn thấy trong cửa sổ đó.
    """

    def __init__(self, volume: Volume, predict: PredictFn, prep: Preprocessing, threshold: float, max_batch: int):
        self.v, self.predict, self.prep, self.thr = volume, predict, prep, float(threshold)
        self.max_batch = max(1, int(max_batch))
        self.size = prep.patch_size
        self.edges = (0, self.size - 1, 0, self.size - 1)
        self.cache: dict[tuple[int, int, int], np.ndarray] = {}
        self.n_patches = 0

    def _infer(self, chunk: list[int], cy: int, cx: int) -> np.ndarray:
        p, _ = self.predict(make_model_input(self.v.hu, chunk, cy, cx, self.prep))
        return np.asarray(p, dtype=np.float32).reshape(len(chunk), self.size, self.size)

    def probs(self, zs: list[int], cy: int, cx: int) -> np.ndarray:
        todo = [z for z in zs if (z, cy, cx) not in self.cache]
        for i in range(0, len(todo), self.max_batch):
            chunk = todo[i:i + self.max_batch]
            p = self._infer(chunk, cy, cx)
            self.n_patches += len(chunk)
            for z, pz in zip(chunk, p):
                self.cache[(z, cy, cx)] = pz
        return np.stack([self.cache[(z, cy, cx)] for z in zs]) if zs else np.zeros((0, self.size, self.size), np.float32)

    def nonempty(self, prob: np.ndarray) -> bool:
        return bool((prob >= self.thr).any())


class _Predictor25D(_Predictor):
    """Bundle `interface_version: 2`. `z0` là lát click (gốc của `Δz` trong kênh Gauss), `radius_mm` là r̂ hoặc None."""

    def __init__(self, volume: Volume, predict: PredictFn, prep: Preprocessing25D, threshold: float, max_batch: int, z0: int,
                 radius_mm: float | None):
        super().__init__(volume, predict, prep, threshold, max_batch)
        self.prep25, self.z0, self.radius_mm = prep, z0, radius_mm
        self.side_mm = sampling_25d().crop_side_mm(radius_mm) if prep.scale_norm and radius_mm is not None else None
        if self.side_mm is not None:
            hy, hx = (int(self.side_mm / 2.0 / float(s) + 1e-9) for s in volume.spacing_zyx[1:])
            half = max(hy, hx) + 1                      # cửa sổ vuông vừa phủ hộp, chừa 1 px
            self.size, self.edges = 2 * half, (half - hy, half + hy, half - hx, half + hx)

    def _infer(self, chunk: list[int], cy: int, cx: int) -> np.ndarray:
        x, box = make_model_input_25d(self.v.hu, chunk, cy, cx, self.v.spacing_zyx, self.z0, self.radius_mm, self.prep25)
        p, _ = self.predict(x)
        p = np.asarray(p, dtype=np.float32).reshape(len(chunk), box.size, box.size)
        if box.fixed:
            return p                                    # lưới mạng đã là lưới pixel gốc
        local = box.shifted(self.size // 2 - cy, self.size // 2 - cx)
        return np.stack([sampling_25d().paste_prob(q, local, (self.size, self.size)) for q in p])


class _Tracker:
    """Bám thành phần liên thông 2D qua các lát (§20.5 mục 2), làm việc trong khung patch."""

    def __init__(self, pr: _Predictor, click_yx: tuple[int, int], radius_mm: float | None, factor: float):
        self.pr, self.click, self.radius_mm, self.factor = pr, click_yx, radius_mm, float(factor)
        self.syx = np.asarray(pr.v.spacing_zyx[1:], dtype=np.float64)

    def _binary(self, prob: np.ndarray, cy: int, cx: int) -> np.ndarray:
        """Pixel dương nằm trong ảnh (phần patch đệm ngoài biên không được tính)."""
        out = np.zeros(prob.shape, dtype=bool)
        _, _, py, px = patch_window(cy, cx, self.pr.size, self.pr.v.shape[1:])
        out[py, px] = prob[py, px] >= self.pr.thr
        return out

    def visible(self, prob: np.ndarray, cy: int, cx: int) -> bool:
        return bool(self._binary(prob, cy, cx).any())

    def _centroid_mm(self, mask: np.ndarray) -> np.ndarray:
        ys, xs = np.nonzero(mask)
        return np.array([ys.mean(), xs.mean()]) * self.syx

    def seed(self, prob: np.ndarray, cy: int, cx: int) -> tuple[np.ndarray, float]:
        """`(M_z0, δ·r_ref mm)`: thành phần chứa điểm click, hoặc gần nó nhất (mm)."""
        m = self._binary(prob, cy, cx)
        if not m.any():
            raise SegmentError("không thấy nốt tại điểm click")
        lab, n = ndimage.label(m, structure=CONNECTIVITY_2D)
        if n > 1:
            idx = np.argwhere(m)
            half = self.pr.size // 2
            click = np.array([self.click[0] - cy + half, self.click[1] - cx + half])
            near = idx[int(np.argmin((((idx - click) * self.syx) ** 2).sum(1)))]
            m = lab == lab[tuple(near)]
        r_ref = self.radius_mm if self.radius_mm is not None else math.sqrt(m.sum() * self.syx.prod() / math.pi)
        return m, self.factor * r_ref

    def step(self, prob: np.ndarray, cy: int, cx: int, prev: np.ndarray, max_shift_mm: float) -> np.ndarray:
        """Hợp các thành phần của lát kế chồng lấp `prev` và lệch trọng tâm không quá `max_shift_mm`."""
        m = self._binary(prob, cy, cx)
        lab, _ = ndimage.label(m, structure=CONNECTIVITY_2D)
        c_prev = self._centroid_mm(prev)
        keep = [i for i in np.unique(lab[prev & m])
                if np.linalg.norm(self._centroid_mm(lab == i) - c_prev) <= max_shift_mm]
        return np.isin(lab, keep) & m

    def track(self, probs: dict[int, np.ndarray], z0: int, cy: int, cx: int) -> dict[int, np.ndarray]:
        """Lọc các lát đã có xác suất, đi từ `z0` ra hai phía; lát rỗng giữ nguyên mặt nạ tham chiếu gần nhất."""
        m0, lim = self.seed(probs[z0], cy, cx)
        out = {z0: m0}
        for zs in (sorted(z for z in probs if z > z0), sorted((z for z in probs if z < z0), reverse=True)):
            prev = m0
            for z in zs:
                out[z] = self.step(probs[z], cy, cx, prev, lim)
                if out[z].any():
                    prev = out[z]
        return out


def _propagate(pr: _Predictor, z0: int, cy: int, cx: int, opts: SegmentOptions, extent_mm: float | None = None,
               tracker: _Tracker | None = None) -> tuple[list[int], bool]:
    """Dải lát liên tục quanh `z0` (đã biết `z0` không rỗng). Trả `(zs_không_rỗng_sắp_xếp, chạm_max_extent)`."""
    nz = pr.v.shape[0]
    sz = float(pr.v.spacing_zyx[0])
    extent = opts.max_half_extent_mm if extent_mm is None else extent_mm
    max_k = int(math.floor(float(extent) / sz + 1e-9)) if extent else nz
    m0, max_shift = tracker.seed(pr.probs([z0], cy, cx)[0], cy, cx) if tracker else (None, 0.0)
    hit_limit = False
    keep = [z0]
    for step in (+1, -1):
        k, n_empty = 1, 0
        prev = m0
        while True:
            # khối các lát kế tiếp theo hướng này, trong giới hạn
            cand: list[int] = []
            kk = k
            while len(cand) < pr.max_batch:
                z = z0 + step * kk
                if kk > max_k or not 0 <= z < nz:
                    break
                cand.append(z)
                kk += 1
            if not cand:
                if k > max_k and n_empty < opts.stop_after_empty:
                    hit_limit = True
                break
            probs = pr.probs(cand, cy, cx)
            stopped = False
            for z, p in zip(cand, probs):
                if tracker is not None and prev is not None:
                    cur = tracker.step(p, cy, cx, prev, max_shift)
                    ok = bool(cur.any())
                    prev = cur if ok else prev
                else:
                    ok = pr.nonempty(p)
                if ok:
                    n_empty = 0
                    keep.append(z)
                else:
                    n_empty += 1
                    if n_empty >= opts.stop_after_empty:
                        stopped = True
                        break
            if stopped:
                break
            k = kk
    return sorted(keep), hit_limit


def _assemble(pr: _Predictor, zs: list[int], cy: int, cx: int, z0: int | None = None,
              tracker: _Tracker | None = None) -> tuple[np.ndarray, np.ndarray]:
    probs = pr.probs(zs, cy, cx)
    mask = np.zeros(pr.v.shape, dtype=np.uint8)
    iy, ix, py, px = patch_window(cy, cx, pr.size, pr.v.shape[1:])
    if tracker is not None and z0 is not None:
        for z, m in tracker.track(dict(zip(zs, probs)), z0, cy, cx).items():
            mask[z, iy, ix] = m[py, px]
        return mask, probs
    for z, p in zip(zs, probs):
        mask[z, iy, ix] = (p[py, px] >= pr.thr).astype(np.uint8)
    return mask, probs


def _inplane_centroid(mask: np.ndarray) -> tuple[int, int]:
    _, ys, xs = np.nonzero(mask)
    return int(round(float(ys.mean()))), int(round(float(xs.mean())))


def keep_component(mask: np.ndarray, click_zyx, spacing_zyx) -> np.ndarray:
    """Thành phần liên thông 3D chứa điểm click, hoặc gần điểm click nhất (khoảng cách mm tới voxel gần nhất)."""
    lab, n = ndimage.label(mask > 0, structure=CONNECTIVITY_3D)
    if n <= 1:
        return (lab > 0).astype(np.uint8)
    z, y, x = (int(v) for v in click_zyx)
    target = int(lab[z, y, x])
    if target == 0:
        idx = np.argwhere(lab > 0)
        d = (((idx - np.array([z, y, x])) * np.asarray(spacing_zyx, dtype=np.float64)) ** 2).sum(1)
        target = int(lab[tuple(idx[int(np.argmin(d))])])
    return (lab == target).astype(np.uint8)


def domain_flags(volume: Volume, measurements: dict[str, Any], domain: dict[str, Any]) -> list[str]:
    """So với khối `domain` của bundle: `{spacing_yx_mm: [lo, hi], slice_thickness_mm: [lo, hi], diameter_mm: [lo, hi]}`."""
    flags = []

    def out(val, rng) -> bool:
        return rng is not None and val is not None and not (float(rng[0]) <= float(val) <= float(rng[1]))

    sz, sy, sx = volume.spacing_zyx
    if out(sy, domain.get("spacing_yx_mm")) or out(sx, domain.get("spacing_yx_mm")):
        flags.append("out_of_domain:spacing")
    thick = volume.meta.get("slice_thickness_mm") or sz
    if out(thick, domain.get("slice_thickness_mm")) or out(sz, domain.get("slice_spacing_mm")):
        flags.append("out_of_domain:slice_thickness")
    if out(measurements.get("diam_2d_max_mm"), domain.get("diameter_mm")):
        flags.append("out_of_domain:diameter")
    return flags


def _propagation_settings(opts: SegmentOptions, post: dict[str, Any]) -> tuple[bool, bool, float, float]:
    """`(bám thành phần?, trần thích ứng?, trần bán trục dọc mm, δ)` sau khi áp mặc định của bundle (§20.5).

    Bundle khai báo cờ trong `postprocessing.propagation` hoặc ngay trong `postprocessing`.
    """
    declared = {**post, **(post.get("propagation") or {})}

    def flag(name: str) -> bool:
        value = getattr(opts, name)
        return bool(declared.get(name, False) if value is None else value)

    r = opts.radius_mm
    if r is not None and not (math.isfinite(float(r)) and float(r) > 0):
        raise SegmentError(f"radius_mm phải hữu hạn và > 0, nhận {r!r}")
    tracked = flag("tracked_propagation")
    delta = opts.centroid_jump_factor
    delta = float(declared.get("centroid_jump_factor", DEFAULT_JUMP_FACTOR) if delta is None else delta)
    if tracked and not (math.isfinite(delta) and delta > 0):
        raise SegmentError(f"centroid_jump_factor phải > 0, nhận {delta!r}")
    if r is not None and flag("adaptive_extent"):
        return tracked, True, 2.0 * float(r) + 4.0, delta
    return tracked, False, opts.max_half_extent_mm, delta


def segment(volume: Volume, click_zyx, model, options: SegmentOptions | None = None) -> SegmentResult:
    """`model` = `caafseg.bundle.Bundle` (dùng `bundle.model.predict`, `prep`, `threshold`, `domain`)
    hoặc bộ `(predict_fn, Preprocessing, threshold)` cho test."""
    t0 = time.perf_counter()
    opts = options or SegmentOptions()
    post: dict[str, Any] = {}
    if isinstance(model, tuple):
        predict, prep, thr = model
        domain, label, max_batch = {}, None, 8
    else:
        predict, prep, thr = model.model.predict, model.prep, model.threshold
        domain, label, max_batch = model.domain, model.label, model.model.max_batch
        post = getattr(model, "postprocessing", None) or {}
    thr = float(opts.threshold if opts.threshold is not None else thr)
    z0, cy, cx = (int(round(float(v))) for v in click_zyx)
    nz, ny, nx = volume.shape
    if not (0 <= z0 < nz and 0 <= cy < ny and 0 <= cx < nx):
        raise SegmentError(f"điểm click {(z0, cy, cx)} nằm ngoài khối {volume.shape}")
    if opts.stop_after_empty < 1:
        raise SegmentError("stop_after_empty phải ≥ 1")
    tracked, adaptive, extent_mm, delta = _propagation_settings(opts, post)
    pr = (_Predictor25D(volume, predict, prep, thr, max_batch, z0, opts.radius_mm) if isinstance(prep, Preprocessing25D)
          else _Predictor(volume, predict, prep, thr, max_batch))
    tracker = _Tracker(pr, (cy, cx), opts.radius_mm, delta) if tracked else None
    flags: list[str] = []

    if opts.z_range is not None:
        lo, hi = (int(v) for v in opts.z_range)
        if not (0 <= lo <= z0 <= hi < nz):
            raise SegmentError(f"z_range {opts.z_range} phải chứa lát click {z0} và nằm trong khối")
        zs_fixed = list(range(lo, hi + 1))
    else:
        zs_fixed = None

    p0 = pr.probs([z0], cy, cx)[0]
    if not pr.nonempty(p0):
        raise SegmentError("không thấy nốt tại điểm click")
    if zs_fixed is None:
        zs, hit = _propagate(pr, z0, cy, cx, opts, extent_mm, tracker)
    else:
        zs, hit = zs_fixed, False
    mask, probs = _assemble(pr, zs, cy, cx, z0, tracker)
    center = (cy, cx)

    for _ in range(max(0, int(opts.recenter_iters))):
        ncy, ncx = _inplane_centroid(mask)
        if (ncy, ncx) == center:
            break
        p_new = pr.probs([z0], ncy, ncx)[0]
        if not pr.nonempty(p_new) or (tracker is not None and not tracker.visible(p_new, ncy, ncx)):
            break
        # dải lát đã biết → chạy hết theo lô quanh tâm mới (§11.3 bước 3)
        new_mask, new_probs = _assemble(pr, zs, ncy, ncx, z0, tracker)
        if not new_mask.any():
            break
        mask, probs, center = new_mask, new_probs, (ncy, ncx)

    if opts.keep_largest_near_click:
        mask = keep_component(mask, (z0, cy, cx), volume.spacing_zyx)
    if not mask.any():
        raise SegmentError("mặt nạ rỗng sau hậu xử lý")
    if hit:
        flags.append("max_half_extent_reached")

    info: dict[str, Any] = {"threshold": thr, "stop_after_empty": opts.stop_after_empty, "max_half_extent_mm": extent_mm,
                            "recenter_iters": opts.recenter_iters, "user_z_range": opts.z_range}
    if tracked or adaptive:
        info["propagation"] = {"tracked": tracked, "adaptive_extent": adaptive, "radius_mm": opts.radius_mm,
                               "centroid_jump_factor": delta if tracked else None}
    if isinstance(pr, _Predictor25D):
        info["input_25d"] = {"in_channels": pr.prep25.in_channels, "radius_mm": opts.radius_mm, "side_mm": pr.side_mm,
                             "prior": pr.prep25.prior and opts.radius_mm is not None}

    meas = measure(mask, volume.hu, volume.spacing_zyx)
    # xác suất trung bình trong mặt nạ (chỉ có với mặt nạ AI)
    iy, ix, py, px = patch_window(center[0], center[1], pr.size, volume.shape[1:])
    y0, y1, x0, x1 = pr.edges
    vals, touches = [], False
    for z, p in zip(zs, probs):
        mz = mask[z, iy, ix] > 0
        if mz.any():
            vals.append(p[py, px][mz])
            full = np.zeros((pr.size, pr.size), bool)
            full[py, px] = mz
            touches |= bool(full[y0].any() or full[y1].any() or full[:, x0].any() or full[:, x1].any())
    meas["mean_prob"] = float(np.concatenate(vals).mean()) if vals else float("nan")
    if touches:
        flags.append("touches_patch_border")
    flags += domain_flags(volume, meas, domain)
    return SegmentResult(mask=mask, zs=list(zs), center_yx=(int(center[0]), int(center[1])),
                         prob_patches=np.asarray(probs, np.float32), measurements=meas, flags=flags,
                         click_zyx=(z0, cy, cx), z_range=meas["z_range"], model=label,
                         seconds=time.perf_counter() - t0, n_patches=pr.n_patches,
                         info=info)
