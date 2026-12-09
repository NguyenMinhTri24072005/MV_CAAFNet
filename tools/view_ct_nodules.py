#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Xem tương tác thể tích CT 3D gốc + khung cắt 64×64 của patch huấn luyện (LUNA16, LIDC-IDRI, NSCLC).

Công cụ chỉ đọc, không ghi gì vào `data/`, và **chỉ gọi lại** hàm đã đóng băng ở `v3.3-phase8-freeze`
(không sửa chúng) để tọa độ khớp 100% với `data/interim/<dataset>/patches.csv`:
  - NSCLC / LIDC: `preprocess_lidc.read_ct_series` (DICOM sắp theo `ImagePositionPatient[2]` tăng dần → HU).
  - LUNA16: `SimpleITK.ReadImage(.mhd)` + `GetArrayFromImage` (trục (Z, Y, X)) như `process_luna16_scan`.
  - `ct_utils.floor_hu` (cắt đáy HU như `extract_scan_patches`), `ct_utils.window_hu` (cửa sổ hiển thị),
    `ct_utils.crop_patch` (khung cắt: góc trên-trái = `(cy - 32, cx - 32)`).
Mỗi lần mở một scan, công cụ cắt lại mọi patch của scan đó từ thể tích vừa đọc và so từng pixel với
`patches_hu.npy` → báo "khớp pixel N/N" (kiểm chứng chỉ số lát `z` và tâm `(cx, cy)`).

Giao diện (matplotlib.widgets):
  - Trái: lát CT toàn cảnh (512×512) + khung 64×64 tô màu theo tập (train = xanh lục, val = cam,
    test = cyan, dropped = xám) + đường viền GT đỏ (đặt `masks.npy` vào đúng khung 64×64).
  - Phải: patch 64×64 phóng to (`patches_hu.npy` + viền `masks.npy`) và thông số của patch.
  - Thanh trượt z (vạch màu = lát có nốt), nút Prev/Next Scan, Jump Nodule, cửa sổ HU, CheckButtons.
  Phím: ←/→ hoặc ↑/↓ = ±1 lát, PageUp/PageDown = ±10 lát, cuộn chuột = ±1 lát, n = nhảy tới nốt kế tiếp,
        c = đổi patch khi một lát có nhiều nốt (hoặc bấm chuột vào khung), w = đổi cửa sổ HU,
        x = bật/tắt khung 64×64, m = bật/tắt viền GT, ',' / '.' = scan trước / sau.

Đường dẫn CT gốc (`--raw-dir`): NSCLC mặc định `data/NSCLC-Radiogenomics`; LUNA16 / LIDC lấy theo thứ tự
`--raw-dir` → biến môi trường `MV_LUNA16_DIR` / `MV_LIDC_DIR` → `configs/data.yaml::paths.{luna16,lidc}_raw`
(nếu thư mục tồn tại) → thư mục local `D:/GG_1/.../CT208E/DATASET/{LUNA16,LIDC-IDRI}` (nếu tồn tại).

Ví dụ (từ gốc repo):
  uv run python tools/view_ct_nodules.py --dataset nsclc --list
  uv run python tools/view_ct_nodules.py --dataset nsclc --sample R01-001
  uv run python tools/view_ct_nodules.py --dataset luna16 --split test --sample 0
  uv run python tools/view_ct_nodules.py --dataset lidc --sample LIDC-IDRI-0001
  uv run python tools/view_ct_nodules.py --dataset nsclc --sample 0 --save-dir <thư mục PNG>   # không mở cửa sổ
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.ct_utils import crop_patch, floor_hu, window_hu  # noqa: E402

if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001 — luồng không hỗ trợ reconfigure (ví dụ bị chuyển hướng lạ)
            pass

DATASETS = ("luna16", "lidc", "nsclc")
SPLITS = ("all", "train", "val", "test")
LOCAL_DATASET_ROOT = Path("D:/GG_1/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/DATASET")
ENV_RAW = {"luna16": "MV_LUNA16_DIR", "lidc": "MV_LIDC_DIR", "nsclc": "MV_NSCLC_DIR"}
CFG_RAW_KEY = {"luna16": "luna16_raw", "lidc": "lidc_raw"}
LOCAL_RAW = {"luna16": LOCAL_DATASET_ROOT / "LUNA16", "lidc": LOCAL_DATASET_ROOT / "LIDC-IDRI"}
DEFAULT_NSCLC_RAW = REPO_ROOT / "data" / "NSCLC-Radiogenomics"
SPLIT_COLORS = {"train": "#2ecc71", "val": "#f39c12", "test": "#00e5ff", "dropped": "#9e9e9e", "none": "#ff4fd8"}
GT_COLOR = "#ff2d2d"
ID_DTYPES = {"patch_id": str, "patient_id": str, "series_uid": str}


def _load_data_cfg() -> dict:
    """`configs/data.yaml` (patch_size, hu_floor, hu_window, pad_value_hu, paths); lỗi → dict rỗng."""
    try:
        from src.utils import load_config

        return load_config(REPO_ROOT / "configs" / "data.yaml")
    except Exception:  # noqa: BLE001 — thiếu config thì dùng giá trị mặc định của SPECS
        return {}


DATA_CFG = _load_data_cfg()
COMMON = DATA_CFG.get("common", {})
PATCH_SIZE = int(COMMON.get("patch_size", 64))
HU_FLOOR = float(COMMON.get("hu_floor", -1000))
PAD_HU = float(COMMON.get("pad_value_hu", -1000))
LUNG_WINDOW = tuple(float(v) for v in COMMON.get("hu_window", (-1000, 400)))
WINDOWS = {"Phổi": LUNG_WINDOW, "Trung thất": (-160.0, 240.0)}
if COMMON.get("resample_mm") is not None:
    print(f"⚠ configs/data.yaml có common.resample_mm={COMMON['resample_mm']} — tọa độ patch nằm trên lưới đã "
          "resample, khung trên ảnh gốc sẽ lệch.", file=sys.stderr)


# ---------------------------------------------------------------------------
# Dữ liệu interim + splits
# ---------------------------------------------------------------------------
@dataclass
class ScanInfo:
    series_uid: str
    patient_id: str
    rows: pd.DataFrame                      # các dòng patches.csv của scan (giữ chỉ số dòng gốc = chỉ số mảng)
    splits: list[str]
    nodules: list[dict] = field(default_factory=list)  # {nodule_idx, z_list, z_center, diameter_mm, split}


class InterimData:
    """`patches.csv` + `patches_hu.npy` + `masks.npy` (mmap) + `splits/<dataset>.json` của một bộ dữ liệu."""

    def __init__(self, dataset: str, interim_dir: Path, splits_path: Path):
        self.dataset = dataset
        csv_path = interim_dir / "patches.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"không thấy {csv_path} — chạy preprocess_{dataset} trước")
        self.meta = pd.read_csv(csv_path, dtype=ID_DTYPES, low_memory=False)
        self.hu = np.load(interim_dir / "patches_hu.npy", mmap_mode="r")
        self.masks = np.load(interim_dir / "masks.npy", mmap_mode="r")
        if len(self.hu) != len(self.meta) or len(self.masks) != len(self.meta):
            raise ValueError(f"{interim_dir}: patches.csv {len(self.meta)} dòng nhưng patches_hu {len(self.hu)}, "
                             f"masks {len(self.masks)}")
        split_of: dict[str, str] = {}
        if splits_path.is_file():
            sp = json.loads(splits_path.read_text(encoding="utf-8"))
            for name in ("train", "val", "test", "dropped"):
                for pid in sp.get(name, []) or []:
                    split_of[str(pid)] = name
        else:
            print(f"⚠ không thấy {splits_path} — mọi patch gán tập 'none'", file=sys.stderr)
        self.meta["split"] = self.meta["patch_id"].map(split_of).fillna("none")
        sort_cols = [c for c in ("patient_id", "scan_idx", "series_uid") if c in self.meta.columns]
        order = self.meta.drop_duplicates("series_uid").sort_values(sort_cols)["series_uid"].tolist()
        groups = dict(tuple(self.meta.groupby("series_uid", sort=False)))
        self.scans: list[ScanInfo] = []
        for uid in order:
            g = groups[uid]
            info = ScanInfo(series_uid=uid, patient_id=str(g["patient_id"].iloc[0]), rows=g,
                            splits=sorted(set(g["split"])))
            for nidx, gn in g.groupby("nodule_idx"):
                zs = sorted(int(z) for z in gn["z"])
                info.nodules.append({
                    "nodule_idx": int(nidx),
                    "z_list": zs,
                    "z_center": zs[len(zs) // 2],  # lát giữa dải lát có patch của nốt
                    "diameter_mm": float(gn["diameter_mm"].iloc[0]),
                    "split": "/".join(sorted(set(gn["split"]))),
                })
            self.scans.append(info)

    def filtered(self, split: str) -> list[ScanInfo]:
        if split == "all":
            return list(self.scans)
        return [s for s in self.scans if split in s.splits]


def list_table(scans: list[ScanInfo]) -> pd.DataFrame:
    recs = []
    for i, s in enumerate(scans):
        diam = [n["diameter_mm"] for n in s.nodules]
        recs.append({
            "idx": i,
            "patient_id": s.patient_id,
            "series_uid": "…" + s.series_uid[-12:],
            "n_nodules": len(s.nodules),
            "n_slices": int(s.rows["z"].nunique()),
            "n_patches": len(s.rows),
            "z_range": f"{int(s.rows['z'].min())}-{int(s.rows['z'].max())}",
            "split": "/".join(s.splits),
            "diameter_mm": ", ".join(f"{d:.1f}" for d in diam),
        })
    return pd.DataFrame(recs)


def resolve_sample(scans: list[ScanInfo], sample: str | None) -> int:
    """`None` → 0; số không có 0 đứng đầu → chỉ số; còn lại khớp patient_id / series_uid (đúng, rồi hậu tố)."""
    if not scans:
        raise SystemExit("Không có scan nào sau khi lọc.")
    if sample is None or sample == "":
        return 0
    s = sample.strip()
    if s.isdigit() and (s == "0" or not s.startswith("0")):
        k = int(s)
        if not 0 <= k < len(scans):
            raise SystemExit(f"--sample {k} ngoài khoảng [0, {len(scans) - 1}]")
        return k
    for i, sc in enumerate(scans):
        if s == sc.patient_id or s == sc.series_uid:
            return i
    low = s.lower()
    hits = [i for i, sc in enumerate(scans)
            if sc.patient_id.lower().endswith(low) or (len(s) >= 6 and sc.series_uid.endswith(s))]
    if len(hits) >= 1:
        if len(hits) > 1:
            print(f"--sample {s!r} khớp {len(hits)} scan, mở scan đầu tiên ({scans[hits[0]].patient_id})")
        return hits[0]
    raise SystemExit(f"--sample {s!r} không khớp patient_id / series_uid nào (dùng --list để xem danh sách)")


# ---------------------------------------------------------------------------
# Đọc CT gốc (đúng cách preprocess_* đã đọc)
# ---------------------------------------------------------------------------
def default_raw_dir(dataset: str) -> Path | None:
    env = os.environ.get(ENV_RAW[dataset])
    if env:
        return Path(env)
    if dataset == "nsclc":
        return DEFAULT_NSCLC_RAW
    cfg_path = DATA_CFG.get("paths", {}).get(CFG_RAW_KEY[dataset])
    if cfg_path and Path(cfg_path).is_dir():
        return Path(cfg_path)
    if LOCAL_RAW[dataset].is_dir():
        return LOCAL_RAW[dataset]
    return None


@dataclass
class Volume:
    hu: np.ndarray                              # float32 (Z, Y, X), đã floor_hu như extract_scan_patches
    spacing_zyx: tuple[float, float, float]
    source: str


class CTLoader:
    def __init__(self, dataset: str, raw_dir: Path | None, index_dir: Path):
        self.dataset, self.raw_dir, self.index_dir = dataset, raw_dir, index_dir
        self._index: pd.DataFrame | None = None

    def _lookup(self) -> pd.DataFrame:
        if self._index is None:
            name = "luna16_scans.csv" if self.dataset == "luna16" else "ct_scans.csv"
            path = self.index_dir / name
            if not path.is_file():
                raise FileNotFoundError(f"không thấy chỉ mục {path} (truyền --index-dir)")
            self._index = pd.read_csv(path, dtype={"series_uid": str, "patient_id": str,
                                                   "ct_rel_dir": str, "mhd_rel_path": str}).set_index("series_uid")
        return self._index

    def load(self, scan: ScanInfo) -> Volume:
        if self.raw_dir is None:
            raise FileNotFoundError(f"chưa có thư mục CT gốc cho {self.dataset}: truyền --raw-dir hoặc đặt "
                                    f"biến môi trường {ENV_RAW[self.dataset]}")
        if self.dataset == "luna16":
            import SimpleITK as sitk

            rel = self._lookup().loc[scan.series_uid, "mhd_rel_path"]
            path = self.raw_dir / rel
            img = sitk.ReadImage(str(path))
            vol = sitk.GetArrayFromImage(img).astype(np.float32)  # (Z, Y, X) như process_luna16_scan
            sx, sy, sz = img.GetSpacing()
            spacing = (float(sz), float(sy), float(sx))
        else:
            from src.data.preprocess_lidc import read_ct_series

            if self.dataset == "nsclc":
                path = self.raw_dir / "CT" / f"{scan.patient_id}__{scan.series_uid}"
            else:
                path = self.raw_dir / self._lookup().loc[scan.series_uid, "ct_rel_dir"]
            ct = read_ct_series(path)
            vol, spacing = ct.vol_zyx, tuple(float(s) for s in ct.spacing_zyx)
        return Volume(hu=floor_hu(vol, HU_FLOOR), spacing_zyx=spacing, source=str(path))


def verify_scan(vol: Volume, scan: ScanInfo, data: InterimData) -> dict[str, Any]:
    """Cắt lại mọi patch của scan bằng `crop_patch` trên thể tích vừa đọc, so từng pixel với `patches_hu.npy`."""
    n_ok, bad, max_diff = 0, [], 0
    for ridx, r in scan.rows.iterrows():
        z, cy, cx = int(r["z"]), int(r["cy"]), int(r["cx"])
        if not 0 <= z < vol.hu.shape[0]:
            bad.append(str(r["patch_id"]))
            continue
        re_crop = np.clip(np.rint(crop_patch(vol.hu[z], cy, cx, PATCH_SIZE, pad_value=PAD_HU)), -32768, 32767)
        diff = int(np.abs(re_crop.astype(np.int32) - np.asarray(data.hu[ridx], dtype=np.int32)).max())
        max_diff = max(max_diff, diff)
        if diff == 0:
            n_ok += 1
        else:
            bad.append(str(r["patch_id"]))
    return {"n_ok": n_ok, "n": len(scan.rows), "bad": bad, "max_abs_diff_hu": max_diff}


# ---------------------------------------------------------------------------
# Giao diện
# ---------------------------------------------------------------------------
class Viewer:
    def __init__(self, data: InterimData, scans: list[ScanInfo], loader: CTLoader, start: int, split_filter: str):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, CheckButtons, RadioButtons

        for key in ("keymap.back", "keymap.forward", "keymap.save", "keymap.fullscreen", "keymap.grid",
                    "keymap.xscale", "keymap.yscale"):
            plt.rcParams[key] = []  # tránh xung đột ←/→/c/s/... với phím điều hướng của công cụ
        self.plt = plt
        self.data, self.scans, self.loader, self.split_filter = data, scans, loader, split_filter
        self.si = start
        self.z = 0
        self.sel = 0                     # patch được chọn trong các patch của lát hiện tại
        self.nod_ptr = -1                # con trỏ Jump Nodule
        self.window_name = "Phổi"
        self.show_box, self.show_gt = True, True
        self.vol: Volume | None = None
        self.load_error: str | None = None
        self.verify: dict[str, Any] | None = None
        self._overlay: list = []
        self._slider = None
        self._z_marks: list = []

        self.fig = plt.figure(figsize=(15.5, 8.6))
        self.fig.canvas.manager.set_window_title(f"view_ct_nodules — {data.dataset}") if self.fig.canvas.manager else None
        self.ax_ct = self.fig.add_axes([0.02, 0.17, 0.56, 0.76])
        self.ax_patch = self.fig.add_axes([0.64, 0.53, 0.30, 0.40])
        self.ax_info = self.fig.add_axes([0.62, 0.155, 0.37, 0.345])
        self.ax_info.axis("off")
        self.ax_slider_pos = [0.08, 0.095, 0.50, 0.035]
        self.ct_img = self.ax_ct.imshow(np.zeros((PATCH_SIZE, PATCH_SIZE)), cmap="gray", vmin=0, vmax=1,
                                        interpolation="nearest")
        self.patch_img = self.ax_patch.imshow(np.zeros((PATCH_SIZE, PATCH_SIZE)), cmap="gray", vmin=0, vmax=1,
                                              interpolation="nearest")
        for ax in (self.ax_ct, self.ax_patch):
            ax.set_xticks([])
            ax.set_yticks([])
        self.ct_msg = self.ax_ct.text(0.5, 0.5, "", transform=self.ax_ct.transAxes, ha="center", va="center",
                                      color="orange", fontsize=11, wrap=True)
        self.patch_msg = self.ax_patch.text(0.5, 0.5, "", transform=self.ax_patch.transAxes, ha="center",
                                            va="center", color="white", fontsize=11,
                                            bbox=dict(facecolor="black", alpha=0.7, edgecolor="none"))
        self.info_txt = self.ax_info.text(0.0, 1.0, "", va="top", ha="left", fontsize=8.5,
                                          linespacing=1.3)  # DejaVu Sans Mono thiếu glyph ấ/ố/ổ/ử

        self.btn_prev = Button(self.fig.add_axes([0.62, 0.085, 0.08, 0.05]), "◀ Prev Scan")
        self.btn_next = Button(self.fig.add_axes([0.71, 0.085, 0.08, 0.05]), "Next Scan ▶")
        self.btn_jump = Button(self.fig.add_axes([0.80, 0.085, 0.085, 0.05]), "Jump Nodule")
        self.radio = RadioButtons(self.fig.add_axes([0.895, 0.02, 0.095, 0.12]), list(WINDOWS), active=0)
        self.radio.ax.set_title("Cửa sổ HU (w)", fontsize=8)
        self.checks = CheckButtons(self.fig.add_axes([0.62, 0.015, 0.26, 0.06]),
                                   ["Khung cắt 64×64 (x)", "Viền GT trên full CT (m)"], [True, True])
        self.btn_prev.on_clicked(lambda _e: self.change_scan(-1))
        self.btn_next.on_clicked(lambda _e: self.change_scan(+1))
        self.btn_jump.on_clicked(lambda _e: self.jump_nodule())
        self.radio.on_clicked(self.set_window)
        self.checks.on_clicked(self._on_check)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.text(0.02, 0.02, "←/→ ↑/↓ cuộn chuột: ±1 lát · PgUp/PgDn: ±10 · n: Jump Nodule · c: đổi patch "
                                  "· , / .: scan trước/sau", fontsize=8, color="#555555")
        self.load_scan(self.si)

    # ----- trạng thái -----
    @property
    def scan(self) -> ScanInfo:
        return self.scans[self.si]

    @property
    def n_z(self) -> int:
        if self.vol is not None:
            return int(self.vol.hu.shape[0])
        return int(self.scan.rows["z"].max()) + 1

    def rows_at(self, z: int) -> pd.DataFrame:
        r = self.scan.rows
        return r[r["z"] == z].sort_values("nodule_idx")

    # ----- tải scan -----
    def load_scan(self, si: int) -> None:
        self.si = si % len(self.scans)
        sc = self.scan
        print(f"[{self.si + 1}/{len(self.scans)}] Đọc CT {sc.patient_id} ({sc.series_uid}) …", flush=True)
        self.vol, self.load_error, self.verify = None, None, None
        try:
            self.vol = self.loader.load(sc)
            self.verify = verify_scan(self.vol, sc, self.data)
            v = self.verify
            msg = "KHỚP 100%" if v["n_ok"] == v["n"] else f"LỆCH {len(v['bad'])} patch (max |Δ| {v['max_abs_diff_hu']} HU)"
            print(f"   Z={self.vol.hu.shape[0]}, shape={self.vol.hu.shape}, spacing(z,y,x)="
                  f"{tuple(round(s, 4) for s in self.vol.spacing_zyx)} · khớp pixel {v['n_ok']}/{v['n']} patch → {msg}",
                  flush=True)
        except Exception as exc:  # noqa: BLE001 — vẫn cho xem patch dù không đọc được CT gốc
            self.load_error = f"{type(exc).__name__}: {exc}"
            print(f"   ⚠ Không đọc được CT gốc: {self.load_error}", file=sys.stderr, flush=True)
        self.nod_ptr = -1
        self._build_slider()
        self.jump_nodule()

    def _build_slider(self) -> None:
        from matplotlib.widgets import Slider

        if self._slider is not None:
            self.fig.delaxes(self._slider.ax)
        ax = self.fig.add_axes(self.ax_slider_pos)
        zmax = max(self.n_z - 1, 1)
        self._slider = Slider(ax, "z", 0, zmax, valinit=0, valstep=1, valfmt="%d", color="#8fa8c8")
        for nod in self.scan.nodules:
            color = SPLIT_COLORS.get(nod["split"].split("/")[0], SPLIT_COLORS["none"])
            for z in nod["z_list"]:
                ax.axvline(z, color=color, lw=1.6, alpha=0.9, zorder=1)
            ax.text(nod["z_center"], 1.15, f"n{nod['nodule_idx']:02d}", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=7, color=color, clip_on=False)
        self._slider.on_changed(self._on_slider)

    # ----- điều hướng -----
    def _on_slider(self, val: float) -> None:
        z = int(round(val))
        if z != self.z:
            self.z = z
            self.sel = 0
        self.render()

    def set_z(self, z: int, sel: int | None = None) -> None:
        z = int(np.clip(z, 0, self.n_z - 1))
        self.z = z
        self.sel = 0 if sel is None else sel
        if self._slider is not None and int(self._slider.val) != z:
            self._slider.eventson = False
            self._slider.set_val(z)
            self._slider.eventson = True
        self.render()

    def step(self, dz: int) -> None:
        self.set_z(self.z + dz)

    def change_scan(self, d: int) -> None:
        self.load_scan(self.si + d)

    def jump_nodule(self) -> None:
        nods = self.scan.nodules
        if not nods:
            self.set_z(self.n_z // 2)
            return
        self.nod_ptr = (self.nod_ptr + 1) % len(nods)
        nod = nods[self.nod_ptr]
        rows = self.rows_at(nod["z_center"])
        sel = int(np.flatnonzero(rows["nodule_idx"].to_numpy() == nod["nodule_idx"])[0]) if len(rows) else 0
        self.btn_jump.label.set_text(f"Jump Nodule {self.nod_ptr + 1}/{len(nods)}")
        self.set_z(nod["z_center"], sel=sel)

    def set_window(self, name: str) -> None:
        self.window_name = name
        self.render()

    def _on_check(self, _label: str) -> None:
        self.show_box, self.show_gt = self.checks.get_status()
        self.render()

    def _on_key(self, ev) -> None:
        k = ev.key
        if k in ("right", "up"):
            self.step(+1)
        elif k in ("left", "down"):
            self.step(-1)
        elif k == "pageup":
            self.step(+10)
        elif k == "pagedown":
            self.step(-10)
        elif k == "n":
            self.jump_nodule()
        elif k == "c":
            n = len(self.rows_at(self.z))
            if n > 1:
                self.sel = (self.sel + 1) % n
                self.render()
        elif k == "w":
            names = list(WINDOWS)
            self.radio.set_active((names.index(self.window_name) + 1) % len(names))
        elif k == "x":
            self.checks.set_active(0)
        elif k == "m":
            self.checks.set_active(1)
        elif k == ".":
            self.change_scan(+1)
        elif k == ",":
            self.change_scan(-1)

    def _on_scroll(self, ev) -> None:
        if ev.inaxes in (self.ax_ct, self.ax_patch, self._slider.ax if self._slider else None):
            self.step(+1 if ev.button == "up" else -1)

    def _on_click(self, ev) -> None:
        if ev.inaxes is not self.ax_ct or ev.xdata is None:
            return
        rows = self.rows_at(self.z)
        half = PATCH_SIZE // 2
        for k, (_, r) in enumerate(rows.iterrows()):
            x0, y0 = int(r["cx"]) - half, int(r["cy"]) - half
            if x0 - 0.5 <= ev.xdata <= x0 + PATCH_SIZE - 0.5 and y0 - 0.5 <= ev.ydata <= y0 + PATCH_SIZE - 0.5:
                self.sel = k
                self.render()
                return

    # ----- vẽ -----
    def _clear_overlay(self) -> None:
        for art in self._overlay:
            try:
                art.remove()
            except (ValueError, NotImplementedError, AttributeError):
                pass
        self._overlay = []

    def render(self) -> None:
        from matplotlib.patches import Rectangle

        self._clear_overlay()
        sc, z = self.scan, self.z
        lo, hi = WINDOWS[self.window_name]
        rows = self.rows_at(z)
        half = PATCH_SIZE // 2

        # --- trái: lát CT toàn cảnh ---
        if self.vol is not None:
            sl = self.vol.hu[z]
            self.ct_img.set_data(window_hu(sl, lo, hi))
            self.ct_img.set_extent((-0.5, sl.shape[1] - 0.5, sl.shape[0] - 0.5, -0.5))
            self.ax_ct.set_xlim(-0.5, sl.shape[1] - 0.5)
            self.ax_ct.set_ylim(sl.shape[0] - 0.5, -0.5)
            self.ct_msg.set_text("")
            sp = self.vol.spacing_zyx
            spacing = f"sp(z,y,x)={sp[0]:.2f}/{sp[1]:.3f}/{sp[2]:.3f} mm"
        else:
            self.ct_img.set_data(np.zeros((512, 512)))
            self.ct_img.set_extent((-0.5, 511.5, 511.5, -0.5))
            self.ct_msg.set_text(f"Không đọc được CT gốc\n{self.load_error}"[:400])
            spacing = "spacing ?"
        for k, (ridx, r) in enumerate(rows.iterrows()):
            x0, y0 = int(r["cx"]) - half, int(r["cy"]) - half  # đúng góc trên-trái của crop_patch
            color = SPLIT_COLORS.get(r["split"], SPLIT_COLORS["none"])
            if self.show_box:
                lw = 2.2 if k == self.sel else 1.3
                self._overlay.append(self.ax_ct.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), PATCH_SIZE, PATCH_SIZE,
                                                                    fill=False, ec=color, lw=lw)))
                self._overlay.append(self.ax_ct.text(
                    x0 - 0.5, y0 - 2.5, f"n{int(r['nodule_idx']):02d} | d={float(r['diameter_mm']):.1f}mm | {r['split']}",
                    color=color, fontsize=8, ha="left", va="bottom", clip_on=True,
                    bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=1)))
            if self.show_gt:
                m = np.asarray(self.data.masks[ridx])
                if m.any():
                    xs, ys = np.arange(PATCH_SIZE) + x0, np.arange(PATCH_SIZE) + y0
                    cs = self.ax_ct.contour(xs, ys, m.astype(np.float32), levels=[0.5], colors=GT_COLOR, linewidths=1.0)
                    self._overlay.append(cs)
        split_scan = "/".join(sc.splits)
        self.ax_ct.set_title(
            f"{self.data.dataset} | {sc.patient_id} | …{sc.series_uid[-10:]} | z={z}/{self.n_z - 1} | "
            f"{split_scan} | {spacing}", fontsize=9)

        # --- phải: patch 64×64 ---
        if len(rows):
            self.sel = min(self.sel, len(rows) - 1)
            ridx = rows.index[self.sel]
            r = rows.loc[ridx]
            self.patch_img.set_data(window_hu(np.asarray(self.data.hu[ridx], dtype=np.float32), lo, hi))
            self.patch_msg.set_text("")
            self.patch_msg.set_visible(False)
            m = np.asarray(self.data.masks[ridx])
            if m.any():
                self._overlay.append(self.ax_patch.contour(m.astype(np.float32), levels=[0.5], colors=GT_COLOR,
                                                           linewidths=1.2))
            self._overlay.extend(self.ax_patch.plot([half], [half], "+", color="yellow", ms=10, mew=1))
            color = SPLIT_COLORS.get(r["split"], SPLIT_COLORS["none"])
            for s in self.ax_patch.spines.values():
                s.set_edgecolor(color)
                s.set_linewidth(3)
            multi = f"  ({self.sel + 1}/{len(rows)} — phím c / bấm khung để đổi)" if len(rows) > 1 else ""
            self.ax_patch.set_title(f"Patch 64×64 · {r['patch_id']}{multi}", fontsize=9)
            match = "—"
            if self.vol is not None:
                re_crop = np.clip(np.rint(crop_patch(self.vol.hu[z], int(r["cy"]), int(r["cx"]), PATCH_SIZE,
                                                     pad_value=PAD_HU)), -32768, 32767).astype(np.int32)
                d = int(np.abs(re_crop - np.asarray(self.data.hu[ridx], dtype=np.int32)).max())
                match = "khớp 100% từng pixel" if d == 0 else f"LỆCH (max |Δ| = {d} HU)"
            lines = [
                f"patch_id: {r['patch_id']}",
                f"split: {r['split']}",
                f"nodule_idx: n{int(r['nodule_idx']):02d}   z={int(r['z'])}  (cx, cy)=({int(r['cx'])}, {int(r['cy'])})",
                f"diameter_mm: {float(r['diameter_mm']):.2f}"
                + (f"   (2D {float(r['diameter_2d_mm']):.2f})" if "diameter_2d_mm" in r else ""),
                f"area_nodule_px: {int(r['area_nodule_px'])}   area_union_px: {int(r['area_union_px'])}",
                f"touches_border: {bool(r['touches_border'])}",
                f"mean_hu: {float(r['mean_hu']):.1f}" if "mean_hu" in r else "",
                f"crop lại từ CT: {match}",
            ]
        else:
            self.patch_img.set_data(np.zeros((PATCH_SIZE, PATCH_SIZE)))
            self.patch_msg.set_text("Lát này không có patch cắt huấn luyện")
            self.patch_msg.set_visible(True)
            for s in self.ax_patch.spines.values():
                s.set_edgecolor("black")
                s.set_linewidth(1)
            self.ax_patch.set_title("Patch 64×64", fontsize=9)
            zs = sorted({z0 for n in sc.nodules for z0 in n["z_list"]})
            lines = [f"Lát z={z} không có patch.", f"Lát có nốt: {self._ranges(zs)}"]
        v = self.verify
        items = [f"n{n['nodule_idx']:02d} z{n['z_list'][0]}–{n['z_list'][-1]} d={n['diameter_mm']:.1f} {n['split']}"
                 for n in sc.nodules[:6]]
        nod_lines = ["   " + "  ·  ".join(items[i:i + 2]) for i in range(0, len(items), 2)]
        if len(sc.nodules) > 6:
            nod_lines.append(f"   … và {len(sc.nodules) - 6} nốt khác")
        lines += [
            "",
            f"Scan {self.si + 1}/{len(self.scans)} (lọc split={self.split_filter}) · {len(sc.nodules)} nốt, "
            f"{len(sc.rows)} patch",
            "Nốt trong scan:",
            *nod_lines,
            "Khớp pixel cả scan: " + ("—" if v is None else f"{v['n_ok']}/{v['n']} patch"
                                       + ("" if not v["bad"] else f" · lệch: {', '.join(v['bad'][:3])}")),
            f"Cửa sổ HU: {self.window_name} [{lo:.0f}, {hi:.0f}]",
        ]
        self.info_txt.set_text("\n".join(x for x in lines if x is not None))
        self.fig.canvas.draw_idle()

    @staticmethod
    def _ranges(zs: list[int]) -> str:
        if not zs:
            return "—"
        out, start, prev = [], zs[0], zs[0]
        for z in zs[1:] + [None]:
            if z is not None and z == prev + 1:
                prev = z
                continue
            out.append(f"{start}" if start == prev else f"{start}-{prev}")
            if z is not None:
                start = prev = z
        return ", ".join(out)

    def save(self, path: Path) -> None:
        self.fig.canvas.draw()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(path, dpi=110)
        print(f"   → {path}")


# ---------------------------------------------------------------------------
# Chế độ không giao diện (kiểm tra / xuất PNG)
# ---------------------------------------------------------------------------
def run_headless(viewer: Viewer, out_dir: Path, test_switch: bool, z_extra: int | None = None) -> int:
    """Render 1 lát có nốt + 1 lát không có nốt, đi qua các callback chính; trả mã thoát (0 = ổn)."""
    sc = viewer.scan
    tag = f"{viewer.data.dataset}_{sc.patient_id}"
    if z_extra is not None:
        viewer.set_z(z_extra)
        viewer.save(out_dir / f"{tag}_z{viewer.z:03d}_requested.png")
        viewer.nod_ptr = -1
    ok = viewer.vol is not None and viewer.verify is not None and viewer.verify["n_ok"] == viewer.verify["n"]
    if viewer.scan.nodules and viewer.nod_ptr < 0:
        viewer.jump_nodule()
    z_nod = viewer.z
    assert len(viewer.rows_at(z_nod)) > 0, "lát sau Jump Nodule phải có patch"
    viewer.save(out_dir / f"{tag}_z{z_nod:03d}_nodule.png")
    names = list(WINDOWS)
    viewer.radio.set_active(names.index("Trung thất"))  # đi qua đúng callback của RadioButtons
    assert viewer.window_name == "Trung thất"
    viewer.save(out_dir / f"{tag}_z{z_nod:03d}_mediastinum.png")
    viewer.radio.set_active(names.index("Phổi"))
    nod_z = set(sc.rows["z"].astype(int))
    z_empty = next((z for z in range(viewer.n_z) if z not in nod_z), None)
    if z_empty is not None:
        viewer.set_z(z_empty)
        assert len(viewer.rows_at(z_empty)) == 0
        viewer.save(out_dir / f"{tag}_z{z_empty:03d}_empty.png")
    viewer.checks.set_active(0)
    viewer.checks.set_active(1)
    viewer.step(+1)
    viewer.step(-1)
    viewer.checks.set_active(0)
    viewer.checks.set_active(1)
    if test_switch and len(viewer.scans) > 1:
        viewer.change_scan(+1)
        ok = ok and viewer.verify is not None and viewer.verify["n_ok"] == viewer.verify["n"]
        viewer.save(out_dir / f"{viewer.data.dataset}_{viewer.scan.patient_id}_next_z{viewer.z:03d}.png")
        viewer.change_scan(-1)
    print("Kết quả kiểm tra headless:", "ĐẠT (khớp pixel 100%)" if ok else "KHÔNG ĐẠT")
    return 0 if ok else 1


def run_verify_all(data: InterimData, scans: list[ScanInfo], loader: CTLoader, limit: int | None) -> int:
    todo = scans[:limit] if limit else scans
    n_ok = n_all = n_fail = 0
    for i, sc in enumerate(todo):
        try:
            v = verify_scan(loader.load(sc), sc, data)
        except Exception as exc:  # noqa: BLE001
            n_fail += 1
            print(f"[{i + 1}/{len(todo)}] {sc.patient_id}: ⚠ {type(exc).__name__}: {exc}")
            continue
        n_ok += v["n_ok"]
        n_all += v["n"]
        flag = "OK" if v["n_ok"] == v["n"] else f"LỆCH {v['bad'][:3]}"
        print(f"[{i + 1}/{len(todo)}] {sc.patient_id} …{sc.series_uid[-8:]}: {v['n_ok']}/{v['n']} {flag}", flush=True)
    print(f"Tổng: khớp pixel {n_ok}/{n_all} patch, {n_fail} scan không đọc được")
    return 0 if n_ok == n_all and n_fail == 0 else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
EXAMPLES = """\
Lệnh mẫu (chạy từ gốc repo):
  # NSCLC-Radiogenomics (CT gốc mặc định ở data/NSCLC-Radiogenomics)
  uv run python tools/view_ct_nodules.py --dataset nsclc --list
  uv run python tools/view_ct_nodules.py --dataset nsclc --sample R01-001
  # LUNA16 (CT .mhd; mặc định D:/GG_1/.../DATASET/LUNA16 hoặc MV_LUNA16_DIR)
  uv run python tools/view_ct_nodules.py --dataset luna16 --split test --list
  uv run python tools/view_ct_nodules.py --dataset luna16 --split test --sample 0
  uv run python tools/view_ct_nodules.py --dataset luna16 --raw-dir "D:/.../LUNA16" --sample LIDC-IDRI-1002 --z 241
  # LIDC-IDRI (CT DICOM; mặc định D:/GG_1/.../DATASET/LIDC-IDRI hoặc MV_LIDC_DIR)
  uv run python tools/view_ct_nodules.py --dataset lidc --sample 0001
  uv run python tools/view_ct_nodules.py --dataset lidc --split val --sample 3
  # Không mở cửa sổ: xuất PNG lát có nốt / không có nốt + kiểm tra khớp pixel
  uv run python tools/view_ct_nodules.py --dataset nsclc --sample 0 --save-dir <thư mục PNG>
  uv run python tools/view_ct_nodules.py --dataset nsclc --verify-all
"""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--sample", default=None,
                   help="patient_id (R01-001, LIDC-IDRI-0001, hậu tố 0001), series_uid (hoặc ≥6 ký tự cuối) "
                        "hoặc chỉ số 0, 1, 2… trong danh sách đã lọc; bỏ trống = scan đầu tiên")
    p.add_argument("--split", choices=SPLITS, default="all", help="Chỉ giữ scan có patch thuộc tập này")
    p.add_argument("--raw-dir", default=None, help="Thư mục CT gốc của bộ dữ liệu (xem docstring về mặc định)")
    p.add_argument("--interim-dir", default=None, help="Mặc định data/interim/<dataset>")
    p.add_argument("--splits", default=None, help="Mặc định data/splits/<dataset>.json")
    p.add_argument("--index-dir", default=str(REPO_ROOT / "data" / "index"),
                   help="Chỉ mục Phase 1 (luna16_scans.csv / ct_scans.csv) cho LUNA16/LIDC")
    p.add_argument("--z", type=int, default=None,
                   help="Lát mở đầu (mặc định lát giữa của nốt đầu tiên); với --save-dir thì xuất thêm lát này")
    p.add_argument("--list", action="store_true", help="In bảng scan (số nốt, số lát, tập, đường kính) rồi thoát")
    p.add_argument("--save-dir", default=None,
                   help="Không mở cửa sổ: render lát có nốt + lát không có nốt ra PNG và kiểm tra khớp pixel")
    p.add_argument("--test-switch", action="store_true", help="Với --save-dir: thử thêm Next/Prev Scan")
    p.add_argument("--verify-all", action="store_true", help="Kiểm tra khớp pixel mọi scan đã lọc rồi thoát")
    p.add_argument("--limit", type=int, default=None, help="Với --verify-all: chỉ N scan đầu")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ds = args.dataset
    interim = Path(args.interim_dir) if args.interim_dir else REPO_ROOT / "data" / "interim" / ds
    splits = Path(args.splits) if args.splits else REPO_ROOT / "data" / "splits" / f"{ds}.json"
    data = InterimData(ds, interim, splits)
    scans = data.filtered(args.split)
    if args.list:
        tab = list_table(scans)
        with pd.option_context("display.max_rows", None, "display.width", 200, "display.max_colwidth", 60):
            print(tab.to_string(index=False) if len(tab) else "(trống)")
        print(f"\n{ds}: {len(scans)} scan (split={args.split}), {sum(len(s.rows) for s in scans)} patch, "
              f"{sum(len(s.nodules) for s in scans)} nốt")
        return 0
    raw = Path(args.raw_dir) if args.raw_dir else default_raw_dir(ds)
    print(f"{ds}: CT gốc = {raw if raw else '(chưa có — truyền --raw-dir)'}; interim = {interim}")
    loader = CTLoader(ds, raw, Path(args.index_dir))
    if args.verify_all:
        return run_verify_all(data, scans, loader, args.limit)
    start = resolve_sample(scans, args.sample)
    if args.save_dir:
        import matplotlib

        matplotlib.use("Agg")
    viewer = Viewer(data, scans, loader, start, args.split)
    if args.save_dir:
        return run_headless(viewer, Path(args.save_dir), args.test_switch, args.z)
    if args.z is not None:
        viewer.set_z(args.z)
    print(EXAMPLES.split("\n")[0] + " xem --help. Đóng cửa sổ để thoát.")
    viewer.plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
