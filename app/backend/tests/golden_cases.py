"""Chọn ca cho golden test §11.4 từ dữ liệu thật ở Local (tự bỏ qua nếu thiếu dữ liệu — CI không có dữ liệu y tế).

- NSCLC: `data/processed/nsclc/{test.h5, patches.csv}` + DICOM gốc `data/NSCLC-Radiogenomics/CT/<pid>__<uid>/`.
- LUNA16: `data/processed/luna16/{test.h5, patches.csv}` + `.mhd` gốc ở `CAAFSEG_LUNA16_RAW` hoặc `raw_dir` ghi trong
  `data/interim/luna16/preprocess_summary.json`. Chỉ chọn scan hướng đơn vị: 11 scan LUNA16 nằm sấp
  (direction `-1 0 0 0 -1 0 0 0 1`) được `preprocess_luna16` (đóng băng) cắt trên mảng gốc chưa lật, còn `caafseg.io`
  ép mọi ảnh về hướng chuẩn — khác biệt có chủ đích, ghi ở OPEN_ISSUES I4.
Tâm patch = cột `cy`, `cx` của `patches.csv` = trọng tâm 3D (làm tròn) của mặt nạ thật (`center_mode: 3d`).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import yaml

from conftest import REPO_ROOT

N_CASES = 5


def _h5_index(h5_path: Path) -> tuple[dict[str, int], np.ndarray]:
    import h5py

    with h5py.File(h5_path, "r") as f:
        pids = [p.decode() if isinstance(p, bytes) else str(p) for p in f["patch_id"][:]]
        img = np.asarray(f["image"][:])
    return {p: i for i, p in enumerate(pids)}, img


def luna16_raw_dir() -> Path | None:
    env = os.environ.get("CAAFSEG_LUNA16_RAW")
    if env:
        return Path(env)
    summ = REPO_ROOT / "data" / "interim" / "luna16" / "preprocess_summary.json"
    if summ.is_file():
        return Path(json.loads(summ.read_text(encoding="utf-8")).get("raw_dir", ""))
    return None


def nsclc_cases(n: int = N_CASES) -> list[dict]:
    import pandas as pd

    proc = REPO_ROOT / "data" / "processed" / "nsclc"
    ct_root = REPO_ROOT / "data" / "NSCLC-Radiogenomics" / "CT"
    if not (proc / "test.h5").is_file() or not (proc / "patches.csv").is_file() or not ct_root.is_dir():
        return []
    pc = pd.read_csv(proc / "patches.csv", dtype={"patient_id": str, "series_uid": str})
    idx, img = _h5_index(proc / "test.h5")
    out = []
    for (pid, uid), g in sorted(pc.groupby(["patient_id", "series_uid"]), key=lambda t: t[0]):
        ct_dir = ct_root / f"{pid}__{uid}"
        if not ct_dir.is_dir():
            continue
        g = g.sort_values("z")
        out.append({"dataset": "nsclc", "case": pid, "path": ct_dir, "zs": g["z"].tolist(),
                    "cy": int(g["cy"].iloc[0]), "cx": int(g["cx"].iloc[0]), "patch_ids": g["patch_id"].tolist(),
                    "image": img[[idx[p] for p in g["patch_id"]]]})
        if len(out) >= n:
            break
    return out


def luna16_cases(n: int = N_CASES) -> list[dict]:
    import pandas as pd

    proc = REPO_ROOT / "data" / "processed" / "luna16"
    scans_csv = REPO_ROOT / "data" / "index" / "luna16_scans.csv"
    raw = luna16_raw_dir()
    if raw is None or not raw.is_dir() or not (proc / "test.h5").is_file() or not scans_csv.is_file():
        return []
    scans = pd.read_csv(scans_csv, dtype={"series_uid": str})
    scans = scans[scans["direction_is_identity"].astype(str) == "True"].set_index("series_uid")
    pc = pd.read_csv(proc / "patches.csv", dtype={"patient_id": str, "series_uid": str})
    idx, img = _h5_index(proc / "test.h5")
    pc = pc[pc["patch_id"].isin(idx)]
    out, seen = [], set()
    for (uid, nod), g in sorted(pc.groupby(["series_uid", "nodule_idx"]), key=lambda t: t[0]):
        if uid in seen or uid not in scans.index:
            continue
        mhd = raw / str(scans.loc[uid, "mhd_rel_path"])
        if not mhd.is_file():
            continue
        g = g.sort_values("z")
        seen.add(uid)
        out.append({"dataset": "luna16", "case": f"{g['patient_id'].iloc[0]}_n{int(nod):02d}", "path": mhd,
                    "zs": g["z"].tolist(), "cy": int(g["cy"].iloc[0]), "cx": int(g["cx"].iloc[0]),
                    "patch_ids": g["patch_id"].tolist(), "image": img[[idx[p] for p in g["patch_id"]]]})
        if len(out) >= n:
            break
    return out


def model_store() -> Path:
    return Path(os.environ.get("CAAFSEG_MODEL_STORE", REPO_ROOT / "models"))


def find_bundles() -> list[Path]:
    store = model_store()
    if not store.is_dir():
        return []
    # Chỉ bundle phân đoạn: bundle Detector 3D (`task: detect`, Phase 15, registry_detect.yaml) dùng chung MODEL_STORE
    # nhưng không theo lược đồ caafseg.bundle (§11.1) và có golden riêng (parity ONNX trong bundle.yaml.runtime).
    return sorted(p.parent for p in store.glob("*/*/bundle.yaml")
                  if (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("task", "segment") != "detect")
