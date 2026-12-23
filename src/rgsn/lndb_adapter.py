"""Bộ chuyển đổi LNDb cho đánh giá ngoại viện (PLAN 20.2b, SPECS §20.7). Không cần torch.

    python -m src.rgsn.lndb_adapter --work-dir /content/lndb_raw [--cache-dir <Drive>] [--parts 0 1 2 3 4 5] [--save-cache] [--labels-only]

LNDb: bản ghi Zenodo 7153205, giấy phép CC BY-NC-ND 4.0 — chỉ tải về máy chạy, không đưa CT, mặt nạ hay bảng nhãn vào git hoặc gói báo cáo.
236 CT của tập huấn luyện nằm trong **sáu** tệp `data0.rar` … `data5.rar` (~24 GB), nhãn trong `trainset_csv.zip` và `masks.rar`.

Cấu trúc nhãn (đã kiểm trên toàn bộ 480 mặt nạ thật):
- `trainCTs.csv`: `RadN` = số bác sĩ đọc ca;
- `trainNodules_gt.csv`: mỗi dòng là một tổn thương đã gộp. `RadID` và `RadFindingID` là hai danh sách song song;
- `LNDb-XXXX_radR.mhd`: giá trị voxel = `FindingID` **riêng của bác sĩ R**, tức `RadFindingID` ở vị trí của R, không phải `FindingID` đã gộp;
- `Volume` bị chặn dưới ở 4/3·π·1,5³ = 14,137 mm³: nốt < 3 mm có đúng giá trị này. Vì vậy "≥ 3 mm" phải là `Volume` **lớn hơn** mức chặn.

Quy tắc khóa trước khi chấm (`classify_findings`):
- nốt đích: `Nodule = 1`, d ≥ 3 mm, `AgrLevel ≥ 2` (ca có 1 bác sĩ: `≥ 1`), có mặt nạ. Mặt nạ chuẩn = đồng thuận `votes ≥ ceil(n_seg / 2)`;
- vùng bỏ qua: mọi tổn thương còn lại (nốt < 3 mm, nốt không đủ đồng thuận, `Nodule = 0`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

RECORD_API = "https://zenodo.org/api/records/7153205"
USER_AGENT = "python-urllib"
# MD5 công bố trên Zenodo (ghim lại để phát hiện bản ghi bị đổi)
MD5 = {
    "trainset_csv.zip": "c7ac298821f6d856aa2d4580911746b4", "masks.rar": "858fe9380cc5c665f610a21fd04cf34e",
    "data0.rar": "2d244a4c76b1fbab9cf584f5e361d406", "data1.rar": "5b06e281e78bb1dbbe0a8e2faf3f0b3f",
    "data2.rar": "3c6c17ef25fb12e33a1460644dd7d446", "data3.rar": "8412cfed179b61f967f10e61dba45e70",
    "data4.rar": "9fa346394ca2c26100bb630c0db01205", "data5.rar": "aa67b68d1cf2e9182cdd94636aabc0b8",
}
DATA_PARTS = (0, 1, 2, 3, 4, 5)
N_CASES, N_MASKS = 236, 480
V_FLOOR_MM3 = 4.0 / 3.0 * math.pi * 1.5 ** 3        # thể tích cầu 3 mm; LNDb ghi đúng giá trị này cho nốt nhỏ hơn
V_RTOL = 1e-4
IGNORED_DEFAULT_R_MM = 5.0                           # [A] tổn thương không có kích thước: như LUNA16 (10 mm → r = 5)
IGNORED_MIN_R_MM = 3.0                               # [A] bằng bán kính trúng tối thiểu của luật dự án
_CT_RE = re.compile(r"^LNDb-(\d{4})\.mhd$")
_MASK_RE = re.compile(r"^LNDb-(\d{4})_rad(\d+)\.(?:mhd|npz)$")
_MET_DTYPE = {"MET_UCHAR": np.uint8, "MET_SHORT": np.dtype("<i2"), "MET_USHORT": np.dtype("<u2"), "MET_FLOAT": np.dtype("<f4")}


def case_name(lndb_id: int) -> str:
    return f"LNDb-{int(lndb_id):04d}"


# ---------------------------------------------------------------------------
# Tải và giải nén
# ---------------------------------------------------------------------------
def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while chunk := fh.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def record_files(api: str = RECORD_API) -> dict[str, dict[str, Any]]:
    """`{tên: {url, size, md5}}` từ API Zenodo; báo lỗi nếu MD5 khác bản đã ghim."""
    req = urllib.request.Request(api, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        rec = json.load(r)
    out = {}
    for f in rec["files"]:
        md5 = str(f["checksum"]).removeprefix("md5:")
        if f["key"] in MD5 and md5 != MD5[f["key"]]:
            raise RuntimeError(f"MD5 của {f['key']} trên Zenodo đã đổi — kiểm lại phiên bản bản ghi trước khi chấm")
        out[f["key"]] = {"url": f["links"]["self"], "size": int(f["size"]), "md5": md5}
    return out


def download(url: str, dst: Path, size: int, md5: str, tries: int = 5) -> Path:
    """Tải có nối tiếp (`Range`) vào `<dst>.part`, kiểm kích thước và MD5 rồi mới đổi tên."""
    if dst.is_file() and dst.stat().st_size == size and file_md5(dst) == md5:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    err: Exception | None = None
    for k in range(tries):
        have = part.stat().st_size if part.is_file() else 0
        if have > size:
            part.unlink()
            have = 0
        try:
            if have < size:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **({"Range": f"bytes={have}-"} if have else {})})
                with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if have and r.status == 206 else "wb") as fo:
                    shutil.copyfileobj(r, fo, 4 << 20)
            if part.stat().st_size == size:
                if file_md5(part) == md5:
                    part.replace(dst)
                    return dst
                part.unlink()
                err = RuntimeError(f"{dst.name}: MD5 sai")
        except OSError as e:
            err = e
        time.sleep(min(30, 3 * (k + 1)))
    raise RuntimeError(f"không tải được {dst.name} sau {tries} lần: {err}")


def extract_commands(archive: Path, out: Path) -> list[list[str]]:
    """Lệnh giải nén theo thứ tự thử: `7z` (cần p7zip-rar), `unrar`, `bsdtar` (libarchive)."""
    cmds = []
    if exe := shutil.which("7z"):
        cmds.append([exe, "x", "-y", f"-o{out}", str(archive)])
    if exe := shutil.which("unrar"):
        cmds.append([exe, "x", "-y", "-idq", str(archive), f"{out}/"])
    if exe := shutil.which("bsdtar"):
        cmds.append([exe, "-xf", str(archive), "-C", str(out)])
    return cmds


def mhd_header(path: Path) -> dict[str, str]:
    lines = path.read_text(encoding="latin-1").splitlines()
    return {k.strip(): v.strip() for k, v in (ln.split("=", 1) for ln in lines if "=" in ln)}


def incomplete_mhd(root: Path) -> list[str]:
    """Các `.mhd` thiếu hoặc cụt tệp `.raw`."""
    bad = []
    for p in sorted(root.rglob("*.mhd")):
        h = mhd_header(p)
        want = math.prod(int(v) for v in h["DimSize"].split()) * np.dtype(_MET_DTYPE[h["ElementType"]]).itemsize
        raw = p.parent / h["ElementDataFile"]
        if not raw.is_file() or raw.stat().st_size != want:
            bad.append(p.name)
    return bad


def extract(archive: Path, out: Path) -> Path:
    """Giải nén vào thư mục riêng; chuyển sang công cụ kế tiếp nếu lỗi hoặc còn tệp cụt."""
    errors = []
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(out)
        return out
    cmds = extract_commands(archive, out)
    if not cmds:
        raise RuntimeError("không có 7z / unrar / bsdtar — cài: apt-get install -y p7zip-full p7zip-rar unrar libarchive-tools")
    for cmd in cmds:
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace")
        bad = incomplete_mhd(out)
        if r.returncode == 0 and not bad and any(out.rglob("*.mhd")):
            return out
        errors.append(f"{Path(cmd[0]).name}: mã {r.returncode}, {len(bad)} tệp cụt, {r.stderr.strip()[-200:]}")
    raise RuntimeError(f"không giải nén được {archive.name}: " + " | ".join(errors))


def compact_mask(mhd: Path, dst: Path) -> None:
    """Mặt nạ `.mhd` (~86 MB) → `.npz` thưa (vài KB) cùng hình học. Mặt nạ LNDb gần như toàn số 0."""
    h = mhd_header(mhd)
    nx, ny, nz = (int(v) for v in h["DimSize"].split())
    raw = np.fromfile(mhd.parent / h["ElementDataFile"], _MET_DTYPE[h["ElementType"]])
    if raw.size != nx * ny * nz:
        raise ValueError(f"{mhd.name}: .raw có {raw.size} voxel, cần {nx * ny * nz}")
    idx = np.flatnonzero(raw)

    def nums(*keys):
        return np.array([float(v) for v in next(h[k] for k in keys if k in h).split()])

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp.npz")
    np.savez_compressed(tmp, idx=idx, val=raw[idx].astype(np.int32), shape=np.array([nz, ny, nx]), spacing=nums("ElementSpacing"),
                        origin=nums("Offset", "Position", "Origin"), direction=nums("TransformMatrix", "Rotation", "Orientation"))
    tmp.replace(dst)


def prepare(work: Path, cache_dir: Path | None = None, parts: Sequence[int] = DATA_PARTS, save_cache: bool = False,
            workers: int = 3, labels_only: bool = False) -> dict[str, Any]:
    """Tải + giải nén vào `work/{csv,masks,ct}`. Từng gói có dấu `_DONE_<gói>` nên chạy lại chỉ làm phần còn thiếu."""
    work.mkdir(parents=True, exist_ok=True)
    names = ["trainset_csv.zip", "masks.rar"] + ([] if labels_only else [f"data{i}.rar" for i in parts])
    todo = [n for n in names if not (work / f"_DONE_{n}").exists()]
    files = record_files() if todo else {}

    def one(name: str) -> None:
        t0, info = time.time(), files[name]
        cached = cache_dir / name if cache_dir else None
        arc = work / "archives" / name
        if cached and cached.is_file() and cached.stat().st_size == info["size"]:
            arc.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cached, arc)                  # MD5 kiểm ngay ở download() bên dưới
        download(info["url"], arc, info["size"], info["md5"])
        if cached and save_cache and not cached.is_file():
            cached.parent.mkdir(parents=True, exist_ok=True)
            tmp = cached.with_name(cached.name + ".part")
            shutil.copyfile(arc, tmp)
            tmp.replace(cached)
        tmp_dir = work / "unpack" / name.split(".")[0]
        extract(arc, tmp_dir)
        n = 0
        if name.endswith(".zip"):
            (work / "csv").mkdir(exist_ok=True)
            for p in tmp_dir.rglob("*.csv"):
                shutil.move(str(p), work / "csv" / p.name)
                n += 1
        elif name == "masks.rar":
            found = [p for p in sorted(tmp_dir.rglob("*.mhd")) if _MASK_RE.match(p.name)]
            with ThreadPoolExecutor(4) as ex:
                list(ex.map(lambda p: compact_mask(p, work / "masks" / f"{p.stem}.npz"), found))
            n = len(found)
            if n != N_MASKS:
                raise RuntimeError(f"masks.rar có {n} mặt nạ, cần {N_MASKS}")
        else:
            (work / "ct").mkdir(exist_ok=True)
            for p in sorted(tmp_dir.rglob("*.mhd")):
                if _CT_RE.match(p.name):
                    shutil.move(str(p.parent / mhd_header(p)["ElementDataFile"]), work / "ct" / mhd_header(p)["ElementDataFile"])
                    shutil.move(str(p), work / "ct" / p.name)        # .mhd chuyển sau cùng: dấu "ca đã đủ"
                    n += 1
        shutil.rmtree(tmp_dir, ignore_errors=True)                   # chỉ xóa thư mục tạm và tệp nén do chính hàm này tạo
        arc.unlink()
        (work / f"_DONE_{name}").write_text(str(n), encoding="utf-8")
        print(f"[LNDb] {name}: {n} tệp, {time.time() - t0:.0f} giây", flush=True)

    with ThreadPoolExecutor(max(1, workers)) as ex:
        list(ex.map(one, todo))
    return {"n_ct": len(list((work / "ct").glob("*.mhd"))), "n_masks": len(list((work / "masks").glob("*.npz")))}


# ---------------------------------------------------------------------------
# Nhãn
# ---------------------------------------------------------------------------
def required_agreement(n_readers: int) -> int:
    """Số bác sĩ tối thiểu phải đánh dấu nốt: 1 khi ca chỉ có 1 người đọc, 2 khi có từ 2 người (= ngưỡng LNDb, ≥ ceil(n/2) với n ≤ 4)."""
    return max(math.ceil(n_readers / 2), min(int(n_readers), 2))


def _ids(v: Any) -> list[int]:
    return [int(float(x)) for x in str(v).split(",") if x.strip()]


def classify_findings(gt: pd.DataFrame, n_readers: dict[int, int]) -> pd.DataFrame:
    """Gán `role ∈ {target, ignored}` và `reason` cho từng tổn thương của `trainNodules_gt.csv` theo quy tắc đã khóa."""
    rows = []
    for t in gt.itertuples(index=False):
        n, vol = int(n_readers[int(t.LNDbID)]), float(t.Volume)
        rads, fids = _ids(t.RadID), _ids(t.RadFindingID)
        if len(rads) != len(fids):
            raise ValueError(f"LNDb {t.LNDbID}/{t.FindingID}: RadID và RadFindingID khác độ dài")
        sized = math.isfinite(vol) and vol > V_FLOOR_MM3 * (1 + V_RTOL)
        if int(t.Nodule) != 1:
            role, reason = "ignored", "non_nodule"
        elif not sized:
            role, reason = "ignored", "lt_3mm"
        elif int(t.AgrLevel) < required_agreement(n):
            role, reason = "ignored", "low_agreement"
        else:
            role, reason = "target", "target"
        d = 2.0 * (3.0 * vol / (4.0 * math.pi)) ** (1.0 / 3.0) if sized and int(t.Nodule) == 1 else float("nan")
        rows.append({"lndb_id": int(t.LNDbID), "finding_id": int(t.FindingID), "x": float(t.x), "y": float(t.y), "z": float(t.z),
                     "agr_level": int(t.AgrLevel), "n_readers": n, "nodule": int(t.Nodule), "volume_mm3": vol, "d_vol_mm": d,
                     "rads": tuple(rads), "rad_finding_ids": tuple(fids), "role": role, "reason": reason})
    return pd.DataFrame(rows)


def read_labels(csv_dir: Path) -> tuple[pd.DataFrame, dict[int, int]]:
    cts = pd.read_csv(csv_dir / "trainCTs.csv")
    n_readers = {int(a): int(b) for a, b in zip(cts["LNDbID"], cts["RadN"])}
    gt = pd.read_csv(csv_dir / "trainNodules_gt.csv", dtype={"RadID": str, "RadFindingID": str})
    return classify_findings(gt, n_readers), n_readers


# ---------------------------------------------------------------------------
# Đọc ca
# ---------------------------------------------------------------------------
@dataclass
class Target:
    """Một nốt đích. `mask` chỉ chứa hộp bao; `start` là voxel `(z, y, x)` của góc hộp trên lưới `Volume`."""

    target_id: str
    mask: np.ndarray
    start: tuple[int, int, int]
    sphere: np.ndarray                               # (x, y, z, r) mm thế giới, r = d_2D / 2
    d_mm: float
    n_seg: int = 1
    agr_level: int = 1


@dataclass
class Case:
    dataset: str
    case_id: str
    patient_id: str
    case_index: int
    vol: Any
    targets: list[Target]
    ignored: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    n_readers: int = 1
    flags: list[str] = field(default_factory=list)


def make_target(vol: Any, mask: np.ndarray, target_id: str, start=(0, 0, 0), d_mm: float | None = None, n_seg: int = 1,
                agr_level: int = 1) -> Target:
    """Cầu nốt thật cùng định nghĩa với `e2e_eval.gt_sphere_from_mask`, tính trên hộp bao nên nhanh hơn nhiều."""
    from src.data.ct_utils import compute_nodule_diameters

    m = np.asarray(mask) > 0
    idx = np.argwhere(m)
    if not len(idx):
        raise ValueError(f"{target_id}: mặt nạ rỗng")
    lo, hi = idx.min(0), idx.max(0) + 1
    box = m[tuple(slice(a, b) for a, b in zip(lo, hi))].astype(np.uint8)
    off = np.asarray(start, int) + lo
    world = vol.index_to_world(idx.mean(0) + np.asarray(start, float))
    d3, d2 = (float(v) for v in compute_nodule_diameters(box, vol.spacing_zyx)[:2])
    return Target(target_id, box, tuple(int(v) for v in off), np.array([*world, d2 / 2.0]), float(d3 if d_mm is None else d_mm), n_seg, agr_level)


def snap_direction(direction: Iterable[float]) -> np.ndarray:
    """Ma trận hướng gần nhất chỉ gồm ±1 (mỗi trục ảnh gán cho trục tọa độ chính của nó)."""
    d = np.asarray(list(direction), float).reshape(3, 3)
    axes = np.abs(d).argmax(0)
    if sorted(axes) != [0, 1, 2]:
        raise ValueError("ma trận hướng suy biến")
    out = np.zeros((3, 3))
    out[axes, range(3)] = np.sign(d[axes, range(3)])
    return out


def load_sparse_mask(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int], dict[str, np.ndarray]]:
    with np.load(path) as z:
        shape = tuple(int(v) for v in z["shape"])
        return np.stack(np.unravel_index(z["idx"], shape), 1), z["val"], shape, {k: z[k] for k in ("spacing", "origin", "direction")}


def index_flip(img: Any, vol: Any) -> tuple[np.ndarray, np.ndarray]:
    """`(perm, sign, offset)` gộp: voxel `(z, y, x)` của ảnh gốc → voxel `(z, y, x)` của `Volume` đã ép LPS.

    Trả `(M, b)` nguyên sao cho `v_new = M @ v_old + b`; suy từ tọa độ thế giới của gốc và ba véc-tơ đơn vị nên đúng cho mọi hoán vị / lật."""
    geo = vol.to_sitk_geometry()

    def to_new(zyx) -> np.ndarray:
        p = img.TransformContinuousIndexToPhysicalPoint([float(v) for v in reversed(zyx)])
        return np.array(geo.TransformPhysicalPointToContinuousIndex(p))[::-1]

    b = to_new((0, 0, 0))
    m = np.stack([to_new(e) - b for e in np.eye(3)], 1)
    mi, bi = np.rint(m).astype(int), np.rint(b).astype(int)
    if np.abs(m - mi).max() > 1e-3 or np.abs(b - bi).max() > 1e-2:
        raise ValueError("lưới Volume không phải hoán vị / lật trục của ảnh gốc")
    return mi, bi


def load_case(work: Path, lndb_id: int, findings: pd.DataFrame, n_readers: int) -> Case:
    """Đọc CT như ứng dụng (`caafseg.io.volume_from_sitk`) và dựng nốt đích + vùng bỏ qua.

    17/236 CT nghiêng quá 5° (gantry / tư thế) nên ứng dụng từ chối. Ở đây ma trận hướng của các ca này được thay bằng hướng trục gần nhất. Phép
    xoay cứng không đổi HU, spacing hay khoảng cách, nên mọi phép chấm giữ nguyên; ca được gắn cờ `oblique_snapped`."""
    import SimpleITK as sitk

    from caafseg.io import MAX_OBLIQUE_DEG, axis_obliquity_deg, volume_from_sitk

    name, flags = case_name(lndb_id), []
    img = sitk.ReadImage(str(work / "ct" / f"{name}.mhd"))
    orig = sitk.Image(1, 1, 1, sitk.sitkUInt8)
    orig.SetOrigin(img.GetOrigin())
    orig.SetSpacing(img.GetSpacing())
    orig.SetDirection(img.GetDirection())
    shape_zyx = img.GetSize()[::-1]
    if max(axis_obliquity_deg(img.GetDirection())) > MAX_OBLIQUE_DEG:
        img.SetDirection([float(v) for v in snap_direction(img.GetDirection()).ravel()])
        flags.append("oblique_snapped")
    vol = volume_from_sitk(img, "mhd", {"modality": None})
    if n_zero := sum(not np.any(a) for a in vol.hu):                       # giải nén dở: tệp đủ dung lượng nhưng phần sau toàn số 0
        raise ValueError(f"{name}: {n_zero}/{len(vol.hu)} lát toàn giá trị 0, tệp .raw giải nén chưa trọn")
    m_idx, b_idx = index_flip(img, vol)
    f = findings[findings["lndb_id"] == int(lndb_id)]

    masks: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for p in sorted((work / "masks").glob(f"{name}_rad*.npz")):
        idx, val, shape, geo = load_sparse_mask(p)
        if shape != tuple(shape_zyx) or not (np.allclose(geo["origin"], orig.GetOrigin(), atol=1e-2)
                                             and np.allclose(geo["spacing"], orig.GetSpacing(), atol=1e-4)):
            raise ValueError(f"{p.name}: hình học khác CT")
        masks[int(_MASK_RE.match(p.name).group(2))] = (idx @ m_idx.T + b_idx, val)

    targets, ignored = [], []
    for t in f.itertuples(index=False):
        votes = [v for r, k in zip(t.rads, t.rad_finding_ids) if r in masks and len(v := masks[r][0][masks[r][1] == k])]
        if t.role == "target" and votes:
            allv = np.concatenate(votes)
            lo, hi = allv.min(0), allv.max(0) + 1
            acc = np.zeros(hi - lo, np.int16)
            for v in votes:
                acc[tuple((v - lo).T)] += 1
            cons = acc >= max(1, math.ceil(len(votes) / 2))
            if cons.any():
                targets.append(make_target(vol, cons, f"{name}_f{t.finding_id:03d}", lo, t.d_vol_mm, len(votes), t.agr_level))
                continue
            flags.append(f"no_consensus:f{t.finding_id}")
        elif t.role == "target":
            flags.append(f"no_mask:f{t.finding_id}")
        index = orig.TransformPhysicalPointToContinuousIndex((t.x, t.y, t.z))
        world = img.TransformContinuousIndexToPhysicalPoint(index)
        r = max(t.d_vol_mm / 2.0, IGNORED_MIN_R_MM) if math.isfinite(t.d_vol_mm) else IGNORED_DEFAULT_R_MM
        ignored.append([*world, r])
    return Case("lndb", name, name, int(lndb_id), vol, targets, np.asarray(ignored, float).reshape(-1, 4), int(n_readers), flags)


def list_cases(work: Path) -> list[int]:
    return sorted(int(m.group(1)) for p in (work / "ct").glob("*.mhd") if (m := _CT_RE.match(p.name)))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Tải và chuẩn bị LNDb (Zenodo 7153205) cho đánh giá ngoại viện")
    p.add_argument("--work-dir", required=True, help="Thư mục trên đĩa nhanh: csv/, masks/ (.npz thưa), ct/")
    p.add_argument("--cache-dir", default=None, help="Thư mục chứa sẵn các tệp nén gốc (ví dụ trên Drive), dùng lại nếu đúng MD5")
    p.add_argument("--save-cache", action="store_true", help="Lưu tệp nén vừa tải vào --cache-dir (~24 GB)")
    p.add_argument("--parts", type=int, nargs="+", default=list(DATA_PARTS), choices=DATA_PARTS, help="Các gói dataN.rar cần lấy")
    p.add_argument("--workers", type=int, default=3, help="Số gói xử lý song song")
    p.add_argument("--labels-only", action="store_true", help="Chỉ lấy bảng nhãn và mặt nạ")
    a = p.parse_args(argv)
    work = Path(a.work_dir)
    got = prepare(work, Path(a.cache_dir) if a.cache_dir else None, a.parts, a.save_cache, a.workers, a.labels_only)
    f, _ = read_labels(work / "csv")
    print(f"[LNDb] {got} | " + ", ".join(f"{k}: {v}" for k, v in f["reason"].value_counts().items()), flush=True)
    if not a.labels_only and set(a.parts) == set(DATA_PARTS) and got["n_ct"] != N_CASES:
        print(f"LỖI: có {got['n_ct']} CT, cần {N_CASES}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
