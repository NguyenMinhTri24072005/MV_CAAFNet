"""Kiểm bảo mật tối thiểu & tải gói lớn QUA PROXY của docker compose (PLAN `13.3`, SPECS §13.5 phần A, §13.6; Y13, Y14).

Chạy trong job `compose-e2e` của `.github/workflows/ci.yml`, ngay sau Playwright, khi compose đang chạy:

    uv run --project app/backend python app/deploy/check_security_compose.py \
        --base-url http://127.0.0.1:8080 --ct-fixture app/deploy/.e2e/ct_sample.nii.gz \
        --compose-file app/deploy/compose.yaml --report app/frontend/playwright-report/security_13_3.json

Chỉ dùng thư viện chuẩn + httpx + `caafseg` (môi trường uv của app/backend, không torch). Các bước:

1. **5 ca độc hại** gửi qua proxy, mỗi ca phải bị từ chối với `400` / `413` / `422` (kèm mã lỗi mong đợi):
   zip-slip (`../evil.dcm`), zip bomb (tỷ lệ nén vượt giới hạn), tệp giả (`.nii.gz` là gzip bọc văn bản → magic NIfTI
   sai), gói hợp lệ do backend xuất rồi sửa 1 byte (`checksum_mismatch`), gói có `ct.nii.gz` khai kích thước khổng lồ
   (header NIfTI ~12 GiB + trường ISIZE của gzip = 0xFFFFFFFF; SHA256SUMS được tính lại để chỉ còn lỗi kích thước).
   Thêm 1 ca tham khảo: văn bản thuần đuôi `.nii.gz` (không có magic nào) → `415 unsupported_format` (SPECS §12.2).
2. **Gói hợp lệ ~100 MB** dựng bằng `caafseg.package.write_package` (cùng mã backend dùng), tên tệp gửi lên
   `BENH_NHAN_NGUYEN_VAN_A.zip`, ghi chú `GHI_CHU_BI_MAT_PHI_13_3` → `POST /api/v1/studies/import-package`, tải lại
   bằng `GET .../export-package` (stream ra đĩa), kiểm SHA256SUMS của gói tải về và SHA-256 phần voxel của CT + mặt nạ
   trùng gói gốc, rồi `DELETE` phiên (→ `404` sau đó).
3. **RAM đỉnh** của container backend (`/sys/fs/cgroup/memory.peak`, kèm lấy mẫu `docker stats --no-stream` trong lúc
   tải) ≤ `--max-ram-gb` (3 GB, SPECS §13.6); **log compose** không chứa tên tệp nhạy cảm hay nội dung ghi chú.
4. Ghi tóm tắt số liệu ra `--report` (JSON). Thoát mã 1 nếu có kiểm tra không đạt.

Không có `--compose-file` (chạy thử với backend cục bộ, không Docker) thì bỏ qua bước 3 và ghi `skipped` vào báo cáo.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
import zlib
from pathlib import Path

import httpx
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
BACKEND = REPO_ROOT / "app" / "backend"
for _p in (str(REPO_ROOT), str(BACKEND)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from caafseg.edit import SegRecord  # noqa: E402
from caafseg.measure import measure  # noqa: E402
from caafseg.package import PackageSegment, write_package  # noqa: E402

API = "/api/v1"
SENSITIVE_NAME = "BENH_NHAN_NGUYEN_VAN_A"
SECRET_NOTE = "GHI_CHU_BI_MAT_PHI_13_3"
REJECT = {400, 413, 422}
NIFTI_HDR = 348
IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


class CheckFailed(AssertionError):
    pass


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise CheckFailed(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def error_code(r: httpx.Response) -> str | None:
    try:
        return r.json().get("error", {}).get("code")
    except (ValueError, AttributeError):
        return None


# ---------------------------------------------------------------------------
# Ca độc hại
# ---------------------------------------------------------------------------
def zip_bytes(entries: dict[str, bytes], stored: frozenset[str] | set[str] = frozenset()) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data, compress_type=zipfile.ZIP_STORED if name in stored else zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def zip_bomb(path: Path, mib: int = 64) -> Path:
    """Một mục `a.dcm` toàn byte 0 (`mib` MiB giải nén, vài trăm KB nén) — tỷ lệ nén ~1000×."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf, zf.open("a.dcm", "w", force_zip64=True) as f:
        block = b"\x00" * (1 << 20)
        for _ in range(mib):
            f.write(block)
    return path


def nifti_voxel_payload(nii_gz: bytes) -> bytes:
    raw = gzip.decompress(nii_gz)
    vox = int(struct.unpack("<f", raw[108:112])[0])
    return raw[vox:]


def huge_header_ct(nii_gz: bytes) -> bytes:
    """`ct.nii.gz` giữ dữ liệu nhỏ nhưng header NIfTI khai 2048×2048×1500 int16 (~12 GiB) và ISIZE gzip = 0xFFFFFFFF."""
    raw = bytearray(gzip.decompress(nii_gz))
    check(struct.unpack("<i", raw[:4])[0] == NIFTI_HDR, "ct.nii.gz mẫu không phải NIfTI-1 little-endian")
    dims = list(struct.unpack("<8h", raw[40:56]))
    dims[0], dims[1], dims[2], dims[3] = 3, 2048, 2048, 1500
    raw[40:56] = struct.pack("<8h", *dims)
    gz = bytearray(gzip.compress(bytes(raw), mtime=0))
    gz[-4:] = struct.pack("<I", 0xFFFFFFFF)          # ISIZE (kích thước giải nén mod 2^32) khai khổng lồ
    return bytes(gz)


def resums(entries: dict[str, bytes]) -> dict[str, bytes]:
    """Tính lại SHA256SUMS cho mọi mục (trừ chính nó) — để lỗi chỉ còn ở phần đang thử."""
    body = {n: v for n, v in entries.items() if n != "SHA256SUMS"}
    sums = "".join(f"{hashlib.sha256(body[n]).hexdigest()}  {n}\n" for n in sorted(body))
    return {**body, "SHA256SUMS": sums.encode("ascii")}


def square_rle(ny: int, nx: int, y0: int, y1: int, x0: int, x1: int) -> list[int]:
    """RLE theo lát (SPECS §12.2): độ dài đoạn xen kẽ 0/1 bắt đầu bằng 0, hàng-ưu-tiên trên lưới (Y, X)."""
    flat = np.zeros((ny, nx), np.uint8)
    flat[y0:y1, x0:x1] = 1
    v = flat.ravel()
    runs, cur, n = [], 0, 0
    for b in v:
        if b == cur:
            n += 1
        else:
            runs.append(n)
            cur, n = int(b), 1
    runs.append(n)
    return runs


def malicious_cases(client: httpx.Client, ct_fixture: Path, work: Path) -> list[dict]:
    results: list[dict] = []

    def record(name: str, r: httpx.Response, expect_codes: set[str], allowed: set[int] = REJECT) -> None:
        code = error_code(r)
        ok = r.status_code in allowed and (not expect_codes or code in expect_codes)
        results.append({"case": name, "status": r.status_code, "code": code, "expected_status": sorted(allowed),
                        "expected_code": sorted(expect_codes), "rejected": ok})
        print(f"  [{'ĐẠT' if ok else 'LỖI'}] {name}: HTTP {r.status_code} {code}", flush=True)

    def post_studies(name: str, blob: bytes | Path) -> httpx.Response:
        data = blob.read_bytes() if isinstance(blob, Path) else blob
        return client.post(f"{API}/studies", files={"files": (name, data, "application/octet-stream")})

    def post_package(blob: bytes) -> httpx.Response:
        return client.post(f"{API}/studies/import-package", files={"file": ("goi.zip", blob, "application/zip")})

    # (1) zip-slip
    record("zip_slip", post_studies("ca.zip", zip_bytes({"../evil.dcm": b"x" * 64})), {"invalid_image", "unsafe_path"})
    # (2) zip bomb
    record("zip_bomb", post_studies("ca.zip", zip_bomb(work / "bomb.zip")), {"too_large", "zip_bomb"})
    # (3) tệp giả: gzip bọc văn bản, đuôi .nii.gz → magic NIfTI sai
    fake = gzip.compress(b"day khong phai anh CT, chi la van ban thuan\n" * 50, mtime=0)
    record("fake_file_gzip_text", post_studies("ca.nii.gz", fake), {"invalid_nifti", "unreadable_image", "invalid_image"})
    # (3b, tham khảo) văn bản thuần không có magic nào → 415 (SPECS §12.2: định dạng không hỗ trợ)
    record("fake_file_plain_text_ref", post_studies("ca.nii.gz", b"van ban thuan\n" * 100), {"unsupported_format"},
           allowed={415})

    # Gói hợp lệ do chính backend xuất: CT mẫu + 1 phân đoạn vẽ tay
    r = client.post(f"{API}/studies", files={"files": ("ct.nii.gz", ct_fixture.read_bytes(), "application/gzip")})
    check(r.status_code == 201, f"tải CT mẫu thất bại: HTTP {r.status_code} {r.text[:200]}")
    st = r.json()
    sid_study = st["study_id"]
    nz, ny, nx = st["shape_zyx"]
    z = nz // 2
    r = client.post(f"{API}/studies/{sid_study}/segmentations/manual",
                    json={"slices": {str(z): square_rle(ny, nx, ny // 2 - 4, ny // 2 + 4, nx // 2 - 4, nx // 2 + 4)}})
    check(r.status_code == 201, f"tạo phân đoạn vẽ tay thất bại: HTTP {r.status_code} {r.text[:200]}")
    r = client.get(f"{API}/studies/{sid_study}/export-package")
    check(r.status_code == 200, f"xuất gói mẫu thất bại: HTTP {r.status_code}")
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        entries = {n: zf.read(n) for n in zf.namelist() if not n.endswith("/")}
    check(client.delete(f"{API}/studies/{sid_study}").status_code == 204, "không xóa được phiên gói mẫu")
    stored = {n for n in entries if n.endswith(".nii.gz")}

    # (4) gói sửa 1 byte trong ct.nii.gz (SHA256SUMS giữ nguyên) → checksum_mismatch
    ct = bytearray(entries["ct.nii.gz"])
    ct[len(ct) // 2] ^= 0x01
    record("package_one_byte_modified", post_package(zip_bytes({**entries, "ct.nii.gz": bytes(ct)}, stored)),
           {"checksum_mismatch"})
    # (5) gói có ct.nii.gz khai kích thước khổng lồ (SHA256SUMS tính lại → chỉ còn lỗi kích thước)
    forged = resums({**entries, "ct.nii.gz": huge_header_ct(entries["ct.nii.gz"])})
    record("package_huge_declared_nifti", post_package(zip_bytes(forged, stored)), {"too_large", "zip_bomb"})
    return results


# ---------------------------------------------------------------------------
# Gói hợp lệ ~100 MB
# ---------------------------------------------------------------------------
def build_big_package(out: Path, target_mb: float, seed: int = 13) -> dict:
    """CT int16 nhiễu đều [-1000, 1000) HU (nén gzip kém → kích thước gói gần đúng mục tiêu) 512×512, số lát chọn theo
    tỷ lệ nén đo trên 1 lát; 1 phân đoạn `manual` hình cầu có ghi chú bí mật."""
    rng = np.random.default_rng(seed)
    ny = nx = 512
    probe = rng.integers(-1000, 1000, size=(ny, nx), dtype=np.int16)
    per_slice = len(zlib.compress(probe.tobytes(), 6))
    nz = int(min(1400, max(64, math.ceil(target_mb * 1e6 / per_slice))))
    hu = rng.integers(-1000, 1000, size=(nz, ny, nx), dtype=np.int16)
    spacing = (1.0, 0.7, 0.7)
    zz, yy, xx = np.ogrid[:nz, :ny, :nx]
    c = (nz // 2, ny // 2, nx // 2)
    mask = (((zz - c[0]) * spacing[0]) ** 2 + ((yy - c[1]) * spacing[1]) ** 2
            + ((xx - c[2]) * spacing[2]) ** 2 <= 8.0 ** 2).astype(np.uint8)
    meas = measure(mask, hu, spacing)
    rec = SegRecord(sid="s001", origin="manual", source="app", model=None, z_range=meas.get("z_range"),
                    measurements=meas, note=SECRET_NOTE)
    t0 = time.perf_counter()
    write_package(out, hu, spacing, (-180.0, -180.0, -300.0), IDENTITY, [PackageSegment(rec, mask)],
                  app_version="0.1.0", source_format="nifti", workdir=out.parent)
    return {"shape_zyx": [nz, ny, nx], "build_seconds": round(time.perf_counter() - t0, 2)}


def package_digests(path: Path) -> dict[str, str]:
    """SHA-256 phần voxel (sau vox_offset, đã giải nén) của mọi .nii.gz + kiểm SHA256SUMS của gói."""
    out: dict[str, str] = {}
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        sums = {}
        for line in zf.read("SHA256SUMS").decode("ascii").splitlines():
            m = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line.strip())
            if m:
                sums[m.group(2)] = m.group(1)
        for n in names:
            if n == "SHA256SUMS":
                continue
            data = zf.read(n)
            check(sums.get(n) == hashlib.sha256(data).hexdigest(), f"SHA256SUMS không khớp mục {n}")
            if n.endswith(".nii.gz"):
                out[n] = hashlib.sha256(nifti_voxel_payload(data)).hexdigest()
    return out


def big_package_roundtrip(client: httpx.Client, work: Path, target_mb: float) -> dict:
    src = work / f"{SENSITIVE_NAME}.zip"
    info = build_big_package(src, target_mb)
    size = src.stat().st_size
    src_sha = sha256_file(src)
    print(f"  gói nguồn: {size / 1e6:.1f} MB, CT {info['shape_zyx']}, dựng {info['build_seconds']} s", flush=True)

    t0 = time.perf_counter()
    with open(src, "rb") as f:
        r = client.post(f"{API}/studies/import-package", files={"file": (src.name, f, "application/zip")})
    up_s = time.perf_counter() - t0
    check(r.status_code == 201, f"tải lên gói lớn thất bại: HTTP {r.status_code} {r.text[:300]}")
    st = r.json()
    study_id = st["study_id"]
    check(st["kind"] == "package", "phiên mới không phải loại package")
    check(not any(w.startswith("measurement_mismatch") for w in st.get("warnings", [])),
          f"gói lớn có cảnh báo measurement_mismatch: {st.get('warnings')}")
    seg = client.get(f"{API}/studies/{study_id}/segmentations/s001").json()
    check(seg.get("note") == SECRET_NOTE, "ghi chú không được khôi phục")
    print(f"  tải lên: HTTP 201 trong {up_s:.1f} s → phiên {study_id[:8]}…", flush=True)

    dst = work / "downloaded.zip"
    h = hashlib.sha256()
    t0 = time.perf_counter()
    with client.stream("GET", f"{API}/studies/{study_id}/export-package") as resp, open(dst, "wb") as out:
        check(resp.status_code == 200, f"tải gói về thất bại: HTTP {resp.status_code}")
        for chunk in resp.iter_bytes(1 << 20):
            h.update(chunk)
            out.write(chunk)
    down_s = time.perf_counter() - t0
    down_size = dst.stat().st_size
    print(f"  tải về: {down_size / 1e6:.1f} MB trong {down_s:.1f} s", flush=True)

    a, b = package_digests(src), package_digests(dst)
    check(set(a) == set(b), f"tập mục NIfTI khác nhau: {sorted(a)} ≠ {sorted(b)}")
    diff = sorted(n for n in a if a[n] != b[n])
    check(not diff, f"dữ liệu voxel khác sau khi tải lên / về: {diff}")

    r = client.delete(f"{API}/studies/{study_id}")
    check(r.status_code == 204, f"DELETE phiên thất bại: HTTP {r.status_code}")
    check(client.get(f"{API}/studies/{study_id}").status_code == 404, "phiên vẫn còn sau DELETE")
    return {
        "upload_filename": src.name, "ct_shape_zyx": info["shape_zyx"],
        "package_mb": round(size / 1e6, 2), "package_sha256": src_sha,
        "upload_seconds": round(up_s, 2), "upload_status": 201,
        "download_mb": round(down_size / 1e6, 2), "download_sha256": h.hexdigest(),
        "download_seconds": round(down_s, 2),
        "voxel_sha256_match": True, "entries": sorted(a), "delete_status": 204,
    }


# ---------------------------------------------------------------------------
# Docker: RAM đỉnh & log
# ---------------------------------------------------------------------------
_UNITS = {"b": 1, "kib": 1024, "mib": 1024 ** 2, "gib": 1024 ** 3, "kb": 1e3, "mb": 1e6, "gb": 1e9}


def _mem_bytes(text: str) -> float | None:
    m = re.match(r"\s*([\d.]+)\s*([A-Za-z]+)", text)
    if not m:
        return None
    return float(m.group(1)) * _UNITS.get(m.group(2).lower(), float("nan"))


class StatsSampler(threading.Thread):
    """Lấy mẫu `docker stats --no-stream` của container backend trong lúc tải gói (bổ trợ cho memory.peak)."""

    def __init__(self, container: str):
        super().__init__(daemon=True)
        self.container, self.max_bytes, self.samples = container, 0.0, 0
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            p = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", self.container],
                               capture_output=True, text=True, check=False)
            v = _mem_bytes(p.stdout.split("/")[0]) if p.returncode == 0 else None
            if v is not None and v == v:
                self.max_bytes, self.samples = max(self.max_bytes, v), self.samples + 1
            self._halt.wait(0.5)

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=10)


def compose(compose_file: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", "compose", "-f", str(compose_file), *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", check=False)


def cgroup_peak(compose_file: Path) -> float | None:
    for f in ("/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"):
        p = compose(compose_file, "exec", "-T", "backend", "cat", f)
        if p.returncode == 0 and p.stdout.strip().isdigit():
            return float(p.stdout.strip())
    return None


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base-url", default="http://127.0.0.1:8080", help="proxy Caddy của compose")
    ap.add_argument("--ct-fixture", type=Path, required=True, help="CT NIfTI mẫu (serve_backend.py --prepare-only)")
    ap.add_argument("--compose-file", type=Path, default=None, help="bật kiểm RAM đỉnh + log (cần docker)")
    ap.add_argument("--report", type=Path, default=Path("security_13_3.json"))
    ap.add_argument("--package-mb", type=float, default=100.0, help="kích thước gói hợp lệ mục tiêu (MB)")
    ap.add_argument("--max-ram-gb", type=float, default=3.0, help="trần RAM backend (GB = 1e9 byte, SPECS §13.6)")
    ap.add_argument("--timeout", type=float, default=600.0, help="timeout phía client (s), lớn hơn timeout proxy")
    args = ap.parse_args(argv)

    report: dict = {"base_url": args.base_url, "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "checks": {}, "failures": []}
    work = Path(tempfile.mkdtemp(prefix="sec133_"))
    sampler = None
    if args.compose_file:
        cid = compose(args.compose_file, "ps", "-q", "backend").stdout.strip()
        if cid:
            sampler = StatsSampler(cid)
            sampler.start()

    def step(name: str, fn):
        print(f"== {name}", flush=True)
        try:
            report["checks"][name] = {"ok": True, **(fn() or {})}
        except (CheckFailed, httpx.HTTPError, OSError, KeyError, ValueError) as exc:
            report["checks"][name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            report["failures"].append(name)
            print(f"  [LỖI] {exc}", flush=True)

    try:
        with httpx.Client(base_url=args.base_url, timeout=httpx.Timeout(args.timeout, connect=10.0)) as client:
            def run_malicious():
                cases = malicious_cases(client, args.ct_fixture, work)
                required = [c for c in cases if not c["case"].endswith("_ref")]
                check(len(required) == 5, f"cần đủ 5 ca độc hại bắt buộc, có {len(required)}")
                bad = [c["case"] for c in cases if not c["rejected"]]
                check(not bad, f"ca không bị từ chối đúng mã: {bad}")
                return {"cases": cases}

            step("malicious_rejected", run_malicious)
            step("big_package_roundtrip", lambda: big_package_roundtrip(client, work, args.package_mb))
    finally:
        if sampler:
            sampler.stop()
        shutil.rmtree(work, ignore_errors=True)

    if args.compose_file:
        def run_ram():
            peak = cgroup_peak(args.compose_file)
            sampled = sampler.max_bytes if sampler else 0.0
            best = peak if peak is not None else sampled
            check(best > 0, "không đọc được RAM của container backend")
            limit = args.max_ram_gb * 1e9
            check(best <= limit, f"RAM đỉnh backend {best / 2**20:.0f} MiB > {args.max_ram_gb} GB")
            return {"cgroup_memory_peak_mib": round(peak / 2**20, 1) if peak is not None else None,
                    "docker_stats_max_mib": round(sampled / 2**20, 1), "docker_stats_samples": sampler.samples if sampler
                    else 0, "limit_gb": args.max_ram_gb}

        def run_logs():
            p = compose(args.compose_file, "logs", "--no-color")
            check(p.returncode == 0, f"docker compose logs lỗi: {p.stderr[:200]}")
            text = p.stdout + p.stderr
            hits = {s: text.count(s) for s in (SENSITIVE_NAME, SECRET_NOTE)}
            check(not any(hits.values()), f"log compose chứa chuỗi nhạy cảm: {hits}")
            return {"log_lines": text.count("\n"), "occurrences": hits}

        step("backend_ram_peak", run_ram)
        step("logs_without_phi", run_logs)
    else:
        for name in ("backend_ram_peak", "logs_without_phi"):
            report["checks"][name] = {"ok": None, "skipped": "không có --compose-file (không Docker)"}

    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report["ok"] = not report["failures"]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "checks"}, ensure_ascii=False))
    for name, c in report["checks"].items():
        print(f"{name}: {'ĐẠT' if c.get('ok') else ('BỎ QUA' if c.get('ok') is None else 'LỖI')}")
    print(f"báo cáo: {args.report}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
