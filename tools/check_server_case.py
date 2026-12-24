"""Kiểm một máy chủ caafseg đang chạy bằng MỘT ca CT thật, đi đúng đường người dùng đi (PLAN 21.1, 21.2; SPECS §21.5).

    uv run python tools/check_server_case.py --base-url http://192.168.0.5:3000 --ct <ca.zip> --username bs.an \
        --password-env MAT_KHAU --mode option1 --out reports/app/server_check_option1.json

Các bước: đăng nhập → tải ca lên → đọc một lát → quét gợi ý → phân đoạn gợi ý hạng 1 → sửa một lát → tải gói kết quả → xóa ca,
đo thời gian từng bước ở phía người dùng. Dùng cho cả Option 1 (laptop) lẫn Option 2 (Colab). Mật khẩu lấy từ biến môi trường. Báo cáo
không ghi địa chỉ máy chủ, tên tài khoản hay đường dẫn tệp.

`--repeat N` đo thêm SLO (SPECS §13.6, PLAN 13.6): phân đoạn N lần trên các gợi ý (kèm một lần sửa mỗi lượt) rồi nạp lại gói kết quả, tính p95.
"""
from __future__ import annotations

import argparse
import http.cookiejar
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base-url", required=True, help="địa chỉ giao diện mà người dùng mở")
    p.add_argument("--ct", type=Path, required=True, help="tệp CT (.zip DICOM, .nii.gz)")
    p.add_argument("--username", default=None, help="bỏ trống khi máy chủ không bật đăng nhập")
    p.add_argument("--password-env", default="CAAFSEG_PASSWORD")
    p.add_argument("--mode", choices=("option1", "option2", "local"), default="local")
    p.add_argument("--max-detect-s", type=float, default=None, help="không đạt nếu quét lâu hơn (Option 2: 10)")
    p.add_argument("--click", default=None, metavar="Z,Y,X", help="bỏ bước quét, phân đoạn thẳng tại voxel này (đo nhanh)")
    p.add_argument("--repeat", type=int, default=0, help="số lượt phân đoạn + sửa để tính p95 SLO")
    p.add_argument("--out", type=Path, default=None)
    return p


class Client:
    def __init__(self, base: str):
        self.base = base.rstrip("/") + "/api/v1"
        self.open = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())).open

    def __call__(self, method: str, path: str, body=None, file: Path | None = None, timeout: float = 900):
        headers = {"X-CAAFSEG-CSRF": "1", "ngrok-skip-browser-warning": "1"}
        data = None
        if file is not None:
            b = uuid.uuid4().hex
            # tên tệp trung tính: tên thật có thể chứa thông tin định danh
            suffix = ".nii.gz" if file.name.endswith(".nii.gz") else file.suffix
            data = (f'--{b}\r\nContent-Disposition: form-data; name="files"; filename="ct{suffix}"\r\n\r\n').encode() \
                + file.read_bytes() + f"\r\n--{b}--\r\n".encode()
            headers["Content-Type"] = f"multipart/form-data; boundary={b}"
        elif body is not None:
            data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=headers)
        try:
            with self.open(req, timeout=timeout) as r:
                raw = r.read()
                return json.loads(raw) if "json" in (r.headers.get("Content-Type") or "") else raw
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"{method} {path.split('?')[0]} → HTTP {exc.code}: {exc.read()[:300]!r}") from exc


SLO = {"upload": 20.0, "segment_p95": 15.0, "edit_p95": 2.0, "package": 30.0, "import": 30.0}        # giây, SPECS §13.6


def p95(v: list[float]) -> float:
    """Phân vị 95 theo hạng gần nhất (giá trị đo thật, không nội suy)."""
    return sorted(v)[max(0, -(-95 * len(v) // 100) - 1)]


def measure_slo(call: Client, study: str, cands: list[dict], source: str, pkg: bytes, n: int, t: dict[str, float]) -> dict:
    import tempfile

    segs, edits, n_slices = [], [], []
    for i in range(n):
        z, y, x = cands[i % len(cands)]["zyx"]
        t0 = time.perf_counter()
        s = call("POST", f"/studies/{study}/segmentations", {"click": {"z": z, "y": y, "x": x}, "seed_source": source})
        segs.append(time.perf_counter() - t0)
        n_slices.append(len(s["slices"]))
        if len(s["slices"]) > 1:
            t0 = time.perf_counter()
            call("PATCH", f"/studies/{study}/segmentations/{s['sid']}", {"base_revision": s["revision"], "slices": {min(s["slices"], key=int): None}})
            edits.append(time.perf_counter() - t0)
        call("DELETE", f"/studies/{study}/segmentations/{s['sid']}")
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "goi.zip"
        f.write_bytes(pkg)
        t0 = time.perf_counter()
        back = call("POST", "/studies", file=f)
        imp = time.perf_counter() - t0
        call("DELETE", f"/studies/{back['study_id']}")
    got = {"upload": t["upload"], "segment_p95": p95(segs), "edit_p95": p95(edits) if edits else float("nan"), "package": t["package"], "import": imp}
    return {"n_segment": len(segs), "n_edit": len(edits), "max_slices": max(n_slices), "segment_mean": round(sum(segs) / len(segs), 2),
            "checks": {k: {"seconds": round(v, 2), "limit": SLO[k], "passed": v <= SLO[k]} for k, v in got.items()}}


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    call, t = Client(a.base_url), {}
    source = "manual_click" if a.click else "auto_detect"

    def step(name: str, *args, **kw):
        t0 = time.perf_counter()
        out = call(*args, **kw)
        t[name] = round(time.perf_counter() - t0, 2)
        print(f"  {name:<10} {t[name]:>8.2f} s", flush=True)
        return out

    me = call("GET", "/auth/me")
    if me["auth_enabled"]:
        step("login", "POST", "/auth/login", {"username": a.username or "", "password": os.environ.get(a.password_env, "")})
    info = call("GET", "/info")
    st = step("upload", "POST", "/studies", file=a.ct)
    sid_ = st["study_id"]
    try:
        nz, ny, nx = st["shape_zyx"]
        step("slice", "GET", f"/studies/{sid_}/slices/{nz // 2}")
        if a.click:
            det = {"candidates": [{"zyx": [int(v) for v in a.click.split(",")]}], "detector_model": None, "n_windows": None, "elapsed_s": None}
        else:
            det = step("detect", "POST", f"/studies/{sid_}/detect", {})
        seg = None
        if det["candidates"]:
            z, y, x = det["candidates"][0]["zyx"]
            seg = step("segment", "POST", f"/studies/{sid_}/segmentations",
                       {"click": {"z": z, "y": y, "x": x}, "seed_source": source})
            zs = sorted(seg["slices"], key=int)
            if len(zs) > 1:
                step("edit", "PATCH", f"/studies/{sid_}/segmentations/{seg['sid']}",
                     {"base_revision": seg["revision"], "slices": {zs[0]: None}})
        pkg = step("package", "GET", f"/studies/{sid_}/export-package")
        import io

        bad = zipfile.ZipFile(io.BytesIO(pkg)).testzip()
        slo = measure_slo(call, sid_, det["candidates"], source, pkg, a.repeat, t) if a.repeat and seg else None
    finally:
        step("delete", "DELETE", f"/studies/{sid_}")
    ok = bad is None and seg is not None and (a.max_detect_s is None or t.get("detect", 0.0) <= a.max_detect_s)
    rep = {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "mode": a.mode, "passed": ok,
           "auth_enabled": me["auth_enabled"], "model": info["model"], "detector": det["detector_model"],
           "ct": {"shape_zyx": [nz, ny, nx], "upload_mb": round(a.ct.stat().st_size / 1024 ** 2, 1)},
           "n_windows": det["n_windows"], "n_candidates": len(det["candidates"]), "detect_server_s": det["elapsed_s"],
           "segment_server_s": seg.get("seconds") if seg else None, "package_mb": round(len(pkg) / 1024 ** 2, 1),
           "client_seconds": t}
    if slo:
        rep["slo"] = slo
        print("SLO: " + "; ".join(f"{k} {v['seconds']:.2f}/{v['limit']:g} s {'đạt' if v['passed'] else 'KHÔNG ĐẠT'}" for k, v in slo["checks"].items()))
    print("ĐẠT" if ok else "KHÔNG ĐẠT")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
