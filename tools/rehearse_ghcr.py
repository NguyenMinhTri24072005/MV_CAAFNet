"""Diễn tập nạp mới và khôi phục mô hình trên image kéo từ GHCR (SPECS §14.3–14.4, PLAN 14.3).

    docker pull ghcr.io/<chủ>/mv-caafnet-backend:0.2.1      # và mv-caafnet-frontend, caddy:2.10-alpine
    app/backend/.venv/Scripts/python.exe -X utf8 tools/rehearse_ghcr.py --app-tag 0.2.1 --out reports/app/ghcr_rehearsal_v0.2.1.json

Chạy `compose.prod.yaml` không build, trong cụm Docker riêng `caafseg-ghcr` (volume riêng, xóa khi xong), nên không đụng tới cụm `caafseg`
và tài khoản của nó. Registry nằm trong một bản sao git tạm: đổi `production` ↔ `archived` ở kho gốc, `git pull` về thư mục container đang
gắn, rồi gọi hai lệnh nạp lại. Ca chụp là ảnh tổng hợp có một khối cầu, chỉ để xem kết quả ghi tên mô hình nào, không đo độ chính xác.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGS = ("registry.yaml", "registry_detect.yaml")
CENTER = {"z": 20, "y": 64, "x": 64}


def run(cmd: list[str], env: dict[str, str] | None = None) -> str:
    r = subprocess.run(cmd, env=env, text=True, encoding="utf-8", capture_output=True, check=False)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd[:4])}… lỗi {r.returncode}: {r.stderr[-800:]}")
    return r.stdout.strip()


def git(d: Path, *a: str) -> None:
    run(["git", "-c", "user.name=thu", "-c", "user.email=thu@example.test", "-c", "core.autocrlf=false", "-C", str(d), *a])


def flip(src: Path, server: Path) -> None:
    """Đổi chỗ `production` ↔ `archived` ở cả hai registry rồi `git pull` về máy chủ."""
    other = {"production": "archived", "archived": "production"}
    for n in REGS:
        s = (src / n).read_text(encoding="utf-8")
        s = re.sub(r"stage: (production|archived)\}", lambda m: f"stage: {other[m[1]]}}}", s)
        (src / n).write_text(s, encoding="utf-8", newline="\n")
    git(src, "commit", "-qam", "đổi mô hình")
    git(server, "pull", "-q")


def write_ct(path: Path) -> None:
    import numpy as np
    import SimpleITK as sitk

    a = np.full((40, 128, 128), -800, np.int16)
    z, y, x = np.ogrid[:40, :128, :128]
    a[(z - CENTER["z"]) ** 2 + (y - CENTER["y"]) ** 2 + (x - CENTER["x"]) ** 2 <= 36] = 60
    sitk.WriteImage(sitk.GetImageFromArray(a), str(path))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--app-tag", required=True, help="phiên bản đã phát hành, ví dụ 0.2.1")
    p.add_argument("--port", type=int, default=8098)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    work = Path(tempfile.mkdtemp(prefix="caafseg_ghcr_"))
    src, server, token = work / "goc", work / "may_chu", secrets.token_hex(24)
    src.mkdir()
    (work / "rong.env").write_text("", encoding="utf-8")
    for n in REGS:
        shutil.copy(ROOT / "app" / "models" / n, src / n)
    git(src, "init", "-q", "-b", "main")
    git(src, "add", "-A")
    git(src, "commit", "-qm", "ban đầu")
    git(work, "clone", "-q", "goc", "may_chu")
    write_ct(work / "ct.nii.gz")
    env = dict(os.environ, APP_TAG=a.app_tag, REGISTRY_DIR_HOST=str(server), MODEL_STORE_HOST=str(ROOT / "models"), HTTP_BIND="127.0.0.1",
               HTTP_PORT=str(a.port), AUTH_ENABLED="false", ADMIN_TOKEN=token)
    dc = ["docker", "compose", "-p", "caafseg-ghcr", "--env-file", str(work / "rong.env"), "-f", str(ROOT / "app/deploy/compose.prod.yaml")]

    def http(method: str, path: str, data: bytes | None = None, **headers: str):
        req = urllib.request.Request(f"http://127.0.0.1:{a.port}/api/v1{path}", data=data, method=method,
                                     headers={"X-CAAFSEG-CSRF": "1", **{k.replace("_", "-"): v for k, v in headers.items()}})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())

    def reload() -> float:
        t0 = time.perf_counter()
        for path in ("reload-registry", "reload-detect-registry"):
            got = http("POST", f"/admin/{path}", b"", Authorization=f"Bearer {token}")
            if not got["swapped"]:
                raise RuntimeError(f"{path} không đổi được mô hình: {got}")
        return round(time.perf_counter() - t0, 1)

    steps: list[dict] = []

    def note(name: str, study: str, seconds: float | None = None) -> None:
        i = http("GET", "/info")
        s = http("POST", f"/studies/{study}/segmentations", json.dumps({"click": CENTER}).encode(), Content_Type="application/json")
        steps.append({"step": name, "seg_model": i["model"], "det_model": i["detector_model"], "model_in_result": s["model"], "reload_s": seconds})
        print(steps[-1], flush=True)

    try:
        t0 = time.perf_counter()
        run([*dc, "up", "-d", "--pull", "never", "--no-build", "--wait", "--wait-timeout", "240"], env)
        start = round(time.perf_counter() - t0, 1)
        cid = run([*dc, "ps", "-q", "backend"], env)
        inspect = ["docker", "inspect", "-f", "{{.Id}} {{.State.StartedAt}} {{.RestartCount}}", cid]
        before, image = run(inspect), run(["docker", "inspect", "-f", "{{.Config.Image}} {{.Image}}", cid])
        b = uuid.uuid4().hex
        body = (f'--{b}\r\nContent-Disposition: form-data; name="files"; filename="ct.nii.gz"\r\n\r\n'.encode()
                + (work / "ct.nii.gz").read_bytes() + f"\r\n--{b}--\r\n".encode())
        study = http("POST", "/studies", body, Content_Type=f"multipart/form-data; boundary={b}")["study_id"]
        note("ban đầu", study)
        flip(src, server)
        note("sau git pull, chưa nạp lại", study)
        note("nạp mô hình khác", study, reload())
        flip(src, server)
        note("khôi phục", study, reload())
        same, version = run(inspect) == before, http("GET", "/info")["app_version"]
    finally:
        subprocess.run([*dc, "down", "-v"], env=env, capture_output=True, check=False)
        shutil.rmtree(work, ignore_errors=True)
    s0, s1, s2, s3 = steps
    checks = {
        "chưa nạp lại thì vẫn dùng mô hình cũ": all(s1[k] == s0[k] for k in ("seg_model", "det_model")),
        "nạp lại đổi cả hai mô hình": s2["seg_model"] != s0["seg_model"] and s2["det_model"] != s0["det_model"],
        "khôi phục về đúng cặp ban đầu": all(s3[k] == s0[k] for k in ("seg_model", "det_model")),
        "kết quả phân đoạn ghi đúng mô hình ở mọi bước": all(s["model_in_result"] == s["seg_model"] for s in steps),
        "container không bị tạo lại hay khởi động lại": same,
        "ứng dụng báo đúng phiên bản": version == a.app_tag,
    }
    rep = {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "app_tag": a.app_tag, "app_version": version, "backend_image": image,
           "start_s": start, "steps": steps, "checks": checks, "passed": all(checks.values())}
    for k, v in checks.items():
        print(f"  {'đạt' if v else 'KHÔNG ĐẠT'}  {k}")
    print("ĐẠT" if rep["passed"] else "KHÔNG ĐẠT")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
