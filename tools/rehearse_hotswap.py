"""Diễn tập thay nóng và khôi phục cặp mô hình trên tiến trình `uvicorn` thật với bundle thật (PLAN 20.3, SPECS §20.6).

Kịch bản: (a) đang chạy v1.0.0 → tráo registry → reload → v2.0.0, chạy `detect → segment`; (b) trỏ registry tới bundle bị sửa
một byte → reload bị từ chối, cặp v2.0.0 vẫn phục vụ; (c) khôi phục v1.0.0 rồi tráo lại v2.0.0. Suốt kịch bản có một luồng
gọi `/readyz` + `/api/v1/info` và một luồng gọi phân đoạn liên tục để đếm request lỗi.

Registry, phiên và bundle hỏng đều nằm trong thư mục tạm; `app/models/*.yaml` và `models/` chỉ được đọc.

    app/backend/.venv/Scripts/python.exe -X utf8 tools/rehearse_hotswap.py

Không import torch. Cần ảnh LUNA16 gốc (`raw_dir` trong `data/interim/luna16/preprocess_summary.json`) hoặc `--ct <tệp .mhd>`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "app" / "backend"
API = "/api/v1"
SEG = {"v1": "caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0", "v2": "caafseg-luna16-a3_gauss_prior@2.0.0"}
DET = {"v1": "caafdet-luna16-scpm_baseline@1.0.0", "v2": "caafdet-luna16-scpm_full_aug3d_cos@2.0.0"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ct", default=None, help="Tệp .mhd (mặc định: ca LUNA16 có hộp phổi nhỏ nhất, chạy nhanh nhất)")
    p.add_argument("--model-store", default=str(ROOT / "models"))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", default=str(ROOT / "reports" / "app" / "hotswap_rehearsal_v2.0.0"), help="Tiền tố của .json và .md")
    return p


def default_ct() -> tuple[Path, str]:
    import pandas as pd

    raw = Path(json.loads((ROOT / "data/interim/luna16/preprocess_summary.json").read_text(encoding="utf-8"))["raw_dir"])
    ix = pd.read_csv(ROOT / "data/index/luna16_scans.csv").set_index("series_uid")
    s = pd.read_csv(ROOT / "data/detect_3d/luna16/scans.csv")
    s = s[s["scan_id"].map(lambda u: str(ix.loc[u, "direction_is_identity"]) == "True")]
    cand = pd.read_csv(ROOT / "experiments/detect/luna16/scpm_full_aug3d_cos_s42/eval_det_luna16_test_best/candidates.csv")
    s = s[s["scan_id"].isin(cand.loc[(cand["rank"] == 1) & (cand["status"] == "TP"), "scan_id"])]
    uid = s.assign(v=s["crop_d"] * s["crop_h"] * s["crop_w"]).sort_values(["v", "scan_id"])["scan_id"].iloc[0]
    return raw / str(ix.loc[uid, "mhd_rel_path"]), uid


def registry(src: Path, dst: Path, prod: str, bad: dict | None = None) -> None:
    """Ghi bản sao registry với `prod` là production; `bad` = ghi đè uri / sha256 của chính mục đó."""
    items = yaml.safe_load(src.read_text(encoding="utf-8"))["bundles"]
    known = {f"{e['id']}@{e['version']}" for e in items}
    assert prod in known, f"{prod} không có trong {src.name}"
    for e in items:
        me = f"{e['id']}@{e['version']}" == prod
        e["stage"] = "production" if me else ("archived" if e["stage"] == "production" else e["stage"])
        if me and bad:
            e.update(bad)
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump({"bundles": items}, sort_keys=False, allow_unicode=True), encoding="utf-8")
    os.replace(tmp, dst)


class Probe:
    """Gọi lặp trong luồng nền; đếm mọi mã khác mã mong đợi."""

    def __init__(self, base: str, name: str, call, pause: float):
        self.name, self.n, self.bad, self.models, self.max_s = name, 0, [], {}, 0.0
        self._stop = threading.Event()

        def loop():
            with httpx.Client(base_url=base, timeout=120) as c:
                while not self._stop.is_set():
                    t = time.perf_counter()
                    try:
                        ok, info = call(c)
                    except Exception as e:  # noqa: BLE001
                        ok, info = False, f"{type(e).__name__}"
                    self.max_s = max(self.max_s, time.perf_counter() - t)
                    self.n += 1
                    if ok:
                        self.models[info] = self.models.get(info, 0) + 1
                    else:
                        self.bad.append(info)
                    self._stop.wait(pause)

        self._th = threading.Thread(target=loop, daemon=True)
        self._th.start()

    def close(self) -> dict:
        self._stop.set()
        self._th.join(130)
        return {"probe": self.name, "requests": self.n, "failed": len(self.bad), "failures": self.bad[:5],
                "ok_by_model": self.models, "max_latency_s": round(self.max_s, 2)}


def frontend_status() -> dict:
    r = subprocess.run(["git", "status", "--porcelain", "--", "app/frontend", "app/backend/openapi.json", "app/deploy"],
                       cwd=ROOT, capture_output=True, text=True)
    return {"changed": [x[3:] for x in r.stdout.splitlines()], "checked": ["app/frontend", "app/backend/openapi.json", "app/deploy"]}


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    ct, uid = (Path(a.ct), Path(a.ct).stem) if a.ct else default_ct()
    store = Path(a.model_store)
    work = Path(tempfile.mkdtemp(prefix="hotswap_"))
    seg_reg, det_reg, token = work / "registry.yaml", work / "registry_detect.yaml", secrets.token_hex(24)
    src_seg, src_det = ROOT / "app/models/registry.yaml", ROOT / "app/models/registry_detect.yaml"
    registry(src_seg, seg_reg, SEG["v1"])
    registry(src_det, det_reg, DET["v1"])
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ, MODEL_STORE=str(store), REGISTRY_PATH=str(seg_reg), DETECT_REGISTRY_PATH=str(det_reg), ADMIN_TOKEN=token,
               SESSION_DIR=str(work / "sessions"), ORT_NUM_THREADS=str(a.threads), PYTHONIOENCODING="utf-8", LOG_LEVEL="INFO")
    log = open(work / "server.log", "w", encoding="utf-8")
    srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "--factory", "caafseg_api.main:create_app", "--host", "127.0.0.1",
                            "--port", str(port), "--workers", "1"], cwd=BACKEND, env=env, stdout=log, stderr=subprocess.STDOUT)
    steps: list[dict] = []
    checks: list[tuple[str, bool]] = []
    probes: list[dict] = []
    t_all = time.perf_counter()
    c = httpx.Client(base_url=base, timeout=1200)
    auth = {"Authorization": f"Bearer {token}"}

    def step(name: str, **info):
        steps.append({"t_s": round(time.perf_counter() - t_all, 1), "step": name, **info})
        print(f"[{steps[-1]['t_s']:7.1f}s] {name}: {json.dumps(info, ensure_ascii=False)}", flush=True)

    def check(name: str, ok: bool):
        checks.append((name, bool(ok)))
        print(f"           {'ĐẠT ' if ok else 'HỎNG'} {name}", flush=True)

    def info() -> dict:
        i = c.get(f"{API}/info").json()
        return {"model": i["model"], "interface_version": (i["model_card"] or {}).get("interface_version"),
                "detector_model": i["detector_model"], "readyz": c.get("/readyz").status_code}

    def expect(v: str) -> dict:
        return {"model": SEG[v], "interface_version": int(v[1]), "detector_model": DET[v], "readyz": 200}

    def reload(tag: str) -> tuple[dict, dict]:
        out = []
        for ep in ("reload-registry", "reload-detect-registry"):
            t = time.perf_counter()
            r = c.post(f"{API}/admin/{ep}", headers=auth)
            out.append({"endpoint": ep, "status": r.status_code, "seconds": round(time.perf_counter() - t, 2), **r.json()})
        step(tag, reload=out)
        return out[0], out[1]

    def segment(click, **kw) -> dict:
        r = c.post(f"{API}/studies/{study}/segmentations", json={"click": dict(zip("zyx", click)), **kw})
        j = r.json()
        return {"status": r.status_code, "model": j.get("model"), "seed_source": j.get("seed_source"), "seconds": j.get("seconds"),
                "z_range": j.get("z_range"), "volume_mm3": (j.get("measurements") or {}).get("volume_mm3"), "flags": j.get("flags")}

    def detect_segment(tag: str) -> tuple[dict, dict, list]:
        t = time.perf_counter()
        r = c.post(f"{API}/studies/{study}/detect")
        d = r.json()
        top = d["candidates"][0]
        det = {"status": r.status_code, "detector_model": d["detector_model"], "seconds": round(time.perf_counter() - t, 1),
               "n_candidates": len(d["candidates"]), "top1": top}
        seg = segment(top["zyx"], seed_source="auto_detect", detector_model=d["detector_model"])
        step(tag, detect=det, segment=seg)
        return det, seg, top["zyx"]

    try:
        for _ in range(240):
            if srv.poll() is not None:
                raise RuntimeError("uvicorn dừng sớm:\n" + (work / "server.log").read_text(encoding="utf-8")[-2000:])
            try:
                if c.get("/readyz").status_code == 200:
                    break
            except httpx.TransportError:
                pass
            time.sleep(0.5)
        pid0 = srv.pid
        step("khởi động v1.0.0", **info())
        check("Khởi động phục vụ cặp v1.0.0", info() == expect("v1"))
        parts = [ct, ct.with_suffix(".raw")]
        files = [("files", (p.name, open(p, "rb"))) for p in parts]
        r = c.post(f"{API}/studies", files=files)
        for _, (_, fh) in files:
            fh.close()
        assert r.status_code == 201, r.text
        study = r.json()["study_id"]
        step("mở ca", shape_zyx=r.json()["shape_zyx"], spacing_zyx_mm=[round(v, 4) for v in r.json()["spacing_zyx_mm"]])
        d1, s1, click = detect_segment("v1.0.0: detect → segment")
        check("v1.0.0 chạy thông detect → segment", d1["status"] == 200 and s1["status"] == 201 and s1["model"] == SEG["v1"])

        def p_info(h):
            x, y = h.get("/readyz"), h.get(f"{API}/info")
            return x.status_code == y.status_code == 200, y.json().get("model") if y.status_code == 200 else f"{x.status_code}/{y.status_code}"

        def p_seg(h):
            r = h.post(f"{API}/studies/{study}/segmentations", json={"click": dict(zip("zyx", click))})
            return r.status_code == 201, r.json().get("model") if r.status_code == 201 else str(r.status_code)

        live = [Probe(base, "/readyz + /api/v1/info", p_info, 0.25), Probe(base, "phân đoạn click", p_seg, 1.0)]
        time.sleep(3)
        # (a) tráo nóng lên v2.0.0
        registry(src_seg, seg_reg, SEG["v2"])
        registry(src_det, det_reg, DET["v2"])
        ra, rb = reload("(a) tráo v1.0.0 → v2.0.0")
        check("(a) Cả hai endpoint báo swapped = true", ra["swapped"] and rb["swapped"])
        check("(a) /api/v1/info trả D3@2.0.0 + a3_gauss_prior@2.0.0, interface_version 2", info() == expect("v2"))
        time.sleep(3)
        probes += [dict(p.close(), phase="tráo v1 → v2") for p in live]
        d2, s2, click = detect_segment("(a) v2.0.0: detect → segment trên ca đang mở")
        check("(a) detect → segment chạy thông, bán kính truyền từ Detector",
              d2["status"] == 200 and s2["status"] == 201 and s2["model"] == SEG["v2"] and s2["seed_source"] == "auto_detect")
        srv_log = (work / "server.log").read_text(encoding="utf-8")
        seg_events = [json.loads(x) for x in srv_log.splitlines() if x.startswith("{") and '"has_radius"' in x]
        check("(a) Nhật ký máy chủ ghi has_radius = true cho lượt auto_detect của v2.0.0",
              any(e.get("has_radius") is True and e.get("model") == SEG["v2"] for e in seg_events))
        live = [Probe(base, "/readyz + /api/v1/info", p_info, 0.25), Probe(base, "phân đoạn click", p_seg, 1.0)]
        # (b) bundle hỏng
        bad = {}
        for kind, spec in (("seg", SEG["v2"]), ("det", DET["v2"])):
            d = work / "hong" / spec.replace("@", "/")
            shutil.copytree(store / spec.replace("@", "/"), d)
            blob = bytearray((d / "model.onnx").read_bytes())
            blob[len(blob) // 2] ^= 1
            (d / "model.onnx").write_bytes(blob)
            bad[kind] = {"uri": d.resolve().as_uri()}
        registry(src_seg, seg_reg, SEG["v2"], bad["seg"])
        registry(src_det, det_reg, DET["v2"], bad["det"])
        ra, rb = reload("(b) registry trỏ tới bundle bị sửa 1 bit trong model.onnx")
        check("(b) Cả hai endpoint từ chối (swapped = false)", not ra["swapped"] and not rb["swapped"] and ra["error"] and rb["error"])
        check("(b) Dịch vụ giữ nguyên cặp v2.0.0, /readyz = 200", info() == expect("v2"))
        s3 = segment(click, seed_source="auto_detect")
        step("(b) phân đoạn sau khi bị từ chối", segment=s3)
        check("(b) Phân đoạn cho đúng kết quả như trước khi thử tráo", s3["status"] == 201 and s3["volume_mm3"] == s2["volume_mm3"])
        # (c) khôi phục rồi tráo lại
        registry(src_seg, seg_reg, SEG["v1"])
        registry(src_det, det_reg, DET["v1"])
        ra, rb = reload("(c) khôi phục v1.0.0")
        check("(c) Khôi phục nóng v1.0.0", ra["swapped"] and rb["swapped"] and info() == expect("v1"))
        s4 = segment(click)
        s4b = segment(click, model=SEG["v2"])
        step("(c) phân đoạn khi v1.0.0 phục vụ, và gọi riêng v2.0.0 theo id@version", mac_dinh=s4, chon_rieng=s4b)
        check("(c) v1.0.0 phục vụ mặc định, v2.0.0 vẫn gọi được theo id@version",
              s4["model"] == SEG["v1"] and s4b["model"] == SEG["v2"] and s4["status"] == s4b["status"] == 201)
        registry(src_seg, seg_reg, SEG["v2"])
        registry(src_det, det_reg, DET["v2"])
        ra, rb = reload("(c) tráo lại v2.0.0")
        s5 = segment(click, seed_source="auto_detect")
        check("(c) Tráo lại v2.0.0, kết quả phân đoạn trùng lượt trước", ra["swapped"] and info() == expect("v2")
              and s5["model"] == SEG["v2"])
        time.sleep(2)
        probes += [dict(p.close(), phase="bundle hỏng → khôi phục → tráo lại") for p in live]
        check("Không request nền nào lỗi trong lúc tráo", all(p["failed"] == 0 and p["requests"] > 0 for p in probes))
        check("Cùng một tiến trình máy chủ từ đầu đến cuối", srv.poll() is None and srv.pid == pid0)
        fe = frontend_status()
        check("0 thay đổi ở app/frontend, app/deploy, openapi.json", not fe["changed"])
    finally:
        c.close()
        srv.terminate()
        srv.wait(30)
        log.close()
        shutil.rmtree(work, ignore_errors=True)
    out = {"created": dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), "passed": all(ok for _, ok in checks),
           "ct": {"dataset": "LUNA16", "series_uid": uid}, "threads": a.threads, "models": {"seg": SEG, "det": DET},
           "registry_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (src_seg, src_det)},
           "checks": [{"name": n, "ok": ok} for n, ok in checks], "background_probes": probes, "steps": steps,
           "n_background_requests": sum(p["requests"] for p in probes), "n_background_failed": sum(p["failed"] for p in probes),
           "total_seconds": round(time.perf_counter() - t_all, 1)}
    dst = Path(a.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.with_name(dst.name + ".json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    dst.with_name(dst.name + ".md").write_text(markdown(out), encoding="utf-8")
    print("TẤT CẢ ĐẠT" if out["passed"] else "CÓ MỤC HỎNG", dst)
    return 0 if out["passed"] else 1


def markdown(o: dict) -> str:
    vn = lambda v, n=1: "—" if v is None else f"{v:.{n}f}".replace(".", ",")  # noqa: E731
    L = ["# Biên bản diễn tập thay nóng cặp mô hình v2.0.0 (PLAN 20.3)", "",
         f"Sinh tự động bởi `tools/rehearse_hotswap.py` lúc {o['created'].replace('T', ' ')}. Máy chủ `uvicorn` thật, bundle thật, "
         f"ONNX Runtime CPU {o['threads']} luồng. Ca thử: một ca LUNA16 (`{o['ct']['series_uid']}`).", "",
         f"**Kết quả: {'đạt toàn bộ' if o['passed'] else 'CÓ MỤC HỎNG'} ({sum(c['ok'] for c in o['checks'])}/{len(o['checks'])} mục).** "
         f"Request nền trong lúc tráo: {o['n_background_requests']}, lỗi: {o['n_background_failed']}.", "",
         "| | Bộ phát hiện | Bộ phân đoạn |", "|---|---|---|",
         *[f"| {k} | `{o['models']['det'][k]}` | `{o['models']['seg'][k]}` |" for k in ("v1", "v2")], "",
         "## Các mục kiểm", "", "| Mục | Kết quả |", "|---|---|",
         *[f"| {c['name']} | {'Đạt' if c['ok'] else '**Hỏng**'} |" for c in o["checks"]], "",
         "## Các lần gọi reload", "", "| Giây thứ | Bước | Endpoint | Kết quả | Đang phục vụ sau đó | Lỗi | Thời gian (giây) |", "|---|---|---|---|---|---|---|"]
    for s in o["steps"]:
        for r in s.get("reload", []):
            L.append(f"| {vn(s['t_s'])} | {s['step']} | `{r['endpoint']}` | {'đã tráo' if r['swapped'] else 'từ chối'} | "
                     f"`{r.get('model') or r.get('detector_model')}` | {r['error'] or '—'} | {vn(r['seconds'], 2)} |")
    L += ["", "## Luồng detect → segment", "", "| Bước | Phát hiện (giây) | Ứng viên Top-1 (z, y, x), đường kính | Phân đoạn (giây) | Lát | Thể tích (mm³) |",
          "|---|---|---|---|---|---|"]
    for s in o["steps"]:
        if "detect" in s:
            d, g = s["detect"], s["segment"]
            L.append(f"| {s['step']} | {vn(d['seconds'])} | {tuple(d['top1']['zyx'])}, {vn(d['top1']['diameter_mm'])} mm | {vn(g['seconds'], 2)} | "
                     f"{g['z_range'][0]}–{g['z_range'][1]} | {vn(g['volume_mm3'])} |")
    L += ["", "## Request nền trong lúc tráo", "", "| Giai đoạn | Loại request | Số request | Lỗi | Chậm nhất (giây) | Đạt theo mô hình |", "|---|---|---|---|---|---|"]
    for p in o["background_probes"]:
        L.append(f"| {p['phase']} | {p['probe']} | {p['requests']} | {p['failed']} | {vn(p['max_latency_s'], 2)} | "
                 + ", ".join(f"`{k}`: {n}" for k, n in p["ok_by_model"].items()) + " |")
    L += ["", "Registry dùng để tráo, thư mục phiên và bundle hỏng nằm trong thư mục tạm và đã xóa sau khi chạy; `models/` chỉ được đọc.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    raise SystemExit(main())
