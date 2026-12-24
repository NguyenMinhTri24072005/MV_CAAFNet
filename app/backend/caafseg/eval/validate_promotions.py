"""Kiểm hồ sơ thăng hạng trước khi gộp PR (SPECS §13.3, §14.1–14.2) — dùng trong `.github/workflows/model-validate.yml`.

    cd app/backend && uv run python -m caafseg.eval.validate_promotions

Luôn kiểm, cho cả `registry.yaml` và `registry_detect.yaml`: lược đồ, đúng một `production`, và mỗi bundle `staging` / `production` có
`promotion.json` + `promotion_report.md` đạt đủ sáu cổng. Từng phép kiểm được **tính lại từ số liệu trong báo cáo**, không tin cờ `passed`.
Bundle `uri: https://` (tệp `.zip`) được tải về và tính lại SHA-256. Bundle `file://` không có trên runner nên chỉ máy chủ kiểm được lúc nạp.
Không kiểm được liệu số trong báo cáo có đúng với lần chạy thật hay không: việc đó thuộc người duyệt.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from caafseg.bundle import BundleError, load_registry, validate_registry
from caafseg.eval.evaluate_bundle import CRITERIA, GATES, MARGIN_PT, REQUIRED, SCHEMA_VERSION, checked_digest, render

REGISTRIES = {"seg": ("registry.yaml", "promotions"), "det": ("registry_detect.yaml", "promotions_detect")}
REPORT_FILES = {"promotion.json", "promotion_report.md"}
# Lên production ở CP-11 và Phase 20.3, trước khi có sáu cổng (SPECS §14.2 "không áp dụng ngược"). Gắn với đúng mã băm.
GRANDFATHERED = {
    ("caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos", "1.0.0"): "716df9ed7b7bb67a92d5da11b16e6e4dbd89f6d66b3a3a3a55a5fdf3d5179e1f",
    ("caafseg-luna16-a3_gauss_prior", "2.0.0"): "744bc24d2d27aedd32cb5cdb83cb07a79b4b7a6fb28b5869f5f75d192922c881",
    ("caafdet-luna16-scpm_baseline", "1.0.0"): "0a35ff28ffd86a28db172d690d6f1d8a10fe5c1d864312e2eb084a5f62d1beff",
    ("caafdet-luna16-scpm_full_aug3d_cos", "2.0.0"): "e9f971c48d0f06c28a9a2a48eb00fe8e32fc8e8ae4bce071287074c21e49bed8",
}
LIMITS = {"Thời gian phân đoạn p95": "segment_p95_max_s", "Bộ nhớ đỉnh của cặp mô hình": "peak_rss_max_mb", "Lượt quét lâu nhất": "detect_max_s"}


def recheck(c: dict[str, Any]) -> bool:
    """Tính lại một phép kiểm từ số liệu của nó."""
    name = c["name"]
    if c.get("missing") or not c.get("passed"):
        return False
    if name in LIMITS:
        return c.get("new") is not None and float(c["new"]) <= CRITERIA[LIMITS[name]]
    if name.startswith(("Dice 3D", "LNDb Tầng 2", "CPM")):
        lo = (c.get("ci95") or [None])[0]
        return lo is not None and (lo > MARGIN_PT or (name == "CPM trên LUNA16 test" and c["delta"] > 0))
    if name.startswith("Tỷ lệ"):
        return c["new"] <= c["old"] + 1e-9
    if name.startswith("Recall"):
        return c["new"] >= c["old"] - 1e-9
    return True                                        # parity, SHA256SUMS, model card: có / không


def check_report(folder: Path, kind: str, entry: dict[str, Any], labels: dict[str, set[str]]) -> list[str]:
    label = f"{entry['id']}@{entry['version']}"
    lack = [n for n in sorted(REPORT_FILES) if not (folder / n).is_file()]
    if lack:
        return [f"{label}: thiếu {', '.join(lack)} trong {folder.as_posix()}"]
    try:
        rep = json.loads((folder / "promotion.json").read_text(encoding="utf-8"))
        errs = []
        for key, want in (("schema_version", SCHEMA_VERSION), ("kind", kind), ("candidate", label), ("sha256", entry["sha256"]),
                          ("criteria", CRITERIA), ("n_boot", 10000), ("seed", 2024), ("passed", True)):
            if rep[key] != want:
                errs.append(f"{label}: promotion.json có {key} = {rep[key]!r}, cần {want!r}")
        if rep["baseline"] not in labels[kind] or rep["baseline"] == label:
            errs.append(f"{label}: mốc so sánh {rep['baseline']} không hợp lệ")
        if rep["partner"] not in labels["det" if kind == "seg" else "seg"]:
            errs.append(f"{label}: mô hình ghép cặp {rep['partner']} không có trong registry")
        for g in GATES:
            checks = {c["name"]: c for c in rep["gates"][g]["checks"]}
            for name in dict.fromkeys([*REQUIRED[kind][g], *checks]):
                if name not in checks:
                    errs.append(f"{label}: {g} thiếu phép kiểm “{name}”")
                elif not recheck(checks[name]):
                    errs.append(f"{label}: {g} KHÔNG ĐẠT — {name}")
        if (folder / "promotion_report.md").read_text(encoding="utf-8") != render(rep):
            errs.append(f"{label}: promotion_report.md không khớp promotion.json (không sửa tay, chạy lại evaluate_bundle)")
        return errs
    except (KeyError, TypeError, ValueError, IndexError) as e:
        return [f"{label}: promotion.json sai cấu trúc ({type(e).__name__}: {e})"]


def check_download(entry: dict[str, Any], opener: Any = urllib.request.urlopen) -> list[str]:
    label = f"{entry['id']}@{entry['version']}"
    try:
        with tempfile.TemporaryDirectory() as tmp:
            z = Path(tmp) / "bundle.zip"
            with opener(entry["uri"], timeout=60) as resp, z.open("wb") as fh:
                while block := resp.read(1 << 20):
                    fh.write(block)
            with zipfile.ZipFile(z) as zf:
                zf.extractall(Path(tmp) / "b")
            got = checked_digest(Path(tmp) / "b")
        return [] if got == entry["sha256"] else [f"{label}: SHA-256 của tệp tải về ({got[:12]}…) khác registry"]
    except (OSError, zipfile.BadZipFile, BundleError) as e:
        return [f"{label}: không tải / kiểm được bundle ({type(e).__name__}: {e})"]


def validate(models: Path, download: bool = True) -> list[str]:
    errs: list[str] = []
    entries: dict[str, list[dict]] = {}
    for kind, (name, _) in REGISTRIES.items():
        try:
            es = load_registry(models / name)
        except Exception as exc:  # noqa: BLE001 — YAML hỏng cũng là lỗi cần báo, không làm hỏng lượt kiểm
            return [f"{name}: không đọc được ({type(exc).__name__}: {exc})"]
        found = validate_registry(es, require_production=True)
        if kind == "det":
            found += [f"mục {i}: thiếu task: detect" for i, e in enumerate(es) if e.get("task") != "detect"]
        errs += [f"{name}: {e}" for e in found]
        entries[kind] = es
    if errs:
        return errs
    labels = {k: {f"{e['id']}@{e['version']}" for e in es} for k, es in entries.items()}
    for kind, (name, folder) in REGISTRIES.items():
        root = models / folder
        for e in entries[kind]:
            key = (e["id"], str(e["version"]))
            if e["stage"] in ("staging", "production") and GRANDFATHERED.get(key) != e["sha256"]:
                errs += check_report(root / key[0] / key[1], kind, e, labels)
            if str(e["uri"]).startswith("https://"):
                if e["stage"] == "production":
                    errs.append(f"{name}: {key[0]}@{key[1]} dùng https://, máy chủ hiện chỉ nạp được file://")
                if download:
                    errs += check_download(e)
        # chỉ hai tệp tổng hợp được vào git; chặn lỡ tay đưa bảng từng nốt của LNDb (CC BY-NC-ND 4.0)
        for p in sorted(root.rglob("*")) if root.is_dir() else ():
            if p.is_file() and (p.name not in REPORT_FILES or len(p.relative_to(root).parts) != 3):
                errs.append(f"{folder}/{p.relative_to(root).as_posix()}: chỉ được có {' và '.join(sorted(REPORT_FILES))}")
    return errs


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Kiểm registry và hồ sơ thăng hạng (SPECS §13.3)")
    p.add_argument("--models-dir", default=str(Path(__file__).resolve().parents[3] / "models"), help="Thư mục app/models")
    p.add_argument("--no-download", action="store_true", help="Bỏ bước tải bundle https://")
    a = p.parse_args(argv)
    errs = validate(Path(a.models_dir), not a.no_download)
    for e in errs:
        print(f"[LỖI] {e}")
    print("KHÔNG ĐẠT: không được gộp PR này." if errs else "Registry và hồ sơ thăng hạng hợp lệ.")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
