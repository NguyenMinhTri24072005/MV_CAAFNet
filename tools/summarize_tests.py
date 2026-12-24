"""Gộp kết quả các bộ kiểm thử thành một JSON (Bảng 4.3 của báo cáo) từ tệp JUnit XML của pytest và JSON của Vitest.

    uv run python -X utf8 tools/summarize_tests.py --root <root.xml> --backend <backend.xml> [...] --vitest <vitest.json>
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def junit(*paths: str) -> dict:
    s = [t.attrib for p in paths for t in ET.parse(p).getroot().iter("testsuite")]
    n, bad, skip = (sum(int(t[k]) for t in s) for k in ("tests", "failures", "skipped"))
    bad += sum(int(t["errors"]) for t in s)
    return {"dat": n - bad - skip, "bo_qua": skip, "loi": bad}


def vitest(path: str) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {"dat": d["numPassedTests"], "bo_qua": d["numPendingTests"] + d["numTodoTests"], "loi": d["numFailedTests"]}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--root", required=True)
    p.add_argument("--backend", required=True, nargs="+", help="Một hoặc nhiều tệp, khi bộ test được chia phần chạy song song")
    p.add_argument("--vitest", required=True)
    p.add_argument("--out", default=str(ROOT / "reports/app/test_summary_v2.0.0.json"))
    a = p.parse_args()
    out = {"ngay": dt.date.today().strftime("%d/%m/%Y"), "bo_kiem_thu": [
        {"ten": "Nghiên cứu (pytest)", "noi_dung": "Tiền xử lý, hàm mất mát, mô hình, đánh giá, thống kê, hợp đồng của notebook", **junit(a.root)},
        {"ten": "Máy chủ (pytest)", "noi_dung": "Thư viện suy luận, API, đăng nhập và phân quyền, gói mô hình, duyệt và thay nóng mô hình, kiểm thử vàng của hai cặp mô hình", **junit(*a.backend)},
        {"ten": "Giao diện (Vitest)", "noi_dung": "Thao tác vẽ, tải ảnh lát, hiển thị danh sách gợi ý, đa ngôn ngữ, trạng thái phiên, đăng nhập", **vitest(a.vitest)}]}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, ensure_ascii=False))
    return int(any(x["loi"] for x in out["bo_kiem_thu"]))


if __name__ == "__main__":
    raise SystemExit(main())
