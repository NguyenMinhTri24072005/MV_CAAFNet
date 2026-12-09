"""Xuất `app/backend/openapi.json` (nguồn sinh client TypeScript, SPECS §12.3):

    cd app/backend && uv run python -m caafseg_api.openapi_export            # ghi openapi.json
    cd app/backend && uv run python -m caafseg_api.openapi_export --check    # chỉ kiểm tệp đã commit còn khớp

`tests/test_api_basic.py::test_openapi_json_up_to_date` chặn lệch schema.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from caafseg_api.main import create_app
from caafseg_api.settings import Settings

OUT = Path(__file__).resolve().parents[1] / "openapi.json"


def render() -> str:
    app = create_app(Settings(load_model_on_startup=False))
    return json.dumps(app.openapi(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    text = render()
    if "--check" in argv:
        ok = OUT.is_file() and OUT.read_text(encoding="utf-8") == text
        print("openapi.json khớp" if ok else "openapi.json LỆCH — chạy lại không có --check")
        return 0 if ok else 1
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"đã ghi {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
