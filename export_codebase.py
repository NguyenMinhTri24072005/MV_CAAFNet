# -*- coding: utf-8 -*-
"""
export_codebase.py - Xuất cấu trúc thư mục và mã nguồn của dự án MV_CAAFNet
(tái hiện CAAF-ResUNet, phân đoạn nốt phổi trên LIDC-IDRI / LUNA16, và ứng dụng caafseg Phase 11-12) ra một file văn bản.

Nội dung xuất (mặc định):
  - File gốc : CLAUDE.md, README.md, requirements-*.txt, .gitignore, .python-version, conftest.py
  - Mã nguồn : src/ (kể cả src/data/), configs/, tests/, tools/, notebooks/ (chỉ cell code/markdown)
  - Ứng dụng : app/backend (caafseg, caafseg_api, tests, pyproject.toml), app/frontend (Next.js: .ts/.tsx/.mjs/.mts,
               tests vitest + Playwright), app/models (registry.yaml, model card)
  - Tài liệu : docs/ (PLANNING, ISSUES, SPEC_REVIEW, MARKDOWN) - tắt bằng --no-docs
  - Tùy chọn : reports/*.md - bật bằng --with-reports

Không xuất: data/, experiments/, models/ (ở GỐC repo, đã gitignore), .venv, .git, .claude, .next, node_modules,
checkpoint (*.pt/*.h5/*.npz/*.onnx), ảnh, PDF, LaTeX (docs/PDF), bản dịch paper; tệp sinh tự động / tạm của app
(lockfile, schema.d.ts sinh từ openapi.json, openapi.json, next-env.d.ts, AGENTS.md của Next.js, model card chép sang
public/, báo cáo Playwright).

Lưu ý: so khớp thư mục loại trừ theo ĐƯỜNG DẪN TƯƠNG ĐỐI từ gốc repo, KHÔNG theo tên. Nếu loại theo
tên "data" thì sẽ làm mất cả src/data/ (pipeline dữ liệu) - cùng lý do .gitignore dùng "/data/".

Cách chạy (từ gốc repo):
  uv run python -X utf8 export_codebase.py
  uv run python -X utf8 export_codebase.py --out codebase_summary.txt --with-reports
  uv run python -X utf8 export_codebase.py --no-docs
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Cấu hình UTF-8 cho console (Windows mặc định cp1252 sẽ lỗi khi in tiếng Việt/emoji)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT_DIR / "codebase_summary.txt"
PROJECT_TITLE = "MV_CAAFNet - CAAF-ResUNet reproduction, LIDC-IDRI / LUNA16, 64x64 CT patches + caafseg app"

# File ở gốc repo được xuất nội dung (theo thứ tự).
ROOT_FILES = [
    "CLAUDE.md",
    "README.md",
    "requirements-local.txt",
    "requirements-colab.txt",
    ".gitignore",
    ".python-version",
    "conftest.py",
]

# Thư mục mã nguồn (tương đối từ gốc repo) được quét, theo thứ tự xuất.
CODE_DIRS = ["src", "configs", "tests", "tools", "notebooks", "app"]
DOC_DIRS = ["docs"]  # bỏ qua khi dùng --no-docs
REPORT_DIRS = ["reports"]  # chỉ quét khi dùng --with-reports

# Loại trừ theo TÊN, ở mọi độ sâu (chỉ những tên không thể trùng với thư mục mã nguồn thật).
# Mọi thư mục bắt đầu bằng "." (.git, .venv, .claude, .pytest_cache, ...) cũng bị loại.
EXCLUDE_DIR_NAMES = {
    "__pycache__",
    ".ipynb_checkpoints",
    "node_modules",
    "wandb",
    "tb_logs",
    "playwright-report",  # báo cáo tạm của Playwright (có .md nên lọt bộ lọc đuôi)
    "test-results",
}

# Loại trừ theo ĐƯỜNG DẪN tương đối từ gốc repo (posix). Thư mục: loại cả cây con.
EXCLUDE_REL_PATHS = {
    "data",  # chỉ data/ ở gốc; src/data/ KHÔNG bị ảnh hưởng
    "experiments",
    "docs/PDF",  # PDF paper + LaTeX luận văn (WIP của người dùng)
    "docs/MARKDOWN/caaf_resunet_markdown/paper.md",  # bản dịch paper (~94 KB), không phải code
    # app/frontend: tệp sinh tự động hoặc bản sao
    "app/frontend/public/model-cards",  # `predev` chép từ app/models (trùng)
    "app/frontend/next-env.d.ts",  # Next.js tự sinh, đã gitignore
    "app/frontend/AGENTS.md",  # Next.js tự sinh
    "app/frontend/pnpm-lock.yaml",  # lockfile (~160 KB)
    "app/frontend/src/lib/api/schema.d.ts",  # sinh từ app/backend/openapi.json (`pnpm gen:api`)
}

EXCLUDE_FILES = {
    "desktop.ini",
    "Thumbs.db",
    ".DS_Store",
}

# .json / .lock không có trong danh sách: openapi.json (sinh từ code), uv.lock, package.json, tsconfig.json bị bỏ qua.
ALLOWED_EXTENSIONS = {".py", ".yaml", ".yml", ".sh", ".bat", ".md", ".toml", ".ts", ".tsx", ".mjs", ".mts"}
NOTEBOOK_EXTENSIONS = {".ipynb"}


def rel_posix(path: Path) -> str:
    """Đường dẫn tương đối từ gốc repo, dùng dấu '/' cho nhất quán trên Windows."""
    return path.relative_to(ROOT_DIR).as_posix()


def is_excluded_dir(path: Path) -> bool:
    name = path.name
    return name in EXCLUDE_DIR_NAMES or name.startswith(".") or rel_posix(path) in EXCLUDE_REL_PATHS


def is_exported_file(path: Path) -> bool:
    if path.name in EXCLUDE_FILES or rel_posix(path) in EXCLUDE_REL_PATHS:
        return False
    ext = path.suffix.lower()
    return ext in ALLOWED_EXTENSIONS or ext in NOTEBOOK_EXTENSIONS


def collect_files(scan_dirs: list[str]) -> list[Path]:
    """Gom danh sách file sẽ xuất (file gốc trước, rồi từng thư mục theo thứ tự).

    Chỉ đi vào các thư mục trong whitelist nên không bao giờ duyệt data/ hay experiments/ (rất nặng).
    Cây thư mục và phần nội dung dùng chung danh sách này để luôn khớp nhau.
    """
    files: list[Path] = []

    for name in ROOT_FILES:
        p = ROOT_DIR / name
        if p.is_file():
            files.append(p)

    for d in scan_dirs:
        base = ROOT_DIR / d
        if not base.is_dir() or is_excluded_dir(base):
            continue
        for root_str, dirs, names in os.walk(base):
            root = Path(root_str)
            dirs[:] = sorted(x for x in dirs if not is_excluded_dir(root / x))
            for fname in sorted(names):
                p = root / fname
                if is_exported_file(p):
                    files.append(p)
    return files


def render_tree(node: dict, prefix: str = "") -> str:
    """Vẽ cây từ dict lồng nhau (giá trị None = file, dict = thư mục); thư mục lên trước."""
    out = ""
    items = sorted(node.items(), key=lambda kv: (kv[1] is None, kv[0].lower()))
    for i, (name, child) in enumerate(items):
        is_last = i == len(items) - 1
        connector = "└── " if is_last else "├── "
        if child is None:
            out += prefix + connector + name + "\n"
        else:
            out += prefix + connector + name + "/\n"
            out += render_tree(child, prefix + ("    " if is_last else "│   "))
    return out


def generate_tree(files: list[Path]) -> str:
    tree: dict = {}
    for p in files:
        parts = p.relative_to(ROOT_DIR).parts
        node = tree
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = None
    return f"{ROOT_DIR.name}/\n" + render_tree(tree, prefix="  ")


def count_subdirs(path: Path) -> int:
    try:
        return sum(1 for x in path.iterdir() if x.is_dir())
    except (PermissionError, FileNotFoundError):
        return 0


def artifacts_summary(with_reports: bool) -> str:
    """Ghi chú các thư mục KHÔNG xuất nội dung (dữ liệu, kết quả chạy)."""
    lines: list[str] = []
    data_dir = ROOT_DIR / "data"
    if data_dir.is_dir():
        lines.append("  ├── data/ (index/interim/processed .h5, splits - bỏ qua; raw nằm ở D:\\ hoặc Drive)")
    exp_dir = ROOT_DIR / "experiments"
    if exp_dir.is_dir():
        per_ds = {d.name: count_subdirs(d) for d in sorted(exp_dir.iterdir()) if d.is_dir()}
        detail = ", ".join(f"{k}={v}" for k, v in per_ds.items())
        lines.append(f"  ├── experiments/ ({sum(per_ds.values())} run: {detail}; chứa last.pt/best.pt/preds.npz - bỏ qua)")
    if (ROOT_DIR / "reports").is_dir() and not with_reports:
        lines.append("  ├── reports/ (bảng/hình kết quả - dùng --with-reports để xuất các file .md)")
    if (ROOT_DIR / "models").is_dir():
        lines.append("  ├── models/ (model bundle ONNX - bỏ qua; danh mục ở app/models/registry.yaml)")
    if (ROOT_DIR / "docs" / "PDF").is_dir():
        lines.append("  └── docs/PDF/ (paper PDF + LaTeX luận văn - bỏ qua)")
    return "\n".join(lines) + "\n" if lines else ""


def notebook_to_text(content: str, rel: str) -> str:
    """Trích cell code/markdown của notebook (bỏ output để file gọn)."""
    try:
        nb = json.loads(content)
    except Exception as e:
        return f"Error parsing notebook {rel}: {e}\n"

    out = "# [Jupyter Notebook Content Extraction]\n\n"
    for i, cell in enumerate(nb.get("cells", [])):
        c_type = cell.get("cell_type", "unknown")
        src = cell.get("source", "")
        src = src if isinstance(src, str) else "".join(src)
        if c_type == "code":
            out += f"# --- [Cell {i + 1} - Code] ---\n{src.strip()}\n\n"
        elif c_type == "markdown":
            out += f"# --- [Cell {i + 1} - Markdown] ---\n"
            out += "".join(f"# {line}\n" for line in src.splitlines())
            out += "\n"
    return out


def write_summary(output_file: Path, include_docs: bool = True, with_reports: bool = False) -> None:
    print(f"📦 Đang quét và xuất mã nguồn dự án tại: {ROOT_DIR}")

    scan_dirs = list(CODE_DIRS)
    if include_docs:
        scan_dirs += DOC_DIRS
    if with_reports:
        scan_dirs += REPORT_DIRS
    files = collect_files(scan_dirs)

    exported = 0
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8", newline="\n") as f:
        # 1. CÂY THƯ MỤC DỰ ÁN
        f.write("=" * 80 + "\n")
        f.write(f"PROJECT DIRECTORY STRUCTURE ({PROJECT_TITLE})\n")
        f.write("=" * 80 + "\n\n")
        f.write(generate_tree(files))

        note = artifacts_summary(with_reports)
        if note:
            f.write("\nData & Artifacts Directory Summary (không xuất nội dung):\n")
            f.write(note)

        # 2. TOÀN BỘ NỘI DUNG MÃ NGUỒN
        f.write("\n" + "=" * 80 + "\n")
        f.write("SOURCE CODE & SPECIFICATION FILES\n")
        f.write("=" * 80 + "\n\n")

        for path in files:
            rel = rel_posix(path)
            f.write(f"\n{'-' * 80}\n")
            f.write(f"FILE: {rel}\n")
            f.write(f"{'-' * 80}\n\n")
            try:
                # utf-8-sig: bỏ BOM nếu có; errors=replace: không làm hỏng cả lần xuất vì 1 file lỗi mã hóa
                content = path.read_text(encoding="utf-8-sig", errors="replace")
                if path.suffix.lower() in NOTEBOOK_EXTENSIONS:
                    f.write(notebook_to_text(content, rel))
                else:
                    f.write(content.rstrip("\n") + "\n")
                exported += 1
            except Exception as e:
                f.write(f"Error reading file {rel}: {e}\n")

    size_mb = output_file.stat().st_size / (1024 * 1024)
    print(f"✅ Đã xuất thành công {exported}/{len(files)} files vào: {output_file}")
    print(f"📊 Dung lượng tệp: {size_mb:.2f} MB")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Xuất cấu trúc + mã nguồn dự án MV_CAAFNet ra một file văn bản.")
    p.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help=f"File đầu ra (mặc định: {DEFAULT_OUTPUT.name} ở gốc repo)")
    p.add_argument("--no-docs", action="store_true", help="Không xuất thư mục docs/ (chỉ code + file gốc)")
    p.add_argument("--with-reports", action="store_true", help="Xuất thêm các file .md trong reports/ (bảng kết quả, seed_variance, ...)")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    write_summary(args.out.resolve(), include_docs=not args.no_docs, with_reports=args.with_reports)
