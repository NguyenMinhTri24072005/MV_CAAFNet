"""SPECS §12.1: `app/backend` không import torch / `src.models` / `src.losses`; nạp `caafseg` và `caafseg_api` không kéo
torch vào."""
from __future__ import annotations

import re
import subprocess
import sys

from conftest import BACKEND, REPO_ROOT

FORBIDDEN = re.compile(r"^\s*(import\s+torch|from\s+torch|import\s+src\.(models|losses)|from\s+src\.(models|losses)"
                       r"|from\s+src\s+import\s+(models|losses))", re.M)


def test_no_forbidden_imports_in_source():
    files = [p for p in BACKEND.rglob("*.py") if ".venv" not in p.parts]
    assert files
    bad = [str(p.relative_to(BACKEND)) for p in files if FORBIDDEN.search(p.read_text(encoding="utf-8"))]
    assert bad == []


def test_import_does_not_load_torch():
    code = ("import sys; import caafseg, caafseg.export, caafseg.edit, caafseg.package, caafseg.eval.click_eval, "
            "caafseg_api.main; caafseg_api.main.create_app(); "
            "bad = [m for m in sys.modules if m == 'torch' or m.startswith(('torch.', 'src.models', 'src.losses'))]; "
            "print(bad); assert not bad")
    r = subprocess.run([sys.executable, "-c", code], cwd=BACKEND, capture_output=True, text=True,
                       env={**__import__("os").environ, "PYTHONPATH": f"{BACKEND}{__import__('os').pathsep}{REPO_ROOT}"})
    assert r.returncode == 0, r.stdout + r.stderr
