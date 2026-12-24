"""Hợp đồng Notebook ↔ CLI ↔ SPECS Phụ lục A/B (không cần torch).

- 12 notebook là JSON / nbformat hợp lệ, cell đầu tiên là code cell tham số, không còn chuỗi cũ.
- Mọi cờ `--...` notebook lắp vào lệnh `python -m src.<script>` đều có thật trong `build_parser()`.
- Mỗi script ở Phụ lục A có đúng số lượng & tên tham số; 100% tham số được lộ ra ở cell 1 và truyền vào lệnh.
- Không có token / secret hardcode trong notebook hay mã nguồn.
Cờ CLI được đọc tĩnh từ mã nguồn `build_parser()` (AST) nên không phải import `src.train` (cần torch).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import utils  # noqa: E402

NB_DIR = ROOT / "notebooks"
BACKEND = ROOT / "app" / "backend"
BACKEND_FILES = [p for p in [*BACKEND.glob("caafseg/**/*.py"), *BACKEND.glob("caafseg_api/**/*.py"),
                             *BACKEND.glob("tests/*.py"), BACKEND / "pyproject.toml",
                             *(ROOT / "app" / "models").glob("**/*.yaml")] if p.is_file()]
NOTEBOOKS = ["00_colab_data_survey.ipynb", "01_colab_preprocess.ipynb", "02_colab_preprocess_detect.ipynb",
             "10_colab_train.ipynb",
             "11_colab_evaluate.ipynb", "12_colab_stats_figures.ipynb", "13_colab_export_bundle.ipynb",
             "14_colab_train_detect.ipynb", "15_colab_e2e_eval.ipynb",
             "16_colab_train_rgsn.ipynb", "20_user_inference.ipynb", "21_colab_demo_server.ipynb",
             "22_colab_gpu_worker.ipynb"]
SCRIPTS = {
    "src.data.build_index": "src/data/build_index.py",
    "src.data.preprocess_lidc": "src/data/preprocess_lidc.py",
    "src.data.preprocess_luna16": "src/data/preprocess_luna16.py",
    "src.data.make_splits": "src/data/make_splits.py",
    "src.data.pack_h5": "src/data/pack_h5.py",
    "src.train": "src/train.py",
    "src.evaluate": "src/evaluate.py",
    "src.stats_test": "src/stats_test.py",
    "src.report": "src/report.py",
    "src.visualize": "src/visualize.py",
    # Phase 10 — kiểm định ngoại viện (preprocess_nsclc, external_report chạy Local; chỉ evaluate_external ở notebook 11)
    "src.data.preprocess_nsclc": "src/data/preprocess_nsclc.py",
    "src.evaluate_external": "src/evaluate_external.py",
    "src.external_report": "src/external_report.py",
    # Phase 11 — model bundle (cần torch) & đánh giá click (thư viện caafseg ở app/backend, không torch)
    "src.export_bundle": "src/export_bundle.py",
    "caafseg.eval.click_eval": "app/backend/caafseg/eval/click_eval.py",
    # Phase 15 — Detector 3D (preprocess_3d ở notebook 02 hoặc Local; train/eval/export ở notebook 14)
    "src.detect.preprocess_3d": "src/detect/preprocess_3d.py",
    "src.detect.train_det": "src/detect/train_det.py",
    "src.detect.eval_det": "src/detect/eval_det.py",
    "src.detect.export_det_bundle": "src/detect/export_det_bundle.py",
    # Phase 17 — đánh giá ghép nối Detector → CAAF-ResUNet (app/backend, không torch; notebook 15 trên Colab GPU)
    "caafseg.eval.e2e_eval": "app/backend/caafseg/eval/e2e_eval.py",
    "caafseg.eval.evaluate_bundle": "app/backend/caafseg/eval/evaluate_bundle.py",
    # Phase 20 — RGSN-CAAFNet-2.5D (notebook 16)
    "src.rgsn.train_25d": "src/rgsn/train_25d.py",
    "src.rgsn.eval_25d": "src/rgsn/eval_25d.py",
    "src.rgsn.export_bundle_v2": "src/rgsn/export_bundle_v2.py",
}
# Tham số CLI → biến ở cell 1 của notebook tương ứng (hợp đồng Phụ lục B)
EXPOSURE = {
    "00_colab_data_survey.ipynb": {"src.data.build_index": {
        "--lidc-dir": "RAW_LIDC_DIR", "--luna16-dir": "RAW_LUNA16_DIR", "--out-dir": "INDEX_OUT_DIR", "--workers": "WORKERS"}},
    "01_colab_preprocess.ipynb": {
        "src.data.preprocess_lidc": {"--raw-dir": "RAW_LIDC_DIR", "--index-dir": "INDEX_DIR", "--out-dir": "INTERIM_DIR",
                                     "--config": "DATA_CFG", "--workers": "WORKERS", "--limit": "LIMIT_SCANS"},
        "src.data.preprocess_luna16": {"--raw-dir": "RAW_LUNA16_DIR", "--lidc-dir": "RAW_LIDC_DIR",
                                       "--index-dir": "INDEX_DIR", "--out-dir": "INTERIM_DIR", "--config": "DATA_CFG",
                                       "--workers": "WORKERS", "--limit": "LIMIT_SCANS"},
        "src.data.make_splits": {"--index": "INTERIM_DIR", "--out": "SPLITS_OUT", "--config": "DATA_CFG",
                                 "--mode": "SPLIT_MODE"},
        "src.data.pack_h5": {"--interim-dir": "INTERIM_DIR", "--splits": "SPLITS_OUT", "--out-dir": "LOCAL_PACK_TMP",
                             "--config": "DATA_CFG", "--copy-to-drive-dir": "DRIVE_PROCESSED_OUT"},
    },
    "02_colab_preprocess_detect.ipynb": {"src.detect.preprocess_3d": {
        "--dataset": "DATASET", "--raw-dir": "RAW_LUNA16_DIR", "--out-dir": "OUT_ROOT", "--splits": "SPLITS_ROOT",
        "--config": "CONFIG", "--workers": "WORKERS", "--limit": "LIMIT", "--qc-dir": "QC_DIR"}},
    "10_colab_train.ipynb": {"src.train": {
        "--config": "CONFIG", "--dataset": "DATASET", "--data-dir": "LOCAL_DATA_DIR", "--out-dir": "OUT_DIR",
        "--set": "EXTRA_SET", "--resume": "RESUME", "--run-name": "RUN_NAME", "--max-batches": "MAX_BATCHES",
        "--overfit-steps": "OVERFIT_STEPS", "--model": "MODEL", "--aaf-mode": "AAF_MODE", "--loss": "LOSS",
        "--lambda": "LAMBDA", "--epochs": "EPOCHS", "--batch-size": "BATCH_SIZE", "--lr": "LR",
        "--weight-decay": "WEIGHT_DECAY", "--amp": "AMP", "--augment": "AUGMENT", "--seed": "SEED"}},
    "11_colab_evaluate.ipynb": {"src.evaluate": {
        "--run-dir": "RUN_DIRS", "--data-dir": "LOCAL_DATA_DIR", "--dataset": "DATASET_OVERRIDE", "--ckpt": "CKPTS",
        "--split": "SPLIT", "--batch-size": "BATCH_SIZE", "--threshold": "THRESHOLD", "--save-preds": "SAVE_PREDS"},
        "src.evaluate_external": {
            "--run-dir": "EXT_RUN_DIRS", "--data-dir": "LOCAL_DATA_DIR", "--ext-dataset": "EXT_DATASET",
            "--ckpt": "EXT_CKPTS", "--batch-size": "BATCH_SIZE", "--save-preds": "SAVE_PREDS"}},
    "12_colab_stats_figures.ipynb": {
        "src.report": {"--exp-root": "EXP_ROOT", "--out-dir": "OUT_REPORTS_DIR", "--ckpt": "REPORT_CKPT",
                       "--seed": "REPORT_SEED", "--include-sensitivity": "INCLUDE_SENSITIVITY"},
        "src.stats_test": {"--a": "STATS_PAIRS", "--b": "STATS_PAIRS", "--metric": "STATS_METRIC", "--out": "STATS_OUT_DIR"},
        "src.visualize": {"--run-dirs": "VIZ_RUN_DIRS", "--kind": "VIZ_KINDS", "--out-dir": "OUT_REPORTS_DIR",
                          "--data-dir": "LOCAL_DATA_DIR", "--ckpt": "VIZ_CKPT", "--split": "VIZ_SPLIT",
                          "--patch-ids": "PATCH_IDS", "--layer": "GRADCAM_LAYERS", "--dataset": "VIZ_DATASET_OVERRIDE"},
    },
    "13_colab_export_bundle.ipynb": {"src.export_bundle": {
        "--run-dir": "RUN_DIR", "--ckpt": "CKPT", "--version": "VERSION", "--bundle-id": "BUNDLE_ID",
        "--out-dir": "OUT_DIR", "--opset": "OPSET", "--parity-data": "PARITY_DATA", "--parity-n": "PARITY_N"}},
    "14_colab_train_detect.ipynb": {
        "src.detect.train_det": {
            "--config": "CONFIG", "--data-dir": "DATA_DIR", "--splits": "SPLITS", "--out-dir": "OUT_DIR",
            "--set": "EXTRA_SET", "--resume": "RESUME", "--run-name": "RUN_NAME", "--epochs": "EPOCHS",
            "--batch-size": "BATCH_SIZE", "--grad-accum": "GRAD_ACCUM", "--lr": "LR", "--amp": "AMP", "--seed": "SEED",
            "--max-batches": "MAX_BATCHES", "--overfit-steps": "OVERFIT_STEPS"},
        "src.detect.eval_det": {
            "--run-dir": "EVAL_RUN_DIR", "--data-dir": "EVAL_DATA_DIR", "--splits": "EVAL_SPLITS",
            "--dataset": "EVAL_DATASETS", "--ckpt": "EVAL_CKPT", "--stride": "EVAL_STRIDE",
            "--score-thresh": "SCORE_THRESH", "--nms-siou": "NMS_SIOU", "--n-boot": "N_BOOT", "--seed": "BOOT_SEED",
            "--out-dir": "EVAL_OUT_DIR"},
        "src.detect.export_det_bundle": {
            "--run-dir": "EXPORT_RUN_DIR", "--ckpt": "EXPORT_CKPT", "--version": "VERSION", "--bundle-id": "BUNDLE_ID",
            "--out-dir": "MODEL_OUT_DIR", "--opset": "OPSET", "--parity-data": "PARITY_DATA", "--parity-n": "PARITY_N",
            "--sw-stride-cpu": "SW_STRIDE_CPU"}},
    "15_colab_e2e_eval.ipynb": {"caafseg.eval.e2e_eval": {
        "--luna16-dir": "LUNA16_DIR", "--nsclc-dir": "NSCLC_DIR", "--splits": "SPLITS", "--selected": "SELECTED",
        "--model-store": "MODEL_STORE", "--detect-model": "DETECT_MODEL", "--seg-model": "SEG_MODEL", "--top-k": "TOP_K",
        "--min-score": "MIN_SCORE", "--n-boot": "N_BOOT", "--seed": "SEED", "--out-dir": "OUT_DIR"}},
    "16_colab_train_rgsn.ipynb": {
        "src.rgsn.train_25d": {
            "--config": "CONFIG", "--dataset": "DATASET", "--data-dir": "DATA_DIR", "--out-dir": "OUT_DIR",
            "--set": "EXTRA_SET", "--resume": "RESUME", "--run-name": "RUN_NAME", "--max-batches": "MAX_BATCHES",
            "--overfit-steps": "OVERFIT_STEPS", "--epochs": "EPOCHS", "--batch-size": "BATCH_SIZE", "--lr": "LR",
            "--amp": "AMP", "--seed": "SEED"},
        "src.rgsn.eval_25d": {
            "--run-dir": "EVAL_RUN_DIR", "--data-dir": "DATA_DIR", "--dataset": "EVAL_DATASET", "--ckpt": "EVAL_CKPT",
            "--split": "EVAL_SPLITS", "--modes": "EVAL_MODES", "--batch-size": "EVAL_BATCH_SIZE",
            "--save-preds": "SAVE_PREDS"},
        "src.rgsn.export_bundle_v2": {
            "--run-dir": "EXPORT_RUN_DIR", "--ckpt": "EXPORT_CKPT", "--version": "VERSION", "--bundle-id": "BUNDLE_ID",
            "--out-dir": "MODEL_OUT_DIR", "--opset": "OPSET", "--parity-data": "PARITY_DATA", "--parity-n": "PARITY_N",
            "--tracked-propagation": "TRACKED_PROPAGATION", "--centroid-jump-factor": "CENTROID_JUMP_FACTOR",
            "--adaptive-extent": "ADAPTIVE_EXTENT"}},
    "20_user_inference.ipynb": {"caafseg.eval.click_eval": {
        "--raw-dir": "RAW_DIR", "--selected": "SELECTED", "--model-store": "MODEL_STORE", "--model": "MODEL",
        "--jitter-px": "JITTER_PX", "--repeats": "REPEATS", "--seed": "SEED", "--n-boot": "N_BOOT", "--out-dir": "OUT_DIR"}},
    # Phase 21.2 — máy chủ demo: chạy uvicorn trực tiếp, không gọi script CLI nào
    "21_colab_demo_server.ipynb": {},
    "22_colab_gpu_worker.ipynb": {},                             # Option 3: chỉ chạy hai mô hình cho laptop
}
SPEC = (ROOT / "docs" / "PLANNING" / "SPECS.md").read_text(encoding="utf-8")
HELPERS = {"src.train": ("train_args(",)}  # hàm trong notebook dựng danh sách tham số cho `python -m src.train`


# ---------------------------------------------------------------------------
# Trích xuất
# ---------------------------------------------------------------------------
def parser_actions(module: str) -> list[list[str]]:
    """Danh sách option_strings của từng action trong `build_parser()` (đọc AST, không import script)."""
    tree = ast.parse((ROOT / SCRIPTS[module]).read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_parser")
    calls = sorted((n for n in ast.walk(fn) if isinstance(n, ast.Call)), key=lambda n: (n.lineno, n.col_offset))
    actions: list[list[str]] = []
    for node in calls:
        name = getattr(node.func, "attr", getattr(node.func, "id", ""))
        if name == "add_argument":
            opts = [a.value for a in node.args if isinstance(a, ast.Constant) and str(a.value).startswith("--")]
            boolean = any(isinstance(k.value, ast.Attribute) and k.value.attr == "BooleanOptionalAction"
                          for k in node.keywords if k.arg == "action")
            actions.append(opts + ([f"--no-{opts[0][2:]}"] if boolean else []))
        elif name in ("add_common_args", "add_train_shortcuts"):
            p = getattr(utils, name)(argparse.ArgumentParser(add_help=False))
            actions += [list(a.option_strings) for a in p._actions]
    return actions


def appendix_a() -> dict[str, tuple[set[str], int]]:
    section = SPEC.split("## Phụ lục A", 1)[1].split("\n## ", 1)[0]
    out = {}
    for line in section.splitlines():
        m = re.match(r"\|\s*P\d+\s*\|\s*`((?:src|caafseg)\.[\w.]+)`\s*\|(.*)\|\s*(\d+)\s*\|\s*$", line)
        if not m:
            continue
        flags = set(re.findall(r"`(--[a-z0-9-]+)`", m[2]))
        if "cờ tắt" in m[2]:
            flags |= {s for a in utils.add_train_shortcuts(argparse.ArgumentParser(add_help=False))._actions
                      for s in a.option_strings}
        out[m[1]] = (flags, int(m[3]))
    return out


def load_nb(name: str) -> dict:
    return json.loads((NB_DIR / name).read_text(encoding="utf-8"))


def code_cells(nb: dict) -> list[str]:
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def cell1_vars(src: str) -> set[str]:
    return {t.id for n in ast.parse(src).body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}


def flags_in(src: str) -> set[str]:
    return set(re.findall(r"""["'](--[a-z][a-z0-9-]*)["']""", src))


ALL_FLAGS = {m: {s for a in parser_actions(m) for s in a} for m in SCRIPTS}


# ---------------------------------------------------------------------------
# Kiểm thử
# ---------------------------------------------------------------------------
def test_notebook_set():
    assert sorted(p.name for p in NB_DIR.iterdir() if p.name != "desktop.ini") == NOTEBOOKS


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_valid_json_first_cell_is_parameters(name):
    nb = load_nb(name)
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] >= 4
    first = nb["cells"][0]
    assert first["cell_type"] == "code", "cell đầu tiên phải là cell tham số"
    src = "".join(first["source"])
    assert {"REPO_URL", "BRANCH", "DRIVE_ROOT"} <= cell1_vars(src)
    assert "import " not in src and "run(" not in src, "cell tham số chỉ gán biến"
    for code in code_cells(nb):
        compile(code, name, "exec")


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_no_legacy_strings(name):
    text = (NB_DIR / name).read_text(encoding="utf-8")
    for legacy in ("DRIVE_CT208E_ROOT", "LIDC_IDRI_raw", "LUNA16_Extracted", "pylidc", "SOURCES/"):
        assert legacy not in text, legacy


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_every_notebook_flag_exists_in_parser(name):
    for code in code_cells(load_nb(name))[1:]:
        used = flags_in("\n".join(ln for ln in code.splitlines() if "git" not in ln))  # bỏ cờ của lệnh git (setup)
        if "--factory" in used:                                  # notebook 21, 22: cờ của uvicorn / cloudflared, không phải của src
            continue
        if not used:
            continue
        modules = [m for m in SCRIPTS if f'"{m}"' in code or any(h in code for h in HELPERS.get(m, ()))]
        assert modules, f"cell dùng cờ {sorted(used)} nhưng không gọi script nào"
        allowed = set().union(*(ALL_FLAGS[m] for m in modules))
        assert used <= allowed, f"{name}: cờ không tồn tại trong {modules}: {sorted(used - allowed)}"


def test_appendix_a_matches_parsers():
    spec = appendix_a()
    assert set(spec) == set(SCRIPTS)
    for module, (flags, count) in spec.items():
        actions = parser_actions(module)
        assert len(actions) == count, f"{module}: {len(actions)} tham số, Phụ lục A ghi {count}"
        assert {s for a in actions for s in a} == flags, module


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_all_cli_args_exposed_in_cell1(name):
    codes = code_cells(load_nb(name))
    params = cell1_vars(codes[0])
    for module, mapping in EXPOSURE[name].items():
        for action in parser_actions(module):
            flag = action[0]
            var = mapping.get(flag)
            assert var is not None, f"{module} {flag} chưa có biến ở cell 1"
            assert var in params, f"{var} ({flag}) không có ở cell 1"
            assert any(any(f'"{opt}"' in c for opt in action) and var in c for c in codes[1:]), \
                f"{flag} không được truyền từ {var}"


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_cell1_keeps_appendix_b_lines(name):
    title = f"`{name}`"
    block = SPEC.split("### Cell tham số đầy đủ", 1)[1]
    body = block[block.index(title):].split("```python\n", 1)[1].split("```", 1)[0]
    want = [ln for ln in body.splitlines() if ln.strip()]
    have = iter(ln for ln in code_cells(load_nb(name))[0].splitlines() if ln.strip())
    assert all(any(w == h for h in have) for w in want), "cell 1 phải chứa nguyên văn (theo thứ tự) các dòng Phụ lục B"


SECRET_PATTERNS = [
    r"ghp_[A-Za-z0-9]{20,}", r"github_pat_[A-Za-z0-9_]{20,}", r"gho_[A-Za-z0-9]{20,}", r"AKIA[0-9A-Z]{16}",
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----", r"\bsk-[A-Za-z0-9]{20,}", r"xox[baprs]-[A-Za-z0-9-]{10,}",
    r"""(?i)(token|secret|password|api_key)\s*=\s*["'][A-Za-z0-9_\-]{16,}["']""",
    r"https://[^/\s\"']+:[^@\s\"']+@github\.com",
]


def scanned_files() -> list[Path]:
    files = [*NB_DIR.glob("*.ipynb"), *ROOT.glob("src/**/*.py"), *ROOT.glob("tests/*.py"), *ROOT.glob("configs/*.yaml"),
             *ROOT.glob("requirements-*.txt"), ROOT / ".gitignore", *BACKEND_FILES]
    return [f for f in files if f.name != Path(__file__).name]


def test_no_hardcoded_secrets():
    for f in scanned_files():
        text = f.read_text(encoding="utf-8")
        for pat in SECRET_PATTERNS:
            assert not re.search(pat, text), f"{f.relative_to(ROOT)} khớp mẫu secret {pat}"


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_token_only_via_colab_secrets(name):
    src = "\n".join(code_cells(load_nb(name)))
    assert 'userdata.get("GH_TOKEN")' in src and "GIT_ASKPASS" in src
    assert not re.search(r"print\([^)]*token", src, re.I)
    assert "{token}" not in src and "echo $GH_TOKEN" not in src  # không nhét token vào URL / log


def test_no_pylidc_or_sources_imports():
    pattern = re.compile(r"^\s*(import pylidc|from pylidc|import SOURCES|from SOURCES|.*sys\.path.*SOURCES)", re.M)
    for f in [*ROOT.glob("src/**/*.py"), *ROOT.glob("tests/*.py"), *NB_DIR.glob("*.ipynb"), *ROOT.glob("requirements-*.txt")]:
        assert not pattern.search(f.read_text(encoding="utf-8")), f.relative_to(ROOT)
    for req in ROOT.glob("requirements-*.txt"):
        pkgs = [ln.split("#", 1)[0].strip().lower() for ln in req.read_text(encoding="utf-8").splitlines()]
        assert not any(p.startswith(("pylidc", "sqlalchemy")) for p in pkgs if p), req.name


def test_evaluate_external_has_no_threshold():
    """X6: ngưỡng cố định theo run — không có `--threshold` ở parser, Phụ lục A, hay lệnh notebook 11."""
    assert "--threshold" not in ALL_FLAGS["src.evaluate_external"]
    assert "--threshold" not in appendix_a()["src.evaluate_external"][0]
    for code in code_cells(load_nb("11_colab_evaluate.ipynb"))[1:]:
        if '"src.evaluate_external"' in code:
            assert '"--threshold"' not in code and "THRESHOLD" not in code


def test_export_bundle_torch_is_lazy():
    """`src.export_bundle` import được không cần torch (torch chỉ import trong `export_bundle()`)."""
    tree = ast.parse((ROOT / SCRIPTS["src.export_bundle"]).read_text(encoding="utf-8"))
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = {a.name for n in top for a in n.names} | {n.module for n in top if isinstance(n, ast.ImportFrom)}
    assert not any(str(x).startswith(("torch", "onnx", "src.models")) for x in names)


@pytest.mark.parametrize("module", ["src.detect.export_det_bundle", "src.detect.eval_det", "src.detect.train_det",
                                    "src.detect.preprocess_3d", "src.rgsn.train_25d", "src.rgsn.eval_25d",
                                    "src.rgsn.export_bundle_v2"])
def test_detect_scripts_torch_is_lazy(module):
    """Script Phase 15 và 20 không import torch / onnx ở cấp module (contract test & phần NumPy chạy được không cần torch)."""
    tree = ast.parse((ROOT / SCRIPTS[module]).read_text(encoding="utf-8"))
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = {a.name for n in top for a in n.names} | {n.module for n in top if isinstance(n, ast.ImportFrom)}
    assert not any(str(x).startswith(("torch", "onnx", "src.models", "src.detect.model")) for x in names)


@pytest.mark.parametrize("mod", ["det_queue", "dataset_3d", "det_config", "coords_3d", "froc"])
def test_detect_helper_modules_torch_is_lazy(mod):
    """Module phụ trợ Phase 15/19 (kể cả hàng đợi notebook 14) không import torch / onnx ở cấp module."""
    tree = ast.parse((ROOT / "src" / "detect" / f"{mod}.py").read_text(encoding="utf-8"))
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = {a.name for n in top for a in n.names} | {n.module for n in top if isinstance(n, ast.ImportFrom)}
    assert not any(str(x).startswith(("torch", "onnx", "src.models", "src.detect.model")) for x in names)


def test_preprocess_3d_independent_datasets_contract():
    """SPECS v3.12 (Z3, 2026-12-16): `preprocess_3d` có đúng 8 cờ, cờ thứ 8 là `--qc-dir` (bỏ `--reuse-dir`), nhận
    `--dataset luna16|lidc|nsclc`; 3 thư mục độc lập (không `../luna16/`, không `npz_rel_path` / `reused_from`)."""
    actions = parser_actions("src.detect.preprocess_3d")
    assert len(actions) == 8 and actions[-1] == ["--qc-dir"]
    assert "--reuse-dir" not in ALL_FLAGS["src.detect.preprocess_3d"]
    assert appendix_a()["src.detect.preprocess_3d"] == (ALL_FLAGS["src.detect.preprocess_3d"], 8)
    src = (ROOT / SCRIPTS["src.detect.preprocess_3d"]).read_text(encoding="utf-8")
    assert 'DATASETS = ("luna16", "lidc", "nsclc")' in src
    detect_src = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "src" / "detect").glob("*.py"))
    cfg = (ROOT / "configs" / "detect" / "preprocess_3d.yaml").read_text(encoding="utf-8")
    for legacy in ("reuse_dir", "reuse_luna16_dir", "reused_from", "npz_rel_path", "npz_path_map(", "resolve_npz(",
                   "../luna16/", '["vol_u8"]', "vol_u8=", "uint8_to_unit(", "window_to_uint8("):
        assert legacy not in detect_src and legacy not in cfg, legacy


def test_notebook_02_preprocess_detect_contract():
    """Notebook 02 (CPU High-RAM): chạy `DATASETS_QUEUE` hoặc `DATASET`, `--out-dir`/`--splits` theo từng bộ, giải nén
    tùy chọn `RAW_ARCHIVE_ZIP` về `/content/raw_tmp`, chép metadata nhẹ từ Drive, `RUN_TESTS`, `verify_manifest`, cell
    cuối `_AUTO_DISCONNECT`."""
    nb = load_nb("02_colab_preprocess_detect.ipynb")
    assert nb["metadata"].get("colab", {}).get("machine_shape") == "hm"
    codes = code_cells(nb)
    code = "\n".join(codes[1:])
    assert "DATASETS_QUEUE" in code and 'f"{SPLITS_ROOT}/detect_{ds}.json"' in code and "Path(OUT_ROOT) / ds" in code
    assert all(v in code for v in ("RAW_LUNA16_DIR", "RAW_LIDC_DIR", "RAW_NSCLC_DIR", "RAW_ARCHIVE_ZIP", "/content/raw_tmp"))
    assert "rmtree(tmp" in code                                    # dọn bản giải nén cục bộ
    assert all(m in code for m in ('"data/index"', '"data/splits"', "nsclc_selected.csv"))
    assert "tests/test_detect_coords_preprocess.py" in code and "RUN_TESTS" in code
    assert "verify_manifest(" in code and "VERIFY_MANIFEST" in code and "preprocess_3d_summary.json" in code
    assert "_AUTO_DISCONNECT = False" in codes[-1] and "flush_and_unmount" in codes[-1] and "unassign" in codes[-1]


def test_notebook_14_independent_detect_data():
    """Notebook 14 chỉ chép `DATASET` + `EVAL_DATASETS` (không chép kèm `luna16` khi lidc), kiểm `preproc_version = 2`,
    lidc ≠ config → `--set dataset=lidc`."""
    nb = load_nb("14_colab_train_detect.ipynb")
    cell1 = code_cells(nb)[0]
    code = "\n".join(code_cells(nb)[1:])
    assert re.search(r'^DATASET = "luna16"', cell1, re.M)
    assert 'f"{LOCAL_DATA_ROOT}/{DATASET}"' in cell1 and "detect_{DATASET}.json" in cell1
    assert 'needed.add("luna16")' not in code and "reused_from" not in code and "npz_rel_path" not in code
    assert "needed = {DATASET} | set(EVAL_DATASETS)" in code and "preproc_version" in code
    assert '"dataset={DATASET}"' in code


def test_notebook_21_demo_server_contract():
    """Phase 21.2: bí mật chỉ từ Colab Secrets và không bị in ra; luôn bật đăng nhập; đường hầm chỉ mở sau khi đã kiểm."""
    codes = code_cells(load_nb("21_colab_demo_server.ipynb"))
    code = "\n".join(codes[1:])
    for name in ("ADMIN_PASSWORD", "NGROK_AUTHTOKEN"):
        assert f'secret("{name}")' in code
        assert not re.search(rf"^{name}\s*=", codes[0], re.M)
    assert not re.search(r"print\([^)]*(\bpw\b|token|secret\()", code)
    assert 'AUTH_ENABLED="true"' in code and "torch" not in re.sub(r"#.*", "", code)
    start = next(c for c in codes if "--factory" in c)
    assert start.index('["auth_enabled"]') < min(start.index("ngrok.connect"), start.index('"tunnel", "--no-autoupdate"'))
    assert '"--host", "127.0.0.1"' in start
    assert '["cuda", "cuda"]' in code and "bundle_digest(dst)" in code
    # luôn in được lệnh cho laptop dù có tài khoản ngrok hay không; mọi sự kiện mà cell theo dõi đọc đều do backend ghi
    assert 'secret("NGROK_DOMAIN")' in start and "start_lan.bat {PUBLIC_URL}" in start and "compose.colab.yaml" in start
    api = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "app" / "backend" / "caafseg_api").rglob("*.py"))
    watch = next(c for c in codes if "def describe" in c)
    for event in re.findall(r'^        "(\w+)": lambda', watch, re.M) + re.findall(r'kind == "(\w+)"', watch):
        assert f'"event": "{event}"' in api, event


def test_notebook_22_gpu_worker_contract():
    """Option 3 (§21.6): Colab không giữ tài khoản hay ca; khóa chỉ từ Colab Secrets, không bị in; đường hầm mở sau khi đã kiểm 401."""
    codes = code_cells(load_nb("22_colab_gpu_worker.ipynb"))
    code = "\n".join(codes[1:])
    for name in ("COLAB_KEY", "NGROK_AUTHTOKEN"):
        assert f'secret("{name}")' in code
        assert not re.search(rf"^{name}\s*=", codes[0], re.M)
    assert not re.search(r"print\([^)]*(\bkey\b|token|secret\(|ENV)", code)
    for absent in ("AUTH_ENABLED", "auth.db", "ADMIN_PASSWORD", "create_app\"", "torch"):
        assert absent not in re.sub(r"#.*", "", code), absent
    start = next(c for c in codes if "--factory" in c)
    assert "caafseg_api.worker:create_worker_app" in start and '"--host", "127.0.0.1"' in start and "compose.gpu.yaml" in start
    assert start.index('status("/worker/v1/info") == 401') < min(start.index("ngrok.connect"), start.index('"tunnel", "--no-autoupdate"'))
    assert '["cuda", "cuda"]' in code and "bundle_digest(dst)" in code
    api = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "app" / "backend" / "caafseg_api").rglob("*.py"))
    watch = next(c for c in codes if "def describe" in c)
    for event in re.findall(r'^        "(\w+)": lambda', watch, re.M):
        assert f'"event": "{event}"' in api, event


def test_backend_has_no_torch_imports():
    """SPECS §12.1: app/backend không import torch / src.models / src.losses (kiểm cả ở pytest gốc)."""
    pat = re.compile(r"^\s*(import\s+torch|from\s+torch|import\s+src\.(models|losses)|from\s+src\.(models|losses)"
                     r"|from\s+src\s+import\s+(models|losses))", re.M)
    files = [p for p in BACKEND_FILES if p.suffix == ".py"]
    assert files, "không thấy app/backend/caafseg"
    assert [str(p.relative_to(ROOT)) for p in files if pat.search(p.read_text(encoding="utf-8"))] == []
    import tomllib

    proj = tomllib.loads((BACKEND / "pyproject.toml").read_text(encoding="utf-8"))
    deps = [*proj["project"]["dependencies"], *sum(proj["project"].get("optional-dependencies", {}).values(), []),
            *sum(proj.get("dependency-groups", {}).values(), [])]
    assert not [d for d in deps if re.match(r"(torch|torchvision)\b", d, re.I)]
    lock = (BACKEND / "uv.lock").read_text(encoding="utf-8")
    assert not re.search(r'^name = "torch', lock, re.M), "uv.lock của backend kéo torch vào"


# ---------------------------------------------------------------------------
# Notebook 14 — hàng đợi DET_RUN_QUEUE (Phase 19, SPECS §19.1, Phụ lục B 6)
# ---------------------------------------------------------------------------
NB14 = "14_colab_train_detect.ipynb"


def _queue_samples(cell1: str) -> list[list[dict]]:
    """Các khối mẫu `# DET_RUN_QUEUE = [ ... # ]` trong cell 1 → list job (bỏ comment rồi `ast.literal_eval`)."""
    blocks, cur = [], None
    for ln in cell1.splitlines():
        if ln.startswith("# DET_RUN_QUEUE = ["):
            cur = ["["]
        elif cur is not None:
            body = ln[2:] if ln.startswith("# ") else ln.lstrip("#")
            cur.append(body.split("#", 1)[0] if body.strip() != "]" else "]")
            if body.strip() == "]":
                blocks.append(ast.literal_eval("\n".join(cur)))
                cur = None
    return blocks


def _cell_with(nb: dict, needle: str) -> str:
    hits = [c for c in code_cells(nb) if needle in c]
    assert len(hits) == 1, f"cần đúng 1 cell chứa {needle!r}, có {len(hits)}"
    return hits[0]


def test_notebook_14_det_run_queue_contract():
    from src.detect.det_queue import JOB_KEYS, job_settings

    nb = load_nb(NB14)
    codes = code_cells(nb)
    cell1, rest = codes[0], "\n".join(codes[1:])
    assert re.search(r"^DET_RUN_QUEUE = None\b", cell1, re.M) and "DET_RUN_QUEUE" in cell1_vars(cell1)
    samples = _queue_samples(cell1)
    assert len(samples) == 3, "cần 3 khối mẫu: LUNA16 D1 → D2 → D3, LIDC D2 / D3 và LUNA16 D4 (Phase 19B)"
    luna, lidc, official = samples
    assert [Path(j["config"]).stem for j in official] == ["scpm_official"] and official[0]["dataset"] == "luna16"
    assert [Path(j["config"]).stem for j in luna] == ["scpm_se_coord_refocal", "scpm_full_sioupp", "scpm_full_aug3d_cos"]
    assert [Path(j["config"]).stem for j in lidc] == ["scpm_full_sioupp", "scpm_full_aug3d_cos"]
    assert {j["dataset"] for j in luna} == {"luna16"} and {j["dataset"] for j in lidc} == {"lidc"}
    for j in luna + lidc + official:
        assert (ROOT / j["config"]).is_file() and j["version"] == "2.0.0" and set(j) <= set(JOB_KEYS)
        assert job_settings(j, {"export": True})["eval_datasets"] == [j["dataset"], "nsclc"]
    # chép dữ liệu: giữ mẫu cũ rồi mới cộng tập của hàng đợi
    i0, i1 = rest.index("needed = {DATASET} | set(EVAL_DATASETS)"), rest.index("needed |=")
    assert i0 < i1 and '"dataset={DATASET}"' in rest
    # DET_RUN_QUEUE = None → luồng 1 cấu hình giữ nguyên (chỉ thêm điều kiện `not QUEUE_ACTIVE`)
    assert 'QUEUE_ACTIVE = bool(DET_RUN_QUEUE) and MODE == "train"' in rest
    assert 'if MODE in ("smoke", "overfit", "train") and not QUEUE_ACTIVE:' in rest
    assert 'if MODE in ("train", "eval_only") and not QUEUE_ACTIVE:' in rest
    assert 'if EXPORT and MODE in ("train", "eval_only") and not QUEUE_ACTIVE:' in rest
    q = _cell_with(nb, "queue_train_args(")
    for mod in ("src.detect.train_det", "src.detect.eval_det", "src.detect.export_det_bundle"):
        assert f'"{mod}"' in q
    assert 'state = train_state(run_dir, target, saved=done)' in q and "saved_epoch(run_dir)" in q
    assert '*(["--resume"] if state == "resume" else [])' in q and q.count('"--resume"') == 1
    assert "[skip train] đã đủ {done}/{target} epoch" in q and "eval_is_fresh(" in q and "bundle_is_fresh(" in q
    assert 'job["version"]' in q and "if QUEUE_ACTIVE:" in q
    s = _cell_with(nb, "runs_summary(")
    assert "format_summary(" in s and "MODEL_OUT_DIR" in s
    # thứ tự: hàng đợi → bảng tổng hợp → cell cuối _AUTO_DISCONNECT
    assert codes.index(q) < codes.index(s) == len(codes) - 2 and "_AUTO_DISCONNECT = False" in codes[-1]


def test_notebook_14_clean_l4_metadata():
    nb = load_nb(NB14)
    assert nb["metadata"]["accelerator"] == "GPU" and nb["metadata"]["colab"]["gpuType"] == "L4"
    assert "widgets" not in nb["metadata"]
    for c in nb["cells"]:
        assert "widgets" not in c.get("metadata", {})
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None


def _write_log(run_dir: Path, n: int) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = ["epoch,lr,train_loss,val_cpm"] + [f"{e},0.01,{1.0 / e:.4f}," for e in range(1, n + 1)]
    (run_dir / "train_log.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (run_dir / "last.pt").write_bytes(b"not-a-real-checkpoint")       # torch.load lỗi → dự phòng train_log.csv


def test_det_queue_train_state_fresh_resume_skip(tmp_path, monkeypatch):
    from src.detect import det_queue as Q

    run = tmp_path / "luna16" / "scpm_full_sioupp_s42"
    assert Q.saved_epoch(run) is None and Q.train_state(run, 160) == "fresh"
    _write_log(run, 50)
    assert Q.saved_epoch(run) == 50 and Q.train_state(run, 160) == "resume"
    _write_log(run, 160)
    assert Q.train_state(run, 160) == "skip_done" and Q.train_state(run, 200) == "resume"
    with open(run / "train_log.csv", "a", encoding="utf-8") as fh:      # dòng hỏng / NaN cuối file bị bỏ qua
        fh.write("161,0.01,nan,\nxx,yy,zz,\n")
    assert Q.last_log_epoch(run / "train_log.csv") == 160
    monkeypatch.setattr(Q, "checkpoint_epoch", lambda p: 158)          # last.pt đọc được thì ưu tiên last.pt
    assert Q.saved_epoch(run) == 158 and Q.train_state(run, 160) == "resume"
    (run / "last.pt").unlink()
    assert Q.train_state(run, 160) == "fresh"                          # có log nhưng chưa có last.pt → chạy mới
    assert Q.train_state(run, 10, saved=10, has_last=True) == "skip_done"
    assert Q.STATES == ("fresh", "resume", "skip_done")


def test_det_queue_job_settings_and_train_args():
    from src.detect import det_queue as Q

    defaults = {"dataset": "luna16", "version": "1.0.0", "epochs": None, "extra_set": ["train.val_every=4"],
                "export": True, "eval_ckpt": "best", "amp": None, "seed": None}
    job = Q.job_settings({"config": "configs/detect/scpm_full_sioupp.yaml", "dataset": "lidc", "version": "2.0.0"},
                         defaults)
    assert job["eval_datasets"] == ["lidc", "nsclc"] and job["version"] == "2.0.0" and job["export"] is True
    assert job["export_ckpt"] == "best" and job["extra_set"] == ["train.val_every=4"]
    a = Q.train_args(job, "/c/lidc", "/s/detect_lidc.json", "/o")
    assert a[:8] == ["--config", "configs/detect/scpm_full_sioupp.yaml", "--data-dir", "/c/lidc", "--splits",
                     "/s/detect_lidc.json", "--out-dir", "/o"]
    assert a[8:10] == ["--set", "dataset=lidc"] and "--resume" not in a and "--epochs" not in a
    j2 = Q.job_settings({"config": "x.yaml", "epochs": 2, "amp": False, "eval_datasets": ["luna16"]}, defaults)
    a2 = Q.train_args(j2, "d", "s", "o")
    assert ["--epochs", "2"] == a2[a2.index("--epochs"):a2.index("--epochs") + 2] and a2[-1] == "--no-amp"
    assert "dataset=luna16" not in " ".join(a2) and j2["eval_datasets"] == ["luna16"]
    with pytest.raises(KeyError):
        Q.job_settings({"config": "x.yaml", "epoch": 3}, defaults)          # khóa gõ sai bị chặn
    with pytest.raises(KeyError):
        Q.job_settings({"dataset": "luna16"}, defaults)


def _touch(path: Path, mtime: float, text: str = "{}") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    os.utime(path, (mtime, mtime))


def test_det_queue_freshness_and_summary(tmp_path):
    from src.detect import det_queue as Q

    out, models = tmp_path / "exp", tmp_path / "models"
    run = out / "luna16" / "scpm_full_aug3d_cos_s42"
    _write_log(run, 160)
    (run / "overrides.json").write_text(json.dumps({"config": "configs/detect/scpm_full_aug3d_cos.yaml"}), "utf-8")
    (run / "env.json").write_text(json.dumps({"n_params": 5_120_000}), "utf-8")
    _touch(run / "best.pt", 1000.0, "x")
    assert not Q.eval_is_fresh(run, "luna16") and not Q.bundle_is_fresh(models, run, "2.0.0")
    m = {"cpm": 0.9, "cpm_ci95": {"low": 0.85, "high": 0.94}, "recall@1": 0.5, "recall@5": 0.88,
         "center_error_mm": {"mean": 0.61}}
    _touch(run / "eval_det_luna16_val_best" / "results.json", 2000.0, json.dumps({"metrics": m}))
    assert not Q.eval_is_fresh(run, "luna16")                           # còn thiếu split test
    _touch(run / "eval_det_luna16_test_best" / "results.json", 2000.0, json.dumps({"metrics": m}))
    assert Q.eval_is_fresh(run, "luna16") and not Q.eval_is_fresh(run, "nsclc")
    _touch(run / "eval_det_nsclc_test_best" / "results.json", 500.0, json.dumps({"metrics": {**m, "cpm": 0.8}}))
    assert not Q.eval_is_fresh(run, "nsclc")                            # cũ hơn best.pt → chấm lại
    _touch(models / "caafdet-luna16-scpm_full_aug3d_cos" / "2.0.0" / "SHA256SUMS", 3000.0, "x")
    assert Q.bundle_is_fresh(models, run, "2.0.0") and not Q.bundle_is_fresh(models, run, "2.0.1")
    (out / "luna16" / "scpm_baseline_s42__overfit").mkdir()
    rows = Q.runs_summary(out, models)
    assert len(rows) == 1
    r = rows[0]
    assert (r["D"], r["epochs"], r["test_cpm"], r["nsclc_cpm"], r["bundle"]) == ("D3", 160, 0.9, 0.8, "2.0.0")
    assert r["n_params_M"] == pytest.approx(5.12) and r["test_cpm_ci95"] == [0.85, 0.94]
    md = Q.format_summary(rows)
    assert "| luna16 | D3 |" in md and "90.0 [85.0, 94.0]" in md and "0.61" in md


def test_notebook_14_queue_cell_runs_fresh_resume_skip(tmp_path):
    """Chạy thật cell hàng đợi với `run` giả: job fresh (không --resume), job resume (--resume), job đủ epoch (bỏ train,
    chỉ chấm tập còn thiếu, bỏ export đã có)."""
    from src.detect.train_det import build_parser as _train_parser, resolve_config

    nb = load_nb(NB14)
    codes = code_cells(nb)
    g: dict = {"Path": Path, "json": json}
    exec(codes[0], g)                                                   # biến mặc định của cell 1
    calls: list[list[str]] = []
    g.update(run=lambda a: calls.append([str(x) for x in a]), resolve_config=resolve_config, _train_parser=_train_parser,
             LOCAL_DATA_ROOT=str(tmp_path / "local"), DRIVE_ROOT=str(tmp_path / "drive"), OUT_DIR=str(tmp_path / "exp"),
             MODEL_OUT_DIR=str(tmp_path / "models"), MODE="train")
    for ds in ("luna16", "lidc", "nsclc"):
        (tmp_path / "local" / ds).mkdir(parents=True)
        _touch(tmp_path / "drive" / "data" / "splits" / f"detect_{ds}.json", 1.0)
    g["DET_RUN_QUEUE"] = [
        {"config": "configs/detect/scpm_se_coord_refocal.yaml", "dataset": "luna16", "version": "2.0.0"},
        {"config": "configs/detect/scpm_full_sioupp.yaml", "dataset": "luna16", "version": "2.0.0"},
        {"config": "configs/detect/scpm_full_aug3d_cos.yaml", "dataset": "lidc", "version": "2.0.0"},
    ]
    g["QUEUE_ACTIVE"] = True
    exp = tmp_path / "exp"
    _write_log(exp / "luna16" / "scpm_full_sioupp_s42", 50)
    done = exp / "lidc" / "scpm_full_aug3d_cos_s42"
    _write_log(done, 160)
    _touch(done / "best.pt", 1000.0, "x")
    for sp in ("val", "test"):
        _touch(done / f"eval_det_lidc_{sp}_best" / "results.json", 2000.0)
    _touch(tmp_path / "models" / "caafdet-lidc-scpm_full_aug3d_cos" / "2.0.0" / "SHA256SUMS", 2000.0, "x")
    q = _cell_with(nb, "queue_train_args(")
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        exec(q, g)
    finally:
        os.chdir(cwd)
    mods = [(c[1], c) for c in calls]
    train = [c for m, c in mods if m == "src.detect.train_det"]
    evals = [c for m, c in mods if m == "src.detect.eval_det"]
    exports = [c for m, c in mods if m == "src.detect.export_det_bundle"]
    assert len(train) == 2 and "--resume" not in train[0] and train[1][-1] == "--resume"
    assert "scpm_se_coord_refocal.yaml" in " ".join(train[0]) and "scpm_full_sioupp.yaml" in " ".join(train[1])
    ev = [(Path(c[c.index("--run-dir") + 1]).name, c[c.index("--dataset") + 1]) for c in evals]
    assert ev == [("scpm_se_coord_refocal_s42", "luna16"), ("scpm_se_coord_refocal_s42", "nsclc"),
                  ("scpm_full_sioupp_s42", "luna16"), ("scpm_full_sioupp_s42", "nsclc"),
                  ("scpm_full_aug3d_cos_s42", "nsclc")]                   # lidc val/test đã mới hơn best.pt → bỏ qua
    assert [Path(c[c.index("--run-dir") + 1]).name for c in exports] == ["scpm_se_coord_refocal_s42",
                                                                       "scpm_full_sioupp_s42"]
    assert all(c[c.index("--version") + 1] == "2.0.0" for c in exports)
    assert [p.name for p in g["QUEUE_RUNS"]] == ["scpm_se_coord_refocal_s42", "scpm_full_sioupp_s42",
                                                 "scpm_full_aug3d_cos_s42"]
    calls.clear()
    g["QUEUE_ACTIVE"] = False                                           # DET_RUN_QUEUE = None → cell không làm gì
    exec(q, g)
    assert calls == []
