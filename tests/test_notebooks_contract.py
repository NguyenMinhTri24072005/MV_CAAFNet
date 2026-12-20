"""Hợp đồng Notebook ↔ CLI ↔ SPECS Phụ lục A/B (không cần torch).

- 10 notebook là JSON / nbformat hợp lệ, cell đầu tiên là code cell tham số, không còn chuỗi cũ.
- Mọi cờ `--...` notebook lắp vào lệnh `python -m src.<script>` đều có thật trong `build_parser()`.
- Mỗi script ở Phụ lục A có đúng số lượng & tên tham số; 100% tham số được lộ ra ở cell 1 và truyền vào lệnh.
- Không có token / secret hardcode trong notebook hay mã nguồn.
Cờ CLI được đọc tĩnh từ mã nguồn `build_parser()` (AST) nên không phải import `src.train` (cần torch).
"""
from __future__ import annotations

import argparse
import ast
import json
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
             "14_colab_train_detect.ipynb", "15_colab_e2e_eval.ipynb", "20_user_inference.ipynb"]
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
    "20_user_inference.ipynb": {"caafseg.eval.click_eval": {
        "--raw-dir": "RAW_DIR", "--selected": "SELECTED", "--model-store": "MODEL_STORE", "--model": "MODEL",
        "--jitter-px": "JITTER_PX", "--repeats": "REPEATS", "--seed": "SEED", "--n-boot": "N_BOOT", "--out-dir": "OUT_DIR"}},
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
                                    "src.detect.preprocess_3d"])
def test_detect_scripts_torch_is_lazy(module):
    """Script Phase 15 không import torch / onnx ở cấp module (contract test & phần NumPy chạy được không cần torch)."""
    tree = ast.parse((ROOT / SCRIPTS[module]).read_text(encoding="utf-8"))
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
