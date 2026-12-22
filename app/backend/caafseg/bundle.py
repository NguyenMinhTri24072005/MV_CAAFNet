"""Nạp model bundle & registry (SPECS §11.1, OPEN_ISSUES Y10) — phía phục vụ của hợp đồng do `src/export_bundle.py` ghi.

Bundle = thư mục `<MODEL_STORE>/<id>/<version>/` gồm `bundle.yaml`, `model.onnx`, `weights.pt`, `config_resolved.yaml`,
`eval/`, `SHA256SUMS` (dòng `"<sha256>  <đường_dẫn_tương_đối>"`, sắp theo đường dẫn, không gồm chính nó).
**Mã băm của bundle** (`sha256` trong `registry.yaml`) = SHA-256 của tệp `SHA256SUMS`.

Khi nạp: kiểm lại SHA-256 từng tệp (sai / thiếu / thừa → từ chối), đối chiếu mã băm với registry nếu có, từ chối
`interface_version` / `preproc_version` không hỗ trợ. Hỗ trợ song song `interface_version` 1 (`CAAF-ResUNet` 2D) và 2
(`RGSN-CAAFNet-2.5D`, SPECS §20.4: thêm `interface.in_channels`, khối `scale_norm`, `prior`).

`registry.yaml`: `bundles: [{id, version, uri, sha256, stage}]`, `stage ∈ {candidate, staging, production, archived}`,
nhiều nhất một `production` (đúng một khi chạy dịch vụ). URI `file://<id>/<version>` (tương đối theo MODEL_STORE) hoặc
`file:///đường/dẫn/tuyệt/đối`; `https://` thuộc Phase 13B, chưa hỗ trợ ở thư viện.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from caafseg.preprocess import Preprocessing, Preprocessing25D

SUPPORTED_INTERFACE_VERSIONS = (1, 2)
STAGES = ("candidate", "staging", "production", "archived")
SUMS_NAME = "SHA256SUMS"
REQUIRED_FILES = ("bundle.yaml", "model.onnx")
ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,127}$")
SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")


class BundleError(ValueError):
    pass


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_sha256sums(bundle_dir: str | Path) -> dict[str, str]:
    path = Path(bundle_dir) / SUMS_NAME
    if not path.is_file():
        raise BundleError(f"bundle thiếu {SUMS_NAME}")
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, _, rel = line.partition("  ")
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or not rel or rel.startswith("/") or ".." in Path(rel).parts:
            raise BundleError(f"dòng {SUMS_NAME} không hợp lệ: {line[:80]!r}")
        out[rel] = digest
    return out


def verify_bundle(bundle_dir: str | Path) -> dict[str, str]:
    """`{tệp: lý_do}` cho tệp sai / thiếu / không được liệt kê (rỗng = toàn vẹn)."""
    bundle_dir = Path(bundle_dir)
    listed = read_sha256sums(bundle_dir)
    bad: dict[str, str] = {}
    for rel in REQUIRED_FILES:
        if rel not in listed:
            bad[rel] = f"không có trong {SUMS_NAME}"
    for rel, digest in listed.items():
        p = bundle_dir / rel
        if not p.is_file():
            bad[rel] = "thiếu tệp"
        elif sha256_file(p) != digest:
            bad[rel] = "SHA-256 không khớp"
    for p in sorted(bundle_dir.rglob("*")):
        rel = p.relative_to(bundle_dir).as_posix()
        if p.is_file() and rel != SUMS_NAME and rel not in listed:
            bad[rel] = f"tệp thừa, không có trong {SUMS_NAME}"
    return bad


def bundle_digest(bundle_dir: str | Path) -> str:
    return sha256_file(Path(bundle_dir) / SUMS_NAME)


@dataclass
class Bundle:
    path: Path
    meta: dict[str, Any]
    prep: Preprocessing
    threshold: float
    digest: str
    _model: Any = field(default=None, repr=False)

    @property
    def id(self) -> str:
        return str(self.meta["id"])

    @property
    def version(self) -> str:
        return str(self.meta["version"])

    @property
    def label(self) -> str:
        return f"{self.id}@{self.version}"

    @property
    def domain(self) -> dict[str, Any]:
        return dict(self.meta.get("domain") or {})

    @property
    def postprocessing(self) -> dict[str, Any]:
        return dict(self.meta.get("postprocessing") or {})

    @property
    def interface_version(self) -> int:
        return int(self.meta["interface"]["interface_version"])

    @property
    def in_channels(self) -> int:
        return self.prep.in_channels if isinstance(self.prep, Preprocessing25D) else 1

    @property
    def max_batch(self) -> int | None:
        return (self.meta.get("runtime") or {}).get("max_batch")

    @property
    def model(self):
        """`OnnxModel` (tạo lười, dùng lại giữa các lời gọi)."""
        if self._model is None:
            from caafseg.runtime import OnnxModel

            self._model = OnnxModel(self.path / "model.onnx", max_batch=self.max_batch)
        return self._model


def check_meta(meta: dict[str, Any]) -> None:
    for key in ("id", "version", "interface", "preprocessing", "postprocessing"):
        if key not in meta:
            raise BundleError(f"bundle.yaml thiếu khối {key!r}")
    if not ID_RE.match(str(meta["id"])):
        raise BundleError(f"id bundle không hợp lệ: {meta['id']!r}")
    if not SEMVER_RE.match(str(meta["version"])):
        raise BundleError(f"version phải theo semver X.Y.Z, nhận {meta['version']!r}")
    iv = int((meta["interface"] or {}).get("interface_version", -1))
    if iv not in SUPPORTED_INTERFACE_VERSIONS:
        raise BundleError(f"interface_version {iv} không được hỗ trợ (hỗ trợ {SUPPORTED_INTERFACE_VERSIONS})")
    thr = (meta["postprocessing"] or {}).get("threshold")
    if thr is None or not 0.0 < float(thr) < 1.0:
        raise BundleError(f"postprocessing.threshold không hợp lệ: {thr!r}")


def load_bundle(bundle_dir: str | Path, verify: bool = True, expected_sha256: str | None = None) -> Bundle:
    bundle_dir = Path(bundle_dir)
    if verify:
        bad = verify_bundle(bundle_dir)
        if bad:
            raise BundleError(f"bundle không toàn vẹn: {bad}")
    digest = bundle_digest(bundle_dir) if (bundle_dir / SUMS_NAME).is_file() else ""
    if expected_sha256 and digest != expected_sha256:
        raise BundleError(f"mã băm bundle {digest[:12]}… khác registry {expected_sha256[:12]}…")
    meta = yaml.safe_load((bundle_dir / "bundle.yaml").read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise BundleError("bundle.yaml không phải mapping")
    check_meta(meta)
    try:
        v2 = int(meta["interface"]["interface_version"]) == 2
        prep = Preprocessing25D.from_meta(meta) if v2 else Preprocessing.from_dict(meta["preprocessing"])
    except (KeyError, TypeError, ValueError) as exc:
        raise BundleError(str(exc)) from exc
    shape = ((meta["interface"].get("input") or {}).get("shape")) or [None, 1, prep.patch_size, prep.patch_size]
    if list(shape[-2:]) != [prep.patch_size, prep.patch_size]:
        raise BundleError(f"interface.input.shape {shape} không khớp patch_size {prep.patch_size}")
    bundle = Bundle(path=bundle_dir, meta=meta, prep=prep, threshold=float(meta["postprocessing"]["threshold"]),
                    digest=digest)
    if v2 and list(shape[1:2]) != [bundle.in_channels]:
        raise BundleError(f"interface.input.shape {shape} không khớp in_channels {bundle.in_channels}")
    return bundle


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def load_registry(path: str | Path) -> list[dict[str, Any]]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    entries = data.get("bundles") or []
    if not isinstance(entries, list):
        raise BundleError("registry.yaml: 'bundles' phải là danh sách")
    return entries


def validate_registry(entries: list[dict[str, Any]], require_production: bool = False) -> list[str]:
    """Danh sách lỗi (rỗng = hợp lệ)."""
    errs, seen = [], set()
    for i, e in enumerate(entries):
        missing = [k for k in ("id", "version", "uri", "sha256", "stage") if not e.get(k)]
        if missing:
            errs.append(f"mục {i}: thiếu {missing}")
            continue
        if e["stage"] not in STAGES:
            errs.append(f"mục {i}: stage {e['stage']!r} không thuộc {STAGES}")
        if not re.fullmatch(r"[0-9a-f]{64}", str(e["sha256"])):
            errs.append(f"mục {i}: sha256 không hợp lệ")
        if not str(e["uri"]).startswith(("file://", "https://")):
            errs.append(f"mục {i}: uri phải bắt đầu bằng file:// hoặc https://")
        key = (e["id"], str(e["version"]))
        if key in seen:
            errs.append(f"mục {i}: trùng {key}")
        seen.add(key)
    n_prod = sum(1 for e in entries if e.get("stage") == "production")
    if n_prod > 1 or (require_production and n_prod != 1):
        errs.append(f"cần đúng một bundle production, có {n_prod}")
    return errs


def uri_to_path(uri: str, model_store: str | Path) -> Path:
    if uri.startswith("file:///"):
        raw = uri[len("file://"):]
        return Path(raw[1:] if re.match(r"^/[A-Za-z]:", raw) else raw)
    if uri.startswith("file://"):
        return Path(model_store) / uri[len("file://"):]
    if uri.startswith("https://"):
        raise BundleError("URI https:// chưa được hỗ trợ trong thư viện (Phase 13B) — dùng file://")
    raise BundleError(f"URI không hỗ trợ: {uri!r}")


def default_registry_path(model_store: str | Path) -> Path | None:
    for cand in (Path(model_store) / "registry.yaml", Path(__file__).resolve().parents[2] / "models" / "registry.yaml"):
        if cand.is_file():
            return cand
    return None


def resolve_model(model_store: str | Path, spec: str | None = None,
                  registry_path: str | Path | None = None) -> tuple[Path, str | None]:
    """`spec` = None (bundle production), `"id@version"`, hoặc đường dẫn thư mục bundle → `(thư_mục, sha256_kỳ_vọng)`."""
    if spec and Path(spec).is_dir():
        return Path(spec), None
    reg = Path(registry_path) if registry_path else default_registry_path(model_store)
    entries = load_registry(reg) if reg and reg.is_file() else []
    if spec is None:
        prod = [e for e in entries if e.get("stage") == "production"]
        if len(prod) != 1:
            raise BundleError(f"registry cần đúng một bundle production (có {len(prod)}) — hoặc chỉ định --model id@version")
        e = prod[0]
        return uri_to_path(str(e["uri"]), model_store), str(e["sha256"])
    if "@" not in spec:
        raise BundleError(f"--model cần dạng id@version hoặc đường dẫn thư mục bundle, nhận {spec!r}")
    bid, ver = spec.split("@", 1)
    for e in entries:
        if e.get("id") == bid and str(e.get("version")) == ver:
            return uri_to_path(str(e["uri"]), model_store), str(e["sha256"])
    return Path(model_store) / bid / ver, None


def load_model(model_store: str | Path, spec: str | None = None, registry_path: str | Path | None = None) -> Bundle:
    path, sha = resolve_model(model_store, spec, registry_path)
    if not path.is_dir():
        raise BundleError(f"không tìm thấy thư mục bundle cho {spec or 'production'}")
    return load_bundle(path, verify=True, expected_sha256=sha)
