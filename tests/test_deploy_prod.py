"""Chặng B — kiểm tĩnh cấu hình triển khai (SPECS §13.2–13.5 phần B, PLAN 13.4–13.5), không cần Docker.

Bổ sung cho bước compose.prod trong ci.yml (chạy thật trên runner): bắt sớm ở Local các lỗi cấu hình hay gặp — tag trôi,
filesystem ghi được, phiên rơi vào tmpfs, thiếu header bảo mật, release đẩy image chưa quét.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "app" / "deploy"
WF = ROOT / ".github" / "workflows"


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def prod() -> dict:
    return _load(DEPLOY / "compose.prod.yaml")


def test_prod_images_pinned_tag_from_ghcr(prod):
    svc = prod["services"]
    assert set(svc) == {"backend", "frontend", "proxy"}
    for name in ("backend", "frontend"):
        img = svc[name]["image"]
        assert img.startswith("ghcr.io/") and f"/mv-caafnet-{name}:" in img
        assert "${APP_TAG:?" in img, "APP_TAG phải bắt buộc (không tag mặc định)"
        assert "build" not in svc[name]
    text = (DEPLOY / "compose.prod.yaml").read_text(encoding="utf-8")
    assert not re.search(r"image:.*:latest\b", text)


def test_prod_hardening_limits_and_log_rotation(prod):
    for name, c in prod["services"].items():
        assert c["read_only"] is True, name
        assert c["restart"] == "unless-stopped", name
        assert "no-new-privileges:true" in c["security_opt"], name
        assert c["cap_drop"] == ["ALL"], name
        assert set(c.get("cap_add", [])) <= {"NET_BIND_SERVICE"}, name
        assert c["mem_limit"] and c["cpus"] and c["pids_limit"], name
        assert c["memswap_limit"] == c["mem_limit"], name
        log = c["logging"]
        assert log["driver"] == "json-file" and log["options"]["max-size"] and log["options"]["max-file"], name
    assert prod["services"]["backend"]["mem_limit"].endswith(":-3g}")       # SLO §13.6: backend ≤ 3 GB
    assert prod["services"]["proxy"]["user"] == "65534:65534"


def test_prod_large_data_on_disk_not_tmpfs(prod):
    be = prod["services"]["backend"]
    vols = {v["target"]: v for v in be["volumes"]}
    for target in ("/sessions", "/spool"):
        assert vols[target]["type"] == "volume", target                     # volume đĩa của Docker, không tmpfs (Y13)
    assert vols["/models"]["read_only"] and vols["/config"]["read_only"]
    assert be["environment"]["TMPDIR"] == "/spool"                          # tệp tạm multipart ra đĩa
    for name, c in prod["services"].items():
        for entry in c.get("tmpfs", []):
            path = entry.split(":", 1)[0]
            assert path not in ("/sessions", "/spool", "/models"), (name, path)
            size = re.search(r"size=(\d+)m", entry)
            assert size and int(size.group(1)) <= 128, (name, entry)         # tmpfs chỉ cho vùng ghi nhỏ
    assert set(prod["volumes"]) == {"sessions", "upload-spool"}
    dockerfile = (DEPLOY / "Dockerfile.backend").read_text(encoding="utf-8")
    assert "/spool" in dockerfile and "chown caafseg:caafseg /sessions /spool" in dockerfile


@pytest.mark.parametrize("name", ["compose.yaml", "compose.prod.yaml"])
def test_registries_are_mounted_as_a_folder_so_git_pull_reaches_the_container(name):
    """Gắn từng tệp thì container giữ inode cũ sau `git pull`; phải gắn thư mục chứa cả hai registry để hai lệnh nạp lại thấy bản mới."""
    be = _load(DEPLOY / name)["services"]["backend"]
    vols = {v["target"]: v for v in be["volumes"]}
    assert not [t for t in vols if t.endswith((".yaml", ".yml"))]
    cfg = vols["/config"]
    assert cfg["type"] == "bind" and cfg["read_only"] is True and cfg["source"] == "${REGISTRY_DIR_HOST:-../models}"
    folder = (DEPLOY / "../models").resolve()
    for key, f in (("REGISTRY_PATH", "registry.yaml"), ("DETECT_REGISTRY_PATH", "registry_detect.yaml")):
        assert be["environment"][key] == f"/config/{f}" and (folder / f).is_file()


def test_old_registry_variable_is_gone_everywhere():
    """`REGISTRY_FILE_HOST` không còn tác dụng: chỉ được nhắc ở phần hướng dẫn nâng cấp."""
    assert "REGISTRY_DIR_HOST=../models" in (DEPLOY / ".env.example").read_text(encoding="utf-8")
    assert "REGISTRY_DIR_HOST: ./.e2e/models" in (WF / "ci.yml").read_text(encoding="utf-8")
    for p in (DEPLOY / "compose.yaml", DEPLOY / "compose.prod.yaml", DEPLOY / "compose.colab.yaml", DEPLOY / "compose.gpu.yaml", WF / "ci.yml", WF / "release.yml"):
        assert "REGISTRY_FILE_HOST" not in p.read_text(encoding="utf-8"), p.name


def test_backend_image_has_only_numpy_part_of_rgsn():
    """Image backend chép đúng 2 tệp thuần NumPy của `src/rgsn` (SPECS §20.3), khớp danh sách cho phép của dockerignore."""
    dockerfile = (DEPLOY / "Dockerfile.backend").read_text(encoding="utf-8")
    ignore = (DEPLOY / "Dockerfile.backend.dockerignore").read_text(encoding="utf-8").splitlines()
    assert "COPY src/rgsn/__init__.py src/rgsn/sampling_25d.py /srv/repo/src/rgsn/" in dockerfile
    assert [ln for ln in ignore if ln.startswith("!src/rgsn")] == ["!src/rgsn/__init__.py", "!src/rgsn/sampling_25d.py"]


def test_frontend_image_ships_the_card_of_every_registered_model():
    """Context build của image giao diện phải lấy đủ model card, nếu không liên kết của mô hình đó biến mất khi chạy Docker."""
    lines = (DEPLOY / "Dockerfile.frontend.dockerignore").read_text(encoding="utf-8").splitlines()
    allowed = {f.name for ln in lines if ln.startswith("!app/models/") for f in ROOT.glob(ln[1:])}
    titles = [(ROOT / "app" / "models" / n).read_text(encoding="utf-8").splitlines()[0] for n in allowed]
    for reg in ("registry.yaml", "registry_detect.yaml"):
        for e in _load(ROOT / "app" / "models" / reg)["bundles"]:
            label = f"`{e['id']}@{e['version']}`"
            assert sum(label in t for t in titles) == 1, label


def test_prod_env_example_documents_tag_and_limits():
    env = (DEPLOY / ".env.example").read_text(encoding="utf-8")
    keys = dict(re.findall(r"^([A-Z_]+)=(.*)$", env, flags=re.M))
    assert keys["APP_TAG"] == ""                                            # bắt buộc đặt ở máy đích
    for k in ("GHCR_OWNER", "BACKEND_CPUS", "BACKEND_MEM_LIMIT", "LOG_MAX_SIZE", "LOG_MAX_FILE", "CSP_CONNECT_EXTRA"):
        assert k in keys, k
    assert keys["ADMIN_TOKEN"] == ""                                        # không có bí mật trong tệp mẫu


def test_caddy_security_headers_and_csp():
    caddy = (DEPLOY / "Caddyfile").read_text(encoding="utf-8")
    block = re.search(r"\n\theader \{\n(.*?)\n\t\}", caddy, flags=re.S)
    assert block, "thiếu khối header bảo mật"
    hdr = block.group(1)
    for line in ('X-Content-Type-Options "nosniff"', 'X-Frame-Options "DENY"', 'Referrer-Policy "no-referrer"',
                 "-Server"):
        assert line in hdr, line
    csp = re.search(r'Content-Security-Policy "([^"]+)"', hdr).group(1)
    directives = dict(d.strip().split(" ", 1) for d in csp.split(";") if d.strip())
    assert directives["default-src"] == "'self'"
    assert "'unsafe-eval'" not in csp
    assert directives["frame-ancestors"] == "'none'" and directives["object-src"] == "'none'"
    assert "blob:" in directives["img-src"]                                 # ảnh lát / tải tệp từ blob
    assert directives["connect-src"].startswith("'self'")


def test_release_workflow_scans_before_push_and_attests():
    wf = _load(WF / "release.yml")
    on = wf.get("on", wf.get(True))
    assert on["push"]["tags"] == ["app-v*"]
    assert wf["permissions"] == {"contents": "read"}
    steps = wf["jobs"]["image"]["steps"]
    names = [s.get("name", s.get("uses", "")) for s in steps]
    i_scan = next(i for i, n in enumerate(names) if "Trivy" in n)
    i_push = next(i for i, n in enumerate(names) if n.startswith("Push GHCR"))
    assert i_scan < i_push, "phải quét Trivy trước khi đẩy GHCR"
    push = steps[i_push]["with"]
    assert push["platforms"] == "linux/amd64" and push["push"] is True and push["provenance"] == "mode=max"
    assert "latest" not in push["tags"]
    assert any(s.get("uses", "").startswith("actions/attest-build-provenance@") for s in steps)
    perms = wf["jobs"]["image"]["permissions"]
    assert perms["packages"] == "write" and perms["id-token"] == "write" and perms["attestations"] == "write"
    assert wf["jobs"]["github-release"]["permissions"] == {"contents": "write"}
    text = (WF / "release.yml").read_text(encoding="utf-8")
    assert "trivy-action" not in text.split("\njobs:", 1)[1]                # Trivy qua image ghim, không qua action


def test_ci_has_trivy_sbom_and_prod_smoke_and_dependabot():
    text = (WF / "ci.yml").read_text(encoding="utf-8")
    assert "bash app/deploy/trivy_scan.sh" in text and "compose.prod.yaml" in text
    assert "--pull never" in text and "ReadonlyRootfs" in text
    scan = (DEPLOY / "trivy_scan.sh").read_text(encoding="utf-8")
    assert "--severity HIGH,CRITICAL" in scan and "--exit-code 1" in scan and "cyclonedx" in scan
    assert (DEPLOY / ".trivyignore").is_file()
    dep = _load(ROOT / ".github" / "dependabot.yml")
    eco = {(u["package-ecosystem"], u["directory"]) for u in dep["updates"]}
    assert {("uv", "/app/backend"), ("npm", "/app/frontend"), ("github-actions", "/")} <= eco
    assert not any(u["directory"] in ("/", "") and u["package-ecosystem"] == "pip" for u in dep["updates"])


def test_colab_override_replaces_backend_with_a_relay():
    """Option 2 trong Docker: backend thành bộ chuyển tiếp tới COLAB_URL; giao diện không phụ thuộc Colab đang bật."""
    text = (DEPLOY / "compose.colab.yaml").read_text(encoding="utf-8")
    svc = yaml.safe_load(text.replace("!reset ", ""))["services"]
    assert set(svc) == {"backend"}
    cmd = " ".join(svc["backend"]["command"])
    assert "${COLAB_URL:?" in cmd and "--change-host-header" in cmd and "ngrok-skip-browser-warning: 1" in cmd
    assert "readyz" not in " ".join(svc["backend"]["healthcheck"]["test"])


def test_gpu_override_only_adds_the_remote_model():
    """Option 3: backend, tài khoản, volume và mô hình dự phòng trên laptop giữ nguyên; thiếu link hay khóa thì báo ngay."""
    svc = yaml.safe_load((DEPLOY / "compose.gpu.yaml").read_text(encoding="utf-8"))["services"]
    assert set(svc) == {"backend", "proxy"} and set(svc["backend"]) == set(svc["proxy"]) == {"environment"}
    env = svc["backend"]["environment"]
    assert set(env) == {"REMOTE_MODEL_URL", "REMOTE_MODEL_KEY"}
    assert env["REMOTE_MODEL_URL"].startswith("${COLAB_URL:?") and env["REMOTE_MODEL_KEY"].startswith("${COLAB_KEY:?")
    settings = (ROOT / "app" / "backend" / "caafseg_api" / "settings.py").read_text(encoding="utf-8")
    assert all(f"{name.lower()}:" in settings for name in env)
    example = (DEPLOY / ".env.example").read_text(encoding="utf-8")
    assert "\nCOLAB_KEY=\n" in example and "\nCOLAB_URL=\n" in example
