"""API — tài khoản, phân quyền, nhật ký truy cập (`21.3`, SPECS §21.4)."""
from __future__ import annotations

import json
import re

import pytest

from conftest import API, upload

from caafseg_api.services.auth import AuthService

PW = {"admin1": "quantri-Rat-dai-01", "bs.an": "matkhau-cua-An-02", "bs.binh": "matkhau-cua-Binh-03"}
CSRF = {"X-CAAFSEG-CSRF": "1"}


@pytest.fixture
def auth_dir(tmp_path):
    d = tmp_path / "auth"
    a = AuthService(d).open()
    a.create_user("admin1", PW["admin1"], "admin")
    a.create_user("bs.an", PW["bs.an"], "doctor")
    a.create_user("bs.binh", PW["bs.binh"], "doctor")
    a.close()
    return d


@pytest.fixture
def server(api_factory, auth_dir):
    return api_factory(auth_enabled=True, auth_dir=auth_dir, admin_token="token-van-hanh")


@pytest.fixture
def as_user(server):
    """`as_user("bs.an")` → client mới cùng máy chủ, đã đăng nhập (cookie riêng, header CSRF sẵn)."""
    from fastapi.testclient import TestClient

    def make(name: str | None, login: bool = True):
        c = TestClient(server.app, headers=CSRF)          # không chạy lại lifespan
        if name and login:
            r = c.post(f"{API}/auth/login", json={"username": name, "password": PW[name]})
            assert r.status_code == 200, r.text
        return c
    return make


def code(r) -> str:
    return r.json()["error"]["code"]


def audit(server, **kw) -> list[dict]:
    return server.app.state.auth.audit(limit=500, **kw)


# ---- đăng nhập ----------------------------------------------------------------
def test_disabled_by_default(client):
    assert client.get(f"{API}/auth/me").json() == {"auth_enabled": False, "user": None}
    assert client.get(f"{API}/info").status_code == 200
    assert client.get(f"{API}/admin/users").status_code == 403
    assert client.post(f"{API}/auth/login", json={"username": "a", "password": "b"}).status_code == 403


def test_login_cookie_and_logout(as_user):
    c = as_user("bs.an", login=False)
    assert c.get(f"{API}/auth/me").json() == {"auth_enabled": True, "user": None}
    assert c.get(f"{API}/info").status_code == 401 and code(c.get(f"{API}/info")) == "not_authenticated"
    r = c.post(f"{API}/auth/login", json={"username": " BS.An ", "password": PW["bs.an"]})
    ck = r.headers["set-cookie"].lower()
    assert "httponly" in ck and "samesite=strict" in ck and PW["bs.an"] not in r.text
    assert c.get(f"{API}/auth/me").json()["user"]["username"] == "bs.an"
    assert c.get(f"{API}/info").status_code == 200
    old = dict(c.cookies)
    assert c.post(f"{API}/auth/logout").status_code == 204
    c.cookies.update(old)                                   # cookie cũ không dùng lại được sau khi đăng xuất
    assert c.get(f"{API}/info").status_code == 401


def test_wrong_password_same_message_and_lockout(server, as_user):
    c = as_user(None)
    clock = [1_000_000.0]
    server.app.state.auth.clock = lambda: clock[0]
    a = c.post(f"{API}/auth/login", json={"username": "bs.an", "password": "sai"})
    b = c.post(f"{API}/auth/login", json={"username": "khong-co", "password": "sai"})
    assert a.status_code == b.status_code == 401 and a.json()["error"] == b.json()["error"]
    for _ in range(4):
        c.post(f"{API}/auth/login", json={"username": "bs.an", "password": "sai"})
    r = c.post(f"{API}/auth/login", json={"username": "bs.an", "password": PW["bs.an"]})
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 0
    assert c.post(f"{API}/auth/login", json={"username": "bs.binh", "password": PW["bs.binh"]}).status_code == 200
    clock[0] += 301
    assert c.post(f"{API}/auth/login", json={"username": "bs.an", "password": PW["bs.an"]}).status_code == 200


def test_session_idle_and_max_age(server, as_user):
    auth, c = server.app.state.auth, as_user("bs.an")
    import time
    t0 = time.time()
    auth.clock = lambda: t0 + 3500
    assert c.get(f"{API}/info").status_code == 200          # gia hạn
    auth.clock = lambda: t0 + 7000
    assert c.get(f"{API}/info").status_code == 200
    auth.clock = lambda: t0 + 7000 + 3601
    assert c.get(f"{API}/info").status_code == 401
    auth.clock = time.time
    c = as_user("bs.an")
    s = next(iter(auth._sessions.values()))
    s.last_seen = s.created + 13 * 3600
    auth.clock = lambda: s.last_seen + 1
    assert c.get(f"{API}/info").status_code == 401          # quá 12 giờ dù vẫn đang dùng


def test_csrf_header_required(server, as_user):
    c = as_user("bs.an")
    c.headers.pop("X-CAAFSEG-CSRF")
    r = c.post(f"{API}/auth/logout")
    assert r.status_code == 403 and code(r) == "csrf"
    assert c.get(f"{API}/info").status_code == 200


# ---- phân quyền ---------------------------------------------------------------
def _routes(app):
    """Mọi (method, path) thật của ứng dụng, kể cả đường không nằm trong openapi.json."""
    out = []

    def walk(routes):
        for r in routes:
            if getattr(r, "methods", None):
                out.extend((m, r.path) for m in r.methods if m not in ("HEAD", "OPTIONS"))
            elif getattr(r, "routes", None):
                walk(r.routes)
            elif getattr(r, "original_router", None) is not None:      # FastAPI mới giữ router con thay vì trải phẳng
                walk(r.original_router.routes)
    walk(app.routes)
    return sorted(set(out))


def test_every_api_route_needs_login(server, as_user):
    c, seen = as_user(None), 0
    for method, path in _routes(server.app):
        if not path.startswith(API) or path in (f"{API}/auth/me", f"{API}/auth/login", f"{API}/auth/logout"):
            continue
        url = path.replace("{study_id}", "0" * 32).replace("{sid}", "s001").replace("{z}", "1").replace("{username}", "x")
        r = c.request(method, url)
        assert r.status_code == 401, (method, path, r.status_code)
        seen += 1
    assert seen >= 20


def test_every_study_route_hides_other_doctors_case(server, as_user, ct_case):
    path, _, _ = ct_case
    a, b = as_user("bs.an"), as_user("bs.binh")
    st = upload(a, path)["study_id"]
    seg = a.post(f"{API}/studies/{st}/segmentations", json={"click": {"z": 20, "y": 48, "x": 48}})
    assert seg.status_code == 201
    sid = seg.json()["sid"]
    study = server.app.state.store._studies[st]
    study.last_access -= 100
    before = study.last_access
    body = {("POST", "segmentations"): {"click": {"z": 20, "y": 48, "x": 48}},
            ("POST", "manual"): {"slices": {"1": [9216]}}, ("PATCH", "{sid}"): {"base_revision": 1}}
    n = 0
    for method, p in _routes(server.app):
        if "{study_id}" not in p:
            continue
        url = p.replace("{study_id}", st).replace("{sid}", sid).replace("{z}", "1")
        kw = {"files": {"file": ("m.nii", b"x")}} if p.endswith("/import") else {"json": body.get((method, p.rsplit("/", 1)[-1]))}
        r = b.request(method, url, **(kw if method != "GET" else {}))
        assert r.status_code == 404 and code(r) == "study_not_found", (method, p, r.status_code, r.text)
        n += 1
    assert n >= 12
    assert study.last_access == before                       # người khác không gia hạn được ca
    assert a.get(f"{API}/studies/{st}/segmentations/{sid}").status_code == 200


def test_admin_has_no_access_to_cases_and_doctor_none_to_admin(server, as_user, ct_case):
    path, _, _ = ct_case
    adm, doc = as_user("admin1"), as_user("bs.an")
    st = upload(doc, path)["study_id"]
    assert code(adm.get(f"{API}/studies/{st}")) == "forbidden"
    assert adm.post(f"{API}/studies", files={"files": ("a", b"x")}).status_code == 403
    for p in ("users", "audit", "audit/export"):
        assert doc.get(f"{API}/admin/{p}").status_code == 403
        assert adm.get(f"{API}/admin/{p}").status_code == 200
    assert doc.post(f"{API}/admin/reload-registry").status_code == 403
    assert adm.post(f"{API}/admin/reload-registry").json()["swapped"] is True


def test_admin_token_still_works_for_scripts(server):
    from fastapi.testclient import TestClient

    c = TestClient(server.app)                              # script: không cookie, không header CSRF
    ok = {"Authorization": "Bearer token-van-hanh"}
    assert c.post(f"{API}/admin/reload-registry", headers=ok).status_code == 200
    assert c.post(f"{API}/admin/reload-registry", headers={"Authorization": "Bearer sai"}).status_code == 401
    assert c.get(f"{API}/admin/users", headers=ok).status_code == 401       # token không mở được quản lý tài khoản
    assert c.get("/metrics").status_code == 401 and c.get("/metrics", headers=ok).status_code == 200
    assert c.get("/healthz").status_code == 200 and c.get("/readyz").status_code == 200


# ---- quản lý tài khoản ----------------------------------------------------------
def test_manage_users(server, as_user):
    adm, doc = as_user("admin1"), as_user("bs.an")
    new = {"username": "bs.chi", "password": "matkhau-cua-Chi-04", "role": "doctor"}
    assert adm.post(f"{API}/admin/users", json=new).status_code == 201
    assert code(adm.post(f"{API}/admin/users", json=new)) == "user_exists"
    for bad, c_ in (({"username": "x y"}, "invalid_username"), ({"username": "bs.d", "password": "ngan"}, "weak_password"),
                    ({"username": "bs.d", "password": "aaaaaaaaaaaa"}, "weak_password")):
        assert code(adm.post(f"{API}/admin/users", json={**new, **bad})) == c_
    assert adm.patch(f"{API}/admin/users/bs.an", json={"active": False}).json()["active"] is False
    assert doc.get(f"{API}/info").status_code == 401         # khóa là đăng xuất ngay
    assert doc.post(f"{API}/auth/login", json={"username": "bs.an", "password": PW["bs.an"]}).status_code == 401
    adm.patch(f"{API}/admin/users/bs.an", json={"active": True, "password": "mat-khau-Moi-05"})
    assert doc.post(f"{API}/auth/login", json={"username": "bs.an", "password": "mat-khau-Moi-05"}).status_code == 200
    assert code(adm.patch(f"{API}/admin/users/admin1", json={"active": False})) == "last_admin"
    assert adm.patch(f"{API}/admin/users/khong-co", json={"active": False}).status_code == 404


def test_change_own_password_ends_other_sessions(as_user):
    a, b = as_user("bs.an"), as_user("bs.an")
    bad = a.post(f"{API}/auth/password", json={"current_password": "sai", "new_password": "mat-khau-Moi-05"})
    assert bad.status_code == 403
    ok = a.post(f"{API}/auth/password", json={"current_password": PW["bs.an"], "new_password": "mat-khau-Moi-05"})
    assert ok.status_code == 204
    assert a.get(f"{API}/info").status_code == 200 and b.get(f"{API}/info").status_code == 401


# ---- nhật ký --------------------------------------------------------------------
def test_audit_trail(server, as_user, ct_case, log_lines):
    path, _, _ = ct_case
    a, b, adm = as_user("bs.an"), as_user("bs.binh"), as_user("admin1")
    note = "ghi chu rat bi mat"
    st = upload(a, path, name="NGUYEN_VAN_A.nii.gz")["study_id"]
    for _ in range(3):
        a.get(f"{API}/studies/{st}")
        a.get(f"{API}/studies/{st}/slices/3")
    sid = a.post(f"{API}/studies/{st}/segmentations", json={"click": {"z": 20, "y": 48, "x": 48}}).json()["sid"]
    a.patch(f"{API}/studies/{st}/segmentations/{sid}", json={"base_revision": 1, "note": note})
    a.get(f"{API}/studies/{st}/segmentations/{sid}/export?format=json")
    a.get(f"{API}/studies/{st}/export-package")
    b.get(f"{API}/studies/{st}")
    b.post(f"{API}/auth/login", json={"username": "Matkhau-go-nham!", "password": "x"})
    a.delete(f"{API}/studies/{st}")
    a.post(f"{API}/auth/logout")
    rows = [(r["actor"], r["action"], r["result"]) for r in reversed(audit(server))]
    mine = [x[1] for x in rows if x[0] == "bs.an"]
    assert mine == ["login", "upload", "segment", "edit", "export", "export", "delete_study", "logout"]
    assert ("bs.binh", "open", "denied") in rows and ("(không rõ)", "login", "denied") in rows
    e = audit(server, action="segment")[0]
    assert e["study"] == st[:8] and e["request_id"] and e["ts"].endswith("Z") and e["ip"]
    csv_text = adm.get(f"{API}/admin/audit/export").content.decode("utf-8")
    everything = json.dumps(audit(server), ensure_ascii=False) + csv_text + log_lines.getvalue()
    for secret in (*PW.values(), note, "NGUYEN_VAN_A", "Matkhau-go-nham", "matkhau-go-nham", st):
        assert secret not in everything, secret
    page = adm.get(f"{API}/admin/audit?limit=2").json()["entries"]
    older = adm.get(f"{API}/admin/audit?limit=2&before_id={page[-1]['id']}").json()["entries"]
    assert len(page) == len(older) == 2 and older[0]["id"] < page[-1]["id"]


def test_requests_blocked_before_the_router_are_logged(server, as_user, ct_case):
    """Cổng chặn trước khi router chạy: mỗi lượt của tài khoản đang đăng nhập đều có một dòng `denied`, đúng việc định làm."""
    path, _, _ = ct_case
    doc, adm = as_user("bs.an"), as_user("admin1")
    st = upload(doc, path)["study_id"]
    seg = f"{API}/studies/{st}/segmentations"
    cases = [
        (adm, "GET", f"{API}/studies/{st}", "open"), (adm, "GET", f"{API}/studies/{st}/slices/3", "open"), (adm, "POST", f"{API}/studies", "upload"),
        (adm, "POST", f"{API}/studies/import-package", "upload"), (adm, "DELETE", f"{API}/studies/{st}", "delete_study"),
        (adm, "POST", f"{API}/studies/{st}/detect", "detect"), (adm, "POST", seg, "segment"), (adm, "PATCH", f"{seg}/s001", "edit"),
        (adm, "GET", f"{seg}/s001/export", "export"), (adm, "GET", f"{API}/studies/{st}/export-package", "export"),
        (doc, "GET", f"{API}/admin/users", "admin"), (doc, "GET", f"{API}/admin/audit/export", "admin"), (doc, "POST", f"{API}/admin/users", "account"),
        (doc, "PATCH", f"{API}/admin/users/admin1", "account"), (doc, "POST", f"{API}/admin/reload-registry", "reload_model"),
        (doc, "POST", f"{API}/admin/reload-detect-registry", "reload_model"),
    ]
    start = len(audit(server))
    for c, method, url, _ in cases:
        r = c.request(method, url)
        assert (r.status_code, code(r)) == (403, "forbidden"), (method, url)
    rows = list(reversed(audit(server)))[start:]
    want = [("admin1" if c is adm else "bs.an", action, "denied", 403, "forbidden") for c, _, _, action in cases]
    assert [(r["actor"], r["action"], r["result"], r["status"], r["detail"]) for r in rows] == want
    assert rows[0]["study"] == st[:8] and rows[2]["study"] is None and rows[0]["ip"] and rows[0]["request_id"]

    doc.headers.pop("X-CAAFSEG-CSRF")                        # thiếu header chống giả mạo: ghi việc bị chặn, lý do ở cột chi tiết
    for method, url, action in (("DELETE", f"{API}/studies/{st}", "delete_study"), ("POST", f"{API}/auth/logout", "csrf")):
        assert code(doc.request(method, url)) == "csrf"
        e = audit(server)[0]
        assert (e["actor"], e["action"], e["result"], e["detail"]) == ("bs.an", action, "denied", "csrf")
    assert doc.get("/metrics").status_code == 401 and audit(server)[0]["action"] == "admin"
    n = len(audit(server))
    assert as_user(None).get(f"{API}/studies/{st}").status_code == 401 and len(audit(server)) == n      # chưa đăng nhập thì không có tài khoản để ghi


def test_open_logged_again_after_pause(server, as_user, ct_case):
    path, _, _ = ct_case
    c = as_user("bs.an")
    st = upload(c, path)["study_id"]
    auth = server.app.state.auth
    import time
    t0 = time.time()
    c.get(f"{API}/studies/{st}")
    assert audit(server, action="open") == []                # vừa tải lên: đã có dòng "upload"
    auth.clock = lambda: t0 + 1900
    c.get(f"{API}/studies/{st}")
    c.get(f"{API}/studies/{st}")
    assert len(audit(server, action="open")) == 1


def test_expired_case_is_logged(server, as_user, ct_case):
    path, _, _ = ct_case
    st = upload(as_user("bs.an"), path)["study_id"]
    store = server.app.state.store
    store._studies[st].last_access -= 3601
    store.purge_expired()
    e = audit(server, action="expire")
    assert len(e) == 1 and e[0]["study"] == st[:8] and "bs.an" in e[0]["detail"]


def test_audit_append_only_and_retention(server):
    import sqlite3

    auth = server.app.state.auth
    auth.record("x", "login")
    with pytest.raises(sqlite3.DatabaseError):
        auth._q("UPDATE audit SET actor='y'")
    n = len(audit(server))
    import time
    auth.clock = lambda: time.time() + 366 * 86400
    assert auth.purge() == n and audit(server) == []


def test_audit_csv_neutralizes_formulas(server):
    server.app.state.auth.record("x", "login", detail="=1+1")
    assert "'=1+1" in server.app.state.auth.audit_csv()


# ---- khởi động, dòng lệnh, tệp ------------------------------------------------------
def test_refuses_to_start_without_admin(api_factory, tmp_path):
    with pytest.raises(RuntimeError, match="ensure-admin"):
        api_factory(auth_enabled=True, auth_dir=tmp_path / "trong")


def test_cli(tmp_path, monkeypatch, capsys):
    from caafseg_api import users

    d = tmp_path / "auth"
    monkeypatch.setenv("PW_THU", "mat-khau-dong-lenh-1")
    run = lambda *a: users.main(list(a), AuthService(d))  # noqa: E731
    assert run("ensure-admin", "--username", "chu.may", "--password-env", "PW_THU") == 0
    assert run("ensure-admin") == 0 and "Đã có" in capsys.readouterr().out
    assert run("create", "bs.an", "--password-env", "PW_THU") == 0
    assert run("create", "bs.an", "--password-env", "PW_THU") == 1
    monkeypatch.setenv("PW_THU", "mat-khau-khac-22")
    assert run("reset-password", "bs.an", "--password-env", "PW_THU") == 0
    a = AuthService(d).open()
    assert a.login("bs.an", "mat-khau-khac-22")[0].role == "doctor"
    assert len(a.audit()) == 3
    a.close()


def test_password_file_and_snapshot(auth_dir, tmp_path):
    raw = b"".join(p.read_bytes() for p in auth_dir.iterdir())
    assert not any(pw.encode() in raw for pw in PW.values())
    a = AuthService(auth_dir).open()
    a.record("x", "login")
    snap = a.snapshot(tmp_path / "drive" / "auth.db")
    a.close()
    (tmp_path / "moi").mkdir()
    (tmp_path / "moi" / "auth.db").write_bytes(snap.read_bytes())
    b = AuthService(tmp_path / "moi").open()
    assert len(b.users()) == 3 and len(b.audit()) == 1
    b.close()


def test_openapi_documents_auth_routes(client):
    paths = client.get(f"{API}/openapi.json").json()["paths"]
    assert {p for p in paths if re.search(r"/auth/|/admin/(users|audit)", p)} == {
        f"{API}/auth/me", f"{API}/auth/login", f"{API}/auth/logout", f"{API}/auth/password", f"{API}/admin/users",
        f"{API}/admin/users/{{username}}", f"{API}/admin/audit", f"{API}/admin/audit/export"}
