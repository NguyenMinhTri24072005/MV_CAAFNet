"""Cổng đăng nhập và ghi nhật ký cho mọi đường dẫn `/api/v1` (SPECS §21.4).

Đặt ở middleware thay vì từng router để **đường dẫn mới tự động được bảo vệ**: chỉ những đường trong `PUBLIC` được miễn.
Quyền sở hữu ca kiểm ở `SessionStore.get(..., owner=...)`, vì chỉ ở đó mới biết ca thuộc ai.

Chống giả mạo yêu cầu từ trang khác (CSRF): cookie `SameSite=Strict` **và** header tùy biến `X-CAAFSEG-CSRF` với mọi yêu cầu
không phải GET. Trang khác nguồn không gửi được header tùy biến nếu máy chủ không cho phép CORS. Không so `Origin` với
`Host` vì yêu cầu đi qua giao diện và đường hầm, `Host` tới backend không còn là địa chỉ người dùng mở.
"""
from __future__ import annotations

import asyncio
import json
import re
import secrets
from http.cookies import CookieError, SimpleCookie

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from caafseg_api import API_PREFIX
from caafseg_api.errors import error_body
from caafseg_api.observability import get_logger, request_id_var
from caafseg_api.services.auth import AuthService, LoginSession, User

COOKIE = "caafseg_session"
CSRF_HEADER = b"x-caafseg-csrf"
PUBLIC = {f"{API_PREFIX}/auth/login", f"{API_PREFIX}/auth/logout", f"{API_PREFIX}/auth/me"}
# script vận hành gọi bằng ADMIN_TOKEN, không có cookie: router tự kiểm token
TOKEN_PATHS = {f"{API_PREFIX}/admin/reload-registry", f"{API_PREFIX}/admin/reload-detect-registry"}
STUDY_RE = re.compile(rf"^{API_PREFIX}/studies/([0-9a-f]{{32}})(?:/|$)")
REOPEN_S = 1800.0           # không chạm ca quá 30 phút rồi xem lại = một lượt mở mới
_S = f"{API_PREFIX}/studies"
_SEG = f"{_S}/{{study_id}}/segmentations"
ACTIONS = {
    ("POST", _S): "upload", ("POST", f"{_S}/import-package"): "upload",
    ("DELETE", f"{_S}/{{study_id}}"): "delete_study", ("GET", f"{_S}/{{study_id}}/export-package"): "export",
    ("POST", f"{_S}/{{study_id}}/detect"): "detect", ("POST", _SEG): "segment", ("POST", f"{_SEG}/manual"): "edit",
    ("POST", f"{_SEG}/import"): "edit", ("PATCH", f"{_SEG}/{{sid}}"): "edit", ("DELETE", f"{_SEG}/{{sid}}"): "edit",
    ("GET", f"{_SEG}/{{sid}}/export"): "export",
    ("POST", f"{API_PREFIX}/admin/reload-registry"): "reload_model",
    ("POST", f"{API_PREFIX}/admin/reload-detect-registry"): "reload_model",
}
_BY_PATH = [(m, re.compile(re.sub(r"\{\w+\}", "[^/]+", t)), a) for (m, t), a in ACTIONS.items()]


def denied_action(method: str, path: str, code: str) -> str:
    """Việc mà một yêu cầu bị cổng chặn đang định làm. Lúc này router chưa chạy nên chưa có `scope["route"]`, phải suy từ đường dẫn."""
    path = path.rstrip("/")
    for m, rx, action in _BY_PATH:
        if m == method and rx.fullmatch(path):
            return action
    if path.startswith(f"{API_PREFIX}/admin/users") and method != "GET":
        return "account"
    if path.startswith((f"{API_PREFIX}/admin", "/metrics")):
        return "admin"
    if (path + "/").startswith(_S + "/"):
        return "open"
    return "csrf" if code == "csrf" else "admin"


def cookie_token(scope: Scope) -> str | None:
    for k, v in scope.get("headers") or []:
        if k == b"cookie":
            jar: SimpleCookie = SimpleCookie()
            try:
                jar.load(v.decode("latin-1"))
            except CookieError:
                continue
            if COOKIE in jar:
                return jar[COOKIE].value
    return None


def client_ip(scope: Scope) -> str | None:
    """IP người dùng. uvicorn đã thay `scope['client']` bằng `X-Forwarded-For` khi yêu cầu đến từ proxy tin cậy
    (`127.0.0.1`, hoặc `FORWARDED_ALLOW_IPS`). Lớp phía trước phải tự ghi header này: `scripts/lan-client-ip.mjs` khi chạy
    nội bộ, Caddy khi chạy Docker. Option 2 chỉ thấy IP công khai của laptop vì yêu cầu đi qua đường hầm."""
    c = scope.get("client")
    return str(c[0]).removeprefix("::ffff:") if c else None


def result_of(status: int) -> str:
    return "ok" if status < 400 else "denied" if status in (401, 403, 404) else "error"


class AuthGate:
    def __init__(self, app: ASGIApp, auth: AuthService, admin_token: str | None = None):
        self.app, self.auth, self.admin_token = app, auth, admin_token

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path, method = scope["path"], scope["method"]
        headers = dict(scope.get("headers") or [])
        found = await asyncio.to_thread(self.auth.resolve, cookie_token(scope))
        user, sess = found if found else (None, None)
        state = scope.setdefault("state", {})
        state["user"] = user
        denied = self._check(path, method, headers, user)
        if denied is not None:
            await self._reject(send, *denied)
            if user is not None:
                await self._record(scope, user.username, denied_action(method, path, denied[1]), denied[0], detail=denied[1])
            return
        status = {"code": 500}

        async def send_wrapper(msg: Message) -> None:
            if msg["type"] == "http.response.start":
                status["code"] = msg["status"]
            await send(msg)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            await self._audit(scope, method, status["code"], user, sess)

    def _check(self, path: str, method: str, headers: dict[bytes, bytes], user: User | None) -> tuple[int, str, str] | None:
        if path == "/metrics":
            given = headers.get(b"authorization", b"").decode("latin-1").removeprefix("Bearer ").strip()
            by_token = bool(self.admin_token) and secrets.compare_digest(given.encode(), str(self.admin_token).encode())
            return None if by_token or (user is not None and user.is_admin) else (401, "unauthorized", "cần đăng nhập")
        if path != API_PREFIX and not path.startswith(API_PREFIX + "/"):
            return None
        by_token_path = path in TOKEN_PATHS and headers.get(b"authorization", b"")[:7].lower() == b"bearer "
        if method not in ("GET", "HEAD", "OPTIONS") and not by_token_path and headers.get(CSRF_HEADER) != b"1":
            return 403, "csrf", "yêu cầu không đến từ giao diện của ứng dụng"
        if path in PUBLIC or by_token_path:
            return None
        if user is None:
            return 401, "not_authenticated", "cần đăng nhập"
        if path.startswith(f"{API_PREFIX}/admin") and not user.is_admin:
            return 403, "forbidden", "chỉ quản trị viên dùng được chức năng này"
        if (path + "/").startswith(_S + "/") and user.is_admin:
            return 403, "forbidden", "tài khoản quản trị không truy cập ca chụp"
        return None

    async def _audit(self, scope: Scope, method: str, status: int, user: User | None, sess: LoginSession | None) -> None:
        route = getattr(scope.get("route"), "path", None)
        m = STUDY_RE.match(scope["path"])
        study = scope["state"].get("audit_study") or (m.group(1) if m else None)
        action = ACTIONS.get((method, route or ""))
        if m and sess is not None and method == "GET":
            now, last = self.auth.clock(), sess.opened.get(m.group(1))
            sess.opened[m.group(1)] = now
            if action is None and (last is None or now - last > REOPEN_S):
                action = "open"
        elif study and sess is not None and status < 400:
            sess.opened[study] = self.auth.clock()
        if action is None:
            return
        actor = user.username if user else "(ADMIN_TOKEN)" if status < 400 else "(không rõ)"
        await self._record(scope, actor, action, status, study=study)

    async def _record(self, scope: Scope, actor: str, action: str, status: int, *, study: str | None = None, detail: str | None = None) -> None:
        if study is None and (m := STUDY_RE.match(scope["path"])):
            study = m.group(1)
        try:
            await asyncio.to_thread(self.auth.record, actor, action, result_of(status), study=study, status=status,
                                    ip=client_ip(scope), request_id=request_id_var.get(), detail=detail)
        except Exception as exc:                          # không chặn công việc đang làm, nhưng phải thấy trong log
            get_logger().error("không ghi được nhật ký truy cập", extra={"event": "audit_failed",
                                                                         "exc_type": type(exc).__name__})

    @staticmethod
    async def _reject(send: Send, status: int, code: str, message: str) -> None:
        body = json.dumps(error_body(code, message), ensure_ascii=False).encode()
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})
