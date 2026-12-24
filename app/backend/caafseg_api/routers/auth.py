"""Đăng nhập, đăng xuất, đổi mật khẩu; quản lý tài khoản và xem nhật ký truy cập (SPECS §21.4).

Các đường `/admin/*` ở đây chỉ dành cho phiên đăng nhập quản trị (`AuthGate` chặn trước). Khi `AUTH_ENABLED` tắt,
`/auth/me` báo `auth_enabled: false` để giao diện bỏ qua đăng nhập, các đường còn lại trả `403 auth_disabled`.
"""
from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query, Request, Response

from caafseg_api import API_PREFIX
from caafseg_api.auth_gate import COOKIE, client_ip, cookie_token
from caafseg_api.errors import ApiError
from caafseg_api.observability import request_id_var
from caafseg_api.schemas import (AuditEntry, AuditList, ErrorResponse, LoginRequest, MeResponse, PasswordChangeRequest,
                                 UserCreateRequest, UserList, UserOut, UserPatchRequest)
from caafseg_api.services.auth import UNKNOWN_USER, AuthService, User

router = APIRouter(prefix=API_PREFIX, tags=["auth"])
ERR: dict[int | str, dict[str, Any]] = {c: {"model": ErrorResponse} for c in (400, 401, 403, 404, 409, 429)}


def auth_of(request: Request) -> AuthService:
    auth = request.app.state.auth
    if auth is None:
        raise ApiError(403, "auth_disabled", "đăng nhập đang tắt (AUTH_ENABLED)")
    return auth


def _user(request: Request) -> User:
    u = getattr(request.state, "user", None)
    if u is None:
        raise ApiError(401, "not_authenticated", "cần đăng nhập")
    return u


def _log(request: Request, auth: AuthService, actor: str, action: str, result: str = "ok", detail: str | None = None,
         status: int | None = None) -> None:
    auth.record(actor, action, result, ip=client_ip(request.scope), request_id=request_id_var.get(), detail=detail,
                status=status)


def _out(u: User) -> UserOut:
    return UserOut(username=u.username, role=u.role, active=u.active, created_at=u.created_at,  # type: ignore[arg-type]
                   last_login_at=u.last_login_at)


@router.get("/auth/me", response_model=MeResponse, summary="Trạng thái đăng nhập (luôn trả 200)")
def me(request: Request) -> MeResponse:
    if request.app.state.auth is None:
        return MeResponse(auth_enabled=False, user=None)
    u = getattr(request.state, "user", None)
    return MeResponse(auth_enabled=True, user=_out(u) if u else None)


@router.post("/auth/login", response_model=MeResponse, responses=ERR, summary="Đăng nhập, đặt cookie phiên HttpOnly")
def login(request: Request, response: Response, body: LoginRequest) -> MeResponse:
    auth = auth_of(request)
    try:
        user, token = auth.login(body.username, body.password.get_secret_value())
    except ApiError as exc:
        known = auth.find_user(body.username)
        _log(request, auth, known.username if known else UNKNOWN_USER, "login", "denied", detail=exc.code, status=exc.status)
        raise
    auth.logout(cookie_token(request.scope))
    response.set_cookie(COOKIE, token, httponly=True, samesite="strict", path="/",
                        secure=request.app.state.settings.cookie_secure)
    _log(request, auth, user.username, "login", status=200)
    return MeResponse(auth_enabled=True, user=_out(user))


@router.post("/auth/logout", status_code=204, summary="Đăng xuất")
def logout(request: Request) -> Response:
    auth = auth_of(request)
    u = getattr(request.state, "user", None)
    auth.logout(cookie_token(request.scope))
    if u is not None:
        _log(request, auth, u.username, "logout", status=204)
    resp = Response(status_code=204)
    resp.delete_cookie(COOKIE, path="/", httponly=True, samesite="strict")
    return resp


@router.post("/auth/password", status_code=204, responses=ERR, summary="Tự đổi mật khẩu; các phiên khác bị đăng xuất")
def change_password(request: Request, body: PasswordChangeRequest) -> Response:
    auth, u = auth_of(request), _user(request)
    if not auth.verify_password(u, body.current_password.get_secret_value()):
        _log(request, auth, u.username, "password", "denied", status=403)
        raise ApiError(403, "bad_credentials", "mật khẩu hiện tại không đúng")
    auth.set_password(u, body.new_password.get_secret_value(), keep_token=cookie_token(request.scope))
    _log(request, auth, u.username, "password", status=204)
    return Response(status_code=204)


@router.get("/admin/users", response_model=UserList, responses=ERR, summary="Danh sách tài khoản")
def list_users(request: Request) -> UserList:
    return UserList(users=[_out(u) for u in auth_of(request).users()])


@router.post("/admin/users", response_model=UserOut, status_code=201, responses=ERR, summary="Tạo tài khoản")
def create_user(request: Request, body: UserCreateRequest) -> UserOut:
    auth, me_ = auth_of(request), _user(request)
    u = auth.create_user(body.username, body.password.get_secret_value(), body.role)
    _log(request, auth, me_.username, "account", detail=f"tạo {u.username} ({u.role})", status=201)
    return _out(u)


@router.patch("/admin/users/{username}", response_model=UserOut, responses=ERR,
              summary="Khóa / mở khóa tài khoản hoặc đặt lại mật khẩu")
def patch_user(request: Request, username: str, body: UserPatchRequest) -> UserOut:
    auth, me_ = auth_of(request), _user(request)
    u = auth.require_user(username)
    if body.password is not None:
        auth.set_password(u, body.password.get_secret_value(),
                          keep_token=cookie_token(request.scope) if u.id == me_.id else None)
        _log(request, auth, me_.username, "account", detail=f"đặt lại mật khẩu {u.username}", status=200)
    if body.active is not None and body.active != u.active:
        u = auth.set_active(u, body.active)
        _log(request, auth, me_.username, "account", detail=f"{'mở khóa' if u.active else 'khóa'} {u.username}", status=200)
    return _out(u)


@router.get("/admin/audit", response_model=AuditList, responses=ERR, summary="Nhật ký truy cập, mới nhất trước")
def audit(request: Request, limit: Annotated[int, Query(ge=1, le=500)] = 100,
          before_id: Annotated[int | None, Query(ge=1)] = None,
          actor: Annotated[str | None, Query(max_length=64)] = None,
          action: Annotated[str | None, Query(max_length=32)] = None) -> AuditList:
    rows = auth_of(request).audit(limit=limit, before_id=before_id, actor=actor or None, action=action or None)
    return AuditList(entries=[AuditEntry(**r) for r in rows])


@router.get("/admin/audit/export", response_class=Response, responses={**ERR, 200: {"content": {"text/csv": {}}}},
            summary="Tải toàn bộ nhật ký truy cập (CSV)")
def audit_export(request: Request, format: Literal["csv"] = "csv") -> Response:  # noqa: A002
    return Response(auth_of(request).audit_csv(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="caafseg_audit.csv"'})
