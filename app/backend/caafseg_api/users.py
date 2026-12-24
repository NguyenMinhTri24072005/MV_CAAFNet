"""Quản lý tài khoản từ dòng lệnh (SPECS §21.4) — cần cho tài khoản quản trị đầu tiên và khi quên mật khẩu.

    cd app/backend
    uv run python -m caafseg_api.users ensure-admin            # hỏi tạo quản trị nếu chưa có (start_lan.bat gọi)
    uv run python -m caafseg_api.users create bs.an --role doctor
    uv run python -m caafseg_api.users reset-password bs.an
    uv run python -m caafseg_api.users list

Mật khẩu nhập ẩn từ bàn phím, hoặc lấy từ biến môi trường có tên ở `--password-env` (Colab Secrets). Không nhận mật khẩu trên
dòng lệnh vì lịch sử lệnh sẽ lưu lại. Tệp dữ liệu: `AUTH_DIR` (mặc định `data/auth/` ở gốc repo, không đưa vào git).
"""
from __future__ import annotations

import argparse
import getpass
import os
import sys

from caafseg_api.errors import ApiError
from caafseg_api.services.auth import ROLES, SYSTEM_USER, AuthService
from caafseg_api.settings import Settings


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="caafseg_api.users", description="Quản lý tài khoản caafseg")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("ensure-admin", help="tạo quản trị viên đầu tiên nếu chưa có")
    e.add_argument("--username", default=None)
    c = sub.add_parser("create", help="tạo tài khoản")
    c.add_argument("username")
    c.add_argument("--role", choices=ROLES, default="doctor")
    r = sub.add_parser("reset-password", help="đặt lại mật khẩu")
    r.add_argument("username")
    sub.add_parser("list", help="liệt kê tài khoản")
    for s in (e, c, r):
        s.add_argument("--password-env", default=None, help="tên biến môi trường chứa mật khẩu")
    return p


def read_password(env: str | None) -> str:
    if env:
        v = os.environ.get(env, "")
        if not v:
            raise SystemExit(f"[LỖI] Biến môi trường {env} chưa đặt.")
        return v
    a = getpass.getpass("Mật khẩu (ít nhất 10 ký tự, không hiện khi gõ): ")
    if a != getpass.getpass("Nhập lại mật khẩu: "):
        raise SystemExit("[LỖI] Hai lần nhập không khớp.")
    return a


def main(argv: list[str] | None = None, auth: AuthService | None = None) -> int:
    args = build_parser().parse_args(argv)
    auth = (auth or AuthService(Settings().auth_dir)).open()
    try:
        if args.cmd == "list":
            for u in auth.users():
                print(f"{u.username:<32} {u.role:<7} {'đang dùng' if u.active else 'đã khóa'}")
        elif args.cmd == "ensure-admin":
            if auth.has_active_admin():
                print("Đã có tài khoản quản trị.")
                return 0
            print("Chưa có tài khoản quản trị. Hãy tạo tài khoản đầu tiên.")
            name = args.username or input("Tên đăng nhập quản trị: ")
            u = auth.create_user(name, read_password(args.password_env), "admin")
            auth.record(SYSTEM_USER, "account", detail=f"tạo {u.username} ({u.role}) từ dòng lệnh")
            print(f"Đã tạo quản trị viên {u.username}.")
        elif args.cmd == "create":
            u = auth.create_user(args.username, read_password(args.password_env), args.role)
            auth.record(SYSTEM_USER, "account", detail=f"tạo {u.username} ({u.role}) từ dòng lệnh")
            print(f"Đã tạo {u.username} ({u.role}).")
        else:
            u = auth.require_user(args.username)
            auth.set_password(u, read_password(args.password_env))
            auth.record(SYSTEM_USER, "account", detail=f"đặt lại mật khẩu {u.username} từ dòng lệnh")
            print(f"Đã đặt lại mật khẩu cho {u.username}. Khởi động lại máy chủ để đăng xuất các phiên đang mở.")
    except ApiError as exc:
        print(f"[LỖI] {exc.message}", file=sys.stderr)
        return 1
    finally:
        auth.close()
    return 0


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):
        _s.reconfigure(encoding="utf-8", errors="replace")   # type: ignore[union-attr]
    raise SystemExit(main())
