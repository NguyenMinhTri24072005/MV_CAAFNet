"""Tài khoản, phiên đăng nhập và nhật ký truy cập (SPECS §21.4).

- Tài khoản và nhật ký nằm trong SQLite `<AUTH_DIR>/auth.db`, tách khỏi thư mục phiên (phiên CT bị xóa khi hết hạn, còn
  tài khoản và nhật ký thì giữ lại). Mật khẩu băm `hashlib.scrypt`, muối riêng từng người.
- Phiên đăng nhập giữ trong bộ nhớ (một tiến trình duy nhất, `--workers 1`), khóa bằng SHA-256 của mã trong cookie:
  khởi động lại máy chủ thì mọi người đăng nhập lại, giống như các ca CT đang mở cũng bị dọn.
- Nhật ký chỉ thêm: trigger SQLite chặn `UPDATE`; `DELETE` chỉ dùng cho hạn lưu `AUDIT_RETENTION_DAYS`. Người có quyền
  trên máy chủ vẫn sửa được tệp — chống sửa nằm ngoài phạm vi.
- Không bao giờ ghi mật khẩu, tên tệp gốc, nội dung ghi chú hay tag DICOM. Tên đăng nhập không tồn tại cũng không được ghi
  nguyên văn (người dùng có thể gõ nhầm mật khẩu vào ô tên).
"""
from __future__ import annotations

import csv
import hashlib
import hmac
import io
import re
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from caafseg_api.errors import ApiError

ROLES = ("doctor", "admin")
USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,31}$")
PASSWORD_MIN, PASSWORD_MAX = 10, 256
SCRYPT = {"n": 2 ** 14, "r": 8, "p": 5}
UNKNOWN_USER = "(không rõ)"
SYSTEM_USER = "(hệ thống)"
AUDIT_COLUMNS = ("id", "ts", "actor", "action", "study", "result", "status", "ip", "request_id", "detail")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
    id INTEGER PRIMARY KEY, username TEXT NOT NULL UNIQUE, role TEXT NOT NULL, salt BLOB NOT NULL, hash BLOB NOT NULL,
    active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL, last_login_at TEXT);
CREATE TABLE IF NOT EXISTS audit(
    id INTEGER PRIMARY KEY AUTOINCREMENT, epoch REAL NOT NULL, ts TEXT NOT NULL, actor TEXT NOT NULL,
    action TEXT NOT NULL, study TEXT, result TEXT NOT NULL, status INTEGER, ip TEXT, request_id TEXT, detail TEXT);
CREATE INDEX IF NOT EXISTS audit_epoch ON audit(epoch);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit BEGIN SELECT RAISE(ABORT, 'audit chi them'); END;
"""


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _digest(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, maxmem=64 * 1024 ** 2, dklen=32, **SCRYPT)


@dataclass(frozen=True)
class User:
    id: int
    username: str
    role: str
    active: bool
    created_at: str
    last_login_at: str | None

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


@dataclass
class LoginSession:
    user_id: int
    created: float
    last_seen: float
    opened: dict[str, float] = field(default_factory=dict)      # ca → lần truy cập gần nhất (gộp nhật ký "mở ca")


class AuthService:
    """Mọi thao tác SQLite đi qua một khóa: ứng dụng chỉ có một tiến trình và lượng ghi rất nhỏ."""

    def __init__(self, auth_dir: Path, idle_s: float = 3600.0, max_age_s: float = 12 * 3600.0, max_failures: int = 5,
                 lock_s: float = 300.0, retention_days: float = 365.0, clock: Callable[[], float] = time.time):
        self.path = Path(auth_dir) / "auth.db"
        self.idle_s, self.max_age_s = float(idle_s), float(max_age_s)
        self.max_failures, self.lock_s = int(max_failures), float(lock_s)
        self.retention_days, self.clock = float(retention_days), clock
        self._lock = threading.RLock()
        self._login_lock = threading.Lock()       # scrypt tốn 16 MiB / lượt → xử lý tuần tự, chặn đoán song song
        self._sessions: dict[str, LoginSession] = {}
        self._failures: dict[str, tuple[int, float]] = {}
        self._db: sqlite3.Connection | None = None

    # ---- kết nối ------------------------------------------------------------
    def open(self) -> "AuthService":
        with self._lock:
            if self._db is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None, timeout=10)
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("PRAGMA synchronous=NORMAL")
                db.executescript(SCHEMA)
                self._db = db
        return self

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    def _q(self, sql: str, args: Iterable[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            self.open()
            assert self._db is not None
            return self._db.execute(sql, tuple(args)).fetchall()

    def snapshot(self, dest: Path) -> Path:
        """Bản sao nhất quán của `auth.db` khi đang chạy (Colab chép ra Drive định kỳ)."""
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        tmp.unlink(missing_ok=True)
        with self._lock:
            self.open()
            assert self._db is not None
            out = sqlite3.connect(tmp)
            try:
                self._db.backup(out)
            finally:
                out.close()
        tmp.replace(dest)
        return dest

    # ---- tài khoản ----------------------------------------------------------
    @staticmethod
    def _user(r: sqlite3.Row) -> User:
        return User(r["id"], r["username"], r["role"], bool(r["active"]), r["created_at"], r["last_login_at"])

    @staticmethod
    def check_password_rule(username: str, password: str) -> None:
        if not PASSWORD_MIN <= len(password) <= PASSWORD_MAX:
            raise ApiError(400, "weak_password", f"mật khẩu cần từ {PASSWORD_MIN} đến {PASSWORD_MAX} ký tự")
        if password.strip().lower() == username.lower() or len(set(password)) < 4:
            raise ApiError(400, "weak_password", "mật khẩu quá dễ đoán")

    def users(self) -> list[User]:
        return [self._user(r) for r in self._q("SELECT * FROM users ORDER BY username")]

    def get_user(self, user_id: int) -> User | None:
        r = self._q("SELECT * FROM users WHERE id=?", (user_id,))
        return self._user(r[0]) if r else None

    def find_user(self, username: str) -> User | None:
        r = self._q("SELECT * FROM users WHERE username=?", ((username or "").strip().lower(),))
        return self._user(r[0]) if r else None

    def require_user(self, username: str) -> User:
        u = self.find_user(username)
        if u is None:
            raise ApiError(404, "user_not_found", "không có tài khoản này")
        return u

    def has_active_admin(self, excluding: int | None = None) -> bool:
        return any(u.is_admin and u.active and u.id != excluding for u in self.users())

    def create_user(self, username: str, password: str, role: str) -> User:
        username = (username or "").strip().lower()
        if not USERNAME_RE.match(username):
            raise ApiError(400, "invalid_username", "tên đăng nhập gồm 3–32 ký tự a-z, 0-9, dấu . _ -")
        if role not in ROLES:
            raise ApiError(400, "invalid_role", f"vai trò phải là một trong {ROLES}")
        self.check_password_rule(username, password)
        salt = secrets.token_bytes(16)
        try:
            self._q("INSERT INTO users(username, role, salt, hash, created_at) VALUES(?,?,?,?,?)",
                    (username, role, salt, _digest(password, salt), _iso(self.clock())))
        except sqlite3.IntegrityError as exc:
            raise ApiError(409, "user_exists", "tên đăng nhập đã có") from exc
        return self.require_user(username)

    def set_password(self, user: User, password: str, keep_token: str | None = None) -> None:
        self.check_password_rule(user.username, password)
        salt = secrets.token_bytes(16)
        self._q("UPDATE users SET salt=?, hash=? WHERE id=?", (salt, _digest(password, salt), user.id))
        self._failures.pop(user.username, None)
        self.end_user_sessions(user.id, keep_token)

    def set_active(self, user: User, active: bool) -> User:
        with self._lock:
            if not active and user.is_admin and not self.has_active_admin(excluding=user.id):
                raise ApiError(409, "last_admin", "không khóa được quản trị viên cuối cùng")
            self._q("UPDATE users SET active=? WHERE id=?", (int(active), user.id))
        if not active:
            self.end_user_sessions(user.id)
        return self.require_user(user.username)

    def verify_password(self, user: User, password: str) -> bool:
        r = self._q("SELECT salt, hash FROM users WHERE id=?", (user.id,))
        return bool(r) and hmac.compare_digest(_digest(password[:PASSWORD_MAX + 1], r[0]["salt"]), r[0]["hash"])

    # ---- đăng nhập ----------------------------------------------------------
    def login(self, username: str, password: str) -> tuple[User, str]:
        """Trả `(người dùng, mã phiên)`. Sai tên, sai mật khẩu và tài khoản bị khóa đều cùng một thông báo."""
        name = (username or "").strip().lower()
        with self._login_lock:
            now = self.clock()
            n, last = self._failures.get(name, (0, 0.0))
            if n >= self.max_failures:
                wait = last + self.lock_s - now
                if wait > 0:
                    raise ApiError(429, "login_locked", "đăng nhập sai quá nhiều lần, hãy thử lại sau",
                                   headers={"Retry-After": str(int(wait) + 1)})
                n = 0
            user = self.find_user(name)
            if user is None:
                _digest(password[:PASSWORD_MAX + 1], b"\0" * 16)      # cùng thời gian xử lý với tài khoản có thật
                ok = False
            else:
                ok = self.verify_password(user, password) and user.active
            if not ok or user is None:
                if len(self._failures) > 10_000:                       # chặn phình bộ nhớ khi bị dò tên hàng loạt
                    self._failures.clear()
                self._failures[name] = (n + 1, now)
                raise ApiError(401, "bad_credentials", "sai tên đăng nhập hoặc mật khẩu")
            self._failures.pop(name, None)
            token = secrets.token_urlsafe(32)
            with self._lock:
                self._sessions[self._key(token)] = LoginSession(user.id, now, now)
                self._q("UPDATE users SET last_login_at=? WHERE id=?", (_iso(now), user.id))
            return user, token

    @staticmethod
    def _key(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def resolve(self, token: str | None) -> tuple[User, LoginSession] | None:
        """Cookie → người dùng; gia hạn khi còn hạn, xóa khi quá hạn không dùng / quá tuổi tối đa / tài khoản bị khóa."""
        if not token:
            return None
        key, now = self._key(token), self.clock()
        with self._lock:
            s = self._sessions.get(key)
            if s is None:
                return None
            user = self.get_user(s.user_id)
            if user is None or not user.active or now - s.last_seen > self.idle_s or now - s.created > self.max_age_s:
                self._sessions.pop(key, None)
                return None
            s.last_seen = now
            return user, s

    def logout(self, token: str | None) -> None:
        if token:
            with self._lock:
                self._sessions.pop(self._key(token), None)

    def end_user_sessions(self, user_id: int, keep_token: str | None = None) -> None:
        keep = self._key(keep_token) if keep_token else None
        with self._lock:
            for k in [k for k, s in self._sessions.items() if s.user_id == user_id and k != keep]:
                self._sessions.pop(k, None)

    # ---- nhật ký ------------------------------------------------------------
    def record(self, actor: str, action: str, result: str = "ok", *, study: str | None = None, status: int | None = None,
               ip: str | None = None, request_id: str | None = None, detail: str | None = None) -> None:
        now = self.clock()
        self._q("INSERT INTO audit(epoch, ts, actor, action, study, result, status, ip, request_id, detail) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (now, _iso(now), actor, action, study[:8] if study else None, result, status, ip, request_id, detail))

    def audit(self, *, limit: int = 100, before_id: int | None = None, actor: str | None = None,
              action: str | None = None) -> list[dict[str, Any]]:
        where, args = ["1=1"], []
        for cond, v in (("id<?", before_id), ("actor=?", actor), ("action=?", action)):
            if v is not None:
                where.append(cond)
                args.append(v)
        rows = self._q(f"SELECT {', '.join(AUDIT_COLUMNS)} FROM audit WHERE {' AND '.join(where)} "
                       f"ORDER BY id DESC LIMIT ?", (*args, int(limit)))
        return [dict(r) for r in rows]

    def audit_csv(self) -> str:
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\r\n")
        w.writerow(AUDIT_COLUMNS)
        for r in self._q(f"SELECT {', '.join(AUDIT_COLUMNS)} FROM audit ORDER BY id"):
            # ô bắt đầu bằng = + - @ bị Excel hiểu là công thức
            w.writerow([("'" + v) if isinstance(v, str) and v[:1] in "=+-@" and v else v for v in r])
        return "\ufeff" + buf.getvalue()

    def purge(self) -> int:
        """Xóa dòng nhật ký quá hạn lưu và phiên đăng nhập đã chết."""
        now = self.clock()
        with self._lock:
            for k in [k for k, s in self._sessions.items()
                      if now - s.last_seen > self.idle_s or now - s.created > self.max_age_s]:
                self._sessions.pop(k, None)
            cut = now - self.retention_days * 86400
            n = self._q("SELECT COUNT(*) AS n FROM audit WHERE epoch<?", (cut,))[0]["n"]
            if n:
                self._q("DELETE FROM audit WHERE epoch<?", (cut,))
            return int(n)
