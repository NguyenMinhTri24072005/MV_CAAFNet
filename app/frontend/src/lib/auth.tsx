"use client";

import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { api, onUnauthenticated, type UserOut } from "./api/client";

/**
 * Trạng thái đăng nhập (SPECS §21.4). Máy chủ mới là nơi chặn thật; giao diện chỉ quyết định hiển thị gì.
 * - `off`: máy chủ chạy không cần đăng nhập (`start.bat`) → giao diện như cũ.
 * - `expired`: phiên đăng nhập hết hạn khi đang làm việc → giữ nguyên trang phía sau để không mất phần sửa chưa lưu.
 */
export type AuthStatus = "loading" | "off" | "anon" | "in";

interface AuthCtx {
  status: AuthStatus;
  user: UserOut | null;
  expired: boolean;
  login: (username: string, password: string) => Promise<void>;
  logout: () => Promise<void>;
}

const Ctx = createContext<AuthCtx | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<AuthStatus>("loading");
  const [user, setUser] = useState<UserOut | null>(null);
  const [expired, setExpired] = useState(false);

  useEffect(() => {
    let alive = true;
    api.me().then(
      (m) => {
        if (!alive) return;
        setUser(m.user);
        setStatus(!m.auth_enabled ? "off" : m.user ? "in" : "anon");
      },
      // không hỏi được máy chủ: hiện giao diện như thường, từng thao tác tự báo lỗi kết nối
      () => alive && setStatus("off"),
    );
    return () => {
      alive = false;
    };
  }, []);

  useEffect(
    () =>
      onUnauthenticated(() => {
        setStatus((s) => (s === "off" ? "anon" : s));
        setExpired(true);
      }),
    [],
  );

  const login = useCallback(
    async (username: string, password: string) => {
      const m = await api.login(username, password);
      if (user && m.user && m.user.username !== user.username) {
        // eslint-disable-next-line @next/next/no-location-assign-relative-destination -- cố ý tải lại trang
        window.location.assign("/"); // người khác đăng nhập: không để lại trang của người trước
        return;
      }
      setUser(m.user);
      setStatus("in");
      setExpired(false);
    },
    [user],
  );

  const logout = useCallback(async () => {
    try {
      await api.logout();
    } finally {
      // eslint-disable-next-line @next/next/no-location-assign-relative-destination -- cố ý tải lại trang
      window.location.assign("/"); // tải lại trang: xóa mọi ảnh CT và mặt nạ còn trong bộ nhớ trình duyệt
    }
  }, []);

  const value = useMemo(
    () => ({ status, user, expired: expired && status === "in", login, logout }),
    [status, user, expired, login, logout],
  );
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useAuth(): AuthCtx {
  const c = useContext(Ctx);
  if (!c) throw new Error("useAuth phải nằm trong <AuthProvider>");
  return c;
}
