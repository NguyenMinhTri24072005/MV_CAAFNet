/** Các hành động trong nhật ký truy cập (SPECS §21.4); khớp `ACTIONS` và các lệnh ghi của backend. */
export const AUDIT_ACTIONS = [
  "login", "logout", "password", "upload", "open", "detect", "segment", "edit", "export", "delete_study", "expire", "account",
  "reload_model", "admin", "csrf", "startup",
] as const;
