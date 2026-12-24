"use client";

import { useCallback, useState, type FormEvent } from "react";
import { api } from "@/lib/api/client";
import { useAuth } from "@/lib/auth";
import { describeError, useI18n } from "@/lib/i18n";
import { Modal } from "./Modal";

/** Ô nhập mật khẩu mới dùng chung cho tự đổi mật khẩu và quản trị đặt lại. */
export function PasswordDialog({ title, askCurrent, onSubmit, onClose }: {
  title: string;
  askCurrent: boolean;
  onSubmit: (next: string, current: string) => Promise<void>;
  onClose: () => void;
}) {
  const { t, lang } = useI18n();
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [again, setAgain] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (next !== again) {
      setError(t("auth.mismatch"));
      return;
    }
    setBusy(true);
    try {
      await onSubmit(next, current);
      onClose();
    } catch (err) {
      setError(describeError(lang, err));
      setBusy(false);
    }
  };
  return (
    <Modal title={title} onClose={onClose} testId="password-dialog">
      <form className="login-form" onSubmit={submit}>
        {askCurrent && (
          <div className="field">
            <label htmlFor="pw-cur">{t("auth.currentPassword")}</label>
            <input id="pw-cur" className="text-input" type="password" autoComplete="current-password" required value={current} onChange={(e) => setCurrent(e.target.value)} />
          </div>
        )}
        <div className="field">
          <label htmlFor="pw-new">{t("auth.newPassword")}</label>
          <input id="pw-new" className="text-input" type="password" autoComplete="new-password" required minLength={10} maxLength={256} value={next} onChange={(e) => setNext(e.target.value)} />
        </div>
        <div className="field">
          <label htmlFor="pw-again">{t("auth.repeatPassword")}</label>
          <input id="pw-again" className="text-input" type="password" autoComplete="new-password" required value={again} onChange={(e) => setAgain(e.target.value)} />
        </div>
        <p className="muted small">{t("auth.passwordRule")}</p>
        {error && <p className="error-text" role="alert">{error}</p>}
        <div className="row">
          <button type="submit" className="btn btn-primary" disabled={busy}>{t("auth.save")}</button>
          <button type="button" className="btn" onClick={onClose}>{t("auth.cancel")}</button>
        </div>
      </form>
    </Modal>
  );
}

/** Tên người dùng, đổi mật khẩu, đăng xuất. Không hiện gì khi máy chủ chạy không cần đăng nhập. */
export function AccountMenu() {
  const { t } = useI18n();
  const { user, status, logout } = useAuth();
  const [open, setOpen] = useState(false);
  const close = useCallback(() => setOpen(false), []);
  if (status !== "in" || !user) return null;
  return (
    <div className="account-menu">
      <span className="account-name" data-testid="account-name" title={t(user.role === "admin" ? "admin.roleAdmin" : "admin.roleDoctor")}>
        {user.username}
      </span>
      <button type="button" className="btn btn-sm btn-ghost" onClick={() => setOpen(true)}>{t("auth.changePassword")}</button>
      <button type="button" className="btn btn-sm" onClick={() => void logout()} data-testid="logout">{t("auth.logout")}</button>
      {open && (
        <PasswordDialog title={t("auth.changePassword")} askCurrent onClose={close}
          onSubmit={(next, current) => api.changePassword(current, next)} />
      )}
    </div>
  );
}
