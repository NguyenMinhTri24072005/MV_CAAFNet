"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState, type FormEvent, type ReactNode } from "react";
import { useAuth } from "@/lib/auth";
import { describeError, useI18n } from "@/lib/i18n";
import { Modal } from "./Modal";

const keepOpen = () => undefined;

function LoginForm({ fixedUser }: { fixedUser?: string }) {
  const { t, lang } = useI18n();
  const { login } = useAuth();
  const [username, setUsername] = useState(fixedUser ?? "");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await login(username, password);
    } catch (err) {
      setError(describeError(lang, err));
      setPassword("");
      setBusy(false);
    }
  };
  return (
    <form className="login-form" onSubmit={submit} data-testid="login-form">
      <div className="field">
        <label htmlFor="login-user">{t("auth.username")}</label>
        <input id="login-user" className="text-input" value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username"
          autoCapitalize="none" spellCheck={false} required maxLength={64} />
      </div>
      <div className="field">
        <label htmlFor="login-pass">{t("auth.password")}</label>
        <input id="login-pass" className="text-input" type="password" value={password} onChange={(e) => setPassword(e.target.value)}
          autoComplete="current-password" required maxLength={256} />
      </div>
      {error && <p className="error-text" role="alert" data-testid="login-error">{error}</p>}
      <button type="submit" className="btn btn-primary btn-block" disabled={busy} data-testid="login-submit">
        {busy ? t("auth.loggingIn") : t("auth.login")}
      </button>
    </form>
  );
}

/** Chưa đăng nhập → màn hình đăng nhập ngay tại địa chỉ đang mở; hết phiên giữa chừng → hộp thoại đè lên trang đang làm. */
export function AuthGate({ children }: { children: ReactNode }) {
  const { status, user, expired } = useAuth();
  const { t } = useI18n();
  const pathname = usePathname();
  const router = useRouter();
  const onAdmin = pathname.startsWith("/admin");
  const wrongPlace = status === "in" && user?.role === "admin" && !onAdmin;

  useEffect(() => {
    if (wrongPlace) router.replace("/admin"); // quản trị viên không làm việc với ca chụp
  }, [wrongPlace, router]);

  if (status === "loading" || wrongPlace) return <main className="page"><p className="muted">{t("auth.checking")}</p></main>;
  if (status === "anon")
    return (
      <main className="page login-page">
        <section className="card login-card">
          <h1>{t("auth.heading")}</h1>
          <p className="muted small">{t("auth.intro")}</p>
          <LoginForm />
          <p className="muted small">{t("auth.publicDataOnly")}</p>
        </section>
      </main>
    );
  if (onAdmin && user?.role !== "admin")
    return (
      <main className="page page-narrow">
        <section className="card" data-testid="admin-forbidden">
          <p role="alert">{t(status === "off" ? "admin.disabled" : "admin.forbidden")}</p>
          <Link className="btn btn-primary" href="/">{t("study.backToUpload")}</Link>
        </section>
      </main>
    );
  return (
    <>
      {children}
      {expired && user && (
        <Modal title={t("auth.expiredTitle")} onClose={keepOpen} testId="login-expired">
          <p>{t("auth.expiredText")}</p>
          <LoginForm fixedUser={user.username} />
        </Modal>
      )}
    </>
  );
}
