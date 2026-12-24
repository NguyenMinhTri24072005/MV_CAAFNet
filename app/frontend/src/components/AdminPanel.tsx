"use client";

import { useCallback, useEffect, useState, type FormEvent } from "react";
import { api, type AuditEntry, type UserOut } from "@/lib/api/client";
import { AUDIT_ACTIONS } from "@/lib/audit";
import { useAuth } from "@/lib/auth";
import { describeError, useI18n, type MessageKey } from "@/lib/i18n";
import { modelDisplayName } from "@/lib/modelName";
import { PasswordDialog } from "./AccountMenu";

const PAGE = 50;

export function actionLabel(t: (k: MessageKey) => string, action: string): string {
  return (AUDIT_ACTIONS as readonly string[]).includes(action) ? t(`audit.action.${action}` as MessageKey) : action;
}

function Users() {
  const { t, lang, locale } = useI18n();
  const { user: me } = useAuth();
  const [users, setUsers] = useState<UserOut[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [form, setForm] = useState({ username: "", password: "", role: "doctor" as UserOut["role"] });
  const [resetFor, setResetFor] = useState<string | null>(null);
  const closeReset = useCallback(() => setResetFor(null), []);

  const load = useCallback(() => api.users().then((r) => setUsers(r.users), (e) => setError(describeError(lang, e))), [lang]);
  useEffect(() => void load(), [load]);

  const act = async (fn: () => Promise<unknown>) => {
    setError(null);
    try {
      await fn();
      await load();
      return true;
    } catch (e) {
      setError(describeError(lang, e));
      return false;
    }
  };
  const create = async (e: FormEvent) => {
    e.preventDefault();
    if (await act(() => api.createUser(form.username, form.password, form.role))) setForm({ username: "", password: "", role: "doctor" });
  };
  return (
    <section className="card" aria-labelledby="users-heading">
      <h2 id="users-heading">{t("admin.users")}</h2>
      {error && <p className="error-text" role="alert" data-testid="users-error">{error}</p>}
      <div className="table-scroll">
        <table className="data-table" data-testid="users-table">
          <thead>
            <tr><th>{t("auth.username")}</th><th>{t("admin.role")}</th><th>{t("admin.state")}</th><th>{t("admin.lastLogin")}</th><th /></tr>
          </thead>
          <tbody>
            {users.map((u) => (
              <tr key={u.username} data-user={u.username}>
                <td>{u.username}</td>
                <td>{t(u.role === "admin" ? "admin.roleAdmin" : "admin.roleDoctor")}</td>
                <td><span className={`badge ${u.active ? "badge-ok" : "badge-warn"}`}>{t(u.active ? "admin.active" : "admin.locked")}</span></td>
                <td className="mono small">{u.last_login_at ? new Date(u.last_login_at).toLocaleString(locale) : "—"}</td>
                <td className="row">
                  <button type="button" className="btn btn-sm" onClick={() => setResetFor(u.username)}>{t("admin.resetPassword")}</button>
                  {u.username !== me?.username && (
                    <button type="button" className={`btn btn-sm ${u.active ? "btn-danger" : ""}`}
                      onClick={() => {
                        if (u.active && !window.confirm(t("admin.lockConfirm", { name: u.username }))) return;
                        void act(() => api.patchUser(u.username, { active: !u.active }));
                      }}>
                      {t(u.active ? "admin.lock" : "admin.unlock")}
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <h3>{t("admin.createUser")}</h3>
      <form className="row admin-form" onSubmit={create}>
        <input className="text-input" aria-label={t("auth.username")} placeholder={t("auth.username")} required maxLength={32} autoComplete="off" autoCapitalize="none"
          value={form.username} onChange={(e) => setForm({ ...form, username: e.target.value })} data-testid="new-username" />
        <input className="text-input" aria-label={t("auth.password")} placeholder={t("auth.password")} type="password" required minLength={10} maxLength={256}
          autoComplete="new-password" value={form.password} onChange={(e) => setForm({ ...form, password: e.target.value })} data-testid="new-password" />
        <select className="text-input" aria-label={t("admin.role")} value={form.role} onChange={(e) => setForm({ ...form, role: e.target.value as UserOut["role"] })}>
          <option value="doctor">{t("admin.roleDoctor")}</option>
          <option value="admin">{t("admin.roleAdmin")}</option>
        </select>
        <button type="submit" className="btn btn-primary" data-testid="create-user">{t("admin.create")}</button>
      </form>
      <p className="muted small">{t("auth.passwordRule")}</p>
      {resetFor && (
        <PasswordDialog title={t("admin.resetFor", { name: resetFor })} askCurrent={false} onClose={closeReset}
          onSubmit={async (next) => void (await api.patchUser(resetFor, { password: next }))} />
      )}
    </section>
  );
}

function Audit() {
  const { t, lang, locale } = useI18n();
  const [rows, setRows] = useState<AuditEntry[]>([]);
  const [filter, setFilter] = useState({ actor: "", action: "" });
  const [more, setMore] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(
    (f: { actor: string; action: string }, beforeId?: number) =>
      api.audit({ ...f, beforeId, limit: PAGE }).then(
        (r) => {
          setError(null);
          setMore(r.entries.length === PAGE);
          setRows((old) => (beforeId ? [...old, ...r.entries] : r.entries));
        },
        (e) => setError(describeError(lang, e)),
      ),
    [lang],
  );
  useEffect(() => void load({ actor: "", action: "" }), [load]);

  return (
    <section className="card" aria-labelledby="audit-heading">
      <h2 id="audit-heading">{t("audit.heading")}</h2>
      <p className="muted small">{t("audit.intro")}</p>
      <form className="row admin-form" onSubmit={(e) => { e.preventDefault(); void load(filter); }}>
        <input className="text-input" aria-label={t("audit.actor")} placeholder={t("audit.actor")} value={filter.actor} onChange={(e) => setFilter({ ...filter, actor: e.target.value })} />
        <select className="text-input" aria-label={t("audit.action")} value={filter.action} onChange={(e) => setFilter({ ...filter, action: e.target.value })}>
          <option value="">{t("audit.allActions")}</option>
          {AUDIT_ACTIONS.map((a) => <option key={a} value={a}>{actionLabel(t, a)}</option>)}
        </select>
        <button type="submit" className="btn">{t("audit.filter")}</button>
        <a className="btn btn-ghost" href={api.auditExportUrl()} download>{t("audit.exportCsv")}</a>
      </form>
      {error && <p className="error-text" role="alert">{error}</p>}
      <div className="table-scroll">
        <table className="data-table" data-testid="audit-table">
          <thead>
            <tr><th>{t("audit.time")}</th><th>{t("audit.actor")}</th><th>{t("audit.action")}</th><th>{t("audit.study")}</th><th>{t("audit.result")}</th><th>IP</th><th>{t("audit.detail")}</th></tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.id} data-action={r.action} data-result={r.result}>
                <td className="mono small">{new Date(r.ts).toLocaleString(locale)}</td>
                <td>{r.actor}</td>
                <td>{actionLabel(t, r.action)}</td>
                <td className="mono small">{r.study ?? "—"}</td>
                <td className={r.result === "ok" ? undefined : "warn-text"}>{t(r.result === "ok" ? "audit.ok" : r.result === "denied" ? "audit.denied" : "audit.error")}</td>
                <td className="mono small">{r.ip ?? "—"}</td>
                <td className="small">{r.detail ?? ""}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {rows.length === 0 && !error && <p className="muted">{t("audit.empty")}</p>}
      {more && <button type="button" className="btn btn-sm" onClick={() => void load(filter, rows[rows.length - 1]?.id)}>{t("audit.more")}</button>}
    </section>
  );
}

function Models() {
  const { t, lang } = useI18n();
  const [msg, setMsg] = useState<{ text: string; model?: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const run = async (kind: "seg" | "det") => {
    if (!window.confirm(t("admin.reloadConfirm"))) return;
    setBusy(true);
    try {
      const r = await api.reloadModel(kind);
      const now = ("model" in r ? r.model : r.detector_model) ?? "—";
      const model = modelDisplayName(now);
      setMsg({ model: now, text: r.swapped ? t("admin.reloaded", { model }) : t("admin.reloadKept", { model, error: r.error ?? "?" }) });
    } catch (e) {
      setMsg({ text: describeError(lang, e) });
    } finally {
      setBusy(false);
    }
  };
  return (
    <section className="card" aria-labelledby="models-heading">
      <h2 id="models-heading">{t("admin.models")}</h2>
      <p className="muted small">{t("admin.modelsIntro")}</p>
      <div className="row">
        <button type="button" className="btn" disabled={busy} onClick={() => void run("seg")} data-testid="reload-seg">{t("admin.reloadSeg")}</button>
        <button type="button" className="btn" disabled={busy} onClick={() => void run("det")}>{t("admin.reloadDet")}</button>
      </div>
      {msg && <p role="status" data-testid="reload-result" title={msg.model}>{msg.text}</p>}
    </section>
  );
}

/** Trang quản trị (SPECS §21.4): tài khoản, nhật ký truy cập, nạp lại mô hình. Không có ảnh CT nào ở đây. */
export function AdminPanel() {
  const { t } = useI18n();
  return (
    <>
      <h1>{t("admin.heading")}</h1>
      <Users />
      <Audit />
      <Models />
    </>
  );
}
