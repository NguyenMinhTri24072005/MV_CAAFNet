"use client";

import { createContext, useCallback, useContext, useEffect, useMemo, useSyncExternalStore, type ReactNode } from "react";
import { ApiError } from "../api/client";
import { en } from "./en";
import { vi, type MessageKey } from "./vi";

export type Lang = "vi" | "en";
export type { MessageKey };

const DICTS: Record<Lang, Record<MessageKey, string>> = { vi, en };
const STORAGE_KEY = "caafseg.lang";

export function interpolate(template: string, params?: Record<string, string | number>): string {
  if (!params) return template;
  return template.replace(/\{(\w+)\}/g, (m, k: string) => (k in params ? String(params[k]) : m));
}

export function translate(lang: Lang, key: MessageKey, params?: Record<string, string | number>): string {
  return interpolate(DICTS[lang][key] ?? vi[key], params);
}

const STATUS_KEY: Record<number, MessageKey> = {
  0: "error.network_error",
  400: "error.bad_request",
  401: "error.not_authenticated",
  403: "error.forbidden",
  404: "error.not_found",
  409: "error.conflict",
  413: "error.payload_too_large",
  415: "error.unsupported_media",
  422: "error.unprocessable",
  429: "error.too_many_attempts",
  503: "error.unavailable",
};

/** Mã lỗi máy chủ (`error.code`) có thông điệp riêng dễ hiểu hơn thông điệp theo mã trạng thái (`12.4`). */
const CODE_KEY: Record<string, MessageKey> = {
  checksum_mismatch: "error.code.checksum_mismatch",
  geometry_mismatch: "error.code.geometry_mismatch",
  invalid_manifest: "error.code.invalid_manifest",
  missing_entry: "error.code.missing_entry",
  unexpected_entry: "error.code.unexpected_entry",
  invalid_zip: "error.code.invalid_zip",
  zip_bomb: "error.code.zip_bomb",
  unsupported_format: "error.code.unsupported_format",
  bad_credentials: "error.code.bad_credentials",
  weak_password: "error.code.weak_password",
  invalid_username: "error.code.invalid_username",
  user_exists: "error.code.user_exists",
  last_admin: "error.code.last_admin",
};

/**
 * Thông điệp lỗi hiển thị cho người dùng: theo mã lỗi máy chủ nếu có thông điệp riêng, nếu không theo mã trạng thái
 * (i18n), kèm mã yêu cầu để báo lỗi. Không lặp lại dữ liệu đã gửi.
 */
export function describeError(lang: Lang, e: unknown): string {
  if (e instanceof ApiError) {
    const key = (Object.hasOwn(CODE_KEY, e.code) ? CODE_KEY[e.code] : undefined) ?? STATUS_KEY[e.status];
    const base = key ? translate(lang, key) : translate(lang, "error.generic", { status: e.status });
    return e.requestId ? `${base} (${translate(lang, "error.requestId", { id: e.requestId })})` : base;
  }
  if (e instanceof Error) return e.message;
  return translate(lang, "error.generic", { status: "?" });
}

interface Ctx {
  lang: Lang;
  setLang: (l: Lang) => void;
  t: (key: MessageKey, params?: Record<string, string | number>) => string;
  locale: string;
}

const I18nContext = createContext<Ctx | null>(null);

const listeners = new Set<() => void>();
function subscribeLang(l: () => void): () => void {
  listeners.add(l);
  window.addEventListener("storage", l);
  return () => {
    listeners.delete(l);
    window.removeEventListener("storage", l);
  };
}
function readLang(): Lang {
  const saved = window.localStorage.getItem(STORAGE_KEY);
  return saved === "en" ? "en" : "vi";
}

export function I18nProvider({ children }: { children: ReactNode }) {
  // máy chủ / lần hiển thị đầu luôn là "vi" (mặc định); sau hydrate React đọc lại localStorage
  const lang = useSyncExternalStore(subscribeLang, readLang, () => "vi" as Lang);
  useEffect(() => {
    document.documentElement.lang = lang;
  }, [lang]);

  const setLang = useCallback((l: Lang) => {
    window.localStorage.setItem(STORAGE_KEY, l);
    listeners.forEach((fn) => fn());
  }, []);
  const t = useCallback((key: MessageKey, params?: Record<string, string | number>) => translate(lang, key, params), [lang]);
  const value = useMemo(() => ({ lang, setLang, t, locale: lang === "vi" ? "vi-VN" : "en-US" }), [lang, setLang, t]);
  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
}

export function useI18n(): Ctx {
  const c = useContext(I18nContext);
  if (!c) throw new Error("useI18n phải nằm trong <I18nProvider>");
  return c;
}
