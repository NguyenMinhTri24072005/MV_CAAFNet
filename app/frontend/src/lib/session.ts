/** Đồng hồ phiên (SPECS §12.2 / Y18): header `X-Session-Expires-At` trên mọi response gắn với ca; cảnh báo 5 phút trước khi hết hạn. */

export const WARN_BEFORE_MS = 5 * 60_000;

/** Chuỗi UTC của server (có thể thiếu hậu tố múi giờ) → mili giây epoch; `NaN` nếu sai dạng. */
export function parseExpires(value: string): number {
  const hasTz = /(Z|[+-]\d{2}:?\d{2})$/i.test(value.trim());
  return Date.parse(hasTz ? value : `${value.trim()}Z`);
}

export function remainingMs(expiresAtMs: number, nowMs: number, serverOffsetMs = 0): number {
  return expiresAtMs - (nowMs + serverOffsetMs);
}

export function shouldWarn(remaining: number, warnBeforeMs = WARN_BEFORE_MS): boolean {
  return Number.isFinite(remaining) && remaining <= warnBeforeMs;
}

export function formatCountdown(ms: number): string {
  const s = Math.max(0, Math.ceil(ms / 1000));
  const mm = Math.floor(s / 60);
  const ss = s % 60;
  return `${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")}`;
}

type Listener = () => void;

/** Lưu hạn phiên gần nhất do server báo (cập nhật sau mỗi response) và độ lệch đồng hồ client–server. */
class SessionClock {
  expiresAtMs: number | null = null;
  serverOffsetMs = 0;
  private listeners = new Set<Listener>();

  update(expiresAt: string | null, dateHeader: string | null): void {
    if (dateHeader) {
      const server = Date.parse(dateHeader);
      if (Number.isFinite(server)) this.serverOffsetMs = server - Date.now();
    }
    if (expiresAt) {
      const ms = parseExpires(expiresAt);
      if (Number.isFinite(ms)) this.expiresAtMs = ms;
    }
    this.listeners.forEach((l) => l());
  }

  reset(): void {
    this.expiresAtMs = null;
    this.listeners.forEach((l) => l());
  }

  subscribe(l: Listener): () => void {
    this.listeners.add(l);
    return () => this.listeners.delete(l);
  }

  remaining(nowMs = Date.now()): number | null {
    return this.expiresAtMs === null ? null : remainingMs(this.expiresAtMs, nowMs, this.serverOffsetMs);
  }
}

export const sessionClock = new SessionClock();
