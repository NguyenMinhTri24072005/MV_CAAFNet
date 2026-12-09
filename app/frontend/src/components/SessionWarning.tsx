"use client";

import { useEffect, useState } from "react";
import { formatCountdown, sessionClock, shouldWarn } from "@/lib/session";
import { useI18n } from "@/lib/i18n";
import { useStudy } from "@/lib/study";
import { PackageDownload } from "./PackageDownload";

/** Cảnh báo 5 phút trước khi hết phiên (Y18), kèm nút tải gói kết quả và gia hạn. Không tự gia hạn ngầm. */
export function SessionWarning() {
  const { t } = useI18n();
  const { extendSession, expired } = useStudy();
  const [remaining, setRemaining] = useState<number | null>(null);

  useEffect(() => {
    const tick = () => setRemaining(sessionClock.remaining());
    tick();
    const unsub = sessionClock.subscribe(tick);
    const id = window.setInterval(tick, 1000);
    return () => {
      unsub();
      window.clearInterval(id);
    };
  }, []);

  if (expired || (remaining !== null && remaining <= 0)) return null; // trang hiển thị màn hình hết phiên riêng
  if (remaining === null || !shouldWarn(remaining)) return null;
  return (
    <div className="session-warning" role="alert" data-testid="session-warning">
      <span>{t("session.warnText", { t: formatCountdown(remaining) })}</span>
      <button type="button" className="btn btn-sm" onClick={() => void extendSession()}>
        {t("session.extend")}
      </button>
      <PackageDownload className="btn-sm" />
    </div>
  );
}
