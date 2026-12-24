"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { api, type InfoResponse } from "@/lib/api/client";
import { useAuth } from "@/lib/auth";
import { useI18n, type Lang } from "@/lib/i18n";
import { modelCardUrl, modelDisplayName } from "@/lib/modelName";
import { AccountMenu } from "./AccountMenu";

/** Tên đọc được của mô hình (rê chuột để xem mã gốc) kèm liên kết model card; dùng cho cả bộ phân đoạn và bộ phát hiện. */
export function ModelRef({ model, testId = "model-id" }: { model: string | null | undefined; testId?: string }) {
  const { t } = useI18n();
  if (!model) return <span>—</span>;
  const url = modelCardUrl(model);
  return (
    <span className="model-ref">
      <span data-testid={testId} data-model={model} title={model}>{modelDisplayName(model)}</span>
      {url && (
        <>
          {" "}
          <a href={url} target="_blank" rel="noreferrer">
            {t("banner.modelCard")}
          </a>
        </>
      )}
    </span>
  );
}

function LangSwitch() {
  const { lang, setLang, t } = useI18n();
  return (
    <div className="lang-switch" role="group" aria-label={t("lang.label")}>
      {(["vi", "en"] as Lang[]).map((l) => (
        <button key={l} type="button" className="btn btn-sm" aria-pressed={lang === l} onClick={() => setLang(l)}>
          {l.toUpperCase()}
        </button>
      ))}
    </div>
  );
}

/** Banner luôn hiển thị (SPECS §12.3) + tên ứng dụng, mô hình đang dùng và chuyển ngôn ngữ. */
export function ResearchBanner() {
  const { t } = useI18n();
  const { status } = useAuth();
  const ready = status === "in" || status === "off"; // chưa đăng nhập thì /info trả 401
  const [info, setInfo] = useState<InfoResponse | null>(null);
  useEffect(() => {
    if (ready) api.info().then(setInfo, () => undefined);
  }, [ready]);
  return (
    <header className="topbar">
      <div className="research-banner" role="note" data-testid="research-banner">
        {t("banner.research")}
      </div>
      <div className="topbar-row">
        <Link href="/" className="brand">
          <span className="brand-mark" aria-hidden="true" />
          caafseg
        </Link>
        <span className="topbar-sep" aria-hidden="true" />
        <div className="topbar-model">
          {info?.model ? (
            <>
              <span>{t("banner.model", { model: "" })}</span>
              <ModelRef model={info.model} />
            </>
          ) : info ? (
            <span className="warn-text">{t("banner.noModel")}</span>
          ) : null}
        </div>
        <AccountMenu />
        <LangSwitch />
      </div>
    </header>
  );
}
