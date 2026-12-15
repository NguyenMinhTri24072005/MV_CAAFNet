"use client";

import Link from "next/link";
import { useParams, usePathname, useRouter } from "next/navigation";
import { useEffect, type ReactNode } from "react";
import { useI18n } from "@/lib/i18n";
import { StudyProvider, useStudy } from "@/lib/study";
import { fmt } from "@/lib/format";
import { SessionWarning } from "./SessionWarning";

function NoticeBar() {
  const { notice, clearNotice } = useStudy();
  const { t } = useI18n();
  useEffect(() => {
    if (!notice || notice.kind === "error") return;
    const id = window.setTimeout(clearNotice, 6000);
    return () => window.clearTimeout(id);
  }, [notice, clearNotice]);
  if (!notice) return null;
  return (
    <div className={`notice notice-${notice.kind}`} role={notice.kind === "error" ? "alert" : "status"} data-testid="notice" data-kind={notice.kind}>
      <span>{notice.text}</span>
      <button type="button" className="btn btn-sm" onClick={clearNotice} aria-label={t("dialog.ok")}>
        ×
      </button>
    </div>
  );
}

function ShellInner({ children }: { children: ReactNode }) {
  const { t } = useI18n();
  const router = useRouter();
  const pathname = usePathname();
  const { studyId, info, warnings, loadError, expired, deleteStudy, anyDirty } = useStudy();

  if (expired || (loadError && !info)) {
    return (
      <main className="page" data-testid="study-expired">
        <section className="card">
          <p role="alert">{expired ? t("study.expired") : loadError}</p>
          <Link className="btn btn-primary" href="/">
            {t("study.backToUpload")}
          </Link>
        </section>
      </main>
    );
  }
  if (!info) return <main className="page"><p>{t("study.loading")}</p></main>;

  const base = `/studies/${studyId}`;
  const onResults = pathname.endsWith("/results");
  const [nz, ny, nx] = info.shape_zyx;
  const [sz, sy, sx] = info.spacing_zyx_mm;
  return (
    <main className="page page-study">
      <div className="study-bar">
        <div className="study-bar-meta">
          <span className="badge" data-testid="study-kind" data-kind={info.kind}>{info.kind === "package" ? t("study.kindPackage") : t("study.kindCt")}</span>
          <span className="muted small mono" data-testid="study-shape">
            {t("study.shape", { nz: nz ?? 0, ny: ny ?? 0, nx: nx ?? 0, sz: fmt(sz, 2), sy: fmt(sy, 2), sx: fmt(sx, 2) })}
          </span>
        </div>
        <nav className="study-nav" aria-label={t("study.results")}>
          <div className="seg-tabs">
            <Link className="btn btn-sm" aria-current={!onResults ? "page" : undefined} href={base}>
              {t("study.viewer")}
            </Link>
            <Link className="btn btn-sm" aria-current={onResults ? "page" : undefined} href={`${base}/results`} data-testid="nav-results">
              {t("study.results")}
            </Link>
          </div>
          <Link className="btn btn-sm btn-ghost" href="/">
            {t("study.newUpload")}
          </Link>
          <button
            type="button"
            className="btn btn-sm btn-danger"
            data-testid="delete-study"
            onClick={async () => {
              if (!window.confirm(t("study.deleteConfirm"))) return;
              await deleteStudy();
              router.push("/");
            }}
          >
            {t("study.deleteSession")}
          </button>
        </nav>
      </div>
      {info.domain_warnings && info.domain_warnings.length > 0 && (
        <p className="warn-banner" data-testid="domain-warnings">{t("study.domainWarnings", { list: info.domain_warnings.join(", ") })}</p>
      )}
      {warnings.length > 0 && (
        <p className="warn-banner" role="status" data-testid="package-warnings">{t("study.warnings", { list: warnings.join(", ") })}</p>
      )}
      <SessionWarning />
      <NoticeBar />
      {anyDirty && <span className="visually-hidden" data-testid="any-dirty" />}
      {children}
    </main>
  );
}

export function StudyShell({ children }: { children: ReactNode }) {
  const { id } = useParams<{ id: string }>();
  return (
    <StudyProvider studyId={id}>
      <ShellInner>{children}</ShellInner>
    </StudyProvider>
  );
}
