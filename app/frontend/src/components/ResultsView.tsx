"use client";

import Link from "next/link";
import { api } from "@/lib/api/client";
import { fmtTime } from "@/lib/format";
import { useI18n } from "@/lib/i18n";
import { DRAFT_KEY, useStudy } from "@/lib/study";
import { AiVsEdited, FlagList, MeasureTable, OriginBadge } from "./MeasureTable";
import { PackageDownload } from "./PackageDownload";

/** Trang Kết quả: bảng số đo, nguồn gốc, cờ cảnh báo, ghi chú của mọi phân đoạn đã lưu + xuất kết quả. */
export function ResultsView() {
  const { t, locale } = useI18n();
  const { studyId, segs, isDirty } = useStudy();
  const saved = segs.filter((s) => s.key !== DRAFT_KEY && s.summary);
  return (
    <div className="results" data-testid="results">
      <div className="results-header">
        <h1>{t("study.results")}</h1>
        <div className="row">
          <Link className="btn btn-sm" href={`/studies/${studyId}`}>{t("study.viewer")}</Link>
          <PackageDownload className="btn-sm" />
        </div>
      </div>
      {segs.some(isDirty) && <p className="warn-banner">{t("edit.unsavedMeasures")}</p>}
      {saved.length === 0 && <p className="muted">{t("seg.none")}</p>}
      <div className="results-grid">
        {saved.map((s) => {
          const sum = s.summary!;
          return (
            <article key={s.key} className="card result-card" data-testid="result-card" data-sid={sum.sid}>
              <header className="seg-detail-head">
                <h2>{sum.sid}</h2>
                <OriginBadge seg={sum} />
              </header>
              <AiVsEdited seg={sum} />
              <p className="muted small mono">{t("seg.revision", { rev: sum.revision })} · {fmtTime(sum.edited_at ?? sum.created_at, locale)}</p>
              <MeasureTable seg={sum} />
              <FlagList flags={sum.flags} measurements={sum.measurements} />
              {sum.note && (
                <p className="result-note-box" data-testid="result-note"><strong>{t("seg.note")}:</strong> {sum.note}</p>
              )}
              <div className="export-links small">
                <span className="muted">{t("export.heading")}:</span>
                <a className="export-pill" href={api.exportUrl(studyId, sum.sid, "nifti")} download>{t("export.nifti")}</a>
                <a className="export-pill" href={api.exportUrl(studyId, sum.sid, "json")} download>{t("export.json")}</a>
                <a className="export-pill" href={api.exportUrl(studyId, sum.sid, "png")} download>{t("export.png")}</a>
              </div>
              <p className="muted small">{t("measure.disclaimer")}</p>
            </article>
          );
        })}
      </div>
    </div>
  );
}
