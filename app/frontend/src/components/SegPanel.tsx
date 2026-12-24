"use client";

import { useRef, type ReactNode } from "react";
import { useI18n } from "@/lib/i18n";
import { api } from "@/lib/api/client";
import { DRAFT_KEY, useStudy, type SegState } from "@/lib/study";
import { NOTE_MAX } from "@/lib/viewer/save";
import { AiVsEdited, FlagList, MeasureTable, OriginBadge } from "./MeasureTable";
import { ModelRef } from "./ResearchBanner";
import { PackageDownload } from "./PackageDownload";

/** Chi tiết phân đoạn đang chọn: nguồn gốc, số đo, cờ, ghi chú, lớp AI gốc, lưu / xóa, xuất lẻ. */
function SegDetail({ seg, onJump }: { seg: SegState; onJump: (z: number) => void }) {
  const { t } = useI18n();
  const { studyId, setNote, saveSeg, deleteSeg, toggleAiRaw, setAiRawColor, isDirty } = useStudy();
  const sum = seg.summary;
  const dirty = isDirty(seg);
  const draft = seg.key === DRAFT_KEY;
  return (
    <div className="seg-detail" data-testid="seg-detail" data-sid={seg.key}>
      <div className="seg-detail-head">
        <h3>{draft ? t("seg.draft") : seg.key}</h3>
        <span className={`badge ${dirty ? "badge-warn" : "badge-ok"}`} data-testid="dirty-badge" data-dirty={dirty ? "1" : "0"}>
          {dirty ? t("edit.unsaved") : t("edit.saved")}
        </span>
      </div>

      {sum ? (
        <>
          <OriginBadge seg={sum} />
          {sum.origin === "ai_edited" && <p className="muted small">{t("origin.note")}</p>}
          <AiVsEdited seg={sum} />
          {sum.seed_source === "auto_detect" && sum.detector_model && (
            <p className="seg-meta-line">
              <span>{t("detect.model")}:</span> <ModelRef model={sum.detector_model} testId="seed-detector-model" />
            </p>
          )}
          <p className="seg-meta-line">
            <span>{t("seg.model")}:</span> <ModelRef model={sum.model} /> <span>·</span> <span className="mono">{t("seg.revision", { rev: sum.revision })}</span>
          </p>
          {dirty && <p className="warn-banner" data-testid="unsaved-measures">{t("edit.unsavedMeasures")}</p>}
          <MeasureTable seg={sum} />
          <p className="muted small">{t("measure.disclaimer")}</p>
          <FlagList flags={sum.flags} measurements={sum.measurements} />
          {sum.measurements.max_area_z !== null && sum.measurements.max_area_z !== undefined && (
            <button type="button" className="btn btn-sm btn-block" onClick={() => onJump(sum.measurements.max_area_z as number)}>
              {t("seg.jump")}
            </button>
          )}
        </>
      ) : (
        <p className="muted small">{t("origin.manual")}</p>
      )}

      <div className="field">
        <div className="note-meta">
          <label htmlFor="seg-note">{t("seg.note")}</label>
          <span className="muted small mono">{t("seg.noteCount", { n: seg.note.length, max: NOTE_MAX })}</span>
        </div>
        <p className="muted small" id="note-reminder" data-testid="note-reminder">{t("seg.noteReminder")}</p>
        <textarea
          id="seg-note"
          data-testid="seg-note"
          aria-describedby="note-reminder"
          maxLength={NOTE_MAX}
          rows={3}
          value={seg.note}
          onChange={(e) => setNote(seg.key, e.target.value)}
        />
      </div>

      {sum?.has_ai_raw && (
        <div className="field ai-raw-box" data-testid="ai-raw-controls">
          <div className="ai-raw-row">
            <label className="check">
              <input type="checkbox" data-testid="ai-raw-toggle" checked={seg.aiRaw.show} onChange={(e) => void toggleAiRaw(seg.key, e.target.checked)} />
              {t("seg.aiRaw")}
            </label>
            <input type="color" aria-label={t("seg.aiRawColor")} value={seg.aiRaw.color} onChange={(e) => setAiRawColor(seg.key, e.target.value)} />
          </div>
          <span className="muted small">{t("seg.aiRawHint")}</span>
        </div>
      )}

      <div className="save-row">
        <button type="button" className="btn btn-primary" data-testid="save-seg" disabled={!dirty || seg.saving} onClick={() => void saveSeg(seg.key)}>
          {seg.saving ? t("edit.saving") : t("edit.save")}
        </button>
        <button
          type="button"
          className="btn btn-danger"
          data-testid="delete-seg"
          onClick={() => {
            if (draft && !dirty) return void deleteSeg(seg.key);
            if (window.confirm(t("seg.deleteConfirm", { sid: draft ? t("seg.draft") : seg.key }))) void deleteSeg(seg.key);
          }}
        >
          {t("seg.delete")}
        </button>
      </div>

      {!draft && (
        <div className="export-links small">
          <span className="muted">{t("export.heading")}:</span>
          <a className="export-pill" href={api.exportUrl(studyId, seg.key, "nifti")} download data-testid="export-nifti">{t("export.nifti")}</a>
          <a className="export-pill" href={api.exportUrl(studyId, seg.key, "json")} download data-testid="export-json">{t("export.json")}</a>
          <a className="export-pill" href={api.exportUrl(studyId, seg.key, "png")} download data-testid="export-png">{t("export.png")}</a>
        </div>
      )}
    </div>
  );
}

/** `top`: khối đặt đầu cột phải (gợi ý nốt tự động, SPECS §16.3). */
export function SegPanel({ onJump, top }: { onJump: (z: number) => void; top?: ReactNode }) {
  const { t } = useI18n();
  const { segs, selectedKey, selected, select, setVisible, setColor, newDraft, isDirty, importMask } = useStudy();
  const maskInput = useRef<HTMLInputElement>(null);
  return (
    <aside className="panel" aria-label={t("seg.heading")}>
      {top}
      <div className="panel-head">
        <h2>{t("seg.heading")}</h2>
        {segs.length > 0 && <span className="badge mono">{segs.length}</span>}
      </div>
      {segs.length === 0 ? (
        <p className="muted small" data-testid="seg-empty">{t("seg.none")}</p>
      ) : (
        <ul className="seg-list" data-testid="seg-list">
          {segs.map((s) => (
            <li key={s.key} className={s.key === selectedKey ? "is-selected" : ""} data-sid={s.key} data-testid="seg-item">
              <input
                type="checkbox"
                aria-label={`${t("seg.visible")} ${s.key === DRAFT_KEY ? t("seg.draft") : s.key}`}
                checked={s.visible}
                onChange={(e) => setVisible(s.key, e.target.checked)}
              />
              <input type="color" aria-label={t("seg.color")} value={s.color} onChange={(e) => setColor(s.key, e.target.value)} />
              <button type="button" className="seg-select" aria-pressed={s.key === selectedKey} onClick={() => select(s.key)}>
                <strong>{s.key === DRAFT_KEY ? t("seg.draft") : s.key}</strong>
                {s.summary && <span className="muted small">{t(`origin.${s.summary.origin}`)}</span>}
                {s.summary?.seed_source === "auto_detect" && <span className="muted small" data-testid="seg-item-seed">· {t("seed.auto_detect")}</span>}
                {isDirty(s) && <span className="dot-unsaved" title={t("edit.unsaved")} aria-label={t("edit.unsaved")} />}
              </button>
            </li>
          ))}
        </ul>
      )}
      <div className="seg-actions-stack">
        <button type="button" className="btn btn-sm btn-block" data-testid="new-manual" onClick={newDraft}>
          {t("seg.newManual")}
        </button>
        {/* nạp mặt nạ NIfTI rời (SPECS §12.2 `segmentations/import`, `12.6`): phải cùng hình học với CT đang mở */}
        <button type="button" className="btn btn-sm btn-block" data-testid="import-mask" onClick={() => maskInput.current?.click()}>
          {t("seg.importMask")}
        </button>
      </div>
      <input
        ref={maskInput}
        type="file"
        hidden
        accept=".nii,.nii.gz,.gz"
        data-testid="import-mask-input"
        onChange={(e) => {
          const f = e.target.files?.[0];
          e.target.value = "";
          if (f) void importMask(f);
        }}
      />
      <p className="muted small">{t("seg.importHint")}</p>
      {selected && <SegDetail seg={selected} onJump={onJump} />}
      <hr />
      <PackageDownload className="btn-block" />
    </aside>
  );
}
