"use client";

import { useRef, useState } from "react";
import { api, downloadWithProgress, saveBlob, type Progress } from "@/lib/api/client";
import { fmtBytes } from "@/lib/format";
import { describeError, useI18n } from "@/lib/i18n";
import { useStudy } from "@/lib/study";
import { Modal } from "./Modal";

/**
 * Nút "Tải gói kết quả (CT + mặt nạ)" kèm thông báo trách nhiệm lưu trữ (SPECS §12.3, Y14) và tiến độ tải xuống.
 * Gói chỉ chứa bản ĐÃ LƯU trên server → nếu có thay đổi chưa lưu thì hỏi lưu trước.
 */
export function PackageDownload({ className }: { className?: string }) {
  const { t, lang } = useI18n();
  const { studyId, anyDirty, saveAll, setNotice } = useStudy();
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<Progress | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const download = async (saveFirst: boolean) => {
    setBusy(true);
    try {
      if (saveFirst && !(await saveAll())) {
        setBusy(false);
        return;
      }
      abortRef.current = new AbortController();
      const { blob, filename } = await downloadWithProgress(api.packageUrl(studyId), setProgress, abortRef.current.signal);
      saveBlob(blob, filename);
      setNotice("success", t("export.done", { name: filename }));
      setOpen(false);
    } catch (e) {
      if (!(e instanceof DOMException && e.name === "AbortError")) setNotice("error", describeError(lang, e));
    } finally {
      setBusy(false);
      setProgress(null);
    }
  };

  const close = () => {
    abortRef.current?.abort();
    setOpen(false);
  };

  return (
    <>
      <button type="button" className={`btn btn-primary ${className ?? ""}`} data-testid="package-open" onClick={() => setOpen(true)}>
        {t("export.package")}
      </button>
      {open && (
        <Modal title={t("export.packageNoticeTitle")} onClose={close} testId="package-dialog">
          <p data-testid="package-notice">{t("export.packageNotice")}</p>
          {anyDirty && (
            <p className="warn-text" role="alert" data-testid="package-dirty">
              {t("export.packageDirty")}
            </p>
          )}
          {progress && (
            <div className="upload-progress-box" aria-live="polite">
              <progress value={progress.loaded} max={progress.total ?? undefined} data-testid="package-progress" />
              <p>{t("export.downloading", { loaded: fmtBytes(progress.loaded), total: progress.total ? fmtBytes(progress.total) : "?" })}</p>
            </div>
          )}
          <div className="modal-actions">
            {anyDirty && (
              <button type="button" className="btn btn-primary" disabled={busy} data-testid="package-save-download" onClick={() => download(true)}>
                {t("export.saveThenDownload")}
              </button>
            )}
            <button type="button" className={anyDirty ? "btn" : "btn btn-primary"} disabled={busy} data-testid="package-confirm" onClick={() => download(false)}>
              {anyDirty ? t("export.downloadAnyway") : t("dialog.confirm")}
            </button>
            <button type="button" className="btn btn-ghost" onClick={close}>
              {t("export.cancel")}
            </button>
          </div>
        </Modal>
      )}
    </>
  );
}
