"use client";

import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { api, uploadStudy, type InfoResponse, type Progress } from "@/lib/api/client";
import { fmtBytes } from "@/lib/format";
import { useHydrated } from "@/lib/hydrated";
import { describeError, useI18n } from "@/lib/i18n";
import { WARNINGS_KEY } from "@/lib/study";

type Mode = "ct" | "package";

/** Kiểm tra lựa chọn tệp: đúng 1 tệp, hoặc đúng cặp .mhd + .raw. Trả mã lỗi i18n hoặc null. */
export function checkSelection(files: File[], maxMb: number | null): "upload.errCount" | "upload.errMhd" | "upload.errTooBig" | null {
  if (files.length === 0) return "upload.errCount";
  const names = files.map((f) => f.name.toLowerCase());
  if (files.length === 2) {
    const ok = names.some((n) => n.endsWith(".mhd")) && names.some((n) => n.endsWith(".raw") || n.endsWith(".zraw"));
    if (!ok) return "upload.errMhd";
  } else if (files.length === 1) {
    if (names[0]!.endsWith(".mhd")) return "upload.errMhd";
  } else {
    return "upload.errCount";
  }
  if (maxMb !== null && files.reduce((a, f) => a + f.size, 0) > maxMb * 1024 * 1024) return "upload.errTooBig";
  return null;
}

/** MỘT ô tải lên với hai lựa chọn; luôn gửi tới `POST /studies` (backend tự nhận diện gói `package.json`). */
export function UploadPanel() {
  const { t, lang } = useI18n();
  const router = useRouter();
  const [mode, setMode] = useState<Mode>("ct");
  const [files, setFiles] = useState<File[]>([]);
  const [server, setServer] = useState<InfoResponse | null>(null);
  const [progress, setProgress] = useState<Progress | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [drag, setDrag] = useState(false);
  const hydrated = useHydrated();
  const abortRef = useRef<AbortController | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    api.info().then(setServer, () => undefined);
  }, []);

  const pick = (list: FileList | File[] | null) => {
    setError(null);
    setFiles(list ? Array.from(list) : []);
  };

  const start = async () => {
    const bad = checkSelection(files, server?.limits.max_upload_mb ?? null);
    if (bad) {
      setError(t(bad, { mb: server?.limits.max_upload_mb ?? "?" }));
      return;
    }
    setBusy(true);
    setError(null);
    setProgress({ loaded: 0, total: files.reduce((a, f) => a + f.size, 0) });
    abortRef.current = new AbortController();
    try {
      const created = await uploadStudy(files, setProgress, abortRef.current.signal);
      if (created.warnings?.length) window.sessionStorage.setItem(WARNINGS_KEY(created.study_id), JSON.stringify(created.warnings));
      router.push(`/studies/${created.study_id}`);
    } catch (e) {
      if (!(e instanceof DOMException && e.name === "AbortError")) setError(describeError(lang, e));
      setBusy(false);
      setProgress(null);
    }
  };

  const accept = mode === "ct" ? ".zip,.nii,.gz,.mhd,.raw,.mha" : ".zip";
  const done = progress && progress.total !== null && progress.loaded >= progress.total;
  return (
    <section className="card upload-card" aria-labelledby="upload-h">
      <div className="upload-header">
        <h1 id="upload-h">{t("upload.heading")}</h1>
        <p>{t("upload.intro")}</p>
      </div>
      <div role="radiogroup" aria-label={t("upload.heading")} className="radio-cards">
        {(["ct", "package"] as Mode[]).map((m) => (
          <label key={m} className={`radio-card${mode === m ? " is-on" : ""}`}>
            <span className="radio-card-head">
              <input type="radio" name="mode" value={m} checked={mode === m} onChange={() => setMode(m)} disabled={busy} />
              <span className="radio-title">{t(m === "ct" ? "upload.modeCt" : "upload.modePackage")}</span>
            </span>
            <span className="muted small">{t(m === "ct" ? "upload.hintCt" : "upload.hintPackage")}</span>
          </label>
        ))}
      </div>
      <p className="muted small">{t("upload.autoDetect")}</p>

      <div
        className={`dropzone${drag ? " is-drag" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDrag(true);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDrag(false);
          if (!busy) pick(e.dataTransfer.files);
        }}
      >
        <p className="dropzone-title">{t("upload.drop")}</p>
        <input
          ref={inputRef}
          data-testid="upload-input"
          type="file"
          accept={accept}
          multiple={mode === "ct"}
          disabled={busy || !hydrated}
          aria-label={t("upload.choose")}
          onChange={(e) => pick(e.target.files)}
        />
        {files.length > 0 && (
          <p className="upload-selected" data-testid="upload-selected">
            {t("upload.selected", { names: files.map((f) => `${f.name} (${fmtBytes(f.size)})`).join(", ") })}
          </p>
        )}
      </div>

      {progress && (
        <div className="upload-progress-box" aria-live="polite">
          <progress value={progress.loaded} max={progress.total ?? undefined} data-testid="upload-progress" />
          <p>
            {done
              ? t("upload.processing")
              : t("upload.progress", { loaded: fmtBytes(progress.loaded), total: progress.total ? fmtBytes(progress.total) : "?" })}
          </p>
        </div>
      )}
      {error && (
        <p role="alert" className="notice notice-error" data-testid="upload-error">
          {error}
        </p>
      )}
      <div className="upload-actions">
        <button type="button" className="btn btn-primary" data-testid="upload-start" disabled={busy || files.length === 0} onClick={start}>
          {t("upload.start")}
        </button>
        {busy && (
          <button type="button" className="btn" onClick={() => abortRef.current?.abort()}>
            {t("upload.cancel")}
          </button>
        )}
      </div>

      <div className="upload-meta">
        {server && (
          <p className="muted small">
            {t("upload.limit", { mb: server.limits.max_upload_mb, slices: server.limits.max_slices, ttl: server.limits.session_ttl_min })}
          </p>
        )}
        <p className="muted small">{t("upload.privacy")}</p>
      </div>
    </section>
  );
}
