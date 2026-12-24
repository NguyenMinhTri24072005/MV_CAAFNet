"use client";

/**
 * Khối "Gợi ý nốt tự động (AI)" — luồng 2 bước có bác sĩ duyệt (SPECS §16.3, OPEN_ISSUES `Z11`):
 *  1. "Quét gợi ý nốt" → `POST .../detect` (đồng hồ đếm giây, "Hủy" bằng `AbortController`); KHÔNG đụng tới phân đoạn nào.
 *  2. Chọn một gợi ý → trình xem nhảy tới lát `z`, vòng tròn nét đứt đánh dấu tâm; "Phân đoạn điểm này" →
 *     `POST .../segmentations` với `seed_source: "auto_detect"` + `detector_model`.
 * Nút quét tự tắt kèm chú thích khi máy chủ báo `detector_available === false` (`Z9`). Dòng lưu ý cố định luôn hiện.
 * Thị giác: chữ + số `tabular-nums` + badge phẳng, không icon.
 */
import { useEffect, useState, useSyncExternalStore } from "react";
import { ApiError } from "@/lib/api/client";
import { describeError, useI18n } from "@/lib/i18n";
import {
  detectAvailability,
  detectErrorKey,
  flagKey,
  formatElapsed,
  scorePercent,
  seedRequest,
  sliderRange,
  type DetectCandidate,
} from "@/lib/detect";
import { useStudy } from "@/lib/study";
import { ModelRef } from "./ResearchBanner";

interface Props {
  /** chọn gợi ý → nhảy tới lát + đưa tâm vào khung nhìn */
  onFocus: (c: DetectCandidate) => void;
  /** bundle phân đoạn đang chọn ở thanh công cụ ("" = production) */
  segModel: string;
}

function useNow(active: boolean): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return;
    const id = window.setInterval(() => setNow(Date.now()), 250);
    return () => window.clearInterval(id);
  }, [active]);
  return now;
}

export function DetectPanel({ onFocus, segModel }: Props) {
  const { t, lang } = useI18n();
  const { server, detect, runDetect, runAi, busyAi } = useStudy();
  const st = useSyncExternalStore(detect.subscribe, detect.getState, detect.getState);
  const running = st.status === "running";
  const now = useNow(running);
  const avail = detectAvailability(server);
  const result = st.result;
  const visible = detect.visible();
  const selected = detect.selected();
  const range = sliderRange(result);
  // có máy GPU để mượn (SPECS §21.6): "remote" = đang dùng được, "remote_down" = tạm chạy tại chỗ
  const gpu = server?.compute && server.compute !== "local" ? server.compute : null;
  const pct = scorePercent(st.minScore);

  const errText = st.status === "error" ? (() => {
    const k = detectErrorKey(st.error);
    return k ? t(k) : describeError(lang, st.error);
  })() : null;

  const pick = (c: DetectCandidate) => {
    detect.select(c.cid);
    onFocus(c);
  };

  const segmentSelected = async () => {
    if (!selected || !result) return;
    const body = seedRequest(selected, result.detector_model, { model: segModel || null });
    await runAi(body.click, { model: body.model ?? null, seedSource: "auto_detect", detectorModel: body.detector_model ?? null });
  };

  return (
    <section className="detect-box" aria-labelledby="detect-heading" data-testid="detect-panel" data-status={st.status}>
      <div className="panel-head">
        <h2 id="detect-heading">{t("detect.heading")}</h2>
        {result && <span className="badge mono" data-testid="detect-count">{visible.length}</span>}
      </div>
      <p className="muted small">{t("detect.intro")}</p>

      <div className="detect-actions">
        <button
          type="button"
          className="btn btn-primary btn-sm"
          data-testid="detect-run"
          disabled={!avail.enabled || running}
          aria-describedby={!avail.enabled ? "detect-unavailable" : undefined}
          onClick={() => void runDetect()}
        >
          {result ? t("detect.rescan") : t("detect.run")}
        </button>
        {running && (
          <button type="button" className="btn btn-sm" data-testid="detect-cancel" onClick={() => detect.cancel()}>
            {t("detect.cancel")}
          </button>
        )}
      </div>
      {!avail.enabled && (
        <p className="muted small" id="detect-unavailable" data-testid="detect-unavailable" data-reason={avail.reason}>
          {avail.reason === "checking" ? t("detect.checking") : t("detect.unavailable")}
        </p>
      )}
      {server?.detector_model && (
        <p className="seg-meta-line">
          <span>{t("detect.model")}:</span> <ModelRef model={server.detector_model} testId="detector-model" />
        </p>
      )}

      {gpu && (
        <p className="muted small" role="status" data-testid="compute-status" data-compute={gpu}>
          {t(gpu === "remote" ? "detect.gpuOn" : "detect.gpuOff")}
        </p>
      )}

      {running && (
        <div className="detect-status" role="status" aria-live="polite" data-testid="detect-running">
          <span>{t("detect.running")}</span>
          <span className="mono detect-elapsed" data-testid="detect-elapsed">
            {formatElapsed(now - (st.startedAt ?? now))}
          </span>
          <span className="muted small detect-status-hint">{t(gpu === "remote" ? "detect.runningHintGpu" : "detect.runningHint")}</span>
        </div>
      )}
      {st.status === "cancelled" && (
        <p className="muted small" role="status" data-testid="detect-cancelled">{t("detect.cancelled")}</p>
      )}
      {errText && (
        <p role="alert" className="detect-error" data-testid="detect-error" data-code={st.error instanceof ApiError ? st.error.code : ""}>
          {errText}
        </p>
      )}

      {result && (
        <>
          <p className="muted small mono" data-testid="detect-summary">
            {t("detect.summary", { n: visible.length, total: result.candidates.length, s: result.elapsed_s.toFixed(1), w: result.n_windows })}
            {gpu && ` · ${t(result.ran_on === "remote" ? "detect.ranOnGpu" : "detect.ranOnServer")}`}
          </p>
          {result.flags.length > 0 && (
            <ul className="detect-flags" data-testid="detect-flags">
              {result.flags.map((f) => (
                <li key={f} data-flag={f}>{t(flagKey(f), { flag: f })}</li>
              ))}
            </ul>
          )}
          <div className="detect-filter">
            <label className="opacity-control" htmlFor="detect-min-score">
              <span>{t("detect.minScore")}</span>
              <input
                id="detect-min-score"
                type="range"
                data-testid="detect-min-score"
                min={range.min}
                max={range.max}
                step={range.step}
                value={st.minScore}
                onChange={(e) => detect.setMinScore(Number(e.target.value))}
              />
              <output className="mono" data-testid="detect-min-score-value">{t("detect.minScoreValue", { pct })}</output>
            </label>
            <label className="check">
              <input
                type="checkbox"
                data-testid="detect-show-markers"
                checked={st.showMarkers}
                onChange={(e) => detect.setShowMarkers(e.target.checked)}
              />
              {t("detect.showMarkers")}
            </label>
          </div>

          {visible.length === 0 ? (
            <p className="muted small" data-testid="detect-empty">{t("detect.none", { pct })}</p>
          ) : (
            <div className="detect-table" role="listbox" aria-label={t("detect.listLabel")} data-testid="detect-list">
              <div className="detect-row detect-row-head" aria-hidden="true">
                <span>{t("detect.colRank")}</span>
                <span>{t("detect.colZ")}</span>
                <span>{t("detect.colDiam")}</span>
                <span>{t("detect.colScore")}</span>
              </div>
              {visible.map((c) => {
                const [z, y, x] = c.zyx;
                const isSel = c.cid === st.selectedCid;
                return (
                  <button
                    key={c.cid}
                    type="button"
                    role="option"
                    aria-selected={isSel}
                    className={`detect-row${isSel ? " is-selected" : ""}`}
                    data-testid="detect-item"
                    data-cid={c.cid}
                    data-zyx={`${z},${y},${x}`}
                    aria-label={t("detect.itemLabel", { rank: c.cid, z: z ?? 0, d: c.diameter_mm.toFixed(1), pct: scorePercent(c.score) })}
                    onClick={() => pick(c)}
                  >
                    <span className="mono">#{c.cid}</span>
                    <span className="mono">{z}</span>
                    <span className="mono">{c.diameter_mm.toFixed(1)}</span>
                    <span className="mono">{scorePercent(c.score)}%</span>
                  </button>
                );
              })}
            </div>
          )}

          {selected && (
            <p className="muted small mono" data-testid="detect-selected">
              {t("detect.selected", {
                rank: selected.cid,
                z: selected.zyx[0] ?? 0, y: selected.zyx[1] ?? 0, x: selected.zyx[2] ?? 0,
              })}
            </p>
          )}
          <button
            type="button"
            className="btn btn-sm btn-block"
            data-testid="detect-segment"
            disabled={!selected || busyAi}
            onClick={() => void segmentSelected()}
          >
            {t("detect.segment")}
          </button>
          <p className="muted small">{t("detect.segmentHint")}</p>
        </>
      )}

      <p className="detect-disclaimer" data-testid="detect-disclaimer">{t("detect.disclaimer")}</p>
    </section>
  );
}
