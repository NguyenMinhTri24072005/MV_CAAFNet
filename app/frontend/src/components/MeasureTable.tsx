"use client";

import { fmt } from "@/lib/format";
import { useI18n, type MessageKey } from "@/lib/i18n";
import type { Measurements, SegmentationSummary } from "@/lib/api/client";
import { modelDisplayName } from "@/lib/modelName";
import { ModelRef } from "./ResearchBanner";

type OriginSeg = Pick<SegmentationSummary, "origin" | "source" | "provenance_verified"> &
  Partial<Pick<SegmentationSummary, "seed_source" | "detector_model">>;

/** Nhãn gọn nguồn điểm khởi tạo của mặt nạ AI (`Z11`): bác sĩ chấm (`manual_click`) hay gợi ý tự động (`auto_detect`). */
export function SeedBadge({ seg }: { seg: Partial<Pick<SegmentationSummary, "seed_source" | "detector_model">> }) {
  const { t } = useI18n();
  if (!seg.seed_source) return null;
  return (
    <span
      className={`badge badge-seed badge-seed-${seg.seed_source}`}
      data-testid="seed-source-badge"
      data-seed-source={seg.seed_source}
      data-detector-model={seg.detector_model ?? ""}
      title={seg.detector_model ? t("seed.detector", { model: `${modelDisplayName(seg.detector_model)} (${seg.detector_model})` }) : undefined}
    >
      {t(`seed.${seg.seed_source}`)}
    </span>
  );
}

export function OriginBadge({ seg }: { seg: OriginSeg }) {
  const { t } = useI18n();
  const label = seg.source === "external_import" ? `${t(`origin.${seg.origin}` as MessageKey)} · ${t("origin.external")}` : t(`origin.${seg.origin}` as MessageKey);
  return (
    <span className="origin">
      <span className={`badge badge-${seg.origin}`} data-testid="origin-badge" data-origin={seg.origin}>
        {label}
      </span>
      {!seg.provenance_verified && (
        <span className="badge badge-unverified" data-testid="unverified-label">
          {t("origin.unverified")}
        </span>
      )}
      <SeedBadge seg={seg} />
    </span>
  );
}

const KNOWN_FLAGS = new Set([
  "touches_patch_border",
  "max_half_extent_reached",
  "out_of_domain:spacing",
  "out_of_domain:slice_thickness",
  "out_of_domain:diameter",
  "measurement_mismatch",
]);

export function FlagList({ flags, measurements }: { flags: string[]; measurements: Measurements }) {
  const { t } = useI18n();
  const items = [...flags];
  const hasAny = items.length > 0 || measurements.touches_image_border;
  return (
    <div className={`flags${hasAny ? " has-flags" : ""}`} data-testid="flag-list">
      <h4>{t("flag.heading")}</h4>
      {!hasAny ? (
        <p className="muted">{t("flag.none")}</p>
      ) : (
        <ul>
          {items.map((f) => {
            const text = KNOWN_FLAGS.has(f) ? t(`flag.${f}` as MessageKey) : t("flag.unknown", { flag: f });
            return (
              <li key={f} className={f === "measurement_mismatch" ? "flag-strong" : ""} data-flag={f}>
                {text}
              </li>
            );
          })}
          {measurements.touches_image_border && <li data-flag="touches_image_border">{t("flag.touchesBorder")}</li>}
        </ul>
      )}
    </div>
  );
}

/** Bảng số đo của một phân đoạn; số liệu luôn từ server (nguồn sự thật). */
export function MeasureTable({ seg }: { seg: SegmentationSummary }) {
  const { t } = useI18n();
  const m = seg.measurements;
  const rows: Array<[string, string, string]> = [
    ["model", t("measure.model"), ""],
    ["n_slices", t("measure.slices"), String(m.n_slices)],
    ["z_range", t("measure.zRange"), m.z_range ? `${m.z_range[0]}–${m.z_range[1]}` : "—"],
    ["volume_mm3", t("measure.volume"), fmt(m.volume_mm3, 1, "mm³")],
    ["diam_3d_mm", t("measure.diam3d"), fmt(m.diam_3d_mm, 1, "mm")],
    ["diam_2d_max_mm", t("measure.diam2d"), fmt(m.diam_2d_max_mm, 1, "mm")],
    ["long_axis_mm", t("measure.longAxis"), fmt(m.long_axis_mm, 1, "mm")],
    ["short_axis_mm", t("measure.shortAxis"), fmt(m.short_axis_mm, 1, "mm")],
    ["hu_mean", t("measure.hu"), `${fmt(m.hu_mean, 1)} ± ${fmt(m.hu_std, 1)}`],
    ["hu_range", t("measure.huRange"), `${fmt(m.hu_min, 0)} / ${fmt(m.hu_max, 0)} / ${fmt(m.hu_median, 0)}`],
    ["solidity_max_slice", t("measure.solidity"), fmt(m.solidity_max_slice, 2)],
    ["n_components", t("measure.components"), String(m.n_components)],
  ];
  if (m.mean_prob !== null && m.mean_prob !== undefined) rows.push(["mean_prob", t("measure.meanProb"), fmt(m.mean_prob, 3)]);
  rows.push(["measure_version", t("measure.version"), String(seg.measure_version)]);
  return (
    <table className="measure-table" aria-label={t("measure.title", { sid: seg.sid })} data-testid="measure-table">
      <tbody>
        {rows.map(([k, label, value]) => (
          <tr key={k} data-testid={`measure-${k}`}>
            <th scope="row">{label}</th>
            <td>{k === "model" ? <ModelRef model={seg.model} /> : value}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function AiVsEdited({ seg }: { seg: SegmentationSummary }) {
  const { t } = useI18n();
  const a = seg.ai_vs_edited;
  if (!a) return null;
  return (
    <p className="ai-vs-edited-box" data-testid="ai-vs-edited">
      {t("origin.aiVsEdited", { dice: fmt(a.dice_3d, 3), vol: a.volume_change_pct === null || a.volume_change_pct === undefined ? "—" : `${a.volume_change_pct > 0 ? "+" : ""}${a.volume_change_pct.toFixed(1)}%` })}
    </p>
  );
}
