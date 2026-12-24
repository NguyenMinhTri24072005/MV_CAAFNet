import CARDS from "./modelCards.json";

/**
 * Tên hiển thị của mô hình. Mã `id@version` (trong registry, gói kết quả, nhật ký) giữ nguyên; tiền tố `caafseg` /
 * `caafdet` là tên phần mềm nên người đọc không nhận ra kiến trúc. Mã lạ được trả lại nguyên văn.
 */
const LOSSES: Record<string, string> = { dice: "Dice", sobel: "Sobel", laplacian: "Laplacian", hausdorff: "Hausdorff" };
const DATASETS: Record<string, string> = { luna16: "LUNA16", lidc: "LIDC-IDRI" };
const SEGMENTORS: Array<[config: RegExp, name: string]> = [
  [/^a3_gauss_prior$/, "RGSN-CAAFNet 2.5D (A3)"],
  [/^caaf_(dice|sobel|laplacian|hausdorff)(?:-|$)/, "CAAF-ResUNet"],
  [/^pcam_(dice|sobel|laplacian|hausdorff)(?:-|$)/, "PCAM-ResUNet"],
  [/^pa_resunet(?:-|$)/, "PA-ResUNet"],
  [/^ca_resunet(?:-|$)/, "CA-ResUNet"],
  [/^baseline_resunetpp(?:-|$)/, "ResUNet++"],
];
const DETECTORS: Record<string, string> = {
  scpm_baseline: "3D U-Net (D0)",
  scpm_se_coord_refocal: "3D U-Net + SCPM (D1)",
  scpm_full_sioupp: "3D U-Net + SCPM (D2)",
  scpm_full_aug3d_cos: "3D U-Net + SCPM (D3)",
  scpm_official: "SCPM-Net (D4)",
};

function architecture(kind: string, config: string): string | undefined {
  if (kind === "det") return DETECTORS[config];
  for (const [re, name] of SEGMENTORS) {
    const m = re.exec(config);
    if (m) return m[1] ? `${name} (${LOSSES[m[1]]})` : name;
  }
  return undefined;
}

export function modelDisplayName(model: string): string {
  const m = /^caaf(seg|det)-(luna16|lidc)-([^@]+)@(.+)$/.exec(model);
  const name = m && architecture(m[1]!, m[3]!);
  return m && name ? `${name} · ${DATASETS[m[2]!]} · v${m[4]}` : model;
}

const CARD_BASE = process.env.NEXT_PUBLIC_MODEL_CARD_BASE_URL;

/**
 * Liên kết model card của đúng `id@version`. Bản dựng chỉ kèm các card trong `modelCards.json`; mô hình khác (ví dụ vừa
 * nạp nóng, image cũ chưa có card) trả `null` để không mở ra trang 404. Có `NEXT_PUBLIC_MODEL_CARD_BASE_URL` thì tin nơi đó.
 */
export function modelCardUrl(model: string | null | undefined, base = CARD_BASE): string | null {
  const m = /^([\w.-]+)@([\w.-]+)$/.exec(model ?? "");
  if (!m || base === "" || (base === undefined && !(CARDS as string[]).includes(model!))) return null;
  return `${(base ?? "/model-cards").replace(/\/$/, "")}/MODEL_CARD_${m[1]}_v${m[2]}.md`;
}
