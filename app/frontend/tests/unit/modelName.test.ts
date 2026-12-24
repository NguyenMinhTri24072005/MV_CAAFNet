import { existsSync, readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import CARDS from "@/lib/modelCards.json";
import { modelCardUrl, modelDisplayName } from "@/lib/modelName";

const MODELS = path.join(__dirname, "../../../models");
const registry = (file: string) =>
  [...readFileSync(path.join(MODELS, file), "utf8").matchAll(/^\s*- \{id: ([\w-]+), version: "([\d.]+)"/gm)].map((m) => `${m[1]}@${m[2]}`);
const ALL = [...registry("registry.yaml"), ...registry("registry_detect.yaml")];

describe("modelDisplayName", () => {
  it("tên kiến trúc, hàm mất mát, tập huấn luyện, phiên bản", () => {
    for (const [id, name] of [
      ["caafseg-luna16-a3_gauss_prior@2.0.0", "RGSN-CAAFNet 2.5D (A3) · LUNA16 · v2.0.0"],
      ["caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0", "CAAF-ResUNet (Hausdorff) · LUNA16 · v1.0.0"],
      ["caafseg-lidc-caaf_laplacian@1.0.0", "CAAF-ResUNet (Laplacian) · LIDC-IDRI · v1.0.0"],
      ["caafseg-lidc-pcam_dice@1.0.0", "PCAM-ResUNet (Dice) · LIDC-IDRI · v1.0.0"],
      ["caafseg-luna16-pa_resunet@1.0.0", "PA-ResUNet · LUNA16 · v1.0.0"],
      ["caafseg-luna16-ca_resunet@1.0.0", "CA-ResUNet · LUNA16 · v1.0.0"],
      ["caafseg-luna16-baseline_resunetpp@1.0.0", "ResUNet++ · LUNA16 · v1.0.0"],
      ["caafdet-luna16-scpm_full_aug3d_cos@2.0.0", "3D U-Net + SCPM (D3) · LUNA16 · v2.0.0"],
      ["caafdet-luna16-scpm_official@2.0.0", "SCPM-Net (D4) · LUNA16 · v2.0.0"],
    ]) expect(modelDisplayName(id!)).toBe(name);
  });

  it("mã lạ giữ nguyên", () => {
    for (const id of ["caafseg-test-threshold@0.0.1", "caafdet-test-centroid@0.0.1", "caafseg-lidc-kien_truc_moi@1.0.0", "x"]) expect(modelDisplayName(id)).toBe(id);
  });

  it("mọi mô hình trong hai registry có tên đọc được và không trùng nhau", () => {
    expect(ALL.length).toBeGreaterThanOrEqual(13);
    const names = ALL.map(modelDisplayName);
    for (const n of names) expect(n).not.toMatch(/caafseg|caafdet|_/);
    expect(new Set(names).size).toBe(ALL.length);
  });
});

describe("model card", () => {
  const source = new Map(
    readdirSync(MODELS).filter((f) => /^MODEL_CARD_.+\.md$/.test(f)).map((f) => {
      const m = /^#[^`\n]*`([\w.-]+@[\w.-]+)`/.exec(readFileSync(path.join(MODELS, f), "utf8"));
      return [m?.[1], f] as const;
    }),
  );

  it("mọi mô hình trong hai registry có hồ sơ mang đúng id@version của nó", () => {
    expect(ALL.filter((id) => !source.has(id))).toEqual([]);
    // hai tệp có trước quy ước tên được giữ vì bundle và biên bản cũ trỏ tới; mọi tệp khác theo MODEL_CARD_<id>_v<version>.md
    for (const [id, f] of source) if (!/^MODEL_CARD_v[12]\.0\.0\.md$/.test(f)) expect(f).toBe(`MODEL_CARD_${id!.replace("@", "_v")}.md`);
  });

  it("danh sách đi kèm bản dựng khớp app/models (lệch thì chạy node scripts/sync-model-cards.mjs)", () => {
    expect(CARDS).toEqual([...source.keys()].sort());
  });

  it("liên kết theo đúng mô hình, không lẫn LUNA16 với LIDC, và vắng khi không có hồ sơ", () => {
    expect(modelCardUrl("caafseg-lidc-a3_gauss_prior@2.0.0")).toBe("/model-cards/MODEL_CARD_caafseg-lidc-a3_gauss_prior_v2.0.0.md");
    expect(new Set(ALL.map((m) => modelCardUrl(m))).size).toBe(ALL.length);
    for (const m of [null, undefined, "x", "caafseg-luna16-a3_gauss_prior@9.9.9"]) expect(modelCardUrl(m)).toBeNull();
    expect(modelCardUrl("moi@3.0.0", "https://noi.khac/cards/")).toBe("https://noi.khac/cards/MODEL_CARD_moi_v3.0.0.md");
    expect(modelCardUrl("caafseg-luna16-a3_gauss_prior@2.0.0", "")).toBeNull();
  });

  it("script chép đúng tệp vào public/", () => {
    const pub = path.join(__dirname, "../../public");
    if (!existsSync(path.join(pub, "model-cards"))) return; // chưa chạy predev / prebuild
    for (const m of ALL) expect(readFileSync(path.join(pub, modelCardUrl(m)!), "utf8")).toContain(m);
  });
});
