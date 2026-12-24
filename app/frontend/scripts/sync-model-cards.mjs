// Chép model card trong app/models vào public/model-cards/ và ghi danh sách `src/lib/modelCards.json` (SPECS §12.3, §14.1).
// Tên trên giao diện luôn là MODEL_CARD_<id>_v<version>.md, lấy từ `id@version` ở tiêu đề của chính tệp, nên hai tệp cũ
// MODEL_CARD_v1.0.0.md / MODEL_CARD_v2.0.0.md vẫn trỏ đúng mô hình. Mô hình ngoài danh sách không có liên kết, tránh 404.
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const SRC = fileURLToPath(new URL("../../models/", import.meta.url));
const DST = fileURLToPath(new URL("../public/model-cards/", import.meta.url));
const LIST = fileURLToPath(new URL("../src/lib/modelCards.json", import.meta.url));
const CARD = /^MODEL_CARD_.+\.md$/;

mkdirSync(DST, { recursive: true });
for (const f of readdirSync(DST).filter((x) => CARD.test(x))) rmSync(DST + f);
const labels = [];
for (const f of existsSync(SRC) ? readdirSync(SRC).filter((x) => CARD.test(x)) : []) {
  const m = /^#[^`\n]*`([\w.-]+)@([\w.-]+)`/.exec(readFileSync(SRC + f, "utf8"));
  if (!m) throw new Error(`${f}: dòng tiêu đề phải có \`id@version\``);
  if (labels.includes(`${m[1]}@${m[2]}`)) throw new Error(`${f}: trùng model card của ${m[1]}@${m[2]}`);
  labels.push(`${m[1]}@${m[2]}`);
  copyFileSync(SRC + f, `${DST}MODEL_CARD_${m[1]}_v${m[2]}.md`);
}
writeFileSync(LIST, `${JSON.stringify(labels.sort(), null, 2)}\n`);
console.log(`đã chép ${labels.length} model card`);
