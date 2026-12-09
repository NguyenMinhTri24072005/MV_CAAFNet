// Chép app/models/MODEL_CARD_v*.md vào public/model-cards/ để giao diện liên kết tới model card (SPECS §12.3).
// Bỏ qua êm nếu không có thư mục nguồn (ví dụ build image Docker chỉ chứa app/frontend).
import { cpSync, existsSync, mkdirSync, readdirSync } from "node:fs";
import { fileURLToPath } from "node:url";

const SRC = fileURLToPath(new URL("../../models/", import.meta.url));
const DST = fileURLToPath(new URL("../public/model-cards/", import.meta.url));
if (!existsSync(SRC)) process.exit(0);
const cards = readdirSync(SRC).filter((f) => /^MODEL_CARD_v.+\.md$/.test(f));
if (cards.length === 0) process.exit(0);
mkdirSync(DST, { recursive: true });
for (const f of cards) cpSync(SRC + f, DST + f);
console.log(`đã chép ${cards.length} model card`);
