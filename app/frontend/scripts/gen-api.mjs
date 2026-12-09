// Sinh client TypeScript từ app/backend/openapi.json (SPECS §12.3):
//   pnpm gen:api          ghi src/lib/api/schema.d.ts
//   pnpm check:api        chỉ kiểm tệp đã commit còn khớp openapi.json (CI) — thoát 1 nếu lệch
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";
import openapiTS, { astToString } from "openapi-typescript";

const SPEC = fileURLToPath(new URL("../../backend/openapi.json", import.meta.url));
const OUT = fileURLToPath(new URL("../src/lib/api/schema.d.ts", import.meta.url));
const BANNER =
  "/**\n * TỆP SINH TỰ ĐỘNG từ app/backend/openapi.json bằng `pnpm gen:api` (openapi-typescript). KHÔNG sửa tay.\n */\n\n";

const ast = await openapiTS(pathToFileURL(SPEC));
const text = (BANNER + astToString(ast)).replace(/\r\n/g, "\n");

if (process.argv.includes("--check")) {
  let current = "";
  try {
    current = readFileSync(OUT, "utf8").replace(/\r\n/g, "\n");
  } catch {
    /* chưa có tệp */
  }
  if (current === text) {
    console.log("client OpenAPI khớp openapi.json");
    process.exit(0);
  }
  console.error("client OpenAPI LỆCH openapi.json — chạy `pnpm gen:api` rồi commit");
  process.exit(1);
}
writeFileSync(OUT, text, "utf8");
console.log(`đã ghi ${OUT}`);
