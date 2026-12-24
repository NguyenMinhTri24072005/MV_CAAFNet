// Chạy giao diện ở chế độ thật cho máy khác trong mạng nội bộ (SPECS §21.2). `app/start_lan.bat` gọi:
//   node scripts/lan.mjs build    build khi mã nguồn hoặc BACKEND_URL đã đổi (BACKEND_URL được ghi cố định lúc build)
//   node scripts/lan.mjs serve    chạy bản build ở 0.0.0.0:$PORT
//   node scripts/lan.mjs urls     in địa chỉ để máy khác mở
// Không dùng `next dev`: Next chặn tài nguyên phát triển từ địa chỉ khác localhost nên nút bấm trên máy khác không chạy.
import { spawn, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { cpSync, existsSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const STANDALONE = path.join(ROOT, ".next", "standalone");
const STAMP = path.join(ROOT, ".next", "lan-build.txt");
const INPUTS = ["src", "scripts", "next.config.ts", "package.json", "pnpm-lock.yaml", "tsconfig.json", "../models"];
const backendUrl = process.env.BACKEND_URL ?? "http://127.0.0.1:8000";
const port = process.env.PORT ?? "3000";

function* files(p) {
  if (!existsSync(p)) return;
  if (statSync(p).isDirectory()) for (const n of readdirSync(p).sort()) yield* files(path.join(p, n));
  else yield p;
}

export function fingerprint(root = ROOT, url = backendUrl) {
  const h = createHash("sha256").update(url);
  for (const i of INPUTS)
    for (const f of files(path.join(root, i))) h.update(path.relative(root, f).replaceAll("\\", "/")).update(readFileSync(f));
  return h.digest("hex");
}

/** IPv4 của card mạng thật; bỏ địa chỉ tự gán 169.254.x (card chưa có mạng). Wi-Fi / Ethernet lên trước card ảo. */
export function lanAddresses(ifaces = os.networkInterfaces()) {
  const virtual = /virtual|vethernet|vmware|vbox|hyper-v|wsl|docker|tailscale|zerotier|bluetooth/i;
  return Object.entries(ifaces)
    .flatMap(([name, list]) => (list ?? []).map((a) => ({ name, address: a.address, ok: a.family === "IPv4" && !a.internal })))
    .filter((a) => a.ok && !a.address.startsWith("169.254."))
    .sort((a, b) => Number(virtual.test(a.name)) - Number(virtual.test(b.name)));
}

function build() {
  const want = fingerprint();
  const have = existsSync(STAMP) ? readFileSync(STAMP, "utf8").trim() : "";
  if (have === want && existsSync(path.join(STANDALONE, "server.js"))) {
    console.log("[frontend] Bản build còn mới, dùng lại.");
    return 0;
  }
  console.log(`[frontend] Build giao diện (máy chủ mô hình: ${backendUrl}) ...`);
  rmSync(STAMP, { force: true });
  const r = spawnSync("pnpm build", { cwd: ROOT, stdio: "inherit", shell: true, env: { ...process.env, BACKEND_URL: backendUrl, NEXT_TELEMETRY_DISABLED: "1" } });
  if (r.status !== 0) return r.status ?? 1;
  // server.js của bản standalone không tự kèm hai thư mục này (Dockerfile.frontend cũng chép tay)
  cpSync(path.join(ROOT, ".next", "static"), path.join(STANDALONE, ".next", "static"), { recursive: true });
  cpSync(path.join(ROOT, "public"), path.join(STANDALONE, "public"), { recursive: true });
  writeFileSync(STAMP, fingerprint());
  return 0;
}

function serve() {
  const child = spawn(process.execPath, ["--import", pathToFileURL(path.join(ROOT, "scripts", "lan-client-ip.mjs")).href, path.join(STANDALONE, "server.js")], {
    cwd: STANDALONE, stdio: "inherit", env: { ...process.env, HOSTNAME: process.env.LAN_BIND ?? "0.0.0.0", PORT: port },
  });
  child.on("exit", (c) => process.exit(c ?? 1));
  for (const s of ["SIGINT", "SIGTERM"]) process.on(s, () => child.kill(s));
}

function urls() {
  const list = lanAddresses();
  if (list.length === 0) console.log("  (Máy này chưa nối mạng nội bộ nào)");
  for (const a of list) console.log(`  http://${a.address}:${port}    (${a.name})`);
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const cmd = process.argv[2];
  if (cmd === "build") process.exitCode = build();
  else if (cmd === "serve") serve();
  else if (cmd === "urls") urls();
  else {
    console.error("cách dùng: node scripts/lan.mjs build|serve|urls");
    process.exitCode = 2;
  }
}
