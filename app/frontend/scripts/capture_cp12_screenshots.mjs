// Chụp bộ ảnh kiểm toán trải nghiệm `12.4` (PLAN `CP-12`) trên ỨNG DỤNG THẬT: backend FastAPI với bundle production +
// `next dev`, ca NSCLC thật từ gói demo (`caafseg.eval.demo_package`). Ghi 12 ảnh PNG vào `reports/app/screenshots/`.
//
//   cd app/frontend
//   pnpm run capture:cp12                       # = node scripts/capture_cp12_screenshots.mjs
//   PW_CHANNEL=msedge|chrome  CP12_DEMO_PACKAGE=<gói .zip>  CP12_BACKEND_PORT=8790  CP12_FRONTEND_PORT=3190
//
// - Không chạy trong `pnpm run e2e` (chậm: gói thật ~70 MB, mô hình PAM trên CPU).
// - Tọa độ thao tác là tọa độ VOXEL đổi sang màn hình bằng chính `voxelCenterToScreen` của viewer.
// - Mọi tình huống lỗi đều do máy chủ thật trả về (415 / 422 `no_nodule` / 422 sai SHA-256 / 422 lệch hình học / 409),
//   cảnh báo hết phiên chụp trên backend khởi động lại với `SESSION_TTL_MIN=5` (không giả đồng hồ).
// - Fixture lỗi sinh trong thư mục tạm của hệ điều hành rồi xóa; mọi server tạm bị tắt khi kết thúc (kể cả khi lỗi).
import { chromium } from "@playwright/test";
import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { rleDecode } from "../src/lib/viewer/rle.ts";
import { voxelCenterToScreen } from "../src/lib/viewer/transform.ts";

const FRONTEND = fileURLToPath(new URL("..", import.meta.url));
const BACKEND = path.resolve(FRONTEND, "..", "backend");
const REPO = path.resolve(FRONTEND, "..", "..");
const OUT = path.join(REPO, "reports", "app", "screenshots");
const DEMO = path.resolve(process.env.CP12_DEMO_PACKAGE ?? path.join(REPO, "data", "demo_packages", "demo_R01-084.zip"));
const BPORT = Number(process.env.CP12_BACKEND_PORT ?? 8790);
const FPORT = Number(process.env.CP12_FRONTEND_PORT ?? 3190);
const BASE = `http://127.0.0.1:${FPORT}`;
const BACKEND_URL = `http://127.0.0.1:${BPORT}`;
const VIEWPORT = { width: 1500, height: 950 };
const TMP = fs.mkdtempSync(path.join(os.tmpdir(), "caafseg_cp12_"));
const AI_SID = "s002"; // gói demo: s001 = ground truth (manual), s002 = AI

const procs = [];
const log = (...a) => console.log("[cp12]", ...a);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ------------------------------------------------------------------ tiến trình
function start(name, cmd, args, cwd, env) {
  const out = fs.openSync(path.join(TMP, `${name}.log`), "w");
  const p = spawn(cmd, args, { cwd, env: { ...process.env, ...env }, stdio: ["ignore", out, out], windowsHide: true });
  procs.push(p);
  return p;
}
function kill(p) {
  if (!p || p.exitCode !== null) return;
  if (process.platform === "win32") spawnSync("taskkill", ["/PID", String(p.pid), "/T", "/F"], { stdio: "ignore" });
  else p.kill("SIGTERM");
}
async function until(fn, ms, what) {
  const t0 = Date.now();
  for (;;) {
    try {
      if (await fn()) return;
    } catch {
      /* chưa sẵn sàng */
    }
    if (Date.now() - t0 > ms) throw new Error(`hết thời gian chờ: ${what}`);
    await sleep(1000);
  }
}
const httpOk = async (url) => (await fetch(url, { signal: AbortSignal.timeout(60_000) })).ok;

async function portFree(port) {
  try {
    await fetch(`http://127.0.0.1:${port}/`, { signal: AbortSignal.timeout(1500) });
    return false;
  } catch {
    return true;
  }
}

async function startBackend(ttlMin) {
  const p = start(`backend_ttl${ttlMin}`, "uv",
    ["run", "uvicorn", "--factory", "caafseg_api.main:create_app", "--host", "127.0.0.1", "--port", String(BPORT), "--workers", "1"],
    BACKEND, { SESSION_DIR: path.join(TMP, "sessions"), SESSION_TTL_MIN: String(ttlMin), LOG_LEVEL: "WARNING" });
  await until(() => httpOk(`${BACKEND_URL}/readyz`), 240_000, "backend /readyz");
  log(`backend sẵn sàng (TTL ${ttlMin} phút)`);
  return p;
}

// ------------------------------------------------------------------ fixture lỗi (Python của backend)
const FIXTURE_PY = String.raw`
import sys, zipfile
import numpy as np
import SimpleITK as sitk
src, corrupt, mask = sys.argv[1:4]
# gói hỏng: sửa ĐÚNG 1 byte trong package.json (giá trị app_version), giữ nguyên SHA256SUMS -> 422 checksum_mismatch
with zipfile.ZipFile(src) as zi, zipfile.ZipFile(corrupt, "w") as zo:
    for info in zi.infolist():
        data = zi.read(info)
        if info.filename == "package.json":
            key = b'"app_version": "'
            i = data.index(key) + len(key)
            data = data[:i] + bytes([data[i] ^ 0x01]) + data[i + 1:]
        zo.writestr(info, data, compress_type=info.compress_type)
# mặt nạ NIfTI hợp lệ nhưng lệch hình học với CT đang mở (40 x 96 x 96, spacing 0,7 / 0,7 / 1,0 mm)
zz, yy, xx = np.meshgrid(np.arange(40), np.arange(96), np.arange(96), indexing="ij")
m = (((zz - 20) ** 2 + (yy - 48) ** 2 + (xx - 48) ** 2) <= 36).astype(np.uint8)
img = sitk.GetImageFromArray(m)
img.SetSpacing((0.7, 0.7, 1.0))
sitk.WriteImage(img, mask, True)
print("ok")
`;

function makeFixtures() {
  const f = {
    corrupt: path.join(TMP, "goi_hong_1_byte.zip"),
    mask: path.join(TMP, "mat_na_lech_hinh_hoc.nii.gz"),
    txt: path.join(TMP, "ghi_chu.txt"),
  };
  fs.writeFileSync(f.txt, "Đây không phải ảnh CT.\n", "utf8");
  const r = spawnSync("uv", ["run", "python", "-X", "utf8", "-c", FIXTURE_PY, DEMO, f.corrupt, f.mask], { cwd: BACKEND, encoding: "utf8" });
  if (r.status !== 0) throw new Error(`sinh fixture lỗi thất bại:\n${r.stdout}\n${r.stderr}`);
  return f;
}

// ------------------------------------------------------------------ thao tác trang
async function canvasReady(page) {
  await page.waitForFunction(() => {
    const c = document.querySelector('[data-testid="slice-canvas"]');
    return c?.dataset.ready === "1" && c?.dataset.huReady === "1" && !document.querySelector(".canvas-loading");
  }, null, { timeout: 120_000 });
}

/** Voxel (x, y) của lát đang xem → tọa độ client, bằng đúng `voxelCenterToScreen` của viewer. */
async function voxelToClient(page, x, y) {
  const d = await page.getByTestId("slice-canvas").evaluate((el) => {
    const r = el.getBoundingClientRect();
    const s = el.dataset;
    return { zoom: +s.zoom, panX: +s.panX, panY: +s.panY, aspectY: +s.aspectY, nx: +s.nx, ny: +s.ny, left: r.left, top: r.top };
  });
  const p = voxelCenterToScreen(x, y, { zoom: d.zoom, panX: d.panX, panY: d.panY }, { nx: d.nx, ny: d.ny, aspectY: d.aspectY });
  return { x: d.left + p.x, y: d.top + p.y };
}

async function gotoSlice(page, z) {
  await page.getByTestId("slice-range").fill(String(z));
  await page.waitForFunction((zz) => document.querySelector('[data-testid="slice-canvas"]')?.dataset.z === String(zz), z);
  await canvasReady(page);
}

async function zoomAtVoxel(page, x, y, ticks) {
  const p = await voxelToClient(page, x, y);
  await page.mouse.move(p.x, p.y);
  await page.keyboard.down("Control");
  for (let i = 0; i < ticks; i++) {
    await page.mouse.wheel(0, -100);
    await sleep(60);
  }
  await page.keyboard.up("Control");
  await sleep(300);
}

/** Cuộn panel phân đoạn để `loc` nằm sát đáy khung nhìn (không đổi bố cục trang). */
async function showInPanel(page, loc) {
  await loc.waitFor();
  await loc.evaluate((el) => el.scrollIntoView({ block: "end" }));
  await sleep(200);
}

/** Lát lớn nhất + hộp bao + trọng tâm của phân đoạn `sid` (lấy RLE từ server). */
async function segGeometry(page, studyId, sid) {
  const d = await (await page.request.get(`${BASE}/api/v1/studies/${studyId}/segmentations/${sid}`)).json();
  const z = d.measurements.max_area_z;
  const [ny, nx] = d.shape_yx;
  const m = rleDecode(d.slices[String(z)], nx * ny);
  let n = 0, sx = 0, sy = 0, x0 = nx, x1 = 0, y0 = ny, y1 = 0;
  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      if (!m[y * nx + x]) continue;
      n++; sx += x; sy += y;
      x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
    }
  }
  return { z, cx: Math.round(sx / n), cy: Math.round(sy / n), x0, x1, y0, y1, revision: d.revision };
}

async function selectSeg(page, sid) {
  await page.locator(`[data-testid="seg-item"][data-sid="${sid}"] .seg-select`).click();
  await page.locator(`[data-testid="seg-detail"][data-sid="${sid}"]`).waitFor();
}
async function setVisible(page, sid, on) {
  const cb = page.locator(`[data-testid="seg-item"][data-sid="${sid}"] input[type="checkbox"]`);
  if ((await cb.isChecked()) !== on) await cb.click();
}

async function uploadAndOpen(page, files) {
  await page.goto(BASE + "/");
  await page.getByTestId("research-banner").waitFor();
  await page.getByTestId("upload-input").setInputFiles(files);
  await page.getByTestId("upload-selected").waitFor();
  await page.getByTestId("upload-start").click();
  await page.waitForURL(/\/studies\/[^/]+$/, { timeout: 300_000 });
  await canvasReady(page);
  await page.waitForLoadState("networkidle");
  return /\/studies\/([^/?#]+)/.exec(page.url())[1];
}

/** Mở ca ở lát lớn nhất của phân đoạn AI, phóng to quanh nốt, con trỏ đặt tại tâm nốt (HU dưới con trỏ). */
async function focusNodule(page, studyId, ticks = 6) {
  const g = await segGeometry(page, studyId, AI_SID);
  await selectSeg(page, AI_SID);
  await gotoSlice(page, g.z);
  await page.getByTestId("tool-click").click();
  await zoomAtVoxel(page, g.cx, g.cy, ticks);
  const p = await voxelToClient(page, g.cx, g.cy);
  await page.mouse.move(p.x, p.y);
  await page.getByTestId("canvas-status").getByText("HU").waitFor();
  return g;
}

/** Chờ thanh thông báo `kind` có chứa `text` (thông báo lỗi không tự tắt → đóng thông báo cũ bằng `clearNotice`). */
async function waitNotice(page, kind, text) {
  await page.locator(`[data-testid="notice"][data-kind="${kind}"]`).filter({ hasText: text }).waitFor({ timeout: 120_000 });
}
async function clearNotice(page) {
  const close = page.locator('[data-testid="notice"] button');
  if (await close.count()) await close.first().click();
  await page.getByTestId("notice").waitFor({ state: "detached" });
}

const shots = [];
async function shot(page, name) {
  // ẩn huy hiệu công cụ dev của Next (không thuộc giao diện ứng dụng); chặn ảnh còn "Đang tải…"
  await page.addStyleTag({ content: "nextjs-portal{display:none!important}" });
  await page.waitForFunction(() => ![...document.querySelectorAll("body *")].some((e) =>
    e.children.length === 0 && /Đang tải/.test(e.textContent ?? "") && e.getClientRects().length > 0 &&
    !e.closest('[data-testid="upload-progress"]')), null, { timeout: 60_000 });
  await sleep(400);
  const file = path.join(OUT, name);
  await page.screenshot({ path: file });
  shots.push(file);
  log("đã chụp", name);
}

/** Ảnh không trắng / không một màu: độ lệch chuẩn độ sáng và số mức xám khác nhau đủ lớn. */
async function verifyShots(browser) {
  const page = await browser.newPage();
  const bad = [];
  for (const f of shots) {
    const b64 = fs.readFileSync(f).toString("base64");
    const s = await page.evaluate(async (src) => {
      const img = new Image();
      img.src = src;
      await img.decode();
      const c = document.createElement("canvas");
      c.width = img.width;
      c.height = img.height;
      const ctx = c.getContext("2d");
      ctx.drawImage(img, 0, 0);
      const d = ctx.getImageData(0, 0, c.width, c.height).data;
      let sum = 0, sq = 0;
      const levels = new Set();
      for (let i = 0; i < d.length; i += 4 * 7) {
        const l = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
        sum += l; sq += l * l; levels.add(Math.round(l));
      }
      const n = d.length / (4 * 7);
      return { w: img.width, h: img.height, std: Math.sqrt(sq / n - (sum / n) ** 2), levels: levels.size };
    }, `data:image/png;base64,${b64}`);
    const ok = s.w === VIEWPORT.width && s.h === VIEWPORT.height && s.std > 8 && s.levels > 40;
    log(`${ok ? "OK " : "LỖI"} ${path.basename(f)} ${s.w}x${s.h} std=${s.std.toFixed(1)} mức=${s.levels} ${(fs.statSync(f).size / 1024).toFixed(0)} KB`);
    if (!ok) bad.push(path.basename(f));
  }
  await page.close();
  if (bad.length) throw new Error(`ảnh nghi trắng / sai cỡ: ${bad.join(", ")}`);
}

// ------------------------------------------------------------------ kịch bản
async function main() {
  if (!fs.existsSync(DEMO)) {
    throw new Error(`thiếu gói demo ${DEMO} — dựng bằng: cd app/backend && uv run python -X utf8 -m caafseg.eval.demo_package --raw-dir <NSCLC> --patients R01-084`);
  }
  for (const p of [BPORT, FPORT]) if (!(await portFree(p))) throw new Error(`cổng ${p} đang bận (đặt CP12_BACKEND_PORT / CP12_FRONTEND_PORT khác)`);
  fs.mkdirSync(OUT, { recursive: true });
  for (const f of fs.readdirSync(OUT)) if (/^(0\d|err_0\d)_.*\.png$/.test(f)) fs.rmSync(path.join(OUT, f));

  log("sinh fixture lỗi ...");
  const fx = makeFixtures();
  let backend = await startBackend(60);
  spawnSync(process.execPath, [path.join(FRONTEND, "scripts", "sync-model-cards.mjs")], { stdio: "ignore" });
  start("frontend", process.execPath, [path.join(FRONTEND, "node_modules", "next", "dist", "bin", "next"), "dev", "-p", String(FPORT)],
    FRONTEND, { BACKEND_URL, NEXT_TELEMETRY_DISABLED: "1" });
  await until(() => httpOk(`${BASE}/`), 240_000, "next dev");
  log("frontend sẵn sàng");

  const browser = await chromium.launch({ channel: process.env.PW_CHANNEL ?? "msedge" });
  try {
    const ctx = await browser.newContext({ viewport: VIEWPORT, locale: "vi-VN", acceptDownloads: true });
    const page = await ctx.newPage();

    // 1) trang tải lên: banner nghiên cứu + model_id@version + liên kết model card
    await page.goto(BASE + "/");
    await page.getByTestId("research-banner").waitFor();
    await page.getByTestId("model-id").first().waitFor();
    await page.getByRole("link", { name: "Model card" }).first().waitFor();
    await shot(page, "01_upload.png");

    // 2) ca NSCLC thật (gói demo R01-084): mặt nạ AI trên nốt, tọa độ + HU dưới con trỏ, bảng số đo, model_id@version
    log("tải gói demo", path.basename(DEMO), "...");
    const study1 = await uploadAndOpen(page, DEMO);
    await setVisible(page, "s001", false); // ẩn ground truth: chỉ còn lớp AI
    await focusNodule(page, study1);
    await showInPanel(page, page.getByText("bảo toàn hình học").first()); // bảng số đo + dòng Y16 cùng lọt khung
    await shot(page, "02_viewer_ai_measure.png");

    // 3) model card v1.0.0 mở từ liên kết trên giao diện
    const [card] = await Promise.all([ctx.waitForEvent("page"), page.getByRole("link", { name: "Model card" }).first().click()]);
    await card.setViewportSize(VIEWPORT);
    await card.waitForLoadState("load");
    const cardText = await card.evaluate(() => document.body?.innerText ?? "");
    if (!/v1\.0\.0/.test(cardText) || cardText.length < 500) throw new Error("trang model card trống / sai phiên bản");
    await shot(card, "03_model_card.png");
    await card.close();

    // 4) chỉnh sửa: Brush (thêm) + Polygon (xóa) trên mặt nạ AI → lưu → ai_edited + ai_vs_edited; bật lớp ai_raw
    const g = await segGeometry(page, study1, AI_SID);
    await page.getByTestId("tool-brush").click();
    await page.getByTestId("clamp-toggle").uncheck();
    await page.getByTestId("brush-radius").fill("3");
    const a = await voxelToClient(page, g.x1 + 3, g.y0);
    const b = await voxelToClient(page, g.x1 + 3, g.y1);
    await page.mouse.move(a.x, a.y);
    await page.mouse.down();
    await page.mouse.move(b.x, b.y, { steps: 12 });
    await page.mouse.up();
    await page.getByTestId("tool-polygon").click();
    await page.getByTestId("region-erase").check();
    for (const [x, y] of [[g.x0 - 2, g.y0 - 2], [g.cx, g.y0 - 2], [g.cx, g.cy], [g.x0 - 2, g.cy]]) {
      const p = await voxelToClient(page, x, y);
      await page.mouse.click(p.x, p.y);
      await sleep(120);
    }
    await page.keyboard.press("Enter");
    await page.getByTestId("save-seg").click();
    await page.locator('[data-testid="seg-detail"] [data-testid="origin-badge"][data-origin="ai_edited"]').waitFor({ timeout: 60_000 });
    await page.getByTestId("ai-vs-edited").waitFor();
    await page.getByTestId("ai-raw-toggle").check();
    await page.waitForLoadState("networkidle");
    // s001 (manual, ground truth) vẫn có trong danh sách nhưng ẩn lớp chồng để thấy rõ vết sửa so với viền ai_raw
    await page.getByTestId("tool-brush").click();
    const hov = await voxelToClient(page, g.x1 + 4, g.cy);
    await page.mouse.move(hov.x, hov.y); // xem trước đầu cọ
    // panel về đầu: danh sách (s001 vẽ tay + s002 AI đã chỉnh sửa), nhãn ai_edited, dòng ai_vs_edited
    await page.locator("aside.panel").evaluate((el) => el.scrollTo(0, 0));
    await shot(page, "04_edit_brush_polygon_airaw.png");

    // 5) trang kết quả + hộp thoại tải gói có thông báo trách nhiệm lưu trữ
    await page.getByTestId("nav-results").click();
    await page.getByTestId("results").waitFor();
    await page.getByTestId("result-card").nth(1).waitFor();
    await page.locator('[data-testid="results"] [data-testid="package-open"]').click();
    await page.getByTestId("package-notice").waitFor();
    // CHỈ cho ảnh này: giảm lớp phủ nền của hộp thoại (mặc định blur 4px + 76% tối) để thấy cả trang kết quả phía sau
    await page.addStyleTag({ content: ".modal-backdrop{background:rgba(4,7,11,.45)!important;backdrop-filter:none!important}" });
    await shot(page, "05_results_and_package.png");
    const [dl] = await Promise.all([page.waitForEvent("download", { timeout: 300_000 }), page.getByTestId("package-confirm").click()]);
    const pkg = path.join(TMP, "goi_da_tai.zip");
    await dl.saveAs(pkg);
    log(`đã tải gói ${(fs.statSync(pkg).size / 2 ** 20).toFixed(1)} MB`);

    // 6) xóa phiên → mở lại DUY NHẤT gói vừa tải: nhãn nguồn gốc do gói tự khai báo, chưa xác thực
    const del = await page.request.delete(`${BASE}/api/v1/studies/${study1}`);
    if (del.status() !== 204) throw new Error(`DELETE phiên trả ${del.status()}`);
    const study2 = await uploadAndOpen(page, pkg);
    await page.getByTestId("study-kind").and(page.locator('[data-kind="package"]')).waitFor();
    await setVisible(page, "s001", false);
    await focusNodule(page, study2);
    await page.getByTestId("unverified-label").first().waitFor();
    await shot(page, "06_reopened_package.png");

    // err_02) click vào vùng khí ngoài cơ thể → máy chủ trả 422 no_nodule
    await page.getByTestId("tool-click").click();
    await page.getByTestId("tool-hint").scrollIntoViewIfNeeded();
    const fitBtn = page.getByRole("button", { name: "Vừa khung" });
    if (await fitBtn.count()) await fitBtn.first().click();
    await sleep(300);
    await clearNotice(page);
    const air = await voxelToClient(page, 25, 25);
    await page.mouse.click(air.x, air.y);
    await waitNotice(page, "error", "Không thấy nốt");
    await shot(page, "err_02_no_nodule.png");

    // err_04) nạp mặt nạ NIfTI rời lệch hình học → 422 geometry_mismatch
    await clearNotice(page);
    await page.getByTestId("import-mask-input").setInputFiles(fx.mask);
    await waitNotice(page, "error", "không cùng hình học");
    await shot(page, "err_04_geometry_mismatch.png");

    // err_05) hai tab cùng sửa s002: tab 2 lưu trước → tab 1 lưu với base_revision cũ → 409
    await page.getByRole("button", { name: "Vừa khung" }).first().click().catch(() => undefined);
    await focusNodule(page, study2);
    const g2 = await segGeometry(page, study2, AI_SID);
    await page.getByTestId("tool-brush").click();
    await page.getByTestId("clamp-toggle").uncheck();
    const t1 = await voxelToClient(page, g2.x0 - 3, g2.cy);
    await page.mouse.click(t1.x, t1.y);
    await page.locator('[data-testid="dirty-badge"][data-dirty="1"]').waitFor();
    const tab2 = await ctx.newPage();
    await tab2.goto(`${BASE}/studies/${study2}`);
    await canvasReady(tab2);
    await tab2.waitForLoadState("networkidle");
    await focusNodule(tab2, study2);
    await tab2.getByTestId("tool-brush").click();
    await tab2.getByTestId("clamp-toggle").uncheck();
    const t2 = await voxelToClient(tab2, g2.cx, g2.y1 + 3);
    await tab2.mouse.click(t2.x, t2.y);
    await tab2.getByTestId("save-seg").click();
    await tab2.locator('[data-testid="dirty-badge"][data-dirty="0"]').waitFor();
    await tab2.close();
    await page.bringToFront();
    await clearNotice(page);
    await page.getByTestId("save-seg").click();
    await waitNotice(page, "error", "Một tab khác đã sửa");
    await shot(page, "err_05_conflict_409.png");

    // err_01) tải lên tệp không phải ảnh CT → 415
    await page.goto(BASE + "/");
    await page.getByTestId("upload-input").setInputFiles(fx.txt);
    await page.getByTestId("upload-start").click();
    await page.getByTestId("upload-error").waitFor({ timeout: 60_000 });
    await shot(page, "err_01_invalid_format.png");

    // err_03) gói .zip bị sửa 1 byte → 422 (SHA-256 không khớp)
    await page.goto(BASE + "/");
    await page.locator('input[name="mode"][value="package"]').check(); // chế độ "mở lại gói kết quả"
    await page.getByTestId("upload-input").setInputFiles(fx.corrupt);
    await page.getByTestId("upload-start").click();
    await page.getByTestId("upload-error").waitFor({ timeout: 300_000 });
    await shot(page, "err_03_corrupt_package_422.png");

    // err_06) backend khởi động lại với TTL 5 phút → mở ca → thanh cảnh báo sắp hết phiên (≤ 5 phút) hiện ngay
    kill(backend);
    await until(() => portFree(BPORT), 30_000, "tắt backend");
    backend = await startBackend(5);
    const study3 = await uploadAndOpen(page, DEMO);
    await setVisible(page, "s001", false);
    await focusNodule(page, study3);
    await page.getByTestId("session-warning").waitFor({ timeout: 60_000 });
    await shot(page, "err_06_session_expiring.png");
    await page.request.delete(`${BASE}/api/v1/studies/${study3}`);
    await page.request.delete(`${BASE}/api/v1/studies/${study2}`).catch(() => undefined);

    await verifyShots(browser);
    log(`xong: ${shots.length} ảnh trong ${OUT}`);
  } finally {
    await browser.close();
  }
}

let code = 0;
try {
  await main();
} catch (e) {
  code = 1;
  console.error("[cp12] LỖI:", e?.stack ?? e);
  console.error(`[cp12] log server: ${TMP}`);
} finally {
  for (const p of procs.reverse()) kill(p);
  if (code === 0) fs.rmSync(TMP, { recursive: true, force: true });
}
process.exit(code);
