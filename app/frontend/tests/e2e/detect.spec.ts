/**
 * Kịch bản 3 (SPECS §16.3, Phụ lục C P16, OPEN_ISSUES Z11): gợi ý nốt tự động 2 bước có bác sĩ duyệt.
 * Backend thử (`serve_backend.py`) có Detector ONNX tổng hợp tìm đúng tâm nốt cầu `(20, 48, 48)` của CT mẫu.
 * Toạ độ trên canvas đối chiếu bằng chính `voxelCenterToScreen` của ứng dụng (helpers.ts).
 */
import { expect, test, type Page } from "@playwright/test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { CT_FIXTURE, NODULE, expectCursorAt, fetchSegs, gotoSlice, maskAt, setUploadFile, studyIdFromUrl, uploadAndOpen } from "./helpers";

const DISCLAIMER_VI = "Gợi ý tự động có thể bỏ sót nốt hoặc báo nhầm mạch máu — không thay thế việc duyệt toàn bộ các lát CT";
const ZYX = `${NODULE.z},${NODULE.y},${NODULE.x}`;

test.beforeAll(() => {
  expect(fs.existsSync(CT_FIXTURE), `thiếu CT mẫu ${CT_FIXTURE}`).toBe(true);
});

async function segCount(page: Page): Promise<number> {
  return page.getByTestId("seg-item").count();
}

test("kịch bản 3: quét gợi ý nốt → chọn → phân đoạn điểm này (auto_detect) → gói .zip → mở lại khớp 100%", async ({ page, request }) => {
  const studyId = await uploadAndOpen(page, CT_FIXTURE);
  const info = await (await request.get("/api/v1/info")).json();
  expect(info.detector_available, "backend thử phải nạp Detector tổng hợp").toBe(true);
  const detectorModel: string = info.detector_model;
  expect(detectorModel).toMatch(/^caafdet-[\w-]+@\d+\.\d+\.\d+$/);

  // đứng ở lát khác để chứng minh bước "nhảy tới lát z"
  await gotoSlice(page, 5);
  const panel = page.getByTestId("detect-panel");
  await expect(panel.getByTestId("detect-disclaimer")).toHaveText(DISCLAIMER_VI);
  await expect(page.getByTestId("detector-model")).toHaveText(detectorModel);
  expect(await segCount(page)).toBe(0);

  // --- Bước 1: quét toàn khối (chỉ Detector)
  const run = page.getByTestId("detect-run");
  await expect(run).toBeEnabled();
  await expect(run).toHaveText("Quét gợi ý nốt");
  const detectReq = page.waitForRequest((r) => r.method() === "POST" && r.url().endsWith(`/studies/${studyId}/detect`));
  const detectRes = page.waitForResponse((r) => r.request().method() === "POST" && r.url().endsWith(`/studies/${studyId}/detect`));
  await run.click();
  expect((await detectReq).postDataJSON()).toEqual({ max_candidates: 10 });
  const body = await (await detectRes).json();
  expect(body.detector_model).toBe(detectorModel);
  expect(body.candidates[0].zyx).toEqual([NODULE.z, NODULE.y, NODULE.x]);

  const items = page.getByTestId("detect-item");
  await expect(items.first()).toBeVisible();
  await expect(items.first()).toHaveAttribute("data-zyx", ZYX);
  await expect(items.first()).toContainText("#1");
  await expect(items.first()).toContainText(String(NODULE.z));
  await expect(page.getByTestId("detect-summary")).toBeVisible();
  // dòng lưu ý luôn nằm dưới danh sách gợi ý
  const listBox = (await page.getByTestId("detect-list").boundingBox())!;
  const noteBox = (await page.getByTestId("detect-disclaimer").boundingBox())!;
  expect(noteBox.y).toBeGreaterThan(listBox.y + listBox.height - 1);

  // Z11: quét không tạo / sửa phân đoạn nào
  expect(await segCount(page)).toBe(0);
  expect((await fetchSegs(request, studyId)).details).toHaveLength(0);
  const canvas = page.getByTestId("slice-canvas");
  await expect(canvas).toHaveAttribute("data-z", "5"); // chưa tự nhảy lát khi chưa chọn

  // thanh lọc độ tin cậy: kéo lên 100% thì ẩn hết, kéo về ngưỡng máy chủ thì hiện lại
  const slider = page.getByTestId("detect-min-score");
  await slider.fill("1");
  await expect(page.getByTestId("detect-empty")).toBeVisible();
  await slider.fill(String(body.min_score));
  await expect(items.first()).toHaveAttribute("data-zyx", ZYX);

  // --- Chọn gợi ý → nhảy tới lát z, vòng tròn nét đứt tại tâm ứng viên
  await items.first().click();
  await expect(items.first()).toHaveAttribute("aria-selected", "true");
  await expect(canvas).toHaveAttribute("data-z", String(NODULE.z));
  await expect(canvas).toHaveAttribute("data-ready", "1");
  await expect(canvas).toHaveAttribute("data-marker-selected", `${NODULE.x},${NODULE.y}`);
  await expect(page.getByTestId("slice-index")).toContainText(`${NODULE.z} /`);
  await expectCursorAt(page, NODULE.x, NODULE.y, NODULE.z); // tâm vòng tròn ↔ voxel qua cùng phép biến đổi
  // ẩn / hiện vòng tròn
  await page.getByTestId("detect-show-markers").uncheck();
  await expect(canvas).toHaveAttribute("data-markers", "0");
  await page.getByTestId("detect-show-markers").check();
  await expect(canvas).not.toHaveAttribute("data-markers", "0");

  // --- Bước 2: bác sĩ bấm "Phân đoạn điểm này"
  const segReq = page.waitForRequest((r) => r.method() === "POST" && r.url().endsWith(`/studies/${studyId}/segmentations`));
  await page.getByTestId("detect-segment").click();
  expect((await segReq).postDataJSON()).toEqual({
    click: { z: NODULE.z, y: NODULE.y, x: NODULE.x }, seed_source: "auto_detect", detector_model: detectorModel,
  });
  await expect(page.getByTestId("seg-item")).toHaveCount(1);
  const detail = page.getByTestId("seg-detail");
  await expect(detail.getByTestId("origin-badge")).toHaveAttribute("data-origin", "ai");
  await expect(detail.getByTestId("seed-source-badge")).toHaveAttribute("data-seed-source", "auto_detect");
  await expect(detail.getByTestId("seed-source-badge")).toHaveText("Điểm: gợi ý tự động");
  await expect(detail.getByTestId("seed-detector-model")).toHaveText(detectorModel);
  await expect(detail.getByTestId("dirty-badge")).toHaveAttribute("data-dirty", "0");
  await expect(page.getByTestId("measure-volume_mm3")).toBeVisible();

  const created = (await fetchSegs(request, studyId)).details;
  expect(created).toHaveLength(1);
  expect(created[0]!.origin).toBe("ai");
  expect(created[0]!.seed_source).toBe("auto_detect");
  expect(created[0]!.detector_model).toBe(detectorModel);
  expect(maskAt(created[0]!.slices, NODULE.z, NODULE.x, NODULE.y)).toBe(1); // mặt nạ CAAF-ResUNet (bundle thử) tại tâm

  // quét lại khi đã có phân đoạn: phân đoạn giữ nguyên, không bị đánh dấu dirty
  await page.getByTestId("detect-run").click();
  await expect(page.getByTestId("detect-panel")).toHaveAttribute("data-status", "done");
  await expect(detail.getByTestId("dirty-badge")).toHaveAttribute("data-dirty", "0");
  expect((await fetchSegs(request, studyId)).details).toEqual(created);

  // --- Tải gói kết quả
  await page.getByTestId("package-open").last().click();
  const [download] = await Promise.all([page.waitForEvent("download"), page.getByTestId("package-confirm").click()]);
  const pkg = path.join(os.tmpdir(), `caafseg_e2e_detect_${Date.now()}.zip`);
  await download.saveAs(pkg);
  expect(fs.statSync(pkg).size).toBeGreaterThan(1000);

  // --- Xóa phiên rồi mở lại gói (backend tự nhận diện gói)
  expect((await request.delete(`/api/v1/studies/${studyId}`)).status()).toBe(204);
  await page.goto("/");
  await setUploadFile(page, pkg);
  await page.getByTestId("upload-start").click();
  await page.waitForURL(/\/studies\/[^/]+$/);
  const newId = studyIdFromUrl(page);
  expect(newId).not.toBe(studyId);
  await expect(page.getByTestId("study-kind")).toHaveAttribute("data-kind", "package");
  await expect(page.getByTestId("slice-canvas")).toHaveAttribute("data-ready", "1");

  const reopened = (await fetchSegs(request, newId)).details;
  expect(reopened).toHaveLength(1);
  const a = created[0]!;
  const b = reopened[0]!;
  expect(b.seed_source).toBe("auto_detect");
  expect(b.detector_model).toBe(detectorModel);
  expect(b.seed_source).toBe(a.seed_source);
  expect(b.detector_model).toBe(a.detector_model);
  expect(b.origin).toBe(a.origin);
  expect(b.slices).toEqual(a.slices);
  expect(b.measurements).toEqual(a.measurements);
  expect(b.flags).not.toContain("measurement_mismatch");
  await expect(page.getByTestId("seg-detail").getByTestId("seed-source-badge")).toHaveAttribute("data-seed-source", "auto_detect");
  await expect(page.getByTestId("seg-detail").getByTestId("seed-detector-model")).toHaveText(detectorModel);
  // phiên mới chưa quét: không còn gợi ý cũ
  await expect(page.getByTestId("detect-item")).toHaveCount(0);
  fs.rmSync(pkg, { force: true });
});

test("kịch bản 3 (phụ): Detector chưa nạp → nút tắt; 503 detector_busy → thông báo; Hủy khi đang quét", async ({ page }) => {
  // giả lập phản hồi máy chủ bằng page.route (không đổi backend thử)
  await page.route("**/api/v1/info", async (route) => {
    const res = await route.fetch();
    const j = await res.json();
    await route.fulfill({ response: res, json: { ...j, detector_available: false, detector_model: null } });
  });
  await uploadAndOpen(page, CT_FIXTURE);
  await expect(page.getByTestId("detect-run")).toBeDisabled();
  await expect(page.getByTestId("detect-unavailable")).toHaveText("Máy chủ chưa nạp Detector — chỉ phân đoạn bằng click thủ công.");
  await expect(page.getByTestId("detect-disclaimer")).toHaveText(DISCLAIMER_VI);
  await page.unroute("**/api/v1/info");

  // Detector bận → 503 detector_busy
  await page.route("**/detect", (route) =>
    route.fulfill({ status: 503, headers: { "Retry-After": "30" }, json: { error: { code: "detector_busy", message: "bận" }, request_id: "e2e" } }),
  );
  await page.reload();
  await expect(page.getByTestId("detect-run")).toBeEnabled();
  await page.getByTestId("detect-run").click();
  await expect(page.getByTestId("detect-error")).toHaveAttribute("data-code", "detector_busy");
  await expect(page.getByTestId("detect-error")).toContainText("Detector đang xử lý một lượt quét khác");
  await expect(page.getByTestId("seg-item")).toHaveCount(0);
  await page.unroute("**/detect");

  // quét chậm (giả lập CPU) → đồng hồ chạy, bấm Hủy (AbortController)
  await page.route("**/detect", async (route) => {
    await new Promise((r) => setTimeout(r, 4000));
    await route.abort().catch(() => undefined);
  });
  await page.getByTestId("detect-run").click();
  await expect(page.getByTestId("detect-running")).toBeVisible();
  await expect(page.getByTestId("detect-run")).toBeDisabled();
  await expect(page.getByTestId("detect-elapsed")).toHaveText("0:01", { timeout: 5000 });
  await page.getByTestId("detect-cancel").click();
  await expect(page.getByTestId("detect-cancelled")).toBeVisible();
  await expect(page.getByTestId("detect-running")).toHaveCount(0);
  await expect(page.getByTestId("detect-run")).toBeEnabled();
  await expect(page.getByTestId("seg-item")).toHaveCount(0);
});
