/**
 * Hai kịch bản E2E của SPECS §13.3. Toạ độ thao tác là toạ độ VOXEL xác định trước, đổi sang toạ độ màn hình bằng
 * cùng hàm `voxelCenterToScreen`/`screenToVoxel` mà viewer dùng (xem helpers.ts).
 */
import { expect, test } from "@playwright/test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  CT_FIXTURE, CT_FORMATS, NODULE, clickVoxel, expectCursorAt, fetchSegs, gotoSlice, maskAt, setUploadFile, studyIdFromUrl, uploadAndOpen,
} from "./helpers";

test.beforeAll(() => {
  for (const f of CT_FORMATS.flatMap((c) => c.files)) expect(fs.existsSync(f), `thiếu CT mẫu ${f}`).toBe(true);
});

// Kịch bản 1 chạy trên cả 3 định dạng tải lên (PLAN 12.3): cùng khối cầu nên cùng voxel nốt, cùng số đo.
for (const fmt of CT_FORMATS) {
  test(`kịch bản 1 [${fmt.label}]: tải ca mẫu → click → nhận mặt nạ → xuất NIfTI`, async ({ page, request }) => {
    const studyId = await uploadAndOpen(page, fmt.files);
    await expect(page.getByTestId("research-banner")).toContainText("Công cụ nghiên cứu, không dùng cho chẩn đoán");
    const info = await (await request.get(`/api/v1/studies/${studyId}`)).json();
    expect(info.source_format).toBe(fmt.sourceFormat);
    expect(info.shape_zyx).toEqual([40, 96, 96]);
    expect(info.spacing_zyx_mm[0]).toBeCloseTo(1.0, 5);
    expect(info.spacing_zyx_mm[1]).toBeCloseTo(0.7, 5);
    expect(info.spacing_zyx_mm[2]).toBeCloseTo(0.7, 5);
    await gotoSlice(page, NODULE.z);
    await expectCursorAt(page, NODULE.x, NODULE.y, NODULE.z);
    // HU dưới con trỏ lấy từ slices/{z}/hu: tâm nốt là mô mềm (0 HU)
    await expect(page.getByTestId("canvas-status")).toContainText("HU = 0");

    await page.getByTestId("tool-click").click();
    await clickVoxel(page, NODULE.x, NODULE.y);
    const item = page.getByTestId("seg-item").first();
    await expect(item).toBeVisible();
    await expect(page.getByTestId("origin-badge")).toHaveAttribute("data-origin", "ai");
    await expect(page.getByTestId("measure-volume_mm3")).toBeVisible();
    await expect(page.getByTestId("model-id")).not.toHaveCount(0);

    // khối cầu r = 6 mm → V ≈ 905 mm³ (tolerance rộng vì rời rạc hóa)
    const vol = Number((await page.getByTestId("measure-volume_mm3").locator("td").innerText()).replace(/[^\d.]/g, ""));
    expect(vol).toBeGreaterThan(600);
    expect(vol).toBeLessThan(1300);

    const [download] = await Promise.all([page.waitForEvent("download"), page.getByTestId("export-nifti").click()]);
    const out = path.join(os.tmpdir(), `caafseg_e2e_${Date.now()}.nii.gz`);
    await download.saveAs(out);
    const bytes = fs.readFileSync(out);
    expect(bytes.length).toBeGreaterThan(100);
    expect([bytes[0], bytes[1]]).toEqual([0x1f, 0x8b]); // gzip

    // nạp lại chính mặt nạ vừa xuất như một mặt nạ NIfTI rời (`segmentations/import`): cùng hình học → phân đoạn
    // `manual` mới, nguồn gốc chưa xác thực, mặt nạ trùng từng voxel với bản AI
    await page.getByTestId("import-mask-input").setInputFiles(out);
    await expect(page.getByTestId("seg-item")).toHaveCount(2);
    await expect(page.getByTestId("seg-detail").getByTestId("origin-badge")).toHaveAttribute("data-origin", "manual");
    const segs = await fetchSegs(request, studyId);
    expect(segs.details.map((d) => d.origin)).toEqual(["ai", "manual"]);
    expect(segs.details[1]!.slices).toEqual(segs.details[0]!.slices);
    expect(segs.details[1]!.provenance_verified).toBe(false);
    fs.rmSync(out, { force: true });
  });
}

test("kịch bản 2: vòng đời chỉnh sửa & gói kết quả (round-trip 100%)", async ({ page, request }) => {
  const studyId = await uploadAndOpen(page, CT_FIXTURE);
  await gotoSlice(page, NODULE.z);

  // --- 1) AI tại tâm nốt
  await page.getByTestId("tool-click").click();
  await clickVoxel(page, NODULE.x, NODULE.y);
  await expect(page.getByTestId("origin-badge")).toHaveAttribute("data-origin", "ai");
  const volBefore = (await page.getByTestId("measure-volume_mm3").locator("td").innerText()).trim();
  const aiSid = (await page.getByTestId("seg-item").first().getAttribute("data-sid"))!;
  const before0 = (await fetchSegs(request, studyId)).details[0]!;
  expect(maskAt(before0.slices, NODULE.z, NODULE.x, NODULE.y)).toBe(1);
  expect(maskAt(before0.slices, NODULE.z, 70, 48)).toBe(0);

  // --- 2) Brush: thêm một chấm ngoài khối cầu tại voxel (70, 48) (bán kính 2 px, tắt kẹp HU để chỉ thử cọ)
  await page.getByTestId("tool-brush").click();
  await page.getByTestId("clamp-toggle").uncheck();
  await page.getByTestId("brush-radius").fill("2");
  await clickVoxel(page, 70, 48);
  await expect(page.getByTestId("dirty-badge")).toHaveAttribute("data-dirty", "1");
  await expect(page.getByTestId("undo")).toBeEnabled();

  // --- 3) Polygon (chế độ xóa): hình vuông tâm-voxel [44..52]² → xóa voxel x, y ∈ [44, 51]
  await page.getByTestId("tool-polygon").click();
  await page.getByTestId("region-erase").check();
  for (const [x, y] of [[44, 44], [52, 44], [52, 52], [44, 52]] as const) await clickVoxel(page, x, y);
  await page.keyboard.press("Enter");

  // --- 4) Lưu: số đo đổi, origin = ai_edited, chỉ lát đã đổi được gửi
  const patchReq = page.waitForRequest((r) => r.method() === "PATCH" && r.url().includes(`/segmentations/${aiSid}`));
  await page.getByTestId("save-seg").click();
  const body = (await patchReq).postDataJSON() as { base_revision: number; slices: Record<string, unknown> };
  expect(body.base_revision).toBe(1);
  expect(Object.keys(body.slices)).toEqual([String(NODULE.z)]);
  await expect(page.getByTestId("dirty-badge")).toHaveAttribute("data-dirty", "0");
  await expect(page.getByTestId("origin-badge")).toHaveAttribute("data-origin", "ai_edited");
  const volAfter = (await page.getByTestId("measure-volume_mm3").locator("td").innerText()).trim();
  expect(volAfter).not.toBe(volBefore);
  await expect(page.getByTestId("ai-vs-edited")).toBeVisible();
  const edited = (await fetchSegs(request, studyId)).details[0]!;
  expect(edited.origin).toBe("ai_edited");
  expect(maskAt(edited.slices, NODULE.z, 70, 48)).toBe(1); // Brush đã thêm
  expect(maskAt(edited.slices, NODULE.z, 48, 48)).toBe(0); // Polygon đã xóa
  expect(maskAt(edited.slices, NODULE.z, 44, 44)).toBe(0);
  expect(maskAt(edited.slices, NODULE.z, 51, 51)).toBe(0);
  expect(maskAt(edited.slices, NODULE.z, 52, 48)).toBe(1); // ngoài đa giác, trong khối cầu: còn nguyên

  // lớp AI gốc bật được và vẫn giữ nguyên mặt nạ gốc
  await page.getByTestId("ai-raw-toggle").check();
  await expect(page.getByTestId("ai-raw-toggle")).toBeChecked();

  // --- 5) Phân đoạn vẽ tay mới (không AI) tại lát 22 + ghi chú
  await gotoSlice(page, 22);
  await page.getByTestId("new-manual").click();
  await page.getByTestId("tool-brush").click();
  await page.getByTestId("brush-radius").fill("3");
  await clickVoxel(page, 30, 30);
  await expect(page.getByTestId("note-reminder")).toContainText("Không nhập");
  await page.getByTestId("seg-note").fill("tổn thương thùy trên phải");
  await page.getByTestId("save-seg").click();
  await expect(page.getByTestId("seg-item")).toHaveCount(2);
  await expect(page.getByTestId("seg-detail").getByTestId("origin-badge")).toHaveAttribute("data-origin", "manual");

  // --- 6) Tải gói kết quả (có thông báo trách nhiệm lưu trữ)
  await page.getByTestId("package-open").last().click();
  await expect(page.getByTestId("package-notice")).toContainText("chịu trách nhiệm lưu trữ");
  const [download] = await Promise.all([page.waitForEvent("download"), page.getByTestId("package-confirm").click()]);
  const pkg = path.join(os.tmpdir(), `caafseg_e2e_pkg_${Date.now()}.zip`);
  await download.saveAs(pkg);
  expect(fs.statSync(pkg).size).toBeGreaterThan(1000);

  // trạng thái "trước" lấy từ server để so sánh 100%
  const infoBefore = await (await request.get(`/api/v1/studies/${studyId}`)).json();
  const snapshot = await fetchSegs(request, studyId);
  expect(snapshot.details.map((d) => d.origin).sort()).toEqual(["ai_edited", "manual"]);

  // --- 7) DELETE phiên, rồi tải lên DUY NHẤT gói vừa tải (ô tải lên để ở chế độ "CT mới": backend tự nhận diện gói)
  expect((await request.delete(`/api/v1/studies/${studyId}`)).status()).toBe(204);
  await page.goto("/");
  await setUploadFile(page, pkg);
  await page.getByTestId("upload-start").click();
  await page.waitForURL(/\/studies\/[^/]+$/);
  const newId = studyIdFromUrl(page);
  expect(newId).not.toBe(studyId);
  await expect(page.getByTestId("study-kind")).toHaveAttribute("data-kind", "package");
  await expect(page.getByTestId("slice-canvas")).toHaveAttribute("data-ready", "1");

  // --- 8) Khớp 100%: số lát, mọi mặt nạ (RLE từng lát), số đo, origin, ghi chú, lớp AI gốc; không có measurement_mismatch
  const infoAfter = await (await request.get(`/api/v1/studies/${newId}`)).json();
  expect(infoAfter.shape_zyx).toEqual(infoBefore.shape_zyx);
  expect(infoAfter.spacing_zyx_mm).toEqual(infoBefore.spacing_zyx_mm);
  const after = await fetchSegs(request, newId);
  expect(after.details.length).toBe(snapshot.details.length);
  for (let i = 0; i < snapshot.details.length; i++) {
    const a = snapshot.details[i]!;
    const b = after.details[i]!;
    expect(b.origin, `origin ${a.sid}`).toBe(a.origin);
    expect(b.note, `note ${a.sid}`).toBe(a.note);
    expect(b.slices, `RLE ${a.sid}`).toEqual(a.slices);
    expect(b.measurements, `số đo ${a.sid}`).toEqual(a.measurements);
    expect(b.has_ai_raw).toBe(a.has_ai_raw);
    expect(b.flags).not.toContain("measurement_mismatch");
    expect(b.provenance_verified).toBe(false);
  }
  expect(after.aiRaw).toEqual(snapshot.aiRaw);
  expect(Object.keys(after.aiRaw)).toHaveLength(1);

  // giao diện: nhãn nguồn gốc tự khai báo + ghi chú + không cảnh báo mismatch
  await expect(page.getByTestId("unverified-label").first()).toContainText("do gói tự khai báo");
  await expect(page.getByTestId("package-warnings")).toHaveCount(0);
  await page.getByTestId("nav-results").click();
  await expect(page.getByTestId("result-card")).toHaveCount(2);
  await expect(page.getByTestId("result-note")).toContainText("tổn thương thùy trên phải");
  await expect(page.locator('[data-flag="measurement_mismatch"]')).toHaveCount(0);

  // vị trí voxel đã sửa vẫn đúng trên server sau khi mở lại
  const reopened = after.details.find((d) => d.origin === "ai_edited")!;
  expect(maskAt(reopened.slices, NODULE.z, 70, 48)).toBe(1);
  expect(maskAt(reopened.slices, NODULE.z, 48, 48)).toBe(0);
  fs.rmSync(pkg, { force: true });
});
