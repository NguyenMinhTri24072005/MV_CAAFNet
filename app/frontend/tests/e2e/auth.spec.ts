import { expect, test, type Page } from "@playwright/test";
import { CT_FIXTURE, clickVoxel, gotoSlice, NODULE, setUploadFile, studyIdFromUrl } from "./helpers";

/** `pnpm e2e:auth` — đăng nhập, phân quyền và nhật ký trên bản build thật, mở qua IP mạng nội bộ (SPECS §21.2, §21.4). */
const pw = (name: string) => `mat-khau-thu-${name}`;

async function login(page: Page, name: string, password = pw(name)) {
  await page.locator("#login-user").fill(name);
  await page.locator("#login-pass").fill(password);
  await page.getByTestId("login-submit").click();
}

async function openCase(page: Page): Promise<string> {
  await setUploadFile(page, CT_FIXTURE);
  await page.getByTestId("upload-start").click();
  await page.waitForURL(/\/studies\/[^/]+$/);
  await expect(page.getByTestId("slice-canvas")).toHaveAttribute("data-ready", "1");
  return studyIdFromUrl(page);
}

test("đăng nhập, làm trọn một ca, người khác không mở được, nhật ký ghi đủ", async ({ browser }) => {
  const an = await (await browser.newContext()).newPage();
  await an.goto("/");
  await expect(an.getByTestId("login-form")).toBeVisible();
  await expect(an.getByTestId("upload-input")).toHaveCount(0);
  await login(an, "e2e.an", "sai-mat-khau");
  await expect(an.getByTestId("login-error")).toBeVisible();
  await login(an, "e2e.an");
  await expect(an.getByTestId("account-name")).toHaveText("e2e.an");
  const id = await openCase(an);
  await gotoSlice(an, NODULE.z);
  await an.getByTestId("tool-click").click();
  await clickVoxel(an, NODULE.x, NODULE.y);
  await expect(an.locator(".seg-list li")).toHaveCount(1);

  const binh = await (await browser.newContext()).newPage();
  await binh.goto(`/studies/${id}`);
  await login(binh, "e2e.binh");
  await expect(binh.getByTestId("study-expired")).toBeVisible(); // giống hệt ca không tồn tại
  await binh.goto("/admin");
  await expect(binh.getByTestId("admin-forbidden")).toBeVisible();

  const admin = await (await browser.newContext()).newPage();
  await admin.goto("/");
  await login(admin, "e2e.admin");
  await admin.waitForURL(/\/admin$/); // quản trị không vào trang ca chụp
  const audit = admin.getByTestId("audit-table");
  await expect(audit.locator("tr[data-action=upload]")).toContainText("e2e.an");
  await expect(audit.locator("tr[data-action=segment]")).toContainText(id.slice(0, 8));
  await expect(audit.locator("tr[data-action=open][data-result=denied]")).toContainText("e2e.binh");
  const host = new URL(admin.url()).hostname;
  await expect(audit.locator("tr[data-action=upload]")).toContainText(host); // IP thật của người dùng, không phải của proxy

  await admin.getByTestId("new-username").fill("e2e.chi");
  await admin.getByTestId("new-password").fill("mat-khau-tam-01");
  await admin.getByTestId("create-user").click();
  await expect(admin.locator("tr[data-user='e2e.chi']")).toBeVisible();
  admin.on("dialog", (d) => void d.accept());
  await admin.locator("tr[data-user='e2e.an'] .btn-danger").click();
  await expect(admin.locator("tr[data-user='e2e.an'] .badge-warn")).toBeVisible();
  await admin.getByTestId("reload-seg").click();
  await expect(admin.getByTestId("reload-result")).toContainText("caafseg-test-threshold");
  await an.reload(); // khóa tài khoản là mất quyền ngay
  await expect(an.getByTestId("login-form")).toBeVisible();
  await admin.locator("tr[data-user='e2e.an'] .btn").last().click();
  await expect(admin.locator("tr[data-user='e2e.an'] .badge-ok")).toBeVisible();
});

test("phiên hết hạn giữa chừng: đăng nhập lại tại chỗ, trang đang làm vẫn còn", async ({ page, context }) => {
  await page.goto("/");
  await login(page, "e2e.binh");
  const id = await openCase(page);
  await gotoSlice(page, 12);
  await context.clearCookies();
  await page.getByTestId("slice-range").fill("15");
  await expect(page.getByTestId("login-expired")).toBeVisible();
  await expect(page.locator("#login-user")).toHaveValue("e2e.binh");
  await page.locator("#login-pass").fill(pw("e2e.binh"));
  await page.getByTestId("login-submit").click();
  await expect(page.getByTestId("login-expired")).toHaveCount(0);
  await expect(page.getByTestId("slice-canvas")).toHaveAttribute("data-z", "15");
  await gotoSlice(page, 16);
  expect(studyIdFromUrl(page)).toBe(id);
  await page.getByTestId("logout").click();
  await expect(page.getByTestId("login-form")).toBeVisible();
});
