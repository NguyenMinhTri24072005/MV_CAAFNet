import { defineConfig, devices } from "@playwright/test";

/**
 * E2E (SPECS §13.3 kịch bản 1–2, §16.3 kịch bản 3 — gợi ý nốt tự động). Hai chế độ:
 *  - Mặc định (Local): tự dựng backend thử (`tests/e2e/serve_backend.py`, bundle ONNX + Detector tổng hợp) + `next dev`.
 *  - CI / docker compose: đặt `E2E_BASE_URL` (proxy phía trước) và đường dẫn CT mẫu có nốt tại voxel z=20, y=48, x=48
 *    như `serve_backend.py`: `E2E_CT_FIXTURE` (NIfTI), `E2E_CT_DICOM_ZIP`, `E2E_CT_MHD` (`.raw` cùng tên bên cạnh) — khi đó
 *    không dựng server nào.
 * `PW_CHANNEL=msedge|chrome` dùng trình duyệt đã cài sẵn thay vì tải Chromium của Playwright.
 */
const BACKEND_PORT = process.env.E2E_BACKEND_PORT ?? "8765";
const FRONTEND_PORT = process.env.E2E_FRONTEND_PORT ?? "3100";
const external = process.env.E2E_BASE_URL;

export default defineConfig({
  testDir: "tests/e2e",
  timeout: 180_000,
  expect: { timeout: 20_000 },
  fullyParallel: false,
  workers: 1,
  retries: process.env.CI ? 1 : 0,
  reporter: [["list"], ["html", { open: "never" }]],
  use: {
    baseURL: external ?? `http://127.0.0.1:${FRONTEND_PORT}`,
    acceptDownloads: true,
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"], viewport: { width: 1500, height: 950 }, channel: process.env.PW_CHANNEL || undefined },
    },
  ],
  webServer: external
    ? undefined
    : [
        {
          command: "uv run --project ../backend python tests/e2e/serve_backend.py",
          url: `http://127.0.0.1:${BACKEND_PORT}/readyz`,
          timeout: 180_000,
          reuseExistingServer: !process.env.CI,
          env: { E2E_BACKEND_PORT: BACKEND_PORT },
        },
        {
          command: `pnpm exec next dev -p ${FRONTEND_PORT}`,
          url: `http://127.0.0.1:${FRONTEND_PORT}`,
          timeout: 180_000,
          reuseExistingServer: !process.env.CI,
          env: { BACKEND_URL: `http://127.0.0.1:${BACKEND_PORT}`, NEXT_TELEMETRY_DISABLED: "1" },
        },
      ],
});
