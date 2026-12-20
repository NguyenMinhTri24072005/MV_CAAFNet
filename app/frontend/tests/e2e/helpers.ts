import { expect, type APIRequestContext, type Page } from "@playwright/test";
import path from "node:path";
import { rleDecode } from "../../src/lib/viewer/rle";
import { voxelCenterToScreen } from "../../src/lib/viewer/transform";

// Playwright biên dịch spec sang CommonJS nên có `__dirname`
const HERE = __dirname;
/** CT mẫu: nốt cầu r = 6 mm tâm tại (z, y, x) = (20, 48, 48), spacing (1,0 / 0,7 / 0,7) mm. */
const TMP = path.join(HERE, ".tmp");
export const CT_FIXTURE = process.env.E2E_CT_FIXTURE ?? path.join(TMP, "ct_sample.nii.gz");

/**
 * Cùng khối cầu ở 3 định dạng tải lên (`serve_backend.py` sinh ra; CI đặt đường dẫn qua biến môi trường).
 * `files` là các tệp chọn cùng lúc ở ô tải lên (MHD cần cả `.mhd` + `.raw`); `sourceFormat` là giá trị backend báo.
 */
export const CT_FORMATS = [
  { label: "DICOM zip", sourceFormat: "dicom_zip", files: [process.env.E2E_CT_DICOM_ZIP ?? path.join(TMP, "ct_sample_dicom.zip")] },
  { label: "NIfTI", sourceFormat: "nifti", files: [CT_FIXTURE] },
  {
    label: "MHD",
    sourceFormat: "mhd",
    files: process.env.E2E_CT_MHD
      ? [process.env.E2E_CT_MHD, process.env.E2E_CT_MHD.replace(/\.mhd$/i, ".raw")]
      : [path.join(TMP, "ct_sample.mhd"), path.join(TMP, "ct_sample.raw")],
  },
] as const;
export const NODULE = { z: 20, y: 48, x: 48 } as const;
export const NX = 96;
export const NY = 96;

/**
 * Voxel (x, y) của lát đang hiển thị → tọa độ client (px) để `page.mouse` thao tác — DÙNG CHÍNH hàm
 * `voxelCenterToScreen` của ứng dụng (cùng zoom/pan/aspect đọc từ canvas), không có công thức riêng.
 */
export async function voxelToClient(page: Page, x: number, y: number): Promise<{ x: number; y: number }> {
  const canvas = page.getByTestId("slice-canvas");
  const d = await canvas.evaluate((el) => {
    const c = el as HTMLCanvasElement;
    const r = c.getBoundingClientRect();
    return {
      zoom: Number(c.dataset.zoom), panX: Number(c.dataset.panX), panY: Number(c.dataset.panY),
      aspectY: Number(c.dataset.aspectY), nx: Number(c.dataset.nx), ny: Number(c.dataset.ny), left: r.left, top: r.top,
    };
  });
  const p = voxelCenterToScreen(x, y, { zoom: d.zoom, panX: d.panX, panY: d.panY }, { nx: d.nx, ny: d.ny, aspectY: d.aspectY });
  return { x: d.left + p.x, y: d.top + p.y };
}

export async function gotoSlice(page: Page, z: number): Promise<void> {
  await page.getByTestId("slice-range").fill(String(z));
  const canvas = page.getByTestId("slice-canvas");
  await expect(canvas).toHaveAttribute("data-z", String(z));
  await expect(canvas).toHaveAttribute("data-ready", "1");
  await expect(canvas).toHaveAttribute("data-hu-ready", "1");
}

export async function clickVoxel(page: Page, x: number, y: number): Promise<void> {
  const p = await voxelToClient(page, x, y);
  await page.mouse.click(p.x, p.y);
}

/** Di chuột tới voxel và kiểm trạng thái "Con trỏ: x= y= z=" khớp — chứng minh voxelCenterToScreen ↔ screenToVoxel nhất quán. */
export async function expectCursorAt(page: Page, x: number, y: number, z: number): Promise<void> {
  const p = await voxelToClient(page, x, y);
  await page.mouse.move(p.x, p.y);
  await expect(page.getByTestId("canvas-status")).toContainText(`x=${x} y=${y} z=${z}`);
}

/** Chọn tệp ở ô tải lên duy nhất (đợi hydrate xong, nếu không React chưa nhận sự kiện `change`). */
export async function setUploadFile(page: Page, file: string | readonly string[]): Promise<void> {
  const input = page.getByTestId("upload-input");
  await expect(input).toBeEnabled();
  await input.setInputFiles(typeof file === "string" ? file : [...file]);
  await expect(page.getByTestId("upload-selected")).toBeVisible();
}

/** Tải CT mới qua ô tải lên duy nhất và đợi trình xem sẵn sàng; trả `study_id` từ URL. */
export async function uploadAndOpen(page: Page, file: string | readonly string[]): Promise<string> {
  await page.goto("/");
  await expect(page.getByTestId("research-banner")).toBeVisible();
  await setUploadFile(page, file);
  await page.getByTestId("upload-start").click();
  await page.waitForURL(/\/studies\/[^/]+$/);
  const canvas = page.getByTestId("slice-canvas");
  await expect(canvas).toHaveAttribute("data-ready", "1");
  return studyIdFromUrl(page);
}

export function studyIdFromUrl(page: Page): string {
  const m = /\/studies\/([^/?#]+)/.exec(page.url());
  if (!m) throw new Error(`URL không có study id: ${page.url()}`);
  return m[1]!;
}

export interface SegDetail {
  sid: string;
  origin: string;
  note: string | null;
  revision: number;
  flags: string[];
  has_ai_raw: boolean;
  measurements: Record<string, unknown>;
  slices: Record<string, number[]>;
  provenance_verified: boolean;
  /** Phase 16 (`Z11`): nguồn điểm khởi tạo của mặt nạ AI + Detector sinh gợi ý */
  seed_source?: "manual_click" | "auto_detect" | null;
  detector_model?: string | null;
}

export async function fetchSegs(request: APIRequestContext, studyId: string): Promise<{ details: SegDetail[]; aiRaw: Record<string, Record<string, number[]>> }> {
  const list = await (await request.get(`/api/v1/studies/${studyId}/segmentations`)).json();
  const details: SegDetail[] = [];
  const aiRaw: Record<string, Record<string, number[]>> = {};
  for (const s of list.segmentations as Array<{ sid: string; has_ai_raw: boolean }>) {
    details.push(await (await request.get(`/api/v1/studies/${studyId}/segmentations/${s.sid}`)).json());
    if (s.has_ai_raw) aiRaw[s.sid] = (await (await request.get(`/api/v1/studies/${studyId}/segmentations/${s.sid}?layer=ai_raw`)).json()).slices;
  }
  details.sort((a, b) => a.sid.localeCompare(b.sid));
  return { details, aiRaw };
}

/** Giá trị mặt nạ tại voxel (x, y) của lát `z` từ RLE của server. */
export function maskAt(slices: Record<string, number[]>, z: number, x: number, y: number): number {
  const counts = slices[String(z)];
  if (!counts) return 0;
  return rleDecode(counts, NX * NY)[y * NX + x]!;
}
