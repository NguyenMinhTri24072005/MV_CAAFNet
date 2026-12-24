/**
 * Client REST cho backend caafseg. Kiểu dữ liệu sinh từ `app/backend/openapi.json` (`schema.d.ts`, `pnpm gen:api`);
 * ở đây chỉ có lớp gọi fetch / XHR mỏng + xử lý lỗi `{error: {code, message}, request_id}` và đọc header phiên.
 */
import { sessionClock } from "../session";
import type { components } from "./schema";

export type Schemas = components["schemas"];
export type StudyInfo = Schemas["StudyInfo"];
export type StudyCreated = Schemas["StudyCreated"];
export type SegmentationSummary = Schemas["SegmentationSummary"];
export type SegmentationDetail = Schemas["SegmentationDetail"];
export type Measurements = Schemas["Measurements"];
export type InfoResponse = Schemas["InfoResponse"];
export type ModelsResponse = Schemas["ModelsResponse"];
export type PatchRequest = Schemas["PatchRequest"];
export type ManualRequest = Schemas["ManualRequest"];
export type SegmentRequest = Schemas["SegmentRequest"];
export type SeedSource = SegmentRequest["seed_source"];
export type Origin = SegmentationSummary["origin"];
export type UserOut = Schemas["UserOut"];
export type MeResponse = Schemas["MeResponse"];
export type AuditEntry = Schemas["AuditEntry"];
/** `POST /admin/reload-registry` là đường vận hành, không nằm trong openapi.json nên khai kiểu ở đây. */
export interface ReloadModelResponse {
  swapped: boolean;
  model: string | null;
  error: string | null;
}

export const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "";
export const API = `${API_BASE}/api/v1`;

/**
 * Header gửi kèm mọi yêu cầu. `X-CAAFSEG-CSRF`: trang web khác không gửi được header tùy biến nên không mượn được phiên đăng
 * nhập (SPECS §21.4). `ngrok-skip-browser-warning`: bỏ trang cảnh báo của ngrok miễn phí khi backend ở sau đường hầm.
 */
export const COMMON_HEADERS: Record<string, string> = {
  "X-CAAFSEG-CSRF": "1",
  ...(process.env.NEXT_PUBLIC_VIA_NGROK === "1" ? { "ngrok-skip-browser-warning": "1" } : {}),
};

const authListeners = new Set<() => void>();
/** Gọi lại khi máy chủ báo chưa đăng nhập / phiên đăng nhập đã hết hạn. */
export function onUnauthenticated(fn: () => void): () => void {
  authListeners.add(fn);
  return () => void authListeners.delete(fn);
}

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
    readonly requestId: string | null = null,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

function noteHeaders(h: Headers): void {
  const exp = h.get("X-Session-Expires-At");
  if (exp) sessionClock.update(exp, h.get("Date"));
}

async function errorFrom(status: number, bodyText: string): Promise<ApiError> {
  try {
    const j = JSON.parse(bodyText) as Partial<Schemas["ErrorResponse"]>;
    if (j.error) {
      if (status === 401 && j.error.code === "not_authenticated") authListeners.forEach((fn) => fn());
      return new ApiError(status, j.error.code, j.error.message, j.request_id ?? null);
    }
  } catch {
    /* không phải JSON (vd. lỗi proxy) */
  }
  return new ApiError(status, status === 0 ? "network_error" : "http_error", `HTTP ${status}`);
}

async function raw(path: string, init?: RequestInit): Promise<Response> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, { cache: "no-store", ...init, headers: { ...COMMON_HEADERS, ...(init?.headers as Record<string, string> | undefined) } });
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    throw new ApiError(0, "network_error", "Không kết nối được máy chủ");
  }
  noteHeaders(res.headers);
  if (!res.ok) throw await errorFrom(res.status, await res.text());
  return res;
}

async function json<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await raw(path, init);
  return (await res.json()) as T;
}

const jsonInit = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  me: () => json<MeResponse>("/api/v1/auth/me"),
  login: (username: string, password: string) => json<MeResponse>("/api/v1/auth/login", jsonInit("POST", { username, password })),
  logout: async () => void (await raw("/api/v1/auth/logout", { method: "POST" })),
  changePassword: async (current: string, next: string) =>
    void (await raw("/api/v1/auth/password", jsonInit("POST", { current_password: current, new_password: next }))),
  users: () => json<Schemas["UserList"]>("/api/v1/admin/users"),
  createUser: (username: string, password: string, role: UserOut["role"]) =>
    json<UserOut>("/api/v1/admin/users", jsonInit("POST", { username, password, role })),
  patchUser: (username: string, body: { active?: boolean; password?: string }) =>
    json<UserOut>(`/api/v1/admin/users/${encodeURIComponent(username)}`, jsonInit("PATCH", body)),
  audit: (q: { actor?: string; action?: string; beforeId?: number; limit: number }) => {
    const p = new URLSearchParams({ limit: String(q.limit) });
    if (q.actor?.trim()) p.set("actor", q.actor.trim().toLowerCase());
    if (q.action) p.set("action", q.action);
    if (q.beforeId) p.set("before_id", String(q.beforeId));
    return json<Schemas["AuditList"]>(`/api/v1/admin/audit?${p}`);
  },
  auditExportUrl: () => `${API}/admin/audit/export`,
  reloadModel: (kind: "seg" | "det") =>
    json<ReloadModelResponse | Schemas["ReloadDetectResponse"]>(
      `/api/v1/admin/${kind === "seg" ? "reload-registry" : "reload-detect-registry"}`, { method: "POST" }),
  info: () => json<InfoResponse>("/api/v1/info"),
  models: () => json<ModelsResponse>("/api/v1/models"),
  /** Đồng thời gia hạn phiên (TTL trượt). */
  getStudy: (id: string, signal?: AbortSignal) => json<StudyInfo>(`/api/v1/studies/${id}`, { signal }),
  deleteStudy: async (id: string) => void (await raw(`/api/v1/studies/${id}`, { method: "DELETE" })),
  listSegmentations: (id: string) =>
    json<Schemas["SegmentationList"]>(`/api/v1/studies/${id}/segmentations`),
  getSegmentation: (id: string, sid: string, layer: "mask" | "ai_raw" = "mask") =>
    json<SegmentationDetail>(`/api/v1/studies/${id}/segmentations/${sid}${layer === "ai_raw" ? "?layer=ai_raw" : ""}`),
  segment: (id: string, body: SegmentRequest) =>
    json<SegmentationDetail>(`/api/v1/studies/${id}/segmentations`, jsonInit("POST", body)),
  /**
   * Gợi ý nốt tự động (SPECS §16.2): chỉ chạy Detector, không tạo / sửa phân đoạn nào. CPU có thể mất vài phút — truyền
   * `signal` để hủy (`AbortController`); `503 detector_busy` / `detector_unavailable` thành `ApiError`.
   */
  detect: (id: string, body: Schemas["DetectRequest"], signal?: AbortSignal) =>
    json<Schemas["DetectResponse"]>(`/api/v1/studies/${id}/detect`, { ...jsonInit("POST", body), signal }),
  createManual: (id: string, body: ManualRequest) =>
    json<SegmentationDetail>(`/api/v1/studies/${id}/segmentations/manual`, jsonInit("POST", body)),
  patchSegmentation: (id: string, sid: string, body: PatchRequest) =>
    json<SegmentationDetail>(`/api/v1/studies/${id}/segmentations/${sid}`, jsonInit("PATCH", body)),
  deleteSegmentation: async (id: string, sid: string) =>
    void (await raw(`/api/v1/studies/${id}/segmentations/${sid}`, { method: "DELETE" })),
  async sliceBitmap(id: string, z: number, windowQuery: string, signal?: AbortSignal): Promise<ImageBitmap> {
    const res = await raw(`/api/v1/studies/${id}/slices/${z}?${windowQuery}`, { signal });
    // không chuyển đổi không gian màu / nội suy: 1 pixel PNG = 1 voxel
    return createImageBitmap(await res.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  },
  async sliceHu(id: string, z: number, size: number, signal?: AbortSignal): Promise<Int16Array> {
    const res = await raw(`/api/v1/studies/${id}/slices/${z}/hu`, { signal });
    const buf = await res.arrayBuffer();
    if (buf.byteLength !== size * 2) throw new ApiError(res.status, "bad_hu_size", "Mảng HU sai kích thước");
    return new Int16Array(buf);
  },
  /** Nạp mặt nạ NIfTI rời từ phần mềm ngoài (3D Slicer, ITK-SNAP…) → phân đoạn `manual` / `external_import`. */
  importMask: (id: string, file: File, note?: string) => {
    const form = new FormData();
    form.append("file", file, file.name);
    if (note && note.trim()) form.append("note", note);
    return json<SegmentationDetail>(`/api/v1/studies/${id}/segmentations/import`, { method: "POST", body: form });
  },
  exportUrl: (id: string, sid: string, format: "nifti" | "json" | "png") =>
    `${API}/studies/${id}/segmentations/${sid}/export?format=${format}`,
  packageUrl: (id: string, includeAiRaw = true) => `${API}/studies/${id}/export-package?include_ai_raw=${includeAiRaw}`,
};

export interface Progress {
  loaded: number;
  total: number | null;
}

/** Tải lên (1 tệp, hoặc `.mhd` + `.raw`) kèm tiến độ — fetch chưa có sự kiện tiến độ tải lên nên dùng XHR. */
export function uploadStudy(files: File[], onProgress?: (p: Progress) => void, signal?: AbortSignal): Promise<StudyCreated> {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    for (const f of files) form.append("files", f, f.name);
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API}/studies`);
    for (const [k, v] of Object.entries(COMMON_HEADERS)) xhr.setRequestHeader(k, v);
    xhr.responseType = "text";
    xhr.upload.onprogress = (e) => onProgress?.({ loaded: e.loaded, total: e.lengthComputable ? e.total : null });
    xhr.onerror = () => reject(new ApiError(0, "network_error", "Không kết nối được máy chủ"));
    xhr.onabort = () => reject(new DOMException("Đã hủy", "AbortError"));
    xhr.onload = async () => {
      const hdr = new Headers();
      const exp = xhr.getResponseHeader("X-Session-Expires-At");
      if (exp) hdr.set("X-Session-Expires-At", exp);
      const date = xhr.getResponseHeader("Date");
      if (date) hdr.set("Date", date);
      noteHeaders(hdr);
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText) as StudyCreated);
        } catch {
          reject(new ApiError(xhr.status, "bad_response", "Phản hồi không hợp lệ"));
        }
      } else {
        reject(await errorFrom(xhr.status, xhr.responseText));
      }
    };
    signal?.addEventListener("abort", () => xhr.abort());
    xhr.send(form);
  });
}

/** Tải một tệp (gói kết quả) có tiến độ; trả blob + tên tệp từ `Content-Disposition`. */
export async function downloadWithProgress(
  url: string,
  onProgress?: (p: Progress) => void,
  signal?: AbortSignal,
): Promise<{ blob: Blob; filename: string }> {
  const res = await raw(url.startsWith(API_BASE) && API_BASE ? url.slice(API_BASE.length) : url, { signal });
  const totalH = res.headers.get("Content-Length");
  const total = totalH ? Number(totalH) : null;
  const type = res.headers.get("Content-Type") ?? "application/octet-stream";
  const cd = res.headers.get("Content-Disposition") ?? "";
  const m = /filename\*?=(?:UTF-8'')?"?([^";]+)"?/i.exec(cd);
  const filename = m?.[1] ? decodeURIComponent(m[1]) : "caafseg_package.zip";
  if (!res.body) {
    const blob = await res.blob();
    onProgress?.({ loaded: blob.size, total: blob.size });
    return { blob, filename };
  }
  const reader = res.body.getReader();
  const chunks: Uint8Array<ArrayBuffer>[] = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value as Uint8Array<ArrayBuffer>);
    loaded += value.byteLength;
    onProgress?.({ loaded, total });
  }
  return { blob: new Blob(chunks, { type }), filename };
}

export function saveBlob(blob: Blob, filename: string): void {
  const a = document.createElement("a");
  const href = URL.createObjectURL(blob);
  a.href = href;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(href), 10_000);
}
