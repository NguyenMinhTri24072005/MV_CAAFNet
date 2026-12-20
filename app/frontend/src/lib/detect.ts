/**
 * Gợi ý nốt tự động (AI) — luồng 2 bước có bác sĩ duyệt (SPECS §16.3, OPEN_ISSUES `Z11`), phần không phụ thuộc React.
 *
 * - `DetectController` giữ trạng thái MỘT lượt quét (đang quét / kết quả / lỗi / hủy) và chỉ gọi `POST .../detect`.
 *   Nó KHÔNG giữ tham chiếu nào tới các phân đoạn: quét tự động không thể tạo / sửa / làm `dirty` mặt nạ nào (`Z11`).
 *   Phân đoạn chỉ sinh ra khi bác sĩ bấm "Phân đoạn điểm này" (`seedRequest` → `POST .../segmentations` với
 *   `seed_source: "auto_detect"` + `detector_model`).
 * - Lọc theo độ tin cậy (`filterCandidates`) làm ở client trên danh sách máy chủ trả về (không chạy lại Detector).
 * - Vòng tròn gợi ý trên canvas đổi voxel → màn hình qua HÀM DUY NHẤT `voxelCenterToScreen` (`markerToScreen`), nên đúng
 *   ở mọi mức zoom / pan và khi spacing `y` ≠ `x`.
 */
import { ApiError, type InfoResponse, type Schemas, type SegmentRequest } from "./api/client";
import type { MessageKey } from "./i18n/vi";
import { voxelCenterToScreen, type Geometry, type Point, type View } from "./viewer/transform";

export type DetectCandidate = Schemas["DetectCandidateOut"];
export type DetectResponse = Schemas["DetectResponse"];
export type DetectRequest = Schemas["DetectRequest"];

/** Số ứng viên xin máy chủ (Top-K, SPECS §16.2 mặc định 10). */
export const DETECT_MAX_CANDIDATES = 10;
/** Bán kính tối thiểu của vòng tròn trên màn hình (px) để nốt rất nhỏ vẫn thấy được. */
export const MIN_MARKER_PX = 6;

// ------------------------------------------------------------------------------------------------ khả dụng

export type DetectAvailability = { enabled: true; reason: null } | { enabled: false; reason: "checking" | "unavailable" };

/** Nút "Quét gợi ý nốt" chỉ bật khi máy chủ báo `detector_available === true` (graceful degradation, `Z9`). */
export function detectAvailability(server: Pick<InfoResponse, "detector_available"> | null | undefined): DetectAvailability {
  if (!server) return { enabled: false, reason: "checking" };
  return server.detector_available === true ? { enabled: true, reason: null } : { enabled: false, reason: "unavailable" };
}

// ------------------------------------------------------------------------------------------------ lọc & hiển thị

/** Ứng viên có `score ≥ minScore`, giữ thứ tự hạng của máy chủ (score giảm dần, `cid` 1..K). */
export function filterCandidates(candidates: readonly DetectCandidate[], minScore: number): DetectCandidate[] {
  const thr = Number.isFinite(minScore) ? minScore : 0;
  return candidates.filter((c) => c.score >= thr - 1e-9).sort((a, b) => b.score - a.score || a.cid - b.cid);
}

/** Độ tin cậy dạng phần trăm, 1 chữ số thập phân (`0.9578 → "95.8"`). */
export function scorePercent(score: number): string {
  return (Math.round(score * 1000) / 10).toFixed(1);
}

/** Khoảng thanh lọc: từ ngưỡng máy chủ đã áp dụng tới 1 (không thể hạ dưới ngưỡng đã quét). */
export function sliderRange(result: Pick<DetectResponse, "min_score"> | null): { min: number; max: number; step: number } {
  const lo = result ? Math.max(0, Math.min(1, result.min_score)) : 0;
  return { min: Math.floor(lo * 100) / 100, max: 1, step: 0.01 };
}

/** Đồng hồ đang quét `m:ss` (CPU thật có thể mất 2–4 phút). */
export function formatElapsed(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

const FLAG_KEYS: Record<string, MessageKey> = {
  lung_crop_fallback: "detect.flag.lung_crop_fallback",
  "out_of_domain:slice_thickness": "detect.flag.out_of_domain:slice_thickness",
  "out_of_domain:spacing": "detect.flag.out_of_domain:spacing",
};

/** Khóa i18n của cờ cảnh báo `/detect` (cờ lạ → `detect.flag.unknown`). */
export function flagKey(flag: string): MessageKey {
  return Object.hasOwn(FLAG_KEYS, flag) ? FLAG_KEYS[flag]! : "detect.flag.unknown";
}

/** Lỗi `/detect` có thông điệp riêng (`503 detector_busy` / `detector_unavailable`); `null` → dùng `describeError`. */
export function detectErrorKey(e: unknown): MessageKey | null {
  if (e instanceof ApiError) {
    if (e.code === "detector_busy") return "detect.errBusy";
    if (e.code === "detector_unavailable") return "detect.errUnavailable";
    if (e.code === "study_not_found") return "detect.errStudy";
  }
  return null;
}

// ------------------------------------------------------------------------------------------------ bước 2: phân đoạn

/** Thân `POST .../segmentations` khi bác sĩ bấm "Phân đoạn điểm này" trên một gợi ý (`Z11`). */
export function seedRequest(c: DetectCandidate, detectorModel: string, opts?: { model?: string | null }): SegmentRequest {
  const [z, y, x] = c.zyx;
  if (![z, y, x].every((v) => Number.isInteger(v))) throw new Error("ứng viên thiếu tọa độ voxel nguyên");
  return {
    click: { z: z!, y: y!, x: x! },
    seed_source: "auto_detect",
    detector_model: detectorModel,
    ...(opts?.model ? { model: opts.model } : {}),
  };
}

// ------------------------------------------------------------------------------------------------ vòng tròn trên canvas

export interface DetectMarker {
  cid: number;
  /** voxel (x, y) của tâm trên lát đang xem */
  x: number;
  y: number;
  /** bán kính thiết diện của khối cầu tại lát đang xem (mm) */
  radiusMm: number;
  selected: boolean;
}

/**
 * Vòng tròn hiện trên lát `z`: thiết diện của khối cầu (tâm `zyx`, đường kính `diameter_mm`) với lát `z`; ứng viên đang
 * chọn luôn hiện ở đúng lát tâm của nó dù đường kính nhỏ.
 */
export function markersForSlice(
  candidates: readonly DetectCandidate[],
  z: number,
  spacingZ: number,
  selectedCid: number | null,
): DetectMarker[] {
  const out: DetectMarker[] = [];
  for (const c of candidates) {
    const [cz, cy, cx] = c.zyx as [number, number, number];
    const r = Math.max(0, c.diameter_mm / 2);
    const dz = Math.abs(z - cz) * (spacingZ > 0 ? spacingZ : 1);
    const selected = c.cid === selectedCid;
    // thiết diện thật sự (dz < r); riêng ứng viên đang chọn luôn hiện ở lát tâm
    if (!(dz < r) && !(selected && z === cz)) continue;
    out.push({ cid: c.cid, x: cx, y: cy, radiusMm: dz < r ? Math.sqrt(r * r - dz * dz) : r, selected });
  }
  // vẽ ứng viên đang chọn sau cùng (nằm trên)
  return out.sort((a, b) => Number(a.selected) - Number(b.selected));
}

/**
 * Tâm (màn hình, px) và bán kính (px) của một vòng tròn gợi ý. Tâm đi qua `voxelCenterToScreen` (nghịch đảo của
 * `screenToVoxel`); bán kính theo trục x: `r_mm / spacing_x · zoom` — trục y cùng thang vì màn hình đã nhân `aspectY`
 * (= spacing_y / spacing_x), nên khối cầu hiện là đường tròn.
 */
export function markerToScreen(m: Pick<DetectMarker, "x" | "y" | "radiusMm">, view: View, geom: Geometry, spacingX: number): { center: Point; radius: number } {
  const center = voxelCenterToScreen(m.x, m.y, view, geom);
  const sx = spacingX > 0 ? spacingX : 1;
  return { center, radius: Math.max(MIN_MARKER_PX, (m.radiusMm / sx) * view.zoom) };
}

// ------------------------------------------------------------------------------------------------ bộ điều khiển

export type DetectStatus = "idle" | "running" | "done" | "error" | "cancelled";

export interface DetectState {
  status: DetectStatus;
  /** `performance.now()`/`Date.now()` lúc bắt đầu lượt đang chạy */
  startedAt: number | null;
  result: DetectResponse | null;
  error: unknown;
  /** ngưỡng lọc ở client (≥ `result.min_score`) */
  minScore: number;
  showMarkers: boolean;
  selectedCid: number | null;
}

export type DetectFn = (signal: AbortSignal) => Promise<DetectResponse>;

const INITIAL: DetectState = {
  status: "idle", startedAt: null, result: null, error: null, minScore: 0, showMarkers: true, selectedCid: null,
};

/**
 * Trạng thái quét của một ca (một lượt tại một thời điểm, khớp `503 detector_busy` phía máy chủ). Bất biến: mỗi thay đổi
 * tạo đối tượng `state` mới để `useSyncExternalStore` so sánh được. Không chạm tới phân đoạn nào (`Z11`).
 */
export class DetectController {
  private _state: DetectState = { ...INITIAL };
  private listeners = new Set<() => void>();
  private ac: AbortController | null = null;
  private runId = 0;

  constructor(private readonly now: () => number = () => Date.now()) {}

  get state(): DetectState {
    return this._state;
  }
  getState = (): DetectState => this._state;
  subscribe = (l: () => void): (() => void) => {
    this.listeners.add(l);
    return () => void this.listeners.delete(l);
  };

  private set(patch: Partial<DetectState>): void {
    this._state = { ...this._state, ...patch };
    this.listeners.forEach((l) => l());
  }

  get running(): boolean {
    return this._state.status === "running";
  }

  /** Chạy một lượt quét. Lượt đang chạy → bỏ qua (trả `null`). Hủy → trạng thái `cancelled`, giữ kết quả cũ. */
  async run(fn: DetectFn): Promise<DetectResponse | null> {
    if (this.running) return null;
    const id = ++this.runId;
    const ac = new AbortController();
    this.ac = ac;
    this.set({ status: "running", startedAt: this.now(), error: null });
    try {
      const res = await fn(ac.signal);
      if (id !== this.runId) return null;
      if (ac.signal.aborted) {
        this.set({ status: "cancelled", startedAt: null });
        return null;
      }
      const top = res.candidates[0]?.cid ?? null;
      this.set({ status: "done", startedAt: null, result: res, minScore: res.min_score, selectedCid: top });
      return res;
    } catch (e) {
      if (id !== this.runId) return null;
      const aborted = ac.signal.aborted || (e instanceof DOMException && e.name === "AbortError");
      this.set(aborted ? { status: "cancelled", startedAt: null } : { status: "error", startedAt: null, error: e });
      return null;
    } finally {
      if (this.ac === ac) this.ac = null;
    }
  }

  /** Hủy lượt đang chạy (`AbortController`); máy chủ có thể vẫn chạy nốt lượt đó → lượt kế tiếp có thể nhận `detector_busy`. */
  cancel(): void {
    if (!this.running) return;
    this.ac?.abort();
  }

  setMinScore(v: number): void {
    const lo = this._state.result?.min_score ?? 0;
    const minScore = Math.max(lo, Math.min(1, Number.isFinite(v) ? v : lo));
    const visible = this._state.result ? filterCandidates(this._state.result.candidates, minScore) : [];
    const keep = visible.some((c) => c.cid === this._state.selectedCid) ? this._state.selectedCid : (visible[0]?.cid ?? null);
    this.set({ minScore, selectedCid: keep });
  }

  setShowMarkers(v: boolean): void {
    this.set({ showMarkers: v });
  }

  select(cid: number | null): DetectCandidate | null {
    const c = cid === null ? null : (this._state.result?.candidates.find((x) => x.cid === cid) ?? null);
    this.set({ selectedCid: c ? c.cid : null });
    return c;
  }

  /** Ứng viên đang hiển thị sau khi lọc. */
  visible(): DetectCandidate[] {
    return this._state.result ? filterCandidates(this._state.result.candidates, this._state.minScore) : [];
  }

  selected(): DetectCandidate | null {
    return this.visible().find((c) => c.cid === this._state.selectedCid) ?? null;
  }

  /** Gỡ ca (rời trang / xóa phiên): hủy lượt đang chạy, bỏ kết quả (người nghe vẫn giữ, an toàn với StrictMode). */
  dispose(): void {
    this.runId++;
    this.ac?.abort();
    this.ac = null;
    this.set({ ...INITIAL });
  }
}
