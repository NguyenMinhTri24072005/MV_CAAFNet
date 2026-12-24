/**
 * Tải nền ảnh lát của cả khối (một cửa sổ hiển thị) để kéo trục Z không phải chờ mạng (Option 2: backend ở Colab).
 *
 * - Giữ **PNG nén** (≈ 0,2 MB/lát) chứ không giữ ảnh đã giải mã (1 MB/lát), nên ca 300 lát tốn cỡ 70 MB RAM.
 * - Lát đang xem luôn được tải trước, kế đến các lát phía trước theo hướng kéo, rồi lan dần ra hai phía.
 * - Kéo tiếp **không** hủy lượt đang tải: dữ liệu về muộn vẫn dùng được khi quay lại.
 * - Nền dùng ≤ 3 kết nối, lát đang xem được thêm 1: trình duyệt chỉ mở 6 kết nối HTTP/1.1 mỗi máy chủ, phần còn lại dành
 *   cho HU, phân đoạn, tự lưu và lượt quét.
 */
export const BACKGROUND_CONNECTIONS = 3;
export const LOOKAHEAD = 15;
const MAX_FAILURES = 3;

/** Lát kế tiếp cần tải (`null` = đủ): lát `z`, `LOOKAHEAD` lát theo hướng `dir`, rồi gần `z` nhất. */
export function nextSlice(z: number, dir: 1 | -1, nz: number, needed: (z: number) => boolean): number | null {
  const ok = (v: number) => v >= 0 && v < nz && needed(v);
  for (let d = 0; d <= LOOKAHEAD; d++) if (ok(z + dir * d)) return z + dir * d;
  for (let d = 1; d < nz; d++) {
    if (ok(z + dir * d)) return z + dir * d;
    if (ok(z - dir * d)) return z - dir * d;
  }
  return null;
}

interface Waiter {
  resolve: (b: Blob) => void;
  reject: (e: unknown) => void;
}

export class SlicePreloader {
  private readonly blobs = new Map<number, Blob>();
  private readonly inflight = new Set<number>();
  private readonly waiters = new Map<number, Waiter[]>();
  private ac: AbortController | null = null;
  private background = false;
  private failures = 0;
  private z = 0;
  private dir: 1 | -1 = 1;

  constructor(
    private readonly nz: number,
    private readonly fetchSlice: (z: number, signal: AbortSignal) => Promise<Blob>,
    private readonly onProgress?: (loaded: number) => void,
  ) {}

  get loaded(): number {
    return this.blobs.size;
  }

  /** PNG đã tải của lát `z`, không kích hoạt tải. */
  peek(z: number): Blob | undefined {
    return this.blobs.get(z);
  }

  /** Bật lại sau `pause()`; chưa tải nền cho tới `startBackground()`. */
  resume(): void {
    this.ac ??= new AbortController();
  }

  startBackground(): void {
    this.background = true;
    this.failures = 0;
    this.pump();
  }

  /** Rời cửa sổ hiển thị này hoặc đóng ca: hủy lượt đang tải, giữ lại các lát đã có. */
  pause(): void {
    this.background = false;
    this.ac?.abort();
    this.ac = null;
    this.inflight.clear();
    const err = new DOMException("Đã dừng tải lát", "AbortError");
    for (const list of this.waiters.values()) for (const w of list) w.reject(err);
    this.waiters.clear();
  }

  /** Đặt lát đang xem và chờ PNG của nó. */
  load(z: number): Promise<Blob> {
    if (z !== this.z) this.dir = z > this.z ? 1 : -1;
    this.z = z;
    this.failures = 0;
    const hit = this.blobs.get(z);
    const out = hit
      ? Promise.resolve(hit)
      : new Promise<Blob>((resolve, reject) => {
          const list = this.waiters.get(z) ?? [];
          list.push({ resolve, reject });
          this.waiters.set(z, list);
        });
    this.pump();
    return out;
  }

  private pump(): void {
    if (!this.ac) return;
    const needed = (v: number) => !this.blobs.has(v) && !this.inflight.has(v);
    // chỉ khi còn nơi chờ: lát vừa báo lỗi không được tự tải lại, nếu không sẽ lặp vô hạn lúc mất mạng
    if (this.waiters.has(this.z) && needed(this.z) && this.inflight.size <= BACKGROUND_CONNECTIONS) this.start(this.z);
    while (this.background && this.failures < MAX_FAILURES && this.inflight.size < BACKGROUND_CONNECTIONS) {
      const next = nextSlice(this.z, this.dir, this.nz, needed);
      if (next === null) return;
      this.start(next);
    }
  }

  private start(z: number): void {
    const ac = this.ac;
    if (!ac) return;
    this.inflight.add(z);
    this.fetchSlice(z, ac.signal).then(
      (blob) => {
        if (ac !== this.ac) return;
        this.inflight.delete(z);
        this.blobs.set(z, blob);
        this.failures = 0;
        this.settle(z, (w) => w.resolve(blob));
        this.onProgress?.(this.blobs.size);
        this.pump();
      },
      (e: unknown) => {
        if (ac !== this.ac) return;
        this.inflight.delete(z);
        this.failures += 1;
        const watched = this.waiters.has(z);
        this.settle(z, (w) => w.reject(e));
        // lát đang xem bị lỗi: báo lên màn hình, không tự lặp lại; đổi lát sẽ thử tiếp
        if (watched && z === this.z) this.failures = MAX_FAILURES;
        else this.pump();
      },
    );
  }

  private settle(z: number, fn: (w: Waiter) => void): void {
    const list = this.waiters.get(z);
    this.waiters.delete(z);
    list?.forEach(fn);
  }
}
