/**
 * Trạng thái chỉnh sửa mặt nạ của MỘT phân đoạn ở client (SPECS §12.3).
 *
 * - Mặt nạ lưu theo lát (`Uint8Array(ny·nx)` cho lát đã chạm tới) — không dựng cả khối 3D.
 * - Một thay đổi = tập chỉ số voxel bị đảo bit (mặt nạ nhị phân) → Undo/Redo chỉ đảo lại; tối đa `maxHistory` (100) bước,
 *   mất khi tải lại trang (bản đã lưu trên server không mất).
 * - `diff()` so với bản đã lưu (`baseline`, RLE từ server) → chỉ trả các lát THỰC SỰ khác (`null` = lát đã bị xóa sạch);
 *   đây là thứ `PATCH` gửi đi. Lát sửa rồi hoàn lại đúng như cũ không bị gửi.
 */
import { rleDecode, rleEncode, rleEqual, rleIsEmpty } from "./rle";

export type SliceRle = Record<string, number[]>;
export type SlicePatch = Record<string, number[] | null>;

interface Cmd {
  z: number;
  flipped: Uint32Array;
}

export const MAX_HISTORY = 100;

export class MaskEditor {
  readonly nx: number;
  readonly ny: number;
  readonly nz: number;
  readonly maxHistory: number;
  /** tăng mỗi khi mặt nạ đổi — để canvas biết cần dựng lại lớp phủ */
  version = 0;

  private slices = new Map<number, Uint8Array>();
  private baseline = new Map<number, number[]>();
  private touched = new Set<number>();
  private undoStack: Cmd[] = [];
  private redoStack: Cmd[] = [];

  constructor(shapeZyx: readonly number[], rle: SliceRle = {}, maxHistory = MAX_HISTORY) {
    this.nz = shapeZyx[0] ?? 0;
    this.ny = shapeZyx[1] ?? 0;
    this.nx = shapeZyx[2] ?? 0;
    this.maxHistory = maxHistory;
    this.load(rle);
  }

  get size(): number {
    return this.nx * this.ny;
  }

  private load(rle: SliceRle): void {
    this.slices.clear();
    this.baseline.clear();
    this.touched.clear();
    for (const [zk, counts] of Object.entries(rle)) {
      const z = Number(zk);
      if (!Number.isInteger(z) || z < 0 || z >= this.nz || rleIsEmpty(counts)) continue;
      this.slices.set(z, rleDecode(counts, this.size));
      this.baseline.set(z, counts.slice());
    }
    this.version++;
  }

  /** Đặt lại cả mặt nạ lẫn bản gốc từ server và xóa lịch sử (vd. sau `409`). */
  reset(rle: SliceRle): void {
    this.undoStack = [];
    this.redoStack = [];
    this.load(rle);
  }

  /** Sau khi lưu thành công: coi `rle` (từ server) là bản gốc mới; giữ nguyên lịch sử Undo/Redo. */
  rebase(rle: SliceRle): void {
    this.load(rle);
  }

  slice(z: number): Uint8Array | undefined {
    return this.slices.get(z);
  }

  /** Lát có sẵn, hoặc tạo mới (toàn 0) để vẽ lên. */
  ensureSlice(z: number): Uint8Array {
    let s = this.slices.get(z);
    if (!s) {
      s = new Uint8Array(this.size);
      this.slices.set(z, s);
    }
    return s;
  }

  count(z: number): number {
    const s = this.slices.get(z);
    if (!s) return 0;
    let c = 0;
    for (let i = 0; i < s.length; i++) if (s[i]) c++;
    return c;
  }

  /** Chỉ số các lát có voxel dương, tăng dần. */
  nonEmptySlices(): number[] {
    const out: number[] = [];
    for (const [z, s] of this.slices) if (s.some((v) => v)) out.push(z);
    return out.sort((a, b) => a - b);
  }

  isEmpty(): boolean {
    return this.nonEmptySlices().length === 0;
  }

  /** Báo mặt nạ đang đổi (nét vẽ đang diễn ra) để canvas dựng lại, chưa vào lịch sử. */
  touch(z: number): void {
    this.touched.add(z);
    this.version++;
  }

  /** Ghi một thao tác (nét cọ / đa giác / xóa lát) đã áp lên lát `z` với các chỉ số vừa đảo. */
  commit(z: number, flipped: readonly number[]): boolean {
    if (flipped.length === 0) return false;
    this.touched.add(z);
    this.undoStack.push({ z, flipped: Uint32Array.from(flipped) });
    if (this.undoStack.length > this.maxHistory) this.undoStack.shift();
    this.redoStack = [];
    this.version++;
    return true;
  }

  /** Xóa mặt nạ của lát `z` (một bước Undo được); trả `false` nếu lát đã rỗng. */
  clearSlice(z: number): boolean {
    const s = this.slices.get(z);
    if (!s) return false;
    const flipped: number[] = [];
    for (let i = 0; i < s.length; i++) {
      if (s[i]) {
        s[i] = 0;
        flipped.push(i);
      }
    }
    return this.commit(z, flipped);
  }

  private flip(cmd: Cmd): void {
    const s = this.ensureSlice(cmd.z);
    for (const i of cmd.flipped) s[i] = s[i] ? 0 : 1;
    this.touched.add(cmd.z);
    this.version++;
  }

  get canUndo(): boolean {
    return this.undoStack.length > 0;
  }

  get canRedo(): boolean {
    return this.redoStack.length > 0;
  }

  get undoDepth(): number {
    return this.undoStack.length;
  }

  /** Hoàn tác một bước; trả chỉ số lát bị ảnh hưởng (để nhảy tới lát đó) hoặc `null`. */
  undo(): number | null {
    const cmd = this.undoStack.pop();
    if (!cmd) return null;
    this.flip(cmd);
    this.redoStack.push(cmd);
    return cmd.z;
  }

  redo(): number | null {
    const cmd = this.redoStack.pop();
    if (!cmd) return null;
    this.flip(cmd);
    this.undoStack.push(cmd);
    return cmd.z;
  }

  /** Các lát khác bản gốc: `{z: rle}` hoặc `{z: null}` (lát đã bị xóa sạch). Chỉ duyệt các lát đã chạm tới. */
  diff(): SlicePatch {
    const out: SlicePatch = {};
    for (const z of this.touched) {
      const s = this.slices.get(z);
      const cur = s ? rleEncode(s) : null;
      const base = this.baseline.get(z) ?? null;
      if (rleEqual(cur, base)) continue;
      out[String(z)] = cur && !rleIsEmpty(cur) ? cur : null;
    }
    return out;
  }

  isDirty(): boolean {
    return Object.keys(this.diff()).length > 0;
  }

  /** `{z: rle}` của mọi lát không rỗng (cho `POST .../manual`). */
  toSlices(): SliceRle {
    const out: SliceRle = {};
    for (const z of this.nonEmptySlices()) out[String(z)] = rleEncode(this.slices.get(z)!);
    return out;
  }

  /** Mặt nạ sau chỉnh sửa có rỗng không (server từ chối PATCH làm mặt nạ rỗng). */
  wouldBeEmpty(): boolean {
    return this.isEmpty();
  }
}
