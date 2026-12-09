/**
 * Cọ vẽ / Tẩy (SPECS §12.3): bán kính theo px hoặc mm; mm quy đổi riêng theo spacing `y`, `x` → hình elip trên lưới
 * voxel; tùy chọn kẹp theo ngưỡng HU (cọ chỉ tô voxel có HU trong `[lo, hi]`, hai đầu gồm cả biên).
 *
 * Mọi hàm ở đây là thuần (chỉ sửa mảng lát được truyền vào) và trả về **danh sách chỉ số voxel đã đảo giá trị**; vì mặt
 * nạ nhị phân nên một thay đổi luôn là một phép đảo bit → Undo/Redo chỉ cần đảo lại đúng các chỉ số đó (`editor.ts`).
 */
import type { Point } from "./transform";

export type RadiusUnit = "px" | "mm";

export interface BrushRadius {
  unit: RadiusUnit;
  value: number;
}

export interface HuClamp {
  enabled: boolean;
  /** cận dưới (HU); `null` = không chặn dưới. Mặc định −800 để cọ không lem ra khí */
  lo: number | null;
  /** cận trên (HU); `null` = không chặn trên */
  hi: number | null;
}

export const DEFAULT_CLAMP: HuClamp = { enabled: true, lo: -800, hi: null };

/** Bán kính theo đơn vị voxel `{rx, ry}`. `mm`: rx = r / spacing_x, ry = r / spacing_y (→ elip nếu spacing khác nhau). */
export function brushRadiiVoxels(r: BrushRadius, spacingY: number, spacingX: number): { rx: number; ry: number } {
  const v = Math.max(0, Number.isFinite(r.value) ? r.value : 0);
  if (r.unit === "px") return { rx: v, ry: v };
  return { rx: spacingX > 0 ? v / spacingX : v, ry: spacingY > 0 ? v / spacingY : v };
}

/** Các độ lệch nguyên `[dx, dy]` thuộc elip `(dx/rx)² + (dy/ry)² ≤ 1` (luôn gồm `[0, 0]`). */
export function ellipseOffsets(rx: number, ry: number): Array<[number, number]> {
  const out: Array<[number, number]> = [];
  const mx = Math.floor(rx + 1e-9);
  const my = Math.floor(ry + 1e-9);
  for (let dy = -my || 0; dy <= my; dy++) {
    for (let dx = -mx || 0; dx <= mx; dx++) {
      const a = rx > 0 ? (dx / rx) ** 2 : dx === 0 ? 0 : Infinity;
      const b = ry > 0 ? (dy / ry) ** 2 : dy === 0 ? 0 : Infinity;
      if (a + b <= 1 + 1e-9) out.push([dx, dy]);
    }
  }
  return out;
}

/** Các tâm nguyên dọc đoạn thẳng `from → to` (Bresenham), không gồm `from` (đã tô ở bước trước); `from = null` → chỉ `to`. */
export function stampCenters(from: Point | null, to: Point): Point[] {
  if (!from) return [{ x: to.x, y: to.y }];
  let x0 = from.x;
  let y0 = from.y;
  const dx = Math.abs(to.x - x0);
  const dy = -Math.abs(to.y - y0);
  const sx = x0 < to.x ? 1 : -1;
  const sy = y0 < to.y ? 1 : -1;
  let err = dx + dy;
  const out: Point[] = [];
  for (;;) {
    if (x0 === to.x && y0 === to.y) break;
    const e2 = 2 * err;
    if (e2 >= dy) {
      err += dy;
      x0 += sx;
    }
    if (e2 <= dx) {
      err += dx;
      y0 += sy;
    }
    out.push({ x: x0, y: y0 });
  }
  return out;
}

export function huAllowed(hu: number, clamp: HuClamp): boolean {
  if (!clamp.enabled) return true;
  if (clamp.lo !== null && hu < clamp.lo) return false;
  if (clamp.hi !== null && hu > clamp.hi) return false;
  return true;
}

export interface BrushArgs {
  mask: Uint8Array;
  nx: number;
  ny: number;
  /** HU của lát; bắt buộc khi `clamp.enabled` và đang tô */
  hu: Int16Array | null;
  centers: readonly Point[];
  rx: number;
  ry: number;
  erase: boolean;
  clamp: HuClamp;
}

/** Tô / tẩy tại các tâm; sửa `mask` tại chỗ, trả các chỉ số đã đảo. Tẩy không bị kẹp HU. */
export function applyBrush(a: BrushArgs): number[] {
  const offs = ellipseOffsets(a.rx, a.ry);
  const useClamp = !a.erase && a.clamp.enabled;
  if (useClamp && !a.hu) throw new Error("Thiếu mảng HU của lát để kẹp ngưỡng HU");
  const flipped: number[] = [];
  const target = a.erase ? 0 : 1;
  for (const c of a.centers) {
    for (const [dx, dy] of offs) {
      const x = c.x + dx;
      const y = c.y + dy;
      if (x < 0 || y < 0 || x >= a.nx || y >= a.ny) continue;
      const i = y * a.nx + x;
      if ((a.mask[i] ? 1 : 0) === target) continue;
      if (useClamp && !huAllowed(a.hu![i]!, a.clamp)) continue;
      a.mask[i] = target;
      flipped.push(i);
    }
  }
  return flipped;
}
