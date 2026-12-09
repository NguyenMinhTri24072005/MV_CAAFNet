/**
 * Đa giác / Lasso (SPECS §12.3): voxel thuộc vùng khi **tâm** voxel `(x + 0,5; y + 0,5)` nằm trong đa giác
 * (quy tắc chẵn–lẻ). Đỉnh là tọa độ ảnh liên tục lấy từ `screenToVoxel` (`fx`, `fy`).
 */
import type { Point } from "./transform";

/** Chỉ số (y·nx + x) của mọi voxel có tâm nằm trong đa giác; rỗng nếu < 3 đỉnh. Cạnh nửa-mở nên không đếm trùng ở đỉnh. */
export function polygonVoxels(vertices: readonly Point[], nx: number, ny: number): number[] {
  const n = vertices.length;
  if (n < 3) return [];
  let minY = Infinity;
  let maxY = -Infinity;
  for (const v of vertices) {
    minY = Math.min(minY, v.y);
    maxY = Math.max(maxY, v.y);
  }
  const y0 = Math.max(0, Math.ceil(minY - 0.5));
  const y1 = Math.min(ny - 1, Math.floor(maxY - 0.5));
  const out: number[] = [];
  for (let y = y0; y <= y1; y++) {
    const cy = y + 0.5;
    const xs: number[] = [];
    for (let k = 0; k < n; k++) {
      const p = vertices[k]!;
      const q = vertices[(k + 1) % n]!;
      if (p.y === q.y) continue;
      const lo = Math.min(p.y, q.y);
      const hi = Math.max(p.y, q.y);
      if (cy < lo || cy >= hi) continue;
      xs.push(p.x + ((cy - p.y) * (q.x - p.x)) / (q.y - p.y));
    }
    xs.sort((a, b) => a - b);
    for (let k = 0; k + 1 < xs.length; k += 2) {
      // tâm x + 0,5 ∈ [xa, xb)
      const xa = Math.max(0, Math.ceil(xs[k]! - 0.5));
      const xb = Math.min(nx - 1, Math.ceil(xs[k + 1]! - 0.5) - 1);
      for (let x = xa; x <= xb; x++) out.push(y * nx + x);
    }
  }
  return out;
}

/** Tô đặc (`erase = false`) hoặc xóa vùng; sửa `mask` tại chỗ, trả các chỉ số đã đảo. */
export function applyRegion(mask: Uint8Array, indices: readonly number[], erase: boolean): number[] {
  const target = erase ? 0 : 1;
  const flipped: number[] = [];
  for (const i of indices) {
    if ((mask[i] ? 1 : 0) === target) continue;
    mask[i] = target;
    flipped.push(i);
  }
  return flipped;
}

/** Bỏ bớt điểm lasso quá gần nhau (< `minDist` voxel) để đa giác gọn. */
export function decimate(points: readonly Point[], minDist = 0.5): Point[] {
  const out: Point[] = [];
  for (const p of points) {
    const last = out[out.length - 1];
    if (!last || Math.hypot(p.x - last.x, p.y - last.y) >= minDist) out.push(p);
  }
  return out;
}
