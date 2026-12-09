/**
 * Ánh xạ màn hình ↔ voxel (SPECS §12.3, OPEN_ISSUES Y15).
 *
 * Quy ước: 1 pixel PNG = 1 voxel; voxel `(y, x)` chiếm ô `[x, x+1) × [y, y+1)` trong hệ tọa độ ảnh. Phép hiển thị là
 *   màn_hình = pan + zoom · (x · 1, y · aspectY)
 * với `aspectY = spacing_y / spacing_x` (voxel không vuông khi spacing `y` ≠ `x`; trục x giữ thang `zoom`).
 *
 * `screenToVoxel` là HÀM DUY NHẤT đổi tọa độ màn hình → voxel: mọi công cụ (click AI, cọ, tẩy, đa giác, lasso, HU dưới con
 * trỏ) đều đi qua nó. Nó trả cả tọa độ ảnh liên tục `(fx, fy)` (đa giác cần để xét tâm voxel) lẫn chỉ số nguyên
 * `floor` — không có đường tắt nào khác.
 */

export interface Point {
  x: number;
  y: number;
}

export interface View {
  /** số pixel màn hình trên một voxel theo trục x */
  zoom: number;
  panX: number;
  panY: number;
}

export interface Geometry {
  nx: number;
  ny: number;
  /** spacing_y / spacing_x */
  aspectY: number;
}

export interface VoxelHit {
  /** tọa độ ảnh liên tục (đơn vị voxel); tâm voxel (i, j) là (i + 0,5; j + 0,5) */
  fx: number;
  fy: number;
  /** chỉ số voxel = floor(fx), floor(fy) (có thể nằm ngoài ảnh) */
  x: number;
  y: number;
  inside: boolean;
}

export const MIN_ZOOM = 0.25;
export const MAX_ZOOM = 64;

export function geometryFrom(shapeZyx: readonly number[], spacingZyx: readonly number[]): Geometry {
  const [, ny = 1, nx = 1] = shapeZyx;
  const sy = spacingZyx[1] ?? 1;
  const sx = spacingZyx[2] ?? 1;
  return { nx, ny, aspectY: sx > 0 && sy > 0 ? sy / sx : 1 };
}

export function screenToVoxel(p: Point, view: View, geom: Geometry): VoxelHit {
  const fx = (p.x - view.panX) / view.zoom;
  const fy = (p.y - view.panY) / (view.zoom * geom.aspectY);
  const x = Math.floor(fx);
  const y = Math.floor(fy);
  const inside = Number.isFinite(fx) && Number.isFinite(fy) && x >= 0 && y >= 0 && x < geom.nx && y < geom.ny;
  return { fx, fy, x, y, inside };
}

/** Nghịch đảo của `screenToVoxel` cho tọa độ ảnh liên tục (đơn vị voxel). */
export function imageToScreen(p: Point, view: View, geom: Geometry): Point {
  return { x: view.panX + view.zoom * p.x, y: view.panY + view.zoom * geom.aspectY * p.y };
}

/** Tọa độ màn hình của TÂM voxel `(x, y)` — dùng để mô phỏng thao tác chuột tại một voxel xác định (e2e). */
export function voxelCenterToScreen(x: number, y: number, view: View, geom: Geometry): Point {
  return imageToScreen({ x: x + 0.5, y: y + 0.5 }, view, geom);
}

/** Kích thước ảnh trên màn hình (px) ở view hiện tại. */
export function imageScreenSize(view: View, geom: Geometry): { w: number; h: number } {
  return { w: geom.nx * view.zoom, h: geom.ny * view.zoom * geom.aspectY };
}

export function clampZoom(z: number): number {
  return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, z));
}

/** Vừa khít khung nhìn `vw × vh` (px), căn giữa, chừa `margin` px. */
export function fitView(vw: number, vh: number, geom: Geometry, margin = 8): View {
  const availW = Math.max(1, vw - 2 * margin);
  const availH = Math.max(1, vh - 2 * margin);
  const zoom = clampZoom(Math.min(availW / geom.nx, availH / (geom.ny * geom.aspectY)));
  const w = geom.nx * zoom;
  const h = geom.ny * zoom * geom.aspectY;
  return { zoom, panX: (vw - w) / 2, panY: (vh - h) / 2 };
}

/** Đổi zoom nhưng giữ nguyên điểm ảnh đang nằm dưới `anchor` (tọa độ màn hình). */
export function zoomAt(view: View, anchor: Point, factor: number, geom: Geometry): View {
  const zoom = clampZoom(view.zoom * factor);
  if (zoom === view.zoom) return view;
  const hit = screenToVoxel(anchor, view, geom);
  return {
    zoom,
    panX: anchor.x - zoom * hit.fx,
    panY: anchor.y - zoom * geom.aspectY * hit.fy,
  };
}
