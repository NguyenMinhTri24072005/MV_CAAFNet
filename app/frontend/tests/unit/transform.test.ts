import { describe, expect, it } from "vitest";
import {
  fitView,
  geometryFrom,
  imageToScreen,
  screenToVoxel,
  voxelCenterToScreen,
  zoomAt,
  type Geometry,
  type View,
} from "@/lib/viewer/transform";

const ISO: Geometry = { nx: 96, ny: 80, aspectY: 1 };
const ANISO: Geometry = { nx: 96, ny: 80, aspectY: 1.6 };

const VIEWS: View[] = [
  { zoom: 1, panX: 0, panY: 0 },
  { zoom: 0.5, panX: 13.25, panY: -7.5 },
  { zoom: 3, panX: -40, panY: 22 },
  { zoom: 6.4, panX: 101.3, panY: 17.7 },
  { zoom: 32, panX: -1500.25, panY: -900.5 },
];

describe("screenToVoxel", () => {
  it("1 pixel PNG = 1 voxel khi zoom 1: ô [x, x+1) × [y, y+1)", () => {
    const v: View = { zoom: 1, panX: 0, panY: 0 };
    expect(screenToVoxel({ x: 0, y: 0 }, v, ISO)).toMatchObject({ x: 0, y: 0, inside: true });
    expect(screenToVoxel({ x: 0.999, y: 0.999 }, v, ISO)).toMatchObject({ x: 0, y: 0 });
    expect(screenToVoxel({ x: 1, y: 1 }, v, ISO)).toMatchObject({ x: 1, y: 1 });
    expect(screenToVoxel({ x: 95.5, y: 79.5 }, v, ISO)).toMatchObject({ x: 95, y: 79, inside: true });
  });

  it("ngoài ảnh: inside = false và chỉ số âm dùng floor (không làm tròn về 0)", () => {
    const v: View = { zoom: 1, panX: 0, panY: 0 };
    expect(screenToVoxel({ x: -0.1, y: 5 }, v, ISO)).toMatchObject({ x: -1, y: 5, inside: false });
    expect(screenToVoxel({ x: 96, y: 5 }, v, ISO).inside).toBe(false);
    expect(screenToVoxel({ x: 5, y: 80 }, v, ISO).inside).toBe(false);
  });

  it.each(VIEWS)("tâm mọi voxel ánh xạ khứ hồi đúng (zoom=$zoom, pan=($panX,$panY))", (view) => {
    for (const geom of [ISO, ANISO]) {
      for (let y = 0; y < geom.ny; y += 7) {
        for (let x = 0; x < geom.nx; x += 5) {
          const s = voxelCenterToScreen(x, y, view, geom);
          const hit = screenToVoxel(s, view, geom);
          expect([hit.x, hit.y]).toEqual([x, y]);
          expect(hit.fx).toBeCloseTo(x + 0.5, 9);
          expect(hit.fy).toBeCloseTo(y + 0.5, 9);
        }
      }
    }
  });

  it("mọi điểm trong ô voxel (kể cả sát biên) rơi đúng voxel đó ở các mức zoom/pan", () => {
    for (const view of VIEWS) {
      for (const geom of [ISO, ANISO]) {
        const [x, y] = [37, 21];
        const tl = imageToScreen({ x, y }, view, geom);
        const br = imageToScreen({ x: x + 1, y: y + 1 }, view, geom);
        const eps = 1e-6;
        for (const [fx, fy] of [
          [eps, eps],
          [0.5, 0.5],
          [1 - eps, 1 - eps],
          [eps, 1 - eps],
        ] as const) {
          const p = { x: tl.x + (br.x - tl.x) * fx, y: tl.y + (br.y - tl.y) * fy };
          const hit = screenToVoxel(p, view, geom);
          expect([hit.x, hit.y]).toEqual([x, y]);
        }
      }
    }
  });

  it("spacing y ≠ x: ô voxel cao hơn rộng aspectY lần, và chỉ số y tính theo thang đã co giãn", () => {
    const view: View = { zoom: 4, panX: 10, panY: 20 };
    const a = imageToScreen({ x: 0, y: 0 }, view, ANISO);
    const b = imageToScreen({ x: 1, y: 1 }, view, ANISO);
    expect(b.x - a.x).toBeCloseTo(4);
    expect(b.y - a.y).toBeCloseTo(4 * 1.6);
    // điểm cách đỉnh trên 4 * 1.6 * 2.5 px theo y là giữa voxel y = 2
    expect(screenToVoxel({ x: 10 + 4 * 3.5, y: 20 + 4 * 1.6 * 2.5 }, view, ANISO)).toMatchObject({ x: 3, y: 2 });
    // nếu bỏ qua aspect thì sẽ ra y = 5 — đây là lỗi mà test này chặn
    expect(screenToVoxel({ x: 10, y: 20 + 4 * 1.6 * 2.5 }, view, ANISO).y).not.toBe(5);
  });

  it("geometryFrom lấy aspectY = spacing_y / spacing_x", () => {
    expect(geometryFrom([40, 96, 128], [1, 0.8, 0.5])).toEqual({ nx: 128, ny: 96, aspectY: 1.6 });
    expect(geometryFrom([40, 96, 128], [1, 0.7, 0.7]).aspectY).toBe(1);
  });

  it("giá trị không hữu hạn không bao giờ 'inside'", () => {
    expect(screenToVoxel({ x: NaN, y: 1 }, VIEWS[0]!, ISO).inside).toBe(false);
  });
});

describe("zoomAt / fitView", () => {
  it("giữ nguyên điểm ảnh dưới con trỏ khi zoom", () => {
    for (const geom of [ISO, ANISO]) {
      const view: View = { zoom: 3, panX: -40, panY: 22 };
      const anchor = { x: 210, y: 130 };
      const before = screenToVoxel(anchor, view, geom);
      const next = zoomAt(view, anchor, 1.7, geom);
      const after = screenToVoxel(anchor, next, geom);
      expect(next.zoom).toBeCloseTo(3 * 1.7);
      expect(after.fx).toBeCloseTo(before.fx, 9);
      expect(after.fy).toBeCloseTo(before.fy, 9);
    }
  });

  it("zoom bị kẹp trong giới hạn", () => {
    const geom = ISO;
    let v: View = { zoom: 63, panX: 0, panY: 0 };
    v = zoomAt(v, { x: 5, y: 5 }, 10, geom);
    expect(v.zoom).toBe(64);
    expect(zoomAt(v, { x: 5, y: 5 }, 10, geom)).toBe(v);
  });

  it("fitView căn giữa và vừa khít khung, kể cả khi aspectY ≠ 1", () => {
    const v = fitView(800, 600, ANISO, 0);
    const w = ANISO.nx * v.zoom;
    const h = ANISO.ny * v.zoom * ANISO.aspectY;
    expect(w).toBeLessThanOrEqual(800 + 1e-9);
    expect(h).toBeLessThanOrEqual(600 + 1e-9);
    expect(Math.abs(w - 800) < 1e-6 || Math.abs(h - 600) < 1e-6).toBe(true);
    expect(v.panX).toBeCloseTo((800 - w) / 2);
    expect(v.panY).toBeCloseTo((600 - h) / 2);
  });
});
