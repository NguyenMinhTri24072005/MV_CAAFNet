import { describe, expect, it } from "vitest";
import {
  applyBrush,
  brushRadiiVoxels,
  DEFAULT_CLAMP,
  ellipseOffsets,
  huAllowed,
  stampCenters,
  type HuClamp,
} from "@/lib/viewer/brush";

const NX = 21;
const NY = 21;
const idx = (x: number, y: number) => y * NX + x;
const NO_CLAMP: HuClamp = { enabled: false, lo: null, hi: null };

describe("bán kính cọ", () => {
  it("px: hình tròn trên lưới voxel", () => {
    expect(brushRadiiVoxels({ unit: "px", value: 3 }, 0.5, 1)).toEqual({ rx: 3, ry: 3 });
  });

  it("mm: quy đổi riêng theo spacing y, x → elip khi spacing khác nhau", () => {
    const { rx, ry } = brushRadiiVoxels({ unit: "mm", value: 3 }, 0.5, 1.5);
    expect(rx).toBeCloseTo(2); // 3 mm / 1,5 mm
    expect(ry).toBeCloseTo(6); // 3 mm / 0,5 mm
    const offs = ellipseOffsets(rx, ry);
    const maxDx = Math.max(...offs.map((o) => Math.abs(o[0])));
    const maxDy = Math.max(...offs.map((o) => Math.abs(o[1])));
    expect([maxDx, maxDy]).toEqual([2, 6]);
    // điểm (0, 6) và (2, 0) nằm trên biên; (2, 6) thì ngoài elip
    expect(offs).toContainEqual([0, 6]);
    expect(offs).toContainEqual([2, 0]);
    expect(offs).not.toContainEqual([2, 6]);
  });

  it("spacing đẳng hướng → hình tròn, số voxel tăng theo bán kính", () => {
    const n = (r: number) => ellipseOffsets(r, r).length;
    expect(n(0)).toBe(1);
    expect(n(1)).toBe(5);
    expect(n(2)).toBe(13);
    expect(n(3)).toBe(29);
  });

  it("luôn gồm voxel tâm kể cả bán kính nhỏ hoặc không hợp lệ", () => {
    expect(ellipseOffsets(0, 0)).toEqual([[0, 0]]);
    expect(brushRadiiVoxels({ unit: "px", value: Number.NaN }, 1, 1)).toEqual({ rx: 0, ry: 0 });
  });
});

describe("stampCenters (Bresenham)", () => {
  it("không để hở khi kéo nhanh và không lặp lại điểm xuất phát", () => {
    const pts = stampCenters({ x: 0, y: 0 }, { x: 10, y: 4 });
    expect(pts[pts.length - 1]).toEqual({ x: 10, y: 4 });
    expect(pts).not.toContainEqual({ x: 0, y: 0 });
    expect(pts).toHaveLength(10);
    let prev = { x: 0, y: 0 };
    for (const p of pts) {
      expect(Math.max(Math.abs(p.x - prev.x), Math.abs(p.y - prev.y))).toBe(1);
      prev = p;
    }
  });

  it("from = null → chỉ điểm đích; trùng điểm → rỗng", () => {
    expect(stampCenters(null, { x: 3, y: 4 })).toEqual([{ x: 3, y: 4 }]);
    expect(stampCenters({ x: 3, y: 4 }, { x: 3, y: 4 })).toEqual([]);
  });
});

describe("applyBrush", () => {
  it("tô: đảo đúng các voxel trong elip và trả đúng chỉ số", () => {
    const mask = new Uint8Array(NX * NY);
    const flipped = applyBrush({ mask, nx: NX, ny: NY, hu: null, centers: [{ x: 10, y: 10 }], rx: 1, ry: 1, erase: false, clamp: NO_CLAMP });
    expect(flipped.sort((a, b) => a - b)).toEqual([idx(10, 9), idx(9, 10), idx(10, 10), idx(11, 10), idx(10, 11)]);
    expect(mask.reduce((a, b) => a + b, 0)).toBe(5);
  });

  it("tô lại vùng đã tô không đảo gì (không trùng chỉ số → Undo đúng)", () => {
    const mask = new Uint8Array(NX * NY);
    const a = { mask, nx: NX, ny: NY, hu: null, centers: [{ x: 10, y: 10 }], rx: 2, ry: 2, erase: false, clamp: NO_CLAMP };
    expect(applyBrush(a).length).toBe(13);
    expect(applyBrush(a)).toEqual([]);
  });

  it("tẩy xóa voxel đã tô và KHÔNG bị kẹp HU", () => {
    const mask = new Uint8Array(NX * NY).fill(1);
    const flipped = applyBrush({ mask, nx: NX, ny: NY, hu: null, centers: [{ x: 5, y: 5 }], rx: 1, ry: 1, erase: true, clamp: DEFAULT_CLAMP });
    expect(flipped).toHaveLength(5);
    expect(mask[idx(5, 5)]).toBe(0);
  });

  it("cắt tại biên ảnh, không tràn sang hàng bên kia", () => {
    const mask = new Uint8Array(NX * NY);
    applyBrush({ mask, nx: NX, ny: NY, hu: null, centers: [{ x: 0, y: 0 }], rx: 2, ry: 2, erase: false, clamp: NO_CLAMP });
    expect(mask[idx(NX - 1, 0)]).toBe(0);
    expect(mask[idx(NX - 1, 1)]).toBe(0);
    expect(mask[idx(2, 0)]).toBe(1);
    expect(mask[idx(0, 2)]).toBe(1);
    expect(mask[idx(1, 1)]).toBe(1);
  });

  it("kẹp HU mặc định (chỉ cận dưới −800): không tô voxel khí, có tô voxel đúng biên", () => {
    const hu = new Int16Array(NX * NY).fill(-900);
    hu[idx(10, 10)] = -800; // đúng biên → được tô
    hu[idx(11, 10)] = -500;
    hu[idx(9, 10)] = -801; // sát dưới biên → không
    const mask = new Uint8Array(NX * NY);
    applyBrush({ mask, nx: NX, ny: NY, hu, centers: [{ x: 10, y: 10 }], rx: 1, ry: 1, erase: false, clamp: DEFAULT_CLAMP });
    expect([mask[idx(10, 10)], mask[idx(11, 10)], mask[idx(9, 10)], mask[idx(10, 9)]]).toEqual([1, 1, 0, 0]);
  });

  it("kẹp HU hai đầu [lo, hi]", () => {
    const clamp: HuClamp = { enabled: true, lo: -100, hi: 50 };
    expect([-101, -100, 0, 50, 51].map((h) => huAllowed(h, clamp))).toEqual([false, true, true, true, false]);
    expect(huAllowed(5000, { enabled: true, lo: -800, hi: null })).toBe(true);
    expect(huAllowed(-5000, { enabled: false, lo: -800, hi: null })).toBe(true);
  });

  it("kẹp HU bật mà thiếu mảng HU → báo lỗi thay vì tô sai", () => {
    expect(() =>
      applyBrush({ mask: new Uint8Array(NX * NY), nx: NX, ny: NY, hu: null, centers: [{ x: 1, y: 1 }], rx: 1, ry: 1, erase: false, clamp: DEFAULT_CLAMP }),
    ).toThrow();
  });
});
