import { describe, expect, it } from "vitest";
import { applyRegion, decimate, polygonVoxels } from "@/lib/viewer/polygon";

const NX = 12;
const NY = 12;
const idx = (x: number, y: number) => y * NX + x;
const cells = (v: number[]) => v.map((i) => [i % NX, Math.floor(i / NX)]);

/** Đối chứng: point-in-polygon chẵn–lẻ cổ điển tại tâm từng voxel. */
function brute(poly: { x: number; y: number }[]): number[] {
  const out: number[] = [];
  for (let y = 0; y < NY; y++) {
    for (let x = 0; x < NX; x++) {
      const px = x + 0.5;
      const py = y + 0.5;
      let inside = false;
      for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
        const a = poly[i]!;
        const b = poly[j]!;
        if (a.y > py !== b.y > py && px < ((b.x - a.x) * (py - a.y)) / (b.y - a.y) + a.x) inside = !inside;
      }
      if (inside) out.push(idx(x, y));
    }
  }
  return out;
}

describe("polygonVoxels — voxel thuộc vùng khi TÂM voxel nằm trong đa giác", () => {
  it("hình vuông nằm đúng lưới: [2,5)×[3,6) → 9 voxel", () => {
    const sq = [{ x: 2, y: 3 }, { x: 5, y: 3 }, { x: 5, y: 6 }, { x: 2, y: 6 }];
    const v = polygonVoxels(sq, NX, NY);
    expect(v).toHaveLength(9);
    expect(cells(v)).toContainEqual([2, 3]);
    expect(cells(v)).toContainEqual([4, 5]);
    expect(cells(v)).not.toContainEqual([5, 3]);
  });

  it("đa giác phủ một nửa voxel (không phủ tâm) thì KHÔNG chọn voxel đó", () => {
    // [2, 2.4] × [2, 3]: tâm x = 2,5 nằm ngoài
    const thin = [{ x: 2, y: 2 }, { x: 2.4, y: 2 }, { x: 2.4, y: 3 }, { x: 2, y: 3 }];
    expect(polygonVoxels(thin, NX, NY)).toEqual([]);
    // [2, 2.6]: tâm 2,5 nằm trong
    const wide = [{ x: 2, y: 2 }, { x: 2.6, y: 2 }, { x: 2.6, y: 3 }, { x: 2, y: 3 }];
    expect(polygonVoxels(wide, NX, NY)).toEqual([idx(2, 2)]);
  });

  it("khớp point-in-polygon chẵn–lẻ trên nhiều đa giác (lồi, lõm, đỉnh rơi đúng hàng tâm)", () => {
    const shapes = [
      [{ x: 1.2, y: 1.1 }, { x: 9.7, y: 2.3 }, { x: 6.1, y: 10.4 }],
      [{ x: 1, y: 1 }, { x: 10, y: 1 }, { x: 10, y: 10 }, { x: 6, y: 10 }, { x: 6, y: 4 }, { x: 4, y: 4 }, { x: 4, y: 10 }, { x: 1, y: 10 }],
      [{ x: 0.5, y: 0.5 }, { x: 8.5, y: 0.5 }, { x: 8.5, y: 8.5 }, { x: 0.5, y: 8.5 }],
      [{ x: 3.5, y: 0.2 }, { x: 11.9, y: 5.5 }, { x: 3.5, y: 11.8 }, { x: -2, y: 5.5 }],
    ];
    for (const s of shapes) expect(polygonVoxels(s, NX, NY).sort((a, b) => a - b)).toEqual(brute(s));
  });

  it("thứ tự đỉnh xuôi / ngược chiều cho cùng kết quả; < 3 đỉnh → rỗng", () => {
    const tri = [{ x: 1, y: 1 }, { x: 9, y: 2 }, { x: 4, y: 9 }];
    expect(polygonVoxels([...tri].reverse(), NX, NY).sort()).toEqual(polygonVoxels(tri, NX, NY).sort());
    expect(polygonVoxels(tri.slice(0, 2), NX, NY)).toEqual([]);
  });

  it("đỉnh ngoài ảnh: chỉ trả voxel nằm trong ảnh", () => {
    const big = [{ x: -5, y: -5 }, { x: 30, y: -5 }, { x: 30, y: 30 }, { x: -5, y: 30 }];
    expect(polygonVoxels(big, NX, NY)).toHaveLength(NX * NY);
  });
});

describe("applyRegion", () => {
  it("tô đặc rồi xóa trả đúng các chỉ số đã đảo", () => {
    const mask = new Uint8Array(NX * NY);
    mask[idx(3, 3)] = 1;
    const region = [idx(3, 3), idx(4, 3), idx(5, 3)];
    expect(applyRegion(mask, region, false)).toEqual([idx(4, 3), idx(5, 3)]);
    expect(applyRegion(mask, region, true)).toEqual(region);
    expect(mask.every((v) => v === 0)).toBe(true);
  });
});

describe("decimate", () => {
  it("bỏ điểm quá gần nhau", () => {
    const pts = [{ x: 0, y: 0 }, { x: 0.1, y: 0 }, { x: 0.6, y: 0 }, { x: 0.7, y: 0.1 }, { x: 2, y: 0 }];
    expect(decimate(pts, 0.5)).toEqual([{ x: 0, y: 0 }, { x: 0.6, y: 0 }, { x: 2, y: 0 }]);
  });
});
