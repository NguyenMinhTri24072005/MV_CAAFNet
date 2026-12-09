import { describe, expect, it } from "vitest";
import { rleDecode, rleEncode, rleEqual, rleIsEmpty } from "@/lib/viewer/rle";

describe("rle (khớp caafseg.edit)", () => {
  it("ví dụ của SPECS: [[0,1,1],[0,0,1]] → [1, 2, 2, 1]", () => {
    expect(rleEncode(Uint8Array.from([0, 1, 1, 0, 0, 1]))).toEqual([1, 2, 2, 1]);
  });

  it("bắt đầu bằng 0 kể cả khi lát bắt đầu bằng 1", () => {
    expect(rleEncode(Uint8Array.from([1, 1, 0]))).toEqual([0, 2, 1]);
  });

  it("lát toàn 0 → một đoạn; toàn 1 → [0, N]", () => {
    expect(rleEncode(new Uint8Array(6))).toEqual([6]);
    expect(rleEncode(new Uint8Array(6).fill(1))).toEqual([0, 6]);
  });

  it("khứ hồi trên mặt nạ ngẫu nhiên tất định", () => {
    let s = 12345;
    const rnd = () => ((s = (s * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
    const m = new Uint8Array(2000).map(() => (rnd() < 0.3 ? 1 : 0));
    expect(rleDecode(rleEncode(m), m.length)).toEqual(m);
  });

  it("giải mã từ chối tổng sai / số âm", () => {
    expect(() => rleDecode([1, 2], 5)).toThrow();
    expect(() => rleDecode([6], 5)).toThrow();
    expect(() => rleDecode([-1, 6], 5)).toThrow();
  });

  it("rleEqual / rleIsEmpty coi mọi dạng rỗng là như nhau", () => {
    expect(rleIsEmpty([6])).toBe(true);
    expect(rleEqual([6], null)).toBe(true);
    expect(rleEqual(undefined, [9])).toBe(true);
    expect(rleEqual([1, 2, 3], [1, 2, 3])).toBe(true);
    expect(rleEqual([1, 2, 3], [1, 3, 2])).toBe(false);
  });
});
