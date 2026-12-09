import { describe, expect, it } from "vitest";
import { applyBrush, type HuClamp } from "@/lib/viewer/brush";
import { MaskEditor, MAX_HISTORY } from "@/lib/viewer/editor";
import { buildManualBody, buildPatchBody, hasChanges } from "@/lib/viewer/save";
import { rleEncode } from "@/lib/viewer/rle";

const SHAPE = [6, 8, 8] as const; // z, y, x
const NO_CLAMP: HuClamp = { enabled: false, lo: null, hi: null };

function stroke(ed: MaskEditor, z: number, x: number, y: number, r = 1, erase = false) {
  const s = ed.ensureSlice(z);
  const flipped = applyBrush({ mask: s, nx: ed.nx, ny: ed.ny, hu: null, centers: [{ x, y }], rx: r, ry: r, erase, clamp: NO_CLAMP });
  ed.touch(z);
  return ed.commit(z, flipped);
}

function serverState() {
  // lát 2: chấm đơn tại (3,3); lát 3: chấm đơn tại (4,4)
  const a = new Uint8Array(64);
  a[3 * 8 + 3] = 1;
  const b = new Uint8Array(64);
  b[4 * 8 + 4] = 1;
  return { "2": rleEncode(a), "3": rleEncode(b) };
}

describe("MaskEditor: Undo / Redo", () => {
  it("undo rồi redo khôi phục đúng từng nét, kể cả sau nhiều nét", () => {
    const ed = new MaskEditor(SHAPE);
    stroke(ed, 1, 2, 2);
    const after1 = ed.slice(1)!.slice();
    stroke(ed, 1, 5, 5);
    const after2 = ed.slice(1)!.slice();
    expect(ed.undo()).toBe(1);
    expect(ed.slice(1)).toEqual(after1);
    expect(ed.undo()).toBe(1);
    expect(ed.slice(1)!.some((v) => v)).toBe(false);
    expect(ed.undo()).toBeNull();
    ed.redo();
    expect(ed.slice(1)).toEqual(after1);
    ed.redo();
    expect(ed.slice(1)).toEqual(after2);
    expect(ed.redo()).toBeNull();
  });

  it("thao tác mới sau undo xóa nhánh redo", () => {
    const ed = new MaskEditor(SHAPE);
    stroke(ed, 1, 2, 2);
    ed.undo();
    expect(ed.canRedo).toBe(true);
    stroke(ed, 1, 6, 6);
    expect(ed.canRedo).toBe(false);
  });

  it("giới hạn 100 bước: bước cũ nhất bị bỏ", () => {
    const ed = new MaskEditor([2, 40, 40]);
    for (let i = 0; i < MAX_HISTORY + 20; i++) stroke(ed, 0, (i % 38) + 1, Math.floor(i / 38) + 1, 0);
    expect(ed.undoDepth).toBe(MAX_HISTORY);
    let n = 0;
    while (ed.undo() !== null) n++;
    expect(n).toBe(MAX_HISTORY);
    // 20 nét đầu không hoàn tác được → còn lại đúng 20 voxel
    expect(ed.count(0)).toBe(20);
  });

  it("nét không đổi gì (tô vào vùng đã tô) không tạo bước lịch sử", () => {
    const ed = new MaskEditor(SHAPE);
    expect(stroke(ed, 1, 3, 3)).toBe(true);
    expect(stroke(ed, 1, 3, 3)).toBe(false);
    expect(ed.undoDepth).toBe(1);
  });

  it("xóa mặt nạ lát là một bước Undo được", () => {
    const ed = new MaskEditor(SHAPE, serverState());
    expect(ed.clearSlice(2)).toBe(true);
    expect(ed.count(2)).toBe(0);
    expect(ed.clearSlice(2)).toBe(false);
    ed.undo();
    expect(ed.count(2)).toBe(1);
  });

  it("version tăng sau mỗi thay đổi để canvas dựng lại", () => {
    const ed = new MaskEditor(SHAPE);
    const v0 = ed.version;
    stroke(ed, 1, 2, 2);
    const v1 = ed.version;
    ed.undo();
    expect(v1).toBeGreaterThan(v0);
    expect(ed.version).toBeGreaterThan(v1);
  });
});

describe("MaskEditor: chỉ gửi các lát đã đổi", () => {
  it("chưa sửa gì → diff rỗng, không dirty", () => {
    const ed = new MaskEditor(SHAPE, serverState());
    expect(ed.diff()).toEqual({});
    expect(ed.isDirty()).toBe(false);
  });

  it("sửa lát 2 → chỉ lát 2 trong diff; lát 3 không bị gửi dù có mặt nạ", () => {
    const base = serverState();
    const ed = new MaskEditor(SHAPE, base);
    stroke(ed, 2, 5, 5, 0);
    const d = ed.diff();
    expect(Object.keys(d)).toEqual(["2"]);
    expect(d["2"]).not.toEqual(base["2"]);
    expect(ed.isDirty()).toBe(true);
  });

  it("thêm lát mới có mặt nạ → gửi RLE; xóa sạch lát đã lưu → gửi null", () => {
    const ed = new MaskEditor(SHAPE, serverState());
    stroke(ed, 0, 1, 1, 0);
    ed.clearSlice(3);
    const d = ed.diff();
    expect(Object.keys(d).sort()).toEqual(["0", "3"]);
    expect(d["3"]).toBeNull();
    expect(Array.isArray(d["0"])).toBe(true);
  });

  it("sửa rồi hoàn tác về đúng như cũ → không gửi gì", () => {
    const ed = new MaskEditor(SHAPE, serverState());
    stroke(ed, 2, 5, 5, 1);
    stroke(ed, 3, 1, 1, 0);
    ed.undo();
    ed.undo();
    expect(ed.diff()).toEqual({});
    expect(ed.isDirty()).toBe(false);
    ed.redo();
    expect(ed.isDirty()).toBe(true);
  });

  it("lát tô rồi tẩy sạch trong khi server không có lát đó → không gửi (null thừa)", () => {
    const ed = new MaskEditor(SHAPE, serverState());
    stroke(ed, 0, 1, 1, 0);
    stroke(ed, 0, 1, 1, 0, true);
    expect(ed.diff()).toEqual({});
  });

  it("rebase sau khi lưu: bản gốc mới = bản server, lịch sử còn nguyên", () => {
    const ed = new MaskEditor(SHAPE, serverState());
    stroke(ed, 2, 5, 5, 1);
    const saved = { ...serverState(), "2": rleEncode(ed.slice(2)!) };
    ed.rebase(saved);
    expect(ed.isDirty()).toBe(false);
    expect(ed.canUndo).toBe(true);
    ed.undo();
    expect(ed.isDirty()).toBe(true);
  });

  it("reset (409) bỏ lịch sử và thay mặt nạ bằng bản server", () => {
    const ed = new MaskEditor(SHAPE, serverState());
    stroke(ed, 2, 5, 5, 1);
    ed.reset({});
    expect(ed.canUndo).toBe(false);
    expect(ed.isEmpty()).toBe(true);
    expect(ed.isDirty()).toBe(false);
  });

  it("toSlices chỉ có các lát không rỗng (cho phân đoạn vẽ tay)", () => {
    const ed = new MaskEditor(SHAPE);
    stroke(ed, 4, 2, 2, 0);
    stroke(ed, 1, 2, 2, 0);
    stroke(ed, 1, 2, 2, 0, true); // lát 1 rỗng trở lại
    expect(Object.keys(ed.toSlices())).toEqual(["4"]);
  });
});

describe("buildPatchBody / buildManualBody", () => {
  it("PATCH có base_revision và chỉ các lát đã đổi", () => {
    const ed = new MaskEditor(SHAPE, serverState());
    stroke(ed, 3, 6, 6, 0);
    const body = buildPatchBody(ed, 7, { current: "", saved: null });
    expect(body.base_revision).toBe(7);
    expect(Object.keys(body.slices)).toEqual(["3"]);
    expect("note" in body).toBe(false);
    expect(hasChanges(body)).toBe(true);
  });

  it("note: chỉ gửi khi đổi; xóa ghi chú → null; cắt khoảng trắng", () => {
    const ed = new MaskEditor(SHAPE, serverState());
    expect("note" in buildPatchBody(ed, 1, { current: " abc ", saved: "abc" })).toBe(false);
    expect(buildPatchBody(ed, 1, { current: "mới ", saved: "cũ" }).note).toBe("mới");
    expect(buildPatchBody(ed, 1, { current: "  ", saved: "cũ" }).note).toBeNull();
    expect(hasChanges(buildPatchBody(ed, 1, { current: "x", saved: null }))).toBe(true);
    expect(hasChanges(buildPatchBody(ed, 1, { current: "", saved: null }))).toBe(false);
  });

  it("manual: gồm mọi lát không rỗng, note chỉ khi có", () => {
    const ed = new MaskEditor(SHAPE);
    stroke(ed, 4, 2, 2, 1);
    const body = buildManualBody(ed, "  tổn thương  ");
    expect(Object.keys(body.slices)).toEqual(["4"]);
    expect(body.note).toBe("tổn thương");
    expect("note" in buildManualBody(ed, "  ")).toBe(false);
  });
});
