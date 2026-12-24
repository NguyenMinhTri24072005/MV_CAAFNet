import { describe, expect, it } from "vitest";
import { BACKGROUND_CONNECTIONS, LOOKAHEAD, SlicePreloader, nextSlice } from "@/lib/viewer/preload";

const flush = () => new Promise((r) => setTimeout(r, 0));

/** Máy chủ giả: giữ từng yêu cầu lại cho tới khi test trả lời. */
function fakeServer() {
  const calls: number[] = [];
  const open = new Map<number, { ok: (b: Blob) => void; fail: (e: unknown) => void; signal: AbortSignal }>();
  const fetchSlice = (z: number, signal: AbortSignal) =>
    new Promise<Blob>((ok, fail) => {
      calls.push(z);
      open.set(z, { ok, fail, signal });
    });
  const reply = async (z: number) => {
    open.get(z)!.ok(new Blob([String(z)]));
    open.delete(z);
    await flush();
  };
  return { calls, open, fetchSlice, reply };
}

describe("nextSlice", () => {
  it("lát đang xem → theo hướng kéo → lan ra hai phía", () => {
    const have = new Set<number>();
    const order: number[] = [];
    for (;;) {
      const n = nextSlice(50, -1, 100, (v) => !have.has(v));
      if (n === null) break;
      have.add(n);
      order.push(n);
    }
    expect(order.slice(0, 3)).toEqual([50, 49, 48]);
    expect(order[LOOKAHEAD]).toBe(50 - LOOKAHEAD);
    expect(order[LOOKAHEAD + 1]).toBe(51);
    expect([...order].sort((a, b) => a - b)).toEqual(Array.from({ length: 100 }, (_, i) => i));
  });
});

describe("SlicePreloader", () => {
  it("tải đủ cả khối, mỗi lát đúng một lần, không quá số kết nối nền", async () => {
    const s = fakeServer();
    const progress: number[] = [];
    const p = new SlicePreloader(20, s.fetchSlice, (n) => progress.push(n));
    p.resume();
    const first = p.load(10);
    expect(s.calls).toEqual([10]);                    // chưa bật tải nền: chỉ lát đang xem
    p.startBackground();
    while (s.open.size) {
      expect(s.open.size).toBeLessThanOrEqual(BACKGROUND_CONNECTIONS);
      await s.reply([...s.open.keys()][0]!);
    }
    expect(await (await first).text()).toBe("10");
    expect(s.calls).toHaveLength(20);
    expect(new Set(s.calls).size).toBe(20);
    expect(progress.at(-1)).toBe(20);
  });

  it("kéo sang lát khác: tải ngay lát mới, không hủy lượt đang chạy", async () => {
    const s = fakeServer();
    const p = new SlicePreloader(100, s.fetchSlice);
    p.resume();
    void p.load(10);
    p.startBackground();
    expect(s.open.size).toBe(BACKGROUND_CONNECTIONS);
    const far = p.load(80);
    expect(s.open.has(80)).toBe(true);
    expect([...s.open.values()].some((o) => o.signal.aborted)).toBe(false);
    await s.reply(80);
    expect(await (await far).text()).toBe("80");
    await s.reply(10);
    expect(p.peek(10)).toBeDefined();
    expect(s.calls.at(-1)).toBeGreaterThan(80);       // nền chuyển sang quanh lát mới
  });

  it("pause hủy lượt đang tải và giữ lát đã có; resume tải tiếp", async () => {
    const s = fakeServer();
    const p = new SlicePreloader(5, s.fetchSlice);
    p.resume();
    void p.load(0);
    await s.reply(0);
    const waiting = p.load(1);
    const signal = s.open.get(1)!.signal;
    p.pause();
    await expect(waiting).rejects.toMatchObject({ name: "AbortError" });
    expect(signal.aborted).toBe(true);
    expect(p.loaded).toBe(1);
    p.resume();
    const again = p.load(1);
    await s.reply(1);
    expect(await (await again).text()).toBe("1");
  });

  it("mất mạng: báo lỗi lát đang xem, ngừng gọi dồn dập, đổi lát thì thử lại", async () => {
    let n = 0;
    let down = true;
    const p = new SlicePreloader(50, async (z) => {
      n += 1;
      if (down) throw new Error("mất mạng");
      return new Blob([String(z)]);
    });
    p.resume();
    const cur = p.load(5);
    p.startBackground();
    await expect(cur).rejects.toThrow("mất mạng");
    await flush();
    expect(n).toBeLessThanOrEqual(8);
    down = false;
    await p.load(6);
    await flush();
    expect(p.loaded).toBe(50);
  });
});
