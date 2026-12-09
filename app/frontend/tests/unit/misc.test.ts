import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { en } from "@/lib/i18n/en";
import { vi } from "@/lib/i18n/vi";
import { interpolate, translate } from "@/lib/i18n";
import { LruCache } from "@/lib/viewer/lru";
import { formatCountdown, parseExpires, remainingMs, sessionClock, shouldWarn, WARN_BEFORE_MS } from "@/lib/session";
import { presetWindow, windowQuery } from "@/lib/viewer/window";

const placeholders = (s: string) => [...s.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort();

describe("i18n vi / en", () => {
  it("hai từ điển có cùng tập khóa và cùng tham số {…}", () => {
    expect(Object.keys(en).sort()).toEqual(Object.keys(vi).sort());
    for (const k of Object.keys(vi) as (keyof typeof vi)[]) {
      expect(placeholders(en[k]), k).toEqual(placeholders(vi[k]));
      expect(vi[k].trim(), k).not.toBe("");
      expect(en[k].trim(), k).not.toBe("");
    }
  });

  it("nội dung bắt buộc của SPECS có mặt ở cả hai ngôn ngữ", () => {
    expect(vi["banner.research"]).toBe("Công cụ nghiên cứu, không dùng cho chẩn đoán");
    expect(vi["origin.unverified"]).toContain("do gói tự khai báo");
    expect(vi["seg.noteReminder"]).toContain("Không nhập");
    expect(en["seg.noteReminder"].toLowerCase()).toContain("do not enter");
    expect(vi["export.packageNotice"]).toContain("chịu trách nhiệm lưu trữ");
  });

  it("interpolate thay tham số và giữ nguyên tham số thiếu", () => {
    expect(interpolate("a {x} b {y}", { x: 1 })).toBe("a 1 b {y}");
    expect(translate("vi", "viewer.sliceOf", { z: 3, n: 40 })).toBe("3 / 40");
  });
});

describe("đồng hồ phiên", () => {
  it("parseExpires coi chuỗi không có múi giờ là UTC", () => {
    expect(parseExpires("2026-12-08T10:15:00Z")).toBe(Date.UTC(2026, 11, 8, 10, 15));
    expect(parseExpires("2026-12-08T10:15:00")).toBe(Date.UTC(2026, 11, 8, 10, 15));
    expect(parseExpires("2026-12-08T17:15:00+07:00")).toBe(Date.UTC(2026, 11, 8, 10, 15));
    expect(parseExpires("không phải ngày")).toBeNaN();
  });

  it("cảnh báo đúng ngưỡng 5 phút", () => {
    const exp = Date.UTC(2026, 11, 8, 10, 15);
    expect(shouldWarn(remainingMs(exp, exp - WARN_BEFORE_MS - 1000))).toBe(false);
    expect(shouldWarn(remainingMs(exp, exp - WARN_BEFORE_MS))).toBe(true);
    expect(shouldWarn(remainingMs(exp, exp - 10_000))).toBe(true);
    expect(shouldWarn(Number.NaN)).toBe(false);
  });

  it("độ lệch đồng hồ client–server được bù", () => {
    expect(remainingMs(10_000, 4_000, 1_000)).toBe(5_000);
  });

  it("định dạng đếm ngược mm:ss, không âm", () => {
    expect(formatCountdown(299_001)).toBe("05:00");
    expect(formatCountdown(61_000)).toBe("01:01");
    expect(formatCountdown(-5)).toBe("00:00");
  });

  it("sessionClock cập nhật từ header và báo cho người nghe", () => {
    let n = 0;
    const off = sessionClock.subscribe(() => n++);
    sessionClock.update("2030-01-01T00:00:00Z", null);
    expect(sessionClock.expiresAtMs).toBe(Date.UTC(2030, 0, 1));
    expect(n).toBe(1);
    off();
    sessionClock.reset();
    expect(n).toBe(1);
  });
});

describe("cửa sổ HU & LRU", () => {
  it("preset khớp backend; custom có wl/ww nguyên và ww ≥ 1", () => {
    expect(presetWindow("lung")).toEqual({ preset: "lung", wl: -600, ww: 1500 });
    expect(windowQuery(presetWindow("mediastinum"))).toBe("window=mediastinum");
    expect(windowQuery({ preset: "custom", wl: -400.4, ww: 0 })).toBe("window=custom&wl=-400&ww=1");
  });

  it("LRU bỏ phần tử ít dùng nhất và gọi onEvict", () => {
    const evicted: number[] = [];
    const c = new LruCache<string, number>(2, (v) => evicted.push(v));
    c.set("a", 1);
    c.set("b", 2);
    c.get("a");
    c.set("c", 3);
    expect(c.has("b")).toBe(false);
    expect(c.has("a")).toBe(true);
    expect(evicted).toEqual([2]);
  });
});

describe("client OpenAPI", () => {
  it("schema.d.ts không lệch app/backend/openapi.json", () => {
    const script = fileURLToPath(new URL("../../scripts/gen-api.mjs", import.meta.url));
    expect(() => execFileSync(process.execPath, [script, "--check"], { stdio: "pipe" })).not.toThrow();
  });
});
