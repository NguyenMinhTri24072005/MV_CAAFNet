/**
 * Gợi ý nốt tự động (SPECS §16.3, Phụ lục C P16, OPEN_ISSUES Z9 / Z11): lọc `min_score`, tắt nút quét khi
 * `detector_available === false`, i18n vi / en, vòng tròn gợi ý qua `voxelCenterToScreen` (nghịch đảo `screenToVoxel`),
 * và quét KHÔNG làm `dirty` / sửa phân đoạn đang chỉnh.
 */
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { DetectPanel } from "@/components/DetectPanel";
import { ApiError, type InfoResponse } from "@/lib/api/client";
import {
  DetectController,
  detectAvailability,
  detectErrorKey,
  filterCandidates,
  flagKey,
  formatElapsed,
  markersForSlice,
  markerToScreen,
  MIN_MARKER_PX,
  scorePercent,
  seedRequest,
  sliderRange,
  type DetectCandidate,
  type DetectResponse,
} from "@/lib/detect";
import { I18nProvider } from "@/lib/i18n";
import { en } from "@/lib/i18n/en";
import { vi } from "@/lib/i18n/vi";
import { StudyContext, type StudyContextValue } from "@/lib/study";
import { MaskEditor } from "@/lib/viewer/editor";
import { applyBrush } from "@/lib/viewer/brush";
import { screenToVoxel, voxelCenterToScreen, type Geometry, type View } from "@/lib/viewer/transform";

const cand = (cid: number, score: number, zyx: [number, number, number] = [20, 48, 48], d = 12): DetectCandidate => ({
  cid, score, zyx, diameter_mm: d,
});
const RESPONSE: DetectResponse = {
  detector_model: "caafdet-test-centroid@0.0.1",
  elapsed_s: 0.4,
  candidates: [cand(1, 0.95, [20, 48, 48]), cand(2, 0.62, [30, 10, 70], 6), cand(3, 0.4, [5, 80, 12], 4)],
  flags: ["lung_crop_fallback"],
  min_score: 0.37,
  n_windows: 1,
  ran_on: "local",
};

describe("lọc theo độ tin cậy min_score", () => {
  it("giữ ứng viên score ≥ ngưỡng, đúng thứ tự hạng (score giảm dần)", () => {
    expect(filterCandidates(RESPONSE.candidates, 0.37).map((c) => c.cid)).toEqual([1, 2, 3]);
    expect(filterCandidates(RESPONSE.candidates, 0.5).map((c) => c.cid)).toEqual([1, 2]);
    expect(filterCandidates(RESPONSE.candidates, 0.62).map((c) => c.cid)).toEqual([1, 2]); // biên: bằng ngưỡng vẫn giữ
    expect(filterCandidates(RESPONSE.candidates, 0.96)).toEqual([]);
    const shuffled = [RESPONSE.candidates[2]!, RESPONSE.candidates[0]!, RESPONSE.candidates[1]!];
    expect(filterCandidates(shuffled, 0).map((c) => c.cid)).toEqual([1, 2, 3]);
    expect(filterCandidates(RESPONSE.candidates, Number.NaN)).toHaveLength(3);
  });

  it("thanh lọc không hạ dưới ngưỡng máy chủ đã quét; controller kẹp và chọn lại ứng viên còn hiện", async () => {
    expect(sliderRange(null)).toEqual({ min: 0, max: 1, step: 0.01 });
    expect(sliderRange(RESPONSE).min).toBe(0.37);
    const c = new DetectController();
    await c.run(async () => RESPONSE);
    expect(c.state.minScore).toBe(0.37);
    expect(c.state.selectedCid).toBe(1);
    c.select(3);
    c.setMinScore(0.5); // #3 (0.40) bị ẩn → chọn lại ứng viên đầu còn hiện
    expect(c.visible().map((x) => x.cid)).toEqual([1, 2]);
    expect(c.state.selectedCid).toBe(1);
    c.setMinScore(0.1); // kẹp về ngưỡng máy chủ
    expect(c.state.minScore).toBe(0.37);
    c.setMinScore(2);
    expect(c.state.minScore).toBe(1);
    expect(c.visible()).toEqual([]);
    expect(c.selected()).toBeNull();
  });

  it("hiển thị: phần trăm 1 chữ số, đồng hồ m:ss, cờ cảnh báo có khóa i18n", () => {
    expect(scorePercent(0.957817)).toBe("95.8");
    expect(scorePercent(1)).toBe("100.0");
    expect(formatElapsed(0)).toBe("0:00");
    expect(formatElapsed(9_999)).toBe("0:09");
    expect(formatElapsed(137_304)).toBe("2:17");
    expect(flagKey("lung_crop_fallback")).toBe("detect.flag.lung_crop_fallback");
    expect(flagKey("out_of_domain:slice_thickness")).toBe("detect.flag.out_of_domain:slice_thickness");
    expect(flagKey("constructor")).toBe("detect.flag.unknown");
  });
});

// ------------------------------------------------------------------------------------------------ Z9

function renderPanel(server: Partial<InfoResponse> | null, extra: Partial<StudyContextValue> = {}): string {
  const detect = extra.detect ?? new DetectController();
  const value = {
    server: server as InfoResponse | null, detect, busyAi: false,
    runDetect: async () => null, runAi: async () => null, ...extra,
  } as unknown as StudyContextValue;
  return renderToStaticMarkup(
    createElement(I18nProvider, null,
      createElement(StudyContext.Provider, { value }, createElement(DetectPanel, { onFocus: () => undefined, segModel: "" }))),
  );
}
const runButton = (html: string) => /<button[^>]*data-testid="detect-run"[^>]*>/.exec(html)?.[0] ?? "";

describe("graceful degradation: nút Quét theo detector_available (Z9)", () => {
  it("detectAvailability", () => {
    expect(detectAvailability(null)).toEqual({ enabled: false, reason: "checking" });
    expect(detectAvailability({ detector_available: false })).toEqual({ enabled: false, reason: "unavailable" });
    expect(detectAvailability({ detector_available: true })).toEqual({ enabled: true, reason: null });
  });

  it("detector_available === false → nút tắt kèm chú thích; true → bật, không chú thích", () => {
    const off = renderPanel({ detector_available: false, detector_model: null });
    expect(runButton(off)).toContain("disabled");
    expect(runButton(off)).toContain('aria-describedby="detect-unavailable"');
    expect(off).toContain(vi["detect.unavailable"]);
    expect(off).toContain(vi["detect.disclaimer"]); // dòng lưu ý cố định luôn hiện

    const on = renderPanel({ detector_available: true, detector_model: "caafdet-test-centroid@0.0.1" });
    expect(runButton(on)).not.toContain("disabled");
    expect(on).not.toContain('data-testid="detect-unavailable"');
    expect(on).toContain("caafdet-test-centroid@0.0.1");
    expect(on).toContain(vi["detect.run"]);

    const checking = renderPanel(null);
    expect(runButton(checking)).toContain("disabled");
    expect(checking).toContain(vi["detect.checking"]);
  });

  it("báo mô hình chạy ở đâu khi mượn GPU Colab; không mượn hoặc backend cũ thì không hiện gì (SPECS §21.6)", async () => {
    const detect = new DetectController();
    await detect.run(async () => ({ ...RESPONSE, ran_on: "remote" as const }));
    const info = { detector_available: true, detector_model: "caafdet-test-centroid@0.0.1" };
    const on = renderPanel({ ...info, compute: "remote" }, { detect });
    expect(on).toContain('data-compute="remote"');
    expect(on).toContain(vi["detect.gpuOn"]);
    expect(on).toContain(` · ${vi["detect.ranOnGpu"]}`);

    await detect.run(async () => RESPONSE);
    const down = renderPanel({ ...info, compute: "remote_down" }, { detect });
    expect(down).toContain(vi["detect.gpuOff"]);
    expect(down).toContain(` · ${vi["detect.ranOnServer"]}`);

    for (const compute of ["local", undefined] as const) {
      const html = renderPanel({ ...info, compute }, { detect });
      expect(html).not.toContain('data-testid="compute-status"');
      expect(html).not.toContain(` · ${vi["detect.ranOnServer"]}`);
    }
  });

  it("có kết quả: danh sách #1..#K (lát z, đường kính mm, %), lưu ý cố định bên dưới danh sách", async () => {
    const detect = new DetectController();
    await detect.run(async () => RESPONSE);
    const html = renderPanel({ detector_available: true, detector_model: RESPONSE.detector_model }, { detect });
    const items = [...html.matchAll(/data-testid="detect-item"[^>]*data-zyx="([^"]+)"/g)].map((m) => m[1]);
    expect(items).toEqual(["20,48,48", "30,10,70", "5,80,12"]);
    expect(html).toContain("#1");
    expect(html).toContain("95.0%");
    expect(html).toContain("62.0%");
    expect(html).toContain("12.0");
    expect(html).toContain(vi["detect.flag.lung_crop_fallback"]);
    expect(html.indexOf('data-testid="detect-disclaimer"')).toBeGreaterThan(html.indexOf('data-testid="detect-list"'));
    expect(html).toContain(vi["detect.rescan"]);
  });
});

// ------------------------------------------------------------------------------------------------ i18n

describe("i18n vi / en cho khối gợi ý nốt", () => {
  const keys = (Object.keys(vi) as (keyof typeof vi)[]).filter((k) => k.startsWith("detect.") || k.startsWith("seed."));
  it("đủ khóa ở cả hai ngôn ngữ, cùng tham số, không rỗng, không trùng nguyên văn tiếng Việt", () => {
    expect(keys.length).toBeGreaterThanOrEqual(30);
    const ph = (s: string) => [...s.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort();
    for (const k of keys) {
      expect(en[k], k).toBeTruthy();
      expect(ph(en[k]), k).toEqual(ph(vi[k]));
      if (!["detect.colRank", "detect.model", "detect.minScoreValue", "seed.detector", "detect.flag.unknown"].includes(k)) {
        expect(en[k], k).not.toBe(vi[k]);
      }
    }
    for (const f of ["lung_crop_fallback", "out_of_domain:slice_thickness", "out_of_domain:spacing", "lạ"]) {
      expect(keys).toContain(flagKey(f));
    }
  });

  it("dòng lưu ý lâm sàng cố định (Z11) và các nhãn bắt buộc", () => {
    expect(vi["detect.disclaimer"]).toBe("Gợi ý tự động có thể bỏ sót nốt hoặc báo nhầm mạch máu — không thay thế việc duyệt toàn bộ các lát CT");
    expect(en["detect.disclaimer"]).toBe("Automatic suggestions may miss nodules or flag blood vessels — they do not replace reviewing every CT slice");
    expect(vi["detect.run"]).toBe("Quét gợi ý nốt");
    expect(vi["detect.segment"]).toBe("Phân đoạn điểm này");
    expect(vi["detect.heading"]).toBe("Gợi ý nốt tự động (AI)");
    expect(en["detect.segment"]).toBe("Segment this point");
    expect(vi["seed.auto_detect"]).not.toBe(vi["seed.manual_click"]);
  });

  it("thông điệp lỗi riêng cho 503 detector_busy / detector_unavailable", () => {
    expect(detectErrorKey(new ApiError(503, "detector_busy", "x"))).toBe("detect.errBusy");
    expect(detectErrorKey(new ApiError(503, "detector_unavailable", "x"))).toBe("detect.errUnavailable");
    expect(detectErrorKey(new ApiError(404, "study_not_found", "x"))).toBe("detect.errStudy");
    expect(detectErrorKey(new ApiError(500, "internal", "x"))).toBeNull();
    expect(detectErrorKey(new Error("x"))).toBeNull();
  });
});

// ------------------------------------------------------------------------------------------------ tọa độ

describe("vòng tròn gợi ý: voxelCenterToScreen tương thích ngược với screenToVoxel", () => {
  const views: View[] = [
    { zoom: 1, panX: 0, panY: 0 },
    { zoom: 4.37, panX: -123.4, panY: 56.7 },
    { zoom: 0.5, panX: 300, panY: -20 },
    { zoom: 17, panX: -900, panY: -700 },
  ];
  const geoms: Geometry[] = [
    { nx: 96, ny: 96, aspectY: 1 },
    { nx: 512, ny: 512, aspectY: 1 },
    { nx: 96, ny: 64, aspectY: 0.7 / 0.6 }, // spacing y ≠ x
  ];

  it("mọi zoom / pan / aspect: screenToVoxel(voxelCenterToScreen(x, y)) = (x, y) và đúng tâm voxel", () => {
    for (const v of views) {
      for (const g of geoms) {
        for (const [x, y] of [[0, 0], [48, 48], [g.nx - 1, g.ny - 1], [7, 31]] as const) {
          const s = voxelCenterToScreen(x, y, v, g);
          const hit = screenToVoxel(s, v, g);
          expect([hit.x, hit.y]).toEqual([x, y]);
          expect(hit.fx).toBeCloseTo(x + 0.5, 9);
          expect(hit.fy).toBeCloseTo(y + 0.5, 9);
          expect(hit.inside).toBe(true);
        }
      }
    }
  });

  it("markerToScreen: tâm = voxelCenterToScreen; bán kính r_mm / spacing_x · zoom → đường tròn đúng mm trên cả 2 trục", () => {
    const sy = 0.7;
    const sx = 0.6;
    const g: Geometry = { nx: 96, ny: 64, aspectY: sy / sx };
    for (const v of views) {
      const m = { x: 40, y: 30, radiusMm: 6 };
      const { center, radius } = markerToScreen(m, v, g, sx);
      expect(center).toEqual(voxelCenterToScreen(40, 30, v, g));
      expect(radius).toBeCloseTo(Math.max(MIN_MARKER_PX, (6 / sx) * v.zoom), 9);
      if (radius > MIN_MARKER_PX) {
        // điểm trên đường tròn theo x và theo y đổi ngược về ảnh đúng 6 mm theo từng trục
        const px = screenToVoxel({ x: center.x + radius, y: center.y }, v, g);
        const py = screenToVoxel({ x: center.x, y: center.y + radius }, v, g);
        expect((px.fx - 40.5) * sx).toBeCloseTo(6, 6);
        expect((py.fy - 30.5) * sy).toBeCloseTo(6, 6);
      }
    }
    // nốt rất nhỏ / zoom nhỏ: bán kính tối thiểu để vẫn thấy
    expect(markerToScreen({ x: 1, y: 1, radiusMm: 0.5 }, { zoom: 0.5, panX: 0, panY: 0 }, g, sx).radius).toBe(MIN_MARKER_PX);
  });

  it("markersForSlice: thiết diện khối cầu theo lát, gợi ý đang chọn vẽ sau cùng", () => {
    const cs = [cand(1, 0.9, [20, 48, 48], 12), cand(2, 0.6, [22, 10, 70], 4)];
    const at20 = markersForSlice(cs, 20, 1.0, 2);
    expect(at20.map((m) => m.cid)).toEqual([1]); // #2 cách 2 mm = đúng bán kính 2 mm → thiết diện suy biến, không vẽ
    expect(at20[0]!.radiusMm).toBeCloseTo(6, 9);
    const at22 = markersForSlice(cs, 22, 1.0, 2);
    expect(at22.map((m) => m.cid)).toEqual([1, 2]);
    expect(at22.at(-1)!.selected).toBe(true);
    expect(at22[0]!.radiusMm).toBeCloseTo(Math.sqrt(36 - 4), 9);
    expect(markersForSlice(cs, 27, 1.0, null)).toEqual([]); // cách 7 mm > 6 mm
    expect(markersForSlice(cs, 26, 1.0, null)).toEqual([]); // cách đúng 6 mm = bán kính → suy biến, không vẽ
    expect(markersForSlice(cs, 25, 1.0, null).map((m) => m.cid)).toEqual([1]);
    // spacing z 2,5 mm: lát 22 → #1 cách 5 mm (< 6), #2 tại tâm; lát 23 → #1 cách 7,5 mm, #2 cách 2,5 mm (> 2) → không gì
    expect(markersForSlice(cs, 22, 2.5, null).map((m) => m.cid)).toEqual([1, 2]);
    expect(markersForSlice(cs, 22, 2.5, null)[0]!.radiusMm).toBeCloseTo(Math.sqrt(36 - 25), 9);
    expect(markersForSlice(cs, 23, 2.5, null)).toEqual([]);
    // ứng viên đang chọn có đường kính 0 vẫn hiện ở đúng lát tâm
    expect(markersForSlice([cand(5, 0.5, [3, 3, 3], 0)], 3, 1, 5)).toHaveLength(1);
  });
});

// ------------------------------------------------------------------------------------------------ Z11

describe("quét tự động không tạo / sửa / làm dirty phân đoạn (Z11)", () => {
  const SHAPE = [40, 96, 96] as const;

  function dirtyEditor(): MaskEditor {
    const base = new Uint8Array(96 * 96);
    base[48 * 96 + 48] = 1;
    const ed = new MaskEditor(SHAPE, {});
    ed.reset({ "20": rleOf(base) });
    const s = ed.ensureSlice(20);
    const flipped = applyBrush({ mask: s, nx: 96, ny: 96, hu: null, centers: [{ x: 70, y: 48 }], rx: 2, ry: 2, erase: false, clamp: { enabled: false, lo: null, hi: null } });
    ed.touch(20);
    ed.commit(20, flipped);
    return ed;
  }
  function rleOf(a: Uint8Array): number[] {
    const out: number[] = [];
    let cur = 0;
    let run = 0;
    for (const v of a) {
      if (v === cur) run++;
      else {
        out.push(run);
        cur = v;
        run = 1;
      }
    }
    out.push(run);
    return out;
  }

  it("trước / sau một lượt quét (thành công, lỗi 503, hủy): mặt nạ, lịch sử Undo, trạng thái dirty giữ nguyên", async () => {
    const editing = dirtyEditor();
    const clean = new MaskEditor(SHAPE, {});
    const snap = (ed: MaskEditor) => ({ v: ed.version, dirty: ed.isDirty(), diff: JSON.stringify(ed.diff()), undo: ed.undoDepth, slices: JSON.stringify(ed.toSlices()) });
    const before = [snap(editing), snap(clean)];
    expect(before[0]!.dirty).toBe(true);
    expect(before[1]!.dirty).toBe(false);

    const c = new DetectController();
    let seen = 0;
    c.subscribe(() => seen++);
    expect(await c.run(async () => RESPONSE)).toEqual(RESPONSE);
    expect(c.state.status).toBe("done");
    expect(await c.run(async () => { throw new ApiError(503, "detector_busy", "bận"); })).toBeNull();
    expect(c.state.status).toBe("error");
    expect(detectErrorKey(c.state.error)).toBe("detect.errBusy");
    // hủy giữa chừng bằng AbortController
    const pending = c.run((signal) => new Promise<DetectResponse>((_, reject) => signal.addEventListener("abort", () => reject(new DOMException("hủy", "AbortError")))));
    expect(c.running).toBe(true);
    c.cancel();
    expect(await pending).toBeNull();
    expect(c.state.status).toBe("cancelled");
    expect(c.state.result).toEqual(RESPONSE); // kết quả cũ vẫn giữ
    c.select(2);
    c.setMinScore(0.5);
    c.setShowMarkers(false);
    expect(seen).toBeGreaterThan(5);

    expect([snap(editing), snap(clean)]).toEqual(before);
    // controller không có đường nào tới phân đoạn: chỉ giữ trạng thái quét
    expect(Object.keys(c.state).sort()).toEqual(["error", "minScore", "result", "selectedCid", "showMarkers", "startedAt", "status"]);
  });

  it("chỉ một lượt tại một thời điểm; lượt thứ hai trong khi đang chạy bị bỏ qua", async () => {
    const c = new DetectController();
    let release!: (r: DetectResponse) => void;
    const first = c.run(() => new Promise<DetectResponse>((res) => (release = res)));
    let calls = 0;
    expect(await c.run(async () => { calls++; return RESPONSE; })).toBeNull();
    expect(calls).toBe(0);
    release(RESPONSE);
    expect(await first).toEqual(RESPONSE);
  });

  it("hủy sau khi máy chủ đã trả lời nhưng trước khi xử lý → cancelled, không nhận kết quả", async () => {
    const c = new DetectController();
    const p = c.run(async (signal) => {
      await Promise.resolve();
      Object.defineProperty(signal, "aborted", { value: true });
      return RESPONSE;
    });
    expect(await p).toBeNull();
    expect(c.state.status).toBe("cancelled");
    expect(c.state.result).toBeNull();
  });

  it("bước 2 do bác sĩ bấm: thân POST segmentations có seed_source auto_detect + detector_model", () => {
    expect(seedRequest(RESPONSE.candidates[0]!, RESPONSE.detector_model)).toEqual({
      click: { z: 20, y: 48, x: 48 }, seed_source: "auto_detect", detector_model: "caafdet-test-centroid@0.0.1",
    });
    expect(seedRequest(RESPONSE.candidates[1]!, RESPONSE.detector_model, { model: "caafseg-x@1.0.0" })).toMatchObject({
      click: { z: 30, y: 10, x: 70 }, model: "caafseg-x@1.0.0",
    });
    expect(() => seedRequest(cand(9, 0.5, [1.5, 2, 3] as unknown as [number, number, number]), "m@1.0.0")).toThrow();
  });
});
