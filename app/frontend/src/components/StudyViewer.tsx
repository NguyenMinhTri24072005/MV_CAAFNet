"use client";

import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { api } from "@/lib/api/client";
import { markersForSlice, type DetectCandidate } from "@/lib/detect";
import { describeError, useI18n } from "@/lib/i18n";
import { modelDisplayName } from "@/lib/modelName";
import { useStudy } from "@/lib/study";
import { DEFAULT_CLAMP, type BrushRadius, type HuClamp } from "@/lib/viewer/brush";
import { LruCache } from "@/lib/viewer/lru";
import { SlicePreloader } from "@/lib/viewer/preload";
import { presetWindow, windowQuery, type WindowSetting } from "@/lib/viewer/window";
import { DetectPanel } from "./DetectPanel";
import { SegPanel } from "./SegPanel";
import { SliceCanvas, type OverlayLayer, type SliceCanvasHandle, type Tool } from "./SliceCanvas";

const TOOLS: Array<{ id: Tool; key: "tool.click" | "tool.brush" | "tool.eraser" | "tool.polygon" | "tool.lasso" | "tool.pan"; hot: string }> = [
  { id: "click", key: "tool.click", hot: "C" },
  { id: "brush", key: "tool.brush", hot: "B" },
  { id: "eraser", key: "tool.eraser", hot: "E" },
  { id: "polygon", key: "tool.polygon", hot: "P" },
  { id: "lasso", key: "tool.lasso", hot: "L" },
  { id: "pan", key: "tool.pan", hot: "H" },
];

/** Chờ trước khi tải nền cả khối / tải HU của lát vừa dừng (ms). */
const BACKGROUND_DELAY_MS = 400;
const HU_DELAY_MS = 150;

function isTyping(t: EventTarget | null): boolean {
  return t instanceof HTMLElement && (/^(TEXTAREA|SELECT)$/.test(t.tagName) || (t.tagName === "INPUT" && (t as HTMLInputElement).type !== "range" && (t as HTMLInputElement).type !== "checkbox" && (t as HTMLInputElement).type !== "radio"));
}

export function StudyViewer() {
  const { t, lang } = useI18n();
  const st = useStudy();
  const { studyId, info, geom, segs, selected, runAi, setNotice, bump, models, detect } = st;
  const detectState = useSyncExternalStore(detect.subscribe, detect.getState, detect.getState);

  const [z, setZ] = useState(0);
  const [tool, setTool] = useState<Tool>("click");
  const [win, setWin] = useState<WindowSetting>(presetWindow("lung"));
  const [opacity, setOpacity] = useState(0.7);
  const [showFill, setShowFill] = useState(true);
  const [showOutline, setShowOutline] = useState(true);
  const [radius, setRadius] = useState<BrushRadius>({ unit: "px", value: 3 });
  const [clamp, setClamp] = useState<HuClamp>(DEFAULT_CLAMP);
  const [regionErase, setRegionErase] = useState(false);
  const [model, setModel] = useState("");
  const [zFrom, setZFrom] = useState("");
  const [zTo, setZTo] = useState("");
  // dữ liệu lát gắn với khóa của nó: chỉ dùng khi khớp lát + cửa sổ hiện tại (không bao giờ dùng HU của lát khác)
  const [bitmapState, setBitmapState] = useState<{ key: string; bm: ImageBitmap } | null>(null);
  const [huState, setHuState] = useState<{ z: number; data: Int16Array } | null>(null);
  const [errState, setErrState] = useState<{ key: string; msg: string } | null>(null);
  const canvasHandle = useRef<SliceCanvasHandle>(null);
  const bitmapCache = useRef(new LruCache<string, ImageBitmap>(40));
  const huCache = useRef(new LruCache<number, Int16Array>(12));
  const loaders = useRef(new LruCache<string, SlicePreloader>(3));      // PNG đã tải của tối đa 3 cửa sổ hiển thị gần nhất
  const [preload, setPreload] = useState<{ key: string; n: number } | null>(null);
  const nz = info?.shape_zyx[0] ?? 0;
  const spacing = info?.spacing_zyx_mm ?? [1, 1, 1];

  // lát giữa khi mở ca
  const initialised = useRef(false);
  useEffect(() => {
    if (info && !initialised.current) {
      initialised.current = true;
      setZ(Math.floor((info.shape_zyx[0] ?? 0) / 2));
    }
  }, [info]);

  const wq = windowQuery(win);

  // ---- nạp ảnh lát: tải nền cả khối theo cửa sổ hiện tại, lát đang xem đi trước (`SlicePreloader`)
  const sliceKey = `${z}|${wq}`;
  const loaderKey = `${studyId}|${wq}`;
  useEffect(() => {
    if (!info || nz === 0) return;
    let loader = loaders.current.get(loaderKey);
    if (!loader) {
      const step = Math.max(1, Math.ceil(nz / 20));
      loader = new SlicePreloader(nz, (zz, signal) => api.slicePng(studyId, zz, wq, signal), (n) => {
        if (n % step === 0 || n === nz) setPreload({ key: loaderKey, n });
      });
      loaders.current.set(loaderKey, loader);
    }
    const current = loader;
    current.resume();
    // đợi một nhịp để không tải nền từng giá trị trung gian khi đang gõ WL / WW
    const timer = setTimeout(() => current.startBackground(), BACKGROUND_DELAY_MS);
    return () => {
      clearTimeout(timer);
      current.pause();
    };
  }, [info, studyId, wq, nz, loaderKey]);

  useEffect(() => {
    const loader = loaders.current.get(loaderKey);
    if (!info || !loader) return;
    let alive = true;
    const decode = async (zz: number, png: Promise<Blob>) => {
      const key = `${zz}|${wq}`;
      const cached = bitmapCache.current.get(key);
      if (cached) return cached;
      // không chuyển đổi không gian màu / nội suy: 1 pixel PNG = 1 voxel
      const bm = await createImageBitmap(await png, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
      bitmapCache.current.set(key, bm);
      return bm;
    };
    const key = `${z}|${wq}`;
    decode(z, loader.load(z)).then(
      (bm) => {
        if (!alive) return;
        setBitmapState({ key, bm });
        // giải mã sẵn các lát kề đã tải để bước kế tiếp hiện ngay
        for (const n of [z + 1, z - 1, z + 2, z - 2]) {
          const png = loader.peek(n);
          if (png) decode(n, Promise.resolve(png)).catch(() => undefined);
        }
      },
      (e) => {
        // chỉ bỏ qua lỗi do hủy; lỗi giải mã ảnh (`createImageBitmap` ném DOMException InvalidStateError) phải hiện ra
        if (alive && !(e instanceof DOMException && e.name === "AbortError")) setErrState({ key, msg: describeError(lang, e) });
      },
    );
    return () => {
      alive = false;
    };
  }, [info, loaderKey, z, wq, lang]);

  // ---- HU của lát (0,5 MB, chỉ để đọc giá trị và chặn cọ theo HU): chỉ tải khi đã dừng ở lát đó
  useEffect(() => {
    if (!info || !geom) return;
    const ac = new AbortController();
    const show = (data: Int16Array) => {
      huCache.current.set(z, data);
      if (!ac.signal.aborted) setHuState({ z, data });
    };
    const cached = huCache.current.get(z);
    const timer = setTimeout(
      () => {
        if (cached) show(cached);
        else api.sliceHu(studyId, z, geom.nx * geom.ny, ac.signal).then(show, () => undefined);
      },
      cached ? 0 : HU_DELAY_MS,
    );
    return () => {
      clearTimeout(timer);
      ac.abort();
    };
  }, [info, geom, studyId, z]);
  const bitmap = bitmapState?.key === sliceKey ? bitmapState.bm : null;
  const hu = huState?.z === z ? huState.data : null;
  const sliceError = errState?.key === sliceKey ? errState.msg : null;

  // đổi cửa sổ → bộ đệm ảnh cũ vô dụng (khóa đã gồm cửa sổ nên chỉ cần để LRU tự đào thải)

  const clampZ = useCallback((v: number) => Math.max(0, Math.min(nz - 1, v)), [nz]);
  const onSliceDelta = useCallback((d: number) => setZ((cur) => Math.max(0, Math.min(nz - 1, cur + d))), [nz]);

  const editor = selected?.editor ?? null;
  const undo = useCallback(() => {
    const zz = editor?.undo();
    if (zz !== null && zz !== undefined) {
      setZ(zz);
      bump();
    }
  }, [editor, bump]);
  const redo = useCallback(() => {
    const zz = editor?.redo();
    if (zz !== null && zz !== undefined) {
      setZ(zz);
      bump();
    }
  }, [editor, bump]);

  // ---- phím tắt
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (isTyping(e.target) || document.querySelector("[role=dialog]")) return;
      const mod = e.ctrlKey || e.metaKey;
      const k = e.key.toLowerCase();
      if (mod && k === "z" && !e.shiftKey) {
        e.preventDefault();
        undo();
      } else if (mod && (k === "y" || (k === "z" && e.shiftKey))) {
        e.preventDefault();
        redo();
      } else if (!mod && !e.altKey) {
        const hit = TOOLS.find((x) => x.hot.toLowerCase() === k);
        if (hit) setTool(hit.id);
        else if (k === "arrowup" || k === "pageup") {
          e.preventDefault();
          onSliceDelta(-1);
        } else if (k === "arrowdown" || k === "pagedown") {
          e.preventDefault();
          onSliceDelta(1);
        } else if (k === "[") setRadius((r) => ({ ...r, value: Math.max(r.unit === "px" ? 0 : 0.5, r.value - (r.unit === "px" ? 1 : 0.5)) }));
        else if (k === "]") setRadius((r) => ({ ...r, value: r.value + (r.unit === "px" ? 1 : 0.5) }));
        else if (k === "1") setWin(presetWindow("lung"));
        else if (k === "2") setWin(presetWindow("mediastinum"));
        else if (k === "0") canvasHandle.current?.fit();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [undo, redo, onSliceDelta]);

  const layers: OverlayLayer[] = useMemo(() => {
    const out: OverlayLayer[] = [];
    for (const s of segs) {
      if (s.visible && s.key !== selected?.key) out.push({ key: s.key, editor: s.editor, color: s.color });
    }
    if (selected && selected.visible) out.push({ key: selected.key, editor: selected.editor, color: selected.color });
    if (selected?.aiRaw.show && selected.aiRaw.editor) {
      out.push({ key: `${selected.key}:ai_raw`, editor: selected.aiRaw.editor, color: selected.aiRaw.color, outlineOnly: true });
    }
    return out;
  }, [segs, selected]);

  // vòng tròn gợi ý trên lát đang xem (chỉ là lớp hiển thị; không chạm phân đoạn — Z11)
  const detectVisible = detectState.result ? detect.visible() : null;
  const markers = detectVisible && detectState.showMarkers ? markersForSlice(detectVisible, z, spacing[0] ?? 1, detectState.selectedCid) : [];
  const focusCandidate = useCallback(
    (c: DetectCandidate) => {
      const [cz, cy, cx] = c.zyx;
      setZ(clampZ(cz ?? 0));
      canvasHandle.current?.ensureVisible(cx ?? 0, cy ?? 0);
    },
    [clampZ],
  );

  if (!info || !geom) return null;

  const onAiClick = async (hit: { x: number; y: number }) => {
    const lo = zFrom.trim() === "" ? null : Number(zFrom);
    const hi = zTo.trim() === "" ? null : Number(zTo);
    const zRange: [number, number] | null = lo !== null && hi !== null && Number.isInteger(lo) && Number.isInteger(hi) && lo <= hi ? [lo, hi] : null;
    await runAi({ z, y: hit.y, x: hit.x }, { model: model || null, zRange });
  };

  const total = info.shape_zyx[0] ?? 0;
  const touchedSlices = editor ? editor.nonEmptySlices().length : 0;
  const changed = editor ? Object.keys(editor.diff()).length : 0;
  const hint = tool === "polygon" ? t("tool.polygonHint") : tool === "lasso" ? t("tool.lassoHint") : tool === "click" ? t("tool.clickHint") : t("viewer.hint");
  const brushTool = tool === "brush" || tool === "eraser";
  const regionTool = tool === "polygon" || tool === "lasso";

  return (
    <div className="workspace">
      <aside className="toolbar" aria-label={t("tool.group")}>
        <div className="section-label">{t("tool.group")}</div>
        <div role="toolbar" aria-label={t("tool.group")} className="tool-buttons">
          {TOOLS.map((x) => (
            <button
              key={x.id}
              type="button"
              className="btn tool-btn"
              aria-pressed={tool === x.id}
              data-testid={`tool-${x.id}`}
              title={`${t(x.key)} (${x.hot})`}
              onClick={() => setTool(x.id)}
            >
              <span>{t(x.key)}</span>
              <kbd>{x.hot}</kbd>
            </button>
          ))}
        </div>
        <p className="tool-hint-box" data-testid="tool-hint">{hint}</p>

        {tool === "click" && (
          <fieldset className="opts">
            <legend>{t("seg.model")}</legend>
            <select aria-label={t("seg.model")} value={model} onChange={(e) => setModel(e.target.value)} data-testid="model-select">
              <option value="">{t("seg.modelDefault")}</option>
              {models?.bundles.map((b) => (
                <option key={`${b.id}@${b.version}`} value={`${b.id}@${b.version}`}>
                  {modelDisplayName(b.label)} ({b.stage})
                </option>
              ))}
            </select>
            <span className="muted small">{t("seg.zRange")}</span>
            <div className="num-pair">
              <label>
                {t("seg.zFrom")}
                <input type="number" aria-label={t("seg.zFrom")} placeholder={t("seg.zFrom")} min={0} max={total - 1} value={zFrom} onChange={(e) => setZFrom(e.target.value)} className="num" />
              </label>
              <label>
                {t("seg.zTo")}
                <input type="number" aria-label={t("seg.zTo")} placeholder={t("seg.zTo")} min={0} max={total - 1} value={zTo} onChange={(e) => setZTo(e.target.value)} className="num" />
              </label>
            </div>
          </fieldset>
        )}

        {brushTool && (
          <fieldset className="opts" data-testid="brush-options">
            <legend>{t("brush.radius")}</legend>
            <div className="num-pair">
              <input
                type="number"
                aria-label={t("brush.radius")}
                data-testid="brush-radius"
                min={0}
                step={radius.unit === "px" ? 1 : 0.5}
                value={radius.value}
                onChange={(e) => setRadius((r) => ({ ...r, value: Number(e.target.value) }))}
                className="num"
              />
              <select aria-label={t("brush.unit")} data-testid="brush-unit" value={radius.unit} onChange={(e) => setRadius({ unit: e.target.value as "px" | "mm", value: e.target.value === "mm" ? 2 : 3 })}>
                <option value="px">{t("brush.px")}</option>
                <option value="mm">{t("brush.mm")}</option>
              </select>
            </div>
            <label className="check">
              <input type="checkbox" data-testid="clamp-toggle" checked={clamp.enabled} onChange={(e) => setClamp((c) => ({ ...c, enabled: e.target.checked }))} />
              {t("brush.clamp")}
            </label>
            {clamp.enabled && (
              <div className="num-pair">
                <label>
                  {t("brush.lo")}
                  <input type="number" data-testid="clamp-lo" className="num" value={clamp.lo ?? ""} onChange={(e) => setClamp((c) => ({ ...c, lo: e.target.value === "" ? null : Number(e.target.value) }))} />
                </label>
                <label>
                  {t("brush.hi")}
                  <input type="number" data-testid="clamp-hi" className="num" value={clamp.hi ?? ""} onChange={(e) => setClamp((c) => ({ ...c, hi: e.target.value === "" ? null : Number(e.target.value) }))} />
                </label>
              </div>
            )}
            <p className="muted small">{t("brush.clampHint")}</p>
          </fieldset>
        )}

        {regionTool && (
          <fieldset className="opts" data-testid="region-options">
            <legend>{t("tool.regionMode")}</legend>
            <div className="row" role="radiogroup" aria-label={t("tool.regionMode")}>
              <label className="check">
                <input type="radio" name="region" data-testid="region-fill" checked={!regionErase} onChange={() => setRegionErase(false)} />
                {t("tool.fill")}
              </label>
              <label className="check">
                <input type="radio" name="region" data-testid="region-erase" checked={regionErase} onChange={() => setRegionErase(true)} />
                {t("tool.erase")}
              </label>
            </div>
          </fieldset>
        )}

        <hr />
        <div className="history-row">
          <button type="button" className="btn btn-sm" data-testid="undo" disabled={!editor?.canUndo} onClick={undo} title="Ctrl+Z">
            {t("edit.undo")}
          </button>
          <button type="button" className="btn btn-sm" data-testid="redo" disabled={!editor?.canRedo} onClick={redo} title="Ctrl+Y">
            {t("edit.redo")}
          </button>
        </div>
        <button
          type="button"
          className="btn btn-sm btn-block"
          data-testid="clear-slice"
          disabled={!editor || editor.count(z) === 0}
          onClick={() => {
            if (editor?.clearSlice(z)) bump();
          }}
        >
          {t("edit.clearSlice")}
        </button>
        <p className="muted small">{t("edit.historyHint", { n: 100 })}</p>
        {selected && changed > 0 && <p className="muted small mono" data-testid="changed-slices">{t("edit.changedSlices", { n: changed })}</p>}
        <span className="visually-hidden" aria-live="polite">{touchedSlices}</span>
      </aside>

      <section className="stage" aria-label={t("study.viewer")}>
        <div className="stage-bar">
          <div className="control-group">
            <div className="seg-group" role="group" aria-label={t("viewer.window")}>
              {(["lung", "mediastinum", "custom"] as const).map((p) => (
                <button
                  key={p}
                  type="button"
                  className="btn btn-sm"
                  aria-pressed={win.preset === p}
                  data-testid={`window-${p}`}
                  onClick={() => setWin(p === "custom" ? { preset: "custom", wl: win.wl, ww: win.ww } : presetWindow(p))}
                >
                  {t(`viewer.${p}`)}
                </button>
              ))}
            </div>
            {win.preset === "custom" && (
              <>
                <label className="small muted">
                  {t("viewer.wl")} <input type="number" className="num" value={win.wl} onChange={(e) => setWin({ ...win, wl: Number(e.target.value) })} />
                </label>
                <label className="small muted">
                  {t("viewer.ww")} <input type="number" className="num" min={1} value={win.ww} onChange={(e) => setWin({ ...win, ww: Number(e.target.value) })} />
                </label>
              </>
            )}
          </div>
          <div className="seg-group">
            <button type="button" className="btn btn-sm" onClick={() => canvasHandle.current?.zoomBy(0.8)} aria-label={t("viewer.zoomOut")}>−</button>
            <button type="button" className="btn btn-sm" onClick={() => canvasHandle.current?.fit()}>{t("viewer.fit")}</button>
            <button type="button" className="btn btn-sm" onClick={() => canvasHandle.current?.zoomBy(1.25)} aria-label={t("viewer.zoomIn")}>+</button>
          </div>
          <div className="control-group small">
            <label className="opacity-control">
              <span>{t("viewer.opacity")}</span>
              <input type="range" min={0.1} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} />
            </label>
            <label className="check"><input type="checkbox" checked={showFill} onChange={(e) => setShowFill(e.target.checked)} />{t("viewer.showFill")}</label>
            <label className="check"><input type="checkbox" checked={showOutline} onChange={(e) => setShowOutline(e.target.checked)} />{t("viewer.showOutline")}</label>
          </div>
        </div>

        <SliceCanvas
          ref={canvasHandle}
          geom={geom}
          spacingYX={[spacing[1] ?? 1, spacing[2] ?? 1]}
          z={z}
          bitmap={bitmap}
          hu={hu}
          layers={layers}
          activeEditor={editor}
          tool={tool}
          radius={radius}
          clamp={clamp}
          regionErase={regionErase}
          opacity={opacity}
          showFill={showFill}
          showOutline={showOutline}
          markers={markers}
          ariaLabel={t("viewer.canvasLabel")}
          onSliceDelta={onSliceDelta}
          onAiClick={onAiClick}
          onEdited={bump}
          onBlocked={(r) => setNotice("error", t(r === "noSeg" ? "tool.needSeg" : "tool.needHu"))}
        />
        {sliceError && <p role="alert" className="error-text">{t("viewer.sliceError")}: {sliceError}</p>}

        <div className="slice-bar">
          <label htmlFor="slice-range">{t("viewer.slice")}</label>
          <input
            id="slice-range"
            data-testid="slice-range"
            type="range"
            min={0}
            max={Math.max(0, total - 1)}
            value={z}
            onChange={(e) => setZ(clampZ(Number(e.target.value)))}
            aria-valuetext={t("viewer.sliceOf", { z, n: total - 1 })}
          />
          <output data-testid="slice-index">{t("viewer.sliceOf", { z, n: total - 1 })}</output>
          {preload?.key === loaderKey && preload.n < total && (
            <span className="muted small" data-testid="preload">{t("viewer.preload", { p: Math.floor((100 * preload.n) / total) })}</span>
          )}
        </div>
      </section>

      <SegPanel onJump={(zz) => setZ(clampZ(zz))} top={<DetectPanel onFocus={focusCandidate} segModel={model} />} />
    </div>
  );
}
