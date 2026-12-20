"use client";

/**
 * Canvas hiển thị một lát CT + lớp phủ mặt nạ + tương tác (SPECS §12.3).
 *
 * - Mọi đổi tọa độ màn hình → voxel đều qua `screenToVoxel` (`lib/viewer/transform.ts`).
 * - Ảnh và lớp mặt nạ vẽ với `imageSmoothingEnabled = false` (1 pixel = 1 voxel, không nội suy).
 * - Cọ / Tẩy / Đa giác / Lasso chỉ sửa `MaskEditor` đang chọn; mỗi nét / đa giác là MỘT bước Undo.
 * - Các thuộc tính `data-*` trên canvas (zoom, pan, aspect) cho phép e2e đổi voxel → tọa độ màn hình bằng chính
 *   `voxelCenterToScreen`.
 * - Vòng tròn gợi ý nốt (Phase 16, `Z11`): nét đứt mảnh đơn sắc `1.5px`, tâm đổi qua `markerToScreen` →
 *   `voxelCenterToScreen` (cùng zoom / pan); chỉ là lớp hiển thị, không chạm tới mặt nạ nào.
 */
import { forwardRef, useCallback, useEffect, useImperativeHandle, useRef, useState } from "react";
import { markerToScreen, type DetectMarker } from "@/lib/detect";
import { useI18n } from "@/lib/i18n";
import { applyBrush, brushRadiiVoxels, stampCenters, type BrushRadius, type HuClamp } from "@/lib/viewer/brush";
import type { MaskEditor } from "@/lib/viewer/editor";
import { applyRegion, decimate, polygonVoxels } from "@/lib/viewer/polygon";
import {
  fitView,
  imageToScreen,
  screenToVoxel,
  voxelCenterToScreen,
  zoomAt,
  type Geometry,
  type Point,
  type View,
  type VoxelHit,
} from "@/lib/viewer/transform";

export type Tool = "click" | "brush" | "eraser" | "polygon" | "lasso" | "pan";

/** Khe (px màn hình) giữa thiết diện ước lượng của gợi ý nốt và vòng tròn đánh dấu. */
export const MARKER_GAP_PX = 4;

export interface OverlayLayer {
  key: string;
  editor: MaskEditor;
  color: string;
  /** lớp AI gốc chỉ vẽ viền */
  outlineOnly?: boolean;
}

export interface SliceCanvasHandle {
  fit: () => void;
  zoomBy: (factor: number) => void;
  cancelPending: () => void;
  /** Giữ zoom; nếu tâm voxel `(x, y)` nằm ngoài khung nhìn thì dời pan để nó về giữa. */
  ensureVisible: (x: number, y: number) => void;
}

interface Props {
  geom: Geometry;
  spacingYX: [number, number];
  z: number;
  bitmap: ImageBitmap | null;
  hu: Int16Array | null;
  layers: OverlayLayer[];
  activeEditor: MaskEditor | null;
  tool: Tool;
  radius: BrushRadius;
  clamp: HuClamp;
  regionErase: boolean;
  opacity: number;
  showFill: boolean;
  showOutline: boolean;
  /** vòng tròn gợi ý nốt trên lát đang xem (`markersForSlice`) */
  markers?: DetectMarker[];
  ariaLabel: string;
  onSliceDelta: (d: number) => void;
  onAiClick: (hit: VoxelHit) => void;
  onEdited: () => void;
  onBlocked: (reason: "noSeg" | "needHu") => void;
}

function hexToRgb(hex: string): [number, number, number] {
  const m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex);
  return m ? [parseInt(m[1]!, 16), parseInt(m[2]!, 16), parseInt(m[3]!, 16)] : [255, 0, 0];
}

/** Dựng ảnh RGBA của lớp mặt nạ: ruột (alpha vừa) + viền (alpha 255). */
function paintMask(canvas: HTMLCanvasElement, slice: Uint8Array | undefined, nx: number, ny: number, color: string, fill: boolean, outline: boolean): void {
  if (canvas.width !== nx || canvas.height !== ny) {
    canvas.width = nx;
    canvas.height = ny;
  }
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(nx, ny);
  if (slice) {
    const [r, g, b] = hexToRgb(color);
    const d = img.data;
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const i = y * nx + x;
        if (!slice[i]) continue;
        const edge = x === 0 || y === 0 || x === nx - 1 || y === ny - 1 || !slice[i - 1] || !slice[i + 1] || !slice[i - nx] || !slice[i + nx];
        const a = edge && outline ? 255 : fill ? 150 : 0;
        if (a === 0) continue;
        const o = i * 4;
        d[o] = r;
        d[o + 1] = g;
        d[o + 2] = b;
        d[o + 3] = a;
      }
    }
  }
  ctx.putImageData(img, 0, 0);
}

interface HoverInfo {
  hit: VoxelHit;
  hu: number | null;
}

export const SliceCanvas = forwardRef<SliceCanvasHandle, Props>(function SliceCanvas(props, ref) {
  const { t } = useI18n();
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const propsRef = useRef(props);
  propsRef.current = props;

  const viewRef = useRef<View>({ zoom: 1, panX: 0, panY: 0 });
  const sizeRef = useRef({ w: 0, h: 0, dpr: 1 });
  const fittedFor = useRef<string>("");
  const maskCanvases = useRef(new Map<string, { canvas: HTMLCanvasElement; sig: string }>());
  const rafRef = useRef(0);
  const spaceRef = useRef(false);
  const hoverRef = useRef<VoxelHit | null>(null);
  const strokeRef = useRef<{ z: number; last: Point; flipped: number[]; editor: MaskEditor } | null>(null);
  const polyRef = useRef<Point[]>([]);
  const lassoRef = useRef<Point[] | null>(null);
  const panRef = useRef<{ sx: number; sy: number; px: number; py: number } | null>(null);
  const clickRef = useRef<{ x: number; y: number } | null>(null);
  const [hover, setHover] = useState<HoverInfo | null>(null);

  // ---------------------------------------------------------------- vẽ
  const draw = useCallback(() => {
    rafRef.current = 0;
    const canvas = canvasRef.current;
    const p = propsRef.current;
    if (!canvas) return;
    const { w, h, dpr } = sizeRef.current;
    if (w === 0 || h === 0) return;
    const ctx = canvas.getContext("2d")!;
    const view = viewRef.current;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, w, h);
    ctx.imageSmoothingEnabled = false;

    ctx.save();
    ctx.translate(view.panX, view.panY);
    ctx.scale(view.zoom, view.zoom * p.geom.aspectY);
    if (p.bitmap) ctx.drawImage(p.bitmap, 0, 0, p.geom.nx, p.geom.ny);
    ctx.globalAlpha = p.opacity;
    for (const layer of p.layers) {
      const slice = layer.editor.slice(p.z);
      if (!slice) continue;
      const fill = layer.outlineOnly ? false : p.showFill;
      const outline = layer.outlineOnly ? true : p.showOutline;
      const sig = `${p.z}|${layer.editor.version}|${layer.color}|${fill}|${outline}`;
      let entry = maskCanvases.current.get(layer.key);
      if (!entry) {
        entry = { canvas: document.createElement("canvas"), sig: "" };
        maskCanvases.current.set(layer.key, entry);
      }
      if (entry.sig !== sig) {
        paintMask(entry.canvas, slice, p.geom.nx, p.geom.ny, layer.color, fill, outline);
        entry.sig = sig;
      }
      ctx.drawImage(entry.canvas, 0, 0, p.geom.nx, p.geom.ny);
    }
    ctx.restore();

    // đa giác / lasso đang vẽ
    const poly = lassoRef.current ?? polyRef.current;
    if (poly.length > 0) {
      ctx.save();
      ctx.strokeStyle = "#ffe066";
      ctx.fillStyle = "#ffe066";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      poly.forEach((v, i) => {
        const s = imageToScreen(v, view, p.geom);
        if (i === 0) ctx.moveTo(s.x, s.y);
        else ctx.lineTo(s.x, s.y);
      });
      if (lassoRef.current) ctx.closePath();
      ctx.stroke();
      if (!lassoRef.current) {
        for (const v of poly) {
          const s = imageToScreen(v, view, p.geom);
          ctx.fillRect(s.x - 3, s.y - 3, 6, 6);
        }
      }
      ctx.restore();
    }

    // vòng tròn gợi ý nốt: nét đứt mảnh đơn sắc; gợi ý đang chọn đậm hơn (độ mờ), không đổi màu
    const markers = p.markers ?? [];
    if (markers.length > 0) {
      ctx.save();
      ctx.font = "11px ui-monospace, Consolas, monospace";
      ctx.textBaseline = "bottom";
      for (const m of markers) {
        // vòng tròn bao NGOÀI thiết diện ước lượng (+ khe MARKER_GAP_PX) để không che viền nốt / mặt nạ; dưới nét đứt sáng
        // có một nét liền tối rất mảnh làm nền tương phản trên mô sáng — vẫn đơn sắc, không icon
        const { center, radius: r0 } = markerToScreen(m, view, p.geom, p.spacingYX[1]);
        const radius = r0 + MARKER_GAP_PX;
        ctx.globalAlpha = m.selected ? 1 : 0.55;
        ctx.setLineDash([]);
        ctx.strokeStyle = "rgba(9, 12, 16, 0.7)";
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.arc(center.x, center.y, radius, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([5, 4]);
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = "#f1f5f9";
        ctx.fillStyle = "#f1f5f9";
        ctx.beginPath();
        ctx.arc(center.x, center.y, radius, 0, Math.PI * 2);
        ctx.stroke();
        if (m.selected) ctx.fillText(`#${m.cid}`, center.x + radius * 0.72 + 3, center.y - radius * 0.72 - 2);
      }
      ctx.restore();
    }
    const sel = markers.find((m) => m.selected);
    canvas.dataset.markers = String(markers.length);
    canvas.dataset.markerSelected = sel ? `${sel.x},${sel.y}` : "";

    // xem trước đầu cọ
    const hv = hoverRef.current;
    if (hv && (p.tool === "brush" || p.tool === "eraser")) {
      const { rx, ry } = brushRadiiVoxels(p.radius, p.spacingYX[0], p.spacingYX[1]);
      const c = imageToScreen({ x: hv.x + 0.5, y: hv.y + 0.5 }, view, p.geom);
      ctx.save();
      ctx.strokeStyle = p.tool === "eraser" ? "#ff7875" : "#95de64";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.ellipse(c.x, c.y, Math.max(1, (rx + 0.5) * view.zoom), Math.max(1, (ry + 0.5) * view.zoom * p.geom.aspectY), 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    canvas.dataset.zoom = String(view.zoom);
    canvas.dataset.panX = String(view.panX);
    canvas.dataset.panY = String(view.panY);
    canvas.dataset.aspectY = String(p.geom.aspectY);
    canvas.dataset.nx = String(p.geom.nx);
    canvas.dataset.ny = String(p.geom.ny);
    canvas.dataset.z = String(p.z);
    canvas.dataset.ready = p.bitmap ? "1" : "0";
    canvas.dataset.huReady = p.hu ? "1" : "0";
  }, []);

  const schedule = useCallback(() => {
    if (!rafRef.current) rafRef.current = requestAnimationFrame(draw);
  }, [draw]);

  const setView = useCallback(
    (v: View) => {
      viewRef.current = v;
      schedule();
    },
    [schedule],
  );

  const fit = useCallback(() => {
    const { w, h } = sizeRef.current;
    if (w > 0 && h > 0) setView(fitView(w, h, propsRef.current.geom));
  }, [setView]);

  useImperativeHandle(
    ref,
    () => ({
      fit,
      zoomBy: (f: number) => {
        const { w, h } = sizeRef.current;
        setView(zoomAt(viewRef.current, { x: w / 2, y: h / 2 }, f, propsRef.current.geom));
      },
      cancelPending: () => {
        polyRef.current = [];
        lassoRef.current = null;
        schedule();
      },
      ensureVisible: (x: number, y: number) => {
        const { w, h } = sizeRef.current;
        const v = viewRef.current;
        const g = propsRef.current.geom;
        const c = voxelCenterToScreen(x, y, v, g);
        const margin = 24;
        if (w <= 0 || h <= 0 || (c.x >= margin && c.x <= w - margin && c.y >= margin && c.y <= h - margin)) return;
        setView({ ...v, panX: v.panX + (w / 2 - c.x), panY: v.panY + (h / 2 - c.y) });
      },
    }),
    [fit, setView, schedule],
  );

  // ---------------------------------------------------------------- kích thước
  useEffect(() => {
    const wrap = wrapRef.current;
    const canvas = canvasRef.current;
    if (!wrap || !canvas) return;
    const ro = new ResizeObserver(() => {
      const r = wrap.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      sizeRef.current = { w: r.width, h: r.height, dpr };
      canvas.width = Math.max(1, Math.round(r.width * dpr));
      canvas.height = Math.max(1, Math.round(r.height * dpr));
      canvas.style.width = `${r.width}px`;
      canvas.style.height = `${r.height}px`;
      const g = propsRef.current.geom;
      const key = `${g.nx}x${g.ny}x${g.aspectY}`;
      if (fittedFor.current !== key) {
        fittedFor.current = key;
        viewRef.current = fitView(r.width, r.height, g);
      }
      schedule();
    });
    ro.observe(wrap);
    return () => ro.disconnect();
  }, [schedule]);

  // vẽ lại khi props đổi (lát, ảnh, lớp, độ mờ, công cụ…)
  useEffect(() => {
    schedule();
  });
  // dọn RAF khi gỡ; PHẢI đặt lại về 0, nếu không (StrictMode gỡ → gắn lại) `schedule` tưởng còn khung chờ và không vẽ nữa
  useEffect(
    () => () => {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = 0;
    },
    [],
  );

  // ---------------------------------------------------------------- hover (HU dưới con trỏ)
  const hoverRaf = useRef(0);
  const updateHover = useCallback((p: Point | null) => {
    const props = propsRef.current;
    hoverRef.current = p ? screenToVoxel(p, viewRef.current, props.geom) : null;
    if (hoverRaf.current) return;
    hoverRaf.current = requestAnimationFrame(() => {
      hoverRaf.current = 0;
      const hit = hoverRef.current;
      const pr = propsRef.current;
      if (!hit) return setHover(null);
      setHover({ hit, hu: hit.inside && pr.hu ? (pr.hu[hit.y * pr.geom.nx + hit.x] ?? null) : null });
    });
  }, []);
  useEffect(
    () => () => {
      cancelAnimationFrame(hoverRaf.current);
      hoverRaf.current = 0;
    },
    [],
  );

  // ---------------------------------------------------------------- thao tác
  const local = (e: { clientX: number; clientY: number }): Point => {
    const r = canvasRef.current!.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };

  const paintAt = (hit: VoxelHit) => {
    const s = strokeRef.current;
    const p = propsRef.current;
    if (!s) return;
    const { rx, ry } = brushRadiiVoxels(p.radius, p.spacingYX[0], p.spacingYX[1]);
    const centers = stampCenters(s.last, { x: hit.x, y: hit.y });
    if (centers.length === 0) return;
    const slice = s.editor.ensureSlice(s.z);
    const flipped = applyBrush({
      mask: slice, nx: p.geom.nx, ny: p.geom.ny, hu: p.hu, centers, rx, ry, erase: p.tool === "eraser", clamp: p.clamp,
    });
    s.last = { x: hit.x, y: hit.y };
    if (flipped.length) {
      for (const i of flipped) s.flipped.push(i);
      s.editor.touch(s.z);
      schedule();
    }
  };

  const finishStroke = () => {
    const s = strokeRef.current;
    strokeRef.current = null;
    if (s && s.editor.commit(s.z, s.flipped)) propsRef.current.onEdited();
  };

  const applyPolygon = (vertices: Point[]) => {
    const p = propsRef.current;
    const ed = p.activeEditor;
    if (!ed || vertices.length < 3) return;
    const idx = polygonVoxels(vertices, p.geom.nx, p.geom.ny);
    const slice = ed.ensureSlice(p.z);
    const flipped = applyRegion(slice, idx, p.regionErase);
    ed.touch(p.z);
    if (ed.commit(p.z, flipped)) p.onEdited();
    schedule();
  };

  const closePolygon = () => {
    const v = polyRef.current;
    polyRef.current = [];
    if (v.length >= 3) applyPolygon(v);
    schedule();
  };

  const onPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const p = propsRef.current;
    const pt = local(e);
    const canvas = canvasRef.current!;
    canvas.focus();
    // kéo để di chuyển: chuột giữa, Space + kéo, hoặc công cụ Di chuyển
    if (e.button === 1 || (e.button === 0 && (spaceRef.current || p.tool === "pan"))) {
      e.preventDefault();
      panRef.current = { sx: pt.x, sy: pt.y, px: viewRef.current.panX, py: viewRef.current.panY };
      canvas.setPointerCapture(e.pointerId);
      return;
    }
    if (e.button !== 0) return;
    const hit = screenToVoxel(pt, viewRef.current, p.geom);
    if (p.tool === "click") {
      clickRef.current = pt;
      canvas.setPointerCapture(e.pointerId);
      return;
    }
    if (!p.activeEditor) {
      p.onBlocked("noSeg");
      return;
    }
    if (p.tool === "brush" || p.tool === "eraser") {
      if (p.tool === "brush" && p.clamp.enabled && !p.hu) {
        p.onBlocked("needHu");
        return;
      }
      canvas.setPointerCapture(e.pointerId);
      strokeRef.current = { z: p.z, last: { x: hit.x, y: hit.y }, flipped: [], editor: p.activeEditor };
      // điểm đầu: tô tại chính voxel (stampCenters(null) → chỉ điểm đích)
      const first = stampCenters(null, { x: hit.x, y: hit.y });
      const { rx, ry } = brushRadiiVoxels(p.radius, p.spacingYX[0], p.spacingYX[1]);
      const slice = p.activeEditor.ensureSlice(p.z);
      const flipped = applyBrush({ mask: slice, nx: p.geom.nx, ny: p.geom.ny, hu: p.hu, centers: first, rx, ry, erase: p.tool === "eraser", clamp: p.clamp });
      strokeRef.current.flipped.push(...flipped);
      p.activeEditor.touch(p.z);
      schedule();
    } else if (p.tool === "polygon") {
      const last = polyRef.current[polyRef.current.length - 1];
      const lastScreen = last ? imageToScreen(last, viewRef.current, p.geom) : null;
      if (lastScreen && Math.hypot(lastScreen.x - pt.x, lastScreen.y - pt.y) < 3) return; // nhấp đúp: đừng thêm đỉnh trùng
      const first = polyRef.current[0];
      if (first && polyRef.current.length >= 3) {
        const fs = imageToScreen(first, viewRef.current, p.geom);
        if (Math.hypot(fs.x - pt.x, fs.y - pt.y) < 8) {
          closePolygon();
          return;
        }
      }
      polyRef.current = [...polyRef.current, { x: hit.fx, y: hit.fy }];
      schedule();
    } else if (p.tool === "lasso") {
      canvas.setPointerCapture(e.pointerId);
      lassoRef.current = [{ x: hit.fx, y: hit.fy }];
      schedule();
    }
  };

  const onPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const pt = local(e);
    const p = propsRef.current;
    if (panRef.current) {
      const a = panRef.current;
      setView({ ...viewRef.current, panX: a.px + (pt.x - a.sx), panY: a.py + (pt.y - a.sy) });
      return;
    }
    updateHover(pt);
    const hit = screenToVoxel(pt, viewRef.current, p.geom);
    if (strokeRef.current) paintAt(hit);
    else if (lassoRef.current) {
      lassoRef.current = decimate([...lassoRef.current, { x: hit.fx, y: hit.fy }], 0.5);
      schedule();
    } else if (p.tool === "brush" || p.tool === "eraser") schedule();
  };

  const onPointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const p = propsRef.current;
    const canvas = canvasRef.current!;
    if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
    if (panRef.current) {
      panRef.current = null;
      return;
    }
    if (clickRef.current) {
      const start = clickRef.current;
      clickRef.current = null;
      const pt = local(e);
      if (Math.hypot(pt.x - start.x, pt.y - start.y) <= 5) {
        const hit = screenToVoxel(pt, viewRef.current, p.geom);
        if (hit.inside) p.onAiClick(hit);
      }
      return;
    }
    if (strokeRef.current) finishStroke();
    if (lassoRef.current) {
      const pts = lassoRef.current;
      lassoRef.current = null;
      applyPolygon(pts);
      schedule();
    }
  };

  // cuộn: đổi lát; Ctrl/⌘ + cuộn: zoom tại con trỏ (cần listener không-passive để chặn cuộn trang)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const p = propsRef.current;
      if (e.ctrlKey || e.metaKey) {
        const f = Math.exp(-Math.sign(e.deltaY) * 0.15);
        setView(zoomAt(viewRef.current, local(e), f, p.geom));
      } else {
        p.onSliceDelta(e.deltaY > 0 ? 1 : -1);
      }
    };
    canvas.addEventListener("wheel", onWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", onWheel);
  }, [setView]);

  // phím: Space (kéo di chuyển), Enter / Esc / Backspace cho đa giác
  useEffect(() => {
    const typing = (t: EventTarget | null) => t instanceof HTMLElement && /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName) && (t as HTMLInputElement).type !== "range";
    const down = (e: KeyboardEvent) => {
      if (typing(e.target)) return;
      if (e.code === "Space" && e.target === canvasRef.current) {
        spaceRef.current = true;
        e.preventDefault();
      }
      if (polyRef.current.length === 0) return;
      if (e.key === "Enter") {
        e.preventDefault();
        closePolygon();
      } else if (e.key === "Escape") {
        polyRef.current = [];
        schedule();
      } else if (e.key === "Backspace") {
        e.preventDefault();
        polyRef.current = polyRef.current.slice(0, -1);
        schedule();
      }
    };
    const up = (e: KeyboardEvent) => {
      if (e.code === "Space") spaceRef.current = false;
    };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [schedule]);

  // đổi lát / công cụ / phân đoạn → hủy đa giác dở dang (đa giác thuộc về một lát)
  const { z, tool, activeEditor } = props;
  useEffect(() => {
    polyRef.current = [];
    lassoRef.current = null;
    schedule();
  }, [z, tool, activeEditor, schedule]);

  const cursor = props.tool === "pan" ? "grab" : "crosshair";
  return (
    <div ref={wrapRef} className="canvas-wrap">
      <canvas
        ref={canvasRef}
        tabIndex={0}
        role="img"
        aria-label={props.ariaLabel}
        data-testid="slice-canvas"
        style={{ cursor, touchAction: "none" }}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerLeave={() => updateHover(null)}
        onDoubleClick={() => props.tool === "polygon" && closePolygon()}
        onContextMenu={(e) => e.preventDefault()}
      />
      <div className="canvas-status" aria-live="off" data-testid="canvas-status">
        {hover && hover.hit.inside ? (
          <>
            {t("viewer.cursor", { x: hover.hit.x, y: hover.hit.y, z: props.z })}
            {hover.hu !== null && <> · {t("viewer.cursorHu", { hu: hover.hu })}</>}
          </>
        ) : (
          t("viewer.cursorOut")
        )}
      </div>
      {!props.bitmap && <div className="canvas-loading">{t("viewer.loadingSlice")}</div>}
    </div>
  );
});

