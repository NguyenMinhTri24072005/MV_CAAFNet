"use client";

/**
 * Trạng thái của MỘT ca đang mở (SPECS §12.3): thông tin ca, các phân đoạn kèm `MaskEditor`, lưu / xóa / chạy AI.
 * Nằm ở `studies/[id]/layout.tsx` nên được giữ nguyên khi chuyển giữa Trình xem ↔ Kết quả (không mất thay đổi chưa lưu).
 * Server là nguồn sự thật của số đo / revision / origin; client chỉ giữ thêm trạng thái "chưa lưu".
 */
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
  type ReactNode,
} from "react";
import {
  api,
  ApiError,
  type InfoResponse,
  type ModelsResponse,
  type SeedSource,
  type SegmentationDetail,
  type SegmentationSummary,
  type StudyInfo,
} from "./api/client";
import { DETECT_MAX_CANDIDATES, DetectController, type DetectResponse } from "./detect";
import { describeError, useI18n } from "./i18n";
import { sessionClock } from "./session";
import { MaskEditor } from "./viewer/editor";
import { buildManualBody, buildPatchBody, hasChanges } from "./viewer/save";
import { geometryFrom, type Geometry } from "./viewer/transform";

export const DRAFT_KEY = "draft";
const PALETTE = ["#ff4d4f", "#36cfc9", "#ffc53d", "#9254de", "#73d13d", "#ff85c0", "#4096ff", "#ff9c6e"];
export const AI_RAW_DEFAULT_COLOR = "#ffa940";

export interface AiRawLayer {
  editor: MaskEditor | null;
  show: boolean;
  loading: boolean;
  color: string;
}

export interface SegState {
  key: string;
  summary: SegmentationSummary | null;
  editor: MaskEditor;
  note: string;
  savedNote: string | null;
  color: string;
  visible: boolean;
  loaded: boolean;
  saving: boolean;
  aiRaw: AiRawLayer;
}

export interface Notice {
  kind: "info" | "success" | "error";
  text: string;
  id: number;
}

export interface StudyContextValue {
  studyId: string;
  info: StudyInfo | null;
  geom: Geometry | null;
  warnings: string[];
  loadError: string | null;
  expired: boolean;
  segs: SegState[];
  selectedKey: string | null;
  selected: SegState | null;
  select: (key: string | null) => void;
  server: InfoResponse | null;
  models: ModelsResponse | null;
  notice: Notice | null;
  setNotice: (kind: Notice["kind"], text: string) => void;
  clearNotice: () => void;
  busyAi: boolean;
  /** buộc vẽ lại sau khi mặt nạ đổi (nét vẽ, undo/redo) */
  bump: () => void;
  isDirty: (s: SegState) => boolean;
  anyDirty: boolean;
  setNote: (key: string, note: string) => void;
  setVisible: (key: string, v: boolean) => void;
  setColor: (key: string, c: string) => void;
  newDraft: () => void;
  runAi: (
    click: { z: number; y: number; x: number },
    opts?: { model?: string | null; zRange?: [number, number] | null; seedSource?: SeedSource; detectorModel?: string | null },
  ) => Promise<SegmentationDetail | null>;
  /** Gợi ý nốt tự động (`Z11`): trạng thái lượt quét, tách hẳn khỏi các phân đoạn. */
  detect: DetectController;
  /** Chạy `POST .../detect` qua `detect` (bỏ qua nếu đang quét); không tạo / sửa / làm `dirty` phân đoạn nào. */
  runDetect: () => Promise<DetectResponse | null>;
  saveSeg: (key: string) => Promise<boolean>;
  saveAll: () => Promise<boolean>;
  deleteSeg: (key: string) => Promise<void>;
  importMask: (file: File) => Promise<boolean>;
  toggleAiRaw: (key: string, show: boolean) => Promise<void>;
  setAiRawColor: (key: string, c: string) => void;
  extendSession: () => Promise<void>;
  deleteStudy: () => Promise<void>;
}

const Ctx = createContext<StudyContextValue | null>(null);
/** Ngữ cảnh thô — chỉ để test dựng một thành phần với giá trị giả (ứng dụng dùng `StudyProvider` + `useStudy`). */
export const StudyContext = Ctx;

export function useStudy(): StudyContextValue {
  const c = useContext(Ctx);
  if (!c) throw new Error("useStudy phải nằm trong <StudyProvider>");
  return c;
}

export const WARNINGS_KEY = (id: string) => `caafseg.warnings.${id}`;

function emptyAiRaw(): AiRawLayer {
  return { editor: null, show: false, loading: false, color: AI_RAW_DEFAULT_COLOR };
}

function toSummary(d: SegmentationDetail): SegmentationSummary {
  const { slices: _s, shape_yx: _sh, layer: _l, seconds: _sec, n_patches: _n, ...rest } = d;
  void _s; void _sh; void _l; void _sec; void _n;
  return rest;
}

/** Kho phân đoạn có thể biến đổi tại chỗ (MaskEditor rất nặng, không clone qua state); `bump()` báo React vẽ lại. */
class SegStore {
  map = new Map<string, SegState>();
  version = 0;
  private listeners = new Set<() => void>();
  subscribe = (l: () => void) => {
    this.listeners.add(l);
    return () => void this.listeners.delete(l);
  };
  getVersion = () => this.version;
  bump = () => {
    this.version++;
    this.listeners.forEach((l) => l());
  };
}

export function StudyProvider({ studyId, children }: { studyId: string; children: ReactNode }) {
  const { t, lang } = useI18n();
  const [info, setInfo] = useState<StudyInfo | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [expired, setExpired] = useState(false);
  const [warnings, setWarnings] = useState<string[]>([]);
  const [server, setServer] = useState<InfoResponse | null>(null);
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [selectedKey, setSelectedKey] = useState<string | null>(null);
  const [notice, setNoticeState] = useState<Notice | null>(null);
  const [busyAi, setBusyAi] = useState(false);
  const [store] = useState(() => new SegStore());
  const [detect] = useState(() => new DetectController());
  const segMap = store.map;
  useSyncExternalStore(store.subscribe, store.getVersion, store.getVersion);
  const colorIdx = useRef(0);
  const noticeId = useRef(0);
  const langRef = useRef(lang);
  useEffect(() => {
    langRef.current = lang;
  }, [lang]);

  const bump = store.bump;
  const setNotice = useCallback((kind: Notice["kind"], text: string) => {
    setNoticeState({ kind, text, id: ++noticeId.current });
  }, []);
  const clearNotice = useCallback(() => setNoticeState(null), []);

  const fail = useCallback(
    (e: unknown) => {
      if (e instanceof ApiError && e.status === 404 && e.code === "study_not_found") setExpired(true);
      setNotice("error", describeError(langRef.current, e));
    },
    [setNotice],
  );

  const nextColor = () => PALETTE[colorIdx.current++ % PALETTE.length]!;

  const makeState = useCallback(
    (summary: SegmentationSummary | null, shape: readonly number[], rle: Record<string, number[]>, loaded: boolean): SegState => ({
      key: summary?.sid ?? DRAFT_KEY,
      summary,
      editor: new MaskEditor(shape, rle),
      note: summary?.note ?? "",
      savedNote: summary?.note ?? null,
      color: nextColor(),
      visible: true,
      loaded,
      saving: false,
      aiRaw: emptyAiRaw(),
    }),
    [],
  );

  // --- nạp ca + danh sách phân đoạn + thông tin máy chủ ---
  useEffect(() => {
    const ac = new AbortController();
    segMap.clear();
    sessionClock.reset();
    (async () => {
      try {
        const [study, list] = await Promise.all([api.getStudy(studyId, ac.signal), api.listSegmentations(studyId)]);
        if (ac.signal.aborted) return;
        setInfo(study);
        try {
          const raw = window.sessionStorage.getItem(WARNINGS_KEY(studyId));
          if (raw) setWarnings(JSON.parse(raw) as string[]);
        } catch {
          /* bỏ qua */
        }
        for (const s of list.segmentations) segMap.set(s.sid, makeState(s, study.shape_zyx, {}, false));
        const first = list.segmentations[0]?.sid ?? null;
        setSelectedKey(first);
        bump();
        // tải mặt nạ (RLE) của từng phân đoạn
        for (const s of list.segmentations) {
          const d = await api.getSegmentation(studyId, s.sid);
          if (ac.signal.aborted) return;
          const st = segMap.get(s.sid);
          if (st) {
            st.editor.reset(d.slices);
            st.summary = toSummary(d);
            st.loaded = true;
            bump();
          }
        }
      } catch (e) {
        if (ac.signal.aborted || (e instanceof DOMException && e.name === "AbortError")) return;
        if (e instanceof ApiError && e.status === 404) setExpired(true);
        setLoadError(describeError(langRef.current, e));
      }
    })();
    api.info().then(setServer, () => undefined);
    api.models().then(setModels, () => undefined);
    return () => {
      ac.abort();
      detect.dispose();
    };
  }, [studyId, makeState, bump, segMap, detect]);

  // hết hạn phiên theo đồng hồ
  useEffect(() => {
    const id = window.setInterval(() => {
      const r = sessionClock.remaining();
      if (r !== null && r <= 0) setExpired(true);
    }, 1000);
    return () => window.clearInterval(id);
  }, []);

  // đối tượng SegState được sửa tại chỗ (ref) và `bump()` ép render lại → luôn đọc lại danh sách khi render
  const segs = [...segMap.values()];

  const isDirty = useCallback((s: SegState): boolean => {
    if (s.key === DRAFT_KEY) return !s.editor.isEmpty() || s.note.trim() !== "";
    return s.editor.isDirty() || s.note.trim() !== (s.savedNote ?? "").trim();
  }, []);

  const addState = useCallback(
    (st: SegState) => {
      segMap.set(st.key, st);
      bump();
    },
    [segMap, bump],
  );

  const setNote = useCallback((key: string, note: string) => {
    const s = segMap.get(key);
    if (s) {
      s.note = note;
      bump();
    }
  }, [segMap, bump]);
  const setVisible = useCallback((key: string, v: boolean) => {
    const s = segMap.get(key);
    if (s) {
      s.visible = v;
      bump();
    }
  }, [segMap, bump]);
  const setColor = useCallback((key: string, c: string) => {
    const s = segMap.get(key);
    if (s) {
      s.color = c;
      bump();
    }
  }, [segMap, bump]);
  const setAiRawColor = useCallback((key: string, c: string) => {
    const s = segMap.get(key);
    if (s) {
      s.aiRaw.color = c;
      bump();
    }
  }, [segMap, bump]);

  const newDraft = useCallback(() => {
    if (!info) return;
    if (!segMap.has(DRAFT_KEY)) addState(makeState(null, info.shape_zyx, {}, true));
    setSelectedKey(DRAFT_KEY);
  }, [info, makeState, addState, segMap]);

  const refreshAiRaw = useCallback(
    async (key: string) => {
      const s = segMap.get(key);
      if (!s || !info || !s.summary?.has_ai_raw) {
        if (s) s.aiRaw.editor = null;
        bump();
        return;
      }
      s.aiRaw.loading = true;
      bump();
      try {
        const d = await api.getSegmentation(studyId, key, "ai_raw");
        s.aiRaw.editor = new MaskEditor(info.shape_zyx, d.slices);
      } catch (e) {
        fail(e);
      } finally {
        s.aiRaw.loading = false;
        bump();
      }
    },
    [info, studyId, bump, fail, segMap],
  );

  const toggleAiRaw = useCallback(
    async (key: string, show: boolean) => {
      const s = segMap.get(key);
      if (!s) return;
      s.aiRaw.show = show;
      bump();
      if (show && !s.aiRaw.editor) await refreshAiRaw(key);
    },
    [segMap, bump, refreshAiRaw],
  );

  const runAi = useCallback<StudyContextValue["runAi"]>(
    async (click, opts) => {
      if (!info || busyAi) return null;
      setBusyAi(true);
      setNotice("info", t("seg.running"));
      try {
        const seedSource: SeedSource = opts?.seedSource ?? "manual_click";
        const d = await api.segment(studyId, {
          click,
          seed_source: seedSource,
          ...(seedSource === "auto_detect" && opts?.detectorModel ? { detector_model: opts.detectorModel } : {}),
          ...(opts?.model ? { model: opts.model } : {}),
          ...(opts?.zRange ? { z_range: opts.zRange } : {}),
        });
        const st = makeState(toSummary(d), info.shape_zyx, d.slices, true);
        addState(st);
        setSelectedKey(st.key);
        setNotice("success", t("seg.done", { sid: d.sid, s: (d.seconds ?? 0).toFixed(1) }));
        return d;
      } catch (e) {
        if (e instanceof ApiError && e.status === 422 && e.code === "no_nodule") setNotice("error", t("seg.noNodule"));
        else fail(e);
        return null;
      } finally {
        setBusyAi(false);
      }
    },
    [info, busyAi, studyId, makeState, t, fail, setNotice, addState],
  );

  const runDetect = useCallback(async (): Promise<DetectResponse | null> => {
    const res = await detect.run((signal) => api.detect(studyId, { max_candidates: DETECT_MAX_CANDIDATES }, signal));
    if (res) setServer((s) => (!s?.compute || s.compute === "local" ? s : { ...s, compute: res.ran_on === "remote" ? "remote" : "remote_down" }));
    const st = detect.state;
    if (st.status === "error" && st.error instanceof ApiError && st.error.status === 404 && st.error.code === "study_not_found") setExpired(true);
    return res;
  }, [detect, studyId]);

  const saveSeg = useCallback(
    async (key: string): Promise<boolean> => {
      const s = segMap.get(key);
      if (!s || !info || s.saving) return false;
      s.saving = true;
      bump();
      try {
        if (key === DRAFT_KEY) {
          if (s.editor.isEmpty()) {
            setNotice("error", t("seg.manualNeedsMask"));
            return false;
          }
          const d = await api.createManual(studyId, buildManualBody(s.editor, s.note));
          segMap.delete(DRAFT_KEY);
          s.key = d.sid;
          s.summary = toSummary(d);
          s.note = d.note ?? "";
          s.savedNote = d.note ?? null;
          s.editor.rebase(d.slices);
          segMap.set(d.sid, s);
          setSelectedKey(d.sid);
          setNotice("success", t("edit.saveOk", { sid: d.sid, rev: d.revision }));
          return true;
        }
        const sum = s.summary!;
        const body = buildPatchBody(s.editor, sum.revision, { current: s.note, saved: s.savedNote });
        if (!hasChanges(body)) return true;
        if (s.editor.wouldBeEmpty()) {
          setNotice("error", t("edit.emptyMask"));
          return false;
        }
        const hadRaw = sum.has_ai_raw;
        try {
          const d = await api.patchSegmentation(studyId, key, body);
          s.summary = toSummary(d);
          s.note = d.note ?? "";
          s.savedNote = d.note ?? null;
          s.editor.rebase(d.slices);
          if (d.has_ai_raw && (s.aiRaw.show || !hadRaw)) {
            s.aiRaw.editor = null;
            if (s.aiRaw.show) await refreshAiRaw(key);
          }
          setNotice("success", t("edit.saveOk", { sid: d.sid, rev: d.revision }));
          return true;
        } catch (e) {
          if (e instanceof ApiError && e.status === 409) {
            const d = await api.getSegmentation(studyId, key);
            s.summary = toSummary(d);
            s.note = d.note ?? "";
            s.savedNote = d.note ?? null;
            s.editor.reset(d.slices);
            s.aiRaw.editor = null;
            setNotice("error", t("edit.conflict"));
            return false;
          }
          throw e;
        }
      } catch (e) {
        fail(e);
        return false;
      } finally {
        s.saving = false;
        bump();
      }
    },
    [info, studyId, t, fail, setNotice, bump, refreshAiRaw, segMap],
  );

  const saveAll = useCallback(async (): Promise<boolean> => {
    let ok = true;
    for (const s of [...segMap.values()]) {
      if (isDirty(s)) ok = (await saveSeg(s.key)) && ok;
    }
    return ok;
  }, [segMap, isDirty, saveSeg]);

  const deleteSeg = useCallback(
    async (key: string) => {
      const s = segMap.get(key);
      if (!s) return;
      try {
        if (key !== DRAFT_KEY) await api.deleteSegmentation(studyId, key);
        segMap.delete(key);
        setSelectedKey((cur) => (cur === key ? ([...segMap.keys()][0] ?? null) : cur));
        bump();
      } catch (e) {
        fail(e);
      }
    },
    [studyId, bump, fail, segMap],
  );

  const importMask = useCallback(
    async (file: File): Promise<boolean> => {
      if (!info) return false;
      setNotice("info", t("seg.importing"));
      try {
        const d = await api.importMask(studyId, file);
        const st = makeState(toSummary(d), info.shape_zyx, d.slices, true);
        addState(st);
        setSelectedKey(st.key);
        setNotice("success", t("seg.importOk", { sid: d.sid }));
        return true;
      } catch (e) {
        const code = e instanceof ApiError ? e.code : "";
        if (code === "geometry_mismatch") setNotice("error", t("seg.importGeometry"));
        else if (code === "multi_label_mask") setNotice("error", t("seg.importMultiLabel"));
        else if (code === "invalid_mask") setNotice("error", t("seg.importEmpty"));
        else fail(e);
        return false;
      }
    },
    [info, studyId, makeState, addState, setNotice, t, fail],
  );

  const extendSession = useCallback(async () => {
    try {
      await api.getStudy(studyId);
    } catch (e) {
      fail(e);
    }
  }, [studyId, fail]);

  const deleteStudy = useCallback(async () => {
    await api.deleteStudy(studyId);
    detect.dispose();
    segMap.clear();
    sessionClock.reset();
  }, [studyId, segMap, detect]);

  const select = useCallback((key: string | null) => setSelectedKey(key), []);
  const selected = selectedKey ? (segMap.get(selectedKey) ?? null) : null;
  const geom = useMemo(() => (info ? geometryFrom(info.shape_zyx, info.spacing_zyx_mm) : null), [info]);
  const anyDirty = segs.some(isDirty);

  const value: StudyContextValue = {
    studyId, info, geom, warnings, loadError, expired, segs, selectedKey, selected, select, server, models, notice,
    setNotice, clearNotice, busyAi, bump, isDirty, anyDirty, setNote, setVisible, setColor, newDraft, runAi, detect, runDetect, saveSeg,
    saveAll, deleteSeg, importMask, toggleAiRaw, setAiRawColor, extendSession, deleteStudy,
  };
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

