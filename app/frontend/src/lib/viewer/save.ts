/** Dựng thân `PATCH` / `POST .../manual` từ trạng thái editor — CHỈ các lát đã đổi (SPECS §12.3). */
import type { MaskEditor, SlicePatch, SliceRle } from "./editor";

export const NOTE_MAX = 500;

export interface PatchBody {
  base_revision: number;
  slices: SlicePatch;
  note?: string | null;
}

export interface ManualBody {
  slices: SliceRle;
  note?: string | null;
}

/** `note` chỉ được gửi khi người dùng đã đổi nó (server: có trường = đặt lại, không có = giữ nguyên). */
export function buildPatchBody(
  editor: MaskEditor,
  baseRevision: number,
  note: { current: string; saved: string | null },
): PatchBody {
  const body: PatchBody = { base_revision: baseRevision, slices: editor.diff() };
  const cur = note.current.trim();
  const saved = (note.saved ?? "").trim();
  if (cur !== saved) body.note = cur === "" ? null : cur;
  return body;
}

export function buildManualBody(editor: MaskEditor, note: string): ManualBody {
  const body: ManualBody = { slices: editor.toSlices() };
  const n = note.trim();
  if (n) body.note = n;
  return body;
}

export function hasChanges(body: PatchBody): boolean {
  return Object.keys(body.slices).length > 0 || "note" in body;
}
