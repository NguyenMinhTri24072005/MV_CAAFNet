/** Cửa sổ HU (khớp `caafseg.export.WINDOWS`): preset phổi / trung thất hoặc tùy chỉnh (wl, ww). */

export type WindowPreset = "lung" | "mediastinum" | "custom";

export interface WindowSetting {
  preset: WindowPreset;
  wl: number;
  ww: number;
}

export const PRESETS: Record<Exclude<WindowPreset, "custom">, { wl: number; ww: number }> = {
  lung: { wl: -600, ww: 1500 },
  mediastinum: { wl: 40, ww: 400 },
};

export function presetWindow(preset: Exclude<WindowPreset, "custom">): WindowSetting {
  return { preset, ...PRESETS[preset] };
}

/** Chuỗi query cho `GET .../slices/{z}`; custom cần `ww > 0`. */
export function windowQuery(w: WindowSetting): string {
  if (w.preset !== "custom") return `window=${w.preset}`;
  const ww = Math.max(1, Math.round(w.ww));
  return `window=custom&wl=${Math.round(w.wl)}&ww=${ww}`;
}
