"use client";

import { useSyncExternalStore } from "react";

const noop = () => () => undefined;

/** `false` khi render trên máy chủ / trước hydrate, `true` sau đó (không cần setState trong effect). */
export function useHydrated(): boolean {
  return useSyncExternalStore(noop, () => true, () => false);
}
