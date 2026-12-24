import type { NetworkInterfaceInfo } from "node:os";
export function fingerprint(root?: string, url?: string): string;
export function lanAddresses(ifaces?: Record<string, NetworkInterfaceInfo[] | undefined>): { name: string; address: string; ok: boolean }[];
