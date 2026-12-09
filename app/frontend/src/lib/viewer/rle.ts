/**
 * RLE theo lát (khớp `caafseg.edit`, SPECS §12.2): danh sách độ dài các đoạn chạy xen kẽ 0 / 1 **bắt đầu bằng 0**
 * (đoạn đầu có thể dài 0), hàng-ưu-tiên trên lưới `(Y, X)`, tổng = `Y·X`. Ví dụ `[[0,1,1],[0,0,1]]` → `[1, 2, 2, 1]`.
 */

export function rleEncode(mask: Uint8Array): number[] {
  const n = mask.length;
  if (n === 0) return [];
  const runs: number[] = [];
  let cur = 0;
  let len = 0;
  for (let i = 0; i < n; i++) {
    const v = mask[i] ? 1 : 0;
    if (v === cur) {
      len++;
    } else {
      runs.push(len);
      cur = v;
      len = 1;
    }
  }
  runs.push(len);
  return runs;
}

export function rleDecode(counts: readonly number[], size: number): Uint8Array {
  const out = new Uint8Array(size);
  let pos = 0;
  let val = 0;
  for (const c of counts) {
    if (!Number.isInteger(c) || c < 0) throw new Error("RLE phải là danh sách số nguyên không âm");
    if (pos + c > size) throw new Error(`RLE vượt quá kích thước lát (${size})`);
    if (val === 1) out.fill(1, pos, pos + c);
    pos += c;
    val ^= 1;
  }
  if (pos !== size) throw new Error(`RLE có tổng ${pos} ≠ ${size}`);
  return out;
}

/** Lát rỗng ⇔ chỉ có một đoạn 0 (hoặc không có đoạn nào). */
export function rleIsEmpty(counts: readonly number[]): boolean {
  return counts.length <= 1;
}

export function rleEqual(a: readonly number[] | null | undefined, b: readonly number[] | null | undefined): boolean {
  const ea = !a || rleIsEmpty(a);
  const eb = !b || rleIsEmpty(b);
  if (ea || eb) return ea && eb;
  if (a!.length !== b!.length) return false;
  for (let i = 0; i < a!.length; i++) if (a![i] !== b![i]) return false;
  return true;
}
