/** Bộ nhớ đệm LRU nhỏ (ảnh lát PNG, mảng HU). */
export class LruCache<K, V> {
  private map = new Map<K, V>();
  constructor(
    private readonly capacity: number,
    private readonly onEvict?: (v: V) => void,
  ) {}

  get(k: K): V | undefined {
    const v = this.map.get(k);
    if (v === undefined) return undefined;
    this.map.delete(k);
    this.map.set(k, v);
    return v;
  }

  set(k: K, v: V): void {
    if (this.map.has(k)) this.map.delete(k);
    this.map.set(k, v);
    while (this.map.size > this.capacity) {
      const oldest = this.map.keys().next().value as K;
      const ev = this.map.get(oldest) as V;
      this.map.delete(oldest);
      this.onEvict?.(ev);
    }
  }

  has(k: K): boolean {
    return this.map.has(k);
  }

  clear(): void {
    if (this.onEvict) for (const v of this.map.values()) this.onEvict(v);
    this.map.clear();
  }
}
