# Benchmark độ trễ & RAM CPU — Phase 11.4 (ONNX Runtime CPU)

- **Thời điểm đo:** `2026-12-09T10:19:20Z`
- **Phần cứng tham chiếu:** `Intel64 Family 6 Model 126 Stepping 5, GenuineIntel (4 logical CPUs)` | OS: `Windows 11` | `ORT_NUM_THREADS = 4`
- **Phương pháp:** mỗi cặp `(bundle, batch_size)` chạy trong một tiến trình con sạch (`warmup = 2`, `repeats = 5`, lấy trung vị `ms/patch` và `PeakWorkingSetSize` MiB).
- **SLO tham chiếu (SPECS §13.6):** `segment` nốt ≤ 40 lát `≤ 15 s`, RAM backend `≤ 3072 MiB` (3 GB).
- **`MAX_BATCH` đã chốt:** **`1`**

## 1. Bảng ms/patch và RAM đỉnh theo cỡ lô

| Bundle (`@1.0.0`) | Dice BN NSCLC (%) | bs=1 (ms / MiB) | bs=4 (ms / MiB) | bs=8 (ms / MiB) | bs=16 (ms / MiB) |
|---|---:|---:|---:|---:|---:|
| `caafseg-lidc-baseline_resunetpp` | 61.65 | 28.78 / 112 | 30.18 / 161 | 30.64 / 211 | 33.25 / 348 |
| `caafseg-lidc-caaf_laplacian` | 61.45 | 104.34 / 367 | 92.54 / 1185 | 109.51 / 2281 | 97.38 / 4446 |
| `caafseg-lidc-pcam_dice` | 62.45 | 112.14 / 368 | 110.79 / 1184 | 117.47 / 2281 | 121.97 / 4445 |
| `caafseg-luna16-baseline_resunetpp` | 60.42 | 33.17 / 110 | 32.03 / 162 | 40.14 / 212 | 35.14 / 347 |
| `caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos` | 64.28 | 146.39 / 367 | 328.11 / 1185 | 165.96 / 2282 | 146.89 / 4445 |

## 2. Ước lượng thời gian mỗi ca & Đối chiếu SLO tại `MAX_BATCH = 1`

*(Quy trình `segment` với `recenter_iters=1`, `stop_after_empty=1`: pass 1 lan truyền 2 phía theo khối `MAX_BATCH` + pass 2 định tâm lại `N` lát.)*

| Bundle (`@1.0.0`) | `ms/patch` (bs=1) | RAM đỉnh (MiB) | Ca 20 lát (s) | Ca 40 lát (s) | Đạt SLO ≤ 15 s? |
|---|---:|---:|---:|---:|---|
| `caafseg-lidc-baseline_resunetpp` | 28.78 | 112 | 1.21–1.24 | 2.36–2.39 | ✅ Đạt |
| `caafseg-lidc-caaf_laplacian` | 104.34 | 367 | 4.38–4.49 | 8.56–8.66 | ✅ Đạt |
| `caafseg-lidc-pcam_dice` | 112.14 | 368 | 4.71–4.82 | 9.20–9.31 | ✅ Đạt |
| `caafseg-luna16-baseline_resunetpp` | 33.17 | 110 | 1.39–1.43 | 2.72–2.75 | ✅ Đạt |
| `caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos` | 146.39 | 367 | 6.15–6.29 | 12.00–12.15 | ✅ Đạt |
