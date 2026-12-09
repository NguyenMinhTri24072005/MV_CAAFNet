# Đánh giá click → mặt nạ 3D trên NSCLC-Radiogenomics (SPECS §11.5)

- Mô hình: `caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0` (sha256 bundle `3e2397c0d987…`), ngưỡng 0.5
- 66 BN đọc từ DICOM gốc; mặt nạ thật từ SEG (1 người vẽ, Stanford). Click = trọng tâm 2D lát GT lớn nhất + nhiễu đều `[-j, j]²`, seed 2024, 3 lần lặp/mức (`j = 0`: 1 lần).
- Lan truyền: `stop_after_empty = 1`, `max_half_extent_mm = 20.0`, `recenter_iters = 1`.
- Gộp theo BN, KTC 95% bootstrap percentile theo BN (10000 mẫu). CPU: Intel64 Family 6 Model 126 Stepping 5, GenuineIntel (Windows).

| Chỉ số | jitter 0 px | jitter 3 px | jitter 6 px |
|---|---|---|---|
| Dice 3D (%) | 71.4 [67.9, 74.7] | 71.3 [67.8, 74.6] | 71.3 [67.8, 74.6] |
| IoU 3D (%) | 57.3 [53.3, 61.3] | 57.2 [53.1, 61.1] | 57.2 [53.1, 61.0] |
| Sai số thể tích tương đối (%) | -25.3 [-32.9, -16.6] | -25.2 [-32.7, -16.6] | -25.2 [-33.0, -15.8] |
| |Sai số thể tích| (%) | 35.7 [30.5, 41.5] | 35.8 [30.6, 41.5] | 35.9 [30.2, 42.5] |
| Sai số đường kính 2D max (mm) | -2.72 [-3.4, -2.0] | -2.78 [-3.4, -2.1] | -2.75 [-3.4, -2.1] |
| |Sai số đường kính 2D| (mm) | 3.18 [2.7, 3.7] | 3.20 [2.7, 3.8] | 3.22 [2.7, 3.8] |
| |Δz_min| (lát) | 1.82 [1.3, 2.3] | 1.89 [1.4, 2.4] | 2.02 [1.5, 2.6] |
| |Δz_max| (lát) | 1.86 [1.3, 2.6] | 1.84 [1.3, 2.5] | 1.85 [1.3, 2.5] |
| Tỷ lệ thất bại (%) | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| Ca có lát dương tính giả (%) | 53.0 [40.9, 65.2] | 52.0 [40.9, 63.1] | 49.5 [38.4, 60.6] |
| Số lát dương tính giả / ca | 2.48 [1.6, 3.5] | 2.52 [1.7, 3.5] | 2.49 [1.6, 3.5] |
| Giây / ca (segment, CPU) | 8.19 [7.3, 9.2] | 8.47 [7.5, 9.7] | 8.60 [7.6, 9.8] |
| Giây / ca p95 | 15.74 | 15.39 | 16.25 |

## So với Phase 10 (patch-level, tâm thật)

- Phase 10 `eval_ext-nsclc_last`: Dice theo BN (trung bình Dice 2D các patch) = 64.28493615260031%; Dice gộp = 76.13995497998799%.
- Chênh lệch giữa Dice 3D ở `jitter 0` và Phase 10 gồm cả khác biệt định nghĩa (Dice 3D trên khối vs trung bình Dice 2D theo patch) lẫn phần do quy trình (lan truyền lát, định tâm lại, thành phần liên thông); chênh lệch giữa các mức jitter là phần do sai lệch click.

> Công cụ nghiên cứu, không phải thiết bị y tế, không dùng cho chẩn đoán. Mô hình triển khai được chọn trên chính NSCLC (§11.6) nên con số ở đây lạc quan do chọn lọc.
