# Đánh giá ghép nối Detector → CAAF-ResUNet — `baseline_v1.0.0` (SPECS §17.1)

- Detector `caafdet-luna16-scpm_baseline@1.0.0` (sha256 `0a35ff28ffd8…`, stage `production`, hộp phổi v1, `sw_stride = 64`, lô 8, ORT `cuda`).
- Segmentor `caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0` (sha256 `716df9ed7b7b…`, ngưỡng 0.5, ORT `cuda`).
- CT đọc bằng `caafseg.io.read_volume` (đúng đường ứng dụng). Trúng nếu `d ≤ max(r_gt, 3 mm)` (mm thế giới). Tầng 1: giải mã `score ≥ 0.05`, ≤ 100 ứng viên. Tầng 2: gợi ý `score ≥ 0.3696`, ≤ 10.
- KTC 95% bootstrap percentile theo BN (10000 mẫu, seed 2024). x86_64 (Linux), 2 vCPU, ORT EPs: TensorrtExecutionProvider,CUDAExecutionProvider,CPUExecutionProvider.

## Tầng 1 — Detector độc lập

| Tập | Scan | Nốt | CPM [KTC 95%] | S@0.125 | S@0.25 | S@0.5 | S@1 | S@2 | S@4 | S@8 | R@1 | R@3 | R@5 | R@10 | Center err (mm) | Sai số r (mm) | detect s/ca (TB / p95) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| luna16 | 184 | 238 | 87.4 [83.4, 91.0] | 76.5 | 81.1 | 84.9 | 89.5 | 91.6 | 93.7 | 94.5 | 49.2 | 74.8 | 86.1 | 91.6 | 0.62 | 0.30 | 9.17 / 14.46 |
| nsclc | 66 | 66 | 86.4 [80.1, 92.9] | 65.2 | 72.7 | 83.3 | 90.9 | 95.5 | 97.0 | 100.0 | 81.8 | 95.5 | 98.5 | 100.0 | 1.61 | 2.09 | 11.07 / 16.76 |

## Tầng 2 — ghép nối Detector → CAAF-ResUNet (NSCLC)

| Chỉ số | `auto_top1` | `assisted_top3` | `assisted_top5` |
|---|---|---|---|
| BN (trúng / tổng) | 54 / 66 | 63 / 66 | 63 / 66 |
| Miss rate (%) | 18.2 [9.1, 28.8] | 4.5 [0.0, 10.6] | 4.5 [0.0, 10.6] |
| Dice 3D toàn tập (%) | 61.0 [53.2, 68.1] | 69.1 [64.0, 73.5] | 69.1 [64.0, 73.5] |
| Dice 3D nhóm trúng (%) | 74.5 [71.1, 77.7] | 72.3 [69.1, 75.4] | 72.3 [69.1, 75.4] |
| Sai số thể tích tương đối (%) | -25.8 [-32.7, -18.2] | -26.8 [-33.5, -19.6] | -26.8 [-33.5, -19.6] |
| Sai số thể tích tuyệt đối (%) | 32.3 [27.4, 37.4] | 33.8 [29.2, 38.5] | 33.8 [29.2, 38.5] |
| Sai số đường kính 2D (mm) | -2.51 [-3.19, -1.82] | -2.73 [-3.43, -2.06] | -2.73 [-3.43, -2.06] |
| Sai số đường kính 2D tuyệt đối (mm) | 2.94 [2.40, 3.49] | 3.11 [2.54, 3.69] | 3.11 [2.54, 3.69] |
| Thất bại phân đoạn (%) | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| Giây detect + segment / ca | 14.15 [13.21, 15.11] | 14.74 [13.89, 15.63] | 14.74 [13.89, 15.63] |
| Giây detect + segment p95 | 21.77 | 21.77 | 21.77 |
- LUNA16 Tầng 2: bản LUNA16 thô không có mặt nạ SEG 3D cho từng nốt.

## Phân rã 3 nguồn sai số (§17.2, so với `click_eval`)

- `click_eval` (click tâm GT + nhiễu): jitter 0 px = 71.4%, jitter 3 px = 71.3%, jitter 6 px = 71.3% — ghép cặp đúng nhóm BN trúng (click_eval_runs.csv).

| Giao thức | Dice toàn tập | Dice nhóm trúng | Click j=0 nhóm trúng | (1) bỏ sót | (2) lệch tâm tự động | (3) nội tại Segmentor | chênh nhóm | Tổng = 1 − Dice toàn tập |
|---|---|---|---|---|---|---|---|---|
| `auto_top1` | 61.0 | 74.5 | 74.8 | 13.6 | 0.2 | 28.6 | -3.4 | 39.0 |
| `assisted_top3` | 69.1 | 72.3 | 72.6 | 3.3 | 0.3 | 28.6 | -1.2 | 30.9 |
| `assisted_top5` | 69.1 | 72.3 | 72.6 | 3.3 | 0.3 | 28.6 | -1.2 | 30.9 |
- Đơn vị: điểm % Dice 3D. (1) = Dice nhóm trúng − Dice toàn tập; (2) = Dice click tâm thật (j = 0) trên chính nhóm trúng − Dice nhóm trúng; (3) = 100% − Dice click j = 0 (66 BN).

## Tiêu chí thăng hạng khai báo trước (§17.3, khóa cứng)

- **gate1**: ΔCPM > 0 hoặc ci95_low(ΔCPM) > -0.01
- **gate2**: Recall@Top-5(mới) ≥ Recall@Top-5(cũ) và ci95_low(ΔDice3D Assisted Top-5) > -0.01
- **gate3**: parity ONNX đạt, peak_rss_mb ≤ 2252.8, có model card, SHA256SUMS hợp lệ
- Trạng thái: chưa chấm — báo cáo mốc — cổng §17.3 chấm bằng check_promotion_gates(ứng viên, mốc này, ...)

> Công cụ nghiên cứu, không phải thiết bị y tế, không dùng cho chẩn đoán. NSCLC: 1 người vẽ, 1 khối u mục tiêu/BN (nốt phụ thật có thể bị tính FP ở Tầng 1).
