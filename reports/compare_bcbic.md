# Giao thức cắt dịch tâm BCBIC trên LUNA16 (Phase 18B.5)

Sinh tự động bởi `tools/report_bcbic.py` lúc 2026-12-23 10:59, checkpoint `last`, seed 42, tập `test` 1.200 mẫu. Đơn vị %, `±` là độ lệch chuẩn theo patch, `—` là không có run hoặc bài báo không công bố.

**Các cột.** *Theo bệnh nhân* (Phase 8) là kết quả chính. *Theo lát* là Phase 18. *B-pat* và *B-rand* dùng cùng một bộ 11.820 mẫu BCBIC (1.182 nốt × 1 lát × 10 bản cắt), khác nhau duy nhất ở cách chia: theo bệnh nhân hoặc ngẫu nhiên theo mẫu như [12]. *Bài báo* là bài CAAF (Table 5–7); bốn dòng ResUNet++, PA, CA, PCAM + Dice trùng Table 2 của [12].

## 1. Kết luận theo khung đã khóa trước khi chạy

B-rand đạt và vượt mức bài báo (chênh trung bình +8.03 điểm %), còn B-pat chênh -2.05 điểm % so với bài báo. Cùng dữ liệu, chỉ đổi cách chia tập, Dice theo patch chênh trung bình +9.11 điểm %. Theo khung đã khóa, **khoảng cách với bài báo chủ yếu do giao thức dữ liệu**. Trong 3 cấu hình có đủ hai cách chia và có số của bài báo, số của bài báo nằm gần B-pat hơn ở 2 cấu hình và gần B-rand hơn ở 1 cấu hình. Vì vậy kết quả này cho thấy giao thức dữ liệu đủ sức tạo ra khoảng cách, nhưng **không chứng minh** bài báo đã chia ngẫu nhiên theo mẫu. B-rand cao hơn cả bài báo nên bản tái hiện này không trùng hoàn toàn với giao thức gốc: bài [12] không công bố mã, và các giả định W1–W7 có thể khác lựa chọn của tác giả.

- Chênh so với bài báo: theo bệnh nhân **-5.04** điểm % (từ -9.89 đến -1.44, n = 10 cấu hình); theo lát **-0.49** điểm % (từ -6.77 đến +3.03, n = 10 cấu hình); B-pat **-2.05** điểm % (từ -5.22 đến +0.39, n = 3 cấu hình); B-rand **+8.03** điểm % (từ +0.03 đến +12.56, n = 10 cấu hình).
- Δ_leak = B-rand − B-pat, theo patch: **+9.11** điểm % (từ +5.25 đến +10.83, n = 4 cấu hình).
- B-pat − *Theo bệnh nhân*: **+3.70** điểm % (từ +2.94 đến +4.67, n = 4 cấu hình). Đây **không** phải ảnh hưởng của cách chia: test BCBIC chỉ gồm lát chứa tâm annotation, có thiết diện lớn và dễ hơn.

## 2. Dice (%)

| Cấu hình | Theo bệnh nhân (P8) | Theo lát (P18) | B-pat | B-rand | Bài báo | B-rand − bài báo | Δ_leak (B-rand − B-pat) |
|---|---|---|---|---|---|---|---|
| ResUNet++ (SE) | 81.34 ± 18.86 | 86.10 ± 12.56 | 84.28 ± 19.63 | 95.12 ± 7.23 | 83.89 | +11.23 | +10.83 |
| Position (PA) | 81.35 ± 18.97 | 85.82 ± 13.43 | — | 95.35 ± 5.19 | 82.79 | +12.56 | — |
| Channel (CA) | 81.10 ± 19.70 | 85.97 ± 12.97 | — | 95.06 ± 7.02 | 84.44 | +10.62 | — |
| PCAM + Dice | 81.10 ± 19.29 | 86.13 ± 12.59 | 84.65 ± 19.14 | 95.14 ± 5.57 | 85.96 | +9.18 | +10.49 |
| PCAM + Sobel | 81.46 ± 19.00 | 86.41 ± 12.64 | — | 94.94 ± 6.80 | 87.46 | +7.48 | — |
| PCAM + Laplacian | 80.91 ± 19.68 | 86.14 ± 12.72 | — | 94.93 ± 7.08 | 84.14 | +10.79 | — |
| PCAM + Hausdorff | 81.43 ± 19.05 | 84.73 ± 13.63 | — | 91.10 ± 7.94 | 88.40 | +2.70 | — |
| CAAF + Dice | 81.47 ± 18.89 | 85.93 ± 13.25 | 85.14 ± 17.76 | 95.01 ± 6.01 | — | — | +9.87 |
| CAAF + Sobel | 81.03 ± 19.53 | 86.09 ± 13.51 | — | 95.01 ± 6.21 | 88.97 | +6.04 | — |
| CAAF + Laplacian | 81.19 ± 19.00 | 85.89 ± 13.25 | — | 94.99 ± 5.87 | 85.37 | +9.62 | — |
| CAAF + Hausdorff | 80.99 ± 19.39 | 84.11 ± 14.98 | 85.66 ± 18.16 | 90.91 ± 8.66 | 90.88 | +0.03 | +5.25 |

B-pat chỉ chạy 4 cấu hình của đợt 1 (SPECS §18B.4); 7 cấu hình của đợt 2 chỉ có B-rand nên ô B-pat để `—`.

## 3. Chỉ số phụ

### IoU (%)

| Cấu hình | Theo bệnh nhân (P8) | Theo lát (P18) | B-pat | B-rand |
|---|---|---|---|---|
| ResUNet++ (SE) | 71.83 | 77.33 | 76.18 | 91.32 |
| Position (PA) | 71.87 | 77.08 | — | 91.49 |
| Channel (CA) | 71.72 | 77.22 | — | 91.19 |
| PCAM + Dice | 71.61 | 77.39 | 76.63 | 91.16 |
| PCAM + Sobel | 72.04 | 77.84 | — | 90.94 |
| PCAM + Laplacian | 71.47 | 77.43 | — | 90.98 |
| PCAM + Hausdorff | 72.02 | 75.48 | — | 84.42 |
| CAAF + Dice | 72.04 | 77.23 | 77.03 | 90.97 |
| CAAF + Sobel | 71.57 | 77.50 | — | 91.00 |
| CAAF + Laplacian | 71.64 | 77.17 | — | 90.93 |
| CAAF + Hausdorff | 71.49 | 74.83 | 77.88 | 84.22 |

### Sensitivity (%)

| Cấu hình | Theo bệnh nhân (P8) | Theo lát (P18) | B-pat | B-rand |
|---|---|---|---|---|
| ResUNet++ (SE) | 84.40 | 87.43 | 84.84 | 95.18 |
| Position (PA) | 84.17 | 86.90 | — | 95.10 |
| Channel (CA) | 84.31 | 87.14 | — | 94.94 |
| PCAM + Dice | 84.49 | 87.37 | 85.19 | 94.96 |
| PCAM + Sobel | 84.08 | 87.56 | — | 94.72 |
| PCAM + Laplacian | 83.67 | 87.15 | — | 94.94 |
| PCAM + Hausdorff | 81.40 | 83.09 | — | 88.74 |
| CAAF + Dice | 84.14 | 87.27 | 85.35 | 94.68 |
| CAAF + Sobel | 83.60 | 86.63 | — | 94.79 |
| CAAF + Laplacian | 83.51 | 86.94 | — | 94.84 |
| CAAF + Hausdorff | 80.40 | 82.56 | 84.95 | 88.52 |

### Pred/GT

| Cấu hình | Theo bệnh nhân (P8) | Theo lát (P18) | B-pat | B-rand |
|---|---|---|---|---|
| ResUNet++ (SE) | 0.959 | 0.980 | 0.992 | 0.993 |
| Position (PA) | 0.959 | 0.981 | — | 0.991 |
| Channel (CA) | 0.958 | 0.979 | — | 0.992 |
| PCAM + Dice | 0.967 | 0.984 | 0.986 | 0.991 |
| PCAM + Sobel | 0.962 | 0.979 | — | 0.991 |
| PCAM + Laplacian | 0.959 | 0.978 | — | 0.992 |
| PCAM + Hausdorff | 0.899 | 0.905 | — | 0.916 |
| CAAF + Dice | 0.961 | 0.982 | 0.975 | 0.989 |
| CAAF + Sobel | 0.947 | 0.963 | — | 0.984 |
| CAAF + Laplacian | 0.950 | 0.979 | — | 0.990 |
| CAAF + Hausdorff | 0.875 | 0.905 | 0.956 | 0.915 |

### Số patch có Dice < 50 (trên 1.200)

| Cấu hình | Theo bệnh nhân (P8) | Theo lát (P18) | B-pat | B-rand |
|---|---|---|---|---|
| ResUNet++ (SE) | 85 | 28 | 58 | 8 |
| Position (PA) | 92 | 38 | — | 3 |
| Channel (CA) | 93 | 36 | — | 5 |
| PCAM + Dice | 91 | 32 | 69 | 5 |
| PCAM + Sobel | 87 | 28 | — | 6 |
| PCAM + Laplacian | 98 | 29 | — | 7 |
| PCAM + Hausdorff | 85 | 37 | — | 10 |
| CAAF + Dice | 91 | 35 | 64 | 5 |
| CAAF + Sobel | 91 | 35 | — | 7 |
| CAAF + Laplacian | 86 | 36 | — | 4 |
| CAAF + Hausdorff | 90 | 46 | 58 | 9 |

## 4. Δ_leak theo ba đơn vị thống kê

Cỡ mẫu test (patch / lát gốc / bệnh nhân): B-rand 1200 / 765 / 453; B-pat 1200 / 120 / 70.

| Cấu hình | Đơn vị | B-rand | B-pat | Δ_leak |
|---|---|---|---|---|
| ResUNet++ (SE) | patch | 95.12 ± 7.23 | 84.28 ± 19.63 | +10.83 |
|  | lát gốc | 95.06 ± 7.46 | 84.28 ± 17.66 | +10.78 |
|  | bệnh nhân | 95.29 ± 4.40 | 85.21 ± 14.62 | +10.08 |
| PCAM + Dice | patch | 95.14 ± 5.57 | 84.65 ± 19.14 | +10.49 |
|  | lát gốc | 95.29 ± 5.15 | 84.65 ± 17.42 | +10.64 |
|  | bệnh nhân | 95.31 ± 3.81 | 85.81 ± 12.05 | +9.50 |
| CAAF + Dice | patch | 95.01 ± 6.01 | 85.14 ± 17.76 | +9.87 |
|  | lát gốc | 95.03 ± 6.13 | 85.14 ± 15.26 | +9.89 |
|  | bệnh nhân | 95.15 ± 4.01 | 86.22 ± 11.77 | +8.93 |
| CAAF + Hausdorff | patch | 90.91 ± 8.66 | 85.66 ± 18.16 | +5.25 |
|  | lát gốc | 90.91 ± 8.25 | 85.66 ± 14.84 | +5.25 |
|  | bệnh nhân | 91.13 ± 5.72 | 87.12 ± 9.83 | +4.01 |

### Ghép cặp trên đúng 112 mẫu có mặt trong cả hai tập test

Cùng một ảnh, mô hình B-rand đã gặp các bản cắt khác của lát đó khi train, mô hình B-pat thì chưa.

| Cấu hình | Đơn vị | Mô hình B-rand | Mô hình B-pat | Δ [KTC 95%] | Wilcoxon p | p Holm |
|---|---|---|---|---|---|---|
| ResUNet++ (SE) | lát gốc (n = 71) | 95.22 | 84.18 | +11.04 [+7.10; +15.93] | 5.21e-13 | 2.09e-12 |
|  | bệnh nhân (n = 51) | 95.06 | 85.19 | +9.87 [+6.65; +14.37] | 5.15e-10 | 2.06e-09 |
| PCAM + Dice | lát gốc (n = 71) | 94.88 | 88.31 | +6.58 [+4.92; +8.64] | 5.92e-12 | 1.18e-11 |
|  | bệnh nhân (n = 51) | 94.78 | 88.15 | +6.64 [+4.73; +9.16] | 6.92e-09 | 1.38e-08 |
| CAAF + Dice | lát gốc (n = 71) | 94.87 | 87.01 | +7.85 [+5.20; +11.51] | 2.52e-12 | 7.56e-12 |
|  | bệnh nhân (n = 51) | 94.72 | 87.91 | +6.81 [+4.92; +8.95] | 2.5e-09 | 7.5e-09 |
| CAAF + Hausdorff | lát gốc (n = 71) | 91.88 | 87.43 | +4.46 [+1.94; +8.03] | 5.51e-06 | 5.51e-06 |
|  | bệnh nhân (n = 51) | 91.99 | 88.24 | +3.75 [+1.92; +6.23] | 1.83e-06 | 1.83e-06 |

## 5. CAAF thích nghi và PCAM tĩnh trên B-rand

Cùng loss, cùng tập test. Dấu dương nghĩa là CAAF cao hơn.

| So sánh | Đơn vị | Δ Dice [KTC 95%] | Wilcoxon p | p Holm |
|---|---|---|---|---|
| CAAF + Dice vs PCAM + Dice | lát gốc (n = 765) | -0.26 [-0.61; +0.06] | 0.0833 | 0.25 |
| CAAF + Sobel vs PCAM + Sobel | lát gốc (n = 765) | +0.23 [-0.14; +0.65] | 0.704 | 0.704 |
| CAAF + Laplacian vs PCAM + Laplacian | lát gốc (n = 765) | +0.08 [-0.24; +0.47] | 0.0411 | 0.164 |
| CAAF + Hausdorff vs PCAM + Hausdorff | lát gốc (n = 765) | -0.26 [-0.71; +0.17] | 0.289 | 0.579 |
| CAAF + Dice vs PCAM + Dice | bệnh nhân (n = 453) | -0.16 [-0.48; +0.16] | 0.118 | 0.472 |
| CAAF + Sobel vs PCAM + Sobel | bệnh nhân (n = 453) | +0.19 [-0.13; +0.56] | 0.674 | 0.674 |
| CAAF + Laplacian vs PCAM + Laplacian | bệnh nhân (n = 453) | +0.05 [-0.26; +0.40] | 0.123 | 0.472 |
| CAAF + Hausdorff vs PCAM + Hausdorff | bệnh nhân (n = 453) | -0.10 [-0.48; +0.27] | 0.136 | 0.472 |

## 6. Giả định và giới hạn

Đây là bản tái hiện theo mô tả của [12]; bài không công bố mã nguồn. Bảy giả định dưới đây được khóa trước khi dựng dữ liệu (commit `21fb3ce`) và không chỉnh theo kết quả test:

- **W1.** Mỗi nốt lấy 1 lát chứa tâm annotation (`coordZ`); mặt nạ rỗng ở lát đó thì lấy lát gần nhất có mặt nạ.
- **W2.** Tâm gốc là tâm trong `annotations.csv` đổi sang voxel, không phải trọng tâm mặt nạ.
- **W3.** Độ lệch đều rời rạc trong `[-m, m]`, `m = 31 − r_px − 2`; nhận khi 100% mặt nạ nốt nằm trong khung.
- **W4.** 10 độ lệch khác nhau cho mỗi lát, không ép có bản đúng tâm.
- **W5.** Mặt nạ đồng thuận ≥ 50% và tiền xử lý ảnh giữ nguyên như Phase 5.
- **W6.** Chia tập hai cách trên cùng dữ liệu: ngẫu nhiên theo mẫu (B-rand) và theo bệnh nhân (B-pat); test 1.200 mẫu.
- **W7.** Báo cáo theo patch, lát gốc và bệnh nhân; kiểm định ghép cặp chỉ ở mức lát gốc hoặc bệnh nhân.

- Mỗi cấu hình chỉ có 1 seed, nên chênh lệch vài phần mười điểm % giữa các cấu hình không đủ để xếp hạng mô hình.
- Không mô phỏng bước huấn luyện hai giai đoạn 512×512 → 64×64 của [12], vì bài CAAF không nhắc tới.
- Checkpoint `__bcbic-*` không vào `registry.yaml`, không dùng khởi tạo Phase 20. Hai bundle trong `models_bench/` chỉ để chấm ngoại viện ở PLAN 20.2b.

[12] Lai, K.D.; Le, T.H.; Nguyen, T.T. *ResUNet Model Enhanced with Multiple Attention Mechanisms for Effective Pulmonary Nodule Segmentation in CT Images*. VNU J. Sci. Comput. Sci. Commun. Eng. 41(1), 2025, 1–29.
