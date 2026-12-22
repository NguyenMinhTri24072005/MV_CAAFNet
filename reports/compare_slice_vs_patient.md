# Đối chứng công bằng: chia theo lát vs theo bệnh nhân vs bài báo (Phase 18.4)

Sinh tự động bởi `tools/compare_slice_vs_patient.py` lúc 2026-12-22 09:01 — checkpoint `last`, seed 42, split `test`. Đơn vị %, std `ddof=1`; `—` = chưa có run hoặc bài báo không công bố.

**Giao thức.** Hai cột của dự án dùng **cùng mã đóng băng `v3.3-phase8-freeze`** (`93ea34b`; tệp đóng băng không đổi dòng nào ở `d371089`, `1e59e3f`, `c8fa15e`; 2 run Phase 7 ở `b609fe5` chỉ thiếu phần log bổ sung, số học như nhau), cùng cấu hình `[P]` (StepLR 30/0,1, không augmentation, λ = 1, 100 epoch), cùng cỡ test 1200 patch; **chỉ khác cách chia tập**: theo lát (`make_splits --mode slice`, xáo ngẫu nhiên từng patch như cách bài báo nhiều khả năng đã làm — **đối chứng công bằng với bài báo**) và theo bệnh nhân (`--mode patient`, 0% rò rỉ — **chuẩn y khoa, kết quả chính của dự án**). Run theo lát **chỉ dùng đối chứng học thuật**: không đưa lên ứng dụng, không chấm NSCLC.

**Đọc bảng.** *Độ phồng* = Dice theo lát − Dice theo bệnh nhân trên **hai tập test khác nhau**; mục 4 đo lại trên **đúng các patch test chung** của hai cách chia (ghép cặp, cô lập ảnh hưởng của rò rỉ). Kiểm định chỉ làm ở mức nốt vì các lát cùng nốt tương quan.

## Tóm tắt số liệu

- **LUNA16** (11/11 cấu hình có đủ 2 cách chia): chia theo lát làm Dice phồng trung bình **+4.54** điểm (từ +3.11 đến +5.23); theo bệnh nhân lệch bài báo trung bình -5.04 điểm (0/10 cấu hình cao hơn bài báo); theo lát lệch bài báo trung bình -0.49 điểm (6/10 cấu hình cao hơn bài báo).
- **LIDC-IDRI** (8/8 cấu hình có đủ 2 cách chia): chia theo lát làm Dice phồng trung bình **+6.24** điểm (từ +4.81 đến +7.02); theo bệnh nhân lệch bài báo trung bình -9.78 điểm (0/4 cấu hình cao hơn bài báo); theo lát lệch bài báo trung bình -3.67 điểm (0/4 cấu hình cao hơn bài báo).

![Dice theo bệnh nhân → theo lát, kèm bài báo](figures/slice_vs_patient_dice.png)

## 1. Giao thức và mức rò rỉ

| Dataset | Cách chia | Train / Val / Test (patch) | Nốt trong test | Bệnh nhân trong test | Patch test có nốt nằm trong train | Test chung 2 cách chia |
|---|---|---|---|---|---|---|
| LUNA16 | Theo lát | 6064 / 674 / 1200 | 710 | 461 | 98.5% | 184 patch / 109 nốt |
| LUNA16 | Theo bệnh nhân | 5978 / 755 / 1200 | 168 | 94 | 0.0% |  |
| LIDC-IDRI | Theo lát | 12118 / 1346 / 1200 | 915 | 544 | 96.8% | 101 patch / 73 nốt |
| LIDC-IDRI | Theo bệnh nhân | 11988 / 1466 / 1200 | 231 | 84 | 0.0% |  |

## 2. LUNA16 — Dice (%) theo 3 cột (`last`, n = 1200 patch mỗi cột)

| Cấu hình | Theo lát | Theo bệnh nhân | Bài báo gốc | Δ lát − bài báo | Δ BN − bài báo | Độ phồng (lát − BN) | Commit lát / BN |
|---|---|---|---|---|---|---|---|
| ResUNet++ (SE) | 86.10 ± 12.56 | 81.34 ± 18.86 | 83.89 | +2.21 | -2.55 | +4.76 | `93ea34b` / `b609fe5` |
| Position (PA) | 85.82 ± 13.43 | 81.35 ± 18.97 | 82.79 | +3.03 | -1.44 | +4.48 | `d371089` / `93ea34b` |
| Channel (CA) | 85.97 ± 12.97 | 81.10 ± 19.70 | 84.44 | +1.53 | -3.34 | +4.87 | `d371089` / `93ea34b` |
| PCAM + Dice | 86.13 ± 12.59 | 81.10 ± 19.29 | 85.96 | +0.17 | -4.86 | +5.03 | `d371089` / `93ea34b` |
| PCAM + Sobel | 86.41 ± 12.64 | 81.46 ± 19.00 | 87.46 ± 7.32 | -1.05 | -6.00 | +4.95 | `d371089` / `93ea34b` |
| PCAM + Laplacian | 86.14 ± 12.72 | 80.91 ± 19.68 | 84.14 ± 16.90 | +2.00 | -3.23 | +5.23 | `d371089` / `93ea34b` |
| PCAM + Hausdorff | 84.73 ± 13.63 | 81.43 ± 19.05 | 88.40 ± 7.04 | -3.67 | -6.97 | +3.30 | `d371089` / `93ea34b` |
| CAAF + Dice | 85.93 ± 13.25 | 81.47 ± 18.89 | — | — | — | +4.46 | `d371089` / `93ea34b` |
| CAAF + Sobel | 86.09 ± 13.51 | 81.03 ± 19.53 | 88.97 ± 9.33 | -2.88 | -7.94 | +5.06 | `d371089` / `93ea34b` |
| CAAF + Laplacian | 85.89 ± 13.25 | 81.19 ± 19.00 | 85.37 ± 22.20 | +0.52 | -4.18 | +4.70 | `d371089` / `93ea34b` |
| CAAF + Hausdorff | 84.11 ± 14.98 | 80.99 ± 19.39 | 90.88 ± 6.16 | -6.77 | -9.89 | +3.11 | `93ea34b` / `b609fe5` |

## 3. LIDC-IDRI — Dice (%) theo 3 cột (`last`, n = 1200 patch mỗi cột)

| Cấu hình | Theo lát | Theo bệnh nhân | Bài báo gốc | Δ lát − bài báo | Δ BN − bài báo | Độ phồng (lát − BN) | Commit lát / BN |
|---|---|---|---|---|---|---|---|
| ResUNet++ (SE) | 82.59 ± 16.02 | 76.08 ± 21.22 | — | — | — | +6.51 | `1e59e3f` / `93ea34b` |
| Position (PA) | 82.23 ± 16.22 | 75.60 ± 22.13 | — | — | — | +6.63 | `1e59e3f` / `93ea34b` |
| Channel (CA) | 82.31 ± 16.37 | 75.86 ± 21.88 | — | — | — | +6.45 | `1e59e3f` / `93ea34b` |
| PCAM + Dice | 82.31 ± 16.16 | 75.85 ± 21.45 | 85.37 | -3.06 | -9.52 | +6.46 | `1e59e3f` / `93ea34b` |
| CAAF + Dice | 82.36 ± 15.54 | 76.43 ± 20.91 | — | — | — | +5.93 | `1e59e3f` / `93ea34b` |
| CAAF + Sobel | 82.88 ± 15.61 | 75.86 ± 21.73 | 85.67 ± 16.96 | -2.79 | -9.81 | +7.02 | `c8fa15e` / `93ea34b` |
| CAAF + Laplacian | 82.10 ± 16.54 | 75.97 ± 22.07 | 85.33 ± 17.86 | -3.23 | -9.36 | +6.13 | `c8fa15e` / `93ea34b` |
| CAAF + Hausdorff | 80.30 ± 17.53 | 75.49 ± 22.25 | 85.92 ± 16.70 | -5.62 | -10.43 | +4.81 | `c8fa15e` / `93ea34b` |

## 4. Độ phồng trên đúng các patch test chung (ghép cặp)

Cùng một patch được chấm bởi mô hình train theo bệnh nhân (chưa từng thấy nốt đó) và mô hình train theo lát (đã thấy các lát khác của nốt đó trong train). Δ = lát − bệnh nhân.

### LUNA16

| Cấu hình | Patch / nốt chung | Dice mô hình BN (%) | Dice mô hình lát (%) | Δ theo patch | Δ theo nốt | Wilcoxon p (theo nốt) |
|---|---|---|---|---|---|---|
| ResUNet++ (SE) | 184 / 109 | 82.49 | 87.69 | +5.21 | +4.81 | 4.78e-07 |
| Position (PA) | 184 / 109 | 82.83 | 87.10 | +4.27 | +3.70 | 0.000857 |
| Channel (CA) | 184 / 109 | 82.70 | 87.19 | +4.49 | +3.51 | 0.000929 |
| PCAM + Dice | 184 / 109 | 82.49 | 87.50 | +5.01 | +4.36 | 3.85e-06 |
| PCAM + Sobel | 184 / 109 | 83.03 | 87.65 | +4.62 | +4.19 | 1.56e-05 |
| PCAM + Laplacian | 184 / 109 | 82.97 | 87.08 | +4.11 | +3.70 | 7.66e-07 |
| PCAM + Hausdorff | 184 / 109 | 82.91 | 85.53 | +2.62 | +2.21 | 0.00658 |
| CAAF + Dice | 184 / 109 | 82.30 | 87.27 | +4.97 | +4.12 | 1.27e-06 |
| CAAF + Sobel | 184 / 109 | 82.15 | 87.08 | +4.93 | +4.34 | 1.8e-05 |
| CAAF + Laplacian | 184 / 109 | 82.64 | 87.13 | +4.49 | +3.71 | 1.39e-05 |
| CAAF + Hausdorff | 184 / 109 | 82.69 | 85.58 | +2.90 | +2.38 | 7.65e-05 |

### LIDC-IDRI

| Cấu hình | Patch / nốt chung | Dice mô hình BN (%) | Dice mô hình lát (%) | Δ theo patch | Δ theo nốt | Wilcoxon p (theo nốt) |
|---|---|---|---|---|---|---|
| ResUNet++ (SE) | 101 / 73 | 77.84 | 82.51 | +4.67 | +4.88 | 0.000484 |
| Position (PA) | 101 / 73 | 77.90 | 81.78 | +3.89 | +3.73 | 0.00529 |
| Channel (CA) | 101 / 73 | 79.74 | 82.32 | +2.58 | +2.18 | 0.375 |
| PCAM + Dice | 101 / 73 | 77.37 | 83.06 | +5.69 | +5.23 | 0.00384 |
| CAAF + Dice | 101 / 73 | 77.84 | 81.60 | +3.76 | +4.01 | 0.00287 |
| CAAF + Sobel | 101 / 73 | 78.75 | 82.21 | +3.46 | +3.77 | 0.00524 |
| CAAF + Laplacian | 101 / 73 | 78.40 | 81.77 | +3.37 | +3.07 | 0.104 |
| CAAF + Hausdorff | 101 / 73 | 77.72 | 79.10 | +1.38 | +0.43 | 0.961 |

## 5. Chỉ số phụ

### LUNA16 — chỉ số phụ (Theo lát / Theo bệnh nhân)

| Cấu hình | IoU (%) | Sensitivity (%) | Dice TB theo BN (%) | Dice gộp (%) | Pred/GT | Dice < 50 (patch) | Dự đoán rỗng |
|---|---|---|---|---|---|---|---|
| ResUNet++ (SE) | 77.33 / 71.83 | 87.43 / 84.40 | 86.00 / 81.54 | 90.07 / 84.82 | 0.980 / 0.959 | 28 / 85 | 1 / 4 |
| Position (PA) | 77.08 / 71.87 | 86.90 / 84.17 | 85.68 / 81.65 | 90.02 / 84.73 | 0.981 / 0.959 | 38 / 92 | 1 / 7 |
| Channel (CA) | 77.22 / 71.72 | 87.14 / 84.31 | 85.69 / 81.48 | 90.35 / 84.49 | 0.979 / 0.958 | 36 / 93 | 1 / 9 |
| PCAM + Dice | 77.39 / 71.61 | 87.37 / 84.49 | 86.04 / 81.29 | 90.38 / 84.91 | 0.984 / 0.967 | 32 / 91 | 0 / 11 |
| PCAM + Sobel | 77.84 / 72.04 | 87.56 / 84.08 | 86.33 / 81.51 | 90.63 / 85.27 | 0.979 / 0.962 | 28 / 87 | 1 / 9 |
| PCAM + Laplacian | 77.43 / 71.47 | 87.15 / 83.67 | 86.11 / 81.08 | 90.29 / 85.00 | 0.978 / 0.959 | 29 / 98 | 1 / 9 |
| PCAM + Hausdorff | 75.48 / 72.02 | 83.09 / 81.40 | 84.72 / 81.79 | 88.40 / 85.22 | 0.905 / 0.899 | 37 / 85 | 1 / 7 |
| CAAF + Dice | 77.23 / 72.04 | 87.27 / 84.14 | 85.86 / 82.07 | 90.20 / 85.28 | 0.982 / 0.961 | 35 / 91 | 2 / 5 |
| CAAF + Sobel | 77.50 / 71.57 | 86.63 / 83.60 | 85.96 / 81.24 | 90.36 / 85.21 | 0.963 / 0.947 | 35 / 91 | 3 / 13 |
| CAAF + Laplacian | 77.17 / 71.64 | 86.94 / 83.51 | 85.59 / 81.53 | 90.25 / 84.88 | 0.979 / 0.950 | 36 / 86 | 2 / 3 |
| CAAF + Hausdorff | 74.83 / 71.49 | 82.56 / 80.40 | 84.03 / 81.64 | 88.26 / 84.87 | 0.905 / 0.875 | 46 / 90 | 7 / 10 |

### LIDC-IDRI — chỉ số phụ (Theo lát / Theo bệnh nhân)

| Cấu hình | IoU (%) | Sensitivity (%) | Dice TB theo BN (%) | Dice gộp (%) | Pred/GT | Dice < 50 (patch) | Dự đoán rỗng |
|---|---|---|---|---|---|---|---|
| ResUNet++ (SE) | 72.90 / 65.33 | 84.36 / 77.45 | 82.32 / 77.93 | 88.90 / 79.20 | 0.973 / 0.835 | 59 / 139 | 2 / 11 |
| Position (PA) | 72.43 / 64.93 | 84.37 / 76.89 | 81.82 / 77.29 | 88.59 / 79.01 | 0.965 / 0.817 | 64 / 154 | 1 / 9 |
| Channel (CA) | 72.59 / 65.23 | 84.33 / 77.38 | 81.90 / 77.92 | 88.72 / 78.94 | 0.973 / 0.828 | 68 / 145 | 2 / 5 |
| PCAM + Dice | 72.53 / 65.09 | 84.16 / 76.78 | 81.84 / 78.30 | 88.58 / 78.95 | 0.969 / 0.824 | 68 / 148 | 0 / 11 |
| CAAF + Dice | 72.42 / 65.70 | 84.32 / 77.27 | 81.96 / 78.10 | 88.46 / 79.20 | 0.978 / 0.825 | 56 / 142 | 0 / 4 |
| CAAF + Sobel | 73.22 / 65.21 | 84.91 / 76.71 | 82.59 / 77.80 | 89.17 / 79.44 | 0.978 / 0.815 | 64 / 143 | 0 / 5 |
| CAAF + Laplacian | 72.31 / 65.44 | 84.24 / 77.01 | 81.70 / 78.48 | 88.56 / 79.25 | 0.972 / 0.817 | 66 / 148 | 3 / 12 |
| CAAF + Hausdorff | 69.98 / 64.87 | 79.55 / 74.10 | 80.44 / 78.25 | 86.20 / 78.50 | 0.880 / 0.775 | 82 / 151 | 2 / 11 |

## 6. Thứ hạng cấu hình

Kết luận của bài báo dựa trên thứ tự giữa các cấu hình; bảng này kiểm tra thứ tự đó có giữ nguyên khi đổi cách chia hay không.

### LUNA16

Spearman ρ giữa 2 cách chia = **-0.091** (p = 0.79, n = 11 cấu hình). Biên độ Dice giữa các cấu hình: theo bệnh nhân 0.56 điểm, theo lát 2.30 điểm. Mốc nhiễu: cùng cấu hình `caaf_hausdorff` chia theo bệnh nhân, 3 seed (7, 42, 123) cho Dice 81.39 ± 0.45 (biên độ 0.89 điểm).

| Cấu hình | Hạng theo lát | Hạng theo bệnh nhân | Hạng trong bài báo (trong số có số liệu) |
|---|---|---|---|
| ResUNet++ (SE) | 4 | 5 | 9 |
| Position (PA) | 9 | 4 | 10 |
| Channel (CA) | 6 | 7 | 7 |
| PCAM + Dice | 3 | 8 | 5 |
| PCAM + Sobel | 1 | 2 | 4 |
| PCAM + Laplacian | 2 | 11 | 8 |
| PCAM + Hausdorff | 10 | 3 | 3 |
| CAAF + Dice | 7 | 1 | — |
| CAAF + Sobel | 5 | 9 | 2 |
| CAAF + Laplacian | 8 | 6 | 6 |
| CAAF + Hausdorff | 11 | 10 | 1 |

### LIDC-IDRI

Spearman ρ giữa 2 cách chia = **0.619** (p = 0.102, n = 8 cấu hình). Biên độ Dice giữa các cấu hình: theo bệnh nhân 0.94 điểm, theo lát 2.58 điểm.

| Cấu hình | Hạng theo lát | Hạng theo bệnh nhân | Hạng trong bài báo (trong số có số liệu) |
|---|---|---|---|
| ResUNet++ (SE) | 2 | 2 | — |
| Position (PA) | 6 | 7 | — |
| Channel (CA) | 4 | 5 | — |
| PCAM + Dice | 5 | 6 | 3 |
| CAAF + Dice | 3 | 1 | — |
| CAAF + Sobel | 1 | 4 | 2 |
| CAAF + Laplacian | 7 | 3 | 4 |
| CAAF + Hausdorff | 8 | 8 | 1 |
