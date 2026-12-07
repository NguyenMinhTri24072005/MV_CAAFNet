# Table 5 — CAAF-ResUNet với 3 boundary loss

Sinh tự động bởi `src.report` lúc 2026-12-07 10:29 từ `/content/drive/MyDrive/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/MV_CAAFNet/experiments` — checkpoint `last`, run chuẩn `{config}_s42` (bỏ qua hậu tố `__*`). Đơn vị %, std `ddof=1`; Δ = ta − bài báo; `—` = chưa có run hoặc bài báo không công bố.

| Dataset | Config | Chỉ số | Ta (mean ± std) | Bài báo | Δ (ta − bài báo) |
|---|---|---|---|---|---|
| LUNA16 | `caaf_sobel` | Dice (%) | 81.03 ± 19.53 | 88.97 ± 9.33 | -7.94 |
| LUNA16 | `caaf_sobel` | IoU (%) | 71.57 ± 21.48 | 81.22 ± 13.07 | -9.65 |
| LUNA16 | `caaf_sobel` | Sensitivity (%) | 83.60 ± 20.84 | 89.63 ± 11.96 | -6.03 |
| LUNA16 | `caaf_sobel` | Miss rate (%) | 16.40 ± 20.84 | 10.37 ± 11.96 | +6.03 |
| LUNA16 | `caaf_sobel` | Specificity (%) | 99.64 ± 0.83 | 99.46 ± 0.98 | +0.18 |
| LUNA16 | `caaf_sobel` | w1 (PA) | 0.273 | 0.27 | +0.003 |
| LUNA16 | `caaf_sobel` | w2 (CA) | 0.727 | 0.73 | -0.003 |
| LUNA16 | `caaf_laplacian` | Dice (%) | 81.19 ± 19.00 | 85.37 ± 22.20 | -4.18 |
| LUNA16 | `caaf_laplacian` | IoU (%) | 71.64 ± 21.05 | 78.99 ± 23.56 | -7.35 |
| LUNA16 | `caaf_laplacian` | Sensitivity (%) | 83.51 ± 20.49 | 87.30 ± 22.13 | -3.79 |
| LUNA16 | `caaf_laplacian` | Miss rate (%) | 16.49 ± 20.49 | 12.70 ± 22.13 | +3.79 |
| LUNA16 | `caaf_laplacian` | Specificity (%) | 99.62 ± 1.06 | 99.44 ± 0.90 | +0.18 |
| LUNA16 | `caaf_laplacian` | w1 (PA) | 0.411 | 0.36 | +0.051 |
| LUNA16 | `caaf_laplacian` | w2 (CA) | 0.589 | 0.64 | -0.051 |
| LUNA16 | `caaf_hausdorff` | Dice (%) | 80.99 ± 19.39 | 90.88 ± 6.16 | -9.89 |
| LUNA16 | `caaf_hausdorff` | IoU (%) | 71.49 ± 21.49 | 83.83 ± 9.88 | -12.34 |
| LUNA16 | `caaf_hausdorff` | Sensitivity (%) | 80.40 ± 21.08 | 91.08 ± 10.20 | -10.68 |
| LUNA16 | `caaf_hausdorff` | Miss rate (%) | 19.60 ± 21.08 | 8.92 ± 10.20 | +10.68 |
| LUNA16 | `caaf_hausdorff` | Specificity (%) | 99.75 ± 0.58 | 99.49 ± 1.06 | +0.26 |
| LUNA16 | `caaf_hausdorff` | w1 (PA) | 0.081 | 0.26 | -0.179 |
| LUNA16 | `caaf_hausdorff` | w2 (CA) | 0.919 | 0.74 | +0.179 |
| LIDC-IDRI | `caaf_sobel` | Dice (%) | 75.86 ± 21.73 | 85.67 ± 16.96 | -9.81 |
| LIDC-IDRI | `caaf_sobel` | IoU (%) | 65.21 ± 23.83 | 77.93 ± 20.58 | -12.72 |
| LIDC-IDRI | `caaf_sobel` | Sensitivity (%) | 76.71 ± 25.13 | 91.33 ± 17.63 | -14.62 |
| LIDC-IDRI | `caaf_sobel` | Miss rate (%) | 23.29 ± 25.13 | 8.67 ± 17.63 | +14.62 |
| LIDC-IDRI | `caaf_sobel` | Specificity (%) | 99.68 ± 0.60 | 99.38 ± 0.99 | +0.30 |
| LIDC-IDRI | `caaf_sobel` | w1 (PA) | 0.459 | 0.24 | +0.219 |
| LIDC-IDRI | `caaf_sobel` | w2 (CA) | 0.541 | 0.76 | -0.219 |
| LIDC-IDRI | `caaf_laplacian` | Dice (%) | 75.97 ± 22.07 | 85.33 ± 17.86 | -9.36 |
| LIDC-IDRI | `caaf_laplacian` | IoU (%) | 65.44 ± 23.95 | 77.62 ± 21.07 | -12.18 |
| LIDC-IDRI | `caaf_laplacian` | Sensitivity (%) | 77.01 ± 25.32 | 90.31 ± 18.41 | -13.30 |
| LIDC-IDRI | `caaf_laplacian` | Miss rate (%) | 22.99 ± 25.32 | 9.69 ± 18.41 | +13.30 |
| LIDC-IDRI | `caaf_laplacian` | Specificity (%) | 99.67 ± 0.72 | 99.31 ± 1.23 | +0.36 |
| LIDC-IDRI | `caaf_laplacian` | w1 (PA) | 0.234 | 0.31 | -0.076 |
| LIDC-IDRI | `caaf_laplacian` | w2 (CA) | 0.766 | 0.69 | +0.076 |
| LIDC-IDRI | `caaf_hausdorff` | Dice (%) | 75.49 ± 22.25 | 85.92 ± 16.70 | -10.43 |
| LIDC-IDRI | `caaf_hausdorff` | IoU (%) | 64.87 ± 24.14 | 78.24 ± 20.37 | -13.37 |
| LIDC-IDRI | `caaf_hausdorff` | Sensitivity (%) | 74.10 ± 25.41 | 92.38 ± 16.88 | -18.28 |
| LIDC-IDRI | `caaf_hausdorff` | Miss rate (%) | 25.90 ± 25.41 | 7.62 ± 16.88 | +18.28 |
| LIDC-IDRI | `caaf_hausdorff` | Specificity (%) | 99.73 ± 0.67 | 99.28 ± 1.18 | +0.45 |
| LIDC-IDRI | `caaf_hausdorff` | w1 (PA) | 0.422 | 0.22 | +0.202 |
| LIDC-IDRI | `caaf_hausdorff` | w2 (CA) | 0.578 | 0.78 | -0.202 |
