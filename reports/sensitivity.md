# Thử nghiệm độ nhạy (Phase 8b)

Sinh tự động bởi `src.report` lúc 2026-12-07 10:29 từ `/content/drive/MyDrive/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/MV_CAAFNet/experiments` — checkpoint `last`, run chuẩn `{config}_s42` . Đơn vị %, std `ddof=1`; Δ = ta − bài báo; `—` = chưa có run hoặc bài báo không công bố.

## Run thử nghiệm độ nhạy (hậu tố `__*`, S1/S3/S4/S5)

| Dataset | Run | Run chuẩn | Hậu tố | Dice ta (%) | Dice run chuẩn | Δ so với run chuẩn | Dice bài báo | Δ (ta − bài báo) |
|---|---|---|---|---|---|---|---|---|
| LUNA16 | `baseline_resunetpp_s42__s1-slice` | `baseline_resunetpp_s42` | `s1-slice` | 86.10 ± 12.56 | 81.34 | +4.76 | 83.89 | +2.21 |
| LUNA16 | `caaf_hausdorff_s42__imp-karimi-aug-cos` | `caaf_hausdorff_s42` | `imp-karimi-aug-cos` | 83.80 ± 16.26 | 80.99 | +2.81 | 90.88 | -7.08 |
| LUNA16 | `caaf_hausdorff_s42__s1-slice` | `caaf_hausdorff_s42` | `s1-slice` | 84.11 ± 14.98 | 80.99 | +3.11 | 90.88 | -6.77 |
| LUNA16 | `caaf_hausdorff_s42__s3-karimi-sq` | `caaf_hausdorff_s42` | `s3-karimi-sq` | 81.31 ± 18.81 | 80.99 | +0.32 | 90.88 | -9.57 |
| LUNA16 | `caaf_hausdorff_s42__s3-lam-0.2` | `caaf_hausdorff_s42` | `s3-lam-0.2` | 81.83 ± 18.50 | 80.99 | +0.83 | 90.88 | -9.05 |

## S2 — checkpoint `best` vs `last`

| Dataset | Run | Dice last | Dice best | Δ (best − last) | Dice bài báo | Δ last − bài báo | Δ best − bài báo |
|---|---|---|---|---|---|---|---|
| LIDC-IDRI | `baseline_resunetpp_s42` | 76.08 | 77.37 | +1.30 | — | — | — |
| LIDC-IDRI | `ca_resunet_s42` | 75.86 | 77.12 | +1.26 | — | — | — |
| LIDC-IDRI | `caaf_dice_s42` | 76.43 | 77.62 | +1.19 | — | — | — |
| LIDC-IDRI | `caaf_hausdorff_s42` | 75.49 | 76.16 | +0.67 | 85.92 | -10.43 | -9.76 |
| LIDC-IDRI | `caaf_laplacian_s42` | 75.97 | 77.82 | +1.85 | 85.33 | -9.36 | -7.51 |
| LIDC-IDRI | `caaf_sobel_s42` | 75.86 | 77.23 | +1.37 | 85.67 | -9.81 | -8.44 |
| LIDC-IDRI | `pa_resunet_s42` | 75.60 | 77.36 | +1.77 | — | — | — |
| LIDC-IDRI | `pcam_dice_s42` | 75.85 | 77.29 | +1.44 | 85.37 | -9.52 | -8.08 |
| LUNA16 | `baseline_resunetpp_s42` | 81.34 | 81.28 | -0.07 | 83.89 | -2.55 | -2.61 |
| LUNA16 | `baseline_resunetpp_s42__s1-slice` | 86.10 | 86.31 | +0.21 | 83.89 | +2.21 | +2.42 |
| LUNA16 | `ca_resunet_s42` | 81.10 | 82.00 | +0.89 | 84.44 | -3.34 | -2.44 |
| LUNA16 | `caaf_dice_s42` | 81.47 | 81.63 | +0.16 | — | — | — |
| LUNA16 | `caaf_hausdorff_s123` | 81.88 | 82.03 | +0.15 | 90.88 | -9.00 | -8.85 |
| LUNA16 | `caaf_hausdorff_s42` | 80.99 | 81.40 | +0.40 | 90.88 | -9.89 | -9.48 |
| LUNA16 | `caaf_hausdorff_s42__imp-karimi-aug-cos` | 83.80 | 83.62 | -0.19 | 90.88 | -7.08 | -7.26 |
| LUNA16 | `caaf_hausdorff_s42__s1-slice` | 84.11 | 84.11 | +0.00 | 90.88 | -6.77 | -6.77 |
| LUNA16 | `caaf_hausdorff_s42__s3-karimi-sq` | 81.31 | 81.64 | +0.33 | 90.88 | -9.57 | -9.24 |
| LUNA16 | `caaf_hausdorff_s42__s3-lam-0.2` | 81.83 | 82.12 | +0.29 | 90.88 | -9.05 | -8.76 |
| LUNA16 | `caaf_hausdorff_s7` | 81.30 | 81.60 | +0.30 | 90.88 | -9.58 | -9.28 |
| LUNA16 | `caaf_laplacian_s42` | 81.19 | 81.43 | +0.24 | 85.37 | -4.18 | -3.94 |
| LUNA16 | `caaf_sobel_s42` | 81.03 | 81.78 | +0.74 | 88.97 | -7.94 | -7.19 |
| LUNA16 | `pa_resunet_s42` | 81.35 | 82.05 | +0.71 | 82.79 | -1.44 | -0.74 |
| LUNA16 | `pcam_dice_s42` | 81.10 | 82.01 | +0.90 | 85.96 | -4.86 | -3.95 |
| LUNA16 | `pcam_hausdorff_s42` | 81.43 | 81.81 | +0.38 | 88.40 | -6.97 | -6.59 |
| LUNA16 | `pcam_laplacian_s42` | 80.91 | 82.10 | +1.19 | 84.14 | -3.23 | -2.04 |
| LUNA16 | `pcam_sobel_s42` | 81.46 | 82.37 | +0.91 | 87.46 | -6.00 | -5.09 |
