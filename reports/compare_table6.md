# Table 6 — PCAM tĩnh vs CAAF (paired t-test hai phía)

Sinh tự động bởi `src.report` lúc 2026-12-07 10:29 từ `/content/drive/MyDrive/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/MV_CAAFNet/experiments` — checkpoint `last`, run chuẩn `{config}_s42` (bỏ qua hậu tố `__*`). Đơn vị %, std `ddof=1`; Δ = ta − bài báo; `—` = chưa có run hoặc bài báo không công bố. t-test: `d_i = Dice_CAAF − Dice_PCAM` trên cùng tập test (t > 0 ⇔ CAAF tốt hơn).

| Dataset | Cặp (A vs B) | Dice PCAM ta | Dice PCAM bài báo | Δ Dice PCAM | Dice CAAF ta | CAAF − PCAM ta | t ta | t bài báo | Δ t | p ta | p bài báo |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LUNA16 | `caaf_sobel` vs `pcam_sobel` | 81.46 ± 19.00 | 87.46 ± 7.32 | -6.00 | 81.03 | -0.42 | -1.87 | 5.98 | -7.85 | 0.0611 | 2.74e-09 |
| LUNA16 | `caaf_laplacian` vs `pcam_laplacian` | 80.91 ± 19.68 | 84.14 ± 16.90 | -3.23 | 81.19 | +0.28 | 1.15 | 2.38 | -1.23 | 0.249 | 0.017 |
| LUNA16 | `caaf_hausdorff` vs `pcam_hausdorff` | 81.43 ± 19.05 | 88.40 ± 7.04 | -6.97 | 80.99 | -0.43 | -1.73 | 15.91 | -17.64 | 0.084 | 6.18e-52 |
| LIDC-IDRI | `caaf_sobel` vs `pcam_sobel` | — | — | — | 75.86 | — | — | — | — | — | — |
| LIDC-IDRI | `caaf_laplacian` vs `pcam_laplacian` | — | — | — | 75.97 | — | — | — | — | — | — |
| LIDC-IDRI | `caaf_hausdorff` vs `pcam_hausdorff` | — | — | — | 75.49 | — | — | — | — | — | — |
