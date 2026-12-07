# Dao động giữa các seed — `caaf_hausdorff`

Sinh tự động bởi `src.report` lúc 2026-12-07 10:29 từ `/content/drive/MyDrive/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/MV_CAAFNet/experiments` — checkpoint `last`, run chuẩn `{config}_s42` (bỏ qua hậu tố `__*`). Đơn vị %, std `ddof=1`; Δ = ta − bài báo; `—` = chưa có run hoặc bài báo không công bố.

## LUNA16 — `caaf_hausdorff` (3 seed)

| Seed | Dice (%) | IoU (%) | Sens. (%) | Miss (%) | Spec. (%) | w1 | Dice bài báo | Δ Dice |
|---|---|---|---|---|---|---|---|---|
| 7 | 81.30 ± 19.19 | 71.85 ± 21.15 | 81.38 ± 20.70 | 18.62 ± 20.70 | 99.76 ± 0.54 | 0.212 | 90.88 | -9.58 |
| 42 | 80.99 ± 19.39 | 71.49 ± 21.49 | 80.40 ± 21.08 | 19.60 ± 21.08 | 99.75 ± 0.58 | 0.081 | 90.88 | -9.89 |
| 123 | 81.88 ± 18.78 | 72.60 ± 21.01 | 82.37 ± 19.96 | 17.63 ± 19.96 | 99.73 ± 0.73 | 0.129 | 90.88 | -9.00 |
| **mean ± std giữa các seed** | 81.39 ± 0.45 | 71.98 ± 0.57 | 81.38 ± 0.98 | 18.62 ± 0.98 | 99.75 ± 0.02 | 0.141 ± 0.066 | 90.88 | -9.49 |

## LIDC-IDRI — `caaf_hausdorff` (1 seed)

| Seed | Dice (%) | IoU (%) | Sens. (%) | Miss (%) | Spec. (%) | w1 | Dice bài báo | Δ Dice |
|---|---|---|---|---|---|---|---|---|
| 42 | 75.49 ± 22.25 | 64.87 ± 24.14 | 74.10 ± 25.41 | 25.90 ± 25.41 | 99.73 ± 0.67 | 0.422 | 85.92 | -10.43 |
| **mean ± std giữa các seed** | 75.49 | 64.87 | 74.10 | 25.90 | 99.73 | 0.422 | 85.92 | -10.43 |
