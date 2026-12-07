# Table 7 — Ablation khối chú ý (Dice loss)

Sinh tự động bởi `src.report` lúc 2026-12-07 10:29 từ `/content/drive/MyDrive/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/MV_CAAFNet/experiments` — checkpoint `last`, run chuẩn `{config}_s42` (bỏ qua hậu tố `__*`). Đơn vị %, std `ddof=1`; Δ = ta − bài báo; `—` = chưa có run hoặc bài báo không công bố. Dòng `caaf_hausdorff` lấy số bài báo từ Table 5; dòng `caaf_dice` (N1, AAC + Dice thuần) bài báo không công bố nên cột bài báo là `—`.

| Dataset | Config | Dice ta (%) | Dice bài báo (%) | Δ (ta − bài báo) |
|---|---|---|---|---|
| LUNA16 | `baseline_resunetpp` | 81.34 ± 18.86 | 83.89 | -2.55 |
| LUNA16 | `pa_resunet` | 81.35 ± 18.97 | 82.79 | -1.44 |
| LUNA16 | `ca_resunet` | 81.10 ± 19.70 | 84.44 | -3.34 |
| LUNA16 | `pcam_dice` | 81.10 ± 19.29 | 85.96 | -4.86 |
| LUNA16 | `caaf_dice` | 81.47 ± 18.89 | — | — |
| LUNA16 | `caaf_hausdorff` | 80.99 ± 19.39 | 90.88 | -9.89 |
| LIDC-IDRI | `baseline_resunetpp` | 76.08 ± 21.22 | — | — |
| LIDC-IDRI | `pa_resunet` | 75.60 ± 22.13 | — | — |
| LIDC-IDRI | `ca_resunet` | 75.86 ± 21.88 | — | — |
| LIDC-IDRI | `pcam_dice` | 75.85 ± 21.45 | 85.37 | -9.52 |
| LIDC-IDRI | `caaf_dice` | 76.43 ± 20.91 | — | — |
| LIDC-IDRI | `caaf_hausdorff` | 75.49 ± 22.25 | 85.92 | -10.43 |
