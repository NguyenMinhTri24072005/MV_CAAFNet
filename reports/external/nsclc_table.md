# Kiểm định ngoại viện — NSCLC-Radiogenomics (`ckpt = last`, seed 42)

Sinh bởi `src.external_report` lúc 2026-12-09 00:28. Suy luận thuần (không huấn luyện lại, ngưỡng `eval.threshold` = 0,5 của từng run). 66 bệnh nhân / 1073 patch (`nsclc_selected.csv` SHA-256 `833ab5249f8121ca…`, khớp niêm phong SPECS §10.1). **Đơn vị thống kê là bệnh nhân**: Dice BN = trung bình Dice các patch của BN, rồi trung bình 66 BN; KTC 95% bootstrap theo BN (`n_boot = 10000`, `boot_seed = 2024`). Metric theo patch (mean ± std, %) chỉ để tham khảo. Δ = Dice BN ngoại viện − Dice BN trên test nội bộ của cùng run (`eval_test_<ckpt>`).

## 1. Bảng chính (16 run seed 42 của Table 5–7)

| Huấn luyện | Mô hình | Dice theo BN (KTC 95%) | Dice patch | IoU patch | Sens patch | Dice gộp | Pred/GT | Rỗng (%) | Dice BN test nội bộ | Δ (ngoại − nội) |
|---|---|---|---|---|---|---|---|---|---|---|
| LUNA16 | baseline_resunetpp | 60.42 [56.73, 64.13] | 59.83 ± 29.14 | 48.39 ± 27.93 | 51.44 ± 29.77 | 72.51 | 0.629 | 4.6 | 81.54 | -21.12 |
| LUNA16 | pa_resunet | 60.44 [56.65, 64.25] | 59.87 ± 29.48 | 48.56 ± 28.26 | 51.65 ± 30.20 | 72.96 | 0.636 | 6.2 | 81.65 | -21.20 |
| LUNA16 | ca_resunet | 60.70 [57.01, 64.42] | 59.98 ± 29.39 | 48.66 ± 28.25 | 51.63 ± 30.04 | 72.84 | 0.636 | 4.4 | 81.48 | -20.77 |
| LUNA16 | pcam_dice | 59.83 [56.18, 63.47] | 59.26 ± 30.16 | 48.14 ± 28.64 | 50.77 ± 30.38 | 72.53 | 0.628 | 7.0 | 81.29 | -21.45 |
| LUNA16 | caaf_dice | 60.62 [56.92, 64.35] | 60.08 ± 29.29 | 48.73 ± 28.14 | 51.91 ± 30.01 | 73.08 | 0.639 | 5.6 | 82.07 | -21.45 |
| LUNA16 | caaf_sobel | 60.03 [56.31, 63.70] | 59.53 ± 29.95 | 48.36 ± 28.58 | 51.01 ± 30.11 | 72.90 | 0.631 | 6.6 | 81.24 | -21.21 |
| LUNA16 | caaf_laplacian | 60.00 [56.27, 63.69] | 59.23 ± 29.92 | 48.03 ± 28.53 | 51.16 ± 30.47 | 72.75 | 0.635 | 5.9 | 81.53 | -21.53 |
| LUNA16 | caaf_hausdorff | 58.90 [54.91, 62.85] | 58.07 ± 29.86 | 46.78 ± 28.40 | 48.96 ± 29.72 | 71.33 | 0.597 | 6.6 | 81.64 | -22.74 |
| LIDC-IDRI | baseline_resunetpp | 61.65 [57.96, 65.34] | 60.76 ± 28.11 | 49.06 ± 27.35 | 51.66 ± 28.95 | 72.86 | 0.618 | 4.1 | 77.93 | -16.28 |
| LIDC-IDRI | pa_resunet | 61.28 [57.40, 65.09] | 60.40 ± 29.36 | 49.10 ± 28.22 | 51.39 ± 29.80 | 73.23 | 0.618 | 3.8 | 77.29 | -16.01 |
| LIDC-IDRI | ca_resunet | 61.11 [57.38, 64.85] | 60.41 ± 29.04 | 49.01 ± 28.05 | 51.52 ± 29.73 | 73.05 | 0.622 | 4.8 | 77.92 | -16.81 |
| LIDC-IDRI | pcam_dice | 62.45 [58.74, 66.12] | 61.46 ± 28.66 | 49.99 ± 27.69 | 52.79 ± 29.47 | 73.73 | 0.637 | 4.1 | 78.30 | -15.85 |
| LIDC-IDRI | caaf_dice | 60.81 [57.17, 64.45] | 60.27 ± 29.11 | 48.89 ± 28.14 | 51.65 ± 29.77 | 73.08 | 0.628 | 4.8 | 78.10 | -17.30 |
| LIDC-IDRI | caaf_sobel | 60.60 [56.92, 64.28] | 59.84 ± 29.28 | 48.48 ± 28.21 | 50.83 ± 29.68 | 72.66 | 0.618 | 4.9 | 77.80 | -17.19 |
| LIDC-IDRI | caaf_laplacian | 61.45 [57.81, 65.15] | 60.55 ± 28.92 | 49.15 ± 28.09 | 51.49 ± 29.71 | 72.95 | 0.617 | 3.9 | 78.48 | -17.03 |
| LIDC-IDRI | caaf_hausdorff | 59.63 [55.71, 63.50] | 58.66 ± 29.60 | 47.30 ± 28.19 | 49.29 ± 29.49 | 71.63 | 0.594 | 5.0 | 78.25 | -18.62 |

## 2. Kiểm định ghép cặp theo bệnh nhân

Wilcoxon signed-rank là kiểm định chính, paired t-test để đối chiếu; Δ = A − B (điểm %, > 0 là A tốt hơn). Holm hiệu chỉnh **trong từng nhóm**.

### 2.1 Giả thuyết chính H1 (khai báo trước, Holm trên 2 kiểm định)

| So sánh (A vs B) | Δ TB A − B (điểm %) | KTC 95% Δ | Wilcoxon p | p Holm | t-test p | p Holm (t) | n BN (A>B / A<B / =) |
|---|---|---|---|---|---|---|---|
| LUNA16: caaf_hausdorff vs baseline_resunetpp | -1.53 | [-2.51, -0.49] | 0.00145 | 0.00145 | 0.00457 | 0.00457 | 66 (20/46/0) |
| LIDC-IDRI: caaf_hausdorff vs baseline_resunetpp | -2.02 | [-3.06, -0.97] | 7.78e-05 | 0.000156 | 0.000403 | 0.000806 | 66 (18/48/0) |

### 2.2 So sánh phụ (Holm trong nhóm)

| So sánh (A vs B) | Δ TB A − B (điểm %) | KTC 95% Δ | Wilcoxon p | p Holm | t-test p | p Holm (t) | n BN (A>B / A<B / =) |
|---|---|---|---|---|---|---|---|
| LUNA16: caaf_dice vs pcam_dice (AAC) | +0.78 | [0.08, 1.48] | 0.0459 | 0.275 | 0.0354 | 0.213 | 66 (40/26/0) |
| LUNA16: caaf_hausdorff vs caaf_dice (Hausdorff) | -1.72 | [-2.74, -0.67] | 0.000162 | 0.00178 | 0.00198 | 0.0198 | 66 (16/50/0) |
| LIDC-IDRI: caaf_dice vs pcam_dice (AAC) | -1.64 | [-2.57, -0.72] | 0.00109 | 0.0109 | 0.000896 | 0.00986 | 66 (20/46/0) |
| LIDC-IDRI: caaf_hausdorff vs caaf_dice (Hausdorff) | -1.17 | [-2.13, -0.19] | 0.0089 | 0.0801 | 0.0206 | 0.165 | 66 (23/43/0) |
| baseline_resunetpp: huấn luyện LIDC-IDRI vs LUNA16 | +1.23 | [0.21, 2.26] | 0.0376 | 0.263 | 0.0242 | 0.169 | 66 (39/27/0) |
| pa_resunet: huấn luyện LIDC-IDRI vs LUNA16 | +0.84 | [-0.18, 1.89] | 0.118 | 0.592 | 0.125 | 0.624 | 66 (39/27/0) |
| ca_resunet: huấn luyện LIDC-IDRI vs LUNA16 | +0.41 | [-0.60, 1.42] | 0.616 | 1 | 0.434 | 0.869 | 66 (31/35/0) |
| pcam_dice: huấn luyện LIDC-IDRI vs LUNA16 | +2.61 | [1.46, 3.71] | 1.46e-05 | 0.000175 | 2.9e-05 | 0.000348 | 66 (49/17/0) |
| caaf_dice: huấn luyện LIDC-IDRI vs LUNA16 | +0.19 | [-0.73, 1.08] | 0.55 | 1 | 0.686 | 0.869 | 66 (39/27/0) |
| caaf_sobel: huấn luyện LIDC-IDRI vs LUNA16 | +0.58 | [-0.35, 1.50] | 0.321 | 1 | 0.234 | 0.702 | 66 (35/31/0) |
| caaf_laplacian: huấn luyện LIDC-IDRI vs LUNA16 | +1.45 | [0.34, 2.59] | 0.0256 | 0.205 | 0.0151 | 0.136 | 66 (43/23/0) |
| caaf_hausdorff: huấn luyện LIDC-IDRI vs LUNA16 | +0.74 | [-0.26, 1.68] | 0.257 | 1 | 0.144 | 0.624 | 66 (36/30/0) |

### 2.3 Khám phá — chỉ LUNA16 (Holm riêng nhóm; không thay kết luận chính)

| So sánh (A vs B) | Δ TB A − B (điểm %) | KTC 95% Δ | Wilcoxon p | p Holm | t-test p | p Holm (t) | n BN (A>B / A<B / =) |
|---|---|---|---|---|---|---|---|
| LUNA16: imp-karimi-aug-cos vs caaf_hausdorff | +5.39 | [4.26, 6.57] | 4.23e-11 | 1.69e-10 | 1.76e-13 | 7.05e-13 | 66 (60/6/0) |
| LUNA16: imp-karimi-aug-cos vs baseline_resunetpp | +3.86 | [2.74, 5.11] | 3.22e-08 | 9.67e-08 | 3.63e-08 | 1.09e-07 | 66 (53/13/0) |
| LUNA16: s3-lam-0.2 vs caaf_hausdorff | +1.68 | [0.76, 2.62] | 0.000378 | 0.000756 | 0.000784 | 0.00157 | 66 (48/18/0) |
| LUNA16: s3-karimi-sq vs caaf_hausdorff | +1.78 | [0.80, 2.77] | 0.000825 | 0.000825 | 0.000926 | 0.00157 | 66 (48/18/0) |

## 3. Phân tích khám phá

| Huấn luyện | Mô hình | Dice theo BN (KTC 95%) | Dice patch | IoU patch | Sens patch | Dice gộp | Pred/GT | Rỗng (%) | Dice BN test nội bộ | Δ (ngoại − nội) |
|---|---|---|---|---|---|---|---|---|---|---|
| LUNA16 | caaf_hausdorff_s42__imp-karimi-aug-cos | 64.28 [60.80, 67.73] | 64.24 ± 28.38 | 53.02 ± 27.80 | 55.83 ± 29.08 | 76.14 | 0.673 | 3.3 | 84.23 | -19.94 |
| LUNA16 | caaf_hausdorff_s42__s3-lam-0.2 | 60.58 [56.91, 64.21] | 60.24 ± 29.50 | 48.95 ± 28.23 | 51.61 ± 29.98 | 73.36 | 0.632 | 6.1 | 81.65 | -21.07 |
| LUNA16 | caaf_hausdorff_s42__s3-karimi-sq | 60.68 [56.90, 64.36] | 60.01 ± 29.27 | 48.64 ± 28.12 | 51.48 ± 29.80 | 73.06 | 0.633 | 4.9 | 81.44 | -20.76 |

**Biến thiên seed** (`luna16/caaf_hausdorff`, Dice BN, không kiểm định): s7 58.76, s42 58.90, s123 58.67 → mean ± std 58.77 ± 0.11.

## 4. Sơ đồ chọn ca (STARD/CONSORT)

| Bước | Số bệnh nhân còn lại |
|---|---|
| Collection `nsclc_radiogenomics` (IDC) | 211 |
| C0–C1: có SEG khối u người vẽ trên CT, 1 segment, không rỗng | 144 |
| C2: độ dày & khoảng cách lát ≤ 2,5 mm, thể tích đều lát | 139 |
| C3: ≥ 3 lát dương tính | 139 |
| C4: đường kính 2D ≤ 30 mm | 83 |
| C5: lọt khung 64×64 quanh trọng tâm 3D, lề ≥ 5 px | 66 |

## 5. Hạn chế (bắt buộc)

- Ground truth chỉ do **1 người vẽ bán tự động** (ePAD / 3D Slicer), trong khi nhãn LIDC-IDRI/LUNA16 là đồng thuận ≥ 50% của tới 4 bác sĩ → khác định nghĩa biên; không so sánh Dice ngoại viện với giới hạn liên người đọc của LIDC (X2).
- Chỉ **1 nơi** (Stanford, nhóm `R01`, đa số máy GE) → chưa đại diện cho đa trung tâm.
- Khối u NSCLC (10–29 mm) lớn hơn phân bố huấn luyện (trung vị LUNA16 8,8 mm) → lệch miền kích thước (X3).
- Đã loại khối u > 30 mm hoặc không lọt khung 64×64 quanh trọng tâm 3D (C4, C5) → kết quả **không** đại diện cho mọi khối u NSCLC; patch luôn cắt quanh trọng tâm mặt nạ thật (như nội bộ) nên không đo được lỗi định vị.
- Thông tin thuốc cản quang thiếu ở 34/66 ca (ô trống = **không rõ**, không suy ra "không tiêm") (X5).
- Ngưỡng 0,5, `ckpt = last` và 16 run seed 42 cố định trước khi chạy; `best`, seed 7/123, `imp-karimi-aug-cos` và `S3` chỉ là phân tích phụ/khám phá, không thay kết luận chính (X6).

## 6. Tệp kèm theo

- Phân tầng mô tả: `nsclc_strata.md`
- Kiểm định: `stats/*.json` (`summary.json` gộp)
- Hình: `dotplot_patient_dice_nsclc_last_s42.png`
- Hình: `dice_vs_diameter_nsclc_last_s42.png`
- Hình: `diffmap_luna16_caaf_hausdorff_s42_nsclc_last.png`
