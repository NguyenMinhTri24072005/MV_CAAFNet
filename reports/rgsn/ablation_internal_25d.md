# Kết quả nội bộ RGSN-CAAFNet-2.5D (Phase 20.2)

Sinh tự động bởi `tools/report_rgsn_internal.py` lúc 2026-12-23 10:41, checkpoint `best`, chia theo bệnh nhân.

**Hai thước đo, không so trực tiếp giữa mục 1 và mục 2.** Mục 1 là Dice 3D của cả mặt nạ sau khi lan truyền từ một cú click, trung bình theo bệnh nhân. Mục 2 trở đi là Dice trên lưới ảnh gốc theo nốt, chỉ gộp các lát có nốt và chưa qua lan truyền. So sánh đầu cuối giữa `v1.0.0` và RGSN nằm ở đánh giá ngoại viện (PLAN 20.2b).

**Hai chế độ.** *Có r̂*: mô hình nhận tâm và bán kính có nhiễu mô phỏng theo sai số của Detector. *Chỉ click*: chỉ nhận tâm. A1 không dùng bán kính nên chỉ có chế độ click.

## 1. Mốc A0 và A0+stop (δ = 0.5), Dice 3D (%)

A0 là mô hình đang dùng (`caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0`). δ khóa trên LUNA16 val.

| Tập | Cấu hình | Nốt / bệnh nhân | Dice 3D [KTC 95%] | Δ so với A0 | Wilcoxon p |
|---|---|---|---|---|---|
| LUNA16 val | A0 | 111 / 50 | 73.91 [69.49; 77.78] | — | — |
|  | A0+stop (click) | 111 / 50 | 79.73 [76.99; 82.25] | +5.82 | 8.52e-06 |
|  | A0+stop (bán kính) | 111 / 50 | 79.43 [76.95; 81.85] | +5.52 | 3.8e-05 |
| LUNA16 test | A0 | 165 / 93 | 78.28 [75.71; 80.61] | — | — |
|  | A0+stop (click) | 165 / 93 | 81.82 [79.62; 83.78] | +3.53 | 1.38e-05 |
|  | A0+stop (bán kính) | 165 / 93 | 82.05 [80.05; 83.86] | +3.77 | 1.36e-06 |
| LIDC test | A0 | 230 / 83 | 72.30 [68.65; 75.71] | — | — |
|  | A0+stop (click) | 230 / 83 | 76.31 [73.26; 79.16] | +4.01 | 0.000282 |
|  | A0+stop (bán kính) | 230 / 83 | 76.23 [73.33; 78.88] | +3.93 | 0.000128 |
| LIDC test, bệnh nhân chưa gặp khi train | A0 | 112 / 36 | 66.80 [60.96; 72.18] | — | — |
|  | A0+stop (click) | 112 / 36 | 70.53 [65.40; 75.30] | +3.74 | 0.0274 |
|  | A0+stop (bán kính) | 112 / 36 | 71.14 [66.30; 75.61] | +4.34 | 0.00261 |

## 2. Bậc thang A1..A5 trên LUNA16, Dice theo nốt (%)

Seed 42. Val 111 nốt / 50 bệnh nhân; test 165 nốt / 93 bệnh nhân.

| Mã | Khác biệt | val, có r̂ | val, chỉ click | test, có r̂ | test, chỉ click |
|---|---|---|---|---|---|
| **A1** | 3 lát 2.5D + Fast-CAAF, khung cố định 64×64 px | — | 85.51 | — | 86.62 |
| **A2** | A1 + chuẩn hóa tỷ lệ theo bán kính | 86.20 | 85.11 | 87.33 | 86.28 |
| **A3** | A2 + kênh tiên nghiệm Gauss | 86.39 | 85.15 | 88.00 | 86.61 |
| **A3-SE** | A3, thay khối chú ý giữa bằng SE | 86.43 | 85.08 | 87.99 | 86.64 |
| **A4** | A3 + cổng không gian | 86.29 | 84.56 | 87.75 | 86.01 |
| **A5** | A3 + nhãn mềm theo số bác sĩ | 86.45 | 84.81 | 87.80 | 86.01 |

## 3. A3 với 3 seed trên LUNA16, Dice theo nốt (%)

| Seed | val, có r̂ | val, chỉ click | test, có r̂ | test, chỉ click |
|---|---|---|---|---|
| 42 | 86.39 | 85.15 | 88.00 | 86.61 |
| 7 | 86.61 | 84.98 | 87.86 | 85.86 |
| 123 | 86.59 | 84.86 | 87.88 | 85.88 |
| **mean ± std** | **86.53 ± 0.12** | **85.00 ± 0.15** | **87.92 ± 0.08** | **86.12 ± 0.43** |

A2..A5 chênh nhau tối đa 0.25 điểm % trên val (có r̂), so với độ lệch chuẩn 0.12 giữa 3 seed của A3. Với 1 seed cho mỗi cấu hình khác, chưa đủ cơ sở để xếp hạng A2..A5.

## 4. A3 trên LIDC-IDRI, Dice theo nốt (%)

| Chế độ | Nốt / bệnh nhân | Dice theo nốt | Dice theo bệnh nhân | Dice toàn cục | Pred/GT |
|---|---|---|---|---|---|
| val, có r̂ | 258 / 79 | 84.20 | 84.38 | 86.96 | 0.948 |
| val, chỉ click | 258 / 79 | 81.35 | 81.49 | 84.95 | 0.960 |
| test, có r̂ | 230 / 83 | 84.47 | 85.45 | 85.80 | 0.975 |
| test, chỉ click | 230 / 83 | 82.33 | 83.64 | 82.88 | 0.973 |

## 5. Phân rã theo đường kính trên test, Dice theo nốt (%)

Trong ngoặc là số nốt.

| Mô hình | Chế độ | < 6 mm | 6 – < 10 mm | 10 – < 20 mm | ≥ 20 mm |
|---|---|---|---|---|---|
| LUNA16 A1 | chỉ click | 85.28 (68) | 87.22 (62) | 87.66 (32) | 93.48 (3) |
| LUNA16 A2 | có r̂ | 85.72 (68) | 88.21 (62) | 88.42 (32) | 94.01 (3) |
| LUNA16 A2 | chỉ click | 84.83 (68) | 86.90 (62) | 87.38 (32) | 94.66 (3) |
| LUNA16 A3 | có r̂ | 86.64 (68) | 88.44 (62) | 89.52 (32) | 93.90 (3) |
| LUNA16 A3 | chỉ click | 84.93 (68) | 87.58 (62) | 87.57 (32) | 94.46 (3) |
| LUNA16 A3-SE | có r̂ | 86.48 (68) | 88.52 (62) | 89.64 (32) | 93.56 (3) |
| LUNA16 A3-SE | chỉ click | 85.32 (68) | 87.42 (62) | 87.23 (32) | 94.14 (3) |
| LUNA16 A4 | có r̂ | 86.28 (68) | 88.33 (62) | 89.29 (32) | 92.75 (3) |
| LUNA16 A4 | chỉ click | 84.12 (68) | 87.18 (62) | 87.04 (32) | 93.82 (3) |
| LUNA16 A5 | có r̂ | 86.22 (68) | 88.16 (62) | 89.88 (32) | 94.02 (3) |
| LUNA16 A5 | chỉ click | 83.91 (68) | 87.28 (62) | 87.22 (32) | 94.31 (3) |
| LIDC A3 | có r̂ | 82.53 (115) | 85.50 (76) | 87.49 (32) | 91.28 (7) |
| LIDC A3 | chỉ click | 80.84 (115) | 82.37 (76) | 85.81 (32) | 90.49 (7) |

## 6. Kiểm định ghép cặp A2 vs A1, A3 vs A2, A3 vs A1

Wilcoxon signed-rank hai phía; Holm trong từng nhóm 3 phép so. Hàng *có r̂* so A2/A3 dùng bán kính với A1 dùng click, nên gồm cả lợi ích của thông tin bán kính. Hàng *chỉ click* so ở cùng đầu vào.

| Tập | Chế độ | So sánh | Đơn vị | Δ Dice [KTC 95%] | p | p Holm |
|---|---|---|---|---|---|---|
| val | có r̂ | A2 vs A1 | nốt (n = 111) | +0.69 [-0.03; +1.53] | 0.321 | 0.321 |
| val | có r̂ | A3 vs A2 | nốt (n = 111) | +0.19 [-0.33; +0.69] | 0.141 | 0.283 |
| val | có r̂ | A3 vs A1 | nốt (n = 111) | +0.87 [+0.29; +1.50] | 0.0127 | 0.0381 |
| val | có r̂ | A2 vs A1 | bệnh nhân (n = 50) | +0.54 [-0.10; +1.21] | 0.0756 | 0.151 |
| val | có r̂ | A3 vs A2 | bệnh nhân (n = 50) | +0.34 [-0.16; +0.92] | 0.702 | 0.702 |
| val | có r̂ | A3 vs A1 | bệnh nhân (n = 50) | +0.88 [+0.27; +1.54] | 0.00859 | 0.0258 |
| val | chỉ click | A2 vs A1 | nốt (n = 111) | -0.40 [-1.22; +0.29] | 0.513 | 0.737 |
| val | chỉ click | A3 vs A2 | nốt (n = 111) | +0.04 [-0.42; +0.59] | 0.369 | 0.737 |
| val | chỉ click | A3 vs A1 | nốt (n = 111) | -0.36 [-1.01; +0.23] | 0.179 | 0.537 |
| val | chỉ click | A2 vs A1 | bệnh nhân (n = 50) | -0.03 [-0.69; +0.66] | 0.595 | 1 |
| val | chỉ click | A3 vs A2 | bệnh nhân (n = 50) | -0.15 [-0.60; +0.31] | 0.49 | 1 |
| val | chỉ click | A3 vs A1 | bệnh nhân (n = 50) | -0.18 [-0.73; +0.41] | 0.484 | 1 |
| test | có r̂ | A2 vs A1 | nốt (n = 165) | +0.71 [+0.14; +1.36] | 0.228 | 0.228 |
| test | có r̂ | A3 vs A2 | nốt (n = 165) | +0.67 [+0.24; +1.17] | 0.0106 | 0.0213 |
| test | có r̂ | A3 vs A1 | nốt (n = 165) | +1.39 [+0.78; +2.07] | 3.72e-05 | 0.000112 |
| test | có r̂ | A2 vs A1 | bệnh nhân (n = 93) | +0.70 [+0.11; +1.36] | 0.432 | 0.432 |
| test | có r̂ | A3 vs A2 | bệnh nhân (n = 93) | +0.77 [+0.22; +1.48] | 0.00192 | 0.00385 |
| test | có r̂ | A3 vs A1 | bệnh nhân (n = 93) | +1.47 [+0.76; +2.32] | 0.000191 | 0.000574 |
| test | chỉ click | A2 vs A1 | nốt (n = 165) | -0.34 [-0.95; +0.25] | 0.122 | 0.366 |
| test | chỉ click | A3 vs A2 | nốt (n = 165) | +0.33 [-0.03; +0.72] | 0.177 | 0.366 |
| test | chỉ click | A3 vs A1 | nốt (n = 165) | -0.00 [-0.56; +0.56] | 0.498 | 0.498 |
| test | chỉ click | A2 vs A1 | bệnh nhân (n = 93) | -0.56 [-1.27; +0.04] | 0.0871 | 0.261 |
| test | chỉ click | A3 vs A2 | bệnh nhân (n = 93) | +0.43 [+0.05; +0.83] | 0.0938 | 0.261 |
| test | chỉ click | A3 vs A1 | bệnh nhân (n = 93) | -0.14 [-0.85; +0.45] | 0.692 | 0.692 |

**Trên test, mức bệnh nhân:** A3 vs A2 (có r̂) +0.77 điểm %, p Holm = 0.00385; A3 vs A1 (có r̂) +1.47 điểm %, p Holm = 0.000574.
