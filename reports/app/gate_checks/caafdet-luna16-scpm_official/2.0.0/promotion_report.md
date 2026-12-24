# Báo cáo thăng hạng: caafdet-luna16-scpm_official@2.0.0

**Kết luận: KHÔNG ĐẠT — không được lên production.**

- Loại: bộ phát hiện; so với `caafdet-luna16-scpm_full_aug3d_cos@2.0.0`; ghép với `caafseg-luna16-a3_gauss_prior@2.0.0`.
- SHA-256: `87b8fd5a15f245c1c0c21dc865a7161bec9071a203f591b51dbdc7612321d2a1`. Tạo lúc 2026-12-24T07:14:02Z, bootstrap 10000 lần, seed 2024.
- Đây là lượt thứ 1 dùng LNDb để duyệt mô hình. Càng nhiều lượt, LNDb càng kém độc lập (SPECS §14.5).
- *Không kém hơn* = cận dưới KTC 95% của chênh lệch lớn hơn -1,00 điểm %.

## G1 — Không đạt

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| CPM trên LUNA16 test | 87,18 | 90,88 | -3,69 | [-5,89; -0,60] | **Không đạt** |

## G2 — Không đạt

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| CPM trên LNDb, ca có từ hai bác sĩ đọc | 66,99 | 70,12 | -3,13 | [-6,59; -0,23] | **Không đạt** |
| Recall@5 trên LNDb, ca có từ hai bác sĩ đọc | 75,80 | 76,26 | -0,46 | — | **Không đạt** |

## G3 — Không đạt

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| Dice 3D ghép nối, LNDb toàn tập | 46,61 | 50,07 | -3,46 | [-5,81; -1,14] | **Không đạt** |
| Tỷ lệ bỏ sót, LNDb toàn tập | 37,01 | 31,35 | +5,66 | — | **Không đạt** |

## G4 — Không đạt

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| Recall@5 trên NSCLC | 95,45 | 98,48 | -3,03 | — | **Không đạt** |
| Dice 3D ghép nối, NSCLC | 69,25 | 71,00 | -1,75 | [-4,70; +0,44] | **Không đạt** |
| Tỷ lệ bỏ sót, NSCLC | 4,55 | 3,03 | +1,52 | — | **Không đạt** |

## G5 — Đạt

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| Mô hình ONNX khớp bản gốc | — | — | — | — | Đạt |
| Bộ nhớ đỉnh của cặp mô hình | 1774,40 | — (tối đa 2252,80) | — | — | Đạt |
| Lượt quét lâu nhất | 140,75 | — (tối đa 324,00) | — | — | Đạt |

## G6 — Đạt

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| SHA256SUMS khớp mọi tệp | — | — | — | — | Đạt |
| Có model card nêu đúng phiên bản | — | — | — | — | Đạt |

## Nhóm in kèm (không quyết định)

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| Dice 3D ghép nối LNDb, nốt 3/3 bác sĩ đồng thuận | 71,84 | 72,85 | -1,01 | [-3,25; +0,24] | **Không đạt** |
| Dice 3D ghép nối LNDb, ca có từ hai bác sĩ đọc | 50,36 | 53,69 | -3,33 | [-6,55; -0,17] | **Không đạt** |

Mô hình mới tốt hơn có ý nghĩa thống kê (p Holm < 0,05) ở: không phép so nào.

> Công cụ nghiên cứu, không phải thiết bị y tế, không dùng cho chẩn đoán.
