# Báo cáo thăng hạng: caafdet-luna16-scpm_se_coord_refocal@2.0.0

**Kết luận: ĐẠT cả sáu cổng.**

- Loại: bộ phát hiện; so với `caafdet-luna16-scpm_full_aug3d_cos@2.0.0`; ghép với `caafseg-luna16-a3_gauss_prior@2.0.0`.
- SHA-256: `a0eb154d2e2b0aed2f58c333e858c5a874178ab221c344c4017d3c6a23806bbe`. Tạo lúc 2026-12-24, HỒ SƠ GIẢ ĐỂ DIỄN TẬP, SỐ TỰ ĐẶT, KHÔNG PHẢI KẾT QUẢ ĐO, bootstrap 10000 lần, seed 2024.
- Đây là lượt thứ 1 dùng LNDb để duyệt mô hình. Càng nhiều lượt, LNDb càng kém độc lập (SPECS §14.5).
- *Không kém hơn* = cận dưới KTC 95% của chênh lệch lớn hơn -1,00 điểm %.

## G1 — Đạt

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| CPM trên LUNA16 test | 50,00 | 50,00 | +0,00 | [-0,50; +0,50] | Đạt |

## G2 — Đạt

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| CPM trên LNDb, ca có từ hai bác sĩ đọc | 50,00 | 50,00 | +0,00 | [-0,50; +0,50] | Đạt |
| Recall@5 trên LNDb, ca có từ hai bác sĩ đọc | 50,00 | 50,00 | +0,00 | — | Đạt |

## G3 — Đạt

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| Dice 3D ghép nối, LNDb toàn tập | 50,00 | 50,00 | +0,00 | [-0,50; +0,50] | Đạt |
| Tỷ lệ bỏ sót, LNDb toàn tập | 50,00 | 50,00 | +0,00 | — | Đạt |

## G4 — Đạt

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| Recall@5 trên NSCLC | 50,00 | 50,00 | +0,00 | — | Đạt |
| Dice 3D ghép nối, NSCLC | 50,00 | 50,00 | +0,00 | [-0,50; +0,50] | Đạt |
| Tỷ lệ bỏ sót, NSCLC | 50,00 | 50,00 | +0,00 | — | Đạt |

## G5 — Đạt

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| Mô hình ONNX khớp bản gốc | — | — | — | — | Đạt |
| Bộ nhớ đỉnh của cặp mô hình | 1,00 | — (tối đa 2252,80) | — | — | Đạt |
| Lượt quét lâu nhất | 1,00 | — (tối đa 324,00) | — | — | Đạt |

## G6 — Đạt

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| SHA256SUMS khớp mọi tệp | — | — | — | — | Đạt |
| Có model card nêu đúng phiên bản | — | — | — | — | Đạt |

## Nhóm in kèm (không quyết định)

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| HỒ SƠ GIẢ ĐỂ DIỄN TẬP, SỐ TỰ ĐẶT, KHÔNG PHẢI KẾT QUẢ ĐO | — | — | — | — | Đạt |

Mô hình mới tốt hơn có ý nghĩa thống kê (p Holm < 0,05) ở: không phép so nào.

> Công cụ nghiên cứu, không phải thiết bị y tế, không dùng cho chẩn đoán.
