# Báo cáo thăng hạng: caafseg-luna16-baseline_resunetpp@1.0.0

**Kết luận: ĐẠT cả sáu cổng.**

- Loại: bộ phân đoạn; so với `caafseg-luna16-a3_gauss_prior@2.0.0`; ghép với `caafdet-luna16-scpm_full_aug3d_cos@2.0.0`.
- SHA-256: `ee1604818591102dc090d8e27c847e45bd30ace5fa179f314ae531a41aff16e2`. Tạo lúc 2026-12-24, HỒ SƠ GIẢ ĐỂ DIỄN TẬP, SỐ TỰ ĐẶT, KHÔNG PHẢI KẾT QUẢ ĐO, bootstrap 10000 lần, seed 2024.
- Đây là lượt thứ 1 dùng LNDb để duyệt mô hình. Càng nhiều lượt, LNDb càng kém độc lập (SPECS §14.5).
- *Không kém hơn* = cận dưới KTC 95% của chênh lệch lớn hơn -1,00 điểm %.

## G1 — Đạt

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| Dice 3D trên LUNA16 test | 50,00 | 50,00 | +0,00 | [-0,50; +0,50] | Đạt |
| Dice 3D trên LIDC-IDRI test | 50,00 | 50,00 | +0,00 | [-0,50; +0,50] | Đạt |

## G2 — Đạt

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| LNDb Tầng 2, bấm lệch 0 px | 50,00 | 50,00 | +0,00 | [-0,50; +0,50] | Đạt |
| LNDb Tầng 2, bấm lệch 6 px | 50,00 | 50,00 | +0,00 | [-0,50; +0,50] | Đạt |

## G3 — Đạt

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| Dice 3D ghép nối, LNDb toàn tập | 50,00 | 50,00 | +0,00 | [-0,50; +0,50] | Đạt |

## G4 — Đạt

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| Dice 3D ghép nối, NSCLC | 50,00 | 50,00 | +0,00 | [-0,50; +0,50] | Đạt |
| Tỷ lệ phân đoạn thất bại, NSCLC | 50,00 | 50,00 | +0,00 | — | Đạt |

## G5 — Đạt

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| Mô hình ONNX khớp bản gốc | — | — | — | — | Đạt |
| Thời gian phân đoạn p95 | 1,00 | — (tối đa 15,00) | — | — | Đạt |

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
