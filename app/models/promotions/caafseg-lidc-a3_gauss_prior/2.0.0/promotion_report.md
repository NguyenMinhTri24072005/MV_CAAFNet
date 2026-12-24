# Báo cáo thăng hạng: caafseg-lidc-a3_gauss_prior@2.0.0

**Kết luận: KHÔNG ĐẠT — không được lên production.**

- Loại: bộ phân đoạn; so với `caafseg-luna16-a3_gauss_prior@2.0.0`; ghép với `caafdet-luna16-scpm_full_aug3d_cos@2.0.0`.
- SHA-256: `940e1317c3531fa55b25a6fe1d03b28bcaf90ef11ae9676dc92b5396461ca9db`. Tạo lúc 2026-12-24T07:13:52Z, bootstrap 10000 lần, seed 2024.
- Đây là lượt thứ 1 dùng LNDb để duyệt mô hình. Càng nhiều lượt, LNDb càng kém độc lập (SPECS §14.5).
- *Không kém hơn* = cận dưới KTC 95% của chênh lệch lớn hơn -1,00 điểm %.

## G1 — Không đạt

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| Dice 3D trên LUNA16 test | 80,96 | 81,62 | -0,65 | [-1,91; +0,72] | **Không đạt** |
| Dice 3D trên LIDC-IDRI test | 75,26 | 76,21 | -0,94 | [-2,35; +0,47] | **Không đạt** |

## G2 — Đạt

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| LNDb Tầng 2, bấm lệch 0 px | 66,56 | 65,85 | +0,71 | [-0,49; +2,03] | Đạt |
| LNDb Tầng 2, bấm lệch 6 px | 66,80 | 65,69 | +1,11 | [-0,07; +2,43] | Đạt |

## G3 — Không đạt

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| Dice 3D ghép nối, LNDb toàn tập | 49,30 | 50,07 | -0,77 | [-1,19; -0,37] | **Không đạt** |

## G4 — Đạt

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| Dice 3D ghép nối, NSCLC | 71,25 | 71,00 | +0,25 | [-0,43; +1,02] | Đạt |
| Tỷ lệ phân đoạn thất bại, NSCLC | 0,00 | 0,00 | +0,00 | — | Đạt |

## G5 — Đạt

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| Mô hình ONNX khớp bản gốc | — | — | — | — | Đạt |
| Thời gian phân đoạn p95 | 4,51 | — (tối đa 15,00) | — | — | Đạt |

## G6 — Đạt

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| SHA256SUMS khớp mọi tệp | — | — | — | — | Đạt |
| Có model card nêu đúng phiên bản | — | — | — | — | Đạt |

## Nhóm in kèm (không quyết định)

| Phép kiểm | Mới | Đang dùng | Chênh lệch | KTC 95% | Kết quả |
|---|---|---|---|---|---|
| Dice 3D ghép nối LNDb, nốt 3/3 bác sĩ đồng thuận | 71,19 | 72,85 | -1,66 | [-3,16; -0,56] | **Không đạt** |
| Dice 3D ghép nối LNDb, ca có từ hai bác sĩ đọc | 52,92 | 53,69 | -0,77 | [-1,35; -0,24] | **Không đạt** |

Mô hình mới tốt hơn có ý nghĩa thống kê (p Holm < 0,05) ở: không phép so nào.

> Công cụ nghiên cứu, không phải thiết bị y tế, không dùng cho chẩn đoán.
