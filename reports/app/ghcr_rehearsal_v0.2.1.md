# Biên bản diễn tập trên image GHCR 0.2.1 (PLAN 14.3 và 13.7)

- **Máy:** laptop i3-1005G1, 4 luồng, Windows 11, Docker Desktop. Đây là máy đích của chặng B (SPECS §13.4).
- **Image:** kéo từ GHCR, không build tại chỗ. Backend `sha256:b0ab54b7…d5f`, frontend `sha256:23d13676…565`, trùng với `digest-*.txt` ở trang phát hành; cả hai dựng từ commit `e23050c`.
- **Cách chạy:** `compose.prod.yaml` trong cụm Docker riêng `caafseg-ghcr`, xóa sau khi xong.
- **Ca chụp:** ảnh tổng hợp có một khối cầu. Chỉ dùng để xem kết quả ghi tên mô hình nào, **không** đo độ chính xác hay tốc độ.

## 1. Nạp mô hình khác và khôi phục (PLAN 14.3)

Lệnh: `tools/rehearse_ghcr.py --app-tag 0.2.1`. Số liệu gốc: `ghcr_rehearsal_v0.2.1.json`, chạy lúc 2026-12-24T08:19:15Z. **Kết quả: đạt 6/6 mục.**

| Bước | Bộ phân đoạn | Bộ phát hiện | Kết quả phân đoạn ghi | Thời gian nạp lại cả hai (s) |
|---|---|---|---|---|
| ban đầu | `caafseg-luna16-a3_gauss_prior@2.0.0` | `caafdet-luna16-scpm_full_aug3d_cos@2.0.0` | `caafseg-luna16-a3_gauss_prior@2.0.0` | — |
| sau git pull, chưa nạp lại | `caafseg-luna16-a3_gauss_prior@2.0.0` | `caafdet-luna16-scpm_full_aug3d_cos@2.0.0` | `caafseg-luna16-a3_gauss_prior@2.0.0` | — |
| nạp mô hình khác | `caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0` | `caafdet-luna16-scpm_baseline@1.0.0` | `caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0` | 2,6 |
| khôi phục | `caafseg-luna16-a3_gauss_prior@2.0.0` | `caafdet-luna16-scpm_full_aug3d_cos@2.0.0` | `caafseg-luna16-a3_gauss_prior@2.0.0` | 5,4 |

| Mục kiểm | Kết quả |
|---|---|
| Chưa nạp lại thì vẫn dùng mô hình cũ | Đạt |
| Nạp lại đổi cả hai mô hình | Đạt |
| Khôi phục về đúng cặp ban đầu | Đạt |
| Kết quả phân đoạn ghi đúng mô hình ở mọi bước | Đạt |
| Container không bị tạo lại hay khởi động lại | Đạt |
| Ứng dụng báo đúng phiên bản | Đạt |

Registry đổi bằng `git pull` trong một bản sao git tạm mà container đang gắn, rồi gọi `reload-registry` và `reload-detect-registry`.

## 2. Nâng cấp ứng dụng và quay lại phiên bản trước (PLAN 13.7)

Đăng nhập bật. Tạo quản trị viên một lần ở bản 0.2.0, sau đó chỉ đổi `APP_TAG` rồi chạy `up -d --wait`. Số liệu gốc: `ghcr_upgrade_v0.2.1.json`.

| Bước | Image đang chạy | Thời gian đến khi sẵn sàng (s) | Tài khoản cũ đăng nhập được |
|---|---|---|---|
| Cài 0.2.0 | 0.2.0 | 13,7 | Có |
| Nâng cấp 0.2.1 | 0.2.1 | 13,8 | Có |
| Quay lại 0.2.0 | 0.2.0 | 13,8 | Có |

## Giới hạn

- Image đã kéo về trước, nên thời gian ở mục 2 chưa gồm lúc tải (khoảng 310 MB).
- Cả ba bước ở mục 2 dùng `compose.prod.yaml` của bản 0.2.1. Chưa thử nâng cấp từ bộ tệp cài đặt cũ của bản 0.2.0, bộ này gắn registry theo cách khác (RUNBOOK §5.2).
- Lượt này không kiểm các ca đang mở. Theo RUNBOOK, đổi phiên bản làm mất các ca đó, nên cần tải gói kết quả về trước.
- Chưa thử trên một máy khác với laptop phát triển, và chưa thử với bộ phát hiện chạy quét thật trong image 0.2.1.
