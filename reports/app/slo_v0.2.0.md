# Số đo SLO trên máy đích (PLAN 13.6, SPECS §13.6)

- **Máy:** laptop i3-1005G1, 4 luồng, Windows 11, chạy trực tiếp bằng `app/start_lan.bat` (không Docker), đăng nhập bật.
- **Ca:** NSCLC-Radiogenomics `R01-001`, 304 lát 512 × 512, 95,9 MB. Yêu cầu gửi từ chính laptop qua địa chỉ mạng nội bộ, nên gần như không có thời gian truyền mạng.
- **Mô hình:** `caafseg-luna16-a3_gauss_prior@2.0.0`, `caafdet-luna16-scpm_full_aug3d_cos@2.0.0`.
- **Lệnh:** `tools/check_server_case.py --repeat 20`. Số liệu gốc: `slo_v0.2.0.json`, `server_check_option1.json`.

| Việc | Đo được | Mức đặt ra | Kết quả |
|---|---|---|---|
| Phân đoạn, p95 của 20 lượt | 5,09 s | 15 s | Đạt |
| Lưu một lần chỉnh sửa, p95 của 20 lượt | 0,99 s | 2 s | Đạt |
| Tải và đọc CT 304 lát | 11,82 s | 20 s | Đạt |
| Dựng gói kết quả | 7,98 s | 30 s | Đạt |
| Nạp lại gói kết quả | 6,71 s | 30 s | Đạt |
| RAM đỉnh của backend, gồm một lượt quét | 1,6 GB | 3 GB | Đạt |
| Quét gợi ý nốt, 75 cửa sổ | 319 s khi máy rảnh; 344 s khi máy bận việc khác | Hạn chờ 360 s | **Sát hạn chờ** |

- **Lưu chỉnh sửa trước đó không đạt** (p95 2,54 s) vì số đo tính trên cả khối CT. Đã chuyển sang tính trên vùng chứa mặt nạ; 401 trường hợp thử cho số đo trùng khớp với cách cũ.
- **Quét gợi ý nốt là điểm yếu còn lại.** Ca lớn hơn hoặc máy đang bận có thể vượt 360 s và giao diện báo lỗi. Khi đó bấm trực tiếp vào nốt, hoặc dùng Option 2.

**Giới hạn:** một ca, một người dùng, mặt nạ dài nhất 21 lát (SLO đặt cho nốt tới 40 lát). RAM chưa đo với 8 ca mở cùng lúc. Chưa đo trong Docker và trên Colab.
