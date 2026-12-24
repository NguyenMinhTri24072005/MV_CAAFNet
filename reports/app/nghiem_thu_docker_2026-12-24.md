# Biên bản chạy thử bằng Docker ngày 24/12/2026 (PLAN 13.6, 21.1–21.3)

- **Máy:** laptop i3-1005G1, 4 luồng, Windows 11, Docker Desktop, đăng nhập bật, cổng `8080`.
- **Mã nguồn:** nhánh `feat/colab-chi-chay-mo-hinh`, image build tại chỗ từ `app/deploy/compose.yaml`.
- **Mô hình:** `caafdet-luna16-scpm_full_aug3d_cos@2.0.0`, `caafseg-luna16-a3_gauss_prior@2.0.0`.
- **Người thử:** chủ dự án, trên trình duyệt. Kết luận: dùng tốt.
- **Nguồn số liệu:** nhật ký container và nhật ký truy cập của backend. Giờ ghi theo UTC.

Chủ dự án chọn **chạy bằng Docker** làm cách chính, nên cổng truy cập là `8080`. Phần chữ của PLAN 21.1 ghi cổng `3000` và `start_lan.bat` là cách phụ (RUNBOOK mục 3).

## 1. Cách 2: laptop + GPU Colab (SPECS §21.6)

| Việc | Giờ |
|---|---|
| Tải ca xong | 11:46:48 |
| Có kết quả quét | 11:47:41 |
| Có mặt nạ phân đoạn | 11:48:01 |

- Từ lúc tải ca xong tới khi có kết quả quét là **53 giây**, gồm gửi ảnh qua đường hầm, thời gian người dùng bấm nút và quét.
- Nhật ký container của lượt này mất khi đổi về Cách 1, nên dòng `ran_on` không còn. Lượt này chạy trên GPU Colab là **suy ra** từ thời gian: laptop tự quét mất hơn 6 phút.
- **Chưa có số đo thời gian quét riêng trên GPU**, nên chưa kết luận được tiêu chí `< 10 giây/ca`.

## 2. Cách 1: chỉ dùng laptop, trong Docker

| Việc | Lượt 1 | Lượt 2 |
|---|---|---|
| Số cửa sổ quét | 100 | 80 |
| Quét gợi ý nốt | 377 s | 404 s |
| Số vị trí gợi ý | 3 | 9 |
| Phân đoạn | 4,3 s | 6,8 s; 1,7 s; 1,5 s |

- Phân đoạn: 4 lượt đều dưới mức 15 s. Bốn lượt là quá ít để tính p95; p95 lấy ở `slo_v0.2.0.md` (20 lượt, chạy trực tiếp).
- Quét trong Docker chậm hơn chạy trực tiếp (319 s, ca 75 cửa sổ; khác ca nên chỉ so tương đối). Cả hai lượt vượt 360 s, nên cần `DETECT_TIMEOUT=900s` trong `.env` như RUNBOOK mục 1.1.
- Đã làm trọn vòng: mở ca, quét, phân đoạn, xuất gói, xóa ca, mở lại gói (gói có 5 mặt nạ, mở lại đủ 5).
- RAM backend lúc rảnh, sau các lượt trên: 502 MiB. Đây không phải RAM đỉnh.

## 3. Đổi giữa hai cách, tài khoản và nhật ký

- Đổi từ Cách 2 sang Cách 1 lúc 12:42: tài khoản và nhật ký giữ nguyên, đăng nhập lại và mở ca được.
- Nhật ký ghi đủ đăng nhập, đăng nhập sai (`401`), tạo tài khoản, tải ca, quét, phân đoạn, xuất gói và xóa ca.
- Chỉ cổng `8080` mở ra ngoài; backend và cổng `8000` không mở.

## 4. Chưa có bằng chứng trong lần thử này

| Mục | Tình trạng |
|---|---|
| Thời gian quét riêng trên GPU Colab (21.2, `< 10 s`) | Chưa ghi lại |
| Máy thứ hai làm trọn quy trình (21.1) | Nhật ký còn lại của lượt Cách 1 chỉ có truy cập từ chính laptop |
| Laptop ngắt Internet vẫn chạy (21.1) | Chưa ghi lại |
| Tắt Colab giữa chừng, laptop tự quét tiếp | Không có trong nhật ký; đã thử với worker chạy trên laptop và có test tự động (`test_api_remote.py`) |
