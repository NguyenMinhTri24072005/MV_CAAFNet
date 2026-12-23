# Detector Card — `caafdet-luna16-scpm_full_aug3d_cos@2.0.0` (`production`, ký hiệu D3)

> **Cảnh báo mục đích sử dụng:** Công cụ nghiên cứu / giảng dạy, **không phải thiết bị y tế**, không dùng cho chẩn đoán hay quyết định điều trị lâm sàng.

---

## 1. Định danh và truy vết

| Thuộc tính | Giá trị |
|---|---|
| `id@version` | `caafdet-luna16-scpm_full_aug3d_cos@2.0.0` |
| `stage` (`app/models/registry_detect.yaml`) | **`production`** |
| `sha256` (của `SHA256SUMS`) | `e9f971c48d0f06c28a9a2a48eb00fe8e32fc8e8ae4bce071287074c21e49bed8` |
| Run nguồn | `experiments/detect/luna16/scpm_full_aug3d_cos_s42` (`ckpt = best`, `seed = 42`) |
| `source_commit` | `c8fa15e72f5ef331b56c83d9693869c081bba87e` |
| Tập huấn luyện | LUNA16, chia theo bệnh nhân (`data/splits/detect_luna16.json`) |
| Kiến trúc | Mạng chữ U 3D một giai đoạn biểu diễn nốt bằng hình cầu, kênh 24/48/96/192, lưới đầu ra 24³ và 48³, SE 3D, bản đồ tọa độ, gộp giãn nở, Re-Focal, SIoU++; 9,79 triệu tham số |
| Đầu vào | cửa sổ `[1, 4, 96, 96, 96]`, 1 mm đẳng hướng, bước trượt 64 mm |
| Hậu xử lý | SIoU-NMS ngưỡng 0,2; ngưỡng điểm mặc định 0,613, lấy tại 1 dương tính giả mỗi ca trên tập kiểm định |
| ONNX | opset 17; sai khác xác suất tối đa 1.1e-04, bán kính 5.7e-03 mm; Top-5 trùng 100% |
| Giấy phép | Mã nguồn & trọng số dùng cho nghiên cứu; dữ liệu huấn luyện LUNA16 / LIDC-IDRI theo giấy phép TCIA (CC BY 3.0). |

## 2. Quan hệ với D4 (cấu hình tương đương bài báo)

- **D4** (`caafdet-luna16-scpm_official@2.0.0`, `candidate`, 3,47 triệu tham số) dựng theo khung mạng CPM-Net mà bài báo SCPM-Net dùng. D4 là mốc để đối chiếu với bài báo.
- **D3** là cấu hình mở rộng của đề tài: giữ các thành phần của SCPM-Net (SE, bản đồ tọa độ, SAC, Re-Focal, SIoU++), đặt trên khung chữ U nhiều kênh hơn, thêm tăng cường dữ liệu 3D và lịch tốc độ học cosine.
- Không được gọi D3 là bản tái lập SCPM-Net. Chênh lệch D3 − D4 là tác động gộp của khung mạng, tăng cường dữ liệu và lịch học, không quy cho riêng một yếu tố.

## 3. Kết quả trên LUNA16

### Tập kiểm định (dùng để chọn cấu hình): 129 ca, 201 nốt

| Mã | CPM (%) | KTC 95% | Δ so với D0 | KTC 95% của Δ | p Holm (bootstrap) | p Holm (Wilcoxon) | Recall@1 / 5 / 10 (%) | Sai số tâm / bán kính (mm) |
|---|---:|---|---:|---|---:|---:|---|---|
| D0 | 81,66 | [75,43; 86,42] | — | — | — | — | 39,8 / 78,6 / 88,6 | 0,62 / 0,28 |
| D1 | 83,01 | [77,31; 88,06] | +1,35 | [−1,07; +4,69] | 0,6869 | 1,0000 | 39,3 / 78,6 / 90,5 | 0,70 / 0,28 |
| D2 | 82,94 | [77,87; 87,59] | +1,28 | [−1,00; +4,40] | 0,6869 | 1,0000 | 36,8 / 81,1 / 92,0 | 0,58 / 0,29 |
| **D3** | **88,34** | [82,79; 92,41] | +6,68 | [+3,17; +10,32] | < 0,001 | < 0,001 | 38,8 / 84,1 / 94,0 | 0,49 / 0,23 |
| D4 | 82,37 | [77,05; 87,36] | +0,71 | [−1,94; +4,20] | 0,6869 | 1,0000 | 37,3 / 83,1 / 92,5 | 0,61 / 0,31 |

### Tập kiểm thử: 184 ca, 238 nốt

| Mã | CPM (%) | KTC 95% | Δ so với D0 | KTC 95% của Δ | p Holm (bootstrap) | p Holm (Wilcoxon) | Recall@1 / 5 / 10 (%) | Sai số tâm / bán kính (mm) |
|---|---:|---|---:|---|---:|---:|---|---|
| D0 | 87,70 | [83,86; 91,31] | — | — | — | — | 49,6 / 86,6 / 91,6 | 0,64 / 0,29 |
| D1 | 85,71 | [82,00; 89,43] | −1,98 | [−4,41; +0,67] | 0,6095 | 0,1431 | 46,6 / 84,9 / 93,7 | 0,63 / 0,28 |
| D2 | 87,94 | [83,96; 91,30] | +0,24 | [−1,96; +2,07] | 1,0000 | 1,0000 | 50,4 / 86,1 / 92,9 | 0,60 / 0,27 |
| **D3** | **90,88** | [87,38; 93,94] | +3,18 | [+0,43; +5,87] | 0,1200 | 0,0868 | 49,2 / 89,5 / 96,2 | 0,53 / 0,22 |
| D4 | 87,18 | [83,78; 91,09] | −0,51 | [−2,29; +2,03] | 1,0000 | 0,4107 | 48,7 / 86,1 / 94,5 | 0,62 / 0,28 |

**Cách đọc:**

- D3 có CPM kiểm định cao nhất và hơn D0 có ý nghĩa thống kê trên tập này. Đây là căn cứ chọn D3 cho `production`.
- Trên tập kiểm thử, D3 vẫn cao nhất (90,88%) và khoảng tin cậy 95% của chênh lệch so với D0 không chứa 0, nhưng sau hiệu chỉnh Holm p = 0,1200 (bootstrap) và 0,0868 (Wilcoxon). **Chưa đạt ngưỡng 0,05**, nên không được viết là khác biệt có ý nghĩa thống kê.
- Theo luật chấm gốc của LUNA16: D3 90,88% (Δ +3,54, p Holm 0,0670); D4 86,97% với bước 64 mm và 88,54% với bước 24 mm; SCPM-Net công bố 89,2% với kiểm chứng chéo 10 phần, nên hai bên không cùng điều kiện.

## 4. Chi phí chạy

- CPU: 4279 ms mỗi cửa sổ 96³, so với 1724 ms của D0 và 2527 ms của D4, đo cùng lượt trên một máy (CPU Intel Core i3-1005G1, 4 luồng).
- Quét một ca NSCLC-Radiogenomics: 5,6 và 3,9 phút, so với 2,3 và 2,0 phút của D0 trên cùng hai ca. **Đây là cái giá của D3**: người dùng chờ lâu hơn, nhưng giao diện vẫn thao tác được trong lúc quét.
- RAM đỉnh trong chặng phát hiện: 1301 MB; đỉnh cả đời tiến trình 1800 MB (trần 2.252,8 MB).

## 5. Miền áp dụng và hạn chế

- Kết quả là **gợi ý vị trí** để người đọc phim duyệt từng ứng viên, không phải kết luận có hay không có nốt.
- LUNA16 chỉ gồm nốt từ 3 mm và lát ≤ 2,5 mm; nốt nhỏ hơn hoặc lát dày hơn nằm ngoài miền huấn luyện.
- Mỗi cấu hình mới huấn luyện một hạt giống, nên chưa tách được dao động do khởi tạo.
- Ngoại viện: CPM của D3 là 63,53% trên toàn bộ LNDb (D0: 58,57%, p Holm < 0,001), 70,12% ở các ca LNDb có từ hai bác sĩ đọc (D0: 63,80%, p Holm < 0,001) và 90,91% trên NSCLC-Radiogenomics (D0: 86,36%, p Holm 0,0582). Báo cáo niên luận lấy nốt 4/4 bác sĩ của LUNA16 làm nhóm chính, nên CPM nội bộ ở đó cao hơn bảng trên. Nguồn: `reports/clinical/`.
- Khôi phục D0: đổi chỗ `production` và `archived` trong `app/models/registry_detect.yaml`, rồi gọi `POST /api/v1/admin/reload-detect-registry`.
