# Model Card — `caafseg-luna16-a3_gauss_prior@2.0.0` (`production`)

> **Cảnh báo mục đích sử dụng:** Công cụ nghiên cứu / giảng dạy, **không phải thiết bị y tế**, không dùng cho chẩn đoán hay quyết định điều trị lâm sàng.
>
> **Giao thức báo cáo:** bảng nội bộ dưới đây tính trên toàn tập kiểm thử. Báo cáo niên luận lấy nốt 4/4 bác sĩ (nội bộ) và 3/3 bác sĩ (LNDb) làm nhóm chính, nên con số ở đó cao hơn.
>
> **Đánh giá ngoại viện:** khi ghép với D3 (hệ thống S5) ở giao thức Assisted Top-5, Dice 3D theo bệnh nhân trên LNDb là 72,85% ở nhóm 44 nốt 3/3 bác sĩ và 50,07% trên toàn tập; trên NSCLC-Radiogenomics là 71,00%. So với hệ thống cơ sở S1, chênh lệch là +8,20 điểm trên toàn tập LNDb (p Holm < 0,001) và +1,95 điểm trên NSCLC-Radiogenomics (p Holm 0,5351); ở nhóm 3/3 bác sĩ, chênh lệch cùng chiều nhưng chưa có ý nghĩa thống kê. Nguồn: `reports/clinical/`.

---

## 1. Định danh và truy vết

| Thuộc tính | Giá trị |
|---|---|
| `id@version` | `caafseg-luna16-a3_gauss_prior@2.0.0` |
| `stage` (`app/models/registry.yaml`) | **`production`** |
| `sha256` (của `SHA256SUMS`) | `744bc24d2d27aedd32cb5cdb83cb07a79b4b7a6fb28b5869f5f75d192922c881` |
| Run nguồn | `experiments/rgsn/luna16/a3_gauss_prior_s42` (`ckpt = best`, `seed = 42`) |
| `source_commit` | `a8024e2639dc3913d4fdb1343ddc01f4f878bf40` |
| Tập huấn luyện | LUNA16, nhãn đồng thuận từ LIDC-IDRI, chia tập theo bệnh nhân |
| Kiến trúc | RGSN-CAAFNet-2.5D, cấu hình A3: ba lát CT cộng kênh tiên nghiệm Gauss; Fast-CAAF (khối SE ở tầng 64×64, khối AAF ở 32×32 và 16×16) |
| Giao diện | `interface_version = 2`, đầu vào `[N, 4, 64, 64]`, `preproc_version = 2`, cửa sổ HU `[-1000, 400]` |
| Khung cắt | cạnh `clip(5·r̂, 24, 96)` mm, đưa về lưới 64×64 rồi khôi phục về lưới gốc |
| Hậu xử lý | ngưỡng 0,5; dừng lan truyền theo dõi thành phần liên thông, δ = 0,5; nửa bề dày tối đa 2·r̂ + 4 mm khi có bán kính, 20 mm khi không có |
| ONNX | opset 17; sai khác xác suất so với PyTorch tối đa 8.3e-06 trên 256 mảnh ảnh, trùng nhị phân 100% |
| Giấy phép | Mã nguồn & trọng số dùng cho nghiên cứu; dữ liệu huấn luyện LIDC-IDRI / LUNA16 theo giấy phép TCIA (CC BY 3.0). |

## 2. Vì sao cấu hình này lên `production`

- A3 gồm đủ ba thành phần: 2.5D, chuẩn hóa tỷ lệ và tiên nghiệm Gauss. Khi có bán kính, A3 cao hơn A1 có ý nghĩa thống kê theo bệnh nhân trên cả tập kiểm định lẫn kiểm thử. A3 so với A2 chỉ đạt trên tập kiểm thử; A2 so với A1 chưa đạt trên tập nào. Cấu hình được chọn trên tập kiểm định.
- A3-SE, A4 và A5 có Dice cách A3 không quá 0,10 điểm trên tập kiểm định, trong khi độ lệch chuẩn giữa ba hạt giống của A3 là 0,12. Dữ liệu hiện có không xếp hạng được bốn cấu hình này; A3 được giữ vì là phương án đơn giản hơn A4 và A5, đồng thời giữ khối chú ý thích nghi của mô hình gốc.

## 3. Hiệu năng nội bộ

Dice theo nốt (%) tính trên lưới ảnh gốc, chỉ gồm lát có nốt.

| Tập LUNA16 | A1 | A2 | **A3** | A3, ba hạt giống |
|---|---:|---:|---:|---:|
| Kiểm định, có bán kính | — | 86,20 | **86,39** | 86,53 ± 0,12 |
| Kiểm định, chỉ bấm | 85,51 | 85,11 | **85,15** | 85,00 ± 0,15 |
| Kiểm thử, có bán kính | — | 87,33 | **88,00** | 87,92 ± 0,08 |
| Kiểm thử, chỉ bấm | 86,62 | 86,28 | **86,61** | 86,12 ± 0,43 |

Kiểm định Wilcoxon theo bệnh nhân trên tập kiểm thử, hiệu chỉnh Holm:

| Phép so | Đầu vào | Δ Dice (điểm %) | KTC 95% | p Holm |
|---|---|---:|---|---:|
| A2 so với A1 | có bán kính | +0,70 | [+0,11; +1,36] | 0,4315 |
| A3 so với A2 | có bán kính | +0,77 | [+0,22; +1,48] | 0,0038 |
| A3 so với A1 | có bán kính | +1,47 | [+0,76; +2,32] | < 0,001 |
| A2 so với A1 | chỉ bấm | −0,56 | [−1,27; +0,04] | 0,2614 |
| A3 so với A2 | chỉ bấm | +0,43 | [+0,05; +0,83] | 0,2614 |
| A3 so với A1 | chỉ bấm | −0,14 | [−0,85; +0,45] | 0,6917 |

Dice theo bệnh nhân 88,20%, Dice gộp 89,00%, Pred/GT 0,980 (165 nốt, 93 bệnh nhân, có bán kính).

| Đường kính (mm) | Số nốt | Có bán kính | Chỉ bấm |
|---|---:|---:|---:|
| < 6 | 68 | 86,64 | 84,93 |
| 6 – < 10 | 62 | 88,44 | 87,58 |
| 10 – < 20 | 32 | 89,52 | 87,57 |
| ≥ 20 | 3 | 93,90 | 94,46 |

Cùng kiến trúc huấn luyện trên LIDC-IDRI (`caafseg-lidc-a3_gauss_prior@2.0.0`, `candidate`): 84,47% có bán kính, 82,33% chỉ bấm.

Giới hạn trên do bước chuẩn hóa tỷ lệ: mặt nạ chuẩn đi qua khung 64×64 rồi khôi phục cho Dice 99,92% trên 1171 nốt LUNA16.

## 4. Chi phí chạy

- 80,8 ms/lát so với 118,2 ms/lát của bundle v1.0.0, đo cùng lượt trên một máy (CPU Intel Core i3-1005G1, 4 luồng).
- RAM đỉnh của tiến trình khi chạy đủ luồng phát hiện → phân đoạn với cặp v2.0.0: 1800 MB (trần 2,2 GB = 2.252,8 MB), nguồn `reports/detect/phase20_rss_v2.0.0.json`.

## 5. Thay nóng và khôi phục

Diễn tập trên máy chủ thật: 15/15 mục đạt, 430 request nền, 0 lỗi (`reports/app/hotswap_rehearsal_v2.0.0.md`). Để khôi phục v1.0.0: đổi chỗ `production` và `archived` trong `app/models/registry.yaml`, rồi gọi `POST /api/v1/admin/reload-registry` với mã quản trị.

## 6. Miền áp dụng và hạn chế

- **Miền:** CT ngực lát ngang, độ dày và khoảng cách lát ≤ 2,5 mm, spacing trong mặt phẳng 0,547–0,879 mm, đường kính nốt ≤ 30 mm. Ca ngoài miền được gắn cờ cảnh báo.
- **Nên có bán kính:** Dice thường thấp hơn khi chỉ có điểm bấm (bảng ở mục 3). Riêng nốt ≥ 20 mm chỉ có 3 nốt ở LUNA16 và 7 nốt ở LIDC-IDRI, nên chưa kết luận được cho dải này.
- **Dice theo lát có nốt không phải Dice 3D** của toàn luồng bấm chuột: nó không tính các lát dự đoán thừa ngoài phạm vi nốt.
- **Số đo:** thể tích và đường kính tính từ mặt nạ có thể tái lập, nhưng chưa được kiểm định lâm sàng, không thay thế RECIST, Fleischner hay Lung-RADS.
