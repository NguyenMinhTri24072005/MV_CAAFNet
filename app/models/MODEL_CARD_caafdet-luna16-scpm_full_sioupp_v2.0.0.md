# Detector Card — `caafdet-luna16-scpm_full_sioupp@2.0.0`

> **Cảnh báo mục đích sử dụng:** Công cụ nghiên cứu / giảng dạy, **không phải thiết bị y tế**, không dùng cho chẩn đoán hay quyết định điều trị lâm sàng.

## 1. Định danh và truy vết

| Thuộc tính | Giá trị |
|---|---|
| `id@version` | `caafdet-luna16-scpm_full_sioupp@2.0.0`; trạng thái xem `app/models/registry_detect.yaml` |
| `sha256` (của `SHA256SUMS`) | `1352e25e311fb8b0f0a8abaaaa4f9166e3d803d61e6a26617161ea8cf25072cc` |
| Run nguồn | `experiments/detect/luna16/scpm_full_sioupp_s42` (`ckpt = best`, `seed = 42`) |
| `source_commit` | `c8fa15e72f5ef331b56c83d9693869c081bba87e` |
| Tập huấn luyện | LUNA16, chia theo bệnh nhân |
| Kiến trúc | mạng chữ U 3D, kênh 24/48/96/192; SE 3D, bản đồ tọa độ, gộp giãn nở, hai lưới đầu ra |
| Đầu vào | cửa sổ `[1, 4, 96, 96, 96]`, 1 mm đẳng hướng, bước trượt 64 mm |
| ONNX | opset 17; sai khác xác suất tối đa 1.9e-04 |
| Giấy phép | Mã nguồn & trọng số dùng cho nghiên cứu; dữ liệu huấn luyện LUNA16 / LIDC-IDRI theo giấy phép TCIA (CC BY 3.0). |

## 2. Kết quả đã ghi trong bundle

| Tập | Số ca | Số nốt | CPM (%) | KTC 95% | Recall@5 (%) |
|---|---:|---:|---:|---|---:|
| LUNA16 test | 184 | 238 | 87,94 | [84,09; 91,20] | 86,1 |
| LUNA16 val | 129 | 201 | 82,94 | [77,52; 87,58] | 81,1 |
| NSCLC-Radiogenomics test | 66 | 66 | 89,39 | [83,33; 95,02] | 95,5 |

## 3. Kết quả ngoại viện

CPM 64,32% trên các ca LNDb có từ hai bác sĩ đọc và 89,39% trên NSCLC-Radiogenomics.

Nguồn: `reports/clinical/clinical_eval.json`.

## 4. Miền áp dụng và hạn chế

- Kết quả là **gợi ý vị trí** để người đọc phim duyệt, không phải kết luận có hay không có nốt.
- LUNA16 và LIDC-IDRI ở đây chỉ gồm nốt từ 3 mm và lát ≤ 2,5 mm; nốt nhỏ hơn hoặc lát dày hơn nằm ngoài miền huấn luyện.
