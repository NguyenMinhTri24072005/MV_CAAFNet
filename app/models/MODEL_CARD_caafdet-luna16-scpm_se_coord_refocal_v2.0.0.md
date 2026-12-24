# Detector Card — `caafdet-luna16-scpm_se_coord_refocal@2.0.0`

> **Cảnh báo mục đích sử dụng:** Công cụ nghiên cứu / giảng dạy, **không phải thiết bị y tế**, không dùng cho chẩn đoán hay quyết định điều trị lâm sàng.

## 1. Định danh và truy vết

| Thuộc tính | Giá trị |
|---|---|
| `id@version` | `caafdet-luna16-scpm_se_coord_refocal@2.0.0`; trạng thái xem `app/models/registry_detect.yaml` |
| `sha256` (của `SHA256SUMS`) | `a0eb154d2e2b0aed2f58c333e858c5a874178ab221c344c4017d3c6a23806bbe` |
| Run nguồn | `experiments/detect/luna16/scpm_se_coord_refocal_s42` (`ckpt = best`, `seed = 42`) |
| `source_commit` | `1e59e3f7c0c379c2f3ca9301de3fa7c17b972038` |
| Tập huấn luyện | LUNA16, chia theo bệnh nhân |
| Kiến trúc | mạng chữ U 3D, kênh 16/32/64/128; SE 3D, bản đồ tọa độ, gộp giãn nở |
| Đầu vào | cửa sổ `[1, 4, 96, 96, 96]`, 1 mm đẳng hướng, bước trượt 64 mm |
| ONNX | opset 17; sai khác xác suất tối đa 9.4e-05 |
| Giấy phép | Mã nguồn & trọng số dùng cho nghiên cứu; dữ liệu huấn luyện LUNA16 / LIDC-IDRI theo giấy phép TCIA (CC BY 3.0). |

## 2. Kết quả đã ghi trong bundle

| Tập | Số ca | Số nốt | CPM (%) | KTC 95% | Recall@5 (%) |
|---|---:|---:|---:|---|---:|
| LUNA16 test | 184 | 238 | 85,71 | [82,28; 89,13] | 84,9 |
| LUNA16 val | 129 | 201 | 83,01 | [77,26; 88,25] | 78,6 |
| NSCLC-Radiogenomics test | 66 | 66 | 83,82 | [76,83; 90,04] | 98,5 |

## 3. Kết quả ngoại viện

CPM 64,97% trên các ca LNDb có từ hai bác sĩ đọc và 84,20% trên NSCLC-Radiogenomics.

Nguồn: `reports/clinical/clinical_eval.json`.

## 4. Miền áp dụng và hạn chế

- Kết quả là **gợi ý vị trí** để người đọc phim duyệt, không phải kết luận có hay không có nốt.
- LUNA16 và LIDC-IDRI ở đây chỉ gồm nốt từ 3 mm và lát ≤ 2,5 mm; nốt nhỏ hơn hoặc lát dày hơn nằm ngoài miền huấn luyện.
