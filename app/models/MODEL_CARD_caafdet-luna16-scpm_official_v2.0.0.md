# Detector Card — `caafdet-luna16-scpm_official@2.0.0`

> **Cảnh báo mục đích sử dụng:** Công cụ nghiên cứu / giảng dạy, **không phải thiết bị y tế**, không dùng cho chẩn đoán hay quyết định điều trị lâm sàng.

## 1. Định danh và truy vết

| Thuộc tính | Giá trị |
|---|---|
| `id@version` | `caafdet-luna16-scpm_official@2.0.0`; trạng thái xem `app/models/registry_detect.yaml` |
| `sha256` (của `SHA256SUMS`) | `87b8fd5a15f245c1c0c21dc865a7161bec9071a203f591b51dbdc7612321d2a1` |
| Run nguồn | `experiments/detect/luna16/scpm_official_s42` (`ckpt = best`, `seed = 42`) |
| `source_commit` | `eaeb5c0ece9b42404aea6b135c8fb27d71c68c37` |
| Tập huấn luyện | LUNA16, chia theo bệnh nhân |
| Kiến trúc | khung mạng CPM-Net, kênh 32/64/64/64; SE 3D, bản đồ tọa độ, gộp giãn nở, hai lưới đầu ra |
| Đầu vào | cửa sổ `[1, 4, 96, 96, 96]`, 1 mm đẳng hướng, bước trượt 64 mm |
| ONNX | opset 17; sai khác xác suất tối đa 3.1e-04 |
| Giấy phép | Mã nguồn & trọng số dùng cho nghiên cứu; dữ liệu huấn luyện LUNA16 / LIDC-IDRI theo giấy phép TCIA (CC BY 3.0). |

## 2. Kết quả đã ghi trong bundle

| Tập | Số ca | Số nốt | CPM (%) | KTC 95% | Recall@5 (%) |
|---|---:|---:|---:|---|---:|
| LUNA16 test | 184 | 238 | 87,18 | [84,07; 90,92] | 86,1 |
| LUNA16 val | 129 | 201 | 82,37 | [76,88; 87,90] | 83,1 |
| NSCLC-Radiogenomics test | 66 | 66 | 87,01 | [80,09; 93,07] | 95,5 |

## 3. Kết quả ngoại viện

CPM 66,99% trên các ca LNDb có từ hai bác sĩ đọc và 87,01% trên NSCLC-Radiogenomics.

Nguồn: `reports/clinical/clinical_eval.json`.

## 4. Miền áp dụng và hạn chế

- Kết quả là **gợi ý vị trí** để người đọc phim duyệt, không phải kết luận có hay không có nốt.
- LUNA16 và LIDC-IDRI ở đây chỉ gồm nốt từ 3 mm và lát ≤ 2,5 mm; nốt nhỏ hơn hoặc lát dày hơn nằm ngoài miền huấn luyện.
