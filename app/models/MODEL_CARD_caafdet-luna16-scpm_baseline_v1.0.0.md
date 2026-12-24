# Detector Card — `caafdet-luna16-scpm_baseline@1.0.0`

> **Cảnh báo mục đích sử dụng:** Công cụ nghiên cứu / giảng dạy, **không phải thiết bị y tế**, không dùng cho chẩn đoán hay quyết định điều trị lâm sàng.

## 1. Định danh và truy vết

| Thuộc tính | Giá trị |
|---|---|
| `id@version` | `caafdet-luna16-scpm_baseline@1.0.0`; trạng thái xem `app/models/registry_detect.yaml` |
| `sha256` (của `SHA256SUMS`) | `0a35ff28ffd86a28db172d690d6f1d8a10fe5c1d864312e2eb084a5f62d1beff` |
| Run nguồn | `experiments/detect/luna16/scpm_baseline_s42` (`ckpt = best`, `seed = 42`) |
| `source_commit` | `5a48619137d77ab22f677889d587ab463c8b8dec` |
| Tập huấn luyện | LUNA16, chia theo bệnh nhân |
| Kiến trúc | mạng chữ U 3D, kênh 16/32/64/128; không có khối bổ sung |
| Đầu vào | cửa sổ `[1, 1, 96, 96, 96]`, 1 mm đẳng hướng, bước trượt 64 mm |
| ONNX | opset 17; sai khác xác suất tối đa 7.2e-05 |
| Giấy phép | Mã nguồn & trọng số dùng cho nghiên cứu; dữ liệu huấn luyện LUNA16 / LIDC-IDRI theo giấy phép TCIA (CC BY 3.0). |

## 2. Kết quả đã ghi trong bundle

| Tập | Số ca | Số nốt | CPM (%) | KTC 95% | Recall@5 (%) |
|---|---:|---:|---:|---|---:|
| LUNA16 test | 184 | 238 | 87,70 | [83,98; 91,30] | 86,6 |
| LUNA16 val | 129 | 201 | 81,66 | [75,37; 86,46] | 78,6 |
| NSCLC-Radiogenomics test | 66 | 66 | 86,36 | [80,51; 92,86] | 98,5 |

## 3. Kết quả ngoại viện

CPM 63,80% trên các ca LNDb có từ hai bác sĩ đọc và 86,36% trên NSCLC-Radiogenomics.

Nguồn: `reports/clinical/clinical_eval.json`.

## 4. Miền áp dụng và hạn chế

- Kết quả là **gợi ý vị trí** để người đọc phim duyệt, không phải kết luận có hay không có nốt.
- LUNA16 và LIDC-IDRI ở đây chỉ gồm nốt từ 3 mm và lát ≤ 2,5 mm; nốt nhỏ hơn hoặc lát dày hơn nằm ngoài miền huấn luyện.
