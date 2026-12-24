# Detector Card — `caafdet-lidc-scpm_baseline@1.0.0`

> **Cảnh báo mục đích sử dụng:** Công cụ nghiên cứu / giảng dạy, **không phải thiết bị y tế**, không dùng cho chẩn đoán hay quyết định điều trị lâm sàng.

## 1. Định danh và truy vết

| Thuộc tính | Giá trị |
|---|---|
| `id@version` | `caafdet-lidc-scpm_baseline@1.0.0`; trạng thái xem `app/models/registry_detect.yaml` |
| `sha256` (của `SHA256SUMS`) | `34707106c963765010f75557f2522ab0eb663d38358efe725a757cd223bf7aa3` |
| Run nguồn | `experiments/detect/lidc/scpm_baseline_s42` (`ckpt = best`, `seed = 42`) |
| `source_commit` | `f220cb0848cc4b90c46a9f026ed481a60fea25b2` |
| Tập huấn luyện | LIDC-IDRI, chia theo bệnh nhân |
| Kiến trúc | mạng chữ U 3D, kênh 16/32/64/128; không có khối bổ sung |
| Đầu vào | cửa sổ `[1, 1, 96, 96, 96]`, 1 mm đẳng hướng, bước trượt 64 mm |
| ONNX | opset 17; sai khác xác suất tối đa 5.5e-05 |
| Giấy phép | Mã nguồn & trọng số dùng cho nghiên cứu; dữ liệu huấn luyện LUNA16 / LIDC-IDRI theo giấy phép TCIA (CC BY 3.0). |

## 2. Kết quả đã ghi trong bundle

| Tập | Số ca | Số nốt | CPM (%) | KTC 95% | Recall@5 (%) |
|---|---:|---:|---:|---|---:|
| LIDC-IDRI test | 172 | 263 | 81,10 | [76,49; 85,37] | 83,7 |
| LIDC-IDRI val | 128 | 228 | 79,64 | [74,12; 84,04] | 82,9 |
| NSCLC-Radiogenomics test | 66 | 66 | 90,69 | [85,28; 95,89] | 98,5 |

## 3. Miền áp dụng và hạn chế

- Kết quả là **gợi ý vị trí** để người đọc phim duyệt, không phải kết luận có hay không có nốt.
- LUNA16 và LIDC-IDRI ở đây chỉ gồm nốt từ 3 mm và lát ≤ 2,5 mm; nốt nhỏ hơn hoặc lát dày hơn nằm ngoài miền huấn luyện.
