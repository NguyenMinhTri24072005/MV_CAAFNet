# Model Card — `caafseg-luna16-baseline_resunetpp@1.0.0`

> **Cảnh báo mục đích sử dụng:** Công cụ nghiên cứu / giảng dạy, **không phải thiết bị y tế**, không dùng cho chẩn đoán hay quyết định điều trị lâm sàng.

## 1. Định danh và truy vết

| Thuộc tính | Giá trị |
|---|---|
| `id@version` | `caafseg-luna16-baseline_resunetpp@1.0.0`; trạng thái xem `app/models/registry.yaml` |
| `sha256` (của `SHA256SUMS`) | `ee1604818591102dc090d8e27c847e45bd30ace5fa179f314ae531a41aff16e2` |
| Run nguồn | `experiments/experiments/luna16/baseline_resunetpp_s42` (`ckpt = last`, `seed = 42`) |
| `source_commit` | `b609fe5c00893d5f47366c8356e26ebcf97c3554` |
| Tập huấn luyện | LUNA16, chia theo bệnh nhân |
| Kiến trúc | `resunetpp`; hàm mất mát `dice` |
| Giao diện | `interface_version = 1`, cửa sổ HU `[-1000, 400]` |
| ONNX | opset 17; sai khác xác suất tối đa 1.4e-05 trên 256 mảnh ảnh |
| Giấy phép | Mã nguồn & trọng số dùng cho nghiên cứu; dữ liệu huấn luyện LIDC-IDRI / LUNA16 theo giấy phép TCIA (CC BY 3.0). |

## 2. Kết quả đã ghi trong bundle

Dice tính trên từng lát có nốt, không phải Dice 3D của toàn luồng bấm chuột.

| Tập | Số bệnh nhân | Dice theo bệnh nhân (%) | Dice gộp (%) |
|---|---:|---:|---:|
| NSCLC-Radiogenomics test | 66 | 60,42 | 72,51 |
| LUNA16 test | 94 | 81,54 | 84,82 |

## 3. Miền áp dụng và hạn chế

- CT ngực lát ngang, lát ≤ 2,5 mm, spacing trong mặt phẳng 0,617–0,977 mm, nốt ≤ 30 mm. Ca ngoài miền được gắn cờ cảnh báo.
- Thể tích và đường kính tính từ mặt nạ chưa được kiểm định lâm sàng, không thay thế RECIST, Fleischner hay Lung-RADS.
