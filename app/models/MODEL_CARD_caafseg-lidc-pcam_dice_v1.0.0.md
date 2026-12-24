# Model Card — `caafseg-lidc-pcam_dice@1.0.0`

> **Cảnh báo mục đích sử dụng:** Công cụ nghiên cứu / giảng dạy, **không phải thiết bị y tế**, không dùng cho chẩn đoán hay quyết định điều trị lâm sàng.

## 1. Định danh và truy vết

| Thuộc tính | Giá trị |
|---|---|
| `id@version` | `caafseg-lidc-pcam_dice@1.0.0`; trạng thái xem `app/models/registry.yaml` |
| `sha256` (của `SHA256SUMS`) | `f8f64e3e908940da8154876c59fdb2fd215f8364537f10263bb15dd3e1d2bfed` |
| Run nguồn | `experiments/experiments/lidc/pcam_dice_s42` (`ckpt = last`, `seed = 42`) |
| `source_commit` | `93ea34b75bb08e59a8ec251d5666cec702ff0908` |
| Tập huấn luyện | LIDC-IDRI, chia theo bệnh nhân |
| Kiến trúc | `caaf_resunet`, chú ý `static`; hàm mất mát `dice` |
| Giao diện | `interface_version = 1`, cửa sổ HU `[-1000, 400]` |
| ONNX | opset 17; sai khác xác suất tối đa 9.4e-05 trên 256 mảnh ảnh |
| Giấy phép | Mã nguồn & trọng số dùng cho nghiên cứu; dữ liệu huấn luyện LIDC-IDRI / LUNA16 theo giấy phép TCIA (CC BY 3.0). |

## 2. Kết quả đã ghi trong bundle

Dice tính trên từng lát có nốt, không phải Dice 3D của toàn luồng bấm chuột.

| Tập | Số bệnh nhân | Dice theo bệnh nhân (%) | Dice gộp (%) |
|---|---:|---:|---:|
| NSCLC-Radiogenomics test | 66 | 62,45 | 73,73 |
| LIDC-IDRI test | 84 | 78,30 | 78,95 |

## 3. Miền áp dụng và hạn chế

- CT ngực lát ngang, lát ≤ 2,5 mm, spacing trong mặt phẳng 0,617–0,977 mm, nốt ≤ 30 mm. Ca ngoài miền được gắn cờ cảnh báo.
- Thể tích và đường kính tính từ mặt nạ chưa được kiểm định lâm sàng, không thay thế RECIST, Fleischner hay Lung-RADS.
