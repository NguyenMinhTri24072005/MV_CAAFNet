# Model Card — `caafseg-lidc-a3_gauss_prior@2.0.0`

> **Cảnh báo mục đích sử dụng:** Công cụ nghiên cứu / giảng dạy, **không phải thiết bị y tế**, không dùng cho chẩn đoán hay quyết định điều trị lâm sàng.

## 1. Định danh và truy vết

| Thuộc tính | Giá trị |
|---|---|
| `id@version` | `caafseg-lidc-a3_gauss_prior@2.0.0`; trạng thái xem `app/models/registry.yaml` |
| `sha256` (của `SHA256SUMS`) | `940e1317c3531fa55b25a6fe1d03b28bcaf90ef11ae9676dc92b5396461ca9db` |
| Run nguồn | `experiments/rgsn/lidc/a3_gauss_prior_s42` (`ckpt = best`, `seed = 42`) |
| `source_commit` | `a8024e2639dc3913d4fdb1343ddc01f4f878bf40` |
| Tập huấn luyện | LIDC-IDRI, chia theo bệnh nhân |
| Kiến trúc | `rgsn_caaf`, chú ý `caaf`; hàm mất mát `dice+hausdorff` |
| Giao diện | `interface_version = 2`, cửa sổ HU `[-1000, 400]` |
| ONNX | opset 17; sai khác xác suất tối đa 7.7e-06 trên 256 mảnh ảnh |
| Giấy phép | Mã nguồn & trọng số dùng cho nghiên cứu; dữ liệu huấn luyện LIDC-IDRI / LUNA16 theo giấy phép TCIA (CC BY 3.0). |

## 2. Kết quả đã ghi trong bundle

Dice tính trên từng lát có nốt, không phải Dice 3D của toàn luồng bấm chuột.

| Tập | Số bệnh nhân | Dice theo bệnh nhân (%) | Dice gộp (%) |
|---|---:|---:|---:|
| LIDC-IDRI test, chỉ bấm | 83 | 81,55 | 81,94 |
| LIDC-IDRI test, có bán kính | 83 | 82,19 | 84,77 |
| LIDC-IDRI val, chỉ bấm | 79 | 79,21 | 84,92 |
| LIDC-IDRI val, có bán kính | 79 | 80,08 | 85,16 |

## 3. Kết quả ngoại viện

Bấm đúng tâm nốt, Dice 3D theo bệnh nhân là 66,56% [64,31; 68,66] trên LNDb và 71,35% [67,92; 74,76] trên NSCLC-Radiogenomics.

Nguồn: `reports/clinical/clinical_eval.json`.

## 4. Miền áp dụng và hạn chế

- CT ngực lát ngang, lát ≤ 2,5 mm, spacing trong mặt phẳng 0,514–0,871 mm, nốt ≤ 30 mm. Ca ngoài miền được gắn cờ cảnh báo.
- Thể tích và đường kính tính từ mặt nạ chưa được kiểm định lâm sàng, không thay thế RECIST, Fleischner hay Lung-RADS.
