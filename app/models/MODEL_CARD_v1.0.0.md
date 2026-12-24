# Model Card — `caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0` (`archived` từ 2026-12-23)

> **Cảnh báo mục đích sử dụng:** Công cụ nghiên cứu / giảng dạy, **không phải thiết bị y tế**, không dùng cho chẩn đoán hay quyết định điều trị lâm sàng.
>
> **Cảnh báo thiên lệch chọn lọc (SPECS §11.6):** Mô hình `production v1.0.0` được chọn dựa trên chỉ số Dice theo bệnh nhân trên chính tập ngoại viện `NSCLC-Radiogenomics` (Phase 10). Do đó mọi con số hiệu năng NSCLC nêu dưới đây là **lạc quan do chọn lọc**; cần một tập ngoại viện thứ hai độc lập chưa từng dùng để chọn mô hình (`SPECS §14.4` / mục `M8`) để có ước lượng không thiên lệch.

---

## 1. Thông tin định danh & Truy vết

| Thuộc tính | Giá trị |
|---|---|
| `id@version` | `caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0` |
| `stage` (`app/models/registry.yaml`) | **`production`** (duy nhất 1 `production`) |
| `sha256` (`SHA256SUMS`, sau 11.6) | `716df9ed7b7bb67a92d5da11b16e6e4dbd89f6d66b3a3a3a55a5fdf3d5179e1f` |
| `sha256` lúc chạy `11.5 click_eval` | `3e2397c0d987b8918755617acd3d0db0f7b9b815eb4fca30750b7bcce8185983` *(trọng số `model.onnx` / `weights.pt` không đổi 1 bit; chỉ thêm `eval/click_eval.json` & cảnh báo vào `bundle.yaml`)* |
| Run nguồn (`source_run`) | `experiments/luna16/caaf_hausdorff_s42__imp-karimi-aug-cos` (`ckpt = last`, `seed = 42`) |
| `source_commit` | `93ea34b75bb08e59a8ec251d5666cec702ff0908` |
| Tập huấn luyện (`train_dataset`) | LUNA16 (nhãn từ đồng thuận LIDC-IDRI, chia tập theo bệnh nhân 0% rò rỉ) |
| Kiến trúc & huấn luyện | `caaf_resunet` (`aaf_mode: adaptive`, PAM + CAM + AAC), loss `dice+hausdorff` (Karimi bình phương + tăng cường dữ liệu + lịch Cosine) |
| Giao diện & tiền xử lý | `interface_version = 1`, `preproc_version = 1`, `patch_size = 64`, `hu_floor = -1000`, `hu_window = [-1000, 400]`, `resample_mm = null`, `center_mode = 3d`, hướng chuẩn `LPS` |
| Hậu xử lý | `threshold = 0.5`, `stop_after_empty = 1`, `max_half_extent_mm = 20.0`, `recenter_iters = 1`, thành phần 3D 26-liên thông chứa/gần điểm click |
| Runtime ONNX | `opset = 17`, `MAX_BATCH = 1` (chốt ở `11.4`), parity `max|Δprob| = 1.70e-4` (`≤ 1e-3`), `bin_agree = 1.000000` trên 256 patch NSCLC |
| Giấy phép | Mã nguồn & trọng số dùng cho nghiên cứu; dữ liệu LIDC-IDRI / LUNA16 theo TCIA (CC BY 3.0) |

---

## 2. Cơ sở chọn mô hình theo quy tắc khai báo trước (SPECS §11.6)

**Quy tắc SPECS §11.6:** xét 17 ứng viên (`16 run chính seed 42` của Table 5–7 và `imp-karimi-aug-cos`, `ckpt = last`), chọn run có **Dice theo bệnh nhân NSCLC cao nhất** (Phase 10); nếu chênh lệch với một mô hình nhanh hơn (không PAM, ví dụ `baseline_resunetpp`) **< 1 điểm %** thì chọn mô hình nhanh hơn; mô hình được chọn phải đạt SLO độ trễ §13.6 (`≤ 15 s` cho ca ≤ 40 lát, RAM backend `≤ 3 GB`).

### Bảng so sánh 5 ứng viên rút gọn (số liệu từ `reports/external/nsclc_table.md` & `cpu_benchmark.md`)

| Bundle (`@1.0.0`) | Nhóm ứng viên | Dice BN NSCLC (KTC 95%) | Chênh vs #1 (điểm %) | Dice BN nội bộ | `ms/patch` (`bs=1`, 4 vCPU) | RAM đỉnh (`bs=1`) | Ca 40 lát (`bs=1`) | SLO `11.4` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos`** | **#1 toàn bộ 17 ứng viên** | **64.28 [60.80, 67.73]** | **0.00** | 84.23 | 146.39 | 367 MiB | 12.00–12.15 s | ✅ Đạt |
| `caafseg-lidc-pcam_dice` | #1 trong 16 run chính | 62.45 [58.74, 66.12] | −1.83 | 78.30 | 112.14 | 368 MiB | 9.20–9.31 s | ✅ Đạt |
| `caafseg-lidc-baseline_resunetpp` | Nhanh (không PAM), LIDC | 61.65 [57.96, 65.34] | −2.63 | 77.93 | 28.78 | 112 MiB | 2.36–2.39 s | ✅ Đạt |
| `caafseg-lidc-caaf_laplacian` | Cách `pcam_dice` `< 1 pp` | 61.45 [57.81, 65.15] | −2.83 | 78.48 | 104.34 | 367 MiB | 8.56–8.66 s | ✅ Đạt |
| `caafseg-luna16-baseline_resunetpp` | Nhanh (không PAM), LUNA16 | 60.42 [56.73, 64.13] | −3.86 | 81.54 | 33.17 | 110 MiB | 2.72–2.75 s | ✅ Đạt |

**Áp dụng quy tắc §11.6:**
1. **`caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0`** đạt Dice theo bệnh nhân NSCLC cao nhất (**64.28%**, vượt `caaf_hausdorff` gốc `+5.39 điểm %`, `p_Holm = 1.69e-10`, thắng `60/66` BN; vượt `luna16/baseline_resunetpp` `+3.86 điểm %`, `p_Holm = 9.67e-08`, thắng `53/66` BN).
2. **Kiểm tra luật hòa `< 1 điểm %`**: ứng viên đứng thứ 2 (`lidc/pcam_dice`, 62.45%, cũng có PAM) kém `1.83 điểm %`; ứng viên nhanh không có PAM tốt nhất (`lidc/baseline_resunetpp`, 61.65%) kém **`2.63 điểm % > 1 điểm %`** → luật hòa **không kích hoạt**. *(Ghi chú tham khảo: nếu chỉ xét riêng 16 run chính của bài báo thì `lidc/baseline_resunetpp` 61.65% sẽ kích hoạt luật hòa `< 1 điểm %` trước `lidc/pcam_dice` 62.45%, Δ = 0.80 điểm %, nhanh gấp 3,9×; các bundle này được giữ ở `stage: candidate` để phục vụ diễn tập vòng đời mô hình Phase 14.)*
3. **Kiểm tra SLO**: tại `MAX_BATCH = 1`, mô hình đạt SLO chuẩn `11.4` (**12.00–12.15 s ≤ 15 s** cho ca 40 lát, RAM đỉnh **367 MiB ≤ 3072 MiB**). Trong lượt chạy `11.5 click_eval` trên 66 BN NSCLC, thời gian trung bình là **8.19–8.60 s/ca**, còn `p95 = 15.39–16.25 s` bị đội nhẹ do đồng thời chạy kiểm thử `11-R1` trên cùng CPU ở các ca đầu (`R01-003..006`) và 2 ca lát mỏng `0.625 mm` vượt quá 40 lát (`R01-006`, `R01-024`) — cần đo chốt lại p95 trên máy đích ở trạng thái rảnh tại `CP-13B` (§13.6).

---

## 3. Tóm tắt hiệu năng đã kiểm chứng

### 3.1 Kiểm định patch-level (Phase 8–10, nguồn `eval/`)
- **Nội bộ LUNA16 (`eval_test_last`, `n_patients = 94`)**: Dice BN = **84.23%**, Dice patch = **83.80%**, Dice gộp = **87.66%**.
- **Ngoại viện NSCLC-Radiogenomics (`eval_ext-nsclc_last`, `n_patients = 66`, 1.073 patch)**: Dice BN = **64.28% [60.80, 67.73]**, Dice patch = **64.24 ± 28.38%**, Dice gộp = **76.14%**, `Pred/GT = 0.673`, rỗng = **3.3%**.

### 3.2 Đánh giá kịch bản người dùng click → mặt nạ 3D (`11.5`, nguồn `reports/external/click_eval.md`)
66 BN NSCLC đọc trực tiếp từ DICOM gốc (`seed = 2024`, 10.000 mẫu bootstrap theo BN):

| Chỉ số | `jitter 0 px` | `jitter 3 px` | `jitter 6 px` |
|---|---|---|---|
| Dice 3D (%) | **71.4 [67.9, 74.7]** | **71.3 [67.8, 74.6]** | **71.3 [67.8, 74.6]** |
| IoU 3D (%) | 57.3 [53.3, 61.3] | 57.2 [53.1, 61.1] | 57.2 [53.1, 61.0] |
| Sai số thể tích tương đối (%) | −25.3 [−32.9, −16.6] | −25.2 [−32.7, −16.6] | −25.2 [−33.0, −15.8] |
| Sai số đường kính 2D max (mm) | −2.72 [−3.4, −2.0] | −2.78 [−3.4, −2.1] | −2.75 [−3.4, −2.1] |
| `|Δz_min|` / `|Δz_max|` (lát) | 1.82 / 1.86 | 1.89 / 1.84 | 2.02 / 1.85 |
| Tỷ lệ thất bại (%) | **0.0 [0.0, 0.0]** | **0.0 [0.0, 0.0]** | **0.0 [0.0, 0.0]** |
| Ca có lát dương tính giả (%) | 53.0 [40.9, 65.2] | 52.0 [40.9, 63.1] | 49.5 [38.4, 60.6] |
| Giây / ca trung bình / p95 (CPU) | 8.19 / 15.74 | 8.47 / 15.39 | 8.60 / 16.25 |

---

## 4. Miền áp dụng & Hạn chế bắt buộc lưu ý

- **Miền đã kiểm định (`domain`)**: CT ngực axial đều lát, độ dày & khoảng cách lát `≤ 2.5 mm`, spacing trong mặt phẳng `0.617–0.977 mm`, nốt đơn độc đường kính 2D `≤ 30 mm` lọt khung `64×64`. Ứng dụng tự gắn cờ cảnh báo khi ca tải lên nằm ngoài miền hoặc mặt nạ chạm biên patch.
- **Xu hướng phân đoạn thiếu (under-segmentation)**: thể tích trung bình thấp hơn nhãn vẽ tay `−25.3%` và đường kính 2D thấp hơn `−2.72 mm`, đặc biệt ở nốt kính mờ (GGO) hoặc sát màng phổi/thành ngực — vì vậy giao diện ứng dụng (Phase 12.5) cung cấp công cụ chỉnh sửa thủ công (Brush/Eraser/Polygon) để người dùng tinh chỉnh từ lõi AI.
- **Hạn chế tập kiểm định ngoại viện**: chỉ 1 trung tâm (Stanford `R01`), nhãn do 1 người vẽ bán tự động (khác định nghĩa đồng thuận 4 bác sĩ ở LIDC/LUNA16), đã loại khối u `> 30 mm` hoặc vượt khung `64×64`, và 34/66 ca không có thông tin thuốc cản quang.
- **Số đo hình học**: thể tích và đường kính tính từ mặt nạ là phép đo bảo toàn hình học tái lập được (`measure_version = 1`), không phải phép đo đã kiểm định lâm sàng (không thay thế RECIST / Fleischner / Lung-RADS).
