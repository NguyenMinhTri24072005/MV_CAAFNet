# Benchmark CPU Detector `caafdet-luna16-scpm_baseline@1.0.0` (SPECS §15.4, `Z7`)

- Máy đo: **Intel(R) Core(TM) i3-1005G1 CPU @ 1.20GHz** (4 luồng logic), Windows-11-10.0.26100-SP0, Python 3.12.10; ONNX Runtime CPU `intra_op_num_threads = 4`, `inter_op_num_threads = 1`, `ORT_NUM_THREADS = 4`.
- Dữ liệu: DICOM gốc NSCLC-Radiogenomics (caafseg.io.read_dicom_dir) → coords_3d.preprocess_sitk_image — đo **trọn đường đọc DICOM gốc + tiền xử lý + suy luận** (không dùng `.npz` tiền xử lý sẵn).
- Ngưỡng vận hành `default_score_thresh = 0.36962890625` của bundle; nốt thật từ `data/detect_3d/nsclc/targets.csv` (tọa độ thế giới), trúng nếu `d ≤ max(r, 3 mm)`.
- Mỗi cấu hình chạy trong **một tiến trình riêng** (đỉnh RSS là cực đại trọn đời tiến trình).
- Tạo bằng `python -m src.detect.bench_cpu` (lần ghi cuối 2026-12-18T23:13:06).
- Phạm vi: số đo **full-scan thật** chỉ có ở mục 3: 2 ca DICOM NSCLC `R01-081`, `R01-094`, `sw_stride = 64`, `batch = 1`, arena ORT bật. Lệnh `sweep` 5 ca × `sw_stride ∈ {32, 48, 64}` × `batch ∈ {1, 2}` đã **dừng** vì CPU i3-1005G1 (1,2 GHz) quá chậm (~1,3–1,4 s/cửa sổ); mục 1 là micro-benchmark vài cửa sổ, mục 2 là **ngoại suy** từ số cửa sổ chính xác × ms/cửa sổ. Phép đo nặng nhiều ca (kèm FROC theo `sw_stride`) sẽ chạy trên Colab.

## 1. Micro-benchmark `batch` × CPU memory arena (vài cửa sổ `96³`)

Đầu vào N(0, 1) float32 (thời gian Conv3D không phụ thuộc nội dung); mỗi cấu hình 1 tiến trình con, 1 lượt khởi động + 2 cửa sổ tính giờ. **Số micro-benchmark (ONNX thuần), không phải full-scan.**

| `batch` | arena ORT | ms/cửa sổ | ms/lượt | khởi động ms | RSS sau nạp (MB) | RSS cuối (MB) | đỉnh RSS (MB) | tăng đỉnh khi suy luận (MB) |
|---:|---|---:|---|---:|---:|---:|---:|---:|
| 1 | bật | 1386.8 | 1400.5, 1373.0 | 1194.8 | 71.3 | 540.4 | 540.4 | +469.1 |
| 1 | tắt | 1310.2 | 1266.9, 1353.4 | 1623.3 | 71.2 | 79.0 | 301.7 | +230.5 |
| 2 | bật | 1764.0 | 3528.0 | 3526.4 | 71.5 | 1006.4 | 1006.4 | +934.9 |
| 2 | tắt | 3031.7 | 6063.5 | 6390.6 | 71.1 | 82.2 | 524.4 | +453.3 |

## 2. Bảng đánh đổi `sw_stride` (số cửa sổ chính xác × ms/cửa sổ)

Số cửa sổ tính đúng bằng `coords_3d.sliding_window_grid` trên hộp phổi của đường DICOM Phase 16. *ONNX ước lượng* = số cửa sổ × ms/cửa sổ micro (arena bật, như lần đo full-scan). *detect ước lượng* = số cửa sổ × (detect s / cửa sổ của lần **full-scan thật** cùng ca ở `sw_stride = 64`, `batch = 1`), gồm cả chuẩn hóa + giải mã đỉnh + Sphere NMS. Chỉ ô **in đậm** là số đo full-scan thật; mọi ô khác là ngoại suy. FROC/độ nhạy theo `sw_stride` 48/32 chưa đo trên CPU (để Colab).

| ca | `sw_stride` | hộp phổi 1 mm (đường DICOM) | cửa sổ | cửa sổ theo `scans.csv` | ONNX ước lượng s (bs1 / bs2) | detect ước lượng s | detect đo thật s (cửa sổ) |
|---|---:|---|---:|---:|---:|---:|---:|
| R01-081 | 64 | (269, 246, 316) | 80 | 60 | 110.9 / 141.1 | 135.6 | **135.59** (80) |
| R01-081 | 48 | (269, 246, 316) | 150 | 120 | 208.0 / 264.6 | 254.2 | — |
| R01-081 | 32 | (269, 246, 316) | 336 | 280 | 466.0 / 592.7 | 569.5 | — |
| R01-094 | 64 | (306, 382, 432) | 210 | 210 | 291.2 / 370.4 | 304.1 | **304.1** (210) |
| R01-094 | 48 | (306, 382, 432) | 336 | 336 | 466.0 / 592.7 | 486.6 | — |
| R01-094 | 32 | (306, 382, 432) | 960 | 960 | 1331.3 / 1693.4 | 1390.2 | — |

## 3. Tổng RAM 1 tiến trình nạp đồng thời `caafseg` + `caafdet` (`detect → segment`, cấu hình mặc định của bundle)

- `caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0` (sha256 `716df9ed7b7bb67a…`, `max_batch = 1`, 4 luồng) + `caafdet-luna16-scpm_baseline@1.0.0` (`sw_stride = 64`, `batch = 1`, 4 luồng, CPU memory arena Detector **bật**, giải phóng khối 1 mm sau detect: **không**).
- **Đỉnh RSS = 2758.2 MB** (2.69 GB) → **KHÔNG ĐẠT** ngưỡng `≤ 2,2 GB` (2.253 MB; trần 3 GB); commit riêng đỉnh (Windows) 3147.2 MB.

| ca | khối gốc | đọc DICOM s | tiền xử lý s | detect s | cửa sổ | segment s | click (z, y, x) | Top-1 là nốt | voxel mặt nạ |
|---|---|---:|---:|---:|---:|---:|---|---|---:|
| R01-081 | (450, 512, 512) | 7.21 | 1.35 | 135.59 | 80 | 9.41 | (295, 249, 419) | không | 1994 |
| R01-094 | (245, 512, 512) | 3.0 | 3.94 | 304.1 | 210 | 9.56 | (115, 246, 163) | có | 2410 |

| chặng | RSS hiện tại (MB) | đỉnh RSS tới chặng này (MB) |
|---|---:|---:|
| start | 76.7 | 76.7 |
| load_caafseg | 131.3 | 157.4 |
| load_caafdet | 146.1 | 157.4 |
| R01-081:read_dicom | 414.4 | 1763.8 |
| R01-081:detect | 920.2 | 1763.8 |
| R01-081:segment | 1315.7 | 2103.2 |
| R01-094:read_dicom | 1097.3 | 2103.2 |
| R01-094:detect | 1151.8 | 2758.2 |
| R01-094:segment | 1215.2 | 2758.2 |

### Chẩn đoán `r094_alone_default`

- `caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0` (sha256 `716df9ed7b7bb67a…`, `max_batch = 1`, 4 luồng) + `caafdet-luna16-scpm_baseline@1.0.0` (`sw_stride = 64`, `batch = 1`, 4 luồng, CPU memory arena Detector **bật**, giải phóng khối 1 mm sau detect: **không**).
- **Đỉnh RSS = 1970.4 MB** (1.92 GB) → **ĐẠT** ngưỡng `≤ 2,2 GB` (2.253 MB; trần 3 GB); commit riêng đỉnh (Windows) 2134.7 MB.

| ca | khối gốc | đọc DICOM s | tiền xử lý s | detect s | cửa sổ | segment s | click (z, y, x) | Top-1 là nốt | voxel mặt nạ |
|---|---|---:|---:|---:|---:|---:|---|---|---:|
| R01-094 | (245, 512, 512) | 2.97 | 2.71 | 361.24 | 210 | 9.96 | (115, 246, 163) | có | 2410 |

| chặng | RSS hiện tại (MB) | đỉnh RSS tới chặng này (MB) |
|---|---:|---:|
| start | 76.7 | 76.7 |
| load_caafseg | 132.8 | 158.5 |
| load_caafdet | 147.3 | 158.5 |
| R01-094:read_dicom | 309.2 | 1043.7 |
| R01-094:preprocess | 403.4 | 1970.4 |
| R01-094:detect | 866.9 | 1970.4 |
| R01-094:segment | 1214.0 | 1970.4 |

## 4. Nguyên nhân & khuyến nghị cấu hình ORT cho Phase 16 (`caafseg.detect`)

- **RAM 2 mô hình**: một tiến trình nạp `caafseg` + `caafdet`, chạy 2 ca nối tiếp (`R01-081` → `R01-094`) với cấu hình hiện tại (arena bật, không giải phóng khối 1 mm) có đỉnh **2.758,2 MB → KHÔNG ĐẠT** `≤ 2,2 GB` (vẫn < 3 GB theo RSS, nhưng commit riêng đỉnh 3.147,2 MB). Chạy riêng `R01-094` (ca lớn nhất) trong tiến trình mới: đỉnh **1.970,4 MB → ĐẠT**. Đỉnh rơi vào chặng đọc DICOM + tiền xử lý (khối gốc `int16` + khối resample + khối 1 mm cùng tồn tại); ở lần 2 ca, RSS còn lại sau ca 1 là 1.315,7 MB (khối 1 mm, Volume, vùng nhớ arena ORT chưa trả) nên đỉnh ca 2 chồng lên.
- **Arena ORT (micro, mục 1)**: bật arena giữ lại vùng nhớ Conv3D tạm và **tăng dần** theo số lượt chạy (RSS sau 3 cửa sổ `batch = 1`: 540,4 MB bật vs 79,0 MB tắt; `batch = 2`: 1.006,4 vs 82,2 MB). Đỉnh tăng thêm khi suy luận: `batch = 1` +230,5 MB (tắt) / +469,1 MB (bật); `batch = 2` +453,3 / +934,9 MB. Tốc độ `batch = 1` gần như không đổi (1.310,2 ms tắt vs 1.386,8 ms bật, trong mức nhiễu).
- **`batch = 2` không nhanh hơn** trên 4 luồng (1.764,0 ms/cửa sổ arena bật; 3.031,7 ms arena tắt — chỉ 1 lượt đo nên nhiễu lớn) mà gần gấp đôi RAM tạm → giữ `max_batch = 1`.
- **`sw_stride`**: số cửa sổ tăng ~1,6–1,9× ở 48 và ~4,2–4,6× ở 32 so với 64; trên máy này detect ước lượng 254–487 s/ca (48) và 570–1.390 s/ca (32) — không khả thi cho CPU. Giữ `sw_stride_cpu = 64` (mọi số FROC/CPM của bundle cũng đo ở 64).
- **Khuyến nghị cho Phase 16 (`caafseg.detect`)**: tạo phiên Detector với `enable_cpu_mem_arena = False`; **giải phóng khối 1 mm (`vol_hu`) và khối trung gian ngay sau `detect`** (trước `segment` và trước request kế tiếp). Hai biện pháp này nhắm đúng phần dư 1.315,7 MB giữa 2 ca và phần arena phình 230–470 MB; kỳ vọng đưa kịch bản nhiều ca về mức ~1,97 GB của 1 ca, nhưng **chưa được đo ở đây** — cần đo lại ở `CP-16` bằng `bench_cpu dual --no-arena --free-after-detect` trên 2 ca nối tiếp.
- **Lệch hộp phổi cần đối chiếu ở Phase 16 (`Z8`)**: `R01-081` qua đường DICOM Phase 16 (`caafseg.io.read_dicom_dir` → `preprocess_sitk_image`) cho hộp `(269, 246, 316)`, còn `preprocess_3d` (`scans.csv`) cho `(269, 202, 292)` → 80 vs 60 cửa sổ ở `sw_stride = 64`; `R01-094` trùng khớp. Không ảnh hưởng số FROC của bundle (đánh giá trên `.npz` của `preprocess_3d`), nhưng là khác biệt đầu vào giữa đường đánh giá và đường phục vụ.

## 5. Chốt `bundle.yaml.runtime`

- `sw_stride_cpu: 64`, `max_batch: 1` (đúng mặc định SPECS §15.4), `n_threads: 4` (`intra_op = 4`, `inter_op = 1`).
- Ghi vào `bundle.yaml.runtime` của **cả 2** bundle (`caafdet-luna16-scpm_baseline@1.0.0`, `caafdet-lidc-scpm_baseline@1.0.0` — cùng kiến trúc và cùng `model.onnx` kích thước, nên dùng chung số đo thời gian/RAM đo trên bundle LUNA16): `latency_ms` (micro, CPU thật 4 luồng) và `cpu_benchmark` (gồm `peak_rss_dual_mb = 2758.2` của kịch bản 2 ca nối tiếp — số xấu nhất đã đo — và `peak_rss_dual_single_case_mb = 1970.4`).
- Ngưỡng `≤ 2,2 GB` của `Z7`: **đạt cho 1 ca/tiến trình, chưa đạt cho 2 ca nối tiếp** với cấu hình ORT mặc định; biện pháp và phép đo kiểm chứng chuyển sang Phase 16 như trên.
