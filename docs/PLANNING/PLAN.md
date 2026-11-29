# PLAN — Lộ trình tổng thể phục dựng CAAF-ResUNet (Niên luận ngành KHMT — CT208E)

| Mục | Giá trị |
|---|---|
| Đề tài | Phục dựng & Kiểm chứng mô hình **CAAF-ResUNet** (*Medicina* 2025, 61, 1126) cho phân đoạn nốt phổi trên ảnh CT (LUNA16 & LIDC-IDRI) |
| Học phần | Niên luận ngành Khoa học máy tính (`CT208E`) — Trường CNTT&TT, Đại học Cần Thơ |
| Đặc tả kỹ thuật | `docs/PLANNING/SPECS.md` (**v3.0** — ánh xạ 1-1 theo từng Phase + Phụ lục A, B, C) |
| Sổ điểm mù kỹ thuật | `docs/PLANNING/OPEN_ISSUES.md` (**v3.0** — gồm `A*–G*` và **9 điểm mù mới `N1–N9`**) |
| Phiên bản | **v3.0 — 2026-11-29** (cập nhật theo đúng trạng thái mã nguồn thực tế, cấu hình máy Local `i3-1005G1 / 20GB RAM / SSD+HDD`, ngân sách **160 Colab Pro Compute Units**, chuẩn `tqdm + ETA`, hệ thống Cổng Checkpoint và phân công `Claude Code` / `Gemini` / `Sinh viên`) |

---

## 1. Kiểm kê hiện trạng dự án (Baseline Audit trước khi vào bước dữ liệu)

Khác với bản kế hoạch cũ cách đây 1 tuần (viết khi kho mã mới chỉ là khung trống), hiện trạng thực tế của kho mã nguồn tại ổ SSD `E:\COMPUTER SCIENCE\NAM4_HK1_(2026-2027)\CT208E\MV_CAAFNet` như sau:

| Hạng mục | Trạng thái hiện tại | Đánh giá mức độ hoàn thiện |
|---|---|---|
| **Môi trường Local & Git** | `.venv` Python `3.12.10` trên SSD `E:\`, đã tách `requirements-{local,colab}.txt`, có `configs/paths.yaml`, push GitHub private | **95%** — rất sạch; đã tách khỏi đồng bộ tự động Google Drive Desktop |
| **Mã nguồn lõi (`src/`)** | Đã viết đầy đủ `utils.py`, `models/*`, `losses/*`, `metrics.py`, `data/*`, `train.py`, `evaluate.py`, `stats_test.py`, `report.py`, `visualize.py` (~4.200 dòng Python, tiếng Việt chuẩn) | **92%** — kiến trúc phần mềm rất tốt; cần bổ sung gói **Hardening Phase 0B** (`tqdm + ETA`, lấp điểm mù `N1–N9`, `caaf_dice.yaml`) |
| **Kiểm thử tự động (`tests/`)** | 12 tệp kiểm thử (`306 passed, 25 skipped` trên Local `.venv`, gồm cả hợp đồng AST `test_notebooks_contract.py`) | **95%** — 25 bài test `torch` đang skip trên Local sẽ được chạy nghiệm thu trên Colab GPU |
| **5 Colab Notebooks** | Đã có `00`, `01`, `10`, `11`, `12` tại `notebooks/` + `Unzipping_datasets.ipynb` | **88%** — cần đổi metadata GPU mặc định từ `A100 High-RAM` sang `L4/T4 Standard` và gắn cơ chế tự ngắt phiên tránh đốt oan Compute Units |
| **Dữ liệu & Thực nghiệm** | Bản gốc nằm tại `D:\GG_1\...\DATASET\{LIDC-IDRI, LUNA16}` (233 GB) và bản nén trên Google Drive. **Chưa chạy Index, Preprocess, Split, Pack `.h5`, Train, Eval** | **0% chạy thực tế** — bắt đầu thực thi ngay sau khi hoàn tất **Phase 0B** |

---

## 2. Chiến lược Nền tảng & Dự toán Ngân sách `160 Colab Compute Units`

### 2.1 Nguyên tắc chọn nền tảng tối ưu theo đặc thù phần cứng

1. **Tại sao xử lý dữ liệu thô (Phase 1 & Phase 5) nên ưu tiên chạy trên Máy Local (`D:\` HDD $\to$ `E:\` SSD) thay vì Google Drive FUSE?**
   - `LIDC-IDRI` có **267.852 tệp nhỏ (< 1 MB)**. Giải nén và đọc 267.852 tệp qua Google Drive FUSE trên Colab mất **6–15+ giờ**, rất dễ dính lỗi `Input/output error` (khóa quota Drive 24h) và tiêu tốn vô ích 15–30 Compute Units.
   - Trong khi đó, dữ liệu gốc **đã nằm sẵn trên ổ `D:\` của máy bạn** (quét toàn bộ cây thư mục chỉ mất 82 giây). Tiền xử lý thực chất chỉ là đọc tuần tự từng ca CT vào RAM (mỗi ca ~200 MB, quá nhẹ so với **20 GB RAM** hiện có) + cắt mảng 2D bằng NumPy/SciPy. Chỉ cần giới hạn `--workers 2` (để đầu đọc cơ học HDD 5200rpm không bị giật seek) và ghi đầu ra `.h5` sang SSD `E:\`, máy `i3-1005G1` hoàn thành trọn vẹn với **chi phí = 0,0 Compute Units**! Tổng dung lượng toàn bộ các tệp `.h5` sau đóng gói của cả 2 bộ dữ liệu chỉ nặng **~500 – 600 MB**, upload lên Google Drive trong **2–3 phút**!
   - *(Phương án dự phòng Colab SSD-Batch vẫn được đặc tả đầy đủ trong `SPECS.md` §5.8 nếu bạn muốn chạy trên Colab CPU mà không chạm vào Drive FUSE).*

2. **Tại sao Huấn luyện (Phase 6 → Phase 9) nên chọn GPU `L4` (hoặc `T4 + AMP`) ở chế độ `Standard RAM`, TUYỆT ĐỐI tránh `A100 High-RAM`?**
   - Đầu vào của `CAAF-ResUNet` là patch nhỏ `64×64` (~6,6M tham số), toàn bộ `.h5` nạp vào RAM chỉ tốn **~0,5 GB RAM**, và `batch_size = 16` chỉ chiếm **~2,5 – 3,5 GB VRAM** $\Rightarrow$ bật `High-RAM` không tăng thêm tốc độ nhưng tốn thêm Compute Units mỗi giờ.
   - Với batch nhỏ `16 × 1 × 64 × 64` kèm bước tính `pred_edt` trên CPU (~2,5–3,5 ms/batch), GPU `A100` (~5,5–6,5 units/giờ) bị nghẽn bởi điều phối CPU/Python nên chỉ nhanh hơn `L4` (~1,8–2,2 units/giờ) khoảng `1,3–1,5×` nhưng **đốt Compute Units gấp `~3×`**! Do đó, **`L4 Standard RAM`** là lựa chọn số 1 (và **`T4 Standard RAM` bật `--amp`** là lựa chọn số 2 cực kỳ tiết kiệm khi Colab hết L4).

### 2.2 Bảng dự toán Thời gian & Compute Units cho toàn bộ dự án

| Giai đoạn | Nội dung thực hiện | Nền tảng tối ưu | Thời gian ước tính | Tiêu thụ Compute Units | Số dư còn lại (từ 160) |
|---|---|---|---|---:|---:|
| **Phase 0B** | Nâng cấp code: gắn `tqdm + ETA`, lấp 9 điểm mù `N1–N9`, thêm `caaf_dice.yaml`, chạy `pytest` local | **Local SSD `E:\`** (CPU i3) | 45 – 60 phút | **0,0** | **160,0** |
| **Phase 1** | Lập chỉ mục `build_index` + Khảo sát phân bố LIDC/LUNA16 + Kiểm tra chồng ảnh 5 scan & chốt `data.yaml` | **Local** (`D:\` $\to$ `E:\`, `--workers 2`) *(Dự phòng: Colab CPU)* | 15 – 25 phút | **0,0** *(hoặc ~0,3)* | **160,0** |
| **Phase 5A** | Tiền xử lý **LUNA16** (601 scan dương tính) + `make_splits` + `pack_h5` $\to$ upload ~200 MB `.h5` lên Drive | **Local** (`D:\` $\to$ `E:\`, `--workers 2`) | 25 – 40 phút | **0,0** | **160,0** |
| **Phase 6** | Chạy `pytest` đầy đủ (cả 25 test `torch`) + Đo tham số/VRAM/EDT + Smoke test 11 configs + Overfit 1 batch + Test `--resume` | **Colab GPU `T4` / `L4`** (Standard RAM) | 25 – 35 phút | **~1,0** | **159,0** |
| **Phase 7** | **2 Run kiểm chứng Cổng quyết định** trên LUNA16 (100 epoch/run): `baseline_resunetpp` & `caaf_hausdorff` + Eval | **Colab GPU `L4`** (Standard RAM) | 35 – 45 phút | **~1,5** | **157,5** |
| **Phase 8A** | **Hoàn tất trọn bộ LUNA16** (10 run × 100 epoch: `caaf_{sobel,laplacian,dice}`, `pcam_{sobel,laplacian,hausdorff,dice}`, `pa`, `ca` + 2 seeds phụ `s7, s123`) | **Colab GPU `L4`** (`RUN_QUEUE` + tự ngắt runtime) | 2,8 – 3,5 giờ | **~6,5** | **151,0** |
| **Phase 5B** | Tiền xử lý **LIDC-IDRI** (~883 scan có SEG) + `make_splits` + `pack_h5` $\to$ upload ~320 MB `.h5` lên Drive | **Local** (`D:\` $\to$ `E:\`, `--workers 2`, chạy nền có `_DONE`) *(hoặc Colab SSD-Batch)* | 1,5 – 2,5 giờ *(hoặc 25p Colab)* | **0,0** *(hoặc ~1,5)* | **151,0** |
| **Phase 8B** | **Hoàn tất bộ LIDC-IDRI** (5 run chính: `caaf_{hausdorff,sobel,laplacian,dice}`, `pcam_dice` + 3 run tùy chọn Table 6 `pcam_{sobel,laplacian,hausdorff}` = 8 run × 100 epoch) | **Colab GPU `L4`** (`RUN_QUEUE` + tự ngắt runtime) | 3,5 – 4,5 giờ | **~8,5** | **142,5** |
| **Phase 8C** | *(Tùy chọn)* **Thử nghiệm độ nhạy `S2, S3, S1, S6`** trên LUNA16 để viết sâu chương Bàn luận Niên luận | **Colab GPU `L4`** | 1,0 – 1,3 giờ | **~2,5** | **140,0** |
| **Phase 9** | Evaluate toàn bộ (`last` + `best`), Paired t-test, xuất bảng Table 5–7, vẽ Figure 2, Figure 3, lọc C1–C5 vẽ Diffmap + Grad-CAM 3 tầng | **Colab GPU `T4` / `L4`** | 30 – 45 phút | **~1,2** | **138,8** |
| **Dự phòng** | Hao hụt khởi tạo phiên / chạy lại nếu điều chỉnh siêu tham số (~25% biên an toàn) | Colab Pro | — | **~5,2** | **~133,6** |
| **TỔNG KẾT** | **Phục dựng hoàn chỉnh 100% bài báo trên cả 2 bộ dữ liệu + Ablation mở rộng** | **Hybrid Local + Colab L4** | **~11 – 14 giờ máy** | **~21 – 26,5 Units** | **Còn dư > 133 Units!** |

---

## 3. Phân công Nhiệm vụ Đa tác tử (`Claude Code` vs `Gemini` vs `Sinh viên`)

Để tận dụng tối đa gói công cụ bạn đang có, dự án áp dụng mô hình **3 vai trò chuyên môn hóa**:

| Vai trò | Công cụ / Con người | Thế mạnh cốt lõi & Trách nhiệm chính |
|---|---|---|
| **Kiến trúc sư & Kiểm toán khoa học (`GEMINI`)** | **Gemini AI Pro** (trong Antigravity) | Ngữ cảnh rộng + đọc trực tiếp ảnh y khoa/đồ thị: (1) Thiết kế & duy trì `PLAN.md`, `SPECS.md`, `OPEN_ISSUES.md`; (2) Duyệt **Cổng Checkpoint (`CP`)** qua log & ảnh trực quan (kiểm tra mask chồng lát CT ở `CP-1`, lưới 32 patch ở `CP-5`, đường cong hội tụ & trọng số `w1/w2` ở `CP-7`, Grad-CAM & bảng thống kê ở `CP-9`); (3) Chẩn đoán nguyên nhân toán học nếu kết quả lệch và hỗ trợ viết thuyết minh Niên luận. |
| **Kỹ sư Thực thi Mã nguồn & Kiểm thử (`CLAUDE`)** | **Claude Code Pro** (Opus) | Chỉnh sửa đa tệp chính xác, tuân thủ chặt `CLAUDE.md` và hợp đồng AST: (1) Thực thi trọn gói **Phase 0B** (gắn `tqdm + ETA` đồng bộ, cập nhật `bidir_soft`, `caaf_dice.yaml`, `center_mode`, `drop_last`, `scheduler`, auto-disconnect notebook); (2) Viết & chạy `pytest` đảm bảo 0 lỗi hồi quy; (3) Sửa bug cục bộ nhanh nếu phát sinh lỗi runtime trên Colab. |
| **Chủ nhiệm Đề tài & Vận hành Thực nghiệm (`SINH VIÊN`)** | **Bạn (User)** | Điều phối trung tâm & kiểm chứng thực địa: (1) Quản lý `git commit / push`, `GH_TOKEN`, theo dõi số dư Compute Units; (2) Khởi chạy các lệnh tiền xử lý Local (`D:\` $\to$ `E:\`), upload `.h5` (~550 MB) lên Google Drive; (3) Vận hành Colab Notebooks (`10`, `11`, `12`) trên GPU `L4/T4`, dán kết quả tại mỗi Cổng `CP` cho `GEMINI` kiểm toán, chọn ca lâm sàng tiêu biểu `C1–C5` và viết báo cáo cuối kỳ. |

---

## 4. Kế hoạch chi tiết từng Giai đoạn & Hệ thống Cổng Checkpoint (`CP`)

### Phase 0B — Cứng hóa Mã nguồn, Tích hợp Điểm mù `N1–N9` & Thanh tiến trình `tqdm + ETA` (Local)

> **Mục tiêu**: Hoàn thiện 100% các nâng cấp kỹ thuật v3.0 trên máy Local trước khi chạm vào dữ liệu thật, đảm bảo mọi lệnh chạy đều có thanh tiến trình + đồng hồ ước lượng thời gian hoàn thành (ETA) và bảo vệ ngân sách Colab.

| Mã việc | Nội dung công việc chi tiết | Phụ trách | Nền tảng | Ước tính |
|---|---|---|---|---|
| **0B.1** | Tạo `configs/caaf_dice.yaml` (`caaf_resunet + adaptive + dice` — giải quyết **`N1`**); cập nhật `T7_CONFIGS` trong `src/report.py` và danh sách config trong `tests/test_shapes.py`. | `CLAUDE` | Local | 10 phút |
| **0B.2** | Cập nhật `configs/base.yaml`: đổi mặc định `loss.hausdorff_mode: bidir_soft` (**`N2`**), thêm `model.shortcut_kernel: 3` (**`N4`**) và `train.progress_bar: true`; cập nhật `src/models/blocks.py` nhận `shortcut_kernel ∈ {1, 3}` và `src/train.py` nhận thêm `scheduler.name ∈ {"steplr", "plateau", "cosine"}` (**`N3`**). | `CLAUDE` | Local | 15 phút |
| **0B.3** | Cập nhật `configs/data.yaml` & `src/data/preprocess_lidc.py`: thêm `common.center_mode: "3d"` (`"3d" \| "2d"`, **`N6`**) và `lidc.diameter_metric: "3d"` (`"3d" \| "2d"`, **`N7`**); cập nhật `src/data/dataset.py::make_loaders` bật `drop_last` an toàn khi `len(train_ds) % batch_size == 1` (**`N8`**). | `CLAUDE` | Local | 15 phút |
| **0B.4** | **Chuẩn hóa `tqdm + ETA` toàn hệ thống (`SPECS` §0.4)**: gắn thanh tiến trình có tốc độ & ETA vào (a) quét `.mhd` trong `build_index.py`, (b) `merge_by_scan` trong `preprocess_lidc.py`, (c) vòng lặp EDT & sao chép file kèm MB/s trong `pack_h5.py`, (d) batch bar gọn (`leave=False`, `mininterval=2.0`) + **Rolling Epoch ETA** (`ETA còn XXp YYs`) trong `train.py`, (e) `predict` trong `evaluate.py`, (f) `plot_gradcam` trong `visualize.py`. | `CLAUDE` | Local | 20 phút |
| **0B.5** | Bổ sung script nhẹ `tools/local_survey_and_prep.py` (hoặc tài liệu lệnh chuẩn trong `CLAUDE.md`) để chạy khảo sát Phase 1 trực tiếp trên Local (`D:\` $\to$ `E:\`) xuất ra cùng bộ báo cáo & ảnh như `00_colab_data_survey.ipynb`. | `CLAUDE` | Local | 15 phút |
| **0B.6** | Tối ưu 5 Notebooks (`notebooks/*.ipynb`): đổi metadata `"gpuType"` từ `"A100"`/`"hm"` sang `"L4"` Standard RAM (**`N9`**), thêm hiển thị thời gian + tốc độ copy `.h5` và cell cuối tự động `drive.flush_and_unmount()` + `runtime.unassign()` (bật/tắt qua biến an toàn mà vẫn giữ nguyên hợp đồng `test_notebooks_contract.py` / cập nhật đồng bộ Phụ lục B nếu thêm biến). | `CLAUDE` | Local | 15 phút |
| **0B.7** | Cập nhật `CLAUDE.md` đồng bộ v3.0; viết bổ sung unit tests cho `bidir_soft` mặc định, `caaf_dice`, `center_mode`, `drop_last`, `scheduler`; chạy `.venv\Scripts\pytest.exe -q`. | `CLAUDE` $\to$ `GEMINI` review | Local | 10 phút |
| **0B.8** | Kiểm tra `git diff`, commit và `git push origin main`. | `SINH VIÊN` | Local | 5 phút |

- **Cổng kiểm soát `CP-0B` (Bắt buộc vượt qua trước Phase 1)**:
  - **Tiêu chí ĐẠT**: Toàn bộ `pytest -q` trên Local xanh 100% (> 315 passed, 0 failed); đủ 11 tệp config thực nghiệm; chạy thử `--help` của cả 10 CLI script sạch lỗi.
  - **Người duyệt**: `GEMINI` kiểm tra diff cấu hình + `SINH VIÊN` xác nhận push GitHub thành công.

---

### Phase 1 — Lập chỉ mục & Khảo sát dữ liệu thực địa (`build_index` + Survey Gate)

> **Mục tiêu**: Quét header một lần duy nhất cho cả hai bộ dữ liệu, đo đạc thực nghiệm các điểm mù `N1, N6, N7, B3–B17` và chốt cứng `configs/data.yaml`.
> **Nền tảng khuyến nghị**: **Máy Local** đọc từ `D:\GG_1\COMPUTER SCIENCE\NAM4_HK1_(2026-2027)\CT208E\DATASET\{LIDC-IDRI, LUNA16}`, xuất chỉ mục vào `E:\...\MV_CAAFNet\data\index`, tốn **0 Compute Units** (~15–25 phút). *(Nhánh phụ: `00_colab_data_survey.ipynb` trên Colab CPU nếu đã giải nén sẵn trên Drive).*

| Mã việc | Nội dung công việc chi tiết | Phụ trách | Nền tảng | Ước tính |
|---|---|---|---|---|
| **1.1** | Chạy `python -m src.data.build_index` với `--workers 2` trỏ vào `D:\GG_1\...\DATASET\{LIDC-IDRI, LUNA16}` $\to$ sinh `ct_scans.csv`, `seg_index.csv`, `luna16_scans.csv`, `index_summary.json` (có thanh `tqdm` + ETA). | `SINH VIÊN` | Local (0 unit) | 5 – 8 phút |
| **1.2** | Chạy khảo sát định lượng: (a) Kiểm tra 1.018 CT scan LIDC, 888 scan / 1.186 nốt LUNA16, 0 lỗi `ref_in_patient_ct`; (b) Bảng đếm lát LIDC theo `min_readers ∈ {1..4}` × `min_mask_area_px ∈ {1,5,10}` × `min_diameter_mm ∈ {0.0, 3.0}` (**`N7`**); (c) Tỉ lệ khớp 1-1 `annotations.csv` của LUNA16 và đối chiếu số lượng patch LUNA16 chuẩn vs toàn bộ SEG (**`N1`**). | `SINH VIÊN` | Local (0 unit) | 8 – 12 phút |
| **1.3** | Xuất ảnh chồng mask consensus lên lát `.mhd` cho **5 scan LUNA16** (ưu tiên scan có `Direction != I`), kèm histogram HU trong mask của 50 scan mẫu (`B9`), phân bố `PixelSpacing` (`B10`), độ lệch tâm `3d vs 2d` (**`N6`**) và tỉ lệ `touches_border` (`B17`). | `SINH VIÊN` | Local (0 unit) | 5 phút |
| **1.4** | Gửi `index_summary.json`, bảng thống kê và 5 ảnh chồng mask cho `GEMINI` kiểm toán; chốt các khóa cuối cùng vào `configs/data.yaml`, cập nhật trạng thái `🟡 → ✅` trong `OPEN_ISSUES.md`, commit + push + upload thư mục nhẹ `data/index/` (~3 MB) lên Google Drive. | `GEMINI` + `SINH VIÊN` | Local $\to$ Drive | 10 phút |

- **Cổng kiểm soát `CP-1` (Data Decision Gate)**:
  - **Tiêu chí ĐẠT**:
    1. `luna16`: đủ `888` scan, `1.186` nốt, tỉ lệ khớp 1-1 với `DICOM-SEG` **$\ge 95\%$**; 5 ảnh chồng mask trùng khít hoàn toàn với nốt thật trên ảnh CT (không lật/lệch trục).
    2. `lidc`: đủ `1.018` scan; chọn được tổ hợp `(min_readers, min_diameter_mm, min_mask_area_px)` hợp lý và giải trình rõ số lượng mẫu.
    3. Chốt dứt điểm `hu_window`, `resample_mm`, `center_mode`, `include_other_nodules` trong `configs/data.yaml`.
  - **Xử lý nếu KHÔNG ĐẠT**: Nếu phát hiện bất kỳ scan nào có `Direction != I` bị lệch mask trên ảnh chồng $\to$ giao `CLAUDE` kiểm tra lại phép biến đổi `world_to_voxel_batch` trước khi qua Phase 5.

---

### Phase 5A — Tiền xử lý, Chia tập & Đóng gói `.h5` cho **LUNA16** (Ưu tiên số 1)

> **Chiến lược cuốn chiếu thông minh**: Làm xong trọn vẹn dữ liệu **LUNA16** trước để kiểm chứng toàn bộ luồng GPU (Phase 6 $\to$ Phase 7 $\to$ Phase 8A) trước khi dành 2 giờ xử lý bộ lớn LIDC-IDRI!

| Mã việc | Nội dung công việc chi tiết | Phụ trách | Nền tảng | Ước tính |
|---|---|---|---|---|
| **5A.1** | Chạy thử nháp `--limit 5` cho `preprocess_luna16` trên Local để xác nhận tốc độ đọc `.mhd` trên HDD `D:\`, định dạng output và thanh `tqdm` + ETA. | `SINH VIÊN` | Local (0 unit) | 2 phút |
| **5A.2** | Chạy toàn bộ `python -m src.data.preprocess_luna16` (`--workers 2`, đọc từ `D:\`, ghi `data/interim/luna16` trên SSD `E:\`, có `_DONE` resume). | `SINH VIÊN` | Local (0 unit) | 20 – 30 phút |
| **5A.3** | Chạy `make_splits` (`--mode patient`, đúng `1.200` test patches, `0%` rò rỉ bệnh nhân) và `pack_h5` $\to$ sinh `data/processed/luna16/{train,val,test}.h5` + `manifest.json` (SHA-256) + vẽ lưới kiểm tra **32 patch**. | `SINH VIÊN` | Local (0 unit) | 3 – 5 phút |
| **5A.4** | Kiểm toán lưới 32 patch & thống kê `luna16.json`; sau khi duyệt, upload thư mục `data/processed/luna16/` (~180–250 MB) lên Google Drive `DRIVE_ROOT/data/processed/luna16/`. | `GEMINI` duyệt $\to$ `SINH VIÊN` upload | Local $\to$ Drive | 5 phút |

- **Cổng kiểm soát `CP-5A`**:
  - **Tiêu chí ĐẠT**: `verify_manifest` báo SHA-256 `OK` 100%; `test.h5` có đúng `1.200` mẫu; `patient_overlap == {train_val: 0, train_test: 0, val_test: 0}`; trên lưới 32 patch, viền đỏ ôm sát nốt phổi, `dist == 0` bên trong mask, `image ∈ [0, 1]`.

---

### Phase 6 — Nghiệm thu Kiểm thử GPU, Smoke Test 11 Configs & Sanity Overfit (Colab GPU)

| Mã việc | Nội dung công việc chi tiết | Phụ trách | Nền tảng | Ước tính |
|---|---|---|---|---|
| **6.1** | Mở `10_colab_train.ipynb` trên **Colab GPU `T4` hoặc `L4` (Standard RAM)**: chạy `RUN_PYTEST = True` (nghiệm thu toàn bộ > 330 unit tests kể cả 25+ bài test `torch`) + `LOG_MODEL_PARAMS = True` (xuất `reports/model_params.md`, đo VRAM đỉnh batch 16 và tỷ trọng thời gian CPU EDT). | `SINH VIÊN` | Colab T4/L4 (**~0,3 unit**) | 8 – 10 phút |
| **6.2** | Chạy `SMOKE_ALL_CONFIGS = True` (`--max-batches 2 --epochs 2` + `evaluate` cho toàn bộ **11 configs**) và `OVERFIT_STEPS = 150` trên `caaf_hausdorff`. | `SINH VIÊN` | Colab T4/L4 (**~0,4 unit**) | 10 – 12 phút |
| **6.3** | Kiểm tra `--resume`: chạy thử 3 epoch ra thư mục nháp, ngắt cell, chạy lại với `--resume --epochs 5` xác nhận nối mượt từ epoch 4 và xóa thư mục nháp; chốt `batch_size` (`16` hoặc `32`) & `amp` dựa trên tốc độ giây/epoch thực tế. | `SINH VIÊN` + `GEMINI` | Colab T4/L4 (**~0,3 unit**) | 8 phút |

- **Cổng kiểm soát `CP-6` (Pipeline Readiness Gate)**:
  - **Tiêu chí ĐẠT**: 100% `pytest` pass trên GPU (0 failed, 0 skipped); cả 11 config chạy smoke + evaluate không lỗi; **Overfit 1 batch sau 150 bước đạt `Dice > 95%`**; VRAM đỉnh < 12 GB; tỷ trọng thời gian `BoundaryAwareLoss` (Hausdorff EDT) ghi nhận rõ ràng.
  - **Xử lý nếu KHÔNG ĐẠT**: Nếu Overfit 1 batch < 90% hoặc NaN $\to$ dừng tuyệt đối không train thật, gửi log cho `GEMINI` & `CLAUDE` kiểm tra luồng gradient / chuẩn hóa ảnh.

---

### Phase 7 — 2 Run Kiểm chứng Cổng Quyết định trên LUNA16 (Colab GPU `L4`)

| Mã việc | Nội dung công việc chi tiết | Phụ trách | Nền tảng | Ước tính |
|---|---|---|---|---|
| **7.1** | Huấn luyện đủ **100 epoch** cho 2 mốc neo trên LUNA16 (`seed=42`) qua `RUN_QUEUE`: (1) `baseline_resunetpp` và (2) `caaf_hausdorff` (`bidir_soft`). | `SINH VIÊN` | Colab `L4` (**~1,3 units**) | 35 – 40 phút |
| **7.2** | Chạy `11_colab_evaluate.ipynb` (`CKPTS = ["last", "best"]`) cho 2 run trên và gửi `train_log.csv` + `results.json` cho `GEMINI` phân tích. | `SINH VIÊN` $\to$ `GEMINI` | Colab `L4` (**~0,2 unit**) | 5 phút |

- **Cổng kiểm soát `CP-7` (Scientific Go/No-Go Gate — Quan trọng nhất trước khi chạy hàng loạt)**:
  - **Tiêu chí ĐẠT**:
    1. `caaf_hausdorff` vượt rõ rệt `baseline_resunetpp` về Dice (kỳ vọng bài báo: ~`90.88%` vs ~`83.89%`, chấp nhận biên dao động hợp lý `±3–4%` do khác cách chia tập không rò rỉ).
    2. Đường cong `train_loss` của `caaf_hausdorff` bắt đầu ở vùng `~1.5 – 2.5` và giảm đều về `~0.30 – 0.50` (khớp hình thái Figure 2c).
    3. Trọng số động `AAC` hội tụ bất đối xứng đúng quy luật bài báo: **`mean_w2 (CA) > mean_w1 (PA)`** (bài báo: `w2 ≈ 0.74, w1 ≈ 0.26`).
  - **Xử lý nếu KHÔNG ĐẠT**: Nếu `Dice` lệch > 5% hoặc `w1, w2` kẹt cứng ở `(0.5, 0.5)` $\to$ `GEMINI` phân tích `train_log.csv` (`d_pg`, `d_gp`, `empty_pred_frac`, `last` vs `best`), chỉ định thử nghiệm chẩn đoán mục tiêu trước khi mở khóa Phase 8.

---

### Phase 8A — Chạy Ma trận Thực nghiệm đầy đủ trên **LUNA16** (Colab GPU `L4`)

Chia làm **2 phiên `RUN_QUEUE` gọn gàng** (mỗi phiên ~1,5 – 1,8 giờ trên `L4`, tự ngắt runtime khi xong):

| Phiên | Danh sách Run trong `RUN_QUEUE` (`dataset="luna16"`, 100 epoch/run) | Phục vụ Bảng / Mục tiêu | Ước tính (`L4`) |
|---|---|---|---|
| **Phiên 8A.1** (5 runs) | `caaf_sobel_s42`, `caaf_laplacian_s42`, `pcam_sobel_s42`, `pcam_laplacian_s42`, `pcam_hausdorff_s42` | Hoàn tất toàn bộ **Table 5 & Table 6** trên LUNA16 | ~1,6 giờ (**~3,2 units**) |
| **Phiên 8A.2** (5 runs) | `pa_resunet_s42`, `ca_resunet_s42`, `pcam_dice_s42`, **`caaf_dice_s42`** (*mới — `N1`*), `caaf_hausdorff_s7`, `caaf_hausdorff_s123` *(tổng 6 runs nhẹ, phần lớn không tốn EDT)* | Hoàn tất **Table 7 mở rộng** + **Phương sai 3 Seeds (`s42, s7, s123`)** | ~1,6 giờ (**~3,3 units**) |

- **Cổng kiểm soát `CP-8A`**: Đủ **13 thư mục run chuẩn** trong `DRIVE_ROOT/experiments/luna16/`, mỗi thư mục đủ `100` dòng trong `train_log.csv`, có `last.pt` và `best.pt`, cùng mã `commit.txt` cố định.

---

### Phase 5B & Phase 8B — Mở rộng sang bộ dữ liệu đầy đủ **LIDC-IDRI**

| Mã việc | Nội dung công việc chi tiết | Phụ trách | Nền tảng | Ước tính |
|---|---|---|---|---|
| **5B.1** | Chạy `preprocess_lidc` (`--workers 2`, đọc từ `D:\`, ghi sang SSD `E:\`, có `_DONE` từng scan — có thể chia 2 lần bật máy nếu bận) + `make_splits` (`1.200` test, 0% rò rỉ) + `pack_h5` + kiểm tra lưới 32 patch + upload `data/processed/lidc/` (~320 MB) lên Drive. *(Nếu ổ `E:\` thiếu chỗ trống cho `interim`, đặt `--out-dir` tạm sang một thư mục trên `D:\` rồi `pack_h5` ra `E:\`).* | `SINH VIÊN` $\to$ `GEMINI` duyệt `CP-5B` | Local (**0,0 unit**) | 1,5 – 2,5 giờ |
| **8B.1** | **Phiên LIDC Chính (5 runs bắt buộc)**: `caaf_hausdorff_s42`, `caaf_sobel_s42`, `caaf_laplacian_s42`, `pcam_dice_s42`, `caaf_dice_s42` (100 epoch/run). | `SINH VIÊN` | Colab `L4` (**~5,2 units**) | ~2,5 giờ |
| **8B.2** | **Phiên LIDC Mở rộng (3 runs Table 6 trên LIDC — giải quyết mâu thuẫn `A10` của bài báo)**: `pcam_sobel_s42`, `pcam_laplacian_s42`, `pcam_hausdorff_s42`. *(Chỉ chạy khi số dư Compute Units > 50 — theo dự toán lúc này bạn vẫn còn ~145 units nên hoàn toàn dư sức chạy để báo cáo Niên luận dày dặn vượt trội!).* | `SINH VIÊN` | Colab `L4` (**~3,3 units**) | ~1,6 giờ |

- **Cổng kiểm soát `CP-8B`**: Đủ **5 (hoặc 8) run chuẩn** trên `experiments/lidc/`, không gộp chung hay train chéo với `luna16`.

---

### Phase 8C *(Tùy chọn có điều kiện)* — Phân tích Độ nhạy chuyên sâu (`S2, S3, S1, S6`)

> Điểm cộng lớn cho điểm **A+ Niên luận ngành KHMT**: Không chỉ dừng ở "chạy lại bài báo", mà chứng minh bằng số liệu tác động của các điểm mù kỹ thuật!

| Thử nghiệm | Lệnh / Tham số thực hiện (trên LUNA16) | Giá trị học thuật đem lại cho cuốn Niên luận | Chi phí (`L4`) |
|---|---|---|---|
| **S2** (`last` vs `best`) | Đánh giá cả `CKPTS = ["last", "best"]` ở `11_colab_evaluate.ipynb` | Đo mức độ overfitting ở epoch 100 khi không dùng early stopping | **~0,05 unit** |
| **S3** (`bidir_soft` vs `soft_pg_detach_gp`) | 1 run `caaf_hausdorff` với `EXTRA_SET = ["loss.hausdorff_mode=soft_pg_detach_gp"]` | Chứng minh thực nghiệm định lý đồng nhất nhị phân & hiệu quả giảm Miss Rate của đạo hàm chiều FN (**`N2`**) | **~0,6 unit** |
| **S1** (`patient` vs `slice` split) | Tạo `data/processed_s1_slice/luna16` (`--mode slice`) + 1 run `caaf_hausdorff` | Định lượng chính xác bao nhiêu % Dice bị thổi phồng nếu chia dữ liệu rò rỉ bệnh nhân (`B1`) | **~0,6 unit** |
| **S6** (`StepLR` vs `ReduceLROnPlateau`) | 1 run `caaf_hausdorff` với `EXTRA_SET = ["train.scheduler.name=plateau"]` | Kiểm chứng giả thuyết từ hình dạng bậc thang của Figure 2 (**`N3`**) | **~0,6 unit** |

---

### Phase 9 — Đánh giá Toàn diện, Kiểm định Thống kê, Hình ảnh & Hoàn thiện Báo cáo

| Mã việc | Nội dung công việc chi tiết | Phụ trách | Nền tảng | Ước tính |
|---|---|---|---|---|
| **9.1** | Chạy `11_colab_evaluate.ipynb` với `RUN_DIRS = "ALL"`, `CKPTS = ["last", "best"]` $\to$ sinh đầy đủ `per_patch_metrics.csv`, `results.json`, `preds.npz` cho mọi run. | `SINH VIÊN` | Colab `T4`/`L4` (**~0,5 unit**) | 15 phút |
| **9.2** | Chạy `12_colab_stats_figures.ipynb`: gọi `src.report --include-sensitivity` (xuất `compare_table{5,6,7}.md`, `seed_variance.md`, `sensitivity.md`), `src.stats_test` (paired t-test + Wilcoxon), lọc bán tự động 6 ca tiêu biểu tương đương `C1, C2, C3a, C3b, C4, C5` từ `patches.csv`, và gọi `src.visualize` xuất trọn bộ Figure 2 (`loss`), Figure 3 (`dotplot`), `diffmap` và `gradcam` trên cả 3 tầng `aaf1, aaf2, aaf3` + phân bố `weights`. | `SINH VIÊN` | Colab `T4`/`L4` (**~0,7 unit**) | 20 – 25 phút |
| **9.3** | Tải thư mục `DRIVE_ROOT/reports/` về máy Local `E:\...\MV_CAAFNet\reports\`; `GEMINI` kiểm toán chéo toàn bộ bảng số liệu, kiểm định thống kê và chất lượng hình ảnh trực quan. | `SINH VIÊN` + `GEMINI` | Local (0 unit) | 20 phút |
| **9.4** | Cập nhật hoàn chỉnh `README.md` (hướng dẫn tái lập đầu-cuối, bảng giả định `[P]/[A]/[F]`, kết quả đối chiếu Table 5–7, phân tích điểm mù `N1–N9`, giới hạn `MEF-PN35`) và đóng gói phục vụ viết quyển báo cáo Niên luận CT208E. | `CLAUDE` + `GEMINI` + `SINH VIÊN` | Local (0 unit) | 45 phút |

- **Cổng nghiệm thu cuối cùng `CP-9` (Final Acceptance Criteria)**:
  1. **Định tính khoa học**: (a) `Hausdorff ≥ Sobel > Laplacian` trên LUNA16; (b) `CAAF > PCAM tĩnh` với `p < 0.05` trên paired t-test 1.200 patch; (c) `mean_w2 > mean_w1` nhất quán (AAC ưu tiên chú ý kênh); (d) Chuỗi Ablation `ResUNet++ < PCAM < CAAF` rõ ràng.
  2. **Định lượng**: Sai lệch $\Delta$ so với bài báo được định lượng đầy đủ kèm giải thích khoa học thuyết phục (nhờ bộ thí nghiệm Ablation `caaf_dice` và độ nhạy `S1–S6`).
  3. **Kỹ thuật & Truy vết**: 100% kiểm thử xanh, 0% rò rỉ bệnh nhân ở các bảng chính, mọi con số trong báo cáo đều truy ngược được về `config_resolved.yaml`, `commit.txt` và `manifest.json` (SHA-256).

---

## 5. Sơ đồ Phụ thuộc & Quy trình Vận hành Chuẩn (SOP)

```mermaid
flowchart TD
    P0B["Phase 0B (Local - CLAUDE)<br/>tqdm+ETA, caaf_dice, bidir_soft,<br/>drop_last, notebook L4 + auto-unassign"] --> CP0B{"CP-0B:<br/>pytest xanh 100%?"}
    CP0B -->|Đạt| P1["Phase 1 (Local HDD->SSD - 0 unit)<br/>build_index + Khảo sát + 5 ảnh overlay"]
    P1 --> CP1{"CP-1 (GEMINI duyệt):<br/>Chốt configs/data.yaml"}
    CP1 -->|Đạt| P5A["Phase 5A (Local - 0 unit)<br/>Preprocess + Split + Pack LUNA16 (~200MB)"]
    P5A --> CP5A{"CP-5A:<br/>SHA-256 & 32 patches OK?"}
    CP5A -->|Upload .h5 lên Drive| P6["Phase 6 (Colab T4/L4 ~1.0u)<br/>Pytest Torch + Smoke 11 cfg + Overfit >95%"]
    P6 --> CP6{"CP-6:<br/>Overfit >95% & Resume OK?"}
    CP6 -->|Đạt| P7["Phase 7 (Colab L4 ~1.5u)<br/>2 Run kiểm chứng: baseline & caaf_hausdorff"]
    P7 --> CP7{"CP-7 (GEMINI duyệt):<br/>Hội tụ đúng & w2 > w1?"}
    CP7 -->|Đạt| P8A["Phase 8A (Colab L4 ~6.5u)<br/>11 Run còn lại trên LUNA16"]
    CP7 -->|Song song ở Local| P5B["Phase 5B (Local - 0 unit)<br/>Preprocess + Split + Pack LIDC (~320MB)"]
    P5B --> P8B["Phase 8B (Colab L4 ~8.5u)<br/>5-8 Run trên LIDC-IDRI"]
    P8A --> P8C["Phase 8C (Tùy chọn ~2.5u)<br/>Độ nhạy S2, S3, S1, S6"]
    P8B --> P9["Phase 9 (Colab T4/L4 ~1.2u)<br/>Evaluate ALL + Stats + Figures + Báo cáo"]
    P8C --> P9
```

### Quy tắc Vàng bảo vệ dữ liệu & 160 Compute Units hàng ngày
1. **Không bao giờ sửa code trực tiếp trên Colab**: Mọi thay đổi sửa ở Local SSD `E:\` $\to$ chạy `.venv\Scripts\pytest.exe -q` $\to$ `git commit && git push` $\to$ Colab tự `git pull`.
2. **Kiểm tra ổ SSD `E:\` trước khi chạy Local Preprocess**: Đảm bảo `E:\` còn trống tối thiểu **5 GB** cho LUNA16 và **8 GB** cho LIDC-IDRI (sau khi đóng gói `.h5` và upload lên Drive xong có thể xóa thư mục tạm `data/interim/` để giải phóng ngay SSD).
3. **Luôn kiểm tra loại Runtime trước khi bấm Run trên Colab**: Chọn **`L4 GPU` + TẮT `High-RAM`** (hoặc `T4 GPU` + `--amp`); luôn bật cờ tự ngắt phiên `runtime.unassign()` ở cuối `RUN_QUEUE` khi treo máy chạy dài hơn 30 phút.
4. **Đóng băng mã nguồn trong Phase 8**: Không tự ý sửa `src/models/` hay `src/losses/` giữa các run của cùng một bảng; nếu bắt buộc vá lỗi thì gắn git tag mới và chạy lại các run bị ảnh hưởng.
