# PLAN — Lộ trình tổng thể phục dựng CAAF-ResUNet (Niên luận ngành KHMT — CT208E)

| Mục | Giá trị |
|---|---|
| Đề tài | Phục dựng & Kiểm chứng mô hình **CAAF-ResUNet** (*Medicina* 2025, 61, 1126) cho phân đoạn nốt phổi trên ảnh CT (LUNA16 & LIDC-IDRI) |
| Học phần | Niên luận ngành Khoa học máy tính (`CT208E`) — Trường CNTT&TT, Đại học Cần Thơ |
| Đặc tả kỹ thuật | `docs/PLANNING/SPECS.md` (**v3.2** — ánh xạ 1-1 theo từng Phase + Phụ lục A, B, C) |
| Sổ điểm mù kỹ thuật | `docs/PLANNING/OPEN_ISSUES.md` (**v3.0** — gồm `A*–G*` và **9 điểm mù mới `N1–N9`**) |
| Phiên bản | **v3.3 — 2026-11-30** (bổ sung **hệ thống Checklist `[ ]` / `[x]` toàn dự án** & **Quy chế bắt buộc Mô hình Review trực tiếp tick `[x]` sau khi Audit + xác nhận fix lỗi đạt 100%**; quản lý môi trường bằng **`uv 0.13.9`**; phân vai **`Gemini 4 Carbon / Neon / Hydrogen`** & **`Claude Opus 5.5 / Sonnet 5.5`** kèm **12 Prompt chuẩn copy-paste**) |

---

## 1. Kiểm kê Hiện trạng Dự án & Các Hạng mục Đã Hoàn thành (`[x]`)

Hiện trạng thực tế của kho mã nguồn tại ổ SSD `E:\COMPUTER SCIENCE\NAM4_HK1_(2026-2027)\CT208E\MV_CAAFNet`:

| Hạng mục | Trạng thái hiện tại | Đánh giá mức độ hoàn thiện |
|---|---|---|
| **Môi trường Local (`uv`) & Ổ đĩa** | Quản lý bằng **`uv 0.13.9`**, `.venv` CPython `3.12.10` trên SSD `E:\` (**trống > 70 GB**); dữ liệu gốc trên HDD `D:\` (**trống > 270 GB**). *(Lưu ý: `.venv` vừa tạo mới bằng `uv venv` hiện đang rỗng, cần chạy `uv pip install -r requirements-local.txt` ở bước `0B.0`)* | **95%** — chạy 1 lệnh `uv pip install` (~3 giây) là sẵn sàng; ổ đĩa **dư gấp > 15 lần** (Mục 2.3) |
| **Mã nguồn lõi (`src/`)** | Đã viết đầy đủ `utils.py`, `models/*`, `losses/*`, `metrics.py`, `data/*`, `train.py`, `evaluate.py`, `stats_test.py`, `report.py`, `visualize.py` (~4.200 dòng Python, tiếng Việt chuẩn) | **92%** — cần bổ sung gói **Hardening Phase 0B** (`tqdm + ETA`, lấp điểm mù `N1–N9`, `caaf_dice.yaml`) |
| **Kiểm thử tự động (`tests/`)** | 12 tệp kiểm thử (`306 passed, 25 skipped` trên Local `.venv`, gồm cả hợp đồng AST `test_notebooks_contract.py`) | **95%** — 25 bài test `torch` đang skip trên Local sẽ chạy nghiệm thu trên Colab GPU |
| **5 Colab Notebooks** | Đã có `00`, `01`, `10`, `11`, `12` tại `notebooks/` + `Unzipping_datasets.ipynb` | **88%** — cần đổi metadata GPU mặc định từ `A100 High-RAM` sang `L4/T4 Standard` và gắn cơ chế tự ngắt phiên tránh đốt oan Compute Units |
| **Dữ liệu & Thực nghiệm** | Bản gốc nằm tại `D:\GG_1\...\DATASET\{LIDC-IDRI, LUNA16}` (233 GB) và bản nén trên Google Drive. **Chưa chạy Index, Preprocess, Split, Pack `.h5`, Train, Eval** | **0% chạy thực tế** — bắt đầu thực thi ngay sau khi hoàn tất **Phase 0B** |

### ✅ Checklist Nền tảng Đã Hoàn thành trước đó (Baseline Completed)
- [x] **[Phase 0 — Hạ tầng cơ sở]** Thiết lập cấu trúc kho mã chuẩn Python, `pyproject.toml`, `requirements-local.txt`, `requirements-colab.txt`, `configs/paths.yaml`, `configs/base.yaml`, `configs/data.yaml` và 10 cấu hình thực nghiệm gốc.
- [x] **[Phase 2 — Khung mã nguồn lõi]** Hiện thực hóa kiến trúc `ResUNet++`, `PA`, `CA`, `PCAM`, `CAAF-ResUNet` (`blocks.py`, `attention.py`, `aaf.py`, `caaf_resunet.py`), bộ hàm mất mát biên (`sobel`, `laplacian`, `hausdorff_edt`, `boundary_loss`), `metrics.py`, `data/*`, `train.py`, `evaluate.py`, `stats_test.py`, `report.py`, `visualize.py`.
- [x] **[Kiểm thử cơ sở & Notebooks khung]** Xây dựng 12 tệp unit test (`306 passed, 25 skipped`) kèm hợp đồng `test_notebooks_contract.py` cho 5 Colab notebooks (`00`, `01`, `10`, `11`, `12`).
- [x] **[Kiểm toán Đặc tả & Điểm mù v3.0–v3.3]** Rà soát toàn diện bài báo gốc + bài tiền nhiệm [12], phát hiện & chốt phương án tối ưu cho **9 điểm mù mới `N1–N9`** trong `docs/PLANNING/OPEN_ISSUES.md` (v3.0), đồng bộ đặc tả `docs/PLANNING/SPECS.md` (v3.2) và lộ trình `docs/PLANNING/PLAN.md` (v3.3). *(Đã audit & ký nhận bởi: `Gemini 4 Carbon` — 2026-11-30)*.

---

## 2. Chiến lược Nền tảng, Ngân sách `160 Compute Units` & Dự toán Dung lượng Ổ đĩa

### 2.1 Nguyên tắc chọn nền tảng tối ưu theo đặc thù phần cứng

1. **Xử lý dữ liệu thô (Phase 1 & Phase 5) chạy trên Máy Local bằng `uv run` (`D:\` HDD đọc tuần tự $\to$ `E:\` SSD ghi kết quả)**:
   - `LIDC-IDRI` có **267.852 tệp nhỏ (< 1 MB)**. Đọc/giải nén trên Google Drive FUSE mất 6–15+ giờ, dễ dính lỗi `Input/output error` (khóa quota 24h) và lãng phí 15–30 Compute Units.
   - Đọc trực tiếp từ `D:\` với `--workers 2` (tránh giật seek trên HDD 5200rpm) trên laptop `i3-1005G1 + 20 GB RAM` và ghi thẳng toàn bộ `index`, `interim`, `processed (.h5)` lên ổ SSD `E:\` tốn **0,0 Compute Units**. Tổng sản phẩm `.h5` của cả 2 bộ chỉ nặng **~550 MB**, upload lên Drive trong 2–3 phút.
2. **Huấn luyện (Phase 6 → Phase 9) ưu tiên GPU `L4 Standard RAM` (hoặc `T4 Standard RAM` + `--amp`), tránh `A100 High-RAM`**:
   - Với patch nhỏ `64×64` (~6,6M tham số, VRAM ~3 GB, RAM < 1 GB) kèm `pred_edt` trên CPU (~3 ms/batch), `A100` (~5,8 units/giờ) chỉ nhanh hơn `L4` (~2,0 units/giờ) khoảng `1,4×` nhưng đốt Compute Units gấp `~3×`.

### 2.2 Bảng dự toán Thời gian & Compute Units cho toàn bộ dự án

| Giai đoạn | Nội dung thực hiện | Nền tảng tối ưu | Thời gian ước tính | Compute Units | Số dư (từ 160) |
|---|---|---|---|---:|---:|
| **Phase 0B** | Cứng hóa code: `tqdm + ETA`, lấp `N1–N9`, `caaf_dice.yaml`, unit tests mới | **Local SSD `E:\`** (`uv`) | 45 – 60 phút | **0,0** | **160,0** |
| **Phase 1** | `build_index` + Khảo sát LIDC/LUNA16 + 5 ảnh chồng mask & chốt `data.yaml` | **Local** (`D:\` $\to$ `E:\`) | 15 – 25 phút | **0,0** | **160,0** |
| **Phase 5A** | Tiền xử lý **LUNA16** + `make_splits` + `pack_h5` $\to$ up ~180 MB `.h5` lên Drive | **Local** (`D:\` $\to$ `E:\`) | 25 – 40 phút | **0,0** | **160,0** |
| **Phase 6** | `pytest` đầy đủ (cả 25 test `torch`) + Đo VRAM/EDT + Smoke 11 cfg + Overfit + Resume | **Colab `T4` / `L4`** Standard | 25 – 35 phút | **~1,0** | **159,0** |
| **Phase 7** | **2 Run kiểm chứng Cổng `CP-7`** trên LUNA16 (100 ep): `baseline` & `caaf_hausdorff` | **Colab `L4`** Standard | 35 – 45 phút | **~1,5** | **157,5** |
| **Phase 8A** | **Hoàn tất LUNA16** (11 run còn lại × 100 ep, gồm `caaf_dice` + 2 seeds phụ `s7, s123`) | **Colab `L4`** (`RUN_QUEUE`) | 2,8 – 3,5 giờ | **~6,5** | **151,0** |
| **Phase 5B** | Tiền xử lý **LIDC-IDRI** + `make_splits` + `pack_h5` $\to$ up ~350 MB `.h5` lên Drive | **Local** (`D:\` $\to$ `E:\`) | 1,5 – 2,5 giờ | **0,0** | **151,0** |
| **Phase 8B** | **Hoàn tất LIDC-IDRI** (5 run chính + 3 run Table 6 LIDC = 8 run × 100 ep) | **Colab `L4`** (`RUN_QUEUE`) | 3,5 – 4,5 giờ | **~8,5** | **142,5** |
| **Phase 8C** | *(Tùy chọn)* **Độ nhạy `S2, S3, S1, S6`** trên LUNA16 | **Colab `L4`** Standard | 1,0 – 1,3 giờ | **~2,5** | **140,0** |
| **Phase 9** | Evaluate `"ALL"`, Paired t-test, xuất Table 5–7, Figure 2–3, C1–C5 Diffmap + Grad-CAM | **Colab `T4` / `L4`** | 30 – 45 phút | **~1,2** | **138,8** |
| **Dự phòng** | Biên an toàn khởi tạo phiên / chạy lại nếu cần (~25%) | Colab Pro | — | **~5,2** | **~133,6** |
| **TỔNG** | **Phục dựng hoàn chỉnh 100% bài báo + Ablation mở rộng** | **Hybrid Local + L4** | **~11 – 14 giờ** | **~21 – 26,5** | **Dư > 133 Units** |

### 2.3 Dự toán Dung lượng Ổ đĩa (`E:\ > 70 GB SSD` và `D:\ > 270 GB HDD`)

Với thực tế **`E:\` còn trống > 70 GB (SSD)** và **`D:\` còn trống > 270 GB (HDD)**, không gian lưu trữ **dư dả tuyệt đối (chỉ dùng hết ~6,3% phần trống của ổ `E:\`)**:

| Thư mục / Dữ liệu sinh ra | Đặt tại ổ nào | Dung lượng thực tế | Ghi chú vận hành tối ưu |
|---|---|---:|---|
| `data/index/` (CSV + JSON + ảnh khảo sát Phase 1) | **SSD `E:\`** | **~0,02 GB** (~15 MB) | Rất nhẹ, giữ cố định trên `E:\` và copy lên Drive. |
| `data/interim/luna16/` (`by_scan/` + `patches_hu.npy` int16 + `masks.npy`) | **SSD `E:\`** | **~0,15 GB** (~150 MB) | **Giữ nguyên trên `E:\` (không xóa!)** để đóng gói lại `S1/S5` chỉ mất 15 giây. |
| `data/interim/lidc/` (`by_scan/` + `patches_hu.npy` int16 + `masks.npy`) | **SSD `E:\`** | **~0,32 GB** (~320 MB) | **Giữ nguyên trên `E:\` (không xóa!)** vì patch `64×64` int16 rất nhỏ gọn. |
| `data/processed/{luna16,lidc}/` (`{train,val,test}.h5` nén `gzip=4`) | **SSD `E:\`** | **~0,55 GB** (~550 MB) | Bộ chuẩn chính thức để upload lên Google Drive. |
| `data/processed_s1_slice/` & `processed_s5_jitter/` *(nếu chạy Phase 8C)* | **SSD `E:\`** | **~0,35 GB** (~350 MB) | Chỉ sinh khi chạy thử nghiệm độ nhạy `S1`, `S5`. |
| Bản tải về toàn bộ `experiments/` (25 runs: `last.pt` ~80MB + `best.pt` ~27MB + `preds.npz` ~5MB) + `reports/` | **SSD `E:\`** *(sao lưu thêm 1 bản sang **HDD `D:\`**)* | **~3,00 GB** (~3,0 GB) | Tải từ Drive về máy ở Phase 9 để lưu trữ vĩnh viễn phục vụ bảo vệ Niên luận. |
| **TỔNG CỘNG ĐỈNH TOÀN DỰ ÁN TRÊN SSD `E:\`** | **SSD `E:\`** | **~4,39 GB / > 70 GB** | **Sau khi xong toàn bộ dự án, ổ SSD `E:\` vẫn còn trống > 65 GB; ổ `D:\` chỉ đọc tuần tự và còn nguyên > 267 GB!** |

---

## 3. Phân vai Chi tiết theo Từng Mô hình & Quy chế Ký nhận Tick `[x]`

### 3.1 Nguyên tắc chọn Model, mức `Effort` & cân bằng hạn mức (Quota)

1. **Nguyên tắc 4 mắt chéo họ mô hình (`Maker → Tester → Cross-Reviewer → Sign-off Ticker`)**: Công việc do họ **Claude (`Opus 5.5` / `Sonnet 5.5`)** thực hiện sẽ do họ **Gemini 4 (`Carbon` / `Neon`)** kiểm toán chéo và ngược lại.
2. **Mẹo tận dụng 2 bể hạn mức độc lập của bạn**: Bạn có `Opus 5.5` & `Sonnet 5.5` ở **cả trong Claude Code lẫn trong menu Model của Antigravity** (hạn mức Claude trong Antigravity đang còn **100%** tách biệt với hạn mức Gemini!). Nếu một bên chạm giới hạn 5 giờ (`5h limit`), bạn chuyển ngay sang bể còn lại mà không bị gián đoạn 1 phút nào.
3. **Các model KHÔNG DÙNG để tránh rủi ro & chi phí phát sinh**:
   - **Không phụ thuộc** `Gemini 4 Argon` và `Gemini 3.8 Flash` vì đang gắn nhãn **`Leaving Soon`** (sắp gỡ bỏ).
   - **Không bật** `Fable 5.1 / 5.2` hoặc `Fast mode` trong Claude Code vì gắn nhãn **`Requires usage credits`** (tốn phí ngoài gói Pro).

### 3.2 Bảng định danh Vai trò & Mức `Effort` chuẩn

| Mô hình chính xác | Mức `Effort` | Nơi gọi | Vai trò chuyên trách & Thẩm quyền Tick `[x]` trong `PLAN.md` |
|---|---|---|---|
| **`Claude Opus 5.5`** | **`High`** *(khi sửa kiến trúc / phản biện sâu)* hoặc **`Medium`** | Claude Code *(hoặc Antigravity)* | **Lead Code Worker** (`Phase 0B.1–0B.6`, vá lỗi khó `Phase 6-FIX`) **& Independent Mathematical / Numerical Auditor** — chịu trách nhiệm Audit & **trực tiếp tick `[x]`** tại Cổng **`CP-7`** và Cổng Nghiệm thu Cuối cùng **`CP-9`**. |
| **`Claude Sonnet 5.5`** | **`Medium`** | Claude Code *(hoặc Antigravity)* | **Test & Tooling Worker** (`Phase 0B.7`, `Phase 9.4`) **& Config Cross-Reviewer** — kiểm tra chéo đề xuất của Gemini với code thực tế, cập nhật `configs/data.yaml` và **trực tiếp tick `[x]`** tại Cổng **`CP-1`**. |
| **`Gemini 4 Carbon`** | **`High`** *(cổng kiểm toán chính)* hoặc **`Medium`** | Antigravity IDE | **Chief Scientific & Multimodal Auditor / Cross-Model Code Reviewer** — chịu trách nhiệm Audit độc lập, kiểm tra lại bản vá (nếu có) và **trực tiếp tick `[x]`** tại các Cổng **`CP-0B`**, **`CP-5A`**, **`CP-5B`** và các mục kiểm toán hình ảnh **`9.1–9.3`**. |
| **`Gemini 4 Neon`** *(hoặc `Orchestrator: Gemini 4 Neon High`)* | **`Medium`** / **`High`** | Antigravity IDE | **Integration GPU Auditor & Sensitivity Strategist** — chịu trách nhiệm Audit kết quả kiểm thử GPU, VRAM, tốc độ EDT & Overfit và **trực tiếp tick `[x]`** tại Cổng **`CP-6`** và mục hoạch định **`8C.1`**. |
| **`Gemini 4 Hydrogen`** | **`Medium`** | Antigravity IDE | **Fast Sanity & Run-Queue Auditor** *(thay cho Flash 3.8 sắp gỡ)* — kiểm toán nhanh log nháp `5A.1` và sức khỏe từng phiên `RUN_QUEUE`, **trực tiếp tick `[x]`** cho từng run hoàn thành ở **`CP-8A`**, **`CP-8B`**, **`CP-8C`**. |
| **`Sinh viên` (Bạn)** | — | Terminal `uv` + Colab Pro | **Project Owner, Operator & Final Gate Approver** — chạy lệnh `uv run` trên Local (`D:\` $\to$ `E:\`), quản lý `git commit/push`, upload `.h5`, bấm chạy Colab `L4/T4` và giám sát việc tick `[x]` của các mô hình Review. |

### 3.3 Quy chế Bắt buộc về Đánh dấu Hoàn thành (`[ ]` $\to$ `[x]`)

> [!IMPORTANT]
> **Quy tắc Bất biến "Làm không tự Tick — Chỉ Model Review mới được Tick sau khi Audit sạch lỗi":**
> 1. **Ký hiệu trạng thái trong `docs/PLANNING/PLAN.md`**:
>    - `- [ ]` : Chưa hoàn thành, hoặc đang thực hiện, hoặc vừa bị Reviewer trả về yêu cầu sửa lỗi.
>    - `- [x]` : Đã hoàn thành 100%, đã qua kiểm toán độc lập của **Model Review** và mọi lỗi phát sinh (nếu có) đã được fix + test xanh.
> 2. **Cấm Worker tự tick `[x]`**: Model đóng vai trò `Worker` / `Tester` (ví dụ `Claude Opus 5.5` & `Claude Sonnet 5.5` ở Phase 0B, hoặc `Gemini 4 Carbon` khi đề xuất ở Phase 1.4) **TUYỆT ĐỐI KHÔNG** tự ý đổi `- [ ]` sang `- [x]` trong `PLAN.md` ngay sau khi viết code hoặc sinh báo cáo.
> 3. **Quy trình xử lý của Model Review khi Audit**:
>    - **Trường hợp CHƯA ĐẠT / CÒN LỖI**: Model Review **giữ nguyên `- [ ]`** (không tick), liệt kê danh sách lỗi kèm prompt ngắn giao Worker sửa. Sau khi Worker sửa xong, Model Review kiểm tra lại bản vá.
>    - **Trường hợp ĐẠT 100% (ngay lần đầu hoặc sau khi xác nhận bản fix đã xanh)**: Model Review **bắt buộc dùng công cụ sửa tệp (`edit_file` / `Edit`) mở trực tiếp `docs/PLANNING/PLAN.md`**, chọn đúng các mục công việc thuộc phạm vi mình phụ trách để đổi `- [ ]` thành `- [x]`, và ghi tên model + ngày duyệt + mã commit/chỉ số thực đạt vào dòng **`CHỐT DUYỆT CỔNG CP-*`**.

#### Bảng Tổng hợp Quyền Ký nhận Tick `[x]` theo từng Cổng Kiểm soát (`CP`)

| Cổng kiểm soát | Mô hình Làm / Chạy chính | Mô hình Chịu trách nhiệm Audit, Kiểm tra lại Fix & Trực tiếp Tick `[x]` vào `PLAN.md` |
|---|---|---|
| **`CP-0B`** (Phase 0B) | `Claude Opus 5.5` (Code) + `Claude Sonnet 5.5` (Tests) | **`Gemini 4 Carbon` (`Effort: High`)** — sau khi `git diff` sạch & `uv run pytest -q` pass 100% |
| **`CP-1`** (Phase 1) | `Sinh viên` (Chạy) + `Gemini 4 Carbon` (Phân tích ảnh & Đề xuất) | **`Claude Sonnet 5.5` (`Effort: Medium`)** — sau khi đối chiếu code `preprocess_*.py`, cập nhật `data.yaml` & `pytest` xanh |
| **`CP-5A`** (Phase 5A) | `Sinh viên` (Chạy Local `D:\` $\to$ `E:\`) | **`Gemini 4 Hydrogen`** (tick mục nháp `5A.1`) & **`Gemini 4 Carbon` (`Effort: High`)** (tick `5A.2–5A.4` & `CP-5A`) |
| **`CP-6`** (Phase 6) | `Sinh viên` (Colab GPU) + `Claude Opus 5.5` (Fix nếu lỗi) | **`Gemini 4 Neon` (`Effort: Medium/High`)** — sau khi 100% test GPU pass, Overfit > 95% & xác nhận bản fix (nếu có) |
| **`CP-7`** (Phase 7) | `Sinh viên` (Colab L4) + `Gemini 4 Carbon` (Phân tích hội tụ) | **`Claude Opus 5.5` (`Effort: High`)** — sau khi phản biện số học độc lập đối chiếu với code `src/*` không có bug ngầm |
| **`CP-8A`** (Phase 8A) | `Sinh viên` (2 phiên `RUN_QUEUE` LUNA16 trên Colab L4) | **`Gemini 4 Hydrogen` (`Effort: Medium`)** — tick từng run trong 11 run LUNA16 & chốt `CP-8A` khi đủ 13/13 run sạch |
| **`CP-5B`** (Phase 5B) | `Sinh viên` (Chạy Local `D:\` $\to$ `E:\` cho LIDC-IDRI) | **`Gemini 4 Carbon` (`Effort: High`)** — sau khi kiểm toán `.h5`, lưới 32 patch LIDC & 8 ca đa scan |
| **`CP-8B`** (Phase 8B) | `Sinh viên` (2 phiên `RUN_QUEUE` LIDC trên Colab L4) | **`Gemini 4 Hydrogen` (`Effort: Medium`)** — tick từng run trong 8 run LIDC-IDRI & chốt `CP-8B` |
| **`CP-8C`** (Phase 8C) | `Gemini 4 Neon` (Chọn gói) + `Sinh viên` (Chạy Colab L4) | **`Gemini 4 Neon` (`Effort: High`)** (tick `8C.1`) & **`Gemini 4 Hydrogen` (`Effort: Medium`)** (tick `8C.2` & `CP-8C`) |
| **`CP-9`** (Phase 9) | `Sinh viên` + `Gemini 4 Carbon` (Soi hình) + `Claude Sonnet 5.5` (`README.md`) | **`Gemini 4 Carbon` (`Effort: High`)** (tick `9.1–9.3`) & **`Claude Opus 5.5` (`Effort: Medium`)** (Audit số học cuối, tick `9.4` & chốt **`CP-9`**) |

---

## 4. Kế hoạch Chi tiết, Checklist Hoàn thành & Bộ 12 Prompt Chuẩn Copy-Paste

---

### Phase 0B — Cứng hóa Mã nguồn, Tích hợp Điểm mù `N1–N9` & Thanh tiến trình `tqdm + ETA` (Local `uv`)

| Mã việc | Nội dung thực hiện | Làm (`Worker`) | Test (`Tester`) | Audit & Tick `[x]` (`Reviewer`) |
|---|---|---|---|---|
| **0B.0** | Cài đặt các gói phụ thuộc vào `.venv` mới tạo của `uv`: chạy `uv pip install -r requirements-local.txt` và kiểm tra `uv run pytest -q` pass lại 306 tests gốc. | `Sinh viên` *(hoặc `Claude Opus 5.5`)* | `uv run pytest -q` | **`Gemini 4 Carbon`** (`Effort: High`) |
| **0B.1–0B.4** | Thêm `configs/caaf_dice.yaml` (`N1`), cập nhật `T7_CONFIGS`; đổi mặc định `hausdorff_mode: bidir_soft` (`N2`), thêm `shortcut_kernel: 3` (`N4`), `scheduler: steplr\|plateau\|cosine` (`N3`); thêm `center_mode: "3d"` (`N6`), `diameter_metric: "3d"` (`N7`), `drop_last` khi `N % B == 1` (`N8`); gắn chuẩn `tqdm + ETA` tại 7 vị trí (`SPECS` §0.4). | **`Claude Opus 5.5`** (`Effort: High`) | **`Claude Sonnet 5.5`** (`Effort: Medium`) | **`Gemini 4 Carbon`** (`Effort: High`) |
| **0B.5–0B.6** | Viết `tools/local_survey_and_prep.py` chạy khảo sát Phase 1 trực tiếp trên Local (`D:\` $\to$ `E:\`); đổi metadata GPU của notebooks `10, 11, 12` từ `A100/hm` sang `L4` Standard RAM và thêm cell cuối tự động `drive.flush_and_unmount()` + `runtime.unassign()` (`N9`) không phá hợp đồng `test_notebooks_contract.py`. | **`Claude Opus 5.5`** (`Effort: High`) | **`Claude Sonnet 5.5`** (`Effort: Medium`) | **`Gemini 4 Carbon`** (`Effort: High`) |
| **0B.7–0B.8** | Cập nhật `CLAUDE.md` lên v3.3 (chuẩn hóa lệnh `uv run`); viết unit tests mới bao phủ toàn bộ thay đổi `0B.1–0B.6`; chạy `uv run pytest -q` + kiểm tra 10 CLI `--help`; review chéo `git diff` rồi `git commit && git push`. | **`Claude Sonnet 5.5`** (`Effort: Medium`) | **`Claude Sonnet 5.5`** + `Sinh viên` | **`Gemini 4 Carbon`** (`Effort: High`) duyệt & tick `CP-0B` |

#### ✅ Checklist Phase 0B & Cổng `CP-0B` *(Do **`Gemini 4 Carbon`** trực tiếp tick `[x]` sau khi Audit + xác nhận fix lỗi)*
- [x] **`[0B.0]`** Đã cài gói vào `.venv` bằng `uv pip install -r requirements-local.txt`; `uv run pytest -q` hoạt động trơn tru trên SSD `E:\`.
- [x] **`[0B.1 — N1]`** Đã tạo `configs/caaf_dice.yaml` và thêm `"caaf_dice"` vào `T7_CONFIGS` trong `src/report.py` (cột Bài báo hiển thị `—`).
- [x] **`[0B.2 — N2, N3, N4]`** `configs/base.yaml` đã đổi mặc định `loss.hausdorff_mode: bidir_soft`, thêm `model.shortcut_kernel: 3`, `train.progress_bar: true`; `blocks.py` & `caaf_resunet.py` hỗ trợ `shortcut_kernel ∈ {1, 3}`; `src/train.py` hỗ trợ đủ `steplr | plateau | cosine` và tương thích `--resume`.
- [x] **`[0B.3 — N6, N7, N8]`** `configs/data.yaml` thêm `center_mode: "3d"`, `diameter_metric: "3d"`, `workers: 2`, `progress_bar: true`; `preprocess_lidc.py` hỗ trợ `center_mode` & `diameter_metric`; `dataset.py::make_loaders` bật `drop_last=True` cho `train` đúng khi `len(ds) > batch_size and len(ds) % batch_size == 1`.
- [x] **`[0B.4 — tqdm + ETA]`** `src/utils.py` có `progress_iter` & `format_eta` (không import `torch` ở mức module); đã gắn đủ 7 điểm `tqdm + ETA` theo `SPECS` §0.4 mà không làm rác tệp `train.log`.
- [x] **`[0B.5 — Local Survey CLI]`** Đã tạo `tools/local_survey_and_prep.py` chạy được `--help` và đo đủ các thống kê `N1, N6, N7, B6–B17` + xuất 5 ảnh chồng mask LUNA16.
- [x] **`[0B.6 — N9 Notebooks]`** Đã chuyển metadata `10, 11, 12` sang `L4` Standard RAM và thêm cell cuối `_AUTO_DISCONNECT = False` (`flush_and_unmount` + `runtime.unassign`); `test_notebooks_contract.py` giữ xanh 100%.
- [x] **`[0B.7 — Unit Tests & CLAUDE.md]`** Đã cập nhật `CLAUDE.md` theo `uv` và bổ sung đầy đủ unit tests mới (> 320 passed, 0 failed trên Local `.venv`; 10 CLI `--help` trả mã 0).
- [x] **🔒 CHỐT DUYỆT CỔNG `CP-0B`** — *Model chịu trách nhiệm Audit, kiểm tra lại bản fix (nếu có) & Tick `[x]`:* **`Gemini 4 Carbon` (`Effort: High`)** | *Kết quả Audit & Ngày ký:* **`Đã duyệt bởi Gemini 4 Carbon (High) — 2026-11-30 — 328 passed, 32 skipped (0 failed)`**

#### 📋 Bộ Prompt chuẩn của Phase 0B

- **`Prompt 0B-W1` — Gửi `Claude Opus 5.5` (`Effort: High`, trong Claude Code) thực thi nâng cấp mã nguồn `0B.1 → 0B.6`**:
  ```text
  Hãy đọc kỹ `CLAUDE.md`, `docs/PLANNING/SPECS.md` (v3.2, đặc biệt §0.1, §0.3, §0.4, Phase 3–9, Phụ lục A & B), `docs/PLANNING/OPEN_ISSUES.md` (mục I: N1–N9) và `docs/PLANNING/PLAN.md` (v3.3). Lưu ý môi trường local dùng `uv` (nếu `.venv` chưa cài gói, chạy `uv pip install -r requirements-local.txt` trước; KHÔNG tạo bảng `[project]` trong `pyproject.toml` làm trùng lặp `requirements-*.txt`; mọi lệnh Python/pytest chạy qua `uv run ...`).
  Quy chế bắt buộc: Bạn đang đóng vai Worker nên TUYỆT ĐỐI KHÔNG tự ý tick `[x]` vào `docs/PLANNING/PLAN.md` (quyền tick `[x]` thuộc về `Gemini 4 Carbon` sau khi audit đạt).
  Thực hiện chính xác các nâng cấp Phase 0B.1 đến 0B.6 sau đây (giữ nguyên chú thích tiếng Việt, nhãn [P]/[A]/[F], và KHÔNG làm gãy bất kỳ hợp đồng nào trong `tests/test_notebooks_contract.py`):

  1. [0B.1 - N1] Tạo `configs/caaf_dice.yaml` (`base: base.yaml`, `model.name: caaf_resunet`, `aaf.mode: adaptive`, `loss.name: dice`); thêm `"caaf_dice"` vào `T7_CONFIGS` trong `src/report.py` (cột Bài báo hiển thị `—`).
  2. [0B.2 - N2, N3, N4] Trong `configs/base.yaml`: đổi mặc định `loss.hausdorff_mode: bidir_soft`, thêm `model.shortcut_kernel: 3`, `train.progress_bar: true`, và thêm `patience: 8`, `factor: 0.5` dưới `train.scheduler`. Cập nhật `src/models/blocks.py` (`StemBlock`, `ResidualConvModule`) và `src/models/caaf_resunet.py` (`ResUNetFamily`, `family_kwargs`) hỗ trợ `shortcut_kernel ∈ {1, 3}` (mặc định 3). Cập nhật `src/train.py` hỗ trợ `train.scheduler.name ∈ {"steplr", "plateau", "cosine"}` (lưu/khôi phục đúng `scheduler.state_dict()` khi `--resume`).
  3. [0B.3 - N6, N7, N8] Trong `configs/data.yaml`: thêm `common.center_mode: "3d"`, `common.progress_bar: true`, đổi `common.workers: 2`, thêm `lidc.diameter_metric: "3d"`. Cập nhật `src/data/preprocess_lidc.py` hỗ trợ `center_mode ∈ {"3d", "2d"}` trong `extract_scan_patches` và `diameter_metric ∈ {"3d", "2d"}` trong `process_lidc_scan`. Cập nhật `src/data/dataset.py::make_loaders`: với `split == "train"`, đặt `drop_last = (len(ds) > batch_size and len(ds) % batch_size == 1)`.
  4. [0B.4 - SPECS §0.4] Thêm `progress_iter` và `format_eta` vào `src/utils.py` (không import torch ở mức module). Gắn thanh tiến trình `tqdm` + ETA vào đủ 7 điểm quy định tại SPECS §0.4: (a) quét `.mhd` trong `build_index.py`, (b) `merge_by_scan` trong `preprocess_lidc.py`, (c) vòng lặp EDT và tốc độ MB/s khi `copy_to_drive` trong `pack_h5.py`, (d) batch progress gọn (`leave=False, mininterval=2.0`) + Rolling Epoch ETA (cửa sổ trượt 5 epoch gần nhất in cuối dòng `logger.info`) trong `train.py`, (e) `predict` trong `evaluate.py`, (f) `plot_gradcam` trong `visualize.py`.
  5. [0B.5] Tạo `tools/local_survey_and_prep.py` (CLI nhận `--lidc-dir`, `--luna16-dir`, `--index-dir`, `--out-dir`, `--config`, `--workers`) thực hiện trọn vẹn các phép đo khảo sát của Phase 1.1–1.3 trên máy Local (gồm cả đối chiếu N1: số lát LUNA16 khớp 1-1 `annotations.csv` vs toàn bộ SEG; đối chiếu N7: `min_diameter_mm ∈ {0.0, 3.0}` × `3d/2d`; độ lệch tâm N6 `3d vs 2d`; xuất `survey_summary.json` và lưu PNG 5 ca chồng mask LUNA16 + histogram HU 50 ca vào `--out-dir`).
  6. [0B.6 - N9] Trong `notebooks/10_colab_train.ipynb`, `11_colab_evaluate.ipynb`, `12_colab_stats_figures.ipynb`: đổi metadata `colab.gpuType` từ `"A100"` sang `"L4"` và bỏ `"machine_shape": "hm"` (dùng Standard RAM); thêm một cell độc lập ở cuối notebook có biến cục bộ `_AUTO_DISCONNECT = False` (hướng dẫn đổi thành `True` khi treo máy chạy dài) thực hiện `drive.flush_and_unmount()` rồi `google.colab.runtime.unassign()` (KHÔNG thêm biến lạ vào cell 1 nếu chưa khai báo trong Phụ lục B để giữ xanh `test_notebooks_contract.py`).

  Sau khi sửa xong, hãy chạy `uv run pytest -q` để kiểm tra sơ bộ và tóm tắt danh sách tệp đã sửa.
  ```

- **`Prompt 0B-T1` — Gửi `Claude Sonnet 5.5` (`Effort: Medium`, trong Claude Code) viết bổ sung Unit Tests & kiểm thử toàn diện `0B.7`**:
  ```text
  Hãy đọc các thay đổi vừa thực hiện ở Phase 0B và `docs/PLANNING/SPECS.md` (v3.2, Phụ lục C). Lưu ý: bạn đóng vai Tester nên KHÔNG tự ý tick `[x]` vào `docs/PLANNING/PLAN.md`. Thực hiện bước Kiểm thử & Tài liệu 0B.7:
  1. Bổ sung unit tests vào `tests/`:
     - `test_config.py`: kiểm tra `format_eta`, `progress_iter` (khi bật/tắt), và cấu hình mới `caaf_dice.yaml` + các khóa mới trong `base.yaml`, `data.yaml`.
     - `test_shapes.py`: thêm `caaf_dice` vào `CONFIGS` (đủ 11 configs) và test `shortcut_kernel ∈ {1, 3}`.
     - `test_losses.py`: xác nhận `base.yaml` mặc định `hausdorff_mode == "bidir_soft"`.
     - `test_ct_utils.py` & `test_data.py`: test `center_mode="2d"` vs `"3d"`, `diameter_metric="2d"` vs `"3d"`, và kiểm tra `make_loaders` tự động bật `drop_last=True` khi `len(train_ds) % batch_size == 1` nhưng giữ `drop_last=False` khi `len(train_ds) % batch_size != 1` và cho `val/test`.
     - `test_e2e_pipeline.py` & `test_report_stats.py`: thêm kiểm tra `scheduler.name="plateau"` và dòng `caaf_dice` trong `report.py`.
  2. Cập nhật `CLAUDE.md` ngắn gọn phản ánh đúng môi trường `uv` (`uv venv --python 3.12.10`, `uv pip install -r requirements-local.txt`, `uv run pytest -q`, `uv run python -m ...`) và kiến trúc v3.3 (11 configs, `bidir_soft` mặc định, luồng Hybrid Local `D:\ -> E:\` + Colab `L4`).
  3. Chạy `uv run pytest -q` và chạy kiểm tra `uv run python -m <module> --help` cho toàn bộ 10 module CLI trong `SCRIPTS` + `tools/local_survey_and_prep.py`. Báo cáo số lượng test passed/skipped/failed.
  ```

- **`Prompt 0B-R1` — Gửi `Gemini 4 Carbon` (`Effort: High`, trong Antigravity) Audit chéo, kiểm tra bản fix (nếu có) & Tick `[x]` Cổng `CP-0B`**:
  ```text
  Claude (Opus 5.5 + Sonnet 5.5) vừa hoàn thành Phase 0B trong dự án MV_CAAFNet. Bạn đóng vai trò Independent Code Reviewer chịu trách nhiệm Audit và ký nhận Checklist Cổng `CP-0B` trong `docs/PLANNING/PLAN.md`:
  1. Chạy `git status` và `git diff` để kiểm tra từng dòng thay đổi trên toàn bộ kho mã đối chiếu với `docs/PLANNING/SPECS.md` (v3.2) và `OPEN_ISSUES.md` (N1–N9).
  2. Kiểm tra đặc biệt các bẫy tiềm ẩn: (a) `src/utils.py` có vô tình import `torch` ở top-level không; (b) `scheduler.step(val_loss)` của `plateau` có đặt đúng vị trí và tương thích với `--resume` không; (c) `tqdm` trong `train.py` có làm rác file `train.log` không; (d) `tests/test_notebooks_contract.py` có bị nới lỏng điều kiện kiểm tra không; (e) có file rác hay cấu hình xung đột với `uv` không.
  3. Tự chạy lại `uv run pytest -q` để xác nhận độc lập kết quả test.
  4. Thực thi trách nhiệm Ký nhận vào `docs/PLANNING/PLAN.md` (Mục 3.3):
     - Nếu phát hiện bất kỳ lỗi nào: GIỮ NGUYÊN `- [ ]` (tuyệt đối chưa tick `[x]`), liệt kê rõ các lỗi và xuất prompt ngắn giao `Claude Opus 5.5` sửa để bạn kiểm tra lại vòng sau.
     - Chỉ khi mọi hạng mục `0B.0 → 0B.7` đều ĐẠT 100% và `pytest` xanh sạch: hãy dùng công cụ sửa tệp cập nhật trực tiếp `docs/PLANNING/PLAN.md`, đổi toàn bộ các ô `- [ ]` của `Checklist Phase 0B & Cổng CP-0B` sang `- [x]`, và ghi rõ `Đã duyệt bởi Gemini 4 Carbon (High) — <Ngày> — <Số tests passed>` vào dòng `CHỐT DUYỆT CỔNG CP-0B` trước khi báo tôi `git commit` và `git push`.
  ```

---

### Phase 1 — Lập chỉ mục & Khảo sát dữ liệu thực địa (`build_index` + Survey Gate)

| Mã việc | Nội dung thực hiện | Làm / Chạy | Phân tích & Đề xuất | Audit chéo & Tick `[x]` (`CP-1`) |
|---|---|---|---|---|
| **1.1–1.3** | Chạy `uv run python -m src.data.build_index` và `uv run python tools/local_survey_and_prep.py` với `--workers 2` đọc từ `D:\GG_1\COMPUTER SCIENCE\NAM4_HK1_(2026-2027)\CT208E\DATASET\{LIDC-IDRI, LUNA16}`, xuất chỉ mục + báo cáo khảo sát + 5 ảnh chồng mask LUNA16 + biểu đồ HU vào `E:\...\MV_CAAFNet\data\index`. | `Sinh viên` (trên Terminal Local `uv`, 0 unit) | **`Gemini 4 Carbon`** (`Effort: High` — Soi 5 ảnh chồng mask & đề xuất tham số) | **`Claude Sonnet 5.5`** (`Effort: Medium`) |
| **1.4** | Kiểm tra chéo bộ tham số đề xuất với mã nguồn `preprocess_*.py`, cập nhật `configs/data.yaml` + `OPEN_ISSUES.md`, chạy `uv run pytest -q`, tick `[x]` hoàn thành `CP-1` rồi push GitHub + up `data/index/` lên Drive. | **`Gemini 4 Carbon`** (`Effort: High`) | `Sinh viên` xác nhận mắt 5 ảnh | **`Claude Sonnet 5.5`** (`Effort: Medium`) kiểm tra chéo & tick `[x]` `CP-1` |

#### ✅ Checklist Phase 1 & Cổng `CP-1` *(Do **`Claude Sonnet 5.5`** trực tiếp tick `[x]` sau khi kiểm tra chéo đề xuất của Gemini với code & chạy test xanh)*
- [x] **`[1.1 — Build Index]`** Đã chạy `build_index` thành công trên Local (`D:\` $\to$ `E:\`); xác nhận đủ `1.018` scan LIDC-IDRI và `888` scan / `1.186` nốt LUNA16 trong `data/index/index_summary.json`.
- [x] **`[1.2 — Survey N1, N6, N7, B6–B17]`** Đã sinh `survey_summary.json`, `survey_match_report.csv`, biểu đồ phân bố HU 50 scan và 5 ảnh PNG chồng mask LUNA16 (có ca `Direction != I`).
- [x] **`[1.3 — Kiểm toán Thị giác Y khoa]`** `Gemini 4 Carbon` và `Sinh viên` đã kiểm tra trực tiếp 5 ảnh chồng mask: đường viền mask DICOM-SEG ôm khít đúng nốt phổi và khớp dấu cộng tâm `annotations.csv`, không bị lật/xoay sai trục. *(`Claude Sonnet 5.5` xác nhận lại trực tiếp 3/5 ảnh: `Dir=I:False` đúng 100%, viền mask ôm khít, tâm 3D/2D + `annotations.csv` trùng khít 0,1–0,5 mm.)*
- [x] **`[1.4 — Chốt data.yaml & OPEN_ISSUES.md]`** `Claude Sonnet 5.5` đã kiểm tra chéo không có tác dụng phụ trên ca biên trong `preprocess_*.py`, cập nhật giá trị chốt vào `configs/data.yaml` + `docs/PLANNING/OPEN_ISSUES.md`, và chạy `uv run pytest -q` xanh 100%.
- [x] **🔒 CHỐT DUYỆT CỔNG `CP-1`** — *Model chịu trách nhiệm Cross-Audit & Tick `[x]`:* **`Claude Sonnet 5.5` (`Effort: Medium`)** *(trên cơ sở kiểm toán ảnh của `Gemini 4 Carbon`)* | *Kết quả Audit & Ngày ký:* `Đã duyệt — 2026-11-30. Sửa P1-BUG1 (loại 90 ca QIN CT challenge, exclude_label_anomaly) & P1-BUG2 (14 scan Prone, lỗi IOP dcmqi); đổi lidc.min_diameter_mm 3.0→0.0 [F]. Chạy lại trên dữ liệu thật D:\...\DATASET: 7/7 kiểm tra toàn vẹn ✔, LIDC 2.651 cụm/14.696 lát (khớp đúng báo cáo), LUNA16 khớp 1.182/1.186 (99,66%) với 0 multi_cand còn lại (trước đó 4), n_general_frames=0 cho 14 scan Prone. uv run pytest -q: 335 passed, 32 skipped, 0 failed. — Claude Sonnet 5.5`

#### 📋 Bộ Prompt chuẩn của Phase 1

- **`Prompt 1-W1` — Gửi `Gemini 4 Carbon` (`Effort: High`, trong Antigravity) kiểm toán ảnh y khoa & đề xuất thông số Cổng `CP-1`**:
  ```text
  Tôi vừa chạy xong bước lập chỉ mục và khảo sát dữ liệu thực tế ở `data/index/` (Phase 1.1–1.3). Lưu ý: ở pha này bạn là người phân tích & đề xuất thông số nên CHƯA tick `[x]` vào `docs/PLANNING/PLAN.md` (`Claude Sonnet 5.5` sẽ kiểm tra chéo với code và tick `[x]`).
  Hãy đọc trực tiếp các tệp trong `data/index/` (gồm `index_summary.json`, `survey_summary.json`, `survey_match_report.csv`, và mở xem trực tiếp các tệp ảnh PNG chồng mask LUNA16 + biểu đồ phân bố HU trong `data/index/`).
  Hãy thực hiện kiểm toán khoa học Cổng `CP-1`:
  1. Kiểm tra tính toàn vẹn của 1.018 scan LIDC và 888 scan / 1.186 nốt LUNA16 (tỉ lệ khớp 1-1 `annotations.csv`, phân tích cụ thể các ca `unmatched` hoặc `multi_cand` nếu có).
  2. Quan sát bằng thị giác từng ảnh chồng mask (đặc biệt các scan có `Direction != I`): đường viền đỏ của mask DICOM-SEG có ôm khít đúng nốt phổi và trùng dấu cộng tâm `annotations.csv` không, có bị lật/lệch trục không?
  3. Đối chiếu bảng số liệu thực tế của `N1` (số lát LUNA16), `N6` (độ lệch tâm 3D vs 2D), `N7` (`min_diameter_mm` 0.0 vs 3.0, 3D vs 2D), `B6` (`min_mask_area_px`), `B8`, `B9` (`hu_window` `[-1000, 400]` vs `[-1000, 150]`), `B10` (`resample_mm`), `B17` (`touches_border`).
  4. Đưa ra bảng giá trị CHỐT CUỐI CÙNG cho từng khóa trong `configs/data.yaml` kèm giải thích lý do để đưa vào báo cáo Niên luận.
  ```

- **`Prompt 1-R1` — Gửi `Claude Sonnet 5.5` (`Effort: Medium`, trong Claude Code) kiểm tra chéo, cập nhật cấu hình & Tick `[x]` Cổng `CP-1`**:
  ```text
  Dưới đây là kết luận kiểm toán Cổng `CP-1` và bộ tham số chốt cho `configs/data.yaml` từ Gemini 4 Carbon:
  <DÁN KẾT LUẬN CỦA GEMINI 4 CARBON VÀO ĐÂY>

  Bạn đóng vai trò Cross-Reviewer, Implementer & Sign-off Ticker cho Cổng `CP-1`:
  1. Đọc lại `src/data/preprocess_lidc.py`, `src/data/preprocess_luna16.py` và `data/index/index_summary.json` để kiểm tra xem bộ tham số trên có gây ra tác dụng phụ hay ca biên bất thường nào trong code thực tế không (ví dụ các ca `label_anomaly` hoặc `unmatched`).
  2. Nếu phát hiện điểm mâu thuẫn hoặc rủi ro ca biên: GIỮ NGUYÊN `- [ ]` trong `docs/PLANNING/PLAN.md` và báo cáo rõ điểm cần điều chỉnh lại.
  3. Nếu hoàn toàn hợp lệ:
     - Cập nhật `configs/data.yaml` (giữ nguyên chú thích `[P]/[A]/[F]`) và cập nhật trạng thái các mục `B3–B17, N1, N6, N7` trong `docs/PLANNING/OPEN_ISSUES.md` sang đã chốt kèm con số thực tế.
     - Chạy `uv run pytest -q` để xác nhận mọi bài kiểm thử vẫn xanh 100%.
     - Mở trực tiếp `docs/PLANNING/PLAN.md`, đổi toàn bộ các ô `- [ ]` của `Checklist Phase 1 & Cổng CP-1` sang `- [x]`, và điền thông tin ký nhận vào dòng `CHỐT DUYỆT CỔNG CP-1`.
  ```

---

### Phase 5A — Tiền xử lý, Chia tập & Đóng gói `.h5` cho **LUNA16** (Local `D:\` $\to$ `E:\`)

| Mã việc | Nội dung thực hiện | Làm / Chạy | Audit nhanh `5A.1` | Audit chính & Tick `[x]` (`CP-5A`) |
|---|---|---|---|---|
| **5A.1** | Chạy thử nháp `uv run python -m src.data.preprocess_luna16 --limit 5 --workers 2` ra thư mục tạm `data/interim/luna16_test5` để test tốc độ HDD và thanh `tqdm + ETA`, sau đó xóa thư mục nháp. | `Sinh viên` | **`Gemini 4 Hydrogen`** (`Effort: Medium` — audit log & tick `5A.1`) | — |
| **5A.2–5A.4** | Chạy full `preprocess_luna16` $\to$ `make_splits` (`patient`, 1.200 test) $\to$ `pack_h5` ra `data/processed/luna16/` trên SSD `E:\` (giữ nguyên `data/interim/luna16` trên `E:\`) + xuất ảnh lưới 32 patch; kiểm toán `CP-5A` rồi upload `data/processed/luna16/` (~180 MB) lên Drive. | `Sinh viên` | `pack_h5.verify_manifest` | **`Gemini 4 Carbon`** (`Effort: High` — soi lưới 32 patch, duyệt & tick `CP-5A`) |

#### ✅ Checklist Phase 5A & Cổng `CP-5A` *(Mục `5A.1` do `Gemini 4 Hydrogen` tick; `5A.2–5A.4` & `CP-5A` do **`Gemini 4 Carbon`** trực tiếp tick `[x]`)*
- [x] **`[5A.1 — Chạy nháp 5 scan]`** Đã chạy thử `--limit 5 --workers 2` trơn tru trên `D:\` $\to$ `E:\` (`5/5 scan, 0 lỗi, 99 patch`), thanh `tqdm + ETA` hiển thị chuẩn, đã dọn thư mục nháp `luna16_test5`. *(Đã duyệt bởi: `Gemini 4 Carbon`)*
- [x] **`[5A.2 — Preprocess LUNA16 Full]`** `data/interim/luna16/preprocess_summary.json` hoàn tất đủ `888/888` scan (`601` scan dương tính / `600` BN, khớp `1.182/1.186 = 99,66%`, sinh `7.938` patch), `errors.csv` có **0 lỗi**, giữ nguyên `interim` trên SSD `E:\`.
- [x] **`[5A.3 — Split Patient-level]`** `data/splits/luna16.json` (`seed=2024`, `mode=patient`): `train = 5.978` patch (`455` BN), `val = 755` patch (`51` BN), `test = 1.200` patch (`94` BN), `dropped = 5` patch (`BN ranh giới LIDC-IDRI-0703`); `patient_overlap == 0` tuyệt đối giữa cả 3 cặp `train / val / test`; phân bố đường kính nốt cân bằng (`10,82 / 10,24 / 9,58 mm`).
- [x] **`[5A.4 — Pack HDF5 & Kiểm toán lưới 32 patch]`** `{train,val,test}.h5` + `manifest.json` (`65,8 MB`, commit `fca80ca6`) khớp SHA-256 100%, `image ∈ [0, 1]`, `0` mask rỗng, `dist == 0` bên trong mask và `dist > 0` ngoài mask đúng 100%, ảnh lưới 32 patch `grid_32_patches.png` hiển thị chuẩn xác.
- [x] **🔒 CHỐT DUYỆT CỔNG `CP-5A`** — *Model chịu trách nhiệm Audit & Tick `[x]`:* **`Gemini 4 Carbon` (`Effort: High`)** | *Kết quả Audit (số patch train/val/test) & Ngày ký:* **`Đã duyệt bởi Gemini 4 Carbon (High) — 2026-11-30 — LUNA16: train=5.978 (455 BN) / val=755 (51 BN) / test=1.200 (94 BN) / dropped=5, 0% patient leak, SHA-256 & EDT 100% OK`**

#### 📋 Bộ Prompt chuẩn của Phase 5A

- **`Prompt 5A-R1` — Gửi `Gemini 4 Carbon` (`Effort: High`, trong Antigravity) kiểm toán bộ `.h5` LUNA16 & Tick `[x]` Cổng `CP-5A`**:
  ```text
  Tôi đã chạy xong tiền xử lý, chia tập và đóng gói HDF5 cho LUNA16 trên máy Local tại `data/interim/luna16/`, `data/splits/luna16.json` và `data/processed/luna16/`.
  Hãy đọc `data/interim/luna16/preprocess_summary.json`, `errors.csv`, `data/splits/luna16.json`, `data/processed/luna16/manifest.json` và kiểm tra trực tiếp tệp `.h5` + ảnh lưới 32 patch LUNA16 để nghiệm thu Cổng `CP-5A`:
  1. Xác nhận `errors.csv` có 0 lỗi nghiêm trọng, `test.h5` đúng 1.200 patch, `patient_overlap` bằng 0 tuyệt đối trên cả 3 cặp `train/val/test`, và mã SHA-256 trong `manifest.json` khớp 100%.
  2. Kiểm tra phân bố đường kính nốt và diện tích mask giữa 3 tập `train / val / test` trong `luna16.json` xem có cân bằng không.
  3. Quan sát bằng mắt ảnh lưới 32 patch: ảnh CT có đúng thang xám nhu mô phổi `[0, 1]` không, đường viền mask có bám đúng rìa nốt phổi không, `dist == 0` bên trong mask có đúng 100% không?
  4. Thực thi trách nhiệm Ký nhận vào `docs/PLANNING/PLAN.md`:
     - Nếu có bất kỳ lỗi dữ liệu hay lệch trục mask nào: GIỮ NGUYÊN `- [ ]` (không tick), chỉ rõ nguyên nhân và giao prompt sửa/chạy lại.
     - Nếu ĐẠT 100%: hãy trực tiếp mở `docs/PLANNING/PLAN.md`, đổi toàn bộ các ô `- [ ]` của `Checklist Phase 5A & Cổng CP-5A` sang `- [x]`, điền thống kê `train/val/test` + ngày ký vào dòng `CHỐT DUYỆT CỔNG CP-5A` để tôi upload `data/processed/luna16/` lên Google Drive.
  ```

---

### Phase 6 — Nghiệm thu Kiểm thử GPU, Smoke Test 11 Configs & Sanity Overfit (Colab GPU `T4/L4`)

| Mã việc | Nội dung thực hiện | Làm / Chạy | Sửa lỗi dự phòng (nếu có) | Audit & Tick `[x]` (`CP-6`) |
|---|---|---|---|---|
| **6.1–6.5** | Mở `10_colab_train.ipynb` trên Colab **`T4` hoặc `L4` Standard RAM**: (1) `RUN_PYTEST=True` (chạy toàn bộ > 320 tests gồm cả 25+ test `torch`); (2) `LOG_MODEL_PARAMS=True`; (3) `SMOKE_ALL_CONFIGS=True` (11 configs); (4) `OVERFIT_STEPS=150` trên `caaf_hausdorff`; (5) Test `--resume` 3$\to$5 epoch. | `Sinh viên` (~1,0 unit) | **`Claude Opus 5.5`** (`Effort: High`) vá lỗi $\to$ chạy lại Colab | **`Gemini 4 Neon`** (`Effort: Medium` hoặc `High`) audit & tick `CP-6` |

#### ✅ Checklist Phase 6 & Cổng `CP-6` *(Do **`Gemini 4 Neon`** trực tiếp tick `[x]` sau khi Audit kết quả GPU + xác nhận mọi lỗi phát sinh đã được fix)*
- [x] **`[6.1 — Full GPU Pytest]`** Toàn bộ bộ kiểm thử `pytest` (bao gồm cả > 25 bài test `torch` từng skip trên Local) đạt **100% passed (`453 passed, 0 failed, 0 skipped` trong `72.60s`)** trên Colab GPU (`Tesla T4 14.6 GB`, `PyTorch 2.14.1+cu130`, commit `4cc805f`); 1 `UserWarning` chẩn đoán `C14` (`ratio = 0.839 >> 1e-3`, `max_prob = 0.999`) là hành vi dự liệu trước (không triệt tiêu gradient, đã chốt `✅` trong `OPEN_ISSUES C14`).
- [x] **`[6.2 — Tham số, VRAM & Tốc độ EDT]`** Đã xuất `reports/model_params.md` đủ 5 biến thể (`6,432,800 – 6,651,732` tham số; `AAC = 3,634`); VRAM đỉnh batch 16 an toàn (`5.13 GB` cho `PA/PCAM/CAAF`, `0.44–0.53 GB` cho `Baseline/CA`); `BoundaryAwareLoss` (gồm EDT trên CPU) chỉ chiếm **`7.8 ms / 181.5 ms = 4.3%`** (`<< 30%`, không chạm rủi ro `R6`).
- [x] **`[6.3 — Smoke Test 11 Configs]`** Cả 11 cấu hình (`baseline`, `pa`, `ca`, `pcam × 4`, `caaf × 4`) chạy smoke test `2 epoch × 2 batch` + `src.evaluate` trên `1.200` patch test hoàn tất 100% (`smoke OK cho 11 config`), `0 NaN`, `0` lỗi shape, `w1/w2` và `boundary_warmup` (`×0.20 → ×0.40`) khớp chuẩn.
- [x] **`[6.4 — Sanity Overfit 150 bước]`** `caaf_hausdorff` (`CP6-FIX-v4`, commit `4cc805f`) overfit trên 1 batch cố định (16 patch LUNA16) đạt **`Dice(batch) = 95.72% > 95%`** sau 150 bước (`min_dice = 86.96%`, `zero = 0/16`, `bnd = 0.0978 px`, mã thoát `0`), xác nhận bản vá `P6-BUG1` + đạo hàm `AAC` + `bidir_soft` hoạt động chuẩn xác trên GPU.
- [x] **`[6.5 — Kiểm chứng --resume]`** Ngắt ở epoch 3 (`best val Dice 6.62%`) và `--resume` chạy tiếp đến epoch 5 khôi phục khớp chính xác từ epoch 4 (`0` dòng log thừa), nối mượt `boundary_scale` (`×0.60 → ×0.80 → ×1.00`), giữ đúng `best_val_dice` (epoch 4 `6.60%` không gắn `*`, epoch 5 `6.89% *` cập nhật best), `train_log.csv` đủ 5 dòng liền mạch.
- [x] **🔒 CHỐT DUYỆT CỔNG `CP-6`** — *Model chịu trách nhiệm Audit, kiểm tra lại bản fix (nếu có) & Tick `[x]`:* **`Gemini 4 Neon` (`Effort: High`)** | *Cấu hình `batch_size / AMP` chốt & Ngày ký:* **`Đã duyệt bởi Gemini 4 Neon (High) — 2026-12-01 — commit 4cc805f (453 passed, EDT 4.3%, Overfit 95.72%, Resume 3→5 OK). Khuyến nghị Phase 7–8: GIỮ batch_size = 16, TẮT AMP (amp: false, fp32) ưu tiên chạy trên Colab GPU L4 Standard RAM (nếu buộc chạy T4 mà cần tiết kiệm thời gian mới cân nhắc bật AMP trong base.yaml để tránh hậu tố __amp bị report.py bỏ qua).`**

#### 📋 Bộ Prompt chuẩn của Phase 6

- **`Prompt 6-R1` — Gửi `Gemini 4 Neon` (`Effort: Medium`, trong Antigravity) Audit log GPU & Tick `[x]` Cổng `CP-6`**:
  ```text
  Dưới đây là toàn bộ output chạy Phase 6 trên Colab GPU từ `10_colab_train.ipynb` (gồm kết quả `pytest`, bảng `model_params.md` đo số tham số + VRAM batch 16 + tốc độ Hausdorff EDT, kết quả Smoke Test 11 configs, `OVERFIT_STEPS=150`, và test `--resume`):
  <DÁN OUTPUT COLAB HOẶC TỆP model_params.md VÀO ĐÂY>

  Bạn đóng vai trò Integration GPU Auditor chịu trách nhiệm kiểm toán và ký nhận Cổng `CP-6`:
  1. Toàn bộ unit tests có pass 100% (0 failed, 0 skipped) trên GPU không? Có cảnh báo `C14` nào về bão hòa CAM không?
  2. Tỷ trọng thời gian tính `BoundaryAwareLoss` (EDT trên CPU) chiếm bao nhiêu % một bước train (có vượt ngưỡng 30% của rủi ro R6 không)?
  3. Overfit 1 batch sau 150 bước có đạt `Dice > 95%` và `--resume` 3->5 epoch có khớp trạng thái không?
  4. Với mức VRAM đỉnh và giây/epoch đo được trên GPU này, hãy khuyến nghị giữ `batch_size = 16` hay nâng lên `32`, và bật hay tắt `AMP` cho Phase 7–8 để tối ưu Compute Units mà không ảnh hưởng độ chính xác bài báo.
  5. Thực thi trách nhiệm Ký nhận vào `docs/PLANNING/PLAN.md`:
     - Nếu bất kỳ mục nào trong `6.1 → 6.5` CHƯA ĐẠT hoặc có lỗi: GIỮ NGUYÊN `- [ ]` (chưa tick `[x]`), chỉ rõ lỗi để tôi chuyển cho `Claude Opus 5.5` vá bằng `Prompt 6-FIX` rồi gửi bạn kiểm tra lại.
     - Chỉ khi cả 5 mục `6.1 → 6.5` đều ĐẠT 100% (bao gồm cả xác nhận bản vá nếu trước đó có lỗi): hãy mở trực tiếp `docs/PLANNING/PLAN.md`, đổi toàn bộ các ô `- [ ]` của `Checklist Phase 6 & Cổng CP-6` sang `- [x]`, và điền khuyến nghị `batch_size / AMP` + ngày ký vào dòng `CHỐT DUYỆT CỔNG CP-6`.
  ```

- **`Prompt 6-FIX` *(Dự phòng khi phát sinh lỗi trên Colab)* — Gửi `Claude Opus 5.5` (`Effort: High`) chẩn đoán & vá lỗi**:
  ```text
  Khi chạy Phase 6 trên Colab GPU (PyTorch/CUDA), tôi gặp lỗi/bất thường sau đây:
  <DÁN TRACEBACK / LOG LỖI COLAB VÀO ĐÂY>

  Hãy đọc các tệp liên quan trong `src/` và `tests/`, tìm đúng nguyên nhân gốc rễ (root cause), đề xuất bản sửa tối giản không phá vỡ các phần khác, bổ sung một test tái hiện lỗi đó vào `tests/`, chạy `uv run pytest -q` và xuất tóm tắt bản vá (KHÔNG tự ý tick `[x]` vào `PLAN.md`; `Gemini 4 Neon` sẽ tick sau khi tôi chạy lại trên Colab xác nhận hết lỗi).
  ```

---

### Phase 7 — 2 Run Kiểm chứng Cổng Quyết định trên LUNA16 (Colab GPU `L4`)

| Mã việc | Nội dung thực hiện | Chạy GPU | Phân tích hội tụ (`Worker`) | Phản biện số học & Tick `[x]` (`CP-7`) |
|---|---|---|---|---|
| **7.1–7.2** | Train đủ 100 epoch cho `baseline_resunetpp_s42` và `caaf_hausdorff_s42` trên LUNA16 (`L4` Standard RAM) + chạy `11_colab_evaluate.ipynb` (`CKPTS=["last", "best"]`). | `Sinh viên` (~1,5 units) | **`Gemini 4 Carbon`** (`Effort: High`) phân tích sâu log & metric | **`Claude Opus 5.5`** (`Effort: High`) phản biện độc lập với code & tick `[x]` `CP-7` |

#### ✅ Checklist Phase 7 & Cổng `CP-7` *(Do **`Claude Opus 5.5`** trực tiếp tick `[x]` sau khi phản biện chéo nhận định của `Gemini 4 Carbon` với mã nguồn)*
- [x] **`[7.1 — Run đối chứng baseline_resunetpp_s42]`** Đã train hoàn tất 100/100 epoch trên LUNA16 và xuất đầy đủ kết quả đánh giá trên cả `last.pt` và `best.pt`. *(commit `b609fe5c`, L4, fp32; test `last` ep 100 = **81.34 ± 18.86 %**, `best` ep 6 = 81.28 ± 19.69 %)*
- [x] **`[7.2 — Run chủ lực caaf_hausdorff_s42]`** Đã train hoàn tất 100/100 epoch trên LUNA16: `Dice` vượt rõ rệt so với `baseline_resunetpp`, đồ thị `train_loss` giảm mượt khớp dạng Figure 2c, và trọng số `AAC` thể hiện đúng tính bất đối xứng `mean_w2 (CA) > mean_w1 (PA)` (không kẹt `0.50/0.50`, không bùng nổ `empty_pred_frac`). ⚠️ **Miễn trừ có chủ đích (waiver) — tiêu chí hiệu năng KHÔNG đạt:** test `last` = **80.99 ± 19.39 %**, `best` (ep 45) = **81.40 ± 19.09 %**; Δ so baseline (`last`/`last`) = −0.35 % theo patch, **−0.06 % theo nốt (n = 168), +0.10 % theo bệnh nhân (n = 94), CI 95 % ≈ [−0.7; +0.6] → hòa**, không phải thua; `train_loss` 2.69 → 0.60 (nhiễu, không về ~0.35 như Fig. 2c). Đạt: 100/100 ep, `mean_w2 = 0.919 > mean_w1 = 0.081`, `empty_pred` test 10/1200. Đây là **kết quả phục dựng âm tính dưới cấu hình `[P]` + split theo bệnh nhân**, không phải lỗi mã → ghi vào chương Bàn luận; không tinh chỉnh cấu hình theo tập test.
- [x] **`[7.3 — Đồng thuận Kiểm toán Khoa học & Đóng băng Code]`** `Gemini 4 Carbon` và `Claude Opus 5.5` cùng xác nhận không có rò rỉ dữ liệu hay bug ngầm trong `models / losses / metrics / train`, cho phép đóng băng mã nguồn (`git tag v3.3-phase8-freeze`). *(Opus kiểm độc lập: 0 bệnh nhân/patch trùng giữa train/val/test, 0 patch GT rỗng; Dice tính lại từ `preds.npz` + `test.h5` khớp `per_patch_metrics.csv` sai số 0; `best.pt` khớp đỉnh `val_dice` (ep 6 / ep 45); `AAC` có gradient (w1 0.43 → 0.08).)*
- [x] **🔒 CHỐT DUYỆT CỔNG `CP-7`** — *Model chịu trách nhiệm Phản biện Cuối & Tick `[x]`:* **`Claude Opus 5.5` (`Effort: High`)** *(sau phân tích của `Gemini 4 Carbon`)* | *Chỉ số Dice (`baseline` vs `caaf_hausdorff`) & Ngày ký:* **`81.34 %` vs `80.99 %` (`last`) / `81.40 %` (`best`, ep 45) — Phương án A: đóng băng `v3.3-phase8-freeze`, toàn bộ run chính giữ chuẩn `[P]` — ký 2026-12-01**
  - **Thứ tự chạy Phase 8A (ưu tiên thông tin trên mỗi unit):** ① `caaf_dice_s42` (tách bạch kiến trúc vs Hausdorff, N1) → ② `pcam_dice_s42` (static vs adaptive) → ③ `ca_resunet_s42` (rẻ; AAC đã hội tụ về w2 ≈ 0.92 nên đây là đối chứng sát nhất) → ④ `pa_resunet_s42` → ⑤ `caaf_hausdorff_s7` → ⑥ `caaf_hausdorff_s123` (nền nhiễu theo seed) → ⑦ `pcam_hausdorff_s42` → ⑧ `caaf_sobel_s42` → ⑨ `caaf_laplacian_s42` → ⑩ `pcam_sobel_s42` → ⑪ `pcam_laplacian_s42`. *(Tùy chọn rẻ: `baseline_resunetpp_s7/s123`, ~20 phút/run, để so Δ theo cặp seed.)*
  - **⚠️ Hiệu chỉnh ngân sách trước khi chạy:** thời gian thực đo `50.2 s/epoch` (~84 phút/run) cho mọi mô hình có PAM ở 64×64 — chi phí do PAM, không do EDT (4.3 %); baseline `11.0 s/epoch` (~18 phút). 10/11 run 8A có PAM → ~14 giờ L4 ≈ **8.5 × thời gian train Phase 7** (không phải ~6,5 units như bảng ngân sách). Đối chiếu số CU thực tế Phase 7 đã tiêu trên Colab để ước lại 8A/8B; mọi quyết định tăng tốc làm đổi số học (TF32/AMP) phải chốt TRƯỚC khi gắn tag.
  - **Ghi chú cho Phase 8C/9:** (a) Hausdorff `bidir_soft` [F] gây co mặt nạ (pred/gt 0.875 vs 0.959, Sens −4.0 %) → ưu tiên `S3`; (b) `stats_test` hiện kiểm định theo patch (1 200 patch chỉ từ 168 nốt / 94 bệnh nhân) → p-value quá lạc quan, cần bổ sung kiểm định theo cụm bệnh nhân cho Table 6; (c) `w` của AAC gần như hằng (std 0.04, tương quan với diện tích/Dice ≈ 0) và không định danh được độc lập với `gamma` (PAM γ ≈ −0.04…−0.07, CAM γ ≈ +0.07…+0.09) → không diễn giải `w2 > w1` như bằng chứng cơ chế.

#### 📋 Bộ Prompt chuẩn của Phase 7

- **`Prompt 7-W1` — Gửi `Gemini 4 Carbon` (`Effort: High`, trong Antigravity) kiểm toán khoa học Cổng `CP-7`**:
  ```text
  Tôi vừa hoàn thành 2 run kiểm chứng 100 epoch ở Phase 7 trên LUNA16 (`baseline_resunetpp_s42` và `caaf_hausdorff_s42`) và đã đánh giá trên cả hai checkpoint `last` và `best`. Lưu ý: ở bước này bạn phân tích trước, sau đó `Claude Opus 5.5` sẽ phản biện độc lập và thực hiện tick `[x]` vào `PLAN.md`. Dưới đây là `train_log.csv` và `results.json` của 2 run:
  <DÁN LOG / KẾT QUẢ EVAL CỦA 2 RUN VÀO ĐÂY>

  Hãy thực hiện kiểm toán khoa học Cổng `CP-7` trước khi tôi mở khóa Phase 8:
  1. So sánh kết quả `baseline_resunetpp` và `caaf_hausdorff` với kỳ vọng bài báo (`83.89%` và `90.88%`): khoảng cách cải thiện của CAAF+Hausdorff so với Baseline có rõ rệt không? Chênh lệch giữa `last.pt` và `best.pt` là bao nhiêu (có hiện tượng overfit cuối kỳ không)?
  2. Kiểm tra hành vi học bên trong `caaf_hausdorff`: (a) `train_loss` khởi tạo và hội tụ có khớp hình dáng Figure 2c (`~1.6–2.4` về `~0.35`) không; (b) Trọng số `AAC` có hội tụ bất đối xứng **`mean_w2 (CA) > mean_w1 (PA)`** như bài báo (`~0.74 > ~0.26`) không; (c) `d_pg`, `d_gp` và `empty_pred_frac` diễn biến có lành mạnh không?
  3. Kết luận: ĐẠT để chạy thẳng Phase 8A, hay cần chạy thử 1 phép chẩn đoán nhỏ nào trước?
  ```

- **`Prompt 7-R1` — Gửi `Claude Opus 5.5` (`Effort: High`, trong Claude Code hoặc Antigravity) phản biện độc lập & Tick `[x]` Cổng `CP-7`**:
  ```text
  Trước khi tôi dành ~15 Colab Compute Units để chạy hàng loạt 19 run còn lại của Phase 8, bạn hãy đóng vai trò Devil's Advocate & Final Gate Auditor kiểm tra độc lập kết quả 2 run Phase 7 (`baseline_resunetpp_s42` và `caaf_hausdorff_s42`) kèm nhận định của Gemini 4 Carbon dưới đây:
  <DÁN KẾT QUẢ 2 RUN + NHẬN ĐỊNH CỦA GEMINI 4 CARBON VÀO ĐÂY>

  1. Hãy đối chiếu trực tiếp các con số (`train_loss`, `val_dice`, `test_dice`, `mean_w1/w2`, `d_pg`, `d_gp`, `seconds/epoch`) với mã nguồn thực tế trong `src/models/`, `src/losses/`, `src/metrics.py` và `src/train.py` để tìm xem có bất kỳ dấu hiệu bug ngầm nào không (rò rỉ dữ liệu, sai thang đo metric, `AAC` kẹt gradient, hay `StepLR` giảm LR quá gắt ở epoch 60).
  2. Thực thi trách nhiệm Ký nhận vào `docs/PLANNING/PLAN.md`:
     - Nếu phát hiện bất kỳ nghi vấn kỹ thuật hay bug ngầm nào cần sửa/chẩn đoán thêm trước khi chạy hàng loạt: GIỮ NGUYÊN `- [ ]` (không tick `[x]`) và nêu rõ phương án xử lý.
     - Chỉ khi hoàn toàn tin cậy 100% để đóng băng code tiến vào Phase 8: hãy trực tiếp mở `docs/PLANNING/PLAN.md`, đổi toàn bộ các ô `- [ ]` của `Checklist Phase 7 & Cổng CP-7` sang `- [x]`, và ghi rõ chỉ số Dice thực đạt + ngày ký vào dòng `CHỐT DUYỆT CỔNG CP-7` để tôi gắn tag `git tag v3.3-phase8-freeze`.
  ```

---

### Phase 8A, Phase 5B, Phase 8B & Phase 8C — Chạy Ma trận Thực nghiệm LUNA16 + LIDC-IDRI & Độ nhạy

| Giai đoạn | Nội dung thực hiện | Chạy thực tế | Audit & Trực tiếp Tick `[x]` vào `PLAN.md` |
|---|---|---|---|
| **Phase 8A** | 2 phiên `RUN_QUEUE` trên Colab `L4` hoàn tất 11 run còn lại của **LUNA16** (`caaf_{sobel,laplacian,dice}`, `pcam_{sobel,laplacian,hausdorff,dice}`, `pa`, `ca`, `caaf_hausdorff_s7`, `caaf_hausdorff_s123`). | `Sinh viên` (~6,5 units) | **`Gemini 4 Hydrogen`** (`Effort: Medium`) soát từng phiên & tick `[x]` từng run + `CP-8A` |
| **Phase 5B** | Chạy `uv run python -m src.data.preprocess_lidc` (`--workers 2`, đọc `D:\`, ghi `E:\`, giữ nguyên `interim` trên SSD `E:\`) + `make_splits` + `pack_h5` $\to$ kiểm toán lưới 32 patch $\to$ up `data/processed/lidc/` (~350 MB) lên Drive. | `Sinh viên` (0 unit, 1,5–2,5g) | **`Gemini 4 Carbon`** (`Effort: High`) kiểm toán bộ `.h5` LIDC, soi lưới 32 patch & tick `[x]` `CP-5B` |
| **Phase 8B** | 2 phiên `RUN_QUEUE` trên Colab `L4` hoàn tất 8 run **LIDC-IDRI** (5 run chính + 3 run Table 6 LIDC). | `Sinh viên` (~8,5 units) | **`Gemini 4 Hydrogen`** (`Effort: Medium`) soát từng phiên & tick `[x]` từng run + `CP-8B` |
| **Phase 8C** | *(Tùy chọn)* Chạy gói thử nghiệm độ nhạy (`S2`, `S3`, `S1`, `S6`) trên LUNA16 theo chỉ định dựa trên kết quả thực tế của 8A/8B. | `Sinh viên` (~1,8–2,5 units) | **`Gemini 4 Neon`** (`Effort: High` — tick `8C.1`) & **`Gemini 4 Hydrogen`** (`Effort: Medium` — tick `8C.2` & `CP-8C`) |

#### ✅ Checklist Phase 8A — 11 Run còn lại trên LUNA16 & Cổng `CP-8A` *(Do **`Gemini 4 Hydrogen`** trực tiếp tick `[x]` từng run sau khi soát log sạch)*
- [x] **`[8A — Run 03/13]`** `luna16 / caaf_sobel_s42` (100/100 ep, 0 NaN, có `last.pt` & `best.pt`; `last` Dice **81.03 ± 19.53%**, `w1=0.273/w2=0.727` | `best` ep 21: **81.78 ± 19.20%**)
- [x] **`[8A — Run 04/13]`** `luna16 / caaf_laplacian_s42` (100/100 ep, 0 NaN, có `last.pt` & `best.pt`; `last` Dice **81.19 ± 19.00%**, `w1=0.411/w2=0.589` | `best` ep 11: **81.43 ± 19.67%**)
- [x] **`[8A — Run 05/13]`** `luna16 / caaf_dice_s42` *(Cầu nối tách bạch `N1`: CAAF + Dice thuần, 100/100 ep, 0 NaN; `last` Dice **81.47 ± 18.89%**, `w1=0.232/w2=0.768` | `best` ep 10: **81.63 ± 19.14%**)*
- [x] **`[8A — Run 06/13]`** `luna16 / pcam_hausdorff_s42` (100/100 ep, 0 NaN, có `last.pt` & `best.pt`; `last` Dice **81.43 ± 19.05%** | `best` ep 51: **81.81 ± 18.71%**)
- [x] **`[8A — Run 07/13]`** `luna16 / pcam_sobel_s42` (100/100 ep, 0 NaN, có `last.pt` & `best.pt`; `last` Dice **81.46 ± 19.00%** | `best` ep 12: **82.37 ± 18.82%**)
- [x] **`[8A — Run 08/13]`** `luna16 / pcam_laplacian_s42` (100/100 ep, 0 NaN, có `last.pt` & `best.pt`; `last` Dice **80.91 ± 19.68%** | `best` ep 16: **82.10 ± 18.74%**)
- [x] **`[8A — Run 09/13]`** `luna16 / pcam_dice_s42` (100/100 ep, 0 NaN, có `last.pt` & `best.pt`; `last` Dice **81.10 ± 19.29%** | `best` ep 7: **82.01 ± 19.23%**)
- [x] **`[8A — Run 10/13]`** `luna16 / pa_resunet_s42` (100/100 ep, 0 NaN, có `last.pt` & `best.pt`; `last` Dice **81.35 ± 18.97%** | `best` ep 12: **82.05 ± 19.19%**)
- [x] **`[8A — Run 11/13]`** `luna16 / ca_resunet_s42` (100/100 ep, 0 NaN, có `last.pt` & `best.pt`; `last` Dice **81.10 ± 19.70%** | `best` ep 10: **82.00 ± 18.86%**)
- [x] **`[8A — Run 12/13]`** `luna16 / caaf_hausdorff_s7` *(Seed phụ đánh giá độ lệch chuẩn, 100/100 ep, 0 NaN; `last` Dice **81.30 ± 19.19%**, `w1=0.212/w2=0.788` | `best` ep 48: **81.60 ± 19.01%**)*
- [x] **`[8A — Run 13/13]`** `luna16 / caaf_hausdorff_s123` *(Seed phụ đánh giá độ lệch chuẩn, 100/100 ep, 0 NaN; `last` Dice **81.88 ± 18.78%**, `w1=0.129/w2=0.871` | `best` ep 59: **82.03 ± 18.29%**)*
- [x] **🔒 CHỐT DUYỆT CỔNG `CP-8A` (Đủ 13/13 Run LUNA16 cùng `commit`)** — *Model chịu trách nhiệm Audit & Tick `[x]`:* **`Gemini 4 Neon` (`Effort: Medium`, thực thi vai Run-Queue Auditor `Prompt 8-C1`)** | *Kết quả & Ngày ký:* **`Đã duyệt — 2026-12-03 — Xác minh trực tiếp 13/13 thư mục trong experiments/luna16/: đủ 100/100 ep liên tục, 0 NaN, đủ last.pt + best.pt + eval_test_{last,best} (n=1200); 11 run 8A cùng commit 93ea34b7 (v3.3-phase8-freeze) + 2 run P7 b609fe5c (khác biệt duy nhất 93ea34b chỉ thêm log, bảo toàn 100% số học). Toàn bộ 13 run ổn định (last 80.91–81.88%, best 81.28–82.37%, 0 outlier; 3-seed caaf_hausdorff mean last 81.39 ± 0.45% / best 81.68 ± 0.32%).`**

#### ✅ Checklist Phase 5B — Tiền xử lý & Đóng gói `.h5` cho LIDC-IDRI & Cổng `CP-5B` *(Do **`Gemini 4 Carbon`** trực tiếp tick `[x]`)*
- [x] **`[5B.1 — Preprocess LIDC-IDRI Full]`** Đã chạy `preprocess_lidc` + `merge_by_scan` trên Local (`D:\` $\to$ `E:\`); hoàn tất `1.015/1.018` scan (`880` scan dương tính / `872` BN / `2.647` cụm nốt, sinh **`14.664` patch**); `errors.csv` có **0 lỗi hệ thống nghiêm trọng** (chỉ loại hợp lệ 3 scan lỗi gốc TCIA bị trùng lát `z`: `LIDC-IDRI-0085`, `0146`, `0572` — đúng 4 cụm / 32 lát so với khảo sát `2.651` cụm / `14.696` lát); 8 bệnh nhân có 2 scan CT (`188` patch) đạt `188/188` `patch_id` duy nhất (0 trùng lặp); giữ nguyên `interim/lidc` trên SSD `E:\`.
- [x] **`[5B.2 — Split Patient-level LIDC]`** `data/splits/lidc.json` (`seed=2024`, `mode=patient`): `train = 11.988` patch (`709` BN / `715` scan), `val = 1.466` patch (`79` BN / `79` scan), `test = 1.200` patch (`84` BN / `86` scan), `dropped = 10` patch (`BN ranh giới LIDC-IDRI-0484`); `patient_overlap == 0` tuyệt đối trên cả 3 cặp `train / val / test`; phân bố đường kính cân bằng (`10,05 / 9,63 / 9,55 mm`).
- [x] **`[5B.3 — Pack HDF5 & Kiểm toán lưới 32 patch LIDC]`** `data/processed/lidc/{train,val,test}.h5` + `manifest.json` (`119,85 MB`, commit `93ea34b7`) khớp SHA-256 100%, `image ∈ [0, 1]`, `0 NaN`, `0` mask rỗng, `dist == 0` bên trong mask và `dist > 0` ngoài mask đúng 100%, `patch_id` sắp xếp tăng dần; ảnh lưới 32 patch `grid_32_patches.png` đạt chuẩn thị giác y khoa (ôm khít viền nốt đặc, nốt kính mờ, nốt hang có lỗ rỗng trong lòng và nốt sát màng phổi).
- [x] **🔒 CHỐT DUYỆT CỔNG `CP-5B`** — *Model chịu trách nhiệm Audit & Tick `[x]`:* **`Gemini 4 Carbon` (`Effort: High`)** | *Kết quả Audit (số patch train/val/test) & Ngày ký:* **`Đã duyệt bởi Gemini 4 Carbon (High) — 2026-12-02 — LIDC-IDRI: train=11.988 (709 BN) / val=1.466 (79 BN) / test=1.200 (84 BN) / dropped=10, 0% patient leak, SHA-256 & EDT 100% OK`**

#### ✅ Checklist Phase 8B — 8 Run trên LIDC-IDRI & Cổng `CP-8B` *(Do **`Gemini 4 Hydrogen`** trực tiếp tick `[x]` từng run sau khi soát log sạch)*
- [x] **`[8B — Run 01/08]`** `lidc / baseline_resunetpp_s42` (100/100 ep, 0 NaN, có `last.pt` & `best.pt`; `last` Dice **76.08 ± 21.22%** | `best` ep 9: **77.37 ± 20.19%**)
- [x] **`[8B — Run 02/08]`** `lidc / pa_resunet_s42` (100/100 ep, 0 NaN, có `last.pt` & `best.pt`; `last` Dice **75.60 ± 22.13%** | `best` ep 12: **77.36 ± 20.67%**)
- [x] **`[8B — Run 03/08]`** `lidc / ca_resunet_s42` (100/100 ep, 0 NaN, có `last.pt` & `best.pt`; `last` Dice **75.86 ± 21.88%** | `best` ep 23: **77.12 ± 20.45%**)
- [x] **`[8B — Run 04/08]`** `lidc / pcam_dice_s42` (100/100 ep, 0 NaN, có `last.pt` & `best.pt`; `last` Dice **75.85 ± 21.45%** | `best` ep 17: **77.29 ± 20.30%**)
- [x] **`[8B — Run 05/08]`** `lidc / caaf_hausdorff_s42` (100/100 ep, 0 NaN, có `last.pt` & `best.pt`; `last` Dice **75.49 ± 22.25%**, `w1=0.422/w2=0.578` | `best` ep 38: **76.16 ± 21.86%**)
- [x] **`[8B — Run 06/08]`** `lidc / caaf_sobel_s42` *(Mở rộng Table 6 trên LIDC, 100/100 ep, 0 NaN; `last` Dice **75.86 ± 21.73%**, `w1=0.459/w2=0.541` | `best` ep 12: **77.23 ± 20.77%**)*
- [x] **`[8B — Run 07/08]`** `lidc / caaf_laplacian_s42` *(Mở rộng Table 6 trên LIDC, 100/100 ep trong `train.log` & `last.pt` ep 100, 0 NaN; `last` Dice **75.97 ± 22.07%**, `w1=0.234/w2=0.766` | `best` ep 12: **77.82 ± 20.18%** — lưu ý bản local `train_log.csv` bị trễ đồng bộ Drive dừng ở dòng 97/100, cần đồng bộ lại 3 dòng 98–100 từ Drive/`train.log` trước khi vẽ Fig. 2b)*
- [x] **`[8B — Run 08/08]`** `lidc / caaf_dice_s42` *(Cầu nối tách bạch AAC vs Hausdorff trên LIDC, 100/100 ep, 0 NaN; `last` Dice **76.43 ± 20.91%**, `w1=0.429/w2=0.571` | `best` ep 9: **77.62 ± 20.05%**)*
- [x] **🔒 CHỐT DUYỆT CỔNG `CP-8B` (Đủ 8/8 Run LIDC-IDRI cùng `commit`)** — *Model chịu trách nhiệm Audit & Tick `[x]`:* **`Gemini 4 Neon` (`Effort: Medium`, thực thi vai Run-Queue Auditor `Prompt 8-C1`)** | *Kết quả & Ngày ký:* **`Đã duyệt — 2026-12-04 — Xác minh trực tiếp 8/8 thư mục trong experiments/lidc/: tất cả cùng commit đóng băng 93ea34b7 (v3.3-phase8-freeze), đủ 100/100 ep trong train.log & last.pt, 0 NaN, đủ last.pt + best.pt + eval_test_{last,best} (n=1200, kèm preds.npz). Toàn bộ 8 run ổn định (last 75.49–76.43%, best 76.16–77.82%, 0 outlier, biên độ giảm ~5% so với LUNA16 khớp xu hướng bài báo). Lưu ý nhỏ: đồng bộ lại 3 dòng cuối (ep 98–100) của lidc/caaf_laplacian_s42/train_log.csv trước khi vẽ Figure 2b ở Phase 9.`**

#### ✅ Checklist Phase 8C *(Tùy chọn)* — Thử nghiệm Độ nhạy `S*` & Cổng `CP-8C` *(Mục `8C.1` do `Gemini 4 Neon` / `Gemini 4 Carbon` tick; `8C.2` & `CP-8C` do `Gemini 4 Hydrogen` tick)*
- [x] **`[8C.1 — Chốt danh mục Độ nhạy]`** `Gemini 4 Carbon (High)` đã phân tích độ chênh lệch `Δ` trên toàn bộ 21 run (`LUNA16` `~81.4%` vs `90.88%`, `LIDC` `~76.0%` vs `85.92%`, `Hausdorff Pred/GT` co còn `0.875 / 0.775`) và cùng Sinh viên chốt **Gói Tiêu chuẩn Tinh gọn (5 run trên `LUNA16`, `seed=42`)**: ① `baseline_resunetpp_s42__s1-slice` & ② `caaf_hausdorff_s42__s1-slice` (`S1: slice-level split` trong `data/processed_s1_slice/luna16/`, đã đóng gói & kiểm SHA-256 local); ③ `caaf_hausdorff_s42__s3-karimi-sq` (`--set loss.hausdorff_mode=karimi_sq`); ④ `caaf_hausdorff_s42__s3-lam-0.2` (`--lambda 0.2`); ⑤ `caaf_hausdorff_s42__imp-karimi-aug-cos` (`karimi_sq` + `--augment` D4 + `scheduler=cosine`). *(Ký chốt `8C.1`: 2026-12-05 — `Gemini 4 Carbon`, ngoài ra `S2: best vs last` đã hoàn tất trên cả 21 run).*
- [x] **`[8C.2 — Hoàn tất các Run Độ nhạy được chọn]`** Đã chạy và đánh giá xong toàn bộ 5/5 run `S*` được chọn trong Gói Tiêu chuẩn Tinh gọn trên `LUNA16` (`seed=42`, cùng commit `93ea34b7`, đủ `100/100` ep, `0` NaN, đủ `last.pt` + `best.pt` + `eval_test_{last,best}/results.json`): ① `baseline_resunetpp_s42__s1-slice` (`last` Dice **86.10 ± 12.56%**, gộp **90.07%** | `best` ep 31: **86.31 ± 12.53%**); ② `caaf_hausdorff_s42__s1-slice` (`last` Dice **84.11 ± 14.98%**, gộp **88.26%**, `w1=0.181/w2=0.819` | `best` ep 100: **84.11 ± 14.98%**); ③ `caaf_hausdorff_s42__s3-karimi-sq` (`last` Dice **81.31 ± 18.81%**, `Pred/GT=0.9453`, `w1=0.314/w2=0.686` | `best` ep 30: **81.64 ± 19.07%**); ④ `caaf_hausdorff_s42__s3-lam-0.2` (`last` Dice **81.83 ± 18.50%**, `Pred/GT=0.9514`, `w1=0.252/w2=0.748` | `best` ep 20: **82.12 ± 18.78%**); ⑤ `caaf_hausdorff_s42__imp-karimi-aug-cos` (`last` Dice **83.80 ± 16.26%**, `+2.81%` vs `caaf_hausdorff_s42`, `p=1.27e-15`, `Pred/GT=0.9654`, rỗng `1/1200`, `w1=0.239/w2=0.761` | `best` ep 60: **83.62 ± 16.44%**, rỗng `0/1200`).
- [x] **🔒 CHỐT DUYỆT CỔNG `CP-8C`** — *Model chịu trách nhiệm Audit & Tick `[x]`:* **`Gemini 4 Hydrogen` (`Effort: Medium`, thực thi vai Run-Queue Auditor `Prompt 8-C1`)** | *Gói `S*` đã chạy & Ngày ký:* **`Đã duyệt — 2026-12-07 — Xác minh trực tiếp 5/5 thư mục experiments/luna16/*__*: tất cả cùng commit đóng băng 93ea34b7, đủ 100/100 ep trong train_log.csv, 0 NaN (baseline chỉ NaN ở các cột CAAF/Hausdorff không áp dụng), đủ last.pt + best.pt + eval_test_{last,best}/results.json trên đúng tập test tương ứng (n_patients=461 cho S1 slice-split; n_patients=94 cho S3 & imp-karimi-aug-cos). Toàn bộ 5 run ổn định, 0 outlier, giải thích rõ cơ chế chênh lệch Δ (S1 slice-split đẩy Dice gộp lên 90.07%, trong khi Karimi + D4 Aug + Cosine cải thiện thực chất trên 0% patient leak lên 83.80%).`**

#### 📋 Bộ Prompt chuẩn của Phase 5B & Phase 8

- **`Prompt 5B-R1` — Gửi `Gemini 4 Carbon` (`Effort: High`) nghiệm thu bộ `.h5` LIDC-IDRI & Tick `[x]` Cổng `CP-5B`**:
  ```text
  Tôi đã chạy xong tiền xử lý, chia tập và đóng gói HDF5 cho LIDC-IDRI trên máy Local tại `data/interim/lidc/`, `data/splits/lidc.json` và `data/processed/lidc/`.
  Hãy đọc `data/interim/lidc/preprocess_summary.json`, `errors.csv`, `data/splits/lidc.json`, `data/processed/lidc/manifest.json` và kiểm tra trực tiếp tệp `.h5` + ảnh lưới 32 patch LIDC-IDRI để nghiệm thu Cổng `CP-5B`:
  1. Xác nhận `errors.csv` 0 lỗi nghiêm trọng, `test.h5` đúng 1.200 patch, `patient_overlap == 0` trên cả 3 cặp `train/val/test`, 8 bệnh nhân có 2 scan CT không trùng `patch_id`, và SHA-256 khớp 100%.
  2. Quan sát bằng mắt ảnh lưới 32 patch LIDC-IDRI: ảnh CT đúng thang `[0, 1]`, đường viền đồng thuận `>= 50%` bám đúng nốt phổi, `dist == 0` bên trong mask đúng 100%.
  3. Thực thi trách nhiệm Ký nhận vào `docs/PLANNING/PLAN.md`:
     - Nếu còn lỗi: GIỮ NGUYÊN `- [ ]` và nêu rõ cách khắc phục.
     - Nếu ĐẠT 100%: mở trực tiếp `docs/PLANNING/PLAN.md`, đổi toàn bộ các ô `- [ ]` của `Checklist Phase 5B & Cổng CP-5B` sang `- [x]` và ghi thống kê `train/val/test` + ngày ký vào dòng `CHỐT DUYỆT CỔNG CP-5B`.
  ```

- **`Prompt 8-C1` — Gửi `Gemini 4 Hydrogen` (`Effort: Medium`, trong Antigravity) soát nhanh từng phiên `RUN_QUEUE` & Tick `[x]` các Run hoàn thành (`CP-8A / CP-8B / CP-8C`)**:
  ```text
  Tôi vừa chạy xong một phiên `RUN_QUEUE` trên Colab L4. Dưới đây là dòng tổng kết cuối của từng run (hoặc kết quả đánh giá sơ bộ từ `11_colab_evaluate.ipynb`):
  <DÁN TÓM TẮT CÁC RUN VỪA CHẠY XONG VÀO ĐÂY>

  Bạn đóng vai trò Run-Queue Auditor chịu trách nhiệm kiểm tra và cập nhật tiến độ vào `docs/PLANNING/PLAN.md`:
  1. Kiểm tra xem từng run vừa chạy đã đủ 100/100 epoch, 0 NaN, có đủ `last.pt` + `best.pt`, và cùng một mã `commit` chưa?
  2. Xu hướng tương quan giữa các mô hình có hợp lý không, có run nào bị sụp đổ bất thường (outlier) cần chạy lại hoặc kiểm tra log chi tiết không?
  3. Thực thi trách nhiệm Ký nhận vào `docs/PLANNING/PLAN.md`:
     - Với bất kỳ run nào bị lỗi/NaN/chưa đủ 100 epoch: GIỮ NGUYÊN `- [ ]` cho run đó và hướng dẫn tôi `--resume` hoặc chạy lại.
     - Với những run đã hoàn thành sạch 100%: hãy mở trực tiếp `docs/PLANNING/PLAN.md`, đổi ô `- [ ]` của đúng những run đó sang `- [x]` (kèm ghi chú ngắn `Dice=...%`). Khi toàn bộ các run của `Phase 8A` (hoặc `8B`, `8C`) đều đã `[x]`, hãy tick `[x]` luôn vào dòng `CHỐT DUYỆT CỔNG CP-8A` (hoặc `CP-8B`, `CP-8C`).
  ```

- **`Prompt 8C-W1` — Gửi `Gemini 4 Neon` (`Effort: High`, hoặc `Gemini 4 Carbon`) quyết định gói Độ nhạy Phase 8C & Tick `[x]` mục `8C.1`**:
  ```text
  Tôi đã hoàn thành các run chính của LUNA16 và LIDC-IDRI (hiện quỹ Colab còn <SỐ_UNIT_CÒN_LẠI> Compute Units). Dưới đây là bảng kết quả sơ bộ `compare_table5.md`, `compare_table6.md`, `compare_table7.md` trên cả `last` và `best` (S2):
  <DÁN 3 BẢNG KẾT QUẢ SƠ BỘ VÀO ĐÂY>

  1. Dựa trên độ chênh lệch `Δ (ta − bài báo)` thực tế ở các bảng trên và ngân sách Compute Units còn lại, hãy tư vấn nên chạy những thử nghiệm nào trong gói Phase 8C (`S3: soft_pg_detach_gp`, `S1: slice split`, `S6: plateau scheduler`, `S5: center jitter`) để giải thích thuyết phục nhất các điểm chênh lệch trong chương Bàn luận Niên luận KHMT, kèm cấu hình `EXTRA_SET` chính xác cần đặt vào `10_colab_train.ipynb`.
  2. Sau khi chốt danh mục, hãy mở trực tiếp `docs/PLANNING/PLAN.md` để tick `[x]` vào mục `[8C.1 — Chốt danh mục Độ nhạy]` (và nếu bạn kết luận không cần chạy thêm run nào ở 8C thì tick `[x]` luôn cho `8C.2` & `CP-8C` kèm ghi chú `Bỏ qua có chủ đích — kết quả chính đã đầy đủ`).
  ```

---

### Phase 9 — Đánh giá Toàn diện, Kiểm định Thống kê, Hình ảnh & Hoàn thiện Báo cáo Niên luận

| Mã việc | Nội dung thực hiện | Chạy / Soạn thảo (`Worker`) | Audit & Trực tiếp Tick `[x]` (`Reviewer`) |
|---|---|---|---|
| **9.1–9.3** | Chạy `11_colab_evaluate.ipynb` (`"ALL"`, `["last", "best"]`) và `12_colab_stats_figures.ipynb` xuất đủ bảng Markdown, JSON t-test/Wilcoxon, Figure 2, Figure 3, lọc 6 ca `C1–C5` vẽ `diffmap` + `gradcam` (`aaf1..3`) + `weights`; tải toàn bộ `reports/` về `E:\...\MV_CAAFNet\reports\`; kiểm toán trực quan từng ảnh `.png` & phân tích học thuật. | `Sinh viên` (~1,2 units) + **`Gemini 4 Carbon`** (`Effort: High`) | **`Gemini 4 Carbon`** (`Effort: High`) kiểm toán toàn bộ hình ảnh/bảng & tick `[x]` `9.1–9.3` |
| **9.4** | Viết hoàn chỉnh `README.md` chuẩn công bố khoa học (hướng dẫn chạy với `uv` & Colab, bảng giả định `[P]/[A]/[F]`, bảng kết quả thật, phân tích điểm mù `N1–N9`, giới hạn `MEF-PN35`); đối soát số học từng con số lần cuối. | **`Claude Sonnet 5.5`** (`Effort: Medium`) | **`Claude Opus 5.5`** (`Effort: Medium`) đối soát số học độc lập 100%, xác nhận fix lỗi (nếu có) & tick `[x]` `9.4` + **`CP-9`** |

#### ✅ Checklist Phase 9 & Cổng Nghiệm thu Cuối cùng `CP-9` *(Mục `9.1–9.3` do `Gemini 4 Carbon` tick; `9.4` & `CP-9` do **`Claude Opus 5.5`** trực tiếp tick `[x]` sau khi đối soát số học 100%)*
- [x] **`[9.1 — Đánh giá Toàn diện & Bảng Thống kê]`** Đã sinh đầy đủ `compare_table5.md`, `compare_table6.md`, `compare_table7.md`, `seed_variance.md`, `sensitivity.md`, `model_params.md` và `reports/stats/*.json` (Paired t-test + Wilcoxon signed-rank, đủ 9 cặp kiểm định trên `n = 1.200` patch test). *(Đã audit & ký nhận bởi `Gemini 4 Carbon (High)` — 2026-12-07)*
- [x] **`[9.2 — Kiểm toán Trực quan Toàn bộ Hình ảnh]`** `Gemini 4 Carbon` đã mở xem trực tiếp từng tệp `.png` trong `reports/figures/` (**45/45 ảnh**: `Figure 2`, `Figure 3`, `weights`, `diffmap`, `gradcam` 3 tầng `aaf1..3` trên 6 ca `C1–C5` riêng từng tập LUNA16 & LIDC-IDRI; đã đồng bộ đủ 100/100 ep cho `fig2_loss_dice_laplacian.png` và chuẩn hóa `fontsize=9.5` cho `dotplot`/`weights`): không có ảnh rỗng, không cắt chữ, bản đồ nhiệt Grad-CAM hội tụ đúng vùng nốt phổi. *(Đã audit & ký nhận bởi `Gemini 4 Carbon (High)` — 2026-12-07)*
- [x] **`[9.3 — Bản Tổng hợp Luận điểm Niên luận]`** Đã hoàn thành bản phân tích học thuật đối chiếu định tính + định lượng phục vụ viết Chương Thực nghiệm & Bàn luận cuốn Niên luận KHMT (`CT208E`), lưu trữ chuẩn tắc tại `reports/thesis_synthesis.md`. *(Đã audit & ký nhận bởi `Gemini 4 Carbon (High)` — 2026-12-07)*
- [x] **`[9.4 — Hoàn thiện README.md & Sao lưu Dữ liệu]`** `Claude Sonnet 5.5` đã viết hoàn chỉnh `README.md`; `Claude Opus 5.5` đã đối soát tự động khớp 100% từng con số thập phân với `reports/*.md` & `stats/*.json`; `uv run pytest -q` xanh sạch; đã sao lưu `experiments/` & `reports/` về SSD `E:\` và HDD `D:\`. *(Đối soát bởi `Claude Opus 5.5` — 2026-12-07: 110/110 dòng bảng README khớp nguyên văn 6 tệp `reports/*.md`; `src.report` chạy lại từ `experiments/` Local cho 5 bảng giống hệt; số trong lời bình tính lại từ `results.json` / `per_patch_metrics.csv` / `train_log.csv` / `data/splits` đều khớp. Đã sửa 5 chỗ trong README: kích thước gói `.h5` (65,74 / 119,85 / 185,6 MiB), ô LIDC-IDRI mức nốt/bệnh nhân ở 4.3 (`+0,48`, `p = 0,155`; `−0,19`, `p = 0,604`), mô tả 5 run độ nhạy ở 4.6, tiêu chí 2 ở 4.9. `uv run pytest -q`: 336 passed, 36 skipped (torch). Sao lưu `D:\BACKUP\MV_CAAFNet\{experiments,reports}` (2,8 GB, 452/452 tệp khớp SHA-256, danh sách ở `SHA256SUMS.txt`).)*
- [x] **🏆 CHỐT DUYỆT CỔNG NGHIỆM THU CUỐI CÙNG `CP-9` (HOÀN THÀNH PHỤC DỰNG BÀI BÁO CAAF-RESUNET)** — *Model chịu trách nhiệm Numerical Cross-Audit & Tick `[x]` cuối cùng:* **`Claude Opus 5.5` (`Effort: Medium`)** | *Mã Commit/Tag hoàn thành & Ngày ký:* **`Đã duyệt bởi Claude Opus 5.5 — 2026-12-07 — 26/26 run (mã thực nghiệm v3.3-phase8-freeze = 93ea34b, 2 run Phase 7 ở b609fe5); bàn giao Phase 9 trên nền commit c95723a, các tệp README/reports/PLAN/SPECS/notebook 12/src/visualize.py (chỉ fontsize, không đổi số học) cần commit chung. Ghi nhận cho người đọc: reports/thesis_synthesis.md (Gemini 4 Carbon) còn 4 sai lệch số chưa sửa — "10/10" run CAAF (đúng 14/14), chênh bài báo "3,30–4,96" (đúng 0,04–4,96), Train Dice "94,5–95,5 % mọi mô hình" (LIDC 92,19–93,58; Hausdorff 83,32–87,18), "461/461" BN test có lát cùng nốt trong train (đúng 457/461) — README là nguồn số chuẩn.`**

#### 📋 Bộ Prompt chuẩn của Phase 9

- **`Prompt 9-W1` — Gửi `Gemini 4 Carbon` (`Effort: High`, trong Antigravity) kiểm toán toàn bộ Bảng + Hình ảnh & Tick `[x]` mục `9.1 → 9.3`**:
  ```text
  Tôi đã tải toàn bộ thư mục `reports/` từ Google Drive về máy Local tại `reports/` (gồm `compare_table5.md`, `compare_table6.md`, `compare_table7.md`, `seed_variance.md`, `sensitivity.md`, `model_params.md`, `stats/*.json` và toàn bộ hình ảnh trong `reports/figures/`).
  Bạn đóng vai trò Chief Scientific & Visual Auditor cho mục `9.1 → 9.3`:
  1. Đánh giá 4 tiêu chí định tính bắt buộc và mức sai lệch định lượng trên cả LUNA16 và LIDC-IDRI (bao gồm cả ý nghĩa thống kê `t-statistic`, `p-value` paired t-test và Wilcoxon ở Table 6, cũng như vai trò cầu nối của `caaf_dice` ở Table 7).
  2. Mở xem trực tiếp từng tệp ảnh `.png` trong `reports/figures/`: Figure 2 (`loss`), Figure 3 (`dotplot`), `weights`, `diffmap` và `gradcam` ở cả 3 tầng `aaf1, aaf2, aaf3` trên các ca đại diện `C1–C5` (kiểm tra xem có hình nào bị lỗi hiển thị, cắt chữ, bản đồ Grad-CAM rỗng, hoặc ca `C1–C5` chưa tiêu biểu cần đổi `PATCH_IDS` vẽ lại không).
  3. Viết bản tổng hợp luận điểm khoa học sắc bén (gồm giải thích các điểm mù `N1–N9` và kết quả độ nhạy) để làm chất liệu viết Chương Thực nghiệm & Bàn luận của cuốn Niên luận ngành KHMT.
  4. Thực thi trách nhiệm Ký nhận vào `docs/PLANNING/PLAN.md`:
     - Nếu có hình ảnh cần vẽ lại hoặc bảng thiếu dữ liệu: GIỮ NGUYÊN `- [ ]` và chỉ dẫn cách chạy lại cell tương ứng.
     - Khi toàn bộ bảng và hình ảnh đã đạt chuẩn công bố khoa học: hãy mở trực tiếp `docs/PLANNING/PLAN.md` và đổi các ô `- [ ]` của `9.1`, `9.2`, `9.3` sang `- [x]` (giữ nguyên `- [ ]` ở `9.4` và `CP-9` để `Claude Opus 5.5` tick sau khi kiểm toán `README.md`).
  ```

- **`Prompt 9-W2` — Gửi `Claude Sonnet 5.5` (`Effort: Medium`) viết hoàn chỉnh `README.md` từ dữ liệu thực tế**:
  ```text
  Hãy đọc toàn bộ kết quả thực nghiệm thực tế đã sinh trong `reports/*.md`, `docs/PLANNING/OPEN_ISSUES.md` (v3.0) và `docs/PLANNING/SPECS.md` (v3.2). Lưu ý: bạn đóng vai Author của `README.md` nên KHÔNG tự ý tick `[x]` vào `docs/PLANNING/PLAN.md` (`Claude Opus 5.5` sẽ đối soát số học độc lập và tick `[x]` chốt `CP-9`). Hãy viết lại hoàn chỉnh tệp `README.md` ở gốc dự án bằng tiếng Việt học thuật, rõ ràng, chuyên nghiệp (phục vụ nộp Niên luận ngành Khoa học máy tính CT208E), gồm đầy đủ:
  1. Giới thiệu đề tài phục dựng CAAF-ResUNet, kiến trúc kho mã nguồn và nguyên tắc không gộp/train chéo LUNA16 ⊂ LIDC-IDRI.
  2. Thống kê bộ dữ liệu thực tế sau tiền xử lý & chia tập (số bệnh nhân, số scan, số patch `train/val/test/dropped`, 0% rò rỉ bệnh nhân).
  3. Bảng tổng hợp đầy đủ các giả định & hiệu chỉnh kỹ thuật `[P] / [A] / [F]` (bao gồm các phát hiện `N1–N9` và lý do không phục dựng tập nội bộ `MEF-PN35`).
  4. Kết quả thực nghiệm đối chiếu trực tiếp với bài báo (nhúng số liệu chính xác từ `reports/compare_table{5,6,7}.md`, `seed_variance.md`, `sensitivity.md`, `model_params.md` — TUYỆT ĐỐI không tự làm tròn sai khác với tệp gốc).
  5. Hướng dẫn tái lập đầu-cuối (cả luồng Local quản lý bằng `uv` trên `D:\ -> E:\` và luồng 5 Colab Notebooks).
  ```

- **`Prompt 9-R1` — Gửi `Claude Opus 5.5` (`Effort: Medium`) Kiểm toán Số học Độc lập Lần cuối & Tick `[x]` Chốt `CP-9`**:
  ```text
  Bạn đóng vai trò Final Numerical Auditor chịu trách nhiệm nghiệm thu và ký đóng dự án tại Cổng `CP-9`:
  1. Đối chiếu tự động từng con số trong `README.md` và bản phân tích của Gemini 4 Carbon với dữ liệu nguồn trong `reports/compare_table{5,6,7}.md`, `reports/seed_variance.md`, `reports/sensitivity.md` và `reports/stats/*.json` — phát hiện bất kỳ con số nào chép nhầm, lệch dấu `Δ`, nhầm `last` với `best`, hoặc nhầm giữa LUNA16 và LIDC-IDRI.
  2. Nếu phát hiện bất kỳ sai sót số học nào trong `README.md`: hãy sửa trực tiếp cho khớp 100% với tệp nguồn và xác nhận lại lần nữa.
  3. Chạy `uv run pytest -q` và `git status` để xác nhận kho mã xanh sạch.
  4. Sau khi mọi con số khớp tuyệt đối 100% và `pytest` xanh: hãy mở trực tiếp `docs/PLANNING/PLAN.md`, xác nhận các cổng từ `CP-0B` đến `CP-8B` và mục `9.1–9.3` đã `[x]`, sau đó đổi `- [ ]` sang `- [x]` cho mục `9.4` và dòng `🏆 CHỐT DUYỆT CỔNG NGHIỆM THU CUỐI CÙNG CP-9` kèm tên model `Claude Opus 5.5` và ngày hoàn thành!
  ```

---

## 5. Sơ đồ Luồng Phối hợp Đa Mô hình & Quy tắc Vàng Vận hành

```mermaid
flowchart TD
    P0B["Phase 0B (Local uv)<br/>Làm: Opus 5.5 | Test: Sonnet 5.5<br/>Audit & Tick [x] CP-0B: Gemini 4 Carbon"] --> P1["Phase 1 (Local D: -> E:)<br/>Chạy: Sinh viên | Soi ảnh: Gemini 4 Carbon<br/>Cross-check & Tick [x] CP-1: Sonnet 5.5"]
    P1 --> P5A["Phase 5A LUNA16 (Local D: -> E:)<br/>Tick nháp 5A.1: Gemini 4 Hydrogen<br/>Audit ảnh & Tick [x] CP-5A: Gemini 4 Carbon"]
    P5A --> P6["Phase 6 Kiểm thử GPU (Colab T4/L4 ~1.0u)<br/>Chạy: Sinh viên | Fix (nếu lỗi): Opus 5.5<br/>Audit & Tick [x] CP-6: Gemini 4 Neon"]
    P6 --> P7["Phase 7 Kiểm chứng 2 Run (Colab L4 ~1.5u)<br/>Phân tích hội tụ: Gemini 4 Carbon<br/>Phản biện code & Tick [x] CP-7: Opus 5.5"]
    P7 --> P8A["Phase 8A LUNA16 11 Run (Colab L4 ~6.5u)<br/>Chạy: Sinh viên<br/>Soát log & Tick [x] từng run CP-8A: Gemini 4 Hydrogen"]
    P7 --> P5B["Phase 5B LIDC (Local D: -> E:, ~350 MB .h5)<br/>Chạy: Sinh viên<br/>Audit ảnh & Tick [x] CP-5B: Gemini 4 Carbon"]
    P5B --> P8B["Phase 8B LIDC 8 Run (Colab L4 ~8.5u)<br/>Chạy: Sinh viên<br/>Soát log & Tick [x] từng run CP-8B: Gemini 4 Hydrogen"]
    P8A --> P8C["Phase 8C Độ nhạy S1-S6 (~2.5u)<br/>Tick 8C.1: Gemini 4 Neon | Tick CP-8C: Gemini 4 Hydrogen"]
    P8B --> P9["Phase 9 Tổng kết & Báo cáo (~1.2u)<br/>Soi hình & Tick 9.1-9.3: Gemini 4 Carbon<br/>Viết README: Sonnet 5.5 | Audit số & Tick [x] CP-9: Opus 5.5"]
    P8C --> P9
```

### 5 Quy tắc Vàng hàng ngày
1. **Làm không tự Tick — Chỉ Reviewer Tick `[x]` sau khi Audit sạch lỗi**: Luôn giữ kỷ luật 4 mắt trong `PLAN.md` (Mục 3.3) để bảng tiến độ phản ánh trung thực 100% chất lượng đã kiểm chứng.
2. **Chuẩn hóa lệnh Local bằng `uv`**: Luôn chạy qua `uv run pytest -q` và `uv run python -m src.<module> ...` trên SSD `E:\` (cài gói lần đầu bằng `uv pip install -r requirements-local.txt`).
3. **Giữ nguyên `data/interim/` trên SSD `E:\`**: Vì tổng toàn bộ dự án chỉ tốn **~4,4 GB / > 70 GB trống** trên `E:\`, không xóa `interim` để luôn có thể đóng gói lại `.h5` trong 15 giây.
4. **Chọn đúng `L4 Standard RAM` (hoặc `T4 + --amp`) & bật `_AUTO_DISCONNECT`**: Bảo vệ tuyệt đối ngân sách 160 Compute Units, giữ lại > 130 units cho giai đoạn nghiên cứu mở rộng tiếp theo.
5. **Đóng băng mã nguồn sau `CP-7`**: Gắn tag `git tag v3.3-phase8-freeze` ngay sau khi `Claude Opus 5.5` tick `[x]` vào `CP-7` để mọi bảng số liệu Phase 8–9 có tính nhất quán 100%.
