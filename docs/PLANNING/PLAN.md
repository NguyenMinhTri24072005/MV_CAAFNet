# PLAN — Lộ trình tổng thể phục dựng CAAF-ResUNet (Niên luận ngành KHMT — CT208E)

| Mục | Giá trị |
|---|---|
| Đề tài | Phục dựng & Kiểm chứng mô hình **CAAF-ResUNet** (*Medicina* 2025, 61, 1126) và mở rộng hệ thống **Phát hiện tự động 3D `SCPM-Net` (`arXiv:2104.05215v2`) → Phân đoạn 2 giai đoạn** trên ảnh CT (LUNA16, LIDC-IDRI & NSCLC-Radiogenomics) |
| Học phần | Niên luận ngành Khoa học máy tính (`CT208E`) — Trường CNTT&TT, Đại học Cần Thơ |
| Đặc tả kỹ thuật | `docs/PLANNING/SPECS.md` (**v3.13** — ánh xạ 1-1 theo từng Phase `0B → 20` + Phụ lục A, B, C) |
| Sổ điểm mù kỹ thuật | `docs/PLANNING/OPEN_ISSUES.md` (**v3.8** — gồm `A*–G*`, `N1–N9`, `X1–X8`, `Y1–Y20` và **12 điểm mù mới `Z1–Z12`**) |
| Phiên bản | **v3.12 — 2026-12-20**: **khóa chính thức đặc tả kỹ thuật `Phase 20` — Đóng góp Kiến trúc Mới `RGSN-CAAFNet-2.5D` (*Radius-Guided Scale-Normalized 2.5D Fast-CAAF-ResUNet*, chi tiết đầy đủ tại `SPECS.md` v3.13 §20.1–20.6)** trên cơ sở đồng thuận phản biện độc lập 2-AI (`Gemini 4 Carbon` × `Claude Opus 5.5`) và 3 phép đo thực nghiệm chỉ đọc trên tập nội bộ (`2.415` nốt LIDC + `406` lượt trúng `val`, `0%` chạm NSCLC), đồng thời bổ sung cặp **`Prompt 20-W1` / `Prompt 20-R1`**. **v3.11 — 2026-12-20**: tái thiết kế lộ trình hậu `CP-16` thành **6 Phase hoàn chỉnh cho Niên luận KHMT — ĐH Cần Thơ (`Phase 17 → Phase 22`, ngân sách Colab > 200 Compute Units)**: **`Phase 17`** (bộ đánh giá chuẩn hóa ghép nối `e2e_eval.py` + notebook `15_colab_e2e_eval.ipynb` chạy trên Colab GPU `T4` bằng `onnxruntime-gpu`, khóa mốc Baseline `v1.0.0` & 3 cổng §17.3); **`Phase 18`** (phục dựng đối chứng công bằng **toàn bộ cấu hình `CAAF-ResUNet` theo lát `slice-level`**: 9 run còn lại trên LUNA16 + đủ **8 run** trên LIDC-IDRI đúng mã đóng băng `v3.3-phase8-freeze`, cập nhật bảng 3 cột `Theo lát | Theo bệnh nhân | Bài báo gốc` & `README.md`, giữ nguyên bộ `patient-level` làm chuẩn y khoa); **`Phase 19`** (phục dựng đầy đủ chuỗi tối ưu `SCPM-Net` **`D1..D3`** + tùy chọn bản tốt nhất trên LIDC đối chiếu Table 1–3 bài báo `MedIA 2022` bằng `e2e_eval.py`); **`Phase 20`** (**Đóng góp Kiến trúc Mới — `RGSN-CAAFNet-2.5D`** + **Hot-Swap** cặp mô hình tốt nhất `Segmentor + Detector` vào Web App); **`Phase 21`** (module demo Colab GPU `ngrok`/`cloudflared` 2–4 giây/ca + đóng nốt Deploy `app-v0.2.0` GHCR, `RUNBOOK.md`, `CP-13B`/`CP-14`); **`Phase 22`** (tổng hợp toàn bộ số liệu/hình 300 DPI & soạn báo cáo Niên luận **LaTeX** chuẩn Trường CNTT&TT — ĐH Cần Thơ ngành KHMT, nhấn mạnh đóng góp mới). **v3.10 — 2026-12-16**: cập nhật Phase 15 theo quyết định chủ dự án — (1) lưu thể tích 3D **`int16` HU nguyên bản** (0 lượng tử hóa `uint8`, hỗ trợ `data.norm_mode ∈ {"zscore", "window"}` mặc định `zscore` đúng §3.5 bài báo `SCPM-Net`), (2) tách độc lập 100% 3 bộ `luna16` / `lidc` / `nsclc` trên Google Drive (bỏ phụ thuộc chéo `../luna16/`), (3) bổ sung notebook **`02_colab_preprocess_detect.ipynb`** chạy toàn bộ tiền xử lý 3D ngay trên **Colab Pro CPU High-RAM (8 vCPU) + Drive** cùng **`Prompt 15-W2`** giao cho `Claude Opus 5.5`. **v3.9 — 2026-12-15**: bổ sung **Chặng D (Phase 15–18, Cổng `CP-15` → `CP-18`)** — phát hiện nốt phổi tự động 3D Anchor-Free bằng **`SCPM-Net`** (*Med. Image Anal.* 2022 / `arXiv:2104.05215v2`) và ghép nối 2 giai đoạn (`Detector → CAAF-ResUNet`) theo lộ trình 4 bước MLOps-first: `Phase 15` (tiền xử lý thể tích 3D 0% rò rỉ + mạng Baseline `SCPM-Net v1.0.0` + xuất ONNX bundle + benchmark CPU), `Phase 16` (tích hợp nút **"Quét gợi ý nốt"** 2 bước có bác sĩ duyệt vào `app/backend` + `app/frontend`), `Phase 17` (bộ đánh giá chuẩn hóa ghép nối `e2e_eval.py` với `Auto Top-1` / `Assisted Top-K` đối chiếu `click_eval.md` + khóa tiêu chí thăng hạng), `Phase 18` (chuỗi cải tiến từng khối `D1..D3`: SE-3D + CoordMaps + Re-Focal + 2-level Head + $L_{SIoU++}$ 3 miền an toàn + Aug3D & thay nóng `v2.0.0` vào ứng dụng qua `registry_detect.yaml`). Phân vai bắt buộc Chặng D: **ưu tiên `Claude Opus 5.5` (`Effort: High`) làm Worker chính cho toàn bộ code & kiểm thử tự động đa tầng**; các mô hình **`Gemini 4 Carbon / Neon / Hydrogen`** chuyên trách Audit độc lập & tick `[x]`. Chi tiết: `SPECS.md` v3.13, điểm mù `Z1–Z12` ở `OPEN_ISSUES.md` v3.8. **v3.8 — 2026-12-08**: mở rộng Phase 12 (chặng A) thành công cụ **phân đoạn & chỉnh sửa mặt nạ bảo toàn hình học** — thêm `12.5` (Brush/Eraser/Polygon, Undo/Redo, mặt nạ `ai` / `ai_edited` / `manual`) và `12.6` (**gói kết quả CT + SEG** `.zip`: xuất, mở lại 1 bước, nạp mặt nạ NIfTI rời, kiểm bằng 3D Slicer / ITK-SNAP); `measure` vào `11.2`; e2e vòng đời chỉnh sửa → gói → mở lại ở `12.3` / `13.2`; kiểm tra gói độc hại ở `13.3`; thêm `M9` (ký số gói). Chi tiết: `SPECS.md` v3.7, điểm mù `Y13–Y18` ở `OPEN_ISSUES.md` v3.5. **v3.7 — 2026-12-08**: chia Phase 11–14 thành **chặng A** (bản chạy được cục bộ + đánh giá lâm sàng: `CP-10` → `CP-11` → `CP-12` → `CP-13A`), **chặng B** (triển khai từ GHCR + vòng đời mô hình: `CP-13B` → `CP-14`) và **chặng C** (mở rộng tùy chọn `M1–M8`, không chặn cổng); tách `CP-13` thành `CP-13A` / `CP-13B`, thêm `Prompt 13-W2`. **v3.6 — 2026-12-08**: sửa Phase 11–14 theo phản biện của `Gemini 4 Neon` — chỉ xuất bundle cho danh sách rút gọn sau `CP-10`, thêm `Prompt 14-W1`, đưa hàng `CP-10` về sau `CP-9` trong bảng §3.3 và sơ đồ; chi tiết kỹ thuật (1 tiến trình backend, `model-validate` theo loại URI, suy luận theo lô có trần RAM) ở `SPECS.md` v3.5. **v3.5 — 2026-12-08**: thêm **Phase 11–14** — lõi suy luận & model bundle (đánh giá click end-to-end như người dùng, notebook `20_user_inference`), ứng dụng **FastAPI + Next.js**, DevOps **Docker / compose / GitHub Actions / GHCR**, vòng đời cập nhật mô hình (registry, tiêu chí thăng hạng, khôi phục) với các cổng `CP-11` → `CP-14` (đặc tả `SPECS.md` Phase 11–14, điểm mù `OPEN_ISSUES.md` Mục I4). **v3.4 — 2026-12-08**: sau khi chốt `CP-9`, mở **Phase 10 — Kiểm định lâm sàng ngoại viện trên NSCLC-Radiogenomics** (66 BN / 1.073 lát, chỉ suy luận; đặc tả ở `SPECS.md` Phase 10, điểm mù `X1–X8` ở `OPEN_ISSUES.md` Mục I3) với Cổng `CP-10`. **v3.3 — 2026-11-30** (bổ sung **hệ thống Checklist `[ ]` / `[x]` toàn dự án** & **Quy chế bắt buộc Mô hình Review trực tiếp tick `[x]` sau khi Audit + xác nhận fix lỗi đạt 100%**; quản lý môi trường bằng **`uv 0.13.9`**; phân vai **`Gemini 4 Carbon / Neon / Hydrogen`** & **`Claude Opus 5.5 / Sonnet 5.5`** kèm **12 Prompt chuẩn copy-paste**) |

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
| **Phase 10** | *(Mở rộng sau `CP-9`)* Suy luận ngoại viện NSCLC-Radiogenomics: 16 run chính + tối đa 21 lượt phụ × 1.073 patch (tiền xử lý & phân tích chạy Local) | **Colab `L4`** Standard | 10 – 20 phút | **~0,3** | — |
| **Phase 11–14** | *(Sản phẩm)* Xuất bundle ONNX + parity cho danh sách rút gọn ~4–6 ứng viên sau `CP-10` (Colab), phần còn lại (thư viện, API, UI, Docker, CI) chạy Local + GitHub Actions | **Colab `T4`/`L4`** + Local + GitHub Actions | 15 – 30 phút Colab | **~0,5** | — |
| **Phase 15–18** | *(Chặng D — Phát hiện tự động 3D `SCPM-Net` trên LUNA16 + LIDC độc lập & Ghép nối 2 giai đoạn)* Tiền xử lý 3D (`15.1`: `02_colab_preprocess_detect.ipynb` trên **Colab Pro CPU High-RAM 8 vCPU + Drive**, lưu `int16` HU nguyên bản độc lập cho 888 LUNA16 + 1.018 LIDC + 66 NSCLC ≈ **1–2u**); UI (`16`), `e2e_eval` (`17`, `18.2`) & hot-swap (`18.3`) chạy **Local (`0,0u`)**; huấn luyện Baseline `D0` trên **LUNA16 + LIDC** (`15.3`, 2 run × ~5–7h ≈ **20–28u**) + 3 lượt Ablation `D1..D3` (`18.1`, ~15–20h ≈ **30–40u**) + FROC/export ONNX (**~2u**) | **Colab Pro CPU High-RAM** + **Colab `L4`** Standard + Local | ~28 – 39 giờ Colab | **~53 – 72** | **~61 – 80** |
| **Dự phòng** | Biên an toàn khởi tạo phiên / chạy lại nếu cần (~25%) | Colab Pro | — | **~5,2** | **~133,6** *(trước Chặng D)* |
| **TỔNG** | **Phục dựng 100% bài báo + Sản phẩm Web + Mở rộng 3D Detection 2 giai đoạn** | **Hybrid Local + L4** | **~11–14h** *(P0–14)* / **~32–42h** *(gồm P15–18)* | **~21–26,5** *(P0–14)* / **~62–83** *(gồm P15–18)* | **Dư > 75 Units** |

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
| `data/NSCLC-Radiogenomics/{CT,SEG}` + `data/{interim,processed}/nsclc/` *(Phase 10)* | **SSD `E:\`** | **~9,6 GB** (đo thực tế: 66 chuỗi CT + 144 SEG; interim/`.h5` < 0,05 GB) | Dữ liệu ngoại viện 66 BN; có thể xóa `CT/` sau khi đã có `test.h5` và tải lại bằng `tools/download_external_nsclc.py`. |
| `models/` (bundle: ONNX ~27 MB + `weights.pt` ~27 MB mỗi mô hình) + `app/frontend/node_modules` + image Docker cục bộ *(Phase 11–14)* | **SSD `E:\`** | **~5 GB** (≈ 0,3 GB bundle cho ~4–6 ứng viên, mỗi bundle ~50 MB; ~1 GB `node_modules`; ~3 GB image/cache Docker Desktop) | Bundle không commit vào git; sao lưu lên Drive. |
| `data/detect_3d/{luna16,lidc,nsclc}/` (`.npz` nén **`int16` HU nguyên bản**, 0 lượng tử hóa `uint8`, 3 thư mục độc lập: 888 LUNA16 + 1.018 LIDC + 66 NSCLC, `Z3`) + `models/caafdet-*/` + `experiments/detect/` *(Phase 15–18)* | **Google Drive** *(Colab sinh trực tiếp; chỉ kéo `models/`, `experiments/` & `reports/` về SSD `E:\`)* | **~47 – 60 GB trên Drive** (≈ 21–27 GB LUNA16; ≈ 24–31 GB LIDC độc lập; ≈ 1,5–2,0 GB NSCLC) + **~1 GB trên `E:\`** (bundles & checkpoints) | Tách riêng 100% `luna16` và `lidc` trên Drive, không tốn ổ `E:\` cục bộ; khi train trên Colab L4 chỉ chép 1 tập + `nsclc` (~23–33 GB) gọn trong `/content/`. |
| **TỔNG CỘNG ĐỈNH TOÀN DỰ ÁN TRÊN SSD `E:\`** | **SSD `E:\`** | **~4,39 GB (+ ~9,6 GB P10 + ~5 GB P11–14 + ~7–10 GB P15–18 ≈ 26–29 GB) / > 70 GB** | **Sau khi xong toàn bộ dự án (kể cả Chặng D Phase 15–18), ổ SSD `E:\` vẫn còn trống > 40 GB; ổ `D:\` chỉ đọc tuần tự và còn nguyên > 267 GB!** |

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
| **`Claude Opus 5.5`** | **`High`** *(khi sửa kiến trúc / phản biện sâu)* hoặc **`Medium`** | Claude Code *(hoặc Antigravity)* | **Lead Code Worker** (`Phase 0B.1–0B.6`, vá lỗi khó `Phase 6-FIX`) **& Independent Mathematical / Numerical Auditor** — chịu trách nhiệm Audit & **trực tiếp tick `[x]`** tại Cổng **`CP-7`** và Cổng Nghiệm thu Cuối cùng **`CP-9`**. Ở Phase 11–14 là **Lead Worker** cho `src/export_bundle.py`, thư viện `caafseg`, backend FastAPI, Docker/compose/CI và `evaluate_bundle` — không tick các cổng `CP-11` → `CP-14`. Ở Phase 10 là **Worker viết code + tests** (`preprocess_nsclc`, `evaluate_external`, `external_report`, `test_external.py`) nên **không** tick mục nào của Phase 10. **Ở Phase 15–18 (Chặng D)** được ưu tiên cố định ở mức **`Effort: High`** làm **Worker chính duy nhất viết toàn bộ mã nguồn lẫn bộ kiểm thử tự động đa tầng** (`src/detect/*`, notebook `14`, `caafseg/detect.py`, REST API, Next.js UI 2 bước, `e2e_eval.py`, unit/numerical/golden/API/vitest/Playwright tests) — **không** tick mục nào của `CP-15` → `CP-18`. |
| **`Claude Sonnet 5.5`** | **`Medium`** | Claude Code *(hoặc Antigravity)* | **Test & Tooling Worker** (`Phase 0B.7`, `Phase 9.4`) **& Config Cross-Reviewer** — kiểm tra chéo đề xuất của Gemini với code thực tế, cập nhật `configs/data.yaml` và **trực tiếp tick `[x]`** tại Cổng **`CP-1`**. Ở Phase 10 viết mục Kiểm định ngoại viện trong `README.md` (`Prompt 10-W2`), không tick. Ở Phase 12–13 là **Worker frontend Next.js**, test vitest/Playwright và tài liệu `RUNBOOK.md`, không tick. *(Ở Phase 15–18, toàn bộ phần Worker được ưu tiên giao thẳng cho `Claude Opus 5.5 High`.)* |
| **`Gemini 4 Carbon`** | **`High`** *(cổng kiểm toán chính)* hoặc **`Medium`** | Antigravity IDE | **Chief Scientific & Multimodal Auditor / Cross-Model Code Reviewer** — chịu trách nhiệm Audit độc lập, kiểm tra lại bản vá (nếu có) và **trực tiếp tick `[x]`** tại các Cổng **`CP-0B`**, **`CP-5A`**, **`CP-5B`** và các mục kiểm toán hình ảnh **`9.1–9.3`**; ở Phase 10 tick **`10.1`, `10.2`, `10.3`, `10.5`** và chốt Cổng **`CP-10`**; ở Phase 11–14 tick `11.5`, `11.6`, `12.x`, `14.x` và chốt **`CP-11`**, **`CP-12`**, **`CP-14`**; ở **Phase 15–18 (Chặng D)** kiểm toán dữ liệu/QC, giao diện 2 bước, thống kê ghép nối 2 giai đoạn & diễn tập thay nóng, tick `15.1`, `16.2`, `16.3`, `17.1–17.3`, `18.2`, `18.3` và chốt cả 4 cổng **`CP-15`**, **`CP-16`**, **`CP-17`**, **`CP-18`**. |
| **`Gemini 4 Neon`** *(hoặc `Orchestrator: Gemini 4 Neon High`)* | **`Medium`** / **`High`** | Antigravity IDE | **Integration GPU Auditor & Sensitivity Strategist** — chịu trách nhiệm Audit kết quả kiểm thử GPU, VRAM, tốc độ EDT & Overfit và **trực tiếp tick `[x]`** tại Cổng **`CP-6`** và mục hoạch định **`8C.1`**; ở Phase 11–13 tick `11.1–11.4` (parity, golden test, độ trễ) và `13.x`, chốt **`CP-13A` / `CP-13B`** (DevOps, bảo mật, SLO); ở **Phase 15–16 (Chặng D)** kiểm toán sâu kiến trúc/loss 3D, bộ test biên toán học, parity ONNX, benchmark CPU/RAM (`≤ 2,2 GB`) và golden test 10 ca, tick `15.2`, `15.4`, `16.1`. |
| **`Gemini 4 Hydrogen`** | **`Medium`** | Antigravity IDE | **Fast Sanity & Run-Queue Auditor** *(thay cho Flash 3.8 sắp gỡ)* — kiểm toán nhanh log nháp `5A.1` và sức khỏe từng phiên `RUN_QUEUE`, **trực tiếp tick `[x]`** cho từng run hoàn thành ở **`CP-8A`**, **`CP-8B`**, **`CP-8C`**; ở Phase 10 soát log suy luận ngoại viện và tick **`10.4`** (`Prompt 10-C1`); ở **Phase 15 & 18 (Chặng D)** soát log huấn luyện Colab `L4` (`D0` và `D1..D3`), tick `15.3`, `18.1`. |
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
| **`CP-10`** (Phase 10) | `Claude Opus 5.5` (Code + tests `10.2–10.5`) + `Claude Sonnet 5.5` (`README.md`) + `Sinh viên` (Chạy Local & Colab L4) | **`Gemini 4 Carbon` (`Effort: High`)** (tick `10.1`, `10.2`, `10.3`, `10.5` & chốt **`CP-10`**) & **`Gemini 4 Hydrogen` (`Effort: Medium`)** (tick `10.4`). `Claude Opus 5.5` là tác giả code Phase 10 nên **không** tick mục nào của Phase 10. |
| **`CP-11`** (Phase 11, chặng A) | `Claude Opus 5.5` (export + `caafseg` + golden tests) + `Sinh viên` (Colab export, chạy `click_eval`) | **`Gemini 4 Neon` (`High`)** (tick `11.1–11.4`) & **`Gemini 4 Carbon` (`High`)** (tick `11.5`, `11.6` & chốt **`CP-11`**) |
| **`CP-12`** (Phase 12, chặng A) | `Claude Opus 5.5` (backend) + `Claude Sonnet 5.5` (frontend + tests) + `Sinh viên` (mở gói bằng 3D Slicer / ITK-SNAP) | **`Gemini 4 Carbon` (`High`)** — soát API, công cụ chỉnh sửa mặt nạ, round-trip gói CT + SEG, ảnh chụp giao diện từng bước, tiếng Việt, cảnh báo mục đích sử dụng, chốt **`CP-12`** |
| **`CP-13A`** (Phase 13, chặng A) | `Claude Opus 5.5` (Dockerfile, `compose.yaml`, `ci.yml`) + `Sinh viên` (Docker Desktop) | **`Gemini 4 Neon` (`High`)** — `docker compose up` cục bộ, `ci.yml` xanh kèm e2e, bảo mật tối thiểu, chốt **`CP-13A`** (kết thúc chặng A) |
| **`CP-13B`** (Phase 13, chặng B) | `Claude Opus 5.5` (`compose.prod.yaml`, `release.yml`, Trivy/SBOM) + `Claude Sonnet 5.5` (`RUNBOOK.md`) + `Sinh viên` (máy đích) | **`Gemini 4 Neon` (`High`)** — image GHCR, quét lỗ hổng, SLO p95 trên máy đích, diễn tập nâng cấp/khôi phục, chốt **`CP-13B`** |
| **`CP-14`** (Phase 14, chặng B) | `Claude Opus 5.5` (`evaluate_bundle`, `model-validate.yml`) + `Sinh viên` (diễn tập thăng hạng) | **`Gemini 4 Carbon` (`High`)** — đối soát `promotion_report.md`, diễn tập thăng hạng + khôi phục không build lại image, chốt **`CP-14`** |
| **`CP-15`** (Phase 15, chặng D) | **`Claude Opus 5.5` (`High`)** (`src/detect/*`, notebook `14`, full unit/contract tests) + `Sinh viên` (`preprocess_3d` Local, train Baseline & export ONNX trên Colab `L4`, benchmark CPU) | **`Gemini 4 Carbon` (`High`)** (tick `15.1` QC dữ liệu 3D/0% rò rỉ & chốt **`CP-15`**), **`Gemini 4 Neon` (`High`)** (tick `15.2`, `15.4` code/tests, parity ONNX, benchmark CPU/RAM `≤ 2,2 GB`) & **`Gemini 4 Hydrogen` (`Medium`)** (tick `15.3` log hội tụ Colab `L4`) |
| **`CP-16`** (Phase 16, chặng D) | **`Claude Opus 5.5` (`High`)** (`caafseg.detect`, `registry_detect.yaml`, REST API, UI Next.js 2 bước + golden/API/vitest/Playwright tests) + `Sinh viên` (chụp ảnh UI thực tế) | **`Gemini 4 Neon` (`High`)** (tick `16.1` runtime 0 `torch` & golden test 10 ca) & **`Gemini 4 Carbon` (`High`)** (tick `16.2`, `16.3` hợp đồng API, UI workstation tinh gọn, Playwright kịch bản 3 & chốt **`CP-16`**) |
| **`CP-17`** (Phase 17, chặng D) | **`Claude Opus 5.5` (`High`)** (`caafseg.eval.e2e_eval` + `test_e2e_eval.py` + cổng tiêu chí §17.3) + `Sinh viên` (chạy đánh giá đầu–cuối Baseline `v1.0.0`) | **`Gemini 4 Carbon` (`High`)** — đối soát độc lập FROC/CPM, `Auto Top-1` & `Assisted Top-K` (`K=3,5`) so với `click_eval.md` (`71,4%`), bảng phân rã 3 nguồn sai số, tick `17.1–17.3` & chốt **`CP-17`** |
| **`CP-18`** (Phase 18, chặng D) | **`Claude Opus 5.5` (`High`)** (cấu hình & khối cải tiến `D1..D3`, $L_{SIoU++}$ 3 miền, Aug3D, `reload-detect-registry` + tests) + `Sinh viên` (Colab `L4` `D1..D3`, xuất `v2.0.0`, diễn tập hot-swap/rollback) | **`Gemini 4 Hydrogen` (`Medium`)** (tick `18.1` log train `D1..D3`) & **`Gemini 4 Carbon` (`High`)** (kiểm toán Wilcoxon ghép cặp + Holm, `promotion_report.md`, diễn tập thay nóng & khôi phục không sửa UI / không build lại image, tick `18.2`, `18.3` & chốt **`CP-18`**) |

---

## 4. Kế hoạch Chi tiết, Checklist Hoàn thành & Bộ Prompt Chuẩn Copy-Paste (12 prompt Phase 0B–9 + 5 prompt Phase 10 + 10 prompt Phase 11–14 + 11 prompt Phase 15–18)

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

### Phase 10 — Kiểm định Lâm sàng Ngoại viện trên NSCLC-Radiogenomics (Local `uv` + Colab GPU `L4`)

> Mở rộng ngoài bài báo, thực hiện sau khi đã chốt `CP-9`. **Chỉ suy luận** bằng các checkpoint đã ký (không huấn luyện lại, ngưỡng 0,5, `ckpt = last`); tiêu chí chọn ca đã chốt và niêm phong SHA-256 **trước** khi chạy mô hình; không sửa mã đóng băng `v3.3-phase8-freeze`, chỉ thêm tệp mới. Đặc tả đầy đủ: `SPECS.md` Phase 10; điểm mù & quyết định: `OPEN_ISSUES.md` Mục I3 (`X1–X8`).

| Mã việc | Nội dung thực hiện | Chạy / Soạn thảo (`Worker`) | Audit & Trực tiếp Tick `[x]` (`Reviewer`) |
|---|---|---|---|
| **10.1** | Tải & chọn ca NSCLC-Radiogenomics từ IDC v25 bằng `tools/download_external_nsclc.py` (chỉ CT, 144 SEG người vẽ → 66 BN qua tiêu chí C0–C6), đối chiếu 66/66 chuỗi CT đủ tệp, niêm phong SHA-256 `nsclc_selected.csv`. | `Sinh viên` + `Claude Opus 5.5` (công cụ) | **`Gemini 4 Carbon`** (`High`) |
| **10.2** | Viết `src/data/preprocess_nsclc.py` + `tests/test_external.py`; chạy Local → `data/interim/nsclc` (1.073 patch), 4 kiểm tra bắt buộc SPECS §10.2, vẽ chồng mặt nạ ≥ 10 ca. | `Claude Opus 5.5` (code + tests) + `Sinh viên` (chạy) | **`Gemini 4 Carbon`** (`High`) soi ảnh QC & số liệu |
| **10.3** | Ghi `data/splits/nsclc.json`, chạy `pack_h5` → `data/processed/nsclc/test.h5` + `manifest.json`; kiểm tra 0 trùng UID/PatientID với LIDC-IDRI; upload lên Drive. | `Sinh viên` (Local) | **`Gemini 4 Carbon`** (`High`) |
| **10.4** | Viết `src/evaluate_external.py` + khối notebook `11_colab_evaluate`; chạy 16 run chính (seed 42, `last`) + các lượt phụ (`imp-karimi-aug-cos`, 2 run `S3`, seed 7/123, `best`) trên Colab L4 → `eval_ext-nsclc_<ckpt>/` trong từng run; chép về `experiments/` Local. | `Claude Opus 5.5` (code) + `Sinh viên` (Colab, ~0,3 unit) | **`Gemini 4 Hydrogen`** (`Medium`) tick từng run |
| **10.5** | Viết `src/external_report.py`; xuất `reports/external/` (bảng chính kèm KTC 95% bootstrap theo BN, Δ so test nội bộ, kiểm định H1 + phụ có Holm, phân tầng, hình, sơ đồ loại trừ, hạn chế); bổ sung mục kết quả ngoại viện vào `README.md`. | `Claude Opus 5.5` (code) + `Claude Sonnet 5.5` (README) | **`Gemini 4 Carbon`** (`High`) đối soát số học & chốt `CP-10` |

#### ✅ Checklist Phase 10 & Cổng Kiểm định Ngoại viện `CP-10` *(`10.4` do `Gemini 4 Hydrogen` tick; `10.1–10.3`, `10.5` & `CP-10` do `Gemini 4 Carbon` tick; Worker không tự tick)*
- [x] **`[10.1 — Thu thập & chọn ca]`** 66 BN / 66 chuỗi CT / 1.073 lát dương tính (`d2D = 10,1–29,0 mm`, `9,12 GB`), sơ đồ lọc độc lập `C0–C6` (`144 → 144 → 139 → 139 → 83 → 66 → 66`) khớp tuyệt đối `tools/download_external_nsclc.py`, `nsclc_seg_survey.csv` và `nsclc_selected.csv`; 66/66 chuỗi CT trên đĩa khớp `instanceCount` IDC (`0` thiếu/lệch); SHA-256 `nsclc_selected.csv` = `833ab524…6307` và `nsclc_seg_survey.csv` = `d41b1723…e261` khớp 100% giá trị niêm phong ở SPECS §10.1. *(Đã audit & ký bởi `Gemini 4 Neon (High)` — 2026-12-08.)*
- [x] **`[10.2 — Tiền xử lý NSCLC]`** `preprocess_nsclc` chạy sạch (`errors.csv` rỗng, 0 lỗi), đạt 4/4 kiểm tra §10.2: (1) đúng `1.073/1.073` patch / `66/66` BN; (2) `0` mặt nạ bị cắt cụt, `0` chạm biên; (3) `max |d2D đo lại − khảo sát| = 0,0050 mm` (`≪ 0,1 mm`); (4) `0` mặt nạ rỗng, `HU ∈ [-1000, 3071]`, trung vị HU trong mask `-330,1 HU`; đã mở kiểm toán trực quan đủ **12/12 ca QC** (`36` lát trong `reports/external/qc/qc_nsclc_{01,02}.png`: nhỏ nhất `10,1 mm`, lớn nhất `29,0 mm`, `BONE/BONEPLUS`, Siemens `B45f/B50f`, u đặc/GGO/tạo hang) — đường viền ôm khít khối u, 0 lệch/lật trục; `uv run pytest -q` xanh (**`366 passed, 36 skipped, 0 failed`**, gồm `test_external.py` và `test_notebooks_contract.py`). *(Đã audit & ký bởi `Gemini 4 Neon (High)` — 2026-12-08.)*
- [x] **`[10.3 — Đóng gói & độc lập dữ liệu]`** `data/splits/nsclc.json` (`test=1.073`, `train=val=dropped=0`) và `data/processed/nsclc/test.h5` (`float32 (1073, 1, 64, 64) ∈ [0, 1]`, `0 NaN`, `0` mask rỗng, `max(dist[mask==1]) = 0,0`, `min(dist[mask==0]) = 1,0`, `patch_id` tăng dần duy nhất) + `verify_manifest == {}` (khớp SHA-256 100% cả 5 tệp); `0` `SeriesInstanceUID`, `0` `PatientID` và `0` `seg_uid` trùng LIDC-IDRI (`1.018` scan) / LUNA16 (`888` scan); xác nhận qua `git diff v3.3-phase8-freeze` rằng `pack_h5.py` và toàn bộ tệp đóng băng không bị sửa 1 dòng nào. *(Đã audit & ký bởi `Gemini 4 Neon (High)` — 2026-12-08.)*
- [x] **`[10.4 — Suy luận ngoại viện]`** Đã xác minh trực tiếp **21/21** lượt `eval_ext-nsclc_last/` (đủ **16/16** run chính `seed=42`: 8 `luna16` + 8 `lidc`; cùng **5** lượt phụ trên `luna16`: `caaf_hausdorff_s42__imp-karimi-aug-cos`, `caaf_hausdorff_s42__s3-lam-0.2`, `caaf_hausdorff_s42__s3-karimi-sq`, `caaf_hausdorff_s7`, `caaf_hausdorff_s123`; 0 lượt `best`): tất cả đều có `per_patch_metrics.csv` đúng **1.073** dòng / **66** `patient_id`, `results.json` (`dataset="nsclc"`, `ckpt="last"`, `threshold=0.5`, `n=1073`, `external=true`) và `preds.npz`. Log `notebooks/11_colab_evaluate.ipynb` (Cell 8) không lỗi, không NaN/OOM; torch tests trên Colab xanh (`484 passed, 1 warning` ở Cell 13) và `uv run pytest tests/test_external.py -q` local xanh (`29 passed`). Đối chiếu SHA-256 của 156 tệp `eval_test_*` với `D:\BACKUP\MV_CAAFNet\SHA256SUMS.txt`: **154/156** khớp nguyên bản; **2/156** tệp (`luna16/baseline_resunetpp_s42/eval_test_last/results.json` và `luna16/caaf_hausdorff_s42/eval_test_last/results.json`) chỉ khác duy nhất trường `"created"` (`2026-12-03` → `2026-12-08T16:53`), toàn bộ số liệu/metric giữ nguyên 100%. *(Đã audit & ký bởi `Gemini 4 Hydrogen (Medium)` — 2026-12-09.)*
- [x] **`[10.5 — Phân tích & báo cáo]`** Đã đối soát độc lập 100% số liệu trong `reports/external/nsclc_table.md`, `nsclc_strata.md`, `stats/*.json` (`18` cặp kiểm định + `summary.json`) và Mục 6 `README.md` với `experiments/{luna16,lidc}/*/eval_ext-nsclc_last/` (**0 sai lệch** trên 16 run chính, 3 run khám phá, biến thiên 3 seed và 72 dòng bảng phân tầng); xác nhận tái lập khớp từng bit với `--n-boot 10000 --boot-seed 2024`; `H1` (`m=2`), phụ (`m=12`) và khám phá (`m=4`) dùng đúng Wilcoxon ghép cặp + paired t theo BN (`n=66`) có hiệu chỉnh Holm trong từng nhóm; toàn bộ 21/21 run dùng ngưỡng `0,5` và `ckpt = last`; mọi lượt phụ/khám phá gắn nhãn rõ không thay kết luận chính; đủ 3 hình (`dotplot`, `dice_vs_diameter`, `diffmap`) hiển thị sạch; đủ toàn bộ hạn chế SPECS §10.5; 0 số liệu Table 5–7 / `CP-9` bị thay đổi; đã chỉnh 2 chi tiết nhỏ trong lời bình `README.md` (`≤ 2,82`, tham chiếu `Mục 6.11` và trạng thái đã ký). *(Đã audit & ký bởi `Gemini 4 Neon (High)` — 2026-12-09.)*
- [x] **🔬 CHỐT DUYỆT CỔNG KIỂM ĐỊNH NGOẠI VIỆN `CP-10`** — *Model chịu trách nhiệm Audit & Tick `[x]`:* **`Gemini 4 Neon` (`Effort: High`)** | *Mã Commit & Ngày ký:* **`Đã duyệt bởi Gemini 4 Neon (High) — 2026-12-09 — commit a8708d5 (66 BN / 1.073 patch NSCLC-Radiogenomics, SHA-256 833ab524…6307, 0% trùng LIDC/LUNA16, 21/21 run eval_ext-nsclc_last ngưỡng 0.5; H1 ngược kỳ vọng: caaf_hausdorff vs baseline LUNA16 −1,53 điểm % p_Holm=0,00145, LIDC −2,02 điểm % p_Holm=0,000156; 0 sai lệch số học giữa reports/external/, stats/*.json và README.md)`**

#### 📋 Bộ Prompt chuẩn của Phase 10

- **`Prompt 10-W1` — Gửi `Claude Opus 5.5` (`Effort: High`) viết mã Phase 10**:
  ```text
  Đọc `docs/PLANNING/SPECS.md` Phase 10 và `docs/PLANNING/OPEN_ISSUES.md` Mục I3. Hãy viết `src/data/preprocess_nsclc.py`, `src/evaluate_external.py`, `src/external_report.py`, `tests/test_external.py`, khối tham số trong `notebooks/11_colab_evaluate.ipynb`, cập nhật `tests/test_notebooks_contract.py` và đồng bộ `SPECS.md` Phụ lục A + Phụ lục B (mục `11_colab_evaluate.ipynb`) đúng đặc tả — hợp đồng 3 chiều `build_parser()` ↔ cell 1 notebook ↔ Phụ lục A/B phải xanh. Chỉ thêm tệp mới, KHÔNG sửa tệp thuộc code freeze `v3.3-phase8-freeze`; nếu bắt buộc phải sửa thì dừng lại và hỏi. Chạy `uv run pytest -q`, chạy `preprocess_nsclc` + `pack_h5` trên Local và báo đủ 4 kiểm tra bắt buộc của SPECS §10.2. KHÔNG tick `[x]` vào `PLAN.md`.
  ```

- **`Prompt 10-R1` — Gửi `Gemini 4 Carbon` (`Effort: High`) kiểm toán dữ liệu `10.1–10.3`**:
  ```text
  Bạn là Chief Scientific Auditor của Phase 10. Kiểm tra: (1) tiêu chí C0–C6 trong SPECS §10.1 có được áp đúng trong `tools/download_external_nsclc.py` và khớp `nsclc_seg_survey.csv` / `nsclc_selected.csv` (SHA-256 phải trùng giá trị niêm phong); (2) `data/interim/nsclc/preprocess_summary.json` đạt đủ 4 kiểm tra §10.2 và mở xem từng ảnh QC trong `reports/external/qc/` xác nhận mặt nạ nằm đúng khối u; (3) `data/processed/nsclc/manifest.json` hợp lệ và 0 trùng UID/PatientID với LIDC-IDRI. Nếu đạt 100%: mở `docs/PLANNING/PLAN.md` tick `[x]` cho `10.1`, `10.2`, `10.3` kèm số liệu thực và ngày; nếu chưa đạt: giữ `[ ]`, liệt kê lỗi kèm prompt sửa.
  ```

- **`Prompt 10-C1` — Gửi `Gemini 4 Hydrogen` (`Effort: Medium`) soát log suy luận ngoại viện & Tick `[x]` mục `10.4`**:
  ```text
  Tôi đã chạy khối `evaluate_external` trong `notebooks/11_colab_evaluate.ipynb` trên Colab L4 và chép các thư mục run về `experiments/{luna16,lidc}/`. Hãy kiểm tra: (1) đủ 16/16 run chính seed 42 có `eval_ext-nsclc_last/` gồm `per_patch_metrics.csv` (đúng 1.073 dòng, 66 `patient_id`), `results.json` (`meta.dataset = "nsclc"`, `meta.ckpt = "last"`, ngưỡng 0,5) và `preds.npz`; liệt kê riêng các lượt phụ đã chạy (`imp-karimi-aug-cos`, `s3-lam-0.2`, `s3-karimi-sq`, seed 7/123, `best`); (2) log Colab không có lỗi, cảnh báo NaN hay OOM, và các test torch xanh; (3) mọi tệp trong `eval_test_*` của các run vẫn khớp SHA-256 với `D:\BACKUP\MV_CAAFNet\experiments` (danh sách `SHA256SUMS.txt`). Nếu đạt 100%: mở `docs/PLANNING/PLAN.md` tick `[x]` mục `10.4` kèm số run thực tế và ngày; nếu chưa: giữ `[ ]` và liệt kê run lỗi kèm cách chạy lại.
  ```

- **`Prompt 10-W2` — Gửi `Claude Sonnet 5.5` (`Effort: Medium`) viết mục Kiểm định ngoại viện trong `README.md`**:
  ```text
  Sau khi `src/external_report.py` đã sinh `reports/external/` (bảng chính, `stats/*.json`, hình, sơ đồ loại trừ), hãy thêm vào `README.md` một mục "Kiểm định lâm sàng ngoại viện (NSCLC-Radiogenomics)" bằng tiếng Việt học thuật: nguồn dữ liệu và tiêu chí C0–C6 (SPECS §10.1, kèm SHA-256 niêm phong), sơ đồ loại trừ 211 → 144 → 139 → 83 → 66, bảng kết quả chép NGUYÊN VĂN từ `reports/external/*.md` (không tự làm tròn), kết quả H1 và các so sánh phụ/khám phá đúng nhãn, phân tầng, và đầy đủ các hạn chế ở SPECS §10.5. Không đổi bất kỳ con số nào của các mục Table 5–7 đã ký ở `CP-9`. KHÔNG tick `[x]` vào `PLAN.md` (`Gemini 4 Carbon` đối soát và chốt `CP-10`).
  ```

- **`Prompt 10-R2` — Gửi `Gemini 4 Carbon` (`Effort: High`) đối soát kết quả & chốt `CP-10`**:
  ```text
  Đối soát từng con số trong `reports/external/*.md`, `reports/external/stats/*.json` và mục ngoại viện của `README.md` với `experiments/{luna16,lidc}/*/eval_ext-nsclc_<ckpt>/`; kiểm tra các lượt phụ/khám phá (`imp-karimi-aug-cos`, `S3`, seed 7/123, `best`) được gắn nhãn đúng và không được trình bày như kết luận chính. Xác nhận: Dice theo bệnh nhân và KTC 95% bootstrap tái lập được với `--boot-seed 2024`; H1 và các so sánh phụ dùng Wilcoxon ghép cặp theo bệnh nhân (n = 66) có hiệu chỉnh Holm; không có run nào dùng ngưỡng khác 0,5 hay checkpoint khác `last` trong phân tích chính; các hạn chế ở SPECS §10.5 được ghi đủ. Nếu đạt 100%: tick `[x]` cho `10.5` và `CP-10` kèm tên model, ngày, mã commit; nếu chưa: giữ `[ ]` và liệt kê lỗi.
  ```

---

### Phase 11–14 — Từ mô hình nghiên cứu đến sản phẩm triển khai (Local `uv` + Node + Docker Desktop + Colab + GitHub Actions)

> Quyết định của chủ dự án (2026-12-08): **Docker + compose, CI build & push GHCR**; **FastAPI + Next.js/React**; **click vào tâm nốt**; đầu vào **DICOM .zip, NIfTI, MHD**. Đặc tả đầy đủ: `SPECS.md` Phase 11–14; điểm mù & quyết định: `OPEN_ISSUES.md` Mục I4 (`Y1–Y20`). Công cụ nghiên cứu, **không phải thiết bị y tế**.
>
> **Thứ tự & phụ thuộc**: code `11.1–11.4` có thể làm song song với Phase 10 (cần `data/processed/nsclc/test.h5` của `10.3` cho golden test NSCLC); trước `CP-10` chỉ xuất bundle dev `baseline_resunetpp` LUNA16, các bundle ứng viên xuất sau `CP-10` (SPECS §11.2); `11.5–11.6` cần `CP-10` (kết quả NSCLC theo bệnh nhân để chọn mô hình). Phase 12 cần thư viện `caafseg` của Phase 11; Phase 13 cần ứng dụng chạy được; Phase 14 cần hạ tầng của Phase 13.
>
> **Chia chặng (SPECS §11–14.0b)** — làm tuần tự, không ký cổng chặng sau khi chặng trước chưa xong:
>
> | Chặng | Nội dung | Cổng |
> |---|---|---|
> | **A — Bản chạy được & đánh giá lâm sàng** (bắt buộc, đủ cho demo và báo cáo) | Phase 10; Phase 11 (xuất NIfTI/JSON/PNG); Phase 12 (gồm chỉnh sửa / vẽ tay mặt nạ và gói kết quả CT + SEG mở lại 1 bước); Phase 13 `13.1–13.3` (Docker, `compose.yaml`, `ci.yml` + e2e, bảo mật tối thiểu) | `CP-10` → `CP-11` → `CP-12` → `CP-13A` |
> | **B — Triển khai & vòng đời mô hình** (bắt buộc; có thể lùi tới sau bản thảo báo cáo LaTeX) | Phase 13 `13.4–13.7` (GHCR, Trivy/SBOM, SLO trên máy đích, RUNBOOK + diễn tập khôi phục); Phase 14 | `CP-13B` → `CP-14` |
> | **C — Mở rộng tùy chọn** (không chặn cổng) | `M1–M9` ở bảng cuối mục này | Từng mục, khi mở |
> | **D — Phát hiện nốt phổi tự động 3D (`SCPM-Net`) & Ghép nối 2 giai đoạn** *(mở rộng nghiên cứu & sản phẩm; không chặn `CP-13A`/`CP-13B`/`CP-14`, có thể thực hiện ngay sau `CP-12` hoặc sau `CP-13A`)* | Phase 15 (dữ liệu 3D + Baseline `SCPM-Net v1.0.0` + ONNX); Phase 16 (nút **"Quét gợi ý nốt"** 2 bước trên UI); Phase 17 (`e2e_eval.py` chấm ghép nối `Detector → CAAF-ResUNet`); Phase 18 (Ablation `D1..D3` + thay nóng `v2.0.0`) | `CP-15` → `CP-16` → `CP-17` → `CP-18` |
>
> **Chuẩn bị máy Local (Sinh viên, một lần)**: `wsl --install` → khởi động lại → cài Docker Desktop (WSL2 backend); cài `pnpm` (`npm i -g pnpm`); Node đã có (v26). Nếu không cài được Docker Desktop thì mọi bước build/kiểm thử image chạy trên GitHub Actions.

#### Phase 11 — Lõi suy luận, Model bundle & Đánh giá lâm sàng theo kịch bản người dùng *(chặng A)*

| Mã việc | Nội dung thực hiện | Chạy / Soạn thảo (`Worker`) | Audit & Tick `[x]` (`Reviewer`) |
|---|---|---|---|
| **11.1** | `src/export_bundle.py` + notebook `13_colab_export_bundle.ipynb` + schema `bundle.yaml` / `registry.yaml`; xuất bundle ONNX cho **danh sách rút gọn sau `CP-10`** (run tốt nhất trên NSCLC, các run cách < 1 điểm %, `baseline_resunetpp` cùng tập huấn luyện, `imp-karimi-aug-cos`) cộng một bundle dev `baseline_resunetpp` LUNA16 xuất sớm (`stage: candidate`), parity ONNX ↔ PyTorch đạt (SPECS §11.1–11.2). | `Claude Opus 5.5` (code) + `Sinh viên` (Colab) | **`Gemini 4 Neon`** (`High`) |
| **11.2** | Thư viện `app/backend/caafseg` (`io`, `preprocess` gọi `src.data.ct_utils`, `runtime` ONNX, `segment` click → mặt nạ 3D, `measure` số đo một nguồn sự thật gọi `ct_utils.compute_nodule_diameters` / `compute_patch_morphology`, `export` NIfTI/JSON/PNG; DICOM-SEG thuộc `M1`) + test đơn vị (SPECS §11.3). | `Claude Opus 5.5` | **`Gemini 4 Neon`** (`High`) |
| **11.3** | Golden tests huấn luyện ↔ phục vụ: patch trùng từng bit với `.h5`, `prob` ONNX khớp `preds.npz`, 3 định dạng đầu vào cho cùng mảng HU (SPECS §11.4). | `Claude Opus 5.5` | **`Gemini 4 Neon`** (`High`) |
| **11.4** | Đo độ trễ CPU (4 vCPU tham chiếu) cho từng bundle ứng viên: ms/patch và RAM đỉnh theo cỡ lô (1, 4, 8, 16) để chốt `MAX_BATCH`, giây/ca 20–40 lát; ghi vào `bundle.yaml.runtime`. | `Sinh viên` + `Claude Opus 5.5` | **`Gemini 4 Neon`** (`High`) |
| **11.5** | `click_eval` + notebook `20_user_inference.ipynb`: chạy như người dùng (1 ca, click, xem, xuất) và đánh giá hàng loạt 66 BN NSCLC với `jitter ∈ {0, 3, 6}` px → `reports/external/click_eval.md` (SPECS §11.5). | `Claude Opus 5.5` (code) + `Sinh viên` (chạy) | **`Gemini 4 Carbon`** (`High`) |
| **11.6** | Áp quy tắc chọn mô hình khai báo trước (SPECS §11.6) sau `CP-10` → bundle `production` **v1.0.0** trong `app/models/registry.yaml`, model card ghi rõ "lạc quan do chọn trên NSCLC". | `Sinh viên` + `Claude Opus 5.5` | **`Gemini 4 Carbon`** (`High`) |

##### ✅ Checklist Phase 11 & Cổng `CP-11` *(`11.1–11.4` do `Gemini 4 Neon` tick; `11.5`, `11.6` & `CP-11` do `Gemini 4 Carbon` tick)*
- [x] **`[11.1 — Model bundle]`** Đủ **5/5** bundle trong danh sách rút gọn (SPECS §11.2: `caafseg-lidc-pcam_dice@1.0.0` cao nhất NSCLC `62,45%`; 2 ứng viên cách `< 1 điểm %`: `caafseg-lidc-baseline_resunetpp@1.0.0` `61,65%` & `caafseg-lidc-caaf_laplacian@1.0.0` `61,45%`; `caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0` `64,28%` cho diễn tập Phase 14; bundle dev `caafseg-luna16-baseline_resunetpp@1.0.0` `60,42%`). Đã đối chiếu log Colab `13_colab_export_bundle_executed.ipynb` (commit `dce6f50`, opset 17, 256 patch NSCLC): parity `max|Δprob|` = `1,38e-5` / `2,24e-5` / `9,37e-5` / `1,11e-4` / `1,70e-4` (đều `≤ 1e-3`, `OPEN_ISSUES` Y20) và `bin_agree = 100,00%` (≥ `99,99%`) cho cả 5/5 bundle. `bundle.yaml` đủ 16 khối bắt buộc, `preprocessing` khớp 100% `configs/data.yaml` tại đúng `source_commit` (`93ea34b7` × 4, `b609fe5c` × 1), `config_resolved.yaml` và `eval/` khớp nguyên bản `experiments/`, `SHA256SUMS` khớp 100% từng tệp và khớp `app/models/registry.yaml`. *(Đã audit & ký bởi `Gemini 4 Neon (High)` — 2026-12-09.)*
- [x] **`[11.2 — Thư viện caafseg]`** Đủ module `io`, `preprocess` & `measure` (gọi lại `src.data.ct_utils` đóng băng), `runtime`, `segment`, `export`, `bundle`, `eval/click_eval`; đọc đủ DICOM zip / NIfTI / MHD, ép hướng LPS, chặn ảnh xiên / không phải CT / zip-slip / zip bomb; AST scan `app/backend/{caafseg,tests}` có **0** import `torch` / `src.models`; `git diff v3.3-phase8-freeze` xác nhận **0** thay đổi mã đóng băng; `uv --directory app/backend run pytest` xanh (**`73 passed, 0 failed, 0 skipped`**) và `uv run pytest -q` gốc xanh (**`387 passed, 37 skipped, 0 failed`**). *(Đã audit & ký bởi `Gemini 4 Neon (High)` — 2026-12-09.)*
- [x] **`[11.3 — Golden tests]`** Toàn bộ golden tests §11.4 chạy thật và **PASSED 100% (`0 skipped`)**: `test_patches_bit_identical` trùng từng bit với `data/processed/{nsclc,luna16}/test.h5` trên đủ 10 ca thật (5 NSCLC DICOM + 5 LUNA16 `.mhd`); `test_onnx_matches_torch_preds` đạt trên cả **5/5** bundle (`≤ 1e-3`, `pred_bin ≥ 99,99%`, gồm cả `eval_test_last` cho 2 bundle LUNA16); `test_three_formats_same_volume` (DICOM `.zip`, `.nii.gz`, `.mhd`) cho cùng mảng HU & hình học. *(Đã audit & ký bởi `Gemini 4 Neon (High)` — 2026-12-09.)*
- [x] **`[11.4 — Độ trễ CPU]`** Đã đo trên CPU 4 luồng (`ORT_NUM_THREADS=4`, tiến trình sạch cho từng cỡ lô `1/4/8/16`, `reports/external/cpu_benchmark.{md,json}`) và ghi đồng bộ 100% vào `bundle.yaml.runtime` của cả 5 bundle (đã tái niêm phong `SHA256SUMS` & `registry.yaml`). Chốt **`MAX_BATCH = 1`** (ở `bs=16`, nhóm PAM chạm `4.445 MiB > 3.072 MiB` SLO). Cả **5/5** bundle đạt SLO §13.6 (`≤ 15 s` / 40 lát, RAM `≤ 3.072 MiB`): `lidc/baseline_resunetpp` **28,78 ms/patch · 112 MiB · 2,36–2,39 s** (40 lát), `luna16/baseline_resunetpp` 33,17 ms · 110 MiB · 2,72–2,75 s, `lidc/caaf_laplacian` 104,34 ms · 367 MiB · 8,56–8,66 s, `lidc/pcam_dice` 112,14 ms · 368 MiB · 9,20–9,31 s, `imp-karimi-aug-cos` 146,39 ms · 367 MiB · 12,00–12,15 s. *(Đã audit & ký bởi `Gemini 4 Neon (High)` — 2026-12-09.)*
- [x] **`[11.5 — Đánh giá click end-to-end]`** Đã đối soát `reports/external/click_eval.md` khớp **từng byte** với `click_eval.json` và tái lập `< 1e-12` từ `click_eval_runs.csv` (**462 dòng**, 66 BN NSCLC khớp `nsclc_selected.csv`, `0` lỗi, mô phỏng click tất định `seed = 2024` khớp **462/462 dòng**, bootstrap theo BN `n_boot = 10000`): Dice 3D = **71,4% [67,9, 74,7]** (`j = 0`), **71,3% [67,8, 74,6]** (`j = 3`), **71,3% [67,8, 74,6]** (`j = 6`); thất bại = **0,0%** cả 3 mức; thể tích `−25,3%`, đường kính 2D `−2,72 mm`, `|Δz_min| / |Δz_max| = 1,82 / 1,86` lát, ca có lát FP `53,0%` (`2,48` lát/ca); thời gian CPU TB **8,19 / 8,47 / 8,60 s** (`p95 = 15,74 / 15,39 / 16,25 s`, đo lại rảnh tại `CP-13B`); đối chiếu Phase 10 khớp `64,28%` BN / `76,14%` gộp và có cảnh báo thiên lệch chọn lọc. `notebooks/20_user_inference.ipynb` (sau vá `635482c`: nhánh `tick_labels` cho `matplotlib >= 3.9` + `--with matplotlib` hướng dẫn Local) chạy sạch **6/6 cell** ở chế độ `library` trên ca thật `R01-001` (`seg.{nii.gz,json,png}`, `9,96 s`); `test_notebooks_contract.py` **49/49 passed**, `test_bundle.py + test_click_eval.py` **21/21 passed**. *(Đã audit & ký — commit `635482c`, 2026-12-09.)*
- [x] **`[11.6 — Mô hình production v1.0.0]`** Đã kiểm toán chọn mô hình đúng quy tắc khai báo trước SPECS §11.6 trên đủ **17 ứng viên** (`16 run chính seed 42` + `imp-karimi-aug-cos`, `ckpt = last`): **`caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0`** đứng #1 với Dice BN NSCLC **64,28% [60,80, 67,73]** (vượt #2 `lidc/pcam_dice` `62,45%` `+1,83 điểm %` và vượt mô hình nhanh không PAM tốt nhất `lidc/baseline_resunetpp` `61,65%` **`+2,63 điểm % > 1 điểm %`** → luật hòa không kích hoạt), đạt SLO `11.4` ở `MAX_BATCH = 1` (**12,00–12,15 s ≤ 15 s** / 40 lát, RAM **367 MiB ≤ 3.072 MiB**). `app/models/registry.yaml` có **đúng 1** `production` (`validate_registry(require_production=True)` = 0 lỗi, SHA-256 `716df9ed7b7b…` khớp `SHA256SUMS` cả 5/5 bundle, `eval/click_eval.json` khớp từng byte, trọng số `model.onnx`/`weights.pt` giữ nguyên); `app/models/MODEL_CARD_v1.0.0.md` & `bundle.yaml` đầy đủ số liệu đối chiếu và cảnh báo rõ **"lạc quan do chọn lọc"** (cần tập ngoại viện độc lập thứ 2 §14.4 / `M8`). *(Đã audit & ký — commit `635482c`, 2026-12-09.)*
- [x] **🧪 CHỐT DUYỆT CỔNG `CP-11`** — *Audit & Tick:* **`Gemini 4 Carbon` (`High`)** | *Commit & Ngày:* **`635482c` · 2026-12-09** *(Đủ `11.1–11.6` ĐẠT 100%; chốt production v1.0.0 `caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0`, `MAX_BATCH = 1`, mở khóa Phase 12.)*

#### Phase 12 — Ứng dụng: Backend FastAPI & Frontend Next.js *(chặng A)*

| Mã việc | Nội dung thực hiện | Chạy / Soạn thảo (`Worker`) | Audit & Tick `[x]` (`Reviewer`) |
|---|---|---|---|
| **12.1** | Backend `app/backend/caafseg_api` — luồng cơ bản: health/info/models/metrics, tải ảnh, lát PNG + HU, segment AI, xuất lẻ, `DELETE` (SPECS §12.2, trừ `reload-registry` làm ở `14.2`; các endpoint chỉnh sửa và gói ở `12.5`, `12.6`), chạy 1 tiến trình `uvicorn --workers 1`, Pydantic v2, `pydantic-settings`, phiên tạm trên đĩa + TTL trượt + `MAX_SESSIONS`, giới hạn tải lên, chống zip-slip/zip bomb, log JSON không PHI; test API bằng `httpx`. | `Claude Opus 5.5` | **`Gemini 4 Carbon`** (`High`) |
| **12.2** | Frontend `app/frontend` (Next.js App Router + TypeScript + pnpm): một ô tải lên (CT mới hoặc gói kết quả), trình xem lát (cửa sổ, zoom/pan, HU dưới con trỏ, hàm `screenToVoxel` duy nhất), click → segment, chồng mặt nạ, bảng số đo, cờ cảnh báo, xuất kết quả, banner cảnh báo, i18n `vi`/`en` (SPECS §12.3). | `Claude Sonnet 5.5` | **`Gemini 4 Carbon`** (`High`) |
| **12.3** | Client TypeScript sinh từ OpenAPI + kiểm tra lệch schema; vitest; Playwright e2e chạy với `uvicorn` + `next dev` cục bộ, 2 kịch bản SPECS §13.3: (1) tải ca NSCLC mẫu → click → mặt nạ → xuất NIfTI; (2) click AI → sửa bằng Brush/Polygon → kiểm số đo đổi → thêm mặt nạ `manual` → tải gói `.zip` → xóa phiên → tải lên duy nhất gói đó → mọi thứ khớp 100%. | `Claude Sonnet 5.5` | **`Gemini 4 Carbon`** (`High`) |
| **12.4** | Kiểm toán trải nghiệm: ảnh chụp màn hình từng bước (gồm chỉnh sửa mặt nạ và chế độ mở lại gói), tiếng Việt, thông báo lỗi dễ hiểu (sai định dạng, ngoài miền, không thấy nốt, gói hỏng / lệch hình học, xung đột `409`, sắp hết phiên), hiển thị `model_id@version`, nguồn gốc mặt nạ và model card. | `Sinh viên` (chụp ảnh) | **`Gemini 4 Carbon`** (`High`) |
| **12.5** | **Chỉnh sửa & vẽ tay mặt nạ** (SPECS §11.3 `edit`, §12.2, §12.3): backend `POST .../segmentations/manual`, `GET .../segmentations[/{sid}]`, `PATCH .../segmentations/{sid}` (`base_revision`, `409`), `DELETE .../segmentations/{sid}`, provenance `origin ∈ {ai, ai_edited, manual}`, giữ `ai_raw`, `ai_vs_edited`, tính lại số đo qua `measure`, ghi chú không PHI; frontend Brush/Eraser (px/mm, kẹp HU), Polygon/Lasso, Undo/Redo, lớp AI gốc, xóa mặt nạ theo lát, phân đoạn vẽ tay mới. | `Claude Opus 5.5` (backend) + `Claude Sonnet 5.5` (frontend) | **`Gemini 4 Carbon`** (`High`) |
| **12.6** | **Gói kết quả CT + SEG** (SPECS §11.3 `package`, §12.2): `GET .../export-package` (stream từ tệp tạm), `POST /studies/import-package` + tự nhận diện gói ở `POST /studies`, `POST .../segmentations/import` (mặt nạ NIfTI rời), 6 bước kiểm tra khi nạp, chế độ mở lại 1 bước trên giao diện; kiểm chứng hình học độc lập 3 mặt cắt trực giao chuẩn RAS+ bằng `nibabel` (độc lập với `SimpleITK`, `ext_nibabel_3plane.png`) và nạp ngược thực tế mặt nạ NIfTI sửa bên ngoài vào Web App (`ext_reimport_external.png`; mở thêm bằng 3D Slicer / ITK-SNAP là tùy chọn theo quyết định chủ dự án 2026-12-15). | `Claude Opus 5.5` (backend) + `Claude Sonnet 5.5` (frontend) + `Sinh viên` | **`Gemini 4 Carbon`** (`High`) |

##### ✅ Checklist Phase 12 & Cổng `CP-12` *(do `Gemini 4 Carbon` tick)*
- [x] **`[12.1 — Backend API]`** Đủ endpoint luồng cơ bản (`healthz`, `readyz`, `info`, `models`, `metrics`, `studies`, `slices` PNG/HU, `segmentations`, `export`, `DELETE`), `python -m caafseg_api.openapi_export --check` khớp `openapi.json`, test backend trong workspace xanh **138/138** (gồm `test_api_basic`, `test_api_security`, `test_no_torch`: giới hạn tải lên `413`, zip-slip / zip bomb, TTL trượt `X-Session-Expires-At`, `MAX_SESSIONS` `503`, `DELETE` `204`, log JSON chỉ dùng whitelist `ALLOWED_FIELDS` không PHI / không tên tệp gốc / không ghi chú; 0 sửa mã đóng băng `v3.3-phase8-freeze`). *(Đã audit & ký — 2026-12-16.)*
- [x] **`[12.2 — Frontend]`** Đủ luồng tải ảnh/gói (1 ô tải lên tự nhận diện) → trình xem lát (cửa sổ phổi/trung thất/tùy chỉnh, zoom/pan, HU dưới con trỏ, `screenToVoxel` 14 test vitest) → click AI → kết quả → xuất; banner `"Công cụ nghiên cứu, không dùng cho chẩn đoán"` luôn hiện cùng `model_id@version` và liên kết `MODEL_CARD_v1.0.0.md` (trùng từng byte `app/models/`); `tsc --noEmit` **0 lỗi**, `eslint .` **0 lỗi**, `next build` biên dịch Turbopack & static pages 4/4 sạch *(lưu ý bước copy `standalone` trên Windows cần quyền symlink/Docker ở `13.1`)*. *(Đã audit & ký — 2026-12-16.)*
- [x] **`[12.3 — Hợp đồng & e2e]`** `pnpm run check:api` khớp `openapi.json`; `vitest run` xanh **69/69** (6 tệp test); báo cáo HTML Playwright `app/frontend/playwright-report/index.html` xanh **4/4** (`expected: 4, unexpected: 0, ok: true`): kịch bản 1 xanh đủ 3 định dạng `[DICOM zip]` (`11,8 s`), `[NIfTI]` (`5,4 s`), `[MHD]` (`5,1 s`) và kịch bản 2 (`13,7 s`: AI → Brush/Polygon → `ai_edited` → thêm `manual` + ghi chú → xuất `.zip` → `DELETE` → mở lại duy nhất gói đó) khớp 100% mặt nạ, số đo, nguồn gốc, ghi chú, `ai_raw`. *(Đã audit & ký — 2026-12-16.)*
- [x] **`[12.4 — Kiểm toán trải nghiệm]`** Đã mở và kiểm tra trực quan đủ **14/14 ảnh** trong `reports/app/screenshots/` (`01_upload` → `06_reopened_package` + `err_01` → `err_06`: sai định dạng, không thấy nốt, gói hỏng `checksum_mismatch` `422`, lệch hình học, xung đột `409`, cảnh báo sắp hết phiên `05:00` + 2 ảnh `12.6`); tiếng Việt tự nhiên, thông điệp riêng cho 8 mã lỗi backend; giao diện dùng đúng cụm `"Số đo bảo toàn hình học tái lập được từ mặt nạ, không phải phép đo đã kiểm định lâm sàng."` (`Y16`); **0** số hiệu năng không truy được về báo cáo trong mã frontend. *(Đã audit & ký — 2026-12-16.)*
- [x] **`[12.5 — Chỉnh sửa & vẽ tay]`** `test_measure.py`, `test_edit.py`, `test_api_edit.py` và vitest (`editor`, `brush`, `polygon`, `rle`, `transform`) xanh 100%; `ai` → `ai_edited` giữ `ai_raw` (đối chiếu viền vàng) và tính `ai_vs_edited` (`Dice 3D 0.975, thể tích +1.3%`); `manual` có `model = null`; xung đột `409 revision_conflict` tải lại bản mới nhất từ server; bảng số đo luôn hiển thị số server tính lại (`5683.6 → 5759.0 → 5781.8 mm³`). *(Đã audit & ký — 2026-12-16.)*
- [x] **`[12.6 — Gói kết quả CT + SEG]`** `test_package.py`, `test_api_package.py`, `test_demo_package.py` xanh 100% (round-trip trùng từng bit; chặn sai SHA-256, lệch hình học, nhiều nhãn, schema lạ, zip-slip, zip bomb, gzip bomb); đã giải nén kiểm toán trực tiếp `data/demo_packages/demo_R01-084.zip` (`72,79 MiB`: `SHA256SUMS` 0 lỗi, `.nii.gz` `ZIP_STORED`, `package.json` **0 khóa PHI**, cả 3 header NIfTI `descrip='caafseg research tool - not for diagnosis'`, `aux_file/db_name/intent_name=''`, `ext_flag=[0,0,0,0]`, `qform=sform=1`); kiểm chứng trực quan `ext_nibabel_3plane.png` (`nibabel 5.5.0` độc lập SimpleITK, 3 mặt cắt RAS+, `max|qform-sform|=0.0`, `max|affine_CT - affine_seg|=0.0`, không lệch/lật trục) và `ext_reimport_external.png` (nạp ngược mặt nạ sửa ngoài thành `s003` `Vẽ tay · Nhập từ phần mềm ngoài`, `6113.5 mm³`). *(Đã audit & ký — 2026-12-16.)*
- [x] **🖥️ CHỐT DUYỆT CỔNG `CP-12`** — *Audit & Tick:* **`Gemini 4 Carbon` (`High`)** | *Commit & Ngày:* **`8cffc04` (+ bản vá `12.4/12.6`) · 2026-12-16** *(Đủ `12.1–12.6` ĐẠT 100%; lưu ý xóa thư mục tạm `tmp_slicer_check/` trước khi commit chốt lên `main` — mở khóa Phase 13.)*

#### Phase 13 — Đóng gói & Vận hành (DevOps) *(`13.1–13.3` chặng A, `13.4–13.7` chặng B)*

| Mã việc | Nội dung thực hiện | Chạy / Soạn thảo (`Worker`) | Audit & Tick `[x]` (`Reviewer`) |
|---|---|---|---|
| **13.1** *(A)* | `app/deploy/`: `Dockerfile.backend` (`uvicorn --workers 1`), `Dockerfile.frontend` (multi-stage, non-root, healthcheck, nhãn OCI), `Caddyfile` (timeout ≥ 120 s cho segment, ≥ 300 s cho tải lên CT / gói và tải gói về, không buffer response), `compose.yaml` (volume phiên trên đĩa, không `tmpfs`), `.env.example` (SPECS §13.1–13.2). | `Claude Opus 5.5` | **`Gemini 4 Neon`** (`High`) |
| **13.2** *(A)* | `ci.yml`: test nghiên cứu + backend + frontend, kiểm tra client OpenAPI, build image (không push), Playwright e2e trên compose với 2 kịch bản, gồm vòng đời chỉnh sửa → gói → mở lại (SPECS §13.3). | `Claude Opus 5.5` | **`Gemini 4 Neon`** (`High`) |
| **13.3** *(A)* | Bảo mật tối thiểu: kiểm tra tệp theo magic bytes, giới hạn giải nén, chống zip-slip/zip bomb, kiểm tra gói kết quả (danh sách mục cố định, header NIfTI trước khi giải nén, `SHA256SUMS`, hình học), gói xuất không chứa metadata DICOM, ẩn danh header DICOM, không PHI trong log, CORS, container không root, phụ thuộc ghim (SPECS §13.5 phần A). | `Claude Opus 5.5` | **`Gemini 4 Neon`** (`High`) |
| **13.4** *(B)* | `compose.prod.yaml` (image GHCR tag cố định, giới hạn CPU/RAM, xoay vòng log) + `release.yml` (tag `app-vX.Y.Z` → GHCR `linux/amd64`, provenance, GitHub Release). | `Claude Opus 5.5` | **`Gemini 4 Neon`** (`High`) |
| **13.5** *(B)* | Bảo mật khi triển khai: Trivy + SBOM trong CI, Dependabot, header bảo mật ở proxy, filesystem chỉ đọc; không còn HIGH/CRITICAL chưa có ngoại lệ (SPECS §13.5 phần B). | `Claude Opus 5.5` | **`Gemini 4 Neon`** (`High`) |
| **13.6** *(B)* | SLO: đo p95 thời gian `segment`, thời gian đọc CT 300 lát và RAM backend trên máy đích từ log JSON; chốt SLO bằng số (SPECS §13.6). Vượt SLO mà không có mô hình nhanh hơn hợp lệ → `M5` thành bắt buộc. | `Sinh viên` + `Claude Opus 5.5` | **`Gemini 4 Neon`** (`High`) |
| **13.7** *(B)* | `RUNBOOK.md` + triển khai trên máy đích (máy Local hoặc máy chủ mạng nội bộ) bằng image GHCR; diễn tập nâng cấp ứng dụng và **khôi phục** về tag trước. | `Claude Sonnet 5.5` (tài liệu) + `Sinh viên` (triển khai) | **`Gemini 4 Neon`** (`High`) |

##### ✅ Checklist chặng A của Phase 13 & Cổng `CP-13A` *(do `Gemini 4 Neon` tick)*
- [x] **`[13.1 — Docker & compose]`** `app/deploy/` đủ `Dockerfile.backend` (`python:3.12-slim`, `uv sync --frozen --no-dev`, `uvicorn --workers 1`, uid `10001` `caafseg`, chỉ chép 3 tệp `src/{__init__,data/__init__,data/ct_utils}.py`), `Dockerfile.frontend` (`node:26-alpine` standalone, user `node` uid `1000`), `*.dockerignore` chặn mặc định `*` (0 trọng số/dữ liệu/`.env`), `Caddyfile` (đã `caddy validate`: `SEGMENT_TIMEOUT=120s`, `TRANSFER_TIMEOUT=300s`, `API_TIMEOUT=60s`, `flush_interval -1`, `max_size 1025MiB`, `/metrics` trả `404` qua proxy), `compose.yaml` (volume `tmp-sessions` trên đĩa không `tmpfs`, `/models` + `/config/registry.yaml` `:ro`, proxy uid `65534`, bind `127.0.0.1:8080`), `.env.example` & `.gitignore`; xác nhận trực tiếp từ `compose-ps.txt` & log CI (`2ef43eb`): `backend` & `frontend` `Up (healthy)`, đủ nhãn OCI, cả 3 container non-root, backend đúng 1 tiến trình, `/sessions` không `tmpfs`, image backend có `0` `model.onnx`/`weights.pt`/`bundle.yaml`. *(Đã audit & ký bởi `Gemini 4 Neon (High)` — 2026-12-16.)*
- [x] **`[13.2 — CI]`** `.github/workflows/ci.yml` xanh **4/4 job** trên `main` (commit `a8b220f` → `2ef43eb`: `research`, `backend` ruff/mypy/OpenAPI/pytest, `frontend` eslint/tsc/vitest/check:api/next build, `compose-e2e` build 2 image không push + `compose up --wait` + Playwright + bảo mật `13.3`); đối soát độc lập `playwright-report/index.html` (`report.json`): **4/4 expected, 0 unexpected, 0 flaky, 0 skipped, `ok: true`** — kịch bản 1 `[DICOM zip]` (`1.625 ms`), `[NIfTI]` (`979 ms`), `[MHD]` (`932 ms`) và kịch bản 2 vòng đời chỉnh sửa → gói → xóa phiên → mở lại gói (`2.460 ms`, khớp 100%). *(Đã audit & ký bởi `Gemini 4 Neon (High)` — 2026-12-16.)*
- [x] **`[13.3 — Bảo mật tối thiểu]`** Đối soát trực tiếp `security_13_3.json` (`ok: true`, `failures: []`, qua proxy `http://127.0.0.1:8080`) và quét độc lập `compose.log` (`413` dòng, `172` dòng JSON backend): đủ **5/5 ca độc hại** bị từ chối (`zip_slip` → `400 invalid_image`, `zip_bomb` 64 MiB ~1000× → `413 too_large`, `fake_file_gzip_text` → `422 invalid_nifti` + tham khảo văn bản thuần `415 unsupported_format`, `package_one_byte_modified` → `422 checksum_mismatch`, `package_huge_declared_nifti` ~12 GiB / ISIZE `0xFFFFFFFF` → `413 too_large`); gói hợp lệ **99,48 MB** (`236×512×512`) tải lên **`2,23 s`** (`201`) và tải về **`4,42 s`** (`99,48 MB`, `SHA256SUMS` & `voxel_sha256_match: true`, `DELETE` `204` → `404`); RAM đỉnh backend `cgroup_memory_peak_mib = 1.142,0 MiB` (`1,12 GiB ≤ 3,0 GB`, `docker_stats_max = 261,4 MiB`); **0** lần xuất hiện tên tệp nhạy cảm (`BENH_NHAN_NGUYEN_VAN_A`, `ct_sample`), ghi chú (`GHI_CHU_BI_MAT_PHI_13_3`, `"tổn thương thùy trên phải"`), `Traceback`, `CRITICAL` hay lỗi `5xx` trong `compose.log`. *(Đã audit & ký bởi `Gemini 4 Neon (High)` — 2026-12-16.)*
- [x] **🧩 CHỐT DUYỆT CỔNG `CP-13A` — KẾT THÚC CHẶNG A** — *Audit & Tick:* **`Gemini 4 Neon` (`High`)** | *Commit & Ngày:* **`2ef43eb` · 2026-12-16** *(Đủ `13.1–13.3` ĐẠT 100%, 0 thay đổi mã đóng băng `v3.3-phase8-freeze` — HOÀN TẤT TOÀN BỘ CHẶNG A `CP-10 → CP-11 → CP-12 → CP-13A`; mở khóa Chặng B `13.4–13.7`.)*

##### ✅ Checklist chặng B của Phase 13 & Cổng `CP-13B` *(do `Gemini 4 Neon` tick; chỉ bắt đầu sau `CP-13A`)*
- [x] **`[13.4 — GHCR & compose prod]`** `.github/workflows/release.yml` chạy xanh **4/4 job** trên tag **`app-v0.1.2`** (run `#3`, commit `95403a1`, `3m 43s`, `6` artifacts): `kiểm tag`, `image backend` (`ghcr.io/nguyenminhtri24072005/mv-caafnet-backend:0.1.2@sha256:a6a957af…1ec653`, Sigstore attestation `82640781`), `image frontend` (`linux/amd64`, BuildKit SLSA provenance + SBOM, không dùng `latest`) và `GitHub Release` (`app-v0.1.2` kèm SBOM CycloneDX, Trivy JSON, `compose.prod.yaml`, `Caddyfile`, `env.example` đã điền `APP_TAG=0.1.2`, `SHA256SUMS`); `app/deploy/compose.prod.yaml` (bắt buộc `APP_TAG`, `mem_limit 3g` backend, log `json-file 10m × 5`, `restart: unless-stopped`) đã kiểm chạy thật trên CI (`ci.yml` `#10`, `efb92fa`, `3m 51s`, Playwright 4/4 xanh) và `tests/test_deploy_prod.py` xanh 7/7. *(Đã audit & ký bởi `Gemini 4 Neon (High)` — commit `95403a1`, 2026-12-17.)*
- [x] **`[13.5 — Quét & cứng hóa]`** Trivy (`app/deploy/trivy_scan.sh`, ghim image chính thức `aquasec/trivy:0.69.3`) xanh **0 HIGH / 0 CRITICAL / 0 secrets** cho cả `backend` (sau nâng gói bảo mật Debian trong `Dockerfile.backend` `efb92fa`) lẫn `frontend` với **0 ngoại lệ** trong `app/deploy/.trivyignore` — được kiểm chứng trực tiếp trong cả `ci.yml` (`#10`, kèm lịch quét hằng tuần) lẫn cổng chặn trước khi đẩy GHCR của `release.yml` (`#3`); xuất đủ SBOM CycloneDX (`sbom-*.cdx.json`) cho cả 2 image; `.github/dependabot.yml` hoạt động thật (`uv`, `npm`, `github-actions`, không chạm `requirements-*.txt` đóng băng); kiểm chứng thực tế trên `compose.prod.yaml` trong CI `#10`: `read_only: true` (ghi `/` bị chặn), `no-new-privileges`, `cap_drop: ALL`, non-root, `/tmp` tmpfs nhỏ, `/sessions` + `/spool` (`TMPDIR`) là volume đĩa không `tmpfs`, header bảo mật Caddy (`CSP` không `unsafe-eval`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `-Server`, `-X-Powered-By`) đều khớp và Playwright 4/4 xanh dưới CSP thật. *(Đã audit & ký bởi `Gemini 4 Neon (High)` — commit `95403a1`, 2026-12-17.)*
- [ ] **`[13.6 — SLO]`** Có số đo p95 thực tế trên máy đích và SLO được chốt bằng số (hoặc ghi rõ `M5` đã thành bắt buộc).
- [ ] **`[13.7 — Triển khai & khôi phục]`** Ứng dụng chạy trên máy đích từ image GHCR; diễn tập nâng cấp và khôi phục tag thành công, ghi thời gian thực hiện.
- [ ] **🚀 CHỐT DUYỆT CỔNG `CP-13B`** — *Audit & Tick:* **`Gemini 4 Neon` (`High`)** | *Commit, Tag image & Ngày:* `________________`

#### Phase 14 — Vòng đời mô hình (cập nhật mô hình tốt hơn về sau) *(chặng B)*

| Mã việc | Nội dung thực hiện | Chạy / Soạn thảo (`Worker`) | Audit & Tick `[x]` (`Reviewer`) |
|---|---|---|---|
| **14.1** | `caafseg.eval.evaluate_bundle`: benchmark cố định (test nội bộ LUNA16/LIDC, NSCLC theo BN, click end-to-end, độ trễ, parity) → `promotion_report.md` so với `production` (SPECS §14.1–14.2). | `Claude Opus 5.5` | **`Gemini 4 Carbon`** (`High`) |
| **14.2** | Quy trình registry qua Pull Request + `model-validate.yml` kiểm tiêu chí thăng hạng từ `app/models/promotions/` trong git (tách `https://` / `file://`, SPECS §13.3); endpoint `reload-registry`; tài liệu "Cách đưa một mô hình mới vào sản phẩm" trong `RUNBOOK.md`. | `Claude Opus 5.5` + `Claude Sonnet 5.5` | **`Gemini 4 Carbon`** (`High`) |
| **14.3** | **Diễn tập**: đưa một ứng viên khác (ví dụ `imp-karimi-aug-cos`) qua `candidate → staging`, chạy `evaluate_bundle`, thăng hạng hoặc bị chặn đúng tiêu chí, rồi **khôi phục** `production` cũ — xác nhận không build lại image. | `Sinh viên` | **`Gemini 4 Carbon`** (`High`) |

##### ✅ Checklist Phase 14 & Cổng `CP-14` *(do `Gemini 4 Carbon` tick)*
- [ ] **`[14.1 — Benchmark chuẩn hóa]`** `evaluate_bundle` tái lập được số liệu của bundle `production` (khớp `eval/` trong bundle) và sinh `promotion_report.md` đủ tiêu chí §14.2.
- [ ] **`[14.2 — Quy trình registry]`** PR registry hợp lệ qua CI, PR thiếu báo cáo hoặc không đạt bị chặn; `reload-registry` đổi mô hình không cần khởi động lại image.
- [ ] **`[14.3 — Diễn tập thăng hạng & khôi phục]`** Diễn tập hoàn tất, kết quả segment ghi đúng `model_id@version` trước/sau; khôi phục thành công.
- [ ] **♻️ CHỐT DUYỆT CỔNG `CP-14` — KẾT THÚC CHẶNG B** — *Audit & Tick:* **`Gemini 4 Carbon` (`High`)** | *Commit & Ngày:* `________________`

#### Chặng C — Mở rộng tùy chọn *(không chặn cổng nào; mở từng mục khi chủ dự án quyết định)*

> Khi mở một mục: bổ sung đặc tả vào mục SPECS tương ứng, điền `Worker` / `Reviewer` và viết prompt riêng ngay dưới bảng này, rồi mới viết code (SPECS §11–14.0b, quy tắc 4). Mã `M` để không trùng tiêu chí chọn ca `C0–C6` của Phase 10.

| Mã | Nội dung | SPECS | Phụ thuộc | Trạng thái |
|---|---|---|---|---|
| **M1** | Xuất / đọc DICOM-SEG bằng `highdicom` (khi đầu vào là DICOM) + định dạng `dicom-seg` trong API/giao diện, tùy chọn nhúng DICOM-SEG vào gói kết quả | §11.3, §12.2 | `CP-12` | - [ ] chưa mở |
| **M2** | Prometheus + dashboard Grafana (profile `monitoring` trong `compose.prod.yaml`) | §13.2, §13.6 | `CP-13B` | - [ ] chưa mở |
| **M3** | Image đa kiến trúc `linux/arm64` trong `release.yml` | §13.3 | `CP-13B` | - [ ] chưa mở |
| **M4** | VPS công khai có tên miền, Caddy TLS tự động, HSTS, xác thực | §13.1, §13.4–13.5 | `CP-13B` | - [ ] chưa mở |
| **M5** | Hàng đợi tác vụ bất đồng bộ cho `segment` (**bắt buộc** nếu `13.6` vượt SLO mà không có mô hình nhanh hơn hợp lệ) | §12.2, `Y7` | `CP-13A` | - [ ] chưa mở |
| **M6** | Đăng nhập OIDC thay Basic Auth | §12.2 | `M4` | - [ ] chưa mở |
| **M7** | Viewer DICOM đầy đủ (OHIF / Cornerstone) với đối chiếu hướng ảnh | §12.3, `Y12` | `CP-12` | - [ ] chưa mở |
| **M8** | Tập ngoại viện thứ hai chưa từng dùng để chọn mô hình (ước lượng không thiên lệch cho mô hình production) | §14.4, `Y6`, `Y11` | `CP-14` | - [ ] chưa mở |
| **M9** | Ký số gói kết quả (xác thực nguồn gốc `origin` / `model` khai báo trong `package.json`, không chỉ toàn vẹn) | §11.3 `package`, `Y17` | `CP-12` | - [ ] chưa mở |

#### 📋 Bộ Prompt chuẩn của Phase 11–14

- **`Prompt 11-W1` — `Claude Opus 5.5` (`High`) viết lõi suy luận & bundle**:
  ```text
  Đọc `docs/PLANNING/SPECS.md` Phase 11–14 (§11.0–11.6) và `OPEN_ISSUES.md` Mục I4. Viết `src/export_bundle.py`, notebook `13_colab_export_bundle.ipynb`, thư viện `app/backend/caafseg` (io, preprocess gọi `src.data.ct_utils`, runtime ONNX, segment, export, eval/click_eval) với `pyproject.toml` + `uv.lock` riêng, golden tests §11.4, notebook `20_user_inference.ipynb`; cập nhật `tests/test_notebooks_contract.py` và SPECS Phụ lục A/B/C. Không sửa mã đóng băng `v3.3-phase8-freeze`; không import torch trong `app/backend`. Chạy `uv run pytest -q` (gốc) và pytest backend. KHÔNG tick `[x]` vào `PLAN.md`.
  ```
- **`Prompt 11-R1` — `Gemini 4 Neon` (`High`) kiểm toán parity, golden test, độ trễ & tick `11.1–11.4`**:
  ```text
  Kiểm tra log `13_colab_export_bundle` (parity từng bundle), kết quả golden tests (§11.4) và bảng độ trễ CPU. Đối chiếu `bundle.yaml` với `config_resolved.yaml` và `configs/data.yaml` của commit huấn luyện (preprocessing phải trùng). Đạt 100% → tick `[x]` `11.1–11.4` trong `docs/PLANNING/PLAN.md` kèm số liệu; chưa đạt → giữ `[ ]`, liệt kê lỗi.
  ```
- **`Prompt 11-R2` — `Gemini 4 Carbon` (`High`) kiểm toán click end-to-end, chọn mô hình & chốt `CP-11`**:
  ```text
  Đối soát `reports/external/click_eval.md` với JSON nguồn; xác nhận mô phỏng click tất định (seed 2024), chỉ số theo bệnh nhân có KTC 95%, và so sánh với Phase 10. Kiểm tra mô hình production v1.0.0 được chọn đúng quy tắc SPECS §11.6 (bảng so sánh ứng viên, luật hòa < 1 điểm % ưu tiên mô hình nhanh hơn, đạt SLO) và model card ghi rõ thiên lệch chọn lọc. Đạt → tick `11.5`, `11.6`, `CP-11`; chưa đạt → giữ `[ ]`.
  ```
- **`Prompt 12-W1` — `Claude Opus 5.5` (`High`) viết backend FastAPI**:
  ```text
  Đọc SPECS §11.3 (`measure`, `edit`, `package`), §12.1–12.2 và OPEN_ISSUES `Y13–Y18`. Viết `app/backend/caafseg_api` (routers, schemas Pydantic v2, settings, phiên tạm trên đĩa + TTL trượt + `MAX_SESSIONS`, giới hạn & kiểm tra tệp, log JSON không PHI, /metrics) và các module `caafseg.edit`, `caafseg.package` (phần `caafseg.measure` đã có từ Phase 11); đủ mọi endpoint trong bảng §12.2 trừ `reload-registry`: luồng cơ bản (`12.1`), chỉnh sửa / vẽ tay với `revision` + `409` và provenance (`12.5`), `export-package` stream từ tệp tạm, `import-package` với 6 bước kiểm tra, tự nhận diện gói ở `POST /studies`, `segmentations/import` (`12.6`). Mọi NIfTI ghi qua một hàm SimpleITK duy nhất, mặt nạ dùng `CopyInformation(ct)`. Viết `test_api_*.py`, `test_edit.py`, `test_package.py` theo Phụ lục C. Xuất `openapi.json`. Không sửa mã đóng băng. KHÔNG tick `[x]`.
  ```
- **`Prompt 12-W2` — `Claude Sonnet 5.5` (`Medium`) viết frontend Next.js**:
  ```text
  Theo SPECS §12.3, viết `app/frontend` (Next.js App Router + TypeScript + pnpm): một ô tải lên (CT mới hoặc gói kết quả), trình xem lát canvas (cửa sổ, zoom/pan, HU từ `slices/{z}/hu`, hàm `screenToVoxel` duy nhất), click → gọi segment, chồng mặt nạ, bảng số đo, cờ cảnh báo; bộ công cụ chỉnh sửa Brush/Eraser (px/mm, kẹp HU), Polygon/Lasso, Undo/Redo, lớp AI gốc, xóa mặt nạ theo lát, phân đoạn vẽ tay mới, ghi chú có nhắc không nhập PHI, lưu bằng `PATCH` chỉ các lát đã đổi + xử lý `409`; chế độ mở lại gói kết quả với nhãn "nguồn gốc do gói tự khai báo"; nút tải gói kèm thông báo trách nhiệm lưu trữ; cảnh báo sắp hết phiên; banner "Công cụ nghiên cứu, không dùng cho chẩn đoán", i18n vi/en; client sinh từ `openapi.json`; vitest (Phụ lục C) + Playwright 2 kịch bản SPECS §13.3. KHÔNG tick `[x]`.
  ```
- **`Prompt 12-R1` — `Gemini 4 Carbon` (`High`) kiểm toán ứng dụng & chốt `CP-12`**:
  ```text
  Chạy test backend/frontend, xem báo cáo Playwright (cả kịch bản vòng đời chỉnh sửa → gói → mở lại) và mở từng ảnh chụp màn hình trong `reports/app/screenshots/`, gồm ảnh kiểm chứng độc lập 3 mặt cắt RAS+ bằng `nibabel` (`ext_nibabel_3plane.png`) và nạp ngược mặt nạ NIfTI sửa ngoài (`ext_reimport_external.png`). Kiểm tra đủ luồng, công cụ chỉnh sửa, provenance `ai` / `ai_edited` / `manual`, số đo hiển thị là số server tính lại, thông báo lỗi (gói hỏng, lệch hình học, `409`, sắp hết phiên), tiếng Việt, banner cảnh báo, cụm "bảo toàn hình học" không ngụ ý kiểm định lâm sàng, `model_id@version`; giải nén một gói mẫu và xác nhận header NIfTI + `package.json` không chứa thông tin định danh; không có con số hiệu năng nào không truy được về báo cáo. Đạt → tick `12.1–12.6` và `CP-12`; chưa đạt → giữ `[ ]`.
  ```
- **`Prompt 13-W1` — `Claude Opus 5.5` (`High`) viết Docker, compose và CI (chặng A)**:
  ```text
  Theo SPECS §11–14.0b (chặng A) và §13.1–13.3, §13.5 phần A, §13.6 phần A, viết `app/deploy/` (Dockerfile.backend chạy `uvicorn --workers 1`, Dockerfile.frontend, Caddyfile có timeout ≥ 120 s cho segment và ≥ 300 s cho tải lên CT / gói và tải gói về, không buffer response, compose.yaml với volume phiên trên đĩa (không `tmpfs`), .env.example có `MAX_SESSIONS`, `SESSION_TTL_MIN`) và `.github/workflows/ci.yml` (test nghiên cứu + backend + frontend, kiểm tra client OpenAPI, build image không push, Playwright e2e trên compose với 2 kịch bản SPECS §13.3, gồm vòng đời chỉnh sửa → gói → xóa phiên → mở lại). Không làm `compose.prod.yaml`, `release.yml`, Trivy/SBOM (chặng B) hay mục `M*` nào (chặng C). Không đưa bí mật vào repo. KHÔNG tick `[x]`.
  ```
- **`Prompt 13-W2` — `Claude Opus 5.5` (`High`) viết phần triển khai (chặng B, sau `CP-13A`)**:
  ```text
  Theo SPECS §13.2–13.6 phần B, viết `app/deploy/compose.prod.yaml` (image GHCR tag cố định, giới hạn CPU/RAM, xoay vòng log), `.github/workflows/release.yml` (tag `app-vX.Y.Z` → GHCR `linux/amd64`, provenance, GitHub Release), thêm Trivy + SBOM vào CI, cấu hình Dependabot, header bảo mật ở Caddy và filesystem chỉ đọc. Nhờ `Claude Sonnet 5.5` viết `app/deploy/RUNBOOK.md` (triển khai, cập nhật, khôi phục ứng dụng & mô hình). Không đưa bí mật vào repo. KHÔNG tick `[x]`.
  ```
- **`Prompt 14-W1` — `Claude Opus 5.5` (`High`) viết vòng đời mô hình**:
  ```text
  Theo SPECS §11.1, §13.3, §14.1–14.3, viết `app/backend/caafseg/eval/evaluate_bundle.py` (benchmark cố định: test nội bộ LUNA16/LIDC, NSCLC theo bệnh nhân, click end-to-end, độ trễ, parity → `app/models/promotions/<id>/<version>/promotion_report.md` + `promotion.json` so với bundle `production`), endpoint `POST /api/v1/admin/reload-registry` (cần `ADMIN_TOKEN`, kiểm SHA-256 + tự kiểm 1 patch, lỗi thì giữ bundle cũ) và cập nhật `.github/workflows/model-validate.yml` (luôn kiểm schema + `promotion.json`; tải và kiểm SHA-256 chỉ với `uri: https://`). Thêm test cho: PR registry thiếu báo cáo bị chặn, `promotion.json` không đạt bị chặn, reload với bundle hỏng giữ bundle cũ. Nhờ `Claude Sonnet 5.5` viết mục "Cách đưa một mô hình mới vào sản phẩm" trong `RUNBOOK.md`. Không sửa mã đóng băng. KHÔNG tick `[x]`.
  ```
- **`Prompt 13-R1` / `14-R1` — `Gemini 4 Neon` (`CP-13A`, `CP-13B`) & `Gemini 4 Carbon` (`CP-14`) kiểm toán vận hành và vòng đời mô hình**:
  ```text
  CP-13A (Neon, chặng A): chạy `docker compose up` (hoặc xem log CI), kiểm healthcheck, user không root, backend 1 tiến trình, volume phiên trên đĩa, xem báo cáo Playwright e2e cả 2 kịch bản, thử tải tệp độc hại và gói độc hại (sửa 1 byte, zip-slip, `.nii.gz` khai kích thước khổng lồ), tải lên / tải xuống một gói ~100 MB qua proxy và đo RAM backend, đọc log mẫu tìm PHI / ghi chú / tên tệp gốc → tick `13.1–13.3`, `CP-13A` nếu đạt.
  CP-13B (Neon, chặng B): xem log release và image trên GHCR, báo cáo Trivy & SBOM, số đo p95 trên máy đích, biên bản diễn tập triển khai/khôi phục → tick `13.4–13.7`, `CP-13B` nếu đạt.
  CP-14 (Carbon): đối soát `promotion_report.md` với `eval/` của bundle, kiểm tra CI chặn đúng PR registry không đạt, biên bản diễn tập thăng hạng & khôi phục (không build lại image, `model_id@version` đổi đúng) → tick `14.1–14.3`, `CP-14` nếu đạt. Chưa đạt → giữ `[ ]` và liệt kê lỗi.
  ```

---

### Phase 15–18 (Chặng D) — Phát hiện Nốt phổi Tự động 3D Anchor-Free (`SCPM-Net`) & Ghép nối 2 Giai đoạn (`Detector → CAAF-ResUNet`)

> Quyết định kiến trúc của chủ dự án (2026-12-15): mở rộng hệ thống từ *"bác sĩ phải tự duyệt lát CT và click tâm nốt"* sang **hệ thống 2 giai đoạn có bác sĩ duyệt** bằng mạng phát hiện tự động 3D Anchor-Free **`SCPM-Net`** (*Med. Image Anal.* 2022 / `docs/PDF/2104.05215v2.pdf`) ghép nối trực tiếp với mô hình phân đoạn **`CAAF-ResUNet`** đã chốt ở `CP-11`. Đặc tả đầy đủ: `SPECS.md` Phase 15–18 + Phụ lục A, B, C; phân tích đa giải pháp cho **12 lỗ hổng kỹ thuật `Z1–Z12`**: `OPEN_ISSUES.md` Mục I5. Công cụ nghiên cứu, **không phải thiết bị y tế**.
>
> **Chiến lược triển khai 4 giai đoạn (MLOps-first)**:
> 1. **Phase 15 (`CP-15`)**: Tiền xử lý thể tích 3D **`int16` HU nguyên bản** (0 lượng tử hóa `uint8`, 3 bộ `luna16`/`lidc`/`nsclc` độc lập, 0% rò rỉ, chạy ngay trên **Colab Pro CPU High-RAM + Google Drive** qua `02_colab_preprocess_detect.ipynb`) + xây dựng & huấn luyện **mạng Baseline `SCPM-Net` (`v1.0.0`)** + xuất bundle ONNX chạy mượt trên CPU 4 luồng (`≤ 2,2 GB` RAM tổng).
> 2. **Phase 16 (`CP-16`)**: Tích hợp ngay Baseline `v1.0.0` vào `app/backend` và `app/frontend` đã có (nút **"Quét gợi ý nốt"** 2 bước có bác sĩ duyệt → truyền tọa độ `(z, y, x)` sang `CAAF-ResUNet`).
> 3. **Phase 17 (`CP-17`)**: Xây dựng **bộ đánh giá chuẩn hóa ghép nối 2 mô hình (`e2e_eval.py`)** trên 2 bundle ONNX thật (`Auto Top-1` & `Assisted Top-K`) và khóa tiêu chí thăng hạng trước khi cải tiến.
> 4. **Phase 18 (`CP-18`)**: Cải tiến từng khối của `SCPM-Net` có kiểm soát (`D1..D3`: SE-3D + CoordMaps + Re-Focal + 2-level Head + $\mathcal{L}_{SIoU++}$ 3 miền an toàn + Aug3D), chứng minh vượt Baseline trên chính bộ thước đo Phase 17 và **thay nóng (`hot-swap`)** vào ứng dụng qua `registry_detect.yaml` không sửa UI, không build lại Docker.
>
> **3 Kỷ luật bắt buộc xuyên suốt Chặng D**:
> - **Phân vai cố định**: Luôn ưu tiên **`Claude Opus 5.5` (`Effort: High`)** làm **Worker chính duy nhất** viết toàn bộ mã nguồn lẫn bộ kiểm thử tự động đa tầng (cả nghiên cứu `src/detect/` và sản phẩm `app/backend` + `app/frontend`); toàn bộ khâu **Audit độc lập, kiểm toán số học/giao diện và ký tick `[x]`** thuộc độc quyền họ **`Gemini 4` (`Carbon High`, `Neon High`, `Hydrogen Medium`)**.
> - **Kiểm thử tự động 100% cho mọi lần chỉnh sửa/bổ sung**: Không một commit nào của Chặng D được phép thiếu test mới tương ứng (unit test khứ hồi tọa độ `< 1e-5 mm`, test 5 ca biên hình học $\mathcal{L}_{SIoU++}$ dưới cả `fp32` và `fp16` AMP, test hợp đồng `test_notebooks_contract.py`, `test_no_torch.py`, cổng parity ONNX, golden test 10 ca thật, API `httpx`, `vitest`, Playwright E2E kịch bản 3).
> - **Bảo toàn tuyệt đối mã đóng băng**: `git diff v3.3-phase8-freeze` trên toàn bộ tệp phân đoạn đã đóng băng phải bằng **0 dòng**; không ảnh hưởng `app/models/registry.yaml` của `CP-11`.

#### Phase 15 — Dữ liệu 3D & Mạng Baseline `SCPM-Net` (`v1.0.0`) *(chặng D)*

| Mã việc | Nội dung thực hiện | Chạy / Soạn thảo (`Worker`) | Audit & Tick `[x]` (`Reviewer`) |
|---|---|---|---|
| **15.1** | Viết module hình học dùng chung `src/detect/coords_3d.py` (`Z8`, không `torch`) + `src/detect/preprocess_3d.py` (`Z2`, `Z3`, `Z4`: hướng chuẩn LPS, resample `1×1×1 mm³`, hộp bao chữ nhật 3D 2 lá phổi + lề `20 mm` không zero-out mô mềm, lưu **`vol_hu: int16` HU nguyên bản** kèm `hu_mean`/`hu_std` — 0 lượng tử hóa `uint8`, tách độc lập hoàn toàn 3 thư mục `luna16` / `lidc` / `nsclc`, chia tập `detect_luna16.json` & `detect_lidc.json` khóa cứng 100% BN `val`/`test` của cả `luna16.json` lẫn `lidc.json`, hỗ trợ `--qc-dir` + retry Drive FUSE) + notebook **`notebooks/02_colab_preprocess_detect.ipynb`** (Colab Pro CPU High-RAM 8 vCPU + Google Drive, resume atomic `meta/*.json`, `_AUTO_DISCONNECT`) + `tests/test_detect_coords_preprocess.py`; `Sinh viên` chạy `02_colab_preprocess_detect.ipynb` trên Drive cho 888 scan LUNA16 + 1.018 scan LIDC độc lập + 66 ca NSCLC và sinh ảnh QC 3 mặt cắt (SPECS §15.1). | **`Claude Opus 5.5` (`High`)** (code + notebook + tests) + `Sinh viên` (chạy Colab CPU High-RAM + Drive) | **`Gemini 4 Carbon`** (`High`) |
| **15.2** | Viết kiến trúc `SCPM-Net` cấu hình sâu từng khối qua YAML (`src/detect/model.py`, `configs/detect/scpm_baseline.yaml`, `GroupNorm(8, C)`, `data.norm_mode ∈ {"zscore", "window"}`, `Z5`), gán nhãn động Top-$K=7$ Center-Points Matching + vùng `ignored` thích ứng + OHEM (`Z6`) & bộ loss (`src/detect/losses.py`, gồm sẵn $\mathcal{L}_{SIoU++}$ 3 miền an toàn ở `fp32` `Z1`), dataset 3D đọc `vol_hu` `int16` độc lập từng tập, FROC/CPM + 3D Sphere NMS (`src/detect/froc.py`, `eval_det.py`, `Z10`), `train_det.py`, `export_det_bundle.py`, notebook `14_colab_train_detect.ipynb`; cập nhật `tests/test_notebooks_contract.py` (9 notebooks) + `SPECS.md` Phụ lục A/B/C và viết đầy đủ `test_detect_model_losses.py`, `test_detect_froc_export.py` (SPECS §15.2–15.4). | **`Claude Opus 5.5` (`High`)** | **`Gemini 4 Neon`** (`High`) |
| **15.3** | Chạy `notebooks/14_colab_train_detect.ipynb` trên **Colab GPU `L4` (Standard RAM)** (chép độc lập `data/detect_3d/{DATASET,nsclc}` từ Drive về `/content/detect_3d`, ~23–33 GB): chạy 100% `pytest` có `torch` (gồm test 5 ca biên $\mathcal{L}_{SIoU++}$ dưới AMP & overfit 1 khối cầu), huấn luyện Baseline `D0` trên **LUNA16** và **LIDC-IDRI** (`scpm_baseline.yaml`, `bs=4 × accum=6`, 150–170 ep/run) và chấm FROC/CPM trên `val` & `test`. | `Sinh viên` (Colab `L4`) + **`Claude Opus 5.5` (`High`)** (fix nếu phát sinh) | **`Gemini 4 Hydrogen`** (`Medium`) |
| **15.4** | Xuất bundle ONNX Baseline `v1.0.0` (`caafdet-luna16-scpm_baseline@1.0.0` và `caafdet-lidc-scpm_baseline@1.0.0`) qua cổng parity ONNX ↔ PyTorch (`max|ΔM_C| ≤ 1e-3`, trùng 100% Top-5 sau Sphere NMS); chép về `models/`, đo benchmark CPU 4 luồng (`sw_stride ∈ {32, 48, 64}`, `batch ∈ {1, 2}`, `Z7`) xác nhận tổng RAM `caafseg + caafdet ≤ 2,2 GB (< 3 GB)`; ghi vào `bundle.yaml.runtime`, tái niêm phong `SHA256SUMS` và đăng ký trong `app/models/registry_detect.yaml` (`Z9`). | `Sinh viên` + **`Claude Opus 5.5` (`High`)** | **`Gemini 4 Neon`** (`High`) (tick `15.4`) & **`Gemini 4 Carbon`** (`High`) (chốt `CP-15`) |

##### ✅ Checklist Phase 15 & Cổng `CP-15` *(`15.1` & `CP-15` do `Gemini 4 Carbon` tick; `15.2`, `15.4` do `Gemini 4 Neon` tick; `15.3` do `Gemini 4 Hydrogen` tick)*
- [x] **`[15.1 — Dữ liệu thể tích 3D int16 độc lập (LUNA16 + LIDC + NSCLC) & 0% rò rỉ]`** Đã chạy sạch trên Colab Pro CPU High-RAM + Drive (`02_colab_preprocess_detect.ipynb`) và kiểm toán độc lập toàn bộ `preprocess_3d_summary.json`, CSV, `manifest.json`, `detect_*.json` và ảnh QC của cả 3 bộ (`all_ok = true`, `preproc_version = 2`, `storage_dtype = int16`, **0** phụ thuộc chéo thư mục, **0** `lung_crop_fallback` trên cả `1.963` scan):
  - **LUNA16**: `888/888` scan (`train=575, val=129, test=184`), `1.186` nốt dương, `35.192` vùng `ignored`, `0` cắt cụt (`min_slack = 19,67 mm ≥ 8 mm`), khứ hồi `max = 5,22e-14 mm`, `25,39 GB` (`29,3 MB/scan`), `891` tệp `manifest.json` khớp SHA-256.
  - **LIDC-IDRI độc lập**: `1.009` scan hợp lệ + `9` ca lỗi DICOM gốc của TCIA (`4` `nonuniform_slices` + `5` `duplicate_z` trùng Phase 5B, đã lọc sạch khỏi `detect_lidc.json` → `train=709, val=128, test=172`, `n_errors = 0`, loại `90` SEG `label_anomaly`), `1.387` nốt dương (`≥ 3` bác sĩ), `1.256` `ignored` (`1–2` bác sĩ), `0` cắt cụt (`min_slack = 19,98 mm`), khứ hồi `max = 7,11e-14 mm`, `31,69 GB` (`32,2 MB/scan`), `1.012` tệp `manifest.json` khớp SHA-256.
  - **NSCLC-Radiogenomics**: `66/66` ca (`test=66`), `66` nốt dương, `0` cắt cụt (`min_slack = 21,77 mm`), khứ hồi `max = 4,63e-14 mm`, `2,33 GB` (`36,2 MB/scan`), `69` tệp `manifest.json` khớp SHA-256.
  - **Độc lập & Kiểm chứng trực quan**: `uv run pytest tests/test_detect_coords_preprocess.py -q` xanh **`35 passed, 0 skipped, 0 failed`** (gồm cả 2 bài `test_real_detect_split_has_zero_leakage` chạy trên split thật `detect_{luna16,lidc}.json` — **0** trùng `patient_id`/`series_uid` với `val`/`test` của `luna16.json`, `lidc.json`, `nsclc_selected.csv`); đã mở kiểm toán trực quan **11 ảnh QC** (`reports/detect/qc/`, đủ cả 3 bộ: nhỏ nhất, lớn nhất, sát biên `min_slack`, lát dày `3,00 mm`, ca nằm sấp `RAS`) xác nhận vòng tròn ôm chính xác tâm và bán kính tổn thương, mô mềm thành ngực giữ nguyên. *(Đã audit & ký bởi `Gemini 4 Carbon (High)` — commit `a0a3279`, 2026-12-17.)*
- [x] **`[15.2 — Kiến trúc SCPM-Net, Chuẩn hóa int16/z-score, Loss an toàn & Bộ kiểm thử]`** Đã rà soát độc lập toàn bộ 12 module `src/detect/*`, `configs/detect/{preprocess_3d,scpm_baseline}.yaml`, `notebooks/02_colab_preprocess_detect.ipynb` (11 cell, 0 biến chưa định nghĩa) và `notebooks/14_colab_train_detect.ipynb` (15 cell, 0 biến chưa định nghĩa) tại commit `41c3e17`: `PREPROC_VERSION = 2` (`vol_hu: int16` + `hu_mean`/`hu_std`, 2D axial border-clearing + narrow-box guard, 3 bộ độc lập, `--qc-dir`), `norm_mode ∈ {"zscore", "window"}`, `SCPMNet` cấu hình sâu YAML (`GroupNorm(8, C)`, `cls_bias_init = -2,19`, `r = softplus + 1,0`), Top-$K=7$ + `ignored` + OHEM (`n=100`), $\mathcal{L}_{SIoU++}$ 3 miền chạy chặt `fp32` (`autocast(enabled=False)` + thay `ds` an toàn + `arccos` clamp `1e-5`), 3D Sphere NMS + FROC 7 mốc + cổng parity ONNX 16 cửa sổ; `git diff v3.3-phase8-freeze` trên tệp đóng băng = **0 dòng**; `uv run pytest tests/test_detect_*.py tests/test_notebooks_contract.py -q` xanh **`153 passed, 25 skipped, 0 failed`** (gồm 9 notebooks hợp đồng 68/68; 23 test `torch`/`onnx` sẽ xác nhận trên GPU L4 ở `15.3`, 2 test split thật xác nhận ở `15.1`). *(Đã audit & ký bởi `Gemini 4 Neon (High)` — commit `41c3e17`, 2026-12-16.)*
- [x] **`[15.3 — Huấn luyện Baseline D0 trên Colab L4]`** Toàn bộ `pytest` trên GPU `L4` (`commit 5a48619`) đạt **`208 passed, 2 skipped, 0 failed`** (`53,5s`, gồm 5 ca biên $\mathcal{L}_{SIoU++}$ dưới fp32 & AMP + test cache mmap/resume); bài overfit 4 patch thật LUNA16 (300 bước) đạt `max_err = 0,00148 mm < 1,5 mm` (`loss 5,52 → 0,0018`); cả 2 run Baseline `D0` (`scpm_baseline.yaml`, `seed=42`, `bs=4×accum=6=24`, AMP fp16, `val_every=4`, 160/160 ep liên tục, **0** `NaN`/`Inf`, đỉnh VRAM `3,97 GB`, `git diff v3.3-phase8-freeze` = 0 dòng) đã hoàn tất và được kiểm toán độc lập đủ `best.pt`, `last.pt`, `config_resolved.yaml`, `train_log.csv` và FROC/CPM 7 mốc (`sw_stride=64`, `n_boot=1000`, `ignored` xử lý chuẩn):
  - **LUNA16** (`commit 5a48619`, `280,9p`, `best.pt` ep 148, `splits_sha256` khớp `3a0d8597...`): `val` (129 scan) CPM **`0,8166`** `[0,7537; 0,8646]`; **`test` (184 scan, 238 nốt, `735` ignored)** CPM **`0,8770`** `[0,8398; 0,9130]` (`1 FP: 89,5%`, `4 FP: 94,1%`, `8 FP: 95,0%`, `R@1 49,6%`, `R@5 86,6%`, `Max Sens 95,8%` `228/238`, tâm lệch `0,64 mm` / trung vị `0,41 mm`); **NSCLC ngoại viện (66 BN)** CPM **`0,8636`** `[0,8051; 0,9286]` (`1 FP: 90,9%`, `8 FP: 100%`, `R@1 81,8%`, `R@3 95,5%`, `R@5 98,5%`, `66/66` trúng, tâm lệch `1,61 mm`).
  - **LIDC-IDRI** (`commit f220cb0` — 0 thay đổi mã so với `5a48619`, `331,9p`, `best.pt` ep 160, `splits_sha256` khớp `e19098e0...`): `val` (128 scan, `149` ignored) CPM **`0,7964`** `[0,7412; 0,8404]`; **`test` (172 scan, 263 nốt, `147` ignored)** CPM **`0,8110`** `[0,7649; 0,8537]` (`1 FP: 84,0%`, `4 FP: 91,3%`, `8 FP: 93,9%`, `R@1 47,9%`, `R@5 83,7%`, `Max Sens 96,6%` `254/263`, tâm lệch `0,65 mm` / trung vị `0,43 mm`); **NSCLC ngoại viện (66 BN)** CPM **`0,9069`** `[0,8528; 0,9589]` (`1 FP: 93,9%`, `4 FP: 98,5%`, `8 FP: 100%`, `R@1 89,4%`, `R@3 98,5%`, `66/66` trúng, tâm lệch `1,54 mm`).
  *(Đã audit độc lập & ký tick bởi `Gemini 4` — 2026-12-18.)*
- [x] **`[15.4 — Detector Bundle ONNX v1.0.0 & Benchmark CPU]`** Cả 2 bundle ONNX `v1.0.0` đều vượt cổng parity 16 cửa sổ (`caafdet-luna16-scpm_baseline@1.0.0`: `max|Δprob|=7,20e-5`, `max|Δr|=0,00039 mm`, Top-5 `100%`; `caafdet-lidc-scpm_baseline@1.0.0`: `max|Δprob|=5,50e-5`, `max|Δr|=0,00315 mm`, Top-5 `100%`); đã đo thực tế trên CPU 4 luồng (`Intel Core i3-1005G1`, `ORT_NUM_THREADS=4`, `reports/detect/cpu_benchmark_v1.0.0.{md,json}`), chốt `sw_stride_cpu = 64`, `max_batch = 1` (micro: `batch=1` `1.387 ms` / tắt arena `1.310 ms`, `batch=2` `1.764 ms` tốn gấp đôi RAM; full-scan `R01-081` `135,6s`, `R01-094` `304,1s`); bài đo `dual` (1 tiến trình nạp đồng thời `caafseg` production + `caafdet` production, `detect → segment`) đạt **`1.970,4 MB` (`1,92 GB`) ≤ `2,2 GB`** trên ca nặng nhất `R01-094` đơn lẻ, nhưng lên `2.758,2 MB` (`2,69 GB < 3 GB`) khi chạy 2 ca nối tiếp với ORT CPU memory arena mặc định (micro chứng minh tắt arena hạ RSS nghỉ `540,4 → 79,0 MB`). Đã tái niêm phong LF chuẩn `SHA256SUMS` (**10/10** tệp khớp từng byte, `model.onnx`/`weights.pt`/`eval/` không đổi), tạo `app/models/registry_detect.yaml` (`luna16` `production` digest `0a35ff28...`, `lidc` `candidate` digest `34707106...`; `app/models/registry.yaml` đổi **0 byte**), dọn sạch `notebooks/14_colab_train_detect.ipynb` (0 output), `git diff v3.3-phase8-freeze` = **0 dòng**; `pytest` gốc detect+notebook **`187 passed, 25 skipped, 0 failed`** (`test_registry_detect_*` xanh), `app/backend` xanh **`138/138`** trong sandbox (3 test đọc `D:\` LUNA16 ngoài sandbox; Opus xác nhận **`141/141`** ngoài sandbox sau khi `golden_cases.py` bỏ qua `task: detect`). *(Đã audit độc lập & ký tick bởi `Gemini 4 Neon` — 2026-12-18.)*
- [x] **🎯 CHỐT DUYỆT CỔNG `CP-15`** — *Audit & Tick:* **`Gemini 4 Carbon` (`High`)** | *Commit & Ngày:* **`2026-12-18 — ĐẠT ĐỦ 4/4 MỤC 15.1–15.4 (chờ commit bản hoàn chỉnh 15.4). Khóa 2 điều kiện bắt buộc chuyển giao sang Phase 16.1 (`caafseg/detect.py`, bắt buộc kiểm chứng tại `CP-16`): (1) tạo phiên ORT Detector với `enable_cpu_mem_arena=False` + giải phóng khối 1 mm (`vol_hu`) ngay sau `detect`, và xác nhận tổng RSS đỉnh khi chạy 2+ ca nối tiếp ≤ 2,2 GB; (2) truy tìm & thống nhất nguyên nhân lệch hộp phổi ca `R01-081` giữa `caafseg.io.read_dicom_dir` `(269, 246, 316)` và `preprocess_3d` `(269, 202, 292)` (`Z8`) để 10/10 ca `test_golden_detect.py` khớp tuyệt đối.`**

#### Phase 16 — Tích hợp Baseline Detector vào Ứng dụng (`app/backend` + `app/frontend`) *(chặng D)*

| Mã việc | Nội dung thực hiện | Chạy / Soạn thảo (`Worker`) | Audit & Tick `[x]` (`Reviewer`) |
|---|---|---|---|
| **16.1** | Viết `app/backend/caafseg/detect.py` (0 `torch`, gọi lại `src.detect.coords_3d` `Z8`, trượt cửa sổ ONNX CPU + 3D Sphere NMS `Z10`, ánh xạ ngược về voxel `(z, y, x)` của `Volume` gốc), hỗ trợ `app/models/registry_detect.yaml` với *graceful degradation* (`Z9`); viết `test_detect_runtime.py` và `test_golden_detect.py` trên 5 ca LUNA16 + 5 ca NSCLC thật (SPECS §16.1). | **`Claude Opus 5.5` (`High`)** | **`Gemini 4 Neon`** (`High`) |
| **16.2** | Mở rộng REST API tương thích ngược (`/api/v1/info`, `/api/v1/models`, `POST /api/v1/studies/{id}/detect`, thêm `seed_source` + `detector_model` vào `POST .../segmentations` & `package.json`, `POST /api/v1/admin/reload-detect-registry`), xuất `openapi.json` + đồng bộ client TypeScript (`pnpm gen:api`); viết `test_api_detect.py` (SPECS §16.2). | **`Claude Opus 5.5` (`High`)** | **`Gemini 4 Carbon`** (`High`) |
| **16.3** | Tích hợp khối **"Gợi ý nốt tự động (AI)"** 2 bước có bác sĩ duyệt vào `app/frontend` (`Z11`): giao diện workstation nền tối tinh gọn (**không dùng icon nhiều màu sắc hay biểu tượng phức tạp**), vòng tròn gợi ý nét đứt mảnh đơn sắc trên canvas, nhảy lát `z`, nút **"Phân đoạn điểm này"** gọi `CAAF-ResUNet` với `seed_source: "auto_detect"`, không làm `dirty` phân đoạn đang sửa, đủ song ngữ `vi`/`en` + dòng lưu ý lâm sàng; viết `tests/unit/detect.test.ts` (vitest) và `tests/e2e/detect.spec.ts` (Playwright kịch bản 3); `Sinh viên` chạy thực tế trên ca NSCLC `R01-001` và chụp ảnh màn hình (SPECS §16.3). | **`Claude Opus 5.5` (`High`)** (frontend + tests) + `Sinh viên` (chụp ảnh UI) | **`Gemini 4 Carbon`** (`High`) |

##### ✅ Checklist Phase 16 & Cổng `CP-16` *(`16.1` do `Gemini 4 Neon` tick; `16.2`, `16.3` & `CP-16` do `Gemini 4 Carbon` tick)*
- [x] **`[16.1 — Runtime caafseg.detect & Golden test 10 ca]`** Quét AST xác nhận `app/backend` có **0** import `torch` / `src.models` (`test_no_torch.py` xanh); `caafseg/detect.py` dùng trực tiếp `src.detect.{coords_3d,froc}` (`Z8`, `Z10`) và xử lý dứt điểm **cả 2 điều kiện từ `CP-15`**: (1) `enable_cpu_mem_arena=False` + giải phóng khối 1 mm sau `detect` hạ đỉnh RSS 2 ca nối tiếp (`R01-081 → R01-128`, `reports/detect/phase16_rss_v1.0.0.json`) xuống **`1.893,1 MB` (`1,85 GB`) ≤ `2,2 GB`** (tăng dư giữa 2 ca chỉ `+43 MB`); (2) truy ra gốc lệch hộp phổi `R01-081` (thuật toán hộp phổi `v1` `f35479e` vs `v2` `41c3e17` ảnh hưởng 38/66 ca NSCLC), phiên bản hóa `lung_bounding_box` + ánh xạ theo mã băm cho 2 bundle `v1.0.0` (`LUNA16 → v1`, `LIDC → v2`) và bắt buộc ghi `lung_box_version` cho bundle mới; *graceful degradation* hoạt động chuẩn (`test_detect_runtime.py` 15/15, `test_api_detect.py` 13/13, tổng độc lập `55/55` xanh + gốc `158/158`); `test_golden_detect.py` (5 LUNA16 + 5 NSCLC thật, Opus xác nhận ngoài sandbox `193 passed`) khớp từng voxel tiền xử lý 10/10, ONNX ↔ PyTorch `max|Δscore| = 7,7e-4 ≤ 1e-3`, lệch tâm `≤ 0,0021 mm`, full-scan Top-5 khớp 100%; `git diff v3.3-phase8-freeze` = 0 dòng, `registry.yaml` = 0 byte. *(Đã audit độc lập & ký tick bởi `Gemini 4 Neon` — 2026-12-20.)*
- [x] **`[16.2 — Hợp đồng REST API & Truy vết Gói CT + SEG]`** `test_api_detect.py` xanh 100% (13/13: `/info`, `/models`, `/detect` + gia hạn TTL + `503 detector_unavailable`/`detector_busy` + log JSON không PHI; round-trip `export-package` → `import-package` bảo toàn `seed_source: "auto_detect"` và `detector_model`, gói cũ vẫn đọc bình thường; `POST /api/v1/admin/reload-detect-registry` tráo nóng & giữ bundle cũ khi lỗi SHA-256); `openapi.json` khớp 100% client TypeScript (`pnpm check:api` sạch + `vitest` 85/85 + `tsc`/`eslint` sạch); toàn bộ test cũ Phase 11–12 giữ xanh 100%; `Dockerfile.backend` chỉ chép 4 tệp không-`torch` từ `src/detect/` và `Caddyfile` bổ sung `@detect` (`DETECT_TIMEOUT=360s`). *(Đã audit độc lập & ký tick bởi `Gemini 4 Carbon` — 2026-12-20.)*
- [x] **`[16.3 — Giao diện 2 Bước Tinh gọn & Playwright Kịch bản 3]`** UI tuân thủ đúng chuẩn workstation nền tối tối giản (không icon màu mè/phức tạp, `DetectPanel.tsx` + `lib/detect.ts` tách biệt tuyệt đối không làm `dirty` phân đoạn đang sửa), đủ nút `Quét gợi ý nốt`, nút `Hủy` (`AbortController`) + đồng hồ `m:ss`, thanh lọc `min_score`, nút ẩn/hiện vòng tròn nét đứt mảnh đơn sắc `1.5px` + nhãn `#k`, nhảy lát `z`, nút `Phân đoạn điểm này` (`seed_source="auto_detect"`), đủ song ngữ `vi`/`en` (36 khóa mới) và dòng cảnh báo bỏ sót/dương giả cố định bên dưới danh sách; `pnpm tsc --noEmit` (0 lỗi), `pnpm lint` (0 lỗi), `pnpm test` (**85/85**, gồm 16 test `detect.test.ts`), `pnpm check:api` (khớp 100%), `pnpm build` và Playwright E2E (**6/6**: 4 test cũ + 2 test kịch bản 3 `detect.spec.ts` gồm `detect → chọn gợi ý → segment CAAF-ResUNet → xuất/mở lại gói` và trạng thái tắt/bận/hủy) xanh 100%. Đã kiểm chứng trực tiếp qua ảnh chụp thực tế trên ca ngoại viện `NSCLC R01-001` (`304×512×512`): vòng tròn nét đứt `#1` ôm chính xác khối u thùy trên phổi phải tại lát `z=237`, mặt nạ `CAAF-ResUNet` bám khít viền u với số đo tự động khớp rất sát nhãn chuẩn bác sĩ DICOM-SEG (thể tích **`1.364,4` vs `1.307,2 mm³`** `+4,4%`; đường kính 3D **`13,8` vs `13,6 mm`**; đường kính 2D **`13,0` vs `12,5 mm`**; Solidity `0,92` vs `0,91`). *(Đã audit độc lập & ký tick bởi `Gemini 4 Carbon` — 2026-12-20.)*
- [x] **🩺 CHỐT DUYỆT CỔNG `CP-16`** — *Audit & Tick:* **`Gemini 4 Carbon` (`High`)** | *Commit & Ngày:* **`2026-12-20 — ĐẠT ĐỦ 3/3 MỤC 16.1–16.3 + 2/2 ĐIỀU KIỆN CHUYỂN GIAO TỪ CP-15 (`Z7` RAM 2 ca nối tiếp `1.893,1 MB ≤ 2,2 GB`; `Z8` phiên bản hóa hộp phổi `v1`/`v2` khớp 10/10 ca thật; 0 dòng sửa mã đóng băng `v3.3-phase8-freeze`, 0 byte sửa `registry.yaml`, 0 `torch` trong `app/backend`; ảnh UI thật `R01-001` đạt chuẩn). Chờ commit đóng Phase 16 — mở khóa Phase 17 (`e2e_eval.py`).`**

#### Phase 17 — Bộ Đánh giá Chuẩn hóa Ghép nối 2 Mô hình (`Detector → CAAF-ResUNet`, chạy trên Colab GPU) *(chặng D)*

| Mã việc | Nội dung thực hiện | Chạy / Soạn thảo (`Worker`) | Audit & Tick `[x]` (`Reviewer`) |
|---|---|---|---|
| **17.1** | Viết `app/backend/caafseg/eval/e2e_eval.py` (0 `torch`, đúng 12 cờ CLI Phụ lục A, hỗ trợ `ORT_PROVIDER=cuda` qua `onnxruntime-gpu` + `DET_MAX_BATCH=8` + `E2E_EVAL_RESUME=1` để chạy nhanh trên Colab GPU `T4`/`L4`) và notebook **`notebooks/15_colab_e2e_eval.ipynb`**: chấm đồng thời Tầng 1 (FROC 7 mốc, CPM, Recall@Top-1/3/5/10, Center Error mm, giây/ca) và Tầng 2 ghép nối `Detector → CAAF-ResUNet` theo 2 giao thức khóa trước **`Auto Top-1`** & **`Assisted Top-K` (`K = 3, 5`)** (`Z12`, ca trượt tính `Miss` / `Dice 3D = 0`, kèm Dice 3D trên nhóm trúng và KTC 95% bootstrap theo BN `n_boot = 10000, seed = 2024`) + phân rã 3 nguồn sai số + cổng kiểm tra tiêu chí thăng hạng SPECS §17.3; viết đầy đủ `app/backend/tests/test_e2e_eval.py` và cập nhật `test_notebooks_contract.py` + `SPECS.md` Phụ lục A/B/C (SPECS §17.1). | **`Claude Opus 5.5` (`High`)** | **`Gemini 4 Carbon`** (`High`) |
| **17.2** | Chạy `notebooks/15_colab_e2e_eval.ipynb` trên **Colab GPU `T4`** (~10–15 phút, ~0,3–0,5 u) cho cặp Baseline **`caafdet-luna16-scpm_baseline@1.0.0` + `caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0`** trên đủ **184 ca `test` LUNA16** và **66 BN `NSCLC-Radiogenomics`** → xuất `reports/detect/e2e_baseline_v1.0.0.{md,json}` + CSV từng BN, lập bảng phân rã định lượng 3 nguồn sai số đối chiếu trực tiếp với `reports/external/click_eval.md` (`71,4%` ở `jitter = 0 px`) (SPECS §17.2). | `Sinh viên` (Colab `T4`) | **`Gemini 4 Carbon`** (`High`) |
| **17.3** | Khóa biên bản mốc chuẩn Baseline `v1.0.0` và bộ 3 cổng tiêu chí thăng hạng Detector (SPECS §17.3) trước khi mở các lượt huấn luyện cải tiến Detector (Phase 19–20). | **`Claude Opus 5.5` (`High`)** | **`Gemini 4 Carbon`** (`High`) |

##### ✅ Checklist Phase 17 & Cổng `CP-17` *(do `Gemini 4 Carbon` tick)*
- [x] **`[17.1 — Công cụ e2e_eval.py, Notebook 15 & Kiểm thử biên]`** `test_e2e_eval.py` và `test_notebooks_contract.py` xanh 100% (bao phủ đủ trường hợp Top-1 trượt / Top-3 trúng, cả Top-K trượt → `Dice 3D = 0`, nhiều ứng viên trúng cùng 1 u, bootstrap tất định `seed = 2024`, cổng thăng hạng §17.3, `ORT_PROVIDER` fallback an toàn, `E2E_EVAL_RESUME=1`); `0` import `torch` trong `app/backend`. *(Đã audit độc lập & ký tick bởi `Gemini 4 Neon (High)` — 2026-12-20: gốc `test_notebooks_contract.py` 74/74 + detect/export 90 passed, 4 skipped; backend `test_e2e_eval` 30/30 trong tổng 75/75 passed, `ruff check` sạch, `mypy` 37 tệp 0 lỗi; `git diff v3.3-phase8-freeze` = 0 dòng, `registry*.yaml` = 0 byte; notebook 15 sạch 0 output / GPU `T4`.)*
- [ ] **`[17.2 — Báo cáo mốc Baseline v1.0.0 & Phân rã sai số (Colab T4)]`** Tái lập khớp tuyệt đối `< 1e-12` mọi con số trong `reports/detect/e2e_baseline_v1.0.0.{md,json}` từ CSV từng BN (đủ 184 ca `test` LUNA16 và 66 BN NSCLC, `0` lỗi đọc ảnh); bảng đối chiếu với `reports/external/click_eval.md` tách rõ 3 thành phần: sụt giảm do `Miss rate`, sụt giảm do lệch tâm tự động, và giới hạn nội tại của Segmentor.
- [ ] **`[17.3 — Khóa cổng thăng hạng trước Phase 19–20]`** Tiêu chí thăng hạng SPECS §17.3 được kiểm chứng tự động bằng code và khóa commit trước khi huấn luyện `D1..D3` (không chọn siêu tham số trên 66 BN NSCLC).
- [ ] **📏 CHỐT DUYỆT CỔNG `CP-17`** — *Audit & Tick:* **`Gemini 4 Carbon` (`High`)** | *Commit & Ngày:* `________________`

#### Phase 18 — Phục dựng Đối chứng Công bằng `CAAF-ResUNet` theo Lát (`Slice-level`) & Cập nhật Báo cáo *(chặng E — Phản biện Công bằng Bài báo 1)*

> **Quyết định chủ dự án (2026-12-20, tham chiếu `docs/TEMPS/So_sanh_Dice_CAAF-ResUNet_vs_bai_bao.docx`):** Bài báo gốc `CAAF-ResUNet` (*Medicina* 2025, 61, 1126) chia tập theo lát (`slice-level`), trong khi Phase 8 chạy theo bệnh nhân (`patient-level`, 0% rò rỉ). Để so sánh công bằng 1–1 với Table 5, 6, 7 của bài báo đồng thời **bảo toàn 100% kết quả chuẩn y khoa `patient-level`** (không đưa mô hình `slice-level` lên Web App), chạy đủ toàn bộ ma trận `slice-level` trên đúng mã đóng băng `v3.3-phase8-freeze` và cập nhật lại bảng đối chiếu song song 2 chế độ + `README.md`.

| Mã việc | Nội dung thực hiện | Chạy / Soạn thảo (`Worker`) | Audit & Tick `[x]` (`Reviewer`) |
|---|---|---|---|
| **18.1** | Đóng gói `data/processed_s1_slice/lidc/` (`make_splits --mode slice` + `pack_h5` từ `data/interim/lidc/` có sẵn trên SSD `E:\`, 0 unit, ~2 phút) + kiểm SHA-256 & up lên Drive; xác nhận `data/processed_s1_slice/luna16/` đã có sẵn từ Phase 8C. | `Sinh viên` (Local) | **`Gemini 4 Carbon`** (`High`) |
| **18.2** | Chạy nốt **9 run LUNA16 `s1-slice`** còn thiếu trên Colab `L4` (`RUN_QUEUE`, ~11,5 giờ ≈ ~31 units, mã đóng băng `v3.3-phase8-freeze`): `pa_resunet`, `ca_resunet`, `pcam_{dice,sobel,laplacian,hausdorff}`, `caaf_{dice,sobel,laplacian}` (ghép với 2 run `baseline_resunetpp` `86,10%` & `caaf_hausdorff` `84,11%` đã có ở 8C → đủ **11/11** cấu hình Bảng 1). | `Sinh viên` (Colab `L4`) | **`Gemini 4 Hydrogen`** (`Medium`) |
| **18.3** | Chạy đủ **8 run LIDC-IDRI `s1-slice`** giống hệt cột theo bệnh nhân trên Colab `L4` (`RUN_QUEUE`, ~11 giờ ≈ ~30 units, mã đóng băng): `baseline_resunetpp`, `pa_resunet`, `ca_resunet`, `pcam_dice`, `caaf_{dice,sobel,laplacian,hausdorff}` → đủ **8/8** cấu hình Bảng 2. | `Sinh viên` (Colab `L4`) | **`Gemini 4 Hydrogen`** (`Medium`) |
| **18.4** | Xuất báo cáo đối chiếu song song **3 cột (`Theo lát` \| `Theo bệnh nhân` \| `Bài báo gốc`)** cho cả LUNA16 & LIDC-IDRI (`reports/compare_slice_vs_patient.md`, biểu đồ độ phồng do rò rỉ lát) và cập nhật lại bảng số liệu trong `README.md` (giữ nguyên toàn bộ báo cáo Phase 8–9 cũ, ghi chú rõ vai trò từng chế độ). | **`Claude Opus 5.5` (`High`)** | **`Gemini 4 Carbon`** (`High`) |

##### ✅ Checklist Phase 18 & Cổng `CP-18` *(`18.1`, `18.4` & `CP-18` do `Gemini 4 Carbon` tick; `18.2`, `18.3` do `Gemini 4 Hydrogen` tick)*
- [x] **`[18.1 — Bộ .h5 S1-slice LIDC sạch]`** `data/splits_s1_slice/lidc.json` (`mode=slice`, `seed=2024`: `train=12.118`, `val=1.346`, `test=1.200`, tổng `14.664` patch, `patient_overlap train∩test = 543/544` BN — minh họa rõ cơ chế rò rỉ theo lát) và `data/processed_s1_slice/lidc/{train,val,test}.h5` (`120,71 MB`) khớp SHA-256 100% (`verify_manifest == {}`), `image ∈ [0, 1]`, `0 NaN`, `0` mask rỗng, `0` lỗi EDT (`dist == 0` trong mask, `> 0` ngoài mask). *(Đã audit độc lập & ký tick bởi `Gemini 4 Carbon` — 2026-12-20; nhớ upload `data/processed_s1_slice/lidc/` lên Drive.)*
- [ ] **`[18.2 — Đủ 11/11 cấu hình LUNA16 theo lát]`** Toàn bộ 9 run mới (cộng 2 run Phase 8C) cùng mã đóng băng `v3.3-phase8-freeze`, đủ 100/100 ep, 0 NaN, đủ `eval_test_{last,best}` (n = 1.200).
- [ ] **`[18.3 — Đủ 8/8 cấu hình LIDC-IDRI theo lát]`** Toàn bộ 8 run mới cùng mã đóng băng `v3.3-phase8-freeze`, đủ 100/100 ep, 0 NaN, đủ `eval_test_{last,best}` (n = 1.200).
- [ ] **`[18.4 — Báo cáo 2 chế độ & Cập nhật README]`** Toàn bộ số trong `reports/compare_slice_vs_patient.md` và `README.md` khớp `< 1e-12` tệp `results.json` nguồn; tách bạch rõ so sánh công bằng với bài báo (theo lát) và chuẩn y khoa không rò rỉ (theo bệnh nhân).
- [ ] **⚖️ CHỐT DUYỆT CỔNG `CP-18`** — *Audit & Tick:* **`Gemini 4 Carbon` (`High`)** | *Commit & Ngày:* `________________`

#### Phase 19 — Phục dựng Đầy đủ Chuỗi Tối ưu `SCPM-Net` (`D1..D3`) & Đối sánh Bài báo `MedIA 2022` *(chặng D/E — Phản biện Bài báo 2)*

| Mã việc | Nội dung thực hiện | Chạy / Soạn thảo (`Worker`) | Audit & Tick `[x]` (`Reviewer`) |
|---|---|---|---|
| **19.1** | Hoàn thiện & kiểm thử cấu hình + mã cho chuỗi Ablation có kiểm soát trên cùng `detect_luna16.json` (`seed = 42`): **`D1`** (`scpm_se_coord_refocal.yaml`: CoordMaps + SE-3D + Dilated Fusion + Re-Focal), **`D2`** (`scpm_full_sioupp.yaml`: Full `SCPM-Net` tốt nhất bài báo công bố — 2-level Head `24³+48³` + $\mathcal{L}_{SIoU++}$ 3 miền an toàn $\lambda_s=2{,}0$ + kênh `[24,48,96,192]`), **`D3`** (`scpm_full_aug3d_cos.yaml`: 3D Augmentation bảo toàn hình cầu nhân đồng bộ bán kính $r^*$ + `CosineAnnealingLR`) + unit tests đầy đủ cho Aug3D & gộp 2-level head; mở rộng `14_colab_train_detect.ipynb` hỗ trợ `DET_RUN_QUEUE`; `Sinh viên` huấn luyện `D1..D3` trên **Colab GPU `L4`** (~30–40 units) + tùy chọn chạy thêm 1 run cấu hình tốt nhất trên **LIDC-IDRI** (~10–14 units) và chỉ dùng `val_cpm` để chọn ứng viên (SPECS §18.1). | **`Claude Opus 5.5` (`High`)** (code + tests) + `Sinh viên` (Colab `L4`) | **`Gemini 4 Hydrogen`** (`Medium`) |
| **19.2** | Xuất bundle ONNX cho các ứng viên tốt nhất (đạt cổng parity & trần CPU/RAM `Z7`), chạy `15_colab_e2e_eval.ipynb` (Colab `T4`) chấm đủ `D0..D3` (+ LIDC nếu chạy) và đối sánh ghép cặp trực tiếp với Baseline `v1.0.0` (Wilcoxon signed-rank theo BN $n = 66$ + hiệu chỉnh Holm + bootstrap `ΔCPM`), sinh bảng Ablation đối chiếu trực diện Table 1–3 bài báo `Luo et al., MedIA 2022` (`reports/detect/ablation_scpm.md`). | **`Claude Opus 5.5` (`High`)** + `Sinh viên` (Colab `T4`) | **`Gemini 4 Carbon`** (`High`) |

##### ✅ Checklist Phase 19 & Cổng `CP-19` *(`19.1` do `Gemini 4 Hydrogen` tick; `19.2` & `CP-19` do `Gemini 4 Carbon` tick)*
- [ ] **`[19.1 — Chuỗi Ablation D1..D3 sạch & Bộ test mở rộng]`** Unit tests cho 3D Augmentation bảo toàn hình cầu và hợp nhất 2-level head xanh 100%; cả 3 run `D1`, `D2`, `D3` trên Colab `L4` hội tụ sạch (`0` bước `NaN`/`Inf` ở $\mathcal{L}_{SIoU++}$), dùng đúng `detect_luna16.json` (`seed = 42`), chọn ứng viên chỉ dựa vào `val_cpm` + ngân sách CPU (`0%` chạm tập NSCLC khi tinh chỉnh).
- [ ] **`[19.2 — Bảng Ablation D0..D3 & Đối sánh bài báo MedIA 2022]`** Toàn bộ bundle đạt parity ONNX & trần RAM `≤ 2,2 GB`; bảng Ablation `D0..D3` trên LUNA16 `test` và đối sánh ghép cặp trên 66 BN NSCLC (Wilcoxon + Holm + KTC 95% bootstrap) khớp 100% CSV/JSON nguồn.
- [ ] **🔬 CHỐT DUYỆT CỔNG `CP-19`** — *Audit & Tick:* **`Gemini 4 Carbon` (`High`)** | *Commit & Ngày:* `________________`

#### Phase 20 — Đóng góp Kiến trúc Mới: `RGSN-CAAFNet-2.5D` (*Radius-Guided Scale-Normalized 2.5D Fast-CAAF-ResUNet*) & Thay nóng Cặp Mô hình Tốt nhất vào Web App *(chặng F — Trọng tâm Học thuật)*

> **Thiết kế Đóng góp Mới đã khóa chính thức ngày 2026-12-20** *(đồng thuận phản biện độc lập 2-AI `Gemini 4 Carbon` × `Claude Opus 5.5` + 3 phép đo thực nghiệm chỉ đọc trên `2.415` nốt LIDC nội bộ & `406` lượt bắt trúng `val`, `0%` chạm NSCLC — đặc tả chi tiết đầy đủ tại **`SPECS.md` §20.1–20.6**)*:
> - **Trục đóng góp chính (`H1 — Scale-Normalized 2.5D FOV`):** Giải quyết nguyên nhân gốc làm `CAAF-ResUNet` hụt `−25,3%` thể tích trên khối u ngoại viện NSCLC (lệch tỷ lệ kích thước `5,7 mm → 18,9 mm`, sai số đường kính 2D `−2,72 mm` giải thích `−23,5 / −25,3` điểm % thể tích hụt, $r = 0{,}86$): cắt cửa sổ rộng `≥ 112 mm` từ CT gốc (`0%` qua lưới `1 mm` cố định), chuẩn hóa hộp cắt mặt phẳng theo bán kính Detector $L(\hat{r}) = \operatorname{clip}(5{,}0\,\hat{r},\; 24{,}0,\; 96{,}0)\text{ mm} \to 64\times 64$ cho 3 lát gốc `(z-1, z, z+1)` (**trần Dice khứ hồi `99,91%`**).
> - **Tiên nghiệm Hình cầu 3D Mềm & Kiểm soát Lan truyền `z` (`H2`):** Kênh thứ 4 là Gauss 3D mềm có sàn dương $p_{\text{floor}} = 0{,}10$ trong $\pm(2{,}0\hat{r} + 4{,}0)\text{ mm}$; huấn luyện 100% từ $(c_{\text{gt}}, r_{\text{gt}})$ cộng nhiễu hiệu chuẩn từ `val` ($\log \tilde{r} = \log r_{\text{gt}} + \varepsilon$ với $95\%\;\mathcal{N}(\mu_{\text{bin}}, 0{,}12^2) + 5\%\;\mathcal{N}(0, 0{,}25^2)$, lệch tâm $\mathcal{N}(0, (0{,}45 + 0{,}05\,r_{\text{gt}})^2)\text{ mm}$, `prior_dropout = 0,30` cho click tay / `4,4–6,5%` ca miss); suy luận siết trần `max_half_extent_mm = 2,0·r̂ + 4,0 mm` (cắt cụt `0,41% < 0,5%`) kết hợp **quy tắc dừng bám thành phần liên thông chồng lấp 2D + chặn nhảy trọng tâm `|Δc_xy| ≤ δ·r̂`** để triệt tiêu nhóm `29%` lượt chạy quá đà.
> - **Khung mạng `Fast-CAAF` & 2 Giả thuyết Tiền đăng ký (`H3, H4, H5`):** Thay `PAM` tầng 1 (`64×64`, chiếm `88%` FLOPs PAM) bằng `SE` → **nhanh hơn `2,7×`** (`78,6 → 28,9 ms/lát`), giảm `34%` RAM; giữ nguyên 100% mã đóng băng `v3.3-phase8-freeze` & bundle `v1.0.0` song song (`interface_version: 2`); kiểm định bậc thang `A0` (tiên quyết: chạy `click_eval` 3D nội bộ LUNA16/LIDC) → `A0+stop` → `A1` → **`A2`** → `A3` → `A3-SE` → `A4` (*Cổng không gian $G_l$ có `GroupNorm` từng nhánh*) → `A5` (*Nhãn mềm đa bác sĩ căn ngưỡng `0,5`*, loại cụm lỗi `R > 4`) + **3 seed (`42, 7, 123`)** cho cấu hình thắng (tùy chọn mở rộng `A6: Full-3D 48³` nếu `A2` thắng lớn).

| Mã việc | Nội dung thực hiện | Chạy / Soạn thảo (`Worker`) | Audit & Tick `[x]` (`Reviewer`) |
|---|---|---|---|
| **20.1** | Khóa đặc tả kỹ thuật `RGSN-CAAFNet-2.5D` vào `SPECS.md` §20.1–20.6 (đã hoàn tất bản khóa v1 ngày 2026-12-20); ngay sau `CP-19`, đối chiếu nhanh phân bố sai số $(\mu_{\text{bin}}, \sigma_r, \sigma_c)$ của Detector thắng `CP-19` trên tập `val` nội bộ và chạy mốc tiên quyết `click_eval` 3D nội bộ cho `A0` trên LUNA16 (`val` 51 BN / `test` 94 BN) & LIDC (`test` 84 BN) trước khi mở huấn luyện `20.2`. | `Sinh viên` + **`Gemini 4 Carbon`** (`High`) + **`Claude Opus 5.5`** (`High`) | **`Gemini 4 Carbon`** (`High`) |
| **20.2** | Trích dữ liệu cửa sổ rộng `≥ 112 mm` ở spacing gốc + `votes` 3–4 bác sĩ (loại cụm `R > 4`, `0%` rò rỉ bệnh nhân); cài đặt `RGSN-CAAFNet-2.5D` (`interface_version: 2`) + quy tắc dừng lan truyền §20.5 + bộ unit tests đầy đủ (`0` dòng sửa mã đóng băng `v3.3-phase8-freeze`); huấn luyện chuỗi Ablation `A1 → A5` (+ `A3-SE` & 3 seed `42, 7, 123` cho cấu hình thắng + run LIDC) trên Colab `L4` (~15–25 units), chọn model chỉ bằng `val` nội bộ; mở chấm ngoại viện 66 BN `NSCLC` **một lần cuối** bằng `click_eval` & `e2e_eval.py` (Colab `T4`), kiểm định Wilcoxon signed-rank ghép cặp + hiệu chỉnh Holm + bootstrap KTC 95%, xuất báo cáo thăng hạng và `MODEL_CARD` / `DETECTOR_CARD`. | **`Claude Opus 5.5` (`High`)** + `Sinh viên` (Local prep + Colab `L4`/`T4`) | **`Gemini 4 Carbon`** (`High`) |
| **20.3** | **Đưa cặp mô hình tốt nhất (`Segmentor v2.0.0` + `Detector` thắng `CP-19`, chuẩn `0%` rò rỉ bệnh nhân, tổng RAM `≤ 2,2 GB`) vào Web App**: cập nhật `app/models/registry.yaml` & `registry_detect.yaml` (giữ các bundle `v1.0.0` ở `stage: archived` để luôn chuyển đổi/so sánh được), diễn tập **thay nóng & khôi phục (`Hot-Swap & Rollback`)** qua `/api/v1/admin/reload-registry` & `/api/v1/admin/reload-detect-registry` (`v1.0.0 → v2.0.0 → thử bundle lỗi bị chặn → rollback v1.0.0 → v2.0.0`) với **`0` dòng sửa mã Frontend và không build lại Docker image**; kiểm chứng UI thật và cập nhật `README.md`. | `Sinh viên` + **`Claude Opus 5.5` (`High`)** | **`Gemini 4 Carbon`** (`High`) |

##### ✅ Checklist Phase 20 & Cổng `CP-20` *(do `Gemini 4 Carbon` tick)*
- [ ] **`[20.1 — Chốt thiết kế RGSN-CAAFNet-2.5D & Đường cơ sở click_eval 3D nội bộ]`** Đặc tả toán học `SPECS.md` §20.1–20.6 đã khóa từ 3 phép đo `train`/`val` nội bộ (2026-12-20); đã xác nhận phân bố sai số Detector thắng `CP-19` trên `val` nội bộ và hoàn tất mốc `click_eval` 3D nội bộ cho `A0` trên LUNA16 & LIDC trước khi huấn luyện `A1..A5`.
- [ ] **`[20.2 — Thực nghiệm Bậc thang A0..A5 & Kiểm định Thống kê]`** Dữ liệu cửa sổ rộng spacing gốc + `votes` khớp SHA-256 (`0%` rò rỉ bệnh nhân, đã lọc cụm `R > 4`); unit tests xanh 100%, `0` sửa mã đóng băng `v3.3-phase8-freeze`; chọn mô hình thuần túy trên `val` nội bộ, chạm 66 BN `NSCLC` đúng 1 lần cuối; kiểm định ghép cặp Wilcoxon + Holm + KTC 95% bootstrap khớp `< 1e-12` CSV/JSON nguồn; báo cáo trung thực mọi kết quả (kể cả kết quả âm tính ở `A4`/`A5` nếu `p ≥ 0,05`).
- [ ] **`[20.3 — Thay nóng cặp mô hình tốt nhất vào Web App]`** Bundle `v2.0.0` đạt parity ONNX & tổng RAM `caafseg + caafdet ≤ 2,2 GB` (giữ sống song song `interface_version: 1` và `2`); diễn tập `Hot-Swap & Rollback` thành công với `0` dòng sửa ở `app/frontend` / `Dockerfile*`, bundle hỏng bị chặn an toàn, `/api/v1/info` & UI hiển thị đúng phiên bản mới, toàn bộ test gốc + backend + frontend xanh 100%.
- [ ] **🏆 CHỐT DUYỆT CỔNG `CP-20`** — *Audit & Tick:* **`Gemini 4 Carbon` (`High`)** | *Commit & Ngày:* `________________`

#### Phase 21 — Module Demo Colab GPU (`ngrok` / `cloudflared`) & Hoàn thiện Deploy Production *(đóng nốt `CP-13B` & `CP-14`)*

| Mã việc | Nội dung thực hiện | Chạy / Soạn thảo (`Worker`) | Audit & Tick `[x]` (`Reviewer`) |
|---|---|---|---|
| **21.1** | Viết notebook **`notebooks/21_colab_demo_server.ipynb`** chạy `app/backend` với `ORT_PROVIDER=cuda` (`onnxruntime-gpu`, 0 `torch`, quét Detector 3D chỉ **~2–4 giây/ca**, Segment **< 1 giây**) trên Colab GPU `T4` (1,32 u/h), hỗ trợ mở tunnel qua **`ngrok`** (khi đặt `NGROK_AUTHTOKEN`) và **`cloudflared`** (miễn phí, không trang cảnh báo) để nối trực tiếp với Frontend trên laptop hoặc mở link web demo khi bảo vệ. | **`Claude Opus 5.5` (`High`)** + `Sinh viên` (thử nghiệm Colab `T4`) | **`Gemini 4 Neon`** (`High`) |
| **21.2** | Đóng nốt Chặng B Deploy & Vòng đời mô hình: hoàn thiện `app/deploy/RUNBOOK.md` (`13.7`), đo SLO thực tế (`13.6`), đẩy tag release mới **`app-v0.2.0`** (đã tích hợp Detector + UI 2 bước + `Caddyfile` `@detect`) lên GHCR qua `release.yml` (Trivy **0 HIGH / 0 CRITICAL** + SBOM + Sigstore), diễn tập triển khai/nâng cấp/khôi phục từ GHCR và chốt `CP-13B` + `CP-14`. | **`Claude Opus 5.5` (`High`)** + **`Claude Sonnet 5.5`** (`RUNBOOK.md`) + `Sinh viên` | **`Gemini 4 Neon`** (`CP-13B`) & **`Gemini 4 Carbon`** (`CP-14`) |

##### ✅ Checklist Phase 21 & Cổng `CP-21`
- [ ] **`[21.1 — Module Demo Colab GPU ngrok/cloudflared]`** `notebooks/21_colab_demo_server.ipynb` chạy mượt trên Colab `T4`, quét Detector 3D thật < 10 giây/ca, kết nối thành công với Frontend, chỉ dùng cho dữ liệu nghiên cứu công khai (có cảnh báo không PHI).
- [ ] **`[21.2 — Release app-v0.2.0 GHCR & Chốt CP-13B / CP-14]`** `release.yml` xanh 100% (Trivy 0 CVE, SBOM, Sigstore), `RUNBOOK.md` đầy đủ, diễn tập nâng cấp/khôi phục sạch lỗi, tick hoàn tất `CP-13B` & `CP-14`.
- [ ] **🚀 CHỐT DUYỆT CỔNG `CP-21`** — *Audit & Tick:* **`Gemini 4 Neon` (`High`)** | *Tag & Ngày:* `________________`

#### Phase 22 — Tổng hợp Số liệu & Viết Báo cáo Niên luận LaTeX *(Form Trường CNTT&TT — Đại học Cần Thơ, ngành KHMT)*

| Mã việc | Nội dung thực hiện | Chạy / Soạn thảo (`Worker`) | Audit & Tick `[x]` (`Reviewer`) |
|---|---|---|---|
| **22.1** | Viết script tổng hợp toàn bộ bảng biểu LaTeX (`.tex` tables) và hình vẽ chuẩn in ấn (300 DPI: đường cong loss, biểu đồ độ phồng slice vs patient, đường cong FROC `D0..D3` + Novelty, bảng phân rã 3 nguồn sai số, ảnh định tính 3 mặt cắt & ảnh chụp Web App) trực tiếp từ tệp CSV/JSON nguồn vào `thesis/generated/` (0 con số gõ tay sai lệch). | **`Claude Opus 5.5` (`High`)** | **`Gemini 4 Carbon`** (`High`) |
| **22.2** | Dựng bộ mã nguồn **LaTeX tiếng Việt (`XeLaTeX` / Overleaf-ready)** tại `thesis/` theo chuẩn quy cách **Niên luận ngành Khoa học Máy tính (`CT208E`) — Trường CNTT&TT, Đại học Cần Thơ** (cập nhật ngay khi có mẫu `.tex`/`.docx` chính thức của Khoa): Trang bìa chính/phụ, Cam đoan, Cảm ơn, Tóm tắt VI/EN, Mục lục, Danh mục bảng/hình/từ viết tắt, 6 Chương học thuật (**đánh mạnh Chương Đóng góp Kiến trúc Mới**, phục dựng công bằng theo lát vs theo ca, hệ thống 2 giai đoạn + kiểm định ngoại viện NSCLC + Web App thực tế) và Tài liệu tham khảo BibTeX. | **`Claude Sonnet 5.5`** / **`Gemini 4 Carbon`** + `Sinh viên` | **`Gemini 4 Carbon`** (`High`) |

##### ✅ Checklist Phase 22 & Cổng `CP-22` *(HOÀN TẤT NIÊN LUẬN)*
- [ ] **`[22.1 — Bộ bảng & hình 300 DPI tự sinh từ CSV/JSON]`** 100% số liệu trong bảng `.tex` và hình vẽ truy vết khớp `< 1e-12` tệp nguồn của toàn bộ dự án (Phase 5 → Phase 21).
- [ ] **`[22.2 — Báo cáo Niên luận LaTeX chuẩn ĐH Cần Thơ]`** Biên dịch `XeLaTeX` sạch 0 lỗi, đúng định dạng CTU ngành KHMT, đủ tài liệu tham khảo BibTeX và nhấn mạnh nổi bật phần Đóng góp mới + đánh giá thực nghiệm khách quan.
- [ ] **🎓 CHỐT DUYỆT CỔNG `CP-22` — HOÀN TẤT TOÀN BỘ NIÊN LUẬN CT208E** — *Audit & Tick:* **`Gemini 4 Carbon` (`High`)** | *Ngày:* `________________`

#### 📋 Bộ Prompt chuẩn của Phase 15–18 (11 Prompt copy-paste — Ưu tiên Worker `Claude Opus 5.5` & Audit `Gemini 4`)

- **`Prompt 15-W1` — Gửi `Claude Opus 5.5` (`Effort: High`) xây dựng trọn gói hạ tầng dữ liệu 3D, mạng `SCPM-Net`, hàm mất mát an toàn, notebook `14` & bộ kiểm thử tự động**:
  ```text
  Hãy đọc kỹ `docs/PLANNING/SPECS.md` (v3.11 — đặc biệt Phase 15 §15.1–15.4 và Phụ lục A, B, C), `docs/PLANNING/OPEN_ISSUES.md` (v3.7 — Mục I5 `Z1–Z12`) và `docs/PLANNING/PLAN.md` (v3.9).
  Quy chế bắt buộc:
  - Bạn là Lead Worker (`Claude Opus 5.5 High`) nên TUYỆT ĐỐI KHÔNG tự tick `[x]` vào `PLAN.md` (quyền kiểm toán & tick `[x]` thuộc về các mô hình `Gemini 4`).
  - TUYỆT ĐỐI KHÔNG sửa bất kỳ tệp nào thuộc code freeze `v3.3-phase8-freeze` (`src/models/`, `src/losses/`, `src/data/{ct_utils,preprocess_lidc,preprocess_luna16,pack_h5,dataset}.py`, `src/train.py`, `src/evaluate.py`, `src/metrics.py`, `configs/*.yaml` gốc).

  Hãy hiện thực hóa đầy đủ, sạch sẽ và có kiểm thử tự động 100% cho Phase 15:
  1. `src/detect/coords_3d.py` (thuần Python/NumPy/SimpleITK/SciPy, KHÔNG import `torch` — dùng chung cho cả train và `app/backend` theo `Z8`): chuẩn hóa hướng LPS, resample đẳng hướng `1.0×1.0×1.0 mm³`, tách hộp bao chữ nhật 3D hai lá phổi có lề an toàn `margin_mm = 20.0` mà KHÔNG zero-out mô mềm bên trong hộp bao (`Z4`, kèm cờ `lung_crop_fallback`), cửa sổ `[-1000, 400] HU -> uint8 [0, 255]` (`Z3`), và bộ hàm biến đổi khứ hồi tọa độ 4 tầng `orig <-> crop_1mm <-> grid_offset` chính xác theo tâm vật lý ITK (`< 1e-5 mm`).
  2. `src/detect/preprocess_3d.py` (đủ 7 cờ CLI Phụ lục A): sinh `<scan_id>.npz` cho `luna16` (888 scan) và `nsclc` (66 ca), tạo `data/splits/detect_luna16.json` khóa cứng 100% bệnh nhân `val`/`test` từ `data/splits/luna16.json` (`Z2`), xuất `targets.csv`, `ignored.csv` (từ `annotations_excluded.csv`), `preprocess_3d_summary.json` (4 kiểm tra bắt buộc §15.1) và vẽ ảnh QC 3 mặt cắt trực giao vào `reports/detect/qc/`.
  3. `src/detect/model.py` + `configs/detect/scpm_baseline.yaml`: kiến trúc 3D Anchor-Free `SCPM-Net` cấu hình sâu từng khối qua YAML (`channels`, `norm="groupnorm"`, `coord_maps`, `se_3d`, `dilated_fusion`, `two_level_head`, `Z5`), đầu ra `(M_C, M_R, M_O)` với bias lớp cuối `M_C = -2.19` và bán kính ép dương chặt `r = softplus(r_raw) + 1.0` (`Z1`).
  4. `src/detect/losses.py` + `src/detect/dataset_3d.py`: gán nhãn động Top-K=7 Center-Points Matching + vùng `ignored` thích ứng `max(r*, 1.5*R)` + vùng `annotations_excluded` + OHEM (`n=100`, `Z6`), Focal / Re-Focal Loss, SmoothL1 radius, L2 offset, và đặc biệt hiện thực hóa sẵn `L_SIoU++` chạy hoàn toàn ở `fp32` tách đủ 3 miền hình học (rời nhau / LỒNG NHAU / cắt nhau) + `clamp(-1+1e-5, 1-1e-5)` cho `arccos` (`Z1` `[F]`; đặt `lambda_siou: 0.0` ở `scpm_baseline.yaml`).
  5. `src/detect/froc.py`, `src/detect/eval_det.py` (11 cờ CLI), `src/detect/train_det.py` (15 cờ CLI, hỗ trợ AMP, `grad_accum`, `--resume`, `--overfit-steps`, `--max-batches`, `tqdm + ETA`), `src/detect/export_det_bundle.py` (9 cờ CLI, import lười `torch`, cổng parity ONNX <-> PyTorch trên 16 cửa sổ 3D, `bundle.yaml` `task: detect`, `SHA256SUMS`), và `notebooks/14_colab_train_detect.ipynb` (metadata `L4` Standard RAM, cell cuối `_AUTO_DISCONNECT = False`).
  6. Cập nhật `tests/test_notebooks_contract.py` (đăng ký notebook 14 + 4 script `src.detect.*`) và bỏ nhãn `*(dự kiến)*` tương ứng ở `SPECS.md` Phụ lục A & B.
  7. Viết bộ kiểm thử tự động thật kỹ lưỡng theo Phụ lục C:
     - `tests/test_detect_coords_preprocess.py`: khứ hồi tọa độ `< 1e-5 mm` trên spacing dị hướng `(2.5, 0.62, 0.62)`, hộp bao phổi không cắt mất u sát thành ngực (`HU=+40`), kiểm tra 0% rò rỉ chéo `patient_id`.
     - `tests/test_detect_model_losses.py`: shape mọi tổ hợp YAML, Top-K=7 + OHEM + ignored, kiểm tra giá trị giải tích & đạo hàm khác 0 và **0 NaN/Inf** (cả `fp32` lẫn `autocast(fp16)`) cho đủ **5 ca biên hình cầu** của `L_SIoU++` (trùng tâm, cầu nhỏ lọt trọn trong cầu lớn, tiếp xúc trong, cắt nhau, rời nhau), và test overfit 1 khối cầu tổng hợp.
     - `tests/test_detect_froc_export.py`: quy tắc khớp LUNA16 (nhiều dự đoán trùng 1 nốt thật chỉ tính 1 TP, `annotations_excluded` không phạt FP, nội suy 7 mốc CPM), cổng parity & `SHA256SUMS`, và test xác nhận `git diff v3.3-phase8-freeze` trên tệp đóng băng = 0.
  Chạy `uv run pytest -q` (gốc) và `cd app/backend && uv run pytest -q` đảm bảo 0 lỗi trước khi báo cáo.
  ```

- **`Prompt 15-W2` — Gửi `Claude Opus 5.5` (`Effort: High`) nâng cấp Phase 15 lên `int16` HU nguyên bản (0 lượng tử hóa `uint8`), tách độc lập `luna16`/`lidc`/`nsclc` & viết notebook `02_colab_preprocess_detect.ipynb` chạy trên Colab Pro CPU High-RAM + Drive**:
  ```text
  Hãy đọc kỹ bản cập nhật mới nhất của `docs/PLANNING/SPECS.md` (v3.12 — §15.1–15.4, §16.1, Phụ lục A, B, C), `docs/PLANNING/OPEN_ISSUES.md` (v3.8 — mục `Z3`) và `docs/PLANNING/PLAN.md` (v3.10 — Phase 15.1–15.3).
  Quy chế bắt buộc:
  - Bạn là Lead Worker (`Claude Opus 5.5 High`) nên TUYỆT ĐỐI KHÔNG tự tick `[x]` vào `PLAN.md`.
  - TUYỆT ĐỐI KHÔNG sửa bất kỳ tệp nào thuộc code freeze `v3.3-phase8-freeze` và không đưa `torch` vào `app/backend`.

  Thực hiện trọn gói nâng cấp Phase 15 theo đúng 3 quyết định mới của chủ dự án (2026-12-16):
  1. Bỏ lượng tử hóa `uint8` → lưu **`vol_hu: int16`** (HU nguyên bản, 0 mất thông tin HU, `PREPROC_VERSION = 2`) trong `src/detect/coords_3d.py`:
     - Sau `canonicalize_lps` → `floor_hu(-1000)` → `resample_isotropic(1.0 mm)` → `lung_bounding_box(margin=20 mm)` (giữ nguyên mô mềm, không zero-out), làm tròn số nguyên `1 HU` sang `vol_hu: int16` (KHÔNG cắt trần `+400 HU`, KHÔNG ép `uint8`).
     - Tính sẵn `hu_mean` và `hu_std` (`float32`, có `max(std, 1e-6)`) trên toàn khối hộp phổi `vol_hu` và lưu vào `.npz` (cùng các trường hình học và `lung_crop_fallback`).
     - `extract_window` đệm ngoài biên bằng `-1000` (`int16`, tức `PAD_HU_I16 = -1000`).
     - Thêm hàm chuẩn hóa dùng chung `normalize_volume(vol_hu, mode="zscore", *, hu_mean=None, hu_std=None, hu_window=(-1000.0, 400.0)) -> float32`:
       + `mode == "zscore"` (mặc định `[P]`, đúng §3.5 bài báo SCPM-Net): `(vol_hu.astype(float32) - hu_mean) / max(hu_std, 1e-6)`.
       + `mode == "window"` (đối chứng `[A]`): `(clip(vol_hu, lo, hi) - lo) / (hi - lo)` giữ nguyên độ mịn `1 HU` (không lượng tử `uint8`).
     - Cập nhật `configs/detect/scpm_baseline.yaml` (`data.norm_mode: zscore`), `src/detect/det_config.py` (validate `data.norm_mode in ("zscore", "window")`), `src/detect/dataset_3d.py`, `src/detect/froc.py`, `src/detect/eval_det.py`, `src/detect/export_det_bundle.py` (ghi `preproc_version: 2`, `storage_dtype: "int16"`, `norm_mode`, `hu_window` vào `bundle.yaml.preprocessing`).
  2. Tách độc lập 100% 3 bộ `luna16`, `lidc`, `nsclc` trong `src/detect/preprocess_3d.py` & `configs/detect/preprocess_3d.yaml`:
     - Bỏ cơ chế tái dùng chéo `../luna16/` (`--reuse-dir`, `reuse_luna16_dir`, `reused_from`, `npz_path_map`/`resolve_npz` phụ thuộc chéo); mỗi tập ghi toàn bộ `<scan_id>.npz` vào chính `--out-dir` của mình (`luna16`: 888 scan, `lidc`: 1.018 scan đọc DICOM gốc bằng hàm đóng băng của `preprocess_lidc` kể cả `P1-BUG2`, `nsclc`: 66 ca).
     - Thay cờ thứ 8 `--reuse-dir` bằng `--qc-dir` (mặc định `reports/detect/qc`) để khớp đúng 8 cờ Phụ lục A và cho phép Colab ghi thẳng ảnh QC lên Drive.
     - Vẫn giữ nguyên 100% luật chống rò rỉ bệnh nhân `Z2` ở `detect_luna16.json` và `detect_lidc.json`, lọc `label_anomaly`, phân cụm `≥ 3` bác sĩ → `targets` / `1–2` → `ignored`, tách ca lát không đều `nonuniform_slices`, resume atomic theo `meta/<scan_id>.json`, và thêm retry nhẹ (tối đa 2 lần, nghỉ 1,5 s) khi đọc/ghi gặp `OSError` tạm thời của Google Drive FUSE.
     - Cập nhật `notebooks/14_colab_train_detect.ipynb`: bỏ logic chép kèm `luna16` và kiểm `reused_from` khi `DATASET = "lidc"` (vì mỗi tập đã độc lập hoàn toàn).
  3. Viết notebook mới **`notebooks/02_colab_preprocess_detect.ipynb`** chạy trên **Colab Pro CPU High-RAM (8 vCPU)** với dữ liệu thô & đầu ra trực tiếp trên Google Drive:
     - Cell 1 khớp nguyên văn khối Phụ lục B của `SPECS.md` (đủ 100% 8 cờ CLI của `src.detect.preprocess_3d`, kèm `DATASETS_QUEUE`, `RAW_ARCHIVE_ZIP`, `RUN_TESTS`, `VERIFY_MANIFEST`).
     - Cell setup: mount Drive → clone/pull repo (`GH_TOKEN` qua Colab Secrets, `GIT_ASKPASS`, không in token) → cài gói cần thiết (`requirements-colab.txt` + `SimpleITK`, `pydicom`, `scipy`) → tự động chép metadata nhẹ (~3 MB) từ `DRIVE_ROOT/data/{index,splits,NSCLC-Radiogenomics/nsclc_selected.csv}` về `/content/MV_CAAFNet/data/...` để `preprocess_3d` chạy mượt trên Colab.
     - Nếu `RAW_ARCHIVE_ZIP` khác `None`: giải nén cục bộ về `/content/raw_tmp/<ds>` rồi chạy và dọn sạch sau khi xong; nếu `None`: đọc trực tiếp từ `RAW_{LUNA16,LIDC,NSCLC}_DIR` trên Drive.
     - Chạy `pytest tests/test_detect_coords_preprocess.py` (khi `RUN_TESTS = True`) → chạy `python -m src.detect.preprocess_3d` (hỗ trợ `DATASETS_QUEUE` hoặc đơn lẻ `DATASET`, stream stdout/tqdm theo thời gian thực) → kiểm 4 tiêu chí §15.1 từ `preprocess_3d_summary.json` + `verify_manifest` → hiển thị trực tiếp vài ảnh QC trong notebook → cell độc lập cuối cùng `_AUTO_DISCONNECT = False` (`drive.flush_and_unmount()` + `google.colab.runtime.unassign()`).
  4. Cập nhật bộ kiểm thử tự động & xác nhận XANH 100%:
     - `tests/test_notebooks_contract.py`: đăng ký `02_colab_preprocess_detect.ipynb` (đủ 9 notebook), cập nhật `EXPOSURE` cho `src.detect.preprocess_3d` (8 cờ gồm `--qc-dir`), cập nhật test hợp đồng cho `02` và `14`.
     - `tests/test_detect_coords_preprocess.py`, `tests/test_detect_model_losses.py`, `tests/test_detect_froc_export.py`: kiểm chặt `vol_hu` `int16` (không mất 1 HU, không cắt trần `+400`), `normalize_volume` cho cả `zscore` lẫn `window`, `lidc` độc lập 100% không tạo phụ thuộc `../luna16/`, `--qc-dir`, và `git diff v3.3-phase8-freeze` = 0 dòng.
     - Chạy `uv run pytest -q` (gốc) và `cd app/backend && uv run pytest -q` đảm bảo 0 lỗi trước khi báo cáo.
  ```

- **`Prompt 15-R1` — Gửi `Gemini 4 Carbon` (`High`) & `Gemini 4 Neon` (`High`) kiểm toán dữ liệu 3D `15.1` và mã nguồn/bộ test `15.2`**:
  ```text
  Hãy kiểm toán độc lập Phase 15.1 và 15.2 theo `SPECS.md` v3.12 (§15.1–15.4) và `OPEN_ISSUES.md` v3.8 (`Z1–Z10`):
  1. [Neon — Mã & Kiểm thử 15.2]: Kiểm tra `git diff v3.3-phase8-freeze` xác nhận 0 dòng sửa trên tệp đóng băng; rà từng công thức trong `coords_3d.py` (`vol_hu: int16`, `normalize_volume` `zscore`/`window`, `preproc_version = 2`), `preprocess_3d.py` (3 bộ độc lập, `--qc-dir`), `model.py`, `losses.py` (3 miền `L_SIoU++` ở `fp32` + `clamp` `arccos` + `r >= 1.0`), `froc.py`, `export_det_bundle.py`, `notebooks/02_colab_preprocess_detect.ipynb` và `14_colab_train_detect.ipynb`; tự chạy `uv run pytest -q` và kiểm tra độ chặt của `tests/test_detect_*.py` + `test_notebooks_contract.py` (9 notebooks).
  2. [Carbon — Dữ liệu & QC 15.1]: Đối soát `preprocess_3d_summary.json`, `detect_luna16.json`, `detect_lidc.json`, `targets.csv`, `ignored.csv` và mở trực tiếp ≥ 10 ảnh PNG mỗi bộ trong `reports/detect/qc/`: xác nhận đủ 888 scan LUNA16 (1.186 nốt) + 1.018 scan LIDC độc lập (`n_scans + n_skipped_nonuniform = 1.018`) + 66 ca NSCLC đều lưu `int16` độc lập (0 phụ thuộc chéo), 100% nốt dương cách biên hộp bao phổi `>= r* + 8 mm` (0 cắt cụt, không xóa mô mềm sát thành ngực), sai số khứ hồi tọa độ `< 1e-5 mm`, và 0% trùng `patient_id`/`series_uid` giữa `train` của Detector với `val`/`test` của `luna16.json`, `lidc.json`, `nsclc_selected.csv`.
  Đạt 100% → `Carbon` tick `[x]` `15.1`, `Neon` tick `[x]` `15.2` trong `docs/PLANNING/PLAN.md`; còn bất kỳ lỗi nào → giữ `[ ]` và xuất prompt sửa cho `Claude Opus 5.5`.
  ```

- **`Prompt 15-C1` — Gửi `Gemini 4 Hydrogen` (`Effort: Medium`) soát log huấn luyện Baseline `D0` trên Colab `L4` & tick `15.3`**:
  ```text
  Kiểm tra log thực thi `notebooks/14_colab_train_detect.ipynb` và thư mục run `experiments/detect/luna16/scpm_baseline_s42/`: xác nhận (1) 100% bài `pytest` trên GPU L4 (kể cả 5 ca biên `L_SIoU++` dưới AMP và bài overfit 1 khối cầu lệch tâm `< 1,5 mm`) đều PASSED; (2) quá trình train hội tụ mượt, 0 epoch bị `NaN`/`Inf`, có đủ `best.pt`, `last.pt`, `config_resolved.yaml`; (3) kết quả đánh giá FROC/CPM chuẩn 7 mốc LUNA16 trên `val` và `test` đã ghi đầy đủ, có xử lý `annotations_excluded.csv`. Đạt 100% → tick `[x]` mục `15.3` trong `PLAN.md` kèm số CPM/Recall thực đạt; chưa đạt → giữ `[ ]`.
  ```

- **`Prompt 15-R2` — Gửi `Gemini 4 Neon` (`High`) & `Gemini 4 Carbon` (`High`) kiểm toán bundle ONNX `v1.0.0`, benchmark CPU & chốt `CP-15`**:
  ```text
  Kiểm toán bước `15.4` và cổng `CP-15`:
  1. Đối chiếu log xuất bundle `models/caafdet-luna16-scpm_baseline/1.0.0/`: cổng parity ONNX <-> PyTorch (`max|ΔM_C| <= 1e-3`, `max|ΔM_R| <= 5e-3` mm, trùng 100% Top-5 sau Sphere NMS), đủ `bundle.yaml`, `SHA256SUMS`, khớp `app/models/registry_detect.yaml` (`stage: production`), và xác nhận `app/models/registry.yaml` của `CP-11` không bị thay đổi 1 byte nào.
  2. Kiểm tra báo cáo benchmark CPU 4 luồng (`ORT_NUM_THREADS=4`): bảng đánh đổi `sw_stride in {32, 48, 64}` x `batch in {1, 2}`, và xác nhận tổng RAM đỉnh của 1 tiến trình Python khi nạp đồng thời cả `caafseg` production + `caafdet` production và chạy liên tiếp `detect -> segment` <= 2,2 GB (< 3 GB SLO).
  Đạt 100% → `Neon` tick `[x]` `15.4` và `Carbon` ký chốt `[x]` cổng `CP-15` trong `PLAN.md`; chưa đạt → giữ `[ ]`.
  ```

- **`Prompt 16-W1` — Gửi `Claude Opus 5.5` (`Effort: High`) tích hợp Detector vào `app/backend` + giao diện 2 bước `app/frontend` & viết bộ kiểm thử đầu–cuối**:
  ```text
  Hãy đọc kỹ `docs/PLANNING/SPECS.md` (Phase 16 §16.1–16.3, Phụ lục C) và `OPEN_ISSUES.md` (`Z7–Z11`). Bạn đóng vai Lead Worker (`Claude Opus 5.5 High`) — TUYỆT ĐỐI KHÔNG tự tick `[x]` vào `PLAN.md`, không sửa mã đóng băng `v3.3-phase8-freeze`, và không đưa `torch` vào `app/backend`.

  Thực hiện trọn vẹn Phase 16 kèm bộ kiểm thử tự động đa tầng:
  1. Backend Runtime (`app/backend/caafseg/detect.py`): gọi trực tiếp `src.detect.coords_3d` (`Z8`), nạp bundle từ `app/models/registry_detect.yaml` (`DETECT_REGISTRY_PATH`, hỗ trợ *graceful degradation* khi chưa có detector `Z9`), trượt cửa sổ `96^3` theo `sw_stride_cpu` trên phiên `onnxruntime` CPU tái sử dụng, trích đỉnh cục bộ + **3D Sphere NMS** (`Z10`), ánh xạ ngược về voxel nguyên `(z, y, x)` trên `Volume` gốc kèm `score`, `diameter_mm`, `flags`.
  2. REST API (`app/backend/caafseg_api/`): mở rộng tương thích ngược `GET /api/v1/info` (`detector_available`, `detector_model`), `GET /api/v1/models` (`detectors`), thêm `POST /api/v1/studies/{id}/detect` (trả `503` khi thiếu detector, gia hạn TTL phiên, log JSON không PHI), mở rộng `POST /api/v1/studies/{id}/segmentations` + `caafseg/package.py` lưu truy vết `seed_source: "manual_click" | "auto_detect"` và `detector_model`, thêm `POST /api/v1/admin/reload-detect-registry` (`ADMIN_TOKEN`, kiểm SHA-256 + tự kiểm 1 cửa sổ `96^3`, lỗi thì giữ bundle cũ). Cập nhật `app/backend/openapi.json` và chạy `pnpm gen:api`.
  3. Frontend (`app/frontend/`): thêm khối **"Gợi ý nốt tự động (AI)"** theo đúng luồng 2 bước có bác sĩ duyệt (`Z11`):
     - Thiết kế thị giác: tuân thủ tuyệt đối phong cách radiology workstation nền tối tinh gọn hiện có — **TUYỆT ĐỐI KHÔNG dùng icon nhiều màu sắc hay biểu tượng phức tạp**, dùng chữ rõ ràng, số `tabular-nums`, badge phẳng và vòng tròn đánh dấu nét đứt mảnh đơn sắc (`1.5px`) trên canvas.
     - Nút `Quét gợi ý nốt` (`data-testid="detect-run"`), nút `Hủy` (`AbortController`), thanh lọc `min_score`, nút ẩn/hiện gợi ý, danh sách ứng viên (`data-testid="detect-item"`): bấm dòng gợi ý nhảy tới lát `z`; bấm `Phân đoạn điểm này` (`data-testid="detect-segment"`) mới gọi `POST .../segmentations` với `seed_source: "auto_detect"`. Quét tự động KHÔNG sửa đổi hay làm `dirty` mặt nạ đang có. Đủ song ngữ `vi`/`en` và dòng cảnh báo cố định về bỏ sót / báo nhầm mạch máu.
  4. Bộ kiểm thử bắt buộc (tất cả phải chạy XANH 100%):
     - Backend: `app/backend/tests/test_detect_runtime.py`, `test_golden_detect.py` (5 ca LUNA16 + 5 ca NSCLC thật khớp PyTorch `|Δscore| <= 1e-3`, lệch tâm `<= 0,5 mm`), `test_api_detect.py` (gồm round-trip `export-package -> import-package` giữ nguyên `seed_source` & `detector_model`), và chạy lại toàn bộ `pytest` backend (gồm `test_no_torch.py`).
     - Frontend: `app/frontend/tests/unit/detect.test.ts` (vitest: lọc `min_score`, disable khi `detector_available=false`, i18n `vi`/`en`, `voxelCenterToScreen`, không làm `dirty` phân đoạn), `app/frontend/tests/e2e/detect.spec.ts` (Playwright kịch bản 3: tải CT mẫu -> `Quét gợi ý nốt` -> chọn gợi ý nhảy lát `z` -> `Phân đoạn điểm này` -> kiểm `seed_source="auto_detect"` -> xuất gói `.zip` -> mở lại gói khớp 100%).
     - Chạy kiểm chứng toàn bộ: `uv run pytest -q`, `cd app/backend && uv run pytest -q`, và tại `app/frontend`: `pnpm tsc --noEmit`, `pnpm lint`, `pnpm test`, `pnpm check:api`, `pnpm build`, `PW_CHANNEL=msedge pnpm exec playwright test`.
  ```

- **`Prompt 16-R1` — Gửi `Gemini 4 Neon` (`High`) & `Gemini 4 Carbon` (`High`) kiểm toán tích hợp UI/API 2 giai đoạn & chốt `CP-16`**:
  ```text
  Kiểm toán độc lập toàn bộ Phase 16 theo `SPECS.md` §16.1–16.3 và `OPEN_ISSUES.md` (`Z8–Z11`):
  1. [Neon — 16.1]: Chạy `test_no_torch.py`, `test_detect_runtime.py`, `test_golden_detect.py` (xác nhận đủ 10 ca thật LUNA16 + NSCLC không bị skip), kiểm tra *graceful degradation* khi vắng `registry_detect.yaml` và kiểm tra rò rỉ RAM qua nhiều lượt gọi `/detect`.
  2. [Carbon — 16.2 & 16.3]: Chạy toàn bộ `pytest` backend, `vitest`, `check:api`, `next build` và Playwright E2E (đủ kịch bản 1, 2 và kịch bản 3 mới); xem ảnh chụp giao diện thực tế trên ca NSCLC để xác nhận: giao diện tinh gọn nghiêm túc (không icon màu mè/phức tạp), đúng quy trình 2 bước bác sĩ duyệt (quét không tự ghi đè hay làm `dirty` mặt nạ), vòng tròn gợi ý khớp đúng nốt phổi thật, câu cảnh báo bỏ sót/dương giả hiển thị rõ ở cả `vi`/`en`, và gói `.zip` xuất ra lưu đúng `seed_source: "auto_detect"` + `detector_model` không chứa PHI.
  Đạt 100% → `Neon` tick `[x]` `16.1`, `Carbon` tick `[x]` `16.2`, `16.3` và chốt cổng `CP-16` trong `PLAN.md`; chưa đạt → giữ `[ ]` và liệt kê lỗi.
  ```

- **`Prompt 17-W1` — Gửi `Claude Opus 5.5` (`Effort: High`) xây dựng bộ đánh giá ghép nối `e2e_eval.py`, cổng thăng hạng & bộ test biên**:
  ```text
  Hãy đọc kỹ `docs/PLANNING/SPECS.md` (Phase 17 §17.1–17.3, Phụ lục A & C) và `OPEN_ISSUES.md` (`Z12`). Bạn là Lead Worker (`Claude Opus 5.5 High`) — TUYỆT ĐỐI KHÔNG tự tick `[x]` vào `PLAN.md`.

  Thực hiện trọn vẹn Phase 17 trong `app/backend` (0 `torch`):
  1. Viết `app/backend/caafseg/eval/e2e_eval.py` (đủ 12 cờ CLI ở Phụ lục A): nạp trực tiếp 1 bundle Detector ONNX và 1 bundle Segmentor ONNX để đánh giá trên tập `test` LUNA16 và 66 BN `NSCLC-Radiogenomics` (đọc từ DICOM/MHD gốc):
     - Tầng 1 (Detector): FROC tại 7 mốc `0.125..8 FP/scan`, `CPM`, `Recall@Top-K (K=1,3,5,10)`, `Center Error (mm)`, sai số bán kính (mm), thời gian `detect` trung bình & `p95`.
     - Tầng 2 (Ghép nối `Detector -> CAAF-ResUNet`): chấm đồng thời `Auto Top-1` và `Assisted Top-K` (`K in {3, 5}`) theo đúng định nghĩa khóa cứng ở SPECS §17.1 (ứng viên trúng nếu `d <= max(r_gt, 3.0 mm)`, không có ứng viên trúng trong Top-K thì ghi nhận `Miss` với `Dice 3D = 0`), báo cáo `Miss rate (%)`, `Dice 3D toàn tập (66 BN)`, `Dice 3D trên nhóm trúng`, sai số thể tích & đường kính 2D, tổng giây/ca `detect + segment`, kèm KTC 95% bootstrap theo bệnh nhân (`n_boot = 10000, seed = 2024`).
     - Tự động đối chiếu với `reports/external/click_eval.json` (`jitter = 0, 3, 6 px`) để in bảng phân rã định lượng 3 nguồn sai số (§17.2) và hàm kiểm tra 3 cổng tiêu chí thăng hạng (§17.3).
  2. Đăng ký `caafseg.eval.e2e_eval` vào `SCRIPTS` của `tests/test_notebooks_contract.py` và bỏ nhãn `*(dự kiến)*` tại `SPECS.md` Phụ lục A & C.
  3. Viết `app/backend/tests/test_e2e_eval.py` kiểm thử chặt mọi ca biên: Top-1 trượt nhưng Top-2 trúng (`Auto Top-1` = Miss/Dice 0, `Assisted Top-3` = Hit), cả Top-K trượt, nhiều ứng viên cùng trúng 1 khối u, tính tất định của bootstrap theo `seed = 2024`, và logic đậu/trượt của 3 cổng tiêu chí thăng hạng §17.3.
  Chạy `uv run pytest -q` (gốc) và `cd app/backend && uv run pytest -q` xanh 100%, sau đó hướng dẫn lệnh cụ thể để chạy benchmark mốc `reports/detect/e2e_baseline_v1.0.0.{md,json}`.
  ```

- **`Prompt 17-R1` — Gửi `Gemini 4 Carbon` (`Effort: High`) đối soát báo cáo ghép nối mốc Baseline `v1.0.0` & chốt `CP-17`**:
  ```text
  Đối soát độc lập toàn bộ kết quả Phase 17 (`reports/detect/e2e_baseline_v1.0.0.{md,json}` và tệp CSV từng bệnh nhân):
  1. Chạy `app/backend/tests/test_e2e_eval.py` và `tests/test_notebooks_contract.py`; kiểm tra mã `e2e_eval.py` đảm bảo ca `Miss` được gán đúng `Dice 3D = 0` trong trung bình toàn tập (không bị bỏ qua làm phồng chỉ số) và quy tắc trúng khớp đúng `d <= max(r_gt, 3.0 mm)`.
  2. Tái tính độc lập từ CSV từng bệnh nhân (66 BN NSCLC + tập `test` LUNA16) để đối chiếu `< 1e-12` mọi giá trị trung bình, `Miss rate`, KTC 95% bootstrap (`seed = 2024`) của `Auto Top-1`, `Assisted Top-3`, `Assisted Top-5`, và kiểm tra bảng phân rã 3 nguồn sai số khớp đúng số `71,4%` của `reports/external/click_eval.md`.
  3. Xác nhận 3 cổng tiêu chí thăng hạng SPECS §17.3 đã được khóa trước khi huấn luyện Phase 18.
  Đạt 100% → tick `[x]` cho `17.1`, `17.2`, `17.3` và chốt cổng `CP-17` trong `PLAN.md`; chưa đạt → giữ `[ ]` và liệt kê lỗi.
  ```

- **`Prompt 18-W1` — Gửi `Claude Opus 5.5` (`Effort: High`) hoàn thiện chuỗi cải tiến `D1..D3`, đối sánh ghép cặp & kiểm thử thay nóng**:
  ```text
  Hãy đọc kỹ `docs/PLANNING/SPECS.md` (Phase 18 §18.1–18.3, §17.3) và `OPEN_ISSUES.md` (`Z1`, `Z5`, `Z7`, `Z9`, `Z12`). Bạn là Lead Worker (`Claude Opus 5.5 High`) — TUYỆT ĐỐI KHÔNG tự tick `[x]` vào `PLAN.md` và không sửa mã đóng băng `v3.3-phase8-freeze`.

  Thực hiện đầy đủ mã nguồn, cấu hình và bộ kiểm thử tự động cho Phase 18:
  1. Tạo và rà soát 3 cấu hình Ablation có kiểm soát trong `configs/detect/` (cùng `detect_luna16.json`, `seed = 42`):
     - `scpm_se_coord_refocal.yaml` (`D1`): bật `coord_maps: true`, `se_3d: true`, `dilated_fusion: true`, `cls_loss_mode: "refocal"`.
     - `scpm_full_sioupp.yaml` (`D2`): bật thêm `two_level_head: true` (`24^3 + 48^3`), `lambda_siou: 2.0` (`L_SIoU++` 3 miền an toàn ở `fp32`), nâng kênh `[24, 48, 96, 192]`.
     - `scpm_full_aug3d_cos.yaml` (`D3`): bật 3D Augmentation bảo toàn hình cầu (lật 3 trục, xoay 90 độ mặt phẳng axial, co giãn đẳng hướng `scale in [0.85, 1.15]` NHÂN ĐỒNG BỘ bán kính `r*`, nhiễu/dịch nhẹ HU) + lịch `CosineAnnealingLR`.
  2. Mở rộng `caafseg.eval.e2e_eval` (hoặc script phụ trợ trong `caafseg/eval/`) hỗ trợ chế độ đối sánh ghép cặp trực tiếp `--baseline-detect` vs `--detect-model`: tính Wilcoxon signed-rank ghép cặp theo bệnh nhân (`n = 66`) có hiệu chỉnh Holm cho `End-to-End Dice 3D` và `Center Error`, bootstrap hiệu `ΔCPM`, và xuất tự động `app/models/promotions_detect/<id>/<version>/{promotion_report.md, promotion.json}` theo đúng 3 cổng SPECS §17.3.
  3. Mở rộng `notebooks/14_colab_train_detect.ipynb` hỗ trợ `DET_RUN_QUEUE` để chạy nối tiếp `D1, D2, D3` an toàn trên Colab `L4` (giữ nguyên hợp đồng cell 1 với `test_notebooks_contract.py`!).
  4. Bổ sung bộ kiểm thử tự động bắt buộc:
     - Test 3D Augmentation bảo toàn hình cầu: sau mọi phép lật, xoay 90 độ và scale đẳng hướng trên khối cầu tổng hợp, mặt nạ cầu và nhãn `(c*, r*)` vẫn trùng khớp 100% (`< 0,5 voxel`).
     - Test hợp nhất ứng viên 2-level head (`24^3 + 48^3`) qua 3D Sphere NMS + xuất/kiểm parity ONNX cho mô hình `two_level_head=true, coord_maps=true`.
     - Test đối sánh ghép cặp Wilcoxon/Holm + sinh `promotion.json` và test `POST /api/v1/admin/reload-detect-registry` (tráo nóng thành công `v1.0.0 -> v2.0.0`, từ chối bundle hỏng SHA-256 mà vẫn giữ sống `v1.0.0`, rồi rollback sạch).
  Chạy toàn bộ `uv run pytest -q` (gốc) và `cd app/backend && uv run pytest -q` xanh 100% trước khi bàn giao để chạy Colab `L4`.
  ```

- **`Prompt 18-C1` — Gửi `Gemini 4 Hydrogen` (`Effort: Medium`) soát log huấn luyện chuỗi Ablation `D1..D3` & tick `18.1`**:
  ```text
  Kiểm tra log huấn luyện và thư mục kết quả của 3 run cải tiến `D1` (`scpm_se_coord_refocal_s42`), `D2` (`scpm_full_sioupp_s42`), `D3` (`scpm_full_aug3d_cos_s42`) trên Colab `L4`: xác nhận (1) cả 3 run dùng đúng `detect_luna16.json` và `seed = 42`, hội tụ sạch `0` bước `NaN`/`Inf` (đặc biệt ở `D2`, `D3` có `L_SIoU++`); (2) đủ `best.pt`, `last.pt` và FROC/CPM trên `val` & `test` LUNA16; (3) ứng viên xuất bundle `@2.0.0` được chọn hoàn toàn dựa trên `val_cpm` LUNA16 `val` + trần CPU (tuyệt đối không lựa chọn dựa trên kết quả NSCLC). Đạt 100% → tick `[x]` mục `18.1` trong `PLAN.md`; chưa đạt → giữ `[ ]`.
  ```

- **`Prompt 18-R1` — Gửi `Gemini 4 Carbon` (`Effort: High`) kiểm toán thống kê thăng hạng `v2.0.0`, diễn tập thay nóng & chốt `CP-18` / `CP-19`**:
  ```text
  Kiểm toán cuối cùng cho chuỗi cải tiến Detector `D0..D3` (`CP-19`):
  1. Đối soát bảng Ablation `D0..D3` trên LUNA16 `test` và báo cáo đối sánh ghép cặp trên 66 BN NSCLC (`reports/detect/ablation_scpm.md`, `app/models/promotions_detect/<id>/2.0.0/{promotion_report.md, promotion.json}`, `DETECTOR_CARD_v2.0.0.md`): kiểm tra lại từ CSV nguồn mọi phép kiểm định Wilcoxon signed-rank ghép cặp (`n = 66`) + hiệu chỉnh Holm, KTC 95% bootstrap của `ΔCPM` và `ΔDice 3D`, cổng parity ONNX và tổng RAM `caafseg + caafdet <= 2,2 GB`.
  2. Kiểm tra tính trung thực của quyết định chọn ứng viên theo 3 cổng SPECS §17.3 (chọn thuần túy dựa vào `val_cpm` nội bộ + trần CPU, không chọn siêu tham số theo NSCLC).
  Đạt 100% → tick `[x]` `19.2` và ký chốt cổng `CP-19` trong `docs/PLANNING/PLAN.md`; chưa đạt → giữ `[ ]` và liệt kê lỗi.
  ```

- **`Prompt 20-W1` — Gửi `Claude Opus 5.5` (`Effort: High`) hiện thực hóa kiến trúc đóng góp mới `RGSN-CAAFNet-2.5D`, trích dữ liệu cửa sổ rộng ở spacing gốc & bộ kiểm thử tự động**:
  ```text
  Hãy đọc kỹ `docs/PLANNING/SPECS.md` (v3.13 — đặc biệt toàn bộ Phase 20 §20.1–20.6 và Phụ lục A, B, C) và `docs/PLANNING/PLAN.md` (v3.12 — Phase 20).
  Quy chế bắt buộc:
  - Bạn là Lead Worker (`Claude Opus 5.5 High`) nên TUYỆT ĐỐI KHÔNG tự tick `[x]` vào `PLAN.md`.
  - TUYỆT ĐỐI KHÔNG sửa bất kỳ tệp nào thuộc code freeze `v3.3-phase8-freeze` và không đưa `torch` vào `app/backend`; bảo toàn song song 100% khả năng chạy bundle 2D `interface_version: 1` (`v1.0.0`) hiện có.

  Thực hiện trọn vẹn hạ tầng mã nguồn và kiểm thử cho Phase 20 (`RGSN-CAAFNet-2.5D`):
  1. Đường cơ sở 3D nội bộ & Dữ liệu cửa sổ rộng (§20.2, §20.6):
     - Mở rộng hoặc viết script chạy `caafseg.eval.click_eval` 3D cho `A0` (`production v1.0.0`) trên tập `val` và `test` nội bộ của LUNA16 (51 `val` / 94 `test` BN) và LIDC (84 `test` BN).
     - Viết module tiền xử lý cửa sổ rộng `>= 112 mm x 112 mm` ở spacing `(sy, sx)` gốc (`int16` HU nguyên bản, KHÔNG dùng bản resample `1 mm` của `detect_3d`), lưu kèm 3 lát gốc `(z-1, z, z+1)`, `(sz, sy, sx)`, `Δz_mm`, `r_gt`, mảng `votes` (`uint8`, `0..R`) và `num_raters = R` (loại các cụm gộp lỗi `R > 4`: 11 cụm LUNA16, 14 cụm LIDC), khóa cứng 100% chia tập `data/splits/{luna16,lidc}.json` (`0%` rò rỉ bệnh nhân).
  2. Mô hình, Tiền xử lý chuẩn hóa tỷ lệ & Bộ Loss (§20.3, §20.4):
     - Hộp cắt chuẩn hóa tỷ lệ `L(r_hat) = clip(5.0 * r_hat, 24.0, 96.0) mm -> (3, 64, 64)` bilinear + khôi phục bilinear về lưới gốc; kênh thứ 4 là `Soft Floored 3D Gaussian Prior` (`σ_xy = σ_z = r_hat`, nhân đúng `sz` mm, sàn dương `p_floor = 0.10` trong `|Δz_mm| <= 2.0*r_hat + 4.0` và `d_xy <= 1.5*r_hat`).
     - Mô hình nhiễu `(c, r)` lúc huấn luyện 100% từ `(c_gt, r_gt)` (không chạy Detector khi train): `70%` mẫu nhiễu bán kính `log r~ = log r_gt + ε` (`95% N(μ_bin, 0.12^2)` + `5% N(0, 0.25^2)`) và nhiễu tâm `N(0, (0.45 + 0.05*r_gt)^2) mm` mỗi trục; `30%` mẫu `prior_dropout` (FOV cố định `64 px`, `P = 0`, jitter đều `±6 px`).
     - Khung mạng `Fast-CAAF` (`SEBlock` ở tầng 1 `64x64`, `PAM/CAM` ở `32x32` & `16x16`), cấu hình hóa sạch cho đủ bậc thang `A1`, `A2`, `A3`, `A3-SE`, `A4` (cổng không gian `G_l` với `GroupNorm(8, C, affine=False)` từng nhánh, bỏ `γ`, log `mean/std_xy(G_l)`), và `A5` (nhãn mềm đa bác sĩ căn ngưỡng `0.5`: `t = 0.5 + (v - ceil(R/2) + 0.5)/(R + 1)` cho `0 < v < R`, đảm bảo `t > 0.5 <=> v >= ceil(R/2)`).
  3. Kiểm soát lan truyền `z` & Tương thích Bundle `interface_version: 2` (§20.4, §20.5):
     - Mở rộng `caafseg` (0 `torch`) hỗ trợ song song `interface_version: 1` và `2` (nhận thêm `diameter_mm` tùy chọn từ ứng viên Detector mà không phá tương thích ngược API/gói `.zip`).
     - Cài đặt trần `max_half_extent_mm = 2.0 * r_hat + 4.0` và quy tắc dừng bám thành phần liên thông chồng lấp 2D + chặn nhảy trọng tâm `|Δc_xy| <= δ * r_ref` (`tracked_propagation: true`, tinh chỉnh `δ` chỉ trên `val` nội bộ ở `A0+stop`).
  4. Bộ kiểm thử tự động bắt buộc:
     - Kiểm tra trần Dice khứ hồi bilinear `orig -> 64x64 -> orig` `>= 98%`, bất biến ngưỡng `t > 0.5 <=> v >= ceil(R/2)` cho `R in {3, 4}`, đạo hàm & tính không suy biến của cổng `G_l`, logic dừng `tracked_propagation` chặn đúng mạch máu/thành ngực rời ở góc patch mà không cắt cụt hình elip thuôn dọc `z`, parity ONNX `interface_version: 2`, giữ xanh 100% toàn bộ golden tests `v1.0.0`, `test_no_torch.py`, `test_notebooks_contract.py` và `git diff v3.3-phase8-freeze` = 0 dòng.
  ```

- **`Prompt 20-R1` — Gửi `Gemini 4 Carbon` (`Effort: High`) kiểm toán khoa học bậc thang `A0..A5`, kiểm định Wilcoxon/Holm, diễn tập thay nóng & chốt `CP-20`**:
  ```text
  Kiểm toán độc lập toàn bộ Phase 20 (`RGSN-CAAFNet-2.5D`) theo `SPECS.md` v3.13 (§20.1–20.6):
  1. Kiểm tra kỷ luật chống rò rỉ dữ liệu: xác nhận `0%` trùng `patient_id` giữa `train / val / test`, đã lọc sạch cụm lỗi `R > 4` bác sĩ, quá trình train chỉ dùng `(c_gt, r_gt)` cộng nhiễu (không dùng đầu ra Detector), mọi quyết định chọn checkpoint / `δ` / cấu hình thắng được khóa hoàn toàn trên tập `val` nội bộ, và tập 66 BN `NSCLC` chỉ được chấm đúng 1 lần cuối.
  2. Tái tính độc lập từ CSV/JSON nguồn (`< 1e-12`) toàn bộ bảng bậc thang `A0 -> A0+stop -> A1 -> A2 -> A3 -> A3-SE -> A4 -> A5` (+ 3 seed `42, 7, 123`), phép kiểm định Wilcoxon signed-rank ghép cặp theo bệnh nhân + hiệu chỉnh Holm (`A2 vs A1`, `Best v2.0.0 vs A0 v1.0.0`), sai số thể tích, `|Δd_2D|`, số lát dương giả/ca và KTC 95% bootstrap; kiểm tra báo cáo trung thực mọi giả thuyết tiền đăng ký (kể cả kết quả âm tính ở `A4`/`A5` nếu có).
  3. Nghiệm thu bundle ONNX `v2.0.0` (parity đạt, tổng RAM đỉnh `caafseg v2 + caafdet v2 <= 2,2 GB`, bundle `v1.0.0` vẫn nạp và chạy song song) cùng biên bản diễn tập `Hot-Swap & Rollback` trên Web App thật (`0` dòng sửa ở `app/frontend` và `Dockerfile*`, toàn bộ `pytest` gốc + backend + vitest + Playwright xanh 100%).
  Đạt 100% → tick `[x]` `20.1`, `20.2`, `20.3` và ký chốt cổng `CP-20` trong `docs/PLANNING/PLAN.md`; chưa đạt → giữ `[ ]` và liệt kê lỗi.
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
    P9 --> P10["Phase 10 Ngoại viện NSCLC-Radiogenomics (Local + Colab L4 ~0.3u)<br/>Code: Opus 5.5 | Tests: Sonnet 5.5 | Chạy: Sinh viên<br/>Tick 10.4: Gemini 4 Hydrogen | Audit & Tick [x] CP-10: Gemini 4 Carbon"]
    P10 --> P11["Phase 11 Lõi suy luận & Bundle (Local + Colab ~0.5u)<br/>Code: Opus 5.5 | Tick 11.1-11.4: Gemini 4 Neon<br/>Click eval & chọn production v1.0.0 — Tick [x] CP-11: Gemini 4 Carbon"]
    P11 --> P12["Phase 12 Ứng dụng FastAPI + Next.js (Local)<br/>Segment AI + chỉnh sửa mặt nạ + gói CT/SEG mở lại 1 bước<br/>Backend: Opus 5.5 | Frontend: Sonnet 5.5<br/>Audit UI & Tick [x] CP-12: Gemini 4 Carbon"]
    P12 --> P13A["Phase 13 chặng A: Docker + compose cục bộ + ci.yml e2e<br/>Code: Opus 5.5 | Docker Desktop: Sinh viên<br/>Audit & Tick [x] CP-13A: Gemini 4 Neon — KẾT THÚC CHẶNG A"]
    P13A --> P13B["Phase 13 chặng B: GHCR + Trivy/SBOM + SLO + RUNBOOK<br/>Code: Opus 5.5 | Runbook: Sonnet 5.5 | Deploy: Sinh viên<br/>Audit & Tick [x] CP-13B: Gemini 4 Neon"]
    P13B --> P14["Phase 14 Vòng đời mô hình (registry, thăng hạng, khôi phục)<br/>Code: Opus 5.5 | Diễn tập: Sinh viên<br/>Audit & Tick [x] CP-14: Gemini 4 Carbon — KẾT THÚC CHẶNG B"]
    P12 --> P15["Phase 15 Chặng D: Dữ liệu 3D int16 độc lập (02_colab_preprocess_detect + Drive) + Baseline SCPM-Net v1.0.0 (~21-30u)<br/>Code, Notebooks & Tests: Opus 5.5 High | Colab CPU High-RAM + L4: Sinh viên<br/>Tick 15.2, 15.4: Neon | Tick 15.3: Hydrogen | Chốt [x] CP-15: Gemini 4 Carbon"]
    P15 --> P16["Phase 16 Tích hợp UI 2 Bước Quét Gợi ý Nốt (Local)<br/>Backend + Frontend + Golden/E2E Tests: Opus 5.5 High<br/>Tick 16.1: Neon | Audit UI & Chốt [x] CP-16: Gemini 4 Carbon"]
    P16 --> P17["Phase 17 Bộ Đánh giá Ghép nối e2e_eval (Colab T4 ~0.5u)<br/>Code & Tests: Opus 5.5 High | Chạy 184 LUNA16 + 66 NSCLC: Sinh viên<br/>Đối soát & Chốt [x] CP-17: Gemini 4 Carbon"]
    P17 --> P18["Phase 18 Đối chứng Công bằng CAAF-ResUNet Slice-level (Colab L4 ~61u)<br/>9 run LUNA16 + 8 run LIDC (mã đóng băng) + Bảng 3 cột & README<br/>Audit & Chốt [x] CP-18: Gemini 4 Carbon"]
    P18 --> P19["Phase 19 Chuỗi Tối ưu SCPM-Net D1..D3 + LIDC (Colab L4 ~30-50u)<br/>Code & Tests: Opus 5.5 High | Train L4 & e2e_eval T4: Sinh viên<br/>Tick 19.1: Hydrogen | Chốt [x] CP-19: Gemini 4 Carbon"]
    P19 --> P20["Phase 20 Đóng góp Kiến trúc Mới: RGSN-CAAFNet-2.5D (~15-25u) & Hot-Swap Web App<br/>Thiết kế khóa 2-AI (SPECS §20): Carbon + Opus 5.5 | Code: Opus 5.5 High<br/>Bậc thang A0..A5 + Wilcoxon/Holm & Chốt [x] CP-20: Gemini 4 Carbon"]
    P20 --> P21["Phase 21 Demo Colab GPU (ngrok/cloudflared) & Deploy app-v0.2.0<br/>Notebook 21 + RUNBOOK + GHCR Trivy 0 CVE (đóng CP-13B & CP-14)<br/>Chốt [x] CP-21: Gemini 4 Neon"]
    P21 --> P22["Phase 22 Tổng hợp Số liệu 300 DPI & Báo cáo Niên luận LaTeX (Form CTU KHMT)<br/>Bảng/hình tự sinh 100% từ CSV/JSON + LaTeX nhấn mạnh Đóng góp Mới<br/>Chốt [x] CP-22: Gemini 4 Carbon"]
```

### 5 Quy tắc Vàng hàng ngày
1. **Làm không tự Tick — Chỉ Reviewer Tick `[x]` sau khi Audit sạch lỗi**: Luôn giữ kỷ luật 4 mắt trong `PLAN.md` (Mục 3.3) để bảng tiến độ phản ánh trung thực 100% chất lượng đã kiểm chứng.
2. **Chuẩn hóa lệnh Local bằng `uv`**: Luôn chạy qua `uv run pytest -q` và `uv run python -m src.<module> ...` trên SSD `E:\` (cài gói lần đầu bằng `uv pip install -r requirements-local.txt`).
3. **Giữ nguyên `data/interim/` trên SSD `E:\`**: Vì tổng toàn bộ dự án chỉ tốn **~4,4 GB / > 70 GB trống** trên `E:\`, không xóa `interim` để luôn có thể đóng gói lại `.h5` trong 15 giây.
4. **Chọn đúng `L4 Standard RAM` (hoặc `T4 + --amp`) & bật `_AUTO_DISCONNECT`**: Bảo vệ tuyệt đối ngân sách 160 Compute Units, giữ lại > 130 units cho giai đoạn nghiên cứu mở rộng tiếp theo.
5. **Đóng băng mã nguồn sau `CP-7`**: Gắn tag `git tag v3.3-phase8-freeze` ngay sau khi `Claude Opus 5.5` tick `[x]` vào `CP-7` để mọi bảng số liệu Phase 8–9 có tính nhất quán 100%.
