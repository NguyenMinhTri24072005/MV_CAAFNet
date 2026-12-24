# SPECS — Đặc tả Kỹ thuật Phục dựng CAAF-ResUNet (v3.0 — Theo từng Phase & Cổng Kiểm soát)

| Mục | Giá trị |
|---|---|
| Bài báo gốc | *CAAF-ResUNet: Adaptive Attention Fusion with Boundary-Aware Loss for Lung Nodule Segmentation*, Medicina 2025, 61, 1126 |
| Bài báo tiền nhiệm đối chiếu | *ResUNet Model Enhanced with Multiple Attention Mechanisms for Effective Pulmonary Nodule Segmentation in CT Images* (Lai, Le, Nguyen — VNU J. Sci. 2025, 41(1), 1–29, Tài liệu tham khảo [12]) |
| Nguồn tham khảo nội bộ | `docs/PDF/medicina-61-01126.pdf`, `docs/MARKDOWN/caaf_resunet_markdown/paper.md`, `caaf_unet_architecture.md`, `docs/PDF/2104.05215v2.pdf` (*SCPM-Net*, *Med. Image Anal.* 2022), `configs/paths.yaml` |
| Lộ trình & Sổ điểm mù | `docs/PLANNING/PLAN.md` (**v3.16** — kèm Checklist `[ ]`/`[x]` do Model Review ký nhận, bộ Prompt chuẩn & phân vai Worker `Claude Opus 5.6` / Reviewer `Gemini 4`) & `docs/PLANNING/OPEN_ISSUES.md` (**v3.10**, gồm `A*–G*`, `N1–N9`, `X1–X8`, `Y1–Y20`, `Z1–Z13` và **`W1–W7`**) |
| Phiên bản | **v3.22 — 2026-12-24**: thêm §21.6 (Option 3: laptop quản lý mọi thứ, Colab chỉ chạy hai mô hình) và notebook `22_colab_gpu_worker.ipynb`. **v3.21 — 2026-12-24**: sửa theo biên bản kiểm toán commit `2bcdf6e` (B1–B5): §12.3 tên model card và tên hiển thị, §13.2 và §13.4 gắn thư mục registry, §14.1 công cụ lấy bằng chứng, §14.3 thay nóng trong Docker, §21.4 ghi lượt bị chặn; tiêu chí §14.2 giữ nguyên. **v3.20 — 2026-12-24**: cập nhật §14.1–14.4, §21.2–21.5 và Phụ lục A–C theo mã đã viết cho Phase 21 và Phase 14. **v3.19 — 2026-12-24**: thêm **Phase 21 (§21.1–21.5) — Hai chế độ máy chủ** (laptop nội bộ / Colab GPU qua đường hầm), tài khoản – phân quyền – nhật ký truy cập và đặc tả dự kiến của `21_colab_demo_server.ipynb`; viết lại **Phase 14 (§14.1–14.5)** cho hệ thống hai giai đoạn: tiêu chí thăng hạng riêng cho bộ phân đoạn, bộ phát hiện và hệ thống ghép nối, `LNDb` là cổng ngoại viện chính, phân vai bốn nhóm; chỉ sửa tài liệu, chưa có mã. **v3.18 — 2026-12-24**: thêm **§20.7c — Giao thức Báo cáo Niên luận (`Phase 22`) theo Chuẩn Nốt Đồng thuận Tuyệt đối Đa Bác sĩ (`4/4` trên `LUNA16` & `LIDC-IDRI`, `3/3` trên tập ngoại viện chính `LNDb` + tiểu mục riêng khác miền bệnh học `NSCLC-Radiogenomics`, loại bỏ `RIDER Lung CT` và `NSCLC-Radiomics` khỏi báo cáo Niên luận nhưng giữ trong mã nguồn)**, không huấn luyện lại mô hình và không thay đổi bất kỳ trọng số, ngưỡng hay quyết định chọn mô hình trên `val`. **v3.17 — 2026-12-23**: thêm **§20.7** (đánh giá ngoại viện 3 tầng trên NSCLC + LNDb, quy tắc nhãn và phép so khóa trước khi chấm), ngoại lệ `models_bench/` của §18B.5, công cụ báo cáo `tools/report_{bcbic,detect_ablation,rgsn_internal}.py` (Phụ lục A, C). **v3.16 — 2026-12-22**: mã Đợt 20B của Phase 20 (ghi chú cài đặt ở cuối §20.4): `src/models/rgsn_caaf.py`, `configs/rgsn/`, `src.rgsn.{train_25d,eval_25d,export_bundle_v2}`, bundle `interface_version: 2` trong `app/backend`, notebook `16_colab_train_rgsn.ipynb` (Phụ lục A, B, C). **v3.15 — 2026-12-22**: thêm **Phase 19B — Chuẩn hóa kiến trúc `SCPM-Net` theo mã chính thức** (§19B.0–19B.3, `D4` bắt buộc, `D5` tùy chọn, `model.arch: cpmnet`) và sửa nhãn nguồn: luật trúng `max(r, 3 mm)` là `[A]`, `D2` không phải bản tái lập đầy đủ của Table 3; cổng parity Detector chỉ xét `ΔM_R` ở ô ứng viên (§15.4, `Z14`). **v3.14 — 2026-12-21**: thêm **Phase 18B — Tái hiện giao thức dữ liệu cắt dịch tâm (`BCBIC`) của bài tiền nhiệm [12] trên LUNA16** (§18B.0–18B.5, thí nghiệm độ nhạy, không thay bảng chính): đã kiểm chứng toàn văn [12] (1.186 lát × 10 bản cắt dịch tâm = 11.847 mẫu, train 9.847 / test 2.000, không nêu chia theo bệnh nhân; Table 2 của [12] trùng 4 dòng đầu Table 7 bài CAAF) và dấu vân tay nhóm kích thước `2.700 / 6.320 / 2.800` (dự án) so với `2.700 / 6.330 / 2.817` ([12]); khóa trước 7 giả định `W1–W7`, phạm vi **chỉ LUNA16** (không áp dụng LIDC-IDRI: [12] không dùng LIDC, số mẫu LIDC của bài CAAF không cho dấu vân tay BCBIC — bảng đếm theo số bác sĩ ở §18B.0), 2 cách chia B-rand / B-pat, ma trận 8 + 7 run và quy tắc đọc $\Delta_{leak}$; thêm dòng dự kiến `src.data.make_bcbic`, `tools/report_bcbic.py` (Phụ lục A) và `tests/test_bcbic.py` (Phụ lục C). **v3.13 — 2026-12-20**: đồng bộ đánh số lộ trình 6 giai đoạn cuối (`Phase 17 → Phase 22` theo `PLAN.md` v3.11–v3.12) và **khóa chính thức đặc tả kỹ thuật `Phase 20` (`§20.1–20.6`) — Đóng góp Kiến trúc Mới `RGSN-CAAFNet-2.5D` (*Radius-Guided Scale-Normalized 2.5D Fast-CAAF-ResUNet*)** trên cơ sở đồng thuận phản biện độc lập 2-AI (`Gemini 4 Carbon` × `Claude Opus 5.5`) và 3 phép đo thực nghiệm chỉ đọc trên tập nội bộ (`2.415` nốt LIDC + `406` lượt bắt trúng `val`, `0%` chạm NSCLC): hộp cắt vật lý chuẩn hóa tỷ lệ $L = \operatorname{clip}(5{,}0\,\hat{r},\; 24{,}0,\; 96{,}0)\text{ mm} \to 64\times 64$ từ CT gốc (trần Dice khứ hồi `99,91%`), kênh tiên nghiệm Gauss 3D mềm có sàn dương, mô hình nhiễu $(c, r)$ lúc train hiệu chuẩn từ phân bố sai số thật của Detector trên `val`, khung mạng `Fast-CAAF` (thay `PAM 64×64` bằng `SE` → nhanh hơn `2,7×`, giảm `34%` RAM), quy tắc siết trần lan truyền `2,0·r̂ + 4,0 mm` kết hợp bám thành phần liên thông chồng lấp 2D, và bậc thang kiểm định `A0 → A5` (+ 3 seed, `Wilcoxon + Holm`). **v3.12 — 2026-12-16**: cập nhật Phase 15 (`§15.1–15.4`, Phụ lục A/B/C) theo quyết định chủ dự án: (1) bỏ lượng tử hóa `uint8`, chuyển sang lưu thể tích 3D dạng **`vol_hu: int16`** (HU nguyên bản `1 HU`, `preproc_version = 2`, lưu kèm `hu_mean`/`hu_std`) và cấu hình `data.norm_mode ∈ {"zscore", "window"}` (mặc định `"zscore"` đúng nguyên văn §3.5 bài báo `SCPM-Net`); (2) tách độc lập hoàn toàn 3 thư mục `data/detect_3d/{luna16,lidc,nsclc}/` (không tái dùng chéo `../luna16/`, bỏ `--reuse-dir`, thêm `--qc-dir`); (3) bổ sung notebook **`02_colab_preprocess_detect.ipynb`** chạy toàn bộ tiền xử lý 3D ngay trên **Colab Pro CPU High-RAM (8 vCPU)** với dữ liệu thô & đầu ra trực tiếp trên Google Drive (hỗ trợ resume theo `meta/*.json`, retry Drive FUSE và `_AUTO_DISCONNECT`). **v3.11 — 2026-12-15**: thêm **Phase 15–18 (Chặng D) — Phát hiện nốt phổi tự động 3D (`SCPM-Net`) & Ghép nối 2 giai đoạn (`Detector → CAAF-ResUNet`)**: tiền xử lý 3D `1×1×1 mm³` + hộp bao phổi bảo toàn u sát màng phổi (`Z3, Z4`) + ánh xạ khứ hồi tọa độ 4 tầng (`Z8`) + khóa split 0% rò rỉ (`Z2`), mạng Baseline `SCPM-Net` cấu hình sâu qua YAML (`GroupNorm`, Top-$K=7$ Center-Points Matching, OHEM, Focal/Re-Focal, $L_{SIoU++}$ tách 3 miền hình cầu an toàn `fp32` `Z1, Z5, Z6`), xuất ONNX bundle + `registry_detect.yaml` tách biệt (`Z7, Z9`), tích hợp nút **"Quét gợi ý nốt (AI)"** 2 bước có bác sĩ duyệt (`Z10, Z11`), bộ đánh giá chuẩn hóa ghép nối `Auto Top-1` / `Assisted Top-K` (`Z12`), và quy trình cải tiến từng khối + thay nóng mô hình vào ứng dụng; bổ sung đầy đủ ma trận kiểm thử Phase 15–18 vào Phụ lục A, B, C. **v3.10 — 2026-12-09**: mã frontend Phase 12 (`app/frontend`, Next.js 16 App Router + TypeScript + pnpm): trình xem canvas, bộ công cụ chỉnh sửa, mở lại gói, nút nạp mặt nạ NIfTI rời (`segmentations/import`), i18n vi/en, client sinh từ `openapi.json`; 68 test vitest + 2 kịch bản Playwright §13.3 (4 test: kịch bản 1 × DICOM zip / NIfTI / MHD; chạy cục bộ với backend thử `tests/e2e/serve_backend.py`); sửa lỗi backend các endpoint nhị phân (`slices/{z}`, `slices/{z}/hu`, `export`, `export-package`) trả thân rỗng qua uvicorn do chép `content-length: 0` của `Response()` tạm. **v3.9 — 2026-12-09**: mã backend Phase 12 (`12.1`, `12.5`, `12.6` phía server): `app/backend/caafseg_api` (FastAPI, Pydantic v2, pydantic-settings, phiên trên đĩa + TTL trượt + `MAX_SESSIONS`, log JSON không PHI, `/metrics`), `caafseg.edit`, `caafseg.package`, `caafseg.nifti` (hàm ghi NIfTI duy nhất); chốt định dạng RLE, thêm `GET /api/v1/studies/{id}` (thông tin ca + gia hạn phiên) và header `X-Session-Expires-At` ở §12.2; `openapi.json` xuất tại `app/backend/`; Phụ lục C ghi các test P12 backend đã có. **v3.8 — 2026-12-09**: cổng parity của `src.export_bundle` (§11.2) nới `max|Δprob|` từ `1e-4` lên `1e-3`, giữ ≥ 99,99% pixel nhị phân trùng (`OPEN_ISSUES` Y20); Phụ lục A/B/C cập nhật cho mã Phase 11 (`src.export_bundle`, `caafseg.eval.click_eval`, notebook 13 và 20). **v3.7 — 2026-12-08**: mở rộng sản phẩm thành **công cụ phân đoạn & chỉnh sửa mặt nạ bảo toàn hình học** — 3 nguồn gốc mặt nạ (`ai`, `ai_edited`, `manual`), bộ công cụ vẽ (Brush/Eraser/Polygon, Undo/Redo), module số đo `caafseg.measure`, **gói kết quả CT + SEG** (`export-package` / `import-package`, `package.json` v1, `SHA256SUMS`) mở lại được trong 1 bước, nạp mặt nạ NIfTI rời; thêm `M9` (ký số gói) vào chặng C; điểm mù `Y13–Y18`. **v3.6 — 2026-12-08**: chia Phase 11–14 thành **3 chặng** — A (bản chạy được cục bộ + đánh giá lâm sàng, bắt buộc), B (triển khai từ GHCR + vòng đời mô hình, bắt buộc), C (mở rộng tùy chọn, không chặn cổng); tách cổng `CP-13` thành `CP-13A` / `CP-13B`. **v3.5 — 2026-12-08**: sửa Phase 11–14 theo phản biện của `Gemini 4 Neon` — backend 1 tiến trình (`uvicorn --workers 1`), `model-validate.yml` tách `https://` / `file://` và báo cáo thăng hạng lưu trong git, suy luận theo lô có trần RAM do attention N² của PAM, timeout proxy, chỉ xuất bundle cho danh sách rút gọn sau `CP-10`, thêm endpoint `reload-registry` vào bảng API. **v3.4 — 2026-12-08**: thêm **Phase 11–14** (lõi suy luận + model bundle + đánh giá click end-to-end, ứng dụng FastAPI + Next.js, DevOps Docker/compose/GitHub Actions/GHCR, vòng đời cập nhật mô hình; điểm mù `Y1–Y12` ở `OPEN_ISSUES.md` Mục I4). **v3.3 — 2026-12-08**: thêm **Phase 10 — Kiểm định lâm sàng ngoại viện trên NSCLC-Radiogenomics** (chỉ suy luận, không huấn luyện lại; tiêu chí chọn ca chốt trước khi chạy mô hình; điểm mù `X1–X8` trong `OPEN_ISSUES.md` Mục I3) và các dòng tương ứng ở Phụ lục A, C. **v3.2 — 2026-11-30** (chuẩn hóa trình quản lý môi trường **`uv 0.13.9`** trên Local SSD `E:`; cập nhật kiến trúc Hybrid HDD `D:` (>270 GB trống) → SSD `E:` (>70 GB trống, tổng đỉnh dự án ~4,4 GB) + Colab GPU `L4/T4`, chuẩn hóa `tqdm + ETA`, lấp đầy 9 điểm mù `N1–N9`, bổ sung `caaf_dice.yaml`, quy trình kiểm định chéo `Claude Opus 5.5 / Claude Sonnet 5.5 / Gemini 4 Carbon / Gemini 4 Neon / Gemini 4 Hydrogen / Sinh viên`) |

## Ký hiệu nguồn gốc thông số & Quy ước trục

- **`[P]`**: Lấy trực tiếp từ văn bản, công thức, bảng số hoặc hình vẽ của bài báo.
- **`[A]`**: Giả định kỹ thuật của nhóm phục dựng do bài báo không nêu rõ (bắt buộc công khai trong `README.md` và báo cáo Niên luận).
- **`[F]`**: Hiệu chỉnh lỗi chế bản, tự mâu thuẫn hoặc đứt gãy đạo hàm trong bài báo (kèm chứng minh tại `OPEN_ISSUES.md`).
- **Quy ước Tensor 2D**: `(B, C, H, W)` với `H = W = 64`. Mọi mặt nạ `mask`, xác suất `prob`, `logits` và bản đồ khoảng cách `dist` đều có shape `(B, 1, 64, 64)`.
- **Quy ước Volume 3D**: Mọi mảng ảnh CT và mặt nạ 3D ngay sau khi đọc đều chuẩn hóa về thứ tự trục **`(Z, Y, X)`** (lát cắt, hàng, cột) với `spacing = (spacing_z, spacing_y, spacing_x)` tính bằng `mm`. Không một hàm tiện ích nào được phép sửa mảng đầu vào tại chỗ (*no in-place mutation*).

---

## Tổng quan Kiến trúc Vận hành (Hybrid Local ↔ GitHub ↔ Google Drive ↔ Colab Pro)

Để tối ưu cho phần cứng thực tế của sinh viên (**CPU i3-1005G1, 20 GB RAM, 256 GB SSD tại `C:`/`E:`, 1 TB HDD 5200rpm tại `D:`**) và bảo toàn quỹ **160 Colab Pro Compute Units**, kiến trúc vận hành v3.0 tách biệt triệt để luồng **Mã nguồn**, **Tiền xử lý dữ liệu thô** và **Huấn luyện GPU**:

```mermaid
flowchart LR
    subgraph LOCAL["Máy Local Windows (0 Compute Units)"]
        SSD_REPO["Ổ SSD E:/.../MV_CAAFNet<br/>Mã nguồn, .venv (Py 3.12.10), pytest nhẹ<br/>CLAUDE sửa code, GEMINI kiểm toán"]
        HDD_RAW["Ổ HDD D:/GG_1/.../DATASET<br/>LUNA16 (111.6 GB, 3.588 tệp)<br/>LIDC-IDRI (121.7 GB, 267.852 tệp)"]
        SSD_TMP["Ổ SSD E:/.../data/{index,processed}<br/>Sinh .h5 nén gzip (~550 MB tổng 2 bộ)"]
        HDD_RAW -->|"Đọc tuần tự --workers 2"| SSD_TMP
    end

    GH["GitHub Private Repo<br/>NguyenMinhTri24072005/MV_CAAFNet"]
    SSD_REPO -->|"git push"| GH

    subgraph DRIVE["Google Drive (DRIVE_ROOT)"]
        D_IDX["data/index (~3 MB)"]
        D_H5["data/processed/{luna16,lidc}/*.h5<br/>+ manifest.json SHA-256 (~550 MB)"]
        D_EXP["experiments/<ds>/<run_name>/<br/>last.pt, best.pt, train_log.csv, eval_*"]
        D_REP["reports/ & figures/"]
    end

    SSD_TMP -->|"Upload 1 lần (~2-3 phút)"| D_IDX
    SSD_TMP -->|"Upload 1 lần (~2-3 phút)"| D_H5

    subgraph COLAB["Google Colab Pro (~21-26.5 / 160 Units)"]
        C_GPU["Colab GPU L4 / T4 (Standard RAM)<br/>Notebooks 10, 11, 12<br/>Copy .h5 về /content SSD -> Train -> Auto-Unassign"]
    end

    GH -->|"git clone/pull (GH_TOKEN)"| C_GPU
    D_H5 -->|"Copy 1 lần về /content/processed"| C_GPU
    C_GPU -->|"Ghi atomic qua /tmp"| D_EXP
    C_GPU -->|"Xuất bảng & hình"| D_REP
    D_REP -.->|"Tải về khi nghiệm thu Phase 9"| SSD_REPO
```

> **Lưu ý quan trọng về bản đồ đường dẫn (`configs/paths.yaml`)**: Kho mã nguồn trên ổ `E:` **không** đồng bộ tự động qua Google Drive Desktop. Mọi đường dẫn tham chiếu của Local, GitHub, Google Drive và ổ tạm `/content` của Colab đều được quy hoạch tập trung tại `configs/paths.yaml`.

---

## Phase 0 & Phase 0B — Môi trường, Cấu hình, Chuẩn `tqdm + ETA` & Cứng hóa Điểm mù `N1–N9`

### 0.1 Môi trường & Thư viện (`[Đã hoàn tất ở Phase 0]`)

| Nền tảng | Phiên bản Python & Công cụ | Tệp phụ thuộc | Vai trò vận hành |
|---|---|---|---|
| **Local Windows (SSD `E:`)** | **`3.12.10`** quản lý bởi **`uv 0.13.9`** (`.python-version`, `.venv`) | `requirements-local.txt` (`uv pip install -r requirements-local.txt`) | Viết mã, chạy `uv run pytest -q` (>300 tests), lập chỉ mục & tiền xử lý dữ liệu từ ổ `D:` sang `.h5` trên ổ `E:` (**0 Compute Units**). **Quy ước `uv`**: không tạo bảng `[project]` trùng lặp trong `pyproject.toml` để giữ `requirements-{local,colab}.txt` làm nguồn chuẩn duy nhất và giúp `uv run` khởi chạy offline tức thì trên `.venv`. |
| **Colab Pro GPU (`L4` / `T4`)** | Mặc định Colab (3.11/3.12) | `requirements-colab.txt` + `torch` có sẵn | Chạy `pytest` đầy đủ (cả 25+ bài test `torch`), Smoke test, Overfit, Huấn luyện (Phase 6–8), Đánh giá & Grad-CAM (Phase 9). |
| **Colab Pro CPU** *(Dự phòng)* | Mặc định Colab | `requirements-colab.txt` | Chỉ dùng cho `00_`/`01_` nếu muốn chạy tiền xử lý theo lô trên SSD `/content/` từ file zip trên Drive (§5.8). |

- **Tuyệt đối không dùng `pylidc` / `SQLAlchemy<2` / `numpy<2`**: Dữ liệu `LIDC-IDRI` là chuẩn **NCI IDC DICOM-SEG** (`CT_*/*.dcm` + `SEG_*/*.dcm`), đọc trực tiếp bằng `pydicom` và `SimpleITK`.
- **Tương thích PyTorch ≥ 2.1 (kể cả PyTorch 2.6+ trên Colab)**: Dùng `torch.amp.autocast(device_type=...)`, `torch.amp.GradScaler("cuda", ...)` và `torch.load(..., weights_only=False)` khi nạp checkpoint chứa trạng thái RNG và `cfg`.

### 0.2 Cấu trúc Kho mã nguồn chuẩn

```text
MV_CAAFNet/                                  # Trên ổ SSD E:\ (KHÔNG đồng bộ Drive Desktop)
├── .python-version                          # 3.12.10
├── .gitignore                               # .venv/, desktop.ini, /data/, /experiments/, *.pt, *.h5, *.npz
├── CLAUDE.md                                # Quy ước kỹ thuật cho Claude Code
├── README.md                                # Tài liệu tổng hợp, giả định [P]/[A]/[F] & kết quả phục dựng
├── requirements-local.txt                   # Không có torch
├── requirements-colab.txt                   # Không ghim cứng torch
├── configs/
│   ├── paths.yaml                           # Bản đồ đường dẫn Local / GitHub / Drive / Colab
│   ├── base.yaml                            # Siêu tham số gốc (§0.3.2)
│   ├── data.yaml                            # Siêu tham số tiền xử lý & chia tập (§0.3.4)
│   └── <11 config thực nghiệm>.yaml         # 10 config gốc + caaf_dice.yaml mới (§0.3.3)
├── docs/
│   ├── PDF/medicina-61-01126.pdf
│   ├── MARKDOWN/                            # Bản chuyển đổi bài báo & đối chiếu kiến trúc
│   └── PLANNING/{PLAN.md, SPECS.md, OPEN_ISSUES.md}
├── src/
│   ├── utils.py                             # Config kế thừa, CLI chung, progress helper, atomic ckpt
│   ├── models/                              # blocks, aspp, attention, aac, aaf, caaf_resunet, resunetpp
│   ├── losses/                              # dice, sobel, laplacian, hausdorff_edt, bal
│   ├── metrics.py                           # Confusion matrix & 5 độ đo theo patch
│   ├── data/                                # build_index, ct_utils, compute_edt, preprocess_*, make_splits, pack_h5, dataset
│   ├── train.py                             # Vòng lặp huấn luyện + rolling ETA + resume
│   ├── evaluate.py                          # Đánh giá xuất CSV [0,1], JSON %, preds.npz float16
│   ├── stats_test.py                        # Paired t-test hai phía + Wilcoxon
│   ├── report.py                            # Xuất tự động compare_table{5,6,7}.md, seed_variance.md, sensitivity.md
│   └── visualize.py                         # Figure 2, Figure 3, diffmap, gradcam, weights
├── notebooks/                               # 5 Notebook Colab Pro khớp 100% hợp đồng CLI Phụ lục A & B
├── tools/                                   # view_raw_samples.py, local_survey_and_prep.py
├── tests/                                   # 12+ tệp kiểm thử tự động (Phụ lục C)
└── reports/                                 # Bảng Markdown & hình ảnh kết quả
```

### 0.3 Hệ thống Cấu hình YAML (`configs/`)

#### 0.3.1 Quy tắc kế thừa & chống lỗi cấu hình
- Config con khai báo `base: base.yaml` và chỉ ghi các khóa khác biệt. `load_config` nạp đệ quy tệp cha rồi `deep_merge`, từ chối khóa trùng lặp trong cùng một mapping YAML, parse đúng ký hiệu khoa học (`1e-4` $\to$ `float`), và ném `KeyError` nếu `--set a.b.c=val` trỏ tới khóa không tồn tại.
- Mọi giá trị trong config đều gắn nhãn nguồn gốc `# [P]`, `# [A]`, hoặc `# [F]`.

#### 0.3.2 Đặc tả `configs/base.yaml` (Cập nhật v3.0 — Tích hợp `N2, N3, N4` & `progress_bar`)
```yaml
seed: 42                                   # [A]
dataset: null                              # gán từ CLI --dataset khi train và lưu vào config_resolved.yaml
model:
  name: caaf_resunet                       # caaf_resunet | resunetpp
  in_channels: 1                           # [P] CT 1 kênh
  channels: [32, 64, 128, 256]             # [P] §2.1: 64×64×32 … 8×8×256
  shortcut_kernel: 3                       # [A] N4: 3 (mặc định chống răng cưa stride=2) | 1 (chuẩn ResUNet++ gốc)
  upsample: convtranspose                  # [P] Figure 1: ConvTranspose2d(ch→ch, k=2, s=2 [A])
  aac:
    pool_size: 8                           # [P] Alg. 1, H'=W'=8
    qkv_bias: false                        # [A] Eq. 3 không có bias
  attention:
    pam_reduction: 8                       # [A] DANet: Q, K có C/8 kênh
    att_sigmoid: false                     # [A] N5: AttentionModule decoder không dùng sigmoid mặc định (theo Fig. 1)
  aspp:
    rates: [6, 12, 18]                     # [P]
    gap: false                             # [A] Figure 1 không vẽ GAP; để tùy chọn
  se_reduction: 8                          # [A] chỉ dùng cho resunetpp
aaf:
  mode: adaptive                           # pa | ca | static | adaptive (bỏ qua khi model.name=resunetpp)
  static_weights: [0.5, 0.5]               # [P] Exp. 2
loss:
  name: dice                               # dice | dice+sobel | dice+laplacian | dice+hausdorff
  lambda: 1.0                              # [P] Eq. 14 không có hệ số
  dice_eps: 1.0e-6                         # [A]
  sobel_eps: 1.0e-8                        # [A] ε trong căn bậc hai
  hausdorff_mode: bidir_soft               # [F] N2/A9: bidir_soft (đồng nhất Eq.33 nhị phân + có đạo hàm FN) | soft_pg_detach_gp | karimi_sq
  hausdorff_empty_value: 90.51             # [A] 64·√2, dùng khi P nhị phân rỗng
  bce_weight: 0.2                          # [F] P6-BUG1: neo đạo hàm logit BCEWithLogits chống bão hòa sigmoid, kìm quầng giãn ASPP & phá điểm dừng giả TP=0
  boundary_warmup_epochs: 5                # [F] P6-BUG1: tăng tuyến tính hệ số biên 0→1 trong 5 epoch đầu, từ epoch 5→100 bằng 1.0
data:
  patch_size: 64                           # [P]
  augment: false                           # [A] bài báo không nhắc augmentation
  num_workers: 2
train:
  epochs: 100                              # [P] Figure 2
  batch_size: 16                           # [A]
  optimizer:
    name: adamw                            # [P]
    lr: 1.0e-4                             # [P]
    weight_decay: 0.01                     # [A] mặc định PyTorch
    betas: [0.9, 0.999]                    # [A]
  scheduler:
    name: steplr                           # [P] steplr | plateau | cosine (N3: thêm plateau/cosine cho S6)
    step_size: 30                          # [P] (dùng khi steplr)
    gamma: 0.1                             # [P] (dùng khi steplr; hoặc factor=0.5, patience=8 khi plateau)
    patience: 8                            # [A] chỉ dùng khi scheduler.name == "plateau"
    factor: 0.5                            # [A] chỉ dùng khi scheduler.name == "plateau"
  amp: false                               # [A] bật trên T4 hoặc để tăng tốc
  grad_clip: null                          # [A]
  deterministic: false
  progress_bar: true                       # [A] bật thanh tiến trình batch gọn + ước lượng ETA
eval:
  threshold: 0.5                           # [A]
  ckpt: last                               # [A] bài báo không có tập val → báo cáo chính dùng last
```

#### 0.3.3 Mười một (11) config thực nghiệm (`configs/<name>.yaml`)

| # | Tệp | `model.name` | `aaf.mode` | `loss.name` | Mục đích thực nghiệm |
|---|---|---|---|---|---|
| 1 | `baseline_resunetpp.yaml` | `resunetpp` | — | `dice` | Table 7 (Baseline SE) |
| 2 | `pa_resunet.yaml` | `caaf_resunet` | `pa` | `dice` | Table 7 (Chỉ PAM) |
| 3 | `ca_resunet.yaml` | `caaf_resunet` | `ca` | `dice` | Table 7 (Chỉ CAM) |
| 4 | `pcam_dice.yaml` | `caaf_resunet` | `static` | `dice` | Table 7 (Trọng số tĩnh `0.5/0.5` + Dice) |
| 5 | **`caaf_dice.yaml`** *(Mới — `N1`)* | `caaf_resunet` | `adaptive` | `dice` | **Table 7 mở rộng**: Cô lập đóng góp thuần túy của `AAC` so với `pcam_dice` trên cùng hàm `Dice` |
| 6 | `pcam_sobel.yaml` | `caaf_resunet` | `static` | `dice+sobel` | Table 6 (Đối chứng không AAC) |
| 7 | `pcam_laplacian.yaml` | `caaf_resunet` | `static` | `dice+laplacian` | Table 6 (Đối chứng không AAC) |
| 8 | `pcam_hausdorff.yaml` | `caaf_resunet` | `static` | `dice+hausdorff` | Table 6 (Đối chứng không AAC) |
| 9 | `caaf_sobel.yaml` | `caaf_resunet` | `adaptive` | `dice+sobel` | Table 5, Table 6 |
| 10 | `caaf_laplacian.yaml` | `caaf_resunet` | `adaptive` | `dice+laplacian` | Table 5, Table 6 |
| 11 | `caaf_hausdorff.yaml` | `caaf_resunet` | `adaptive` | `dice+hausdorff` | Table 5, Table 6, Table 7 (Mô hình đề xuất chính) |

#### 0.3.4 Đặc tả `configs/data.yaml` (Cập nhật v3.0 — Tích hợp `N6, N7`)
```yaml
paths:
  lidc_raw: "/content/drive/MyDrive/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/MV_CAAFNet/data/raw/Extracted/LIDC-IDRI"
  luna16_raw: "/content/drive/MyDrive/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/MV_CAAFNet/data/raw/Extracted/LUNA16"
  index_dir: "/content/drive/MyDrive/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/MV_CAAFNet/data/index"
common:
  patch_size: 64
  hu_floor: -1000                # [A] cắt đáy HU (-3024/-2048 ngoài khung quét -> -1000)
  hu_window: [-1000, 400]        # [A] cửa sổ phổi; đối chiếu [-1000, 150] ở Phase 1 (B9)
  pad_value_hu: -1000            # [A] pad bằng giá trị không khí khi patch chạm biên ảnh
  resample_mm: null              # [A] null = giữ spacing gốc; 1.0 = đưa mặt phẳng trục về 1 mm/px (B10)
  resample_order: 1              # nội suy ảnh bậc 1; mask luôn bậc 0
  min_mask_area_px: 1            # [A] bỏ lát có diện tích mask < ngưỡng — chốt ở Phase 1 (B6)
  include_other_nodules: true    # [A] nốt đạt chuẩn khác lọt vào patch cũng gán nhãn 1 (B8)
  center_mode: "3d"              # [A] N6: "3d" (trọng tâm 3D cố định, mặc định) | "2d" (trọng tâm từng lát)
  center_jitter_px: 0            # [A] 0 = tâm cố định; 8 = jitter ±8 px cho S5 (Phase 8C)
  workers: 2                     # [A] 2 cho HDD 5200rpm local & Google Drive FUSE (tránh nghẽn seek/throttle)
  progress_bar: true             # [A] bật thanh tiến trình tqdm + ETA
  exclude_label_anomaly: true    # [F] P1-BUG1: loại bỏ 90 tệp thuật toán máy tính QIN CT challenge
lidc:
  clevel: 0.5                    # [A] đồng thuận >= max(1, ceil(clevel * n_readers))
  min_readers: 1                 # [A] chốt ở Phase 1
  min_diameter_mm: 0.0           # [F] N7: chốt ở Phase 1 — giữ trọn 2.651 cụm DICOM-SEG / 14.696 lát
  diameter_metric: "3d"          # [A] N7: "3d" (cầu tương đương) | "2d" (mặt cắt ngang lớn nhất)
luna16:
  annotations_csv: annotations.csv
  match_tolerance: radius        # khoảng cách tâm <= diameter_mm / 2
  clevel: 0.5
split:
  mode: patient                  # [A] patient (chuẩn, 0% rò rỉ) | slice (chỉ cho S1)
  seed: 2024                     # [A]
  test_patches: 1200             # [P] Table 4
  val_ratio: 0.1                 # [A] 10% số bệnh nhân còn lại sau khi tách test
```

### 0.4 Đặc tả Chuẩn hóa Thanh tiến trình (`tqdm`) & Ước lượng thời gian (`ETA`) toàn hệ thống (`[Phase 0B — CLAUDE]`)

Mọi tác vụ chạy kéo dài > 5 giây (trên cả Local lẫn Colab subprocess) **bắt buộc** phải hiển thị tiến độ và thời gian còn lại ước tính (ETA) mà **không làm bẩn tệp log lưu trữ (`train.log`)**:

1. **Hàm tiện ích trung tâm `progress_iter` & `format_eta` trong `src/utils.py`**:
   ```text
   progress_iter(iterable, *, total=None, desc="", unit="it", enabled=True, leave=True, mininterval=1.0):
     - Dùng `tqdm.auto.tqdm` với `dynamic_ncols=True`, `mininterval=mininterval`, `leave=leave`.
     - Khi chạy trong Colab qua `subprocess.run` (không phải TTY), `tqdm` mặc định vẫn xuất về `stderr` mỗi
       `mininterval` giây; đặt `mininterval=2.0` cho vòng lặp batch để không spam output notebook nhưng người dùng
       luôn thấy `%|████...| batch/total [elapsed<ETA, it/s]` cập nhật mỗi 2 giây!
   format_eta(seconds: float) -> str:
     - Đổi số giây sang chuỗi gọn dễ đọc: ví dụ `"42s"`, `"18p 05s"`, `"1g 24p"`.
   ```
2. **7 vị trí bắt buộc gắn `tqdm + ETA`**:
   - `src/data/build_index.py`: (1) Quét bệnh nhân LIDC (`desc="Index LIDC"`, `unit="BN"`); (2) Quét 888 tệp `.mhd` LUNA16 (`desc="Index LUNA16"`, `unit="scan"`).
   - `src/data/ct_utils.py::run_parallel`: Đã có `tqdm`, bổ sung hiển thị `postfix` số scan thành công / lỗi (`ok=..., err=...`).
   - `src/data/preprocess_lidc.py::merge_by_scan`: Gắn `progress_iter(dirs, desc="Gộp by_scan", unit="scan")` khi gộp hàng trăm thư mục `by_scan/*`.
   - `src/data/pack_h5.py`: (1) Gắn `progress_iter` khi tính `edt_from_mask` trên hàng chục nghìn patch (`desc=f"EDT {split}"`, `unit="patch"`); (2) Trong `copy_to_drive`, in dung lượng tệp (MB), thời gian chép và tốc độ `MB/s`.
   - `src/train.py`:
     - Trong `train_one_epoch` và `validate`: dùng `progress_iter(loader, desc=f"Ep {epoch}/{epochs} [train]", leave=False, mininterval=2.0, enabled=cfg["train"].get("progress_bar", True))`.
     - Cuối mỗi epoch, tính **trung bình trượt (EMA / cửa sổ 5 epoch gần nhất)** của thời gian 1 epoch $\bar{t}_{\text{ep}}$, suy ra `eta_sec = (epochs - epoch) * t_ep_avg` và ghi trực tiếp vào dòng `logger.info` cuối epoch:
       `epoch  12/100 | lr 1.00e-04 | train 0.6120 ... | val Dice 88.45% * | w1 0.271 | 11.2s | ETA còn 16p 25s`
   - `src/evaluate.py::predict`: Gắn `progress_iter(loader, desc=f"Eval {split}/{ckpt}", leave=False, mininterval=1.5)`.
   - `src/visualize.py::plot_gradcam`: Gắn `progress_iter` trên danh sách `(run_dir, patch_id)` (`desc=f"GradCAM {layer}"`, `unit="patch"`).

---

## Phase 1 — Khảo sát Dữ liệu & Lập chỉ mục (`src/data/build_index.py`)

- **Phân công**: `[SINH VIÊN]` chạy trên Local (`D:\` $\to$ `E:\`, `--workers 2`, **0 Compute Units**) $\to$ `[GEMINI]` kiểm toán tại Cổng **`CP-1`**.
- **Bố cục dữ liệu thô thực tế** (đã xác nhận qua `scan_report.txt`):
  - Local HDD `D:\GG_1\COMPUTER SCIENCE\NAM4_HK1_(2026-2027)\CT208E\DATASET\LIDC-IDRI`: **1.010** thư mục bệnh nhân (`1.018` CT scan, `267.852` tệp, `121,70 GB`), chuẩn NCI IDC DICOM-SEG (`CT_*/*.dcm` + `SEG_*/*.dcm`).
  - Local HDD `D:\GG_1\COMPUTER SCIENCE\NAM4_HK1_(2026-2027)\CT208E\DATASET\LUNA16`: `subset0..9` (**888** cặp `.mhd/.raw`, `3.588` tệp, `111,58 GB`) + `annotations.csv` (**1.186** nốt thuộc **601** scan dương tính).
- **Thuật toán `build_index.py`**: Chỉ đọc header (`stop_before_pixels=True` với 1 tệp `.dcm` đầu mỗi `CT_*` + toàn bộ `SEG_*/*.dcm`, và đọc tệp văn bản `.mhd`), xuất 4 tệp atomic vào `data/index/`: `ct_scans.csv`, `seg_index.csv`, `luna16_scans.csv`, `index_summary.json` (mọi đường dẫn trong CSV đều ở dạng tương đối POSIX nên chạy ở Local xong đẩy thẳng lên Google Drive dùng cho cả Colab không cần sửa).
- **Các phép đo bắt buộc ở Phase 1 để khóa các điểm mù `N1, N6, N7, B3–B17`**:
  1. Kiểm tra toàn vẹn: `n_ct_scans == 1018`, `luna16.n_scans == 888`, `luna16.n_annotations == 1186`, `n_seg_ref_not_in_patient_ct == 0`.
  2. **Giải trình `N1` trên LUNA16**: Đếm song song (a) tổng số lát có mask của các cụm khớp 1-1 `annotations.csv` (dự kiến ~6.000–7.200 lát) và (b) tổng số lát của toàn bộ cụm `SEG` trên 888 scan LUNA16.
  3. **Giải trình `N7` trên LIDC-IDRI**: Đếm số nốt và số lát ứng với `min_readers ∈ {1..4}` × `min_mask_area_px ∈ {1, 5, 10}` × `min_diameter_mm ∈ {0.0, 3.0}` (`3d` vs `2d`) để chọn cấu hình gần `15.128` mẫu nhất.
  4. **Kiểm chứng ánh xạ `B15` & `N6`**: Vẽ chồng biên mask đồng thuận lên ảnh `.mhd` cho 5 scan LUNA16 (bắt buộc gồm ca có `Direction != I` nếu có); đo độ lệch giữa trọng tâm `3d` và trọng tâm `2d` từng lát; vẽ histogram HU trong vùng nốt trên 50 scan mẫu (`B9`).

---

## Phase 2 — Hạ tầng dùng chung (`src/utils.py`, `tests/test_config.py`)

- **Trạng thái**: `[Đã hoàn tất & pass kiểm thử]` — Cần bổ sung `progress_iter` và `format_eta` (§0.4) ở Phase 0B (`[CLAUDE]`).
- **Quy tắc bất biến**: `src/utils.py` không được import `torch` ở mức module (chỉ lazy-import trong `seed_everything`, `save_checkpoint`, `load_checkpoint`) để toàn bộ `test_config.py` và `test_notebooks_contract.py` chạy tức thì trên máy Local.
- **Đặt tên run tất định (`make_run_name`)**: `{config_stem}_s{seed}` cho run chuẩn; tự động nối `__<tokens>` theo thứ tự cố định `(model, aaf, loss, lam, ep, bs, lr, wd, amp|noamp, aug|noaug, set-<sha1[:6]>)` khi có bất kỳ ghi đè siêu tham số nào khác với tệp config gốc.

---

## Phase 3 — Kiến trúc Mô hình (`src/models/`)

- **Trạng thái**: `[Đã hoàn tất mã nguồn]` — Cần bổ sung tham số `shortcut_kernel: int = 3` (`1 | 3`, mặc định `3` — điểm mù **`N4`**) trong `blocks.py` & `family_kwargs` ở Phase 0B (`[CLAUDE]`), sau đó chạy nghiệm thu 25+ bài test `torch` trên Colab GPU ở Phase 6 (`[SINH VIÊN]`).
- **Tóm tắt chính xác luồng xử lý của `ResUNetFamily` (`src/models/caaf_resunet.py`)**:
  - **Encoder**: `x1 = stem(x)` `(32×64×64)` $\to$ `w = aac(x1)` (nếu `adaptive`, shape `(B, 2)`, dùng chung cho cả 3 tầng AAF; trong đó **`w1` nhân `PAM`, `w2` nhân `CAM`** theo Eq. 12 & Table 5) $\to$ `a1 = enc_attn1(x1, w)` $\to$ `x2 = rcm1(a1, s=2)` `(64×32×32)` $\to$ `a2 = enc_attn2(x2, w)` $\to$ `x3 = rcm2(a2, s=2)` `(128×16×16)` $\to$ `a3 = enc_attn3(x3, w)` $\to$ `x4 = rcm3(a3, s=2)` `(256×8×8)`.
  - **Bridge**: `b = aspp_bridge(x4)` `(256×8×8)`, mỗi nhánh `Conv3×3(dilation=r, padding=r, bias=True) → ReLU → BN` đúng thứ tự Figure 1 (`r ∈ {6, 12, 18}`, `gap=False` mặc định).
  - **Decoder**: `AttentionModule` kiểu ResUNet++ (`[F] A3`), đường tắt (skip) lấy từ **`x3, x2, x1` trước khối AAF** (`[P]` Figure 1):
    `d = att1(enc=x3, dec=b) → cat([up1(d), x3]) → rcm_d1(s=1)` `(128×16×16)` $\to$ lặp tương tự với `x2` `(64×32×32)` và `x1` `(32×64×64)`.
  - **Head**: `logits = Conv1×1(32→1)(aspp_out(d))`, `prob = sigmoid(logits)`.
  - **An toàn số học AMP**: Mọi phép nhân ma trận năng lượng attention và `softmax` trong `PAM`, `CAM`, `AAC` đều bắt buộc chạy trong ngữ cảnh `torch.autocast(..., enabled=False)` ở **`fp32`** (`fp32_softmax_bmm`) để chống tràn số `fp16` tại $N = 4096$.

---

## Phase 4 — Hàm mất mát, EDT & Độ đo (`src/losses/`, `src/data/compute_edt.py`, `src/metrics.py`)

- **Trạng thái**: `[Đã hoàn tất mã nguồn]` — Chỉ cập nhật giá trị mặc định `loss.hausdorff_mode: bidir_soft` trong `configs/base.yaml` ở Phase 0B (`[CLAUDE]`).
- **Công thức thực thi chính xác (`BoundaryAwareLoss`, luôn tính ở `fp32` với `autocast(enabled=False)`)**:
  1. **Per-sample Soft Dice (`dice.py`)**: $L_{\text{Dice}} = \frac{1}{B}\sum_{b=1}^{B} \left(1 - \frac{2\sum P_b G_b + 10^{-6}}{\sum P_b + \sum G_b + 10^{-6}}\right)$.
  2. **Sobel Edge Loss (`sobel.py`)**: $M(X) = \sqrt{(S_x * X)^2 + (S_y * X)^2 + 10^{-8}}$, $L_{\text{Sobel}} = \mathrm{mean}(|M(P) - M(G)|)$ (`[A] A6`).
  3. **Laplacian Edge Loss (`laplacian.py`)**: $L_{\text{Lap}} = \mathrm{mean}(|K * P - K * G|)$ với $K = [[0,1,0],[1,-4,1],[0,1,0]]$.
  4. **Hausdorff-EDT Loss (`hausdorff_edt.py`, điểm mù `N2 / A9`)**:
     - $D_G = \mathrm{EDT}(1 - G)$ tính sẵn trong `.h5`; $D_P = \mathrm{EDT}(1 - \mathbb{I}[P_{\text{detach}} > 0.5])$ tính trên CPU từng mẫu, nếu $P_b$ rỗng gán hằng `empty_value = 90.51` ($64\sqrt{2}$).
     - Chiều $P \to G$ (phạt FP): $d_{PG}^{(b)} = \frac{\sum P_b \cdot D_G^{(b)}}{\sum P_b + 10^{-6}}$.
     - Chiều $G \to P$ ở chế độ chuẩn **`bidir_soft`** (phạt FN khả vi, đồng nhất 100% với Eq. 33 trên mặt nạ nhị phân):
       $$d_{GP}^{(b)} = \frac{\sum G_b \cdot (1 - P_b) \cdot D_P^{(b)}}{\sum G_b + 10^{-6}}, \qquad L_{\text{Hausdorff}} = \frac{1}{B}\sum_{b=1}^{B}\left(d_{PG}^{(b)} + d_{GP}^{(b)}\right)$$
     - Vẫn hỗ trợ `soft_pg_detach_gp` ($d_{GP}$ không nhân $(1-P)$, hằng theo $P$) và `karimi_sq` ($\mathrm{mean}((P-G)^2(D_G+D_P))$) để chạy đối chứng `S3`.
     - Luôn trả kèm từ điển chẩn đoán `{"d_pg", "d_gp", "empty_pred_frac"}` để ghi vào `train_log.csv` (pha train: cột `d_pg`, `d_gp`, `empty_pred_frac`; pha val: `val_d_pg`, `val_d_gp`).
  5. **Độ đo (`src/metrics.py`)**: Tính theo từng patch ở ngưỡng `0.5`; `per_patch_metrics.csv` lưu thang `[0, 1]`; `results.json` và bảng báo cáo lưu thang **`%` (`× 100`)** với độ lệch chuẩn mẫu `ddof=1`.

---

## Phase 5 — Tiền xử lý, Chia tập, Đóng gói HDF5 & Chiến lược Hybrid (`src/data/`)

### 5.1–5.6 Quy trình xử lý chuẩn (`ct_utils.py`, `preprocess_lidc.py`, `preprocess_luna16.py`, `make_splits.py`, `pack_h5.py`, `dataset.py`)

1. **`preprocess_lidc.py` & `preprocess_luna16.py`** (cập nhật **`N6, N7`** ở Phase 0B):
   - Lưu kết quả trung gian từng ca tại `<out_dir>/by_scan/<series_uid>/{patches.npz, meta.csv, summary.json, _DONE}` (tự động bỏ qua ca đã có `_DONE` khi chạy lại; lỗi từng ca ghi vào `errors.csv` không làm dừng tiến trình).
   - **Tâm cắt patch (`common.center_mode`)**: Mặc định `"3d"` lấy `(cy0, cx0) = round(center_of_mass(cmask_3d))` cố định cho mọi lát của nốt đó; nếu `"2d"` lấy `round(center_of_mass(cmask_3d[z]))` riêng từng lát.
   - **Lọc đường kính LIDC (`lidc.diameter_metric`)**: Nếu `"3d"` lọc theo `diam_3d_mm >= min_diameter_mm`; nếu `"2d"` lọc theo `diam_2d_max_mm >= min_diameter_mm`.
   - **LUNA16 siêu tốc**: Đọc CT từ `.mhd/.raw` (chỉ mở 601 scan dương tính, đánh dấu `_DONE` tức thì cho 287 scan âm tính) + ánh xạ `SEG_*.dcm` qua `TransformPhysicalPointToContinuousIndex` / `world_to_voxel_batch` + khớp 1-1 tham lam với `annotations.csv` trong bán kính `diameter_mm / 2`, xuất `match_report.csv`.
2. **`make_splits.py`**:
   - Chế độ chuẩn `mode = "patient"`: Hoán vị bệnh nhân tất định (`seed=2024`), lấy đủ đúng **`1.200` patch cho tập `test`**; nếu bệnh nhân ranh giới dư patch thì đưa phần dư vào `dropped` để đảm bảo **0% rò rỉ bệnh nhân tuyệt đối** (`train ∩ val = train ∩ test = val ∩ test = ∅`). Phần bệnh nhân còn lại tách `10%` làm `val` và `90%` làm `train`.
3. **`pack_h5.py`**:
   - Ghi `{train,val,test}.h5` (sắp xếp tăng dần theo `patch_id`, nén `gzip` mức `4`) gồm `image` `float32 [0,1]`, `mask` `uint8 {0,1}`, `dist` `float32` (EDT tính sẵn), kèm `patches.csv`, `<ds>.json` và `manifest.json` chứa mã băm **SHA-256** của từng tệp.
4. **`dataset.py` (`H5SegDataset` & `make_loaders` — cập nhật bảo vệ `N8`)**:
   - Nạp trọn tệp `.h5` vào RAM một lần (~0,2–0,35 GB/tệp); khi `augment=True` áp phép biến đổi nhóm đẳng cự vuông `D4` tất định theo `(seed, epoch, index)` đồng bộ trên `(image, mask, dist)`.
   - **Chốt chặn `BatchNorm2d` (`N8`)**: Với `split == "train"`, đặt `drop_last = (len(ds) > batch_size and len(ds) % batch_size == 1)` để không bao giờ xuất hiện batch kích thước `1` làm sập hoặc nhiễu `BatchNorm2d`; với `val` và `test` luôn giữ `drop_last = False`.

### 5.7–5.8 Hai đường vận hành Tiền xử lý (Giải quyết triệt để điểm mù `N9`)

- **Đường A — Khuyến nghị chính: Chạy trực tiếp trên Máy Local (`0,0 Compute Units`)**:
  ```powershell
  # Bước 1: Lập chỉ mục (~5 phút trên HDD D:\ với 2 luồng, chạy qua uv)
  uv run python -m src.data.build_index `
    --lidc-dir "D:/GG_1/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/DATASET/LIDC-IDRI" `
    --luna16-dir "D:/GG_1/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/DATASET/LUNA16" `
    --out-dir data/index --workers 2

  # Bước 2: Tiền xử lý + Chia tập + Đóng gói LUNA16 (~25-35 phút, xuất ~180 MB trên SSD E:\)
  uv run python -m src.data.preprocess_luna16 `
    --raw-dir "D:/GG_1/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/DATASET/LUNA16" `
    --lidc-dir "D:/GG_1/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/DATASET/LIDC-IDRI" `
    --index-dir data/index --out-dir data/interim/luna16 --config configs/data.yaml --workers 2
  uv run python -m src.data.make_splits --index data/interim/luna16/patches.csv --out data/splits/luna16.json --config configs/data.yaml
  uv run python -m src.data.pack_h5 --interim-dir data/interim/luna16 --splits data/splits/luna16.json --out-dir data/processed/luna16 --config configs/data.yaml
  ```
  Sau khi kiểm tra `verify_manifest("data/processed/luna16") == {}`, upload thư mục gọn nhẹ `data/processed/luna16/` (~180–200 MB) và `data/index/` (~15 MB) lên Google Drive `DRIVE_ROOT/data/`. Thực hiện tương tự cho `preprocess_lidc` (~350 MB `.h5`) ở Phase 5B.
  - **Định mức dung lượng trên SSD `E:\` (> 70 GB trống)**: Tổng dung lượng đỉnh của toàn bộ dự án trên `E:\` (`data/index` ~15 MB + `data/interim/{luna16,lidc}` ~470 MB + `data/processed/{luna16,lidc}` ~550 MB + `processed_s1/s5` ~350 MB + bản sao lưu toàn bộ 25 run `experiments/` & `reports/` ~3,0 GB) chỉ chiếm **~4,4 GB (~6,3% dung lượng trống)**. Do đó **giữ nguyên `data/interim/` trên SSD `E:\`** (không xóa) để khi cần tạo biến thể `S1/S5` hoặc đổi cửa sổ HU chỉ tốn ~15 giây chạy lại `pack_h5`.
- **Đường B — Dự phòng trên Colab CPU (Không giải nén 267k tệp ra Drive!)**:
  - Nếu dùng Colab CPU cho LIDC-IDRI mà chưa giải nén trên Drive: dùng `7z` giải nén từ file zip trên Drive thẳng vào ổ **NVMe cục bộ `/content/raw_lidc`** theo 2 đợt (`LIDC-IDRI-0001..0500` rồi xóa, giải nén tiếp `0501..1012`), chạy `preprocess_lidc` ghi `by_scan` lên `DRIVE_ROOT/data/interim/lidc` rồi `pack_h5` trên `/content/processed_tmp/lidc` và `--copy-to-drive-dir`.

---

## Phase 6, 7 & 8 — Huấn luyện, Đánh giá & Cơ chế Bảo vệ Compute Units (`src/train.py`, `src/evaluate.py`)

- **Phân công**: `[CLAUDE]` hoàn thiện nâng cấp `scheduler` & `tqdm + ETA` ở Phase 0B $\to$ `[SINH VIÊN]` vận hành trên **Colab GPU `L4` (hoặc `T4 + --amp`) Standard RAM** $\to$ `[GEMINI]` kiểm toán tại **`CP-6`** và **`CP-7`**.
- **Hỗ trợ đa bộ lập lịch LR (`N3`) trong `src/train.py`**:
  - `steplr` (mặc định `[P]`): `StepLR(optimizer, step_size=int(sch_cfg["step_size"]), gamma=float(sch_cfg["gamma"]))`, gọi `scheduler.step()` cuối mỗi epoch.
  - `plateau` (cho `S6`): `ReduceLROnPlateau(optimizer, mode="min", factor=float(sch_cfg.get("factor", 0.5)), patience=int(sch_cfg.get("patience", 8)))`, gọi `scheduler.step(val_loss)` cuối mỗi epoch.
  - `cosine`: `CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)`, gọi `scheduler.step()` cuối mỗi epoch.
- **Log huấn luyện & đánh giá mở rộng (`[CLAUDE]`, sau `CP-7`, trước tag `v3.3-phase8-freeze`; chỉ thêm log, không đổi số học)**:
  - `BoundaryAwareLoss` trả thêm `boundary_term = λ·boundary_scale·boundary` và `bce_term = bce_weight·bce` để `total = dice + boundary_term + bce_term`.
  - `train_log.csv` giữ nguyên 13 cột gốc (đúng thứ tự, log cũ là tiền tố hợp lệ) và nối thêm 16 cột: `train_bce_loss`, `train_boundary_scale`, `train_boundary_term`, `train_bce_term`, `val_dice_loss`, `val_boundary_loss`, `val_bce_loss`, `val_d_pg`, `val_d_gp`, `val_iou`, `val_sensitivity`, `val_specificity`, `val_miss_rate`, `val_dice_global` ($2\Sigma TP / (2\Sigma TP + \Sigma FP + \Sigma FN)$), `val_pred_gt_ratio` ($\Sigma$pred$/\Sigma$GT), `val_empty_pred_frac`. Metric val thang `[0, 1]`; `val_dice` (trung bình theo patch) vẫn là tiêu chí chọn `best.pt`.
  - `train.log` in 2 dòng mỗi epoch: `train total = dice + bnd×(λ·s) (đóng góp) + bce×α (đóng góp) [d_pg, d_gp] | rỗng | w1 w2 | giây | ETA` và `val total = … | Dice (gộp) | IoU | Sens | Spec | Miss | Pred/GT | rỗng`.
  - `evaluate.py`: `results.json` thêm khối `summary` (`dice_global`, `dice_patient_mean`, `n_patients`, `pred_gt_ratio`, `empty_pred`, `empty_pred_pct`, `fp_per_patch`, `fn_per_patch`, `dice_lt_50`) và khối `loss` (thành phần loss trên tập đánh giá, `boundary_scale = 1`); console in thêm 2 dòng tương ứng. Không thêm cờ CLI nào.
- **Cơ chế chống đốt Compute Units nhàn rỗi trên Colab (`notebooks/10_colab_train.ipynb`)**:
  - Sau khi vòng lặp `RUN_QUEUE` hoàn tất (hoặc trong khối `finally` tùy chọn ở cell cuối), gọi `drive.flush_and_unmount()` để đảm bảo 100% dữ liệu `last.pt`/`best.pt`/`train_log.csv` đã đồng bộ xuống Google Drive vật lý, sau đó gọi `google.colab.runtime.unassign()` để trả máy ảo GPU ngay lập tức.

---

## Phase 9 — Kiểm định Thống kê, Bảng Báo cáo & Trực quan hóa (`src/stats_test.py`, `src/report.py`, `src/visualize.py`)

- **Cập nhật `src/report.py` ở Phase 0B (`[CLAUDE]`)**:
  - Mở rộng `T7_CONFIGS = ("baseline_resunetpp", "pa_resunet", "ca_resunet", "pcam_dice", "caaf_dice", "caaf_hausdorff")` để bảng `compare_table7.md` hiển thị liền mạch bước chuyển từ `pcam_dice` $\to$ `caaf_dice` (hiệu quả thuần của `AAC`) $\to$ `caaf_hausdorff` (hiệu quả cộng hưởng của `Hausdorff-EDT`).Với `caaf_dice`, cột `Bài báo` hiển thị `—` (do bài báo gốc bỏ trống cấu hình này).
- **Trực quan hóa (`src/visualize.py`)**:
  - Xuất đầy đủ 5 nhóm hình chất lượng cao (150–300 DPI): `loss` (Figure 2), `dotplot` (Figure 3, đánh dấu đỏ các patch `Dice < 80%`), `diffmap` (Table 11–13 với mã màu chuẩn bài báo: TP lục, TN lam, FP đỏ, FN vàng), `gradcam` (trên cả 3 tầng `aaf1, aaf2, aaf3`), và `weights` (phân bố trọng số động `w1, w2` của `AAC` trên 1.200 ca test).

---

## Phase 10 — Kiểm định Lâm sàng Ngoại viện trên NSCLC-Radiogenomics (`tools/download_external_nsclc.py`, `src/data/preprocess_nsclc.py`, `src/evaluate_external.py`, `src/external_report.py`)

> **Mục tiêu**: đo khả năng tổng quát hóa của các mô hình **đã huấn luyện và đã ký ở `CP-9`** sang một tập CT lâm sàng độc lập (khác collection, khác bệnh viện, khối u ung thư phổi không tế bào nhỏ thay vì nốt sàng lọc). Đây là phần **mở rộng ngoài bài báo**, không thay đổi bất kỳ con số nào của Table 5–7.

### 10.0 Nguyên tắc bất biến

1. **Chỉ suy luận (inference-only)**: không huấn luyện lại, không tinh chỉnh, không hiệu chỉnh xác suất, không đổi ngưỡng (`eval.threshold = 0.5`), không chọn checkpoint/mô hình dựa trên kết quả NSCLC. Checkpoint mặc định `last` (đúng quy ước Table 5–7).
2. **Tiêu chí chọn ca chốt trước khi chạy mô hình** (§10.1) và được niêm phong bằng SHA-256 của `nsclc_selected.csv`. Mọi thay đổi tiêu chí sau khi đã có kết quả phải ghi thành phân tích phụ, không thay phân tích chính.
3. **Tôn trọng code freeze `v3.3-phase8-freeze`**: Phase 10 chỉ **thêm tệp mới** và gọi lại hàm có sẵn; không sửa `src/models`, `src/losses`, `src/data/{ct_utils,preprocess_lidc,pack_h5,dataset}.py`, `src/train.py`, `src/evaluate.py`, `src/metrics.py`, `configs/`. Nếu bắt buộc phải sửa một tệp đóng băng (ví dụ `pack_h5` không chấp nhận split rỗng) thì dừng lại và hỏi chủ dự án trước.
4. **Không ghi đè kết quả đã ký**: mọi đầu ra đánh giá ngoại viện nằm trong thư mục riêng `eval_ext-nsclc_<ckpt>/` của từng run và `reports/external/`, không bao giờ ghi vào `eval_test_*`.
5. **Đơn vị thống kê là bệnh nhân** (mỗi bệnh nhân đúng 1 khối u, trung bình ~16 lát/khối u); thống kê theo patch chỉ để tham khảo.

### 10.1 Thu thập & chọn ca (`tools/download_external_nsclc.py` — **đã hoàn tất 2026-12-08**)

- **Nguồn**: NCI Imaging Data Commons (`idc-index`, chỉ mục **v25**), collection `nsclc_radiogenomics`; tải bằng `s5cmd` qua `uv run --with idc-index python tools/download_external_nsclc.py [--estimate-only | --dry-run]` (`idc-index` không nằm trong `requirements-local.txt`).
- **Ground truth**: chỉ dùng mặt nạ khối u gốc của collection (`ePAD Generated DSO*`, `3D Slicer segmentation result`), chọn qua `seg_index` của IDC: `AlgorithmType` không chứa `AUTOMATIC`, `total_segments == 1`, chuỗi tham chiếu có `Modality = CT` → **144 SEG / 144 BN, toàn bộ thuộc nhóm `R01` (Stanford)**. Loại 371 SEG AIMI (AI tự động, hoặc 2 segment phổi + u, hoặc vẽ trên PET).
- **Tiêu chí chọn ca (chốt trước khi chạy mô hình)**:

| # | Tiêu chí | Căn cứ | Còn lại (BN) |
|---|---|---|---|
| C0 | Có SEG khối u do người vẽ trên CT | Ground truth hợp lệ | 144 |
| C1 | Đọc được mặt nạ 1 segment, không rỗng | Tránh gộp nhãn phổi + u | 144 |
| C2 | `SliceThickness` và khoảng cách lát ≤ 2,5 mm, thể tích đều lát (`volume_geometry_index`) | Khớp tiêu chí chọn scan của LUNA16 | 139 |
| C3 | ≥ 3 lát dương tính | Đủ lát để tổng hợp theo bệnh nhân | 139 |
| C4 | Đường kính 2D tương đương (lát có diện tích lớn nhất) ≤ 30 mm | Ranh giới lâm sàng nodule/mass; sát cận trên LUNA16 (train ≤ 27,4 mm, test ≤ 32,3 mm) | 83 |
| C5 | Mặt nạ lọt khung `64×64` cắt quanh trọng tâm 3D cố định, lề ≥ 5 px mỗi phía | Đúng hình học patch (`center_mode: 3d`, spacing gốc) | **66** |
| C6 | Lấy **toàn bộ** bệnh nhân đạt (`--max-patients 0`), không lấy mẫu | Tối đa cỡ mẫu, tránh chọn lọc | **66** |

- **Tập đã chọn**: 66 BN / 66 chuỗi CT / **1.073 lát dương tính**; đường kính 10,1–29,0 mm (`[10,15)`: 18, `[15,20)`: 17, `[20,30]`: 31); pixel spacing 0,62–0,98 mm; độ dày lát 0,625 (3) / 1,0 (9) / 1,25 (47) / 2,5 mm (7); kernel `LUNG` 32, `STANDARD` 16, `B45f` 7, `BONEPLUS` 5, `BONE` 4, `B50f` 1, `B31f` 1; có ghi thuốc cản quang ở 32/66 chuỗi (34 chuỗi để trống = **không rõ**, không phải "không tiêm"); dung lượng CT 9,12 GB, đã đối chiếu đủ 66/66 chuỗi khớp `instanceCount` của IDC.
- **Vị trí**: `data/NSCLC-Radiogenomics/{CT,SEG}/<PatientID>__<SeriesInstanceUID>/*.dcm` trên SSD `E:\` (thư mục `data/` không theo dõi bởi git), kèm `nsclc_seg_survey.csv` (144 SEG) và `nsclc_selected.csv` (66 ca, có cột `ct_*` để phân tầng).
- **Niêm phong**: SHA-256 `nsclc_selected.csv` = `833ab5249f8121ca8db98b851e902199784102f411483d33ce0722e1bc436307`; `nsclc_seg_survey.csv` = `d41b17235a5dc6f92048b10f0b875898af6d2304717344ac56d482b4d2cbe261`.

### 10.2 Tiền xử lý (`src/data/preprocess_nsclc.py` — tệp mới, chạy Local)

- **CLI**: `--raw-dir` (mặc định `data/NSCLC-Radiogenomics`), `--selected` (mặc định `<raw-dir>/nsclc_selected.csv`), `--out-dir` (bắt buộc, ví dụ `data/interim/nsclc`), `--config` (`configs/data.yaml`), `--workers`, `--limit`.
- **Kiểm tra niêm phong**: tính SHA-256 của `--selected` và ghi vào `preprocess_summary.json`; cảnh báo rõ nếu khác giá trị ở §10.1.
- **Đọc dữ liệu**: dùng lại `preprocess_lidc.read_ct_series` (CT DICOM → HU, `(Z, Y, X)`, spacing, IPP/IOP) và `read_seg_frames` + ánh xạ frame SEG → chỉ số lát CT như LIDC (theo vị trí/tham chiếu, kiểm tra IOP như `P1-BUG2`); mỗi ca có **1 người vẽ** nên mặt nạ dùng trực tiếp, không bước đồng thuận.
- **Cắt patch**: dùng lại `extract_scan_patches` / `ct_utils.crop_patch` với **nguyên khối `common` của `configs/data.yaml`** (`patch_size 64`, `hu_floor -1000`, `pad_value_hu -1000`, `resample_mm null`, `min_mask_area_px 1`, `center_mode "3d"`, `center_jitter_px 0`). `patch_id = <PatientID>_s00_n00_zNNN`, `patient_id = <PatientID>`; `patches.csv` thêm các cột `ct_*` và `diameter_mm` (= `diameter_2d_mm` của khảo sát).
- **Đầu ra**: cùng định dạng interim như LUNA16/LIDC (`by_scan/<series_uid>/{patches.npz, meta.csv, summary.json, _DONE}`, `patches_hu.npy`, `masks.npy`, `patches.csv`, `errors.csv`, `preprocess_summary.json`), resume theo `_DONE`.
- **Kiểm tra bắt buộc** (in ra và ghi vào `preprocess_summary.json`):
  1. Số patch = **1.073** (= tổng `n_slices` của `nsclc_selected.csv`) và đủ 66 BN; `errors.csv` rỗng.
  2. Với mọi patch, diện tích mặt nạ trong patch = diện tích mặt nạ trên lát gốc (không bị cắt cụt, nhờ C5).
  3. Đường kính 2D đo lại từ mặt nạ đã ánh xạ khớp `diameter_2d_mm` của khảo sát (sai lệch ≤ 0,1 mm).
  4. Không mặt nạ rỗng; HU nằm trong `[-1000, ~3000]`.
- **Kiểm tra trực quan**: vẽ chồng mặt nạ lên CT cho ≥ 10 ca (gồm ca nhỏ nhất, lớn nhất, kernel `BONE`, Siemens) để xác nhận SEG nằm đúng lát/đúng vị trí (`tools/view_raw_samples.py` hoặc hình `.png` riêng trong `reports/external/qc/`).

### 10.3 Đóng gói (`data/processed/nsclc/test.h5`)

- `preprocess_nsclc` ghi thêm `data/splits/nsclc.json` với **toàn bộ 1.073 `patch_id` ở `test`**, `train`/`val`/`dropped` rỗng (không dùng `make_splits`).
- Chạy `pack_h5` **không sửa** (đã đọc mã: `_create` ghi dataset rỗng khi `len(data) == 0`, nên split `train`/`val` rỗng không cần sửa tệp đóng băng; vẫn phải xác nhận khi chạy thật): `uv run python -m src.data.pack_h5 --interim-dir data/interim/nsclc --splits data/splits/nsclc.json --out-dir data/processed/nsclc --config configs/data.yaml` → `test.h5` (`image`, `mask`, `dist`, `patch_id`, `patient_id`, `area_px`, `diameter_mm`, `touches_border`) + `manifest.json`. Nếu `pack_h5` lỗi với split rỗng: dừng và hỏi (xem §10.0.3), không tự sửa tệp đóng băng.
- **Kiểm tra độc lập dữ liệu**: 0 `SeriesInstanceUID` trùng với `data/index/ct_scans.csv` (LIDC-IDRI, cũng bao trùm LUNA16) và 0 `PatientID` trùng; `verify_manifest("data/processed/nsclc") == {}`. Upload `data/processed/nsclc/` lên `DRIVE_ROOT/data/processed/nsclc/`.

### 10.4 Đánh giá ngoại viện (`src/evaluate_external.py` — tệp mới, chạy Colab `L4`)

- **CLI**: `--run-dir` (bắt buộc), `--data-dir` (mặc định `data/processed`), `--ext-dataset` (`nsclc`), `--ckpt` (`last`/`best`, mặc định theo `eval.ckpt`), `--batch-size`, `--save-preds`/`--no-save-preds`. **Không có `--threshold`** (luôn dùng `eval.threshold` của run, §10.0.1).
- **Cài đặt**: gọi lại nguyên `evaluate.predict`, `evaluate.per_patch_table`, `evaluate.write_eval_outputs`, `build_model`, `BoundaryAwareLoss` (scale 1,0) như `evaluate_run`, chỉ khác nguồn dữ liệu `<data-dir>/<ext-dataset>/test.h5` và thư mục ghi **`<run-dir>/eval_ext-<ext-dataset>_<ckpt>/`** (`per_patch_metrics.csv`, `results.json` có `meta.dataset = "nsclc"`, `meta.train_dataset = <dataset của run>`, `preds.npz`). Từ chối chạy nếu thư mục đích trùng `eval_test_*` hoặc `eval_val_*`.
- **Danh sách run (phân tích chính)**: 16 run seed 42 của Table 5–7 — 8 run `experiments/luna16/*_s42` và 8 run `experiments/lidc/*_s42` (`baseline_resunetpp`, `pa_resunet`, `ca_resunet`, `pcam_dice`, `caaf_dice`, `caaf_sobel`, `caaf_laplacian`, `caaf_hausdorff`), `ckpt = last`.
- **Phân tích phụ (tùy chọn, ghi rõ là khám phá)**:
  - `luna16/caaf_hausdorff_s42__imp-karimi-aug-cos` (gói cải tiến D4 augmentation + `karimi_sq` + cosine của Phase 8C): kiểm tra gói cải tiến có giúp tổng quát hóa sang bệnh viện ngoài hay không. Vì gói này được chọn sau khi đã xem kết quả nội bộ, nó **không** thay thế H1.
  - `luna16/caaf_hausdorff_s42__s3-lam-0.2`, `luna16/caaf_hausdorff_s42__s3-karimi-sq` (độ nhạy `S3`).
  - `luna16/caaf_hausdorff_s7`, `luna16/caaf_hausdorff_s123` (độ biến thiên seed) và `ckpt = best` cho 16 run chính.
  - Không dùng run `__s1-slice` (huấn luyện trên split có rò rỉ bệnh nhân). Không dùng phân tích phụ để thay kết luận chính.
- **Tổng số run cần suy luận**: 16 (chính) + 5 (phụ, `last`) + 16 (phụ, `best`) = tối đa 37 lượt, mỗi lượt 1.073 patch (~vài giây trên L4).
- **Notebook**: bổ sung khối tham số + vòng lặp `evaluate_external` vào `notebooks/11_colab_evaluate.ipynb` (đủ 100% CLI ở Phụ lục A) và cập nhật `tests/test_notebooks_contract.py` cho script mới.

### 10.5 Phân tích & báo cáo (`src/external_report.py` — tệp mới, phân tích hậu kỳ, chạy Local không cần torch)

- **CLI**: `--exp-root` (`experiments`), `--ext-dataset` (`nsclc`), `--ckpt` (`last`), `--seed` (`42`), `--selected` (`data/NSCLC-Radiogenomics/nsclc_selected.csv`), `--n-boot` (`10000`), `--boot-seed` (`2024`), `--out-dir` (`reports/external`).
- **Bảng chính `reports/external/nsclc_table.md`** (mỗi mô hình × mỗi tập huấn luyện): Dice theo bệnh nhân (trung bình các patch của bệnh nhân, rồi trung bình 66 BN) **kèm KTC 95% bootstrap theo bệnh nhân** (`n_boot`, `boot_seed` cố định); Dice/IoU/Sensitivity theo patch (mean ± std); Dice gộp (`dice_global`); `Pred/GT`; tỷ lệ dự đoán rỗng; **Δ so với test nội bộ** của cùng run (`eval_test_<ckpt>/results.json`, cùng định nghĩa Dice theo bệnh nhân).
- **So sánh ghép cặp theo bệnh nhân (`n = 66`)**, Wilcoxon signed-rank (chính) + paired t-test, xuất `reports/external/stats/*.json`:
  - **Giả thuyết chính H1** (khai báo trước): `caaf_hausdorff` vs `baseline_resunetpp`, riêng cho mô hình huấn luyện trên LUNA16 và trên LIDC-IDRI (2 kiểm định, hiệu chỉnh Holm).
  - **Phụ** (Holm trong nhóm): `caaf_dice` vs `pcam_dice` (đóng góp `AAC`), `caaf_hausdorff` vs `caaf_dice` (đóng góp `Hausdorff`), mô hình huấn luyện LIDC vs LUNA16 cùng cấu hình.
  - **Khám phá** (Holm riêng nhóm, chỉ LUNA16): `imp-karimi-aug-cos` vs `caaf_hausdorff_s42` và vs `baseline_resunetpp_s42`; `s3-lam-0.2`, `s3-karimi-sq` vs `caaf_hausdorff_s42`. Biến thiên seed (`s7`, `s42`, `s123`) báo cáo dạng mean ± std, không kiểm định.
- **Phân tầng mô tả** (không kiểm định, chỉ báo cáo trung bình + KTC): đường kính `[10,15)`, `[15,20)`, `[20,30]` mm; nhóm kernel (`LUNG`, `STANDARD`, `BONE/BONEPLUS`, Siemens `B*`); thuốc cản quang (có ghi / không rõ); độ dày lát (≤ 1,25 vs 2,5 mm).
- **Hình** (`reports/external/figures/`): dotplot Dice theo bệnh nhân cho từng mô hình; dotplot Dice theo đường kính; `diffmap` 6 ca (tốt nhất, trung vị, kém nhất của `caaf_hausdorff` LUNA16) dùng lại hàm vẽ của `src/visualize.py`.
- **Sơ đồ loại trừ** (dạng STARD/CONSORT): 211 BN trong collection → 144 (có SEG người vẽ) → 139 (C2) → 83 (C4) → 66 (C5).
- **Hạn chế bắt buộc ghi rõ** trong báo cáo: ground truth chỉ 1 người vẽ (bán tự động) so với đồng thuận ≥ 50% của LIDC; chỉ 1 nơi (Stanford, đa số máy GE); khối u NSCLC (10–29 mm) lớn hơn phân bố huấn luyện (trung vị LUNA16 8,8 mm); loại các khối u > 30 mm hoặc không lọt khung 64×64 nên kết quả **không** đại diện cho mọi khối u NSCLC; thông tin thuốc cản quang thiếu ở 34/66 ca.

---

## Phase 11–14 — Từ mô hình nghiên cứu đến sản phẩm triển khai (Inference, Ứng dụng, DevOps, Vòng đời mô hình)

> **Mục tiêu**: đưa mô hình đã kiểm định thành một ứng dụng web cho người dùng cuối (bác sĩ / nghiên cứu viên): tải CT lên, click vào nốt, nhận mặt nạ phân đoạn kèm số đo. Ứng dụng được đóng gói Docker để triển khai ở bất kỳ máy chủ nào, và **thay được mô hình tốt hơn về sau mà không cần sửa code hay build lại image**.
>
> **Các quyết định của chủ dự án (2026-12-08)**: (1) triển khai bằng **Docker image + docker compose**, CI GitHub Actions build và đẩy image lên **GHCR**; (2) giao diện **FastAPI (backend) + Next.js/React (frontend)**; (3) người dùng **click vào tâm nốt** (bán tự động, mô hình không tự phát hiện nốt); (4) đầu vào **DICOM series (.zip), NIfTI (.nii/.nii.gz), MetaImage (.mhd + .raw)**.
>
> **Mục đích sử dụng**: công cụ hỗ trợ nghiên cứu, **không phải thiết bị y tế** và không dùng cho chẩn đoán. Dòng cảnh báo này xuất hiện trên giao diện, trong API (`/api/v1/info`) và trong model card.

### 11–14.0 Nguyên tắc chung

1. **Một nguồn sự thật cho tiền xử lý**: phần phục vụ (serving) gọi thẳng `src/data/ct_utils.py` (`floor_hu`, `window_hu`, `crop_patch`), không viết lại. Mọi sai khác giữa tiền xử lý lúc huấn luyện và lúc phục vụ phải bị bắt bởi **golden test** (§11.4).
2. **Không sửa mã đóng băng**: `src/models`, `src/losses`, `src/data`, `src/train.py`, `src/evaluate.py`, `src/metrics.py`, `configs/` chỉ được *import*. Mã mới nằm trong `src/export_bundle.py` (phía nghiên cứu, cần torch) và thư mục `app/` (phía sản phẩm).
3. **Mô hình là dữ liệu, không phải code**: ứng dụng nạp mô hình từ một **model bundle** có phiên bản, kiểm SHA-256, mô tả bằng `bundle.yaml`. Đổi mô hình = đổi bundle trong registry, không build lại image (§11.1, §14).
4. **Không lưu thông tin bệnh nhân (PHI)**: ảnh tải lên chỉ nằm trong thư mục tạm của phiên, xóa theo TTL; log không chứa tên, mã bệnh nhân, ngày sinh, tên tệp gốc hay tag DICOM định danh (§13.5). Cách duy nhất để giữ kết quả qua các lần dùng là **gói kết quả** người dùng tải về máy mình (§11.3 `package`); máy chủ không giữ bản sao nào sau TTL.
5. **Mọi con số hiệu năng trên giao diện/README phải truy được về một báo cáo đánh giá** (model card ↔ `reports/`).

### 11–14.0b Chia chặng thực hiện (A → B → C)

Phase 11–14 tương đương một đồ án kỹ thuật phần mềm + MLOps hoàn chỉnh, nên được chia thành 3 chặng theo mức ưu tiên. Mỗi mục trong các mục 11–14 bên dưới thuộc đúng một chặng; nhãn `[M…]` đánh dấu phần mở rộng tùy chọn của chặng C (dùng chữ `M` để không trùng tiêu chí chọn ca `C0–C6` của Phase 10).

| Chặng | Mục tiêu | Gồm | Cổng | Bắt đầu khi |
|---|---|---|---|---|
| **A — Bản chạy được & đánh giá lâm sàng** *(bắt buộc; đủ cho demo và chương "sản phẩm" của báo cáo)* | Người dùng tải CT, click, nhận mặt nạ + số đo trên máy cục bộ; có số liệu đánh giá click end-to-end. | Phase 10 (điều kiện tiên quyết, `CP-10`); toàn bộ Phase 11 (xuất NIfTI / JSON / PNG); toàn bộ Phase 12, gồm **chỉnh sửa / vẽ tay mặt nạ** và **gói kết quả CT + SEG** (xuất, nạp lại 1 bước, nạp mặt nạ NIfTI rời); Phase 13 phần A: Dockerfile, `compose.yaml` chạy cục bộ, `ci.yml` (test + build image không push + Playwright e2e trên compose), bảo mật tối thiểu (kiểm tra tệp tải lên, chống zip-slip / zip bomb, không PHI trong log, container không chạy root). | `CP-10` → `CP-11` → `CP-12` → `CP-13A` | Ngay (code Phase 11 có thể viết song song Phase 10) |
| **B — Triển khai & vòng đời mô hình** *(bắt buộc cho mục tiêu "deploy như DevOps, cập nhật được mô hình tốt hơn")* | Chạy từ image GHCR có tag cố định trên máy đích; nâng cấp / khôi phục ứng dụng và mô hình không build lại image. | Phase 13 phần B: `compose.prod.yaml`, `release.yml` (`linux/amd64` → GHCR), Trivy + SBOM + Dependabot, header bảo mật + filesystem chỉ đọc, đo và chốt SLO p95 trên máy đích, `RUNBOOK.md` + triển khai trên máy đích (máy Local hoặc máy chủ mạng nội bộ; truy cập nội bộ hoặc Basic Auth) + diễn tập nâng cấp / khôi phục; toàn bộ Phase 14. | `CP-13B` → `CP-14` | Sau `CP-13A`; chủ dự án có thể lùi tới sau bản thảo báo cáo LaTeX |
| **C — Mở rộng tùy chọn** *(không chặn cổng nào)* | Tính năng nâng cao, làm khi có thời gian hoặc nhu cầu thật. | `M1` xuất / đọc DICOM-SEG (`highdicom`), kể cả tùy chọn nhúng DICOM-SEG vào gói kết quả; `M2` Prometheus + Grafana (profile `monitoring`; endpoint `/metrics` vẫn thuộc A); `M3` image đa kiến trúc `arm64`; `M4` VPS công khai có tên miền + Caddy TLS + xác thực; `M5` hàng đợi tác vụ bất đồng bộ; `M6` đăng nhập OIDC; `M7` viewer DICOM đầy đủ (OHIF / Cornerstone, xem `Y12`); `M8` tập ngoại viện thứ ba chưa từng dùng để chọn mô hình (§14.5); `M9` ký số gói kết quả để xác thực nguồn gốc (`Y17`). | Mỗi mục có reviewer riêng khi mở | Khi chủ dự án quyết định mở từng mục |

**Quy tắc chặng**:
1. Không ký cổng của chặng sau khi cổng của chặng trước chưa ký. Code có thể viết trước theo ghi chú phụ thuộc, nhưng không chạy để lấy số liệu báo cáo.
2. Chặng A và B **không phụ thuộc** mục nào của chặng C. Tính năng C chưa làm thì không xuất hiện trên giao diện; `/api/v1/info` liệt kê các định dạng xuất đang hỗ trợ, và API trả `400` cho định dạng chưa có.
3. Ngoại lệ: nếu p95 đo ở `CP-13B` vượt SLO §13.6 mà không có mô hình nhanh hơn hợp lệ theo luật hòa §11.6, thì `M5` (hàng đợi tác vụ) trở thành điều kiện của `CP-13B`.
4. Khi mở một mục C: thêm mô tả chi tiết vào mục tương ứng của SPECS, một dòng checklist trong bảng Chặng C của `PLAN.md` kèm prompt và reviewer, rồi mới viết code.

### Phase 11 — Lõi suy luận, Model bundle & Đánh giá lâm sàng theo kịch bản người dùng

#### 11.1 Định dạng model bundle (hợp đồng giữa nghiên cứu và sản phẩm)

```
models/                                   # MODEL_STORE (volume chỉ đọc trong container, KHÔNG commit vào git)
  registry.yaml                           # danh sách bundle + nhãn stage; được theo dõi bởi git ở app/models/registry.yaml
  caafseg-<train_ds>-<config>/<X.Y.Z>/
    bundle.yaml                           # model card + hợp đồng giao tiếp (bên dưới)
    model.onnx                            # runtime mặc định (ONNX Runtime CPU)
    weights.pt                            # state_dict (dự phòng / xuất lại), lấy từ <run>/last.pt["model"]
    config_resolved.yaml                  # chép nguyên từ run
    eval/                                 # results.json nội bộ (LUNA16/LIDC), NSCLC patch-level, e2e click (§11.5)
    SHA256SUMS
```

`bundle.yaml` gồm các khối bắt buộc:
- `id`, `version` (semver), `created`, `git_commit`, `source_run` (ví dụ `experiments/lidc/caaf_hausdorff_s42`), `ckpt`, `train_dataset`, `license`, `intended_use`, `disclaimer`.
- `interface`: `interface_version: 1`; đầu vào `float32 [N, 1, 64, 64]` đã cửa sổ HU về `[0, 1]`; đầu ra `prob float32 [N, 1, 64, 64]` (sau sigmoid) và tùy chọn `w [N, 2]`.
- `preprocessing`: `preproc_version: 1`; `patch_size: 64`, `hu_floor: -1000`, `hu_window: [-1000, 400]`, `pad_value_hu: -1000`, `resample_mm: null` (spacing gốc), `center_mode: 3d`, `orientation: <hướng chuẩn của dữ liệu huấn luyện>` — chép từ `configs/data.yaml` của commit huấn luyện.
- `postprocessing`: `threshold` (= `eval.threshold` của run, 0,5), quy tắc lan truyền lát (§11.3).
- `metrics`: số liệu sao từ `eval/` (Dice theo bệnh nhân, KTC 95%), kèm đường dẫn báo cáo gốc.
- `domain`: khoảng spacing, độ dày lát, đường kính nốt (mm) đã được kiểm định; ứng dụng cảnh báo khi ca tải lên nằm ngoài khoảng này.
- `runtime`: `onnx_opset`, `parity` (sai lệch tối đa ONNX vs PyTorch), `latency_ms` đo trên CPU tham chiếu.

`registry.yaml`: danh sách `{id, version, uri, sha256, stage}` với `stage ∈ {candidate, staging, production, archived}`; đúng một bundle `production`. URI hỗ trợ `file://` (volume, mặc định) và `https://` (tải lúc khởi động, lưu cache). Với **cả hai** loại URI, backend tự tính lại SHA-256 khi nạp bundle; sai thì không nạp và `/readyz` báo lỗi. Ứng dụng từ chối bundle có `interface_version` / `preproc_version` mà nó không hỗ trợ.

Báo cáo thăng hạng được **commit vào git** cạnh registry (trọng số thì không): `app/models/promotions/<id>/<version>/promotion_report.md` + `promotion.json` (số liệu máy đọc được: hiệu Dice ghép cặp và KTC 95%, độ trễ p95, parity, `sha256` của bundle). CI đọc các tệp này, không cần truy cập `MODEL_STORE` (§13.3).

#### 11.2 Xuất bundle (`src/export_bundle.py` — tệp mới, cần torch, chạy Colab hoặc CI có torch CPU)

- **CLI**: `--run-dir`, `--ckpt` (`last`), `--version`, `--bundle-id` (mặc định `caafseg-<dataset>-<config_stem>`), `--out-dir` (`models/`), `--opset` (17), `--parity-data` (`data/processed/nsclc/test.h5`), `--parity-n` (256).
- Bọc `ResUNetFamily` trong lớp `ExportWrapper` trả `(prob, w)` thay vì dict; xuất ONNX với trục batch động; chạy **kiểm tra parity** trên `--parity-n` patch thật: `max |prob_onnx − prob_torch| ≤ 1e-3` và tỷ lệ pixel nhị phân trùng ≥ 99,99%. Không đạt → không ghi bundle. *(v3.8, 2026-12-09: ngưỡng xác suất nới từ `1e-4` lên `1e-3` — sai số làm tròn fp32 ORT ↔ PyTorch ở mô hình có PAM đo được tới `1,1e-4` với 100% pixel nhị phân trùng; xem `OPEN_ISSUES` Y20. Điều kiện nhị phân giữ nguyên.)*
- Ghi `bundle.yaml`, `weights.pt`, `config_resolved.yaml`, chép `eval/`, tính `SHA256SUMS`; in dòng `registry.yaml` mẫu với `stage: candidate`.
- **Xuất cho ai**: việc chọn mô hình §11.6 dùng số liệu Phase 10 (PyTorch), không cần bundle. Vì vậy chỉ xuất bundle cho **danh sách rút gọn sau `CP-10`**: (a) run có Dice theo BN NSCLC cao nhất; (b) mọi run cách (a) < 1 điểm %; (c) `baseline_resunetpp` cùng tập huấn luyện với (a) (ứng viên nhanh cho luật hòa); (d) `imp-karimi-aug-cos` (dùng cho diễn tập §14 nếu chưa nằm trong a–c). Trước `CP-10` được xuất thêm **một bundle dev** `baseline_resunetpp` LUNA16 để viết code và golden test LUNA16. Mỗi bundle ~50 MB (`model.onnx` + `weights.pt` ~25 MB mỗi tệp; `last.pt` 74–77 MB vì kèm trạng thái optimizer).

#### 11.3 Thư viện suy luận `caafseg` (`app/backend/caafseg/` — không phụ thuộc torch)

- **`io`**: đọc DICOM series từ `.zip` (pydicom + SimpleITK `ImageSeriesReader`, chọn series CT có nhiều lát nhất nếu zip chứa nhiều series), NIfTI, MHD/RAW → `Volume(hu: int16 (Z,Y,X), spacing_zyx, origin, direction, meta_an_toàn)`. Ép về **cùng hướng trục với dữ liệu huấn luyện** (axial, thứ tự hàng/cột như LUNA16 `.mhd` hướng đơn vị; xử lý ca lật như `P1-BUG2`), từ chối ảnh xiên > 5°, không phải CT, hoặc không phải khối 3D đều lát. Việc ép hướng chỉ là hoán vị / lật trục **kèm cập nhật `direction` và `origin`** để tọa độ thế giới (mm) của mọi voxel không đổi; nhờ vậy mặt nạ xuất ra chồng khít cả lên `ct.nii.gz` của gói lẫn lên DICOM gốc khi mở trong 3D Slicer. `Volume.hu` giữ **HU gốc** (đã áp rescale slope/intercept, chưa floor, chưa cửa sổ); `floor_hu` / `window_hu` chỉ áp khi cắt patch cho mô hình. Không giữ tên tệp gốc hay bất kỳ tag DICOM định danh nào trong `meta_an_toàn` (`Y14`).
- **`preprocess`**: dùng `src.data.ct_utils` để floor HU, cắt patch 64×64 quanh `(cy, cx)` cố định cho mọi lát, cửa sổ HU → `[0, 1]` đúng như `pack_h5`.
- **`runtime`**: ONNX Runtime CPU (mặc định), tùy chọn `CUDAExecutionProvider`; phiên dùng lại giữa các request; số luồng cấu hình qua biến môi trường (`ORT_NUM_THREADS`, mặc định = số vCPU).
- **Suy luận theo lô có trần**: mọi lời gọi mô hình gom thành lô tối đa `MAX_BATCH` patch (mặc định 8). Trần này cần thiết vì PAM ở 64×64 có ma trận attention 4.096 × 4.096 fp32 ≈ 64 MiB **mỗi patch** (chưa kể bản sao trung gian của softmax), nên lô 32 patch đã tốn > 2 GB, vượt trần RAM §13.6. `MAX_BATCH` chốt bằng số đo ở `11.4` (ms/patch và RAM đỉnh theo cỡ lô) và ghi vào `bundle.yaml.runtime`.
- **`segment(volume, click_zyx, options)`** — thuật toán **click → mặt nạ 3D** (mô phỏng tâm 3D cố định của lúc huấn luyện):
  1. Cắt patch quanh điểm click trên lát `z0`, dự đoán; nếu rỗng → trả lỗi "không thấy nốt tại điểm click".
  2. **Lan truyền**: dùng cùng tâm, dự đoán các lát `z0 ± k` cho tới khi gặp `stop_after_empty` (mặc định 1) lát rỗng liên tiếp hoặc chạm `max_half_extent_mm` (mặc định 20 mm); hoặc người dùng tự đặt `z_range`. Để dùng được suy luận theo lô, mỗi hướng dự đoán từng khối `MAX_BATCH` lát rồi cắt tại lát dừng; vài lát dự đoán thừa sau điểm dừng bị bỏ, kết quả giống hệt dự đoán tuần tự.
  3. **Định tâm lại**: tính trọng tâm 3D trong mặt phẳng của mặt nạ dự đoán, cắt lại mọi lát quanh tâm mới và dự đoán lần cuối (`recenter_iters`, mặc định 1). Dải lát đã biết nên chạy hết theo lô.
  4. **Hậu xử lý**: ngưỡng `threshold` của bundle; giữ thành phần liên thông 3D chứa (hoặc gần nhất) điểm click; ghép về khối gốc.
  5. **Số đo**: gọi `measure` (bên dưới), cộng thêm xác suất trung bình trong mặt nạ (chỉ có với mặt nạ AI).
  6. **Cờ cảnh báo**: mặt nạ AI chạm biên patch (khối u có thể vượt khung 64×64 → bị cắt cụt), ca ngoài miền `domain` của bundle (spacing, độ dày lát, đường kính > 30 mm), lan truyền dừng do chạm `max_half_extent_mm`.
- **`export`** *(chặng A)*: mặt nạ NIfTI (`.nii.gz`, cùng hình học với ảnh gốc), JSON số đo, PNG chồng mặt nạ. `[M1]` **DICOM-SEG** (khi đầu vào là DICOM, dùng `highdicom`).
- **`measure`** *(chặng A)* — **một nguồn sự thật cho số đo** của mọi mặt nạ (`ai`, `ai_edited`, `manual`, mặt nạ nạp từ gói hoặc từ phần mềm ngoài), có `measure_version: 1` ghi kèm kết quả:
  - Gọi lại hàm đóng băng của `src.data.ct_utils`: `compute_nodule_diameters(mask, spacing_zyx)` → đường kính tương đương 3D và 2D lớn nhất (mm); `compute_patch_morphology(hu_2d, mask_2d)` trên lát có diện tích lớn nhất → `mean_hu`, `min_hu`, `std_hu`, `solidity` của lát đó.
  - Mã mới (không có trong `ct_utils`, có test đơn vị riêng): số lát và `z_range`; thể tích = số voxel × `sz·sy·sx` (mm³); thống kê HU 3D trên toàn mặt nạ (trung bình, độ lệch chuẩn, min, max, trung vị); **trục dài** = đường kính Feret lớn nhất trên mọi lát trục, tính theo mm với spacing `y`/`x` riêng; **trục ngắn** = độ rộng lớn nhất vuông góc với trục dài trên cùng lát đó; cờ `touches_image_border` (mặt nạ chạm biên ảnh) và số thành phần liên thông 3D.
  - Đây là số đo hình học tái lập được từ mặt nạ, **không** phải phép đo đã kiểm định lâm sàng (không thay RECIST / Fleischner / Lung-RADS, xem `Y16`).
- **`edit`** *(chặng A)*: mã hóa / giải mã RLE theo lát (hàng-ưu-tiên trên lưới `(Y, X)` của lát, giống định dạng trả về của `segment`); áp một bản chỉnh sửa gồm các lát được thay thế toàn bộ hoặc bị xóa; kiểm tra kích thước lát và `z` hợp lệ; quản lý `revision` (tăng 1 mỗi lần lưu) cho khóa lạc quan; khi một mặt nạ `ai` được sửa lần đầu thì giữ bản `ai_raw`, đổi `origin` thành `ai_edited` và tính `ai_vs_edited` = `{dice_3d, volume_change_pct}`.
- **`package`** *(chặng A)* — đọc / ghi **gói kết quả CT + SEG** (cấu trúc §12.2):
  - **Ghi**: mọi tệp NIfTI đi qua **một hàm duy nhất** dùng SimpleITK: CT dựng từ mảng `int16 (Z, Y, X)` mới (không chép metadata DICOM) rồi đặt `spacing`, `origin`, `direction`; mỗi mặt nạ `uint8 {0, 1}` lấy hình học bằng `CopyInformation(ct)` nên lưới voxel và affine trùng tuyệt đối. Trường văn bản của header NIfTI (`descrip`, `aux_file`, `intent_name`) đặt giá trị cố định không định danh, không ghi extension. Gói được ghi ra **tệp tạm trong thư mục phiên** rồi stream về client (`FileResponse`), không dựng trong RAM: mục `.nii.gz` lưu kiểu `ZIP_STORED` (đã nén gzip, tránh nén hai lần), mục JSON/văn bản dùng `ZIP_DEFLATED`. Tên tệp tải về `caafseg_study_<study_id rút gọn>_<YYYYMMDD-HHMM>.zip` (thời điểm xuất, không chứa tên tệp gốc hay mã bệnh nhân).
  - **Đọc**: (1) chỉ chấp nhận đúng danh sách mục `package.json`, `SHA256SUMS`, `ct.nii.gz`, `segmentations/<sid>.nii.gz`, `segmentations/<sid>_ai_raw.nii.gz` với `sid` khớp `^[A-Za-z0-9_-]{1,32}$`; mục khác, đường dẫn tuyệt đối, `..`, symlink → từ chối; (2) kiểm tra tổng dung lượng giải nén và tỷ lệ nén của zip; với mỗi `.nii.gz`, đọc header 348 byte đầu sau giải nén để lấy kích thước, từ chối nếu vượt giới hạn (§12.2) **trước khi** giải nén phần dữ liệu, rồi giải nén có trần = kích thước khai báo trong header; (3) `package.json` ≤ 1 MB, kiểm schema bằng Pydantic, `package_schema_version` phải được hỗ trợ; (4) đối chiếu `SHA256SUMS` cho mọi mục; (5) mỗi mặt nạ phải **khớp hình học** với `ct.nii.gz`: `shape` bằng nhau tuyệt đối, `spacing` và `origin` lệch ≤ 1e-3 mm, `direction` lệch ≤ 1e-5 (header NIfTI lưu số thực 32 bit, xem `Y15`), giá trị chỉ gồm `{0, 1}` (hoặc nhãn đơn `{0, N}` thì quy về `{0, 1}`; nhiều nhãn khác 0 → từ chối, yêu cầu xuất từng segment); (6) **tính lại mọi số đo** bằng `measure` từ CT + mặt nạ, so với số đo khai báo trong `package.json` (sai lệch tương đối > 1e-3 hoặc khác `measure_version` → cờ `measurement_mismatch`, luôn hiển thị số đo tính lại); `ai_vs_edited` tính lại từ tệp `_ai_raw` nếu có. Mọi lỗi kiểm tra ở bước 3–5 trả `422` kèm lý do không chứa PHI.
  - Nguồn gốc (`origin`, `model`, ghi chú) đọc từ gói là **thông tin tự khai báo**: `SHA256SUMS` chỉ phát hiện tệp hỏng, không chống sửa có chủ đích (`Y17`, `M9`).

#### 11.4 Kiểm thử tương đương huấn luyện ↔ phục vụ (golden tests, `app/backend/tests/`)

- **Tiền xử lý**: với 5 ca NSCLC và 5 ca LUNA16, đặt tâm = tâm 3D của mặt nạ thật, patch do `caafseg.preprocess` sinh ra phải **trùng từng bit** với `image` trong `data/processed/{nsclc,luna16}/test.h5` (sau `window_hu`).
- **Suy luận**: `prob` của ONNX trên các patch đó khớp `preds.npz` của `eval_ext-nsclc_last` / `eval_test_last` (sai lệch ≤ 1e-3, do fp16 trong `preds.npz`) và `pred_bin` trùng ≥ 99,99% pixel.
- **Đọc ảnh**: cùng một ca NSCLC ở 3 định dạng (DICOM zip, NIfTI, MHD chuyển từ DICOM) phải cho cùng mảng HU và cùng hướng.

#### 11.5 Đánh giá lâm sàng theo kịch bản người dùng (`app/backend/caafseg/eval/click_eval.py` + notebook `20_user_inference.ipynb`)

> Phase 10 đo mô hình trên patch đã cắt sẵn quanh tâm **thật**. Phase 11.5 đo **toàn bộ quy trình sản phẩm** như người dùng thật dùng: tải CT nguyên khối, click (có sai lệch), lan truyền lát, định tâm lại, hậu xử lý.

- **Dữ liệu**: 66 BN NSCLC (Phase 10, `data/NSCLC-Radiogenomics/`) đọc từ DICOM gốc; mặt nạ thật từ SEG.
- **Mô phỏng click**: tâm = trọng tâm 2D của lát có diện tích lớn nhất, cộng nhiễu đều `jitter_px ∈ {0, 3, 6}` (tất định theo `seed 2024`), 3 lần lặp mỗi mức.
- **Chỉ số theo bệnh nhân**: Dice 3D, IoU 3D, sai số thể tích tương đối, sai số đường kính 2D lớn nhất (mm), sai số phạm vi lát (`|z_min|`, `|z_max|`), tỷ lệ thất bại (không thấy nốt, mặt nạ rỗng), tỷ lệ dương tính giả ngoài khối u (lát dự đoán dương nhưng thật rỗng), thời gian xử lý (giây/ca trên CPU tham chiếu).
- **Báo cáo**: `reports/external/click_eval.md` + JSON; KTC 95% bootstrap theo BN như §10.5. So sánh với Phase 10 (patch-level) để tách phần sụt giảm do quy trình (click, lan truyền) khỏi phần do mô hình.
- **Notebook `20_user_inference.ipynb`** (chạy Local hoặc Colab, *không* cần GPU) gồm 2 phần:
  1. **Như người dùng bình thường**: chọn một tệp CT, xem lát, khai báo tọa độ click, gọi `caafseg.segment` (chế độ thư viện) **hoặc** gọi REST API của bản đã deploy (chế độ client, `API_URL`), hiển thị mặt nạ chồng ảnh, bảng số đo, cờ cảnh báo, xuất NIfTI (DICOM-SEG khi đã có `M1`).
  2. **Đánh giá hàng loạt**: chạy `click_eval` trên 66 BN và hiển thị bảng/biểu đồ.

#### 11.6 Chọn mô hình triển khai đầu tiên (`production` v1.0.0) — quy tắc khai báo trước

- **Ứng viên**: 16 run chính seed 42 (Table 5–7) và `imp-karimi-aug-cos`, `ckpt = last`.
- **Quy tắc**: chọn run có **Dice theo bệnh nhân cao nhất trên NSCLC (Phase 10)**; nếu chênh lệch với một mô hình nhanh hơn (ví dụ `baseline_resunetpp`, không có PAM) **< 1 điểm %** thì chọn mô hình nhanh hơn; mô hình được chọn phải đạt SLO độ trễ §13.6.
- **Hệ quả bắt buộc ghi rõ**: vì chọn trên chính NSCLC, con số NSCLC của mô hình triển khai **lạc quan do chọn lọc**; cần một tập ngoại viện thứ hai (chưa từng dùng) để có ước lượng không thiên lệch (việc tương lai, §14.4).

### Phase 12 — Ứng dụng: Backend FastAPI & Frontend Next.js

#### 12.1 Cấu trúc thư mục (monorepo)

```
app/
  backend/                     # Python 3.12, quản lý bằng uv (pyproject.toml + uv.lock riêng)
    caafseg/                   # thư viện suy luận (§11.3) + eval (§11.5)
    caafseg_api/               # FastAPI: main.py, routers/, schemas.py (Pydantic v2), services/, settings.py (pydantic-settings)
    openapi.json               # xuất bằng `uv run python -m caafseg_api.openapi_export` (`--check` để kiểm lệch); nguồn client TS
    tests/                     # pytest: đơn vị, golden (§11.4), API (httpx TestClient)
  frontend/                    # Next.js (App Router) + TypeScript, pnpm
    src/app, src/components/viewer, src/lib/api (client sinh từ OpenAPI)
    tests/                     # vitest (đơn vị) + Playwright (e2e)
  models/registry.yaml         # registry được theo dõi bởi git (không chứa trọng số)
  deploy/                      # Dockerfile.backend, Dockerfile.frontend, Caddyfile, compose.yaml, compose.prod.yaml, .env.example
```

Backend import `src.data.ct_utils` từ gốc repo (image backend chép `src/__init__.py`, `src/data/__init__.py`, `src/data/ct_utils.py`); cấm import `src.models`/torch trong `app/backend`.

#### 12.2 REST API (`/api/v1`, OpenAPI tự sinh tại `/api/v1/openapi.json`)

| Phương thức | Đường dẫn | Chức năng |
|---|---|---|
| `GET` | `/healthz`, `/readyz` | Sống / sẵn sàng (bundle production đã nạp và tự kiểm 1 patch) |
| `GET` | `/metrics` | Prometheus (độ trễ, số request, thời gian suy luận, nhãn `model_id`/`model_version`) |
| `GET` | `/api/v1/info` | Phiên bản ứng dụng, mô hình đang dùng, cảnh báo mục đích sử dụng |
| `GET` | `/api/v1/models` | Danh sách bundle trong registry và stage |
| `POST` | `/api/v1/studies` | Tải ảnh (multipart: `.zip` DICOM / `.nii(.gz)` / `.mhd`+`.raw`) → `study_id`, kích thước, spacing, cảnh báo miền. Nếu tệp là `.zip` có `package.json` ở gốc thì chuyển sang xử lý như `import-package` (một ô tải lên duy nhất trên giao diện) |
| `POST` | `/api/v1/studies/import-package` | Nạp lại **gói kết quả** `.zip` (§11.3 `package`, đủ 6 bước kiểm tra) → `study_id` mới, danh sách phân đoạn đã khôi phục, `warnings` (ví dụ `measurement_mismatch`) |
| `GET` | `/api/v1/studies/{id}/slices/{z}` | Ảnh lát PNG theo cửa sổ (`window=lung\|mediastinum\|custom&wl&ww`), 1 pixel PNG = 1 voxel, không nội suy |
| `GET` | `/api/v1/studies/{id}/slices/{z}/hu` | Mảng HU `int16` của lát (`application/octet-stream`, kích thước trong header) — dùng cho HU dưới con trỏ và kẹp ngưỡng HU của cọ vẽ |
| `POST` | `/api/v1/studies/{id}/segmentations` | Body `{click: {z, y, x}, z_range?, model?: "id@version"}` → `sid`, mặt nạ (RLE theo lát), số đo, cờ, `model_id@version`, thời gian; `origin: "ai"` |
| `POST` | `/api/v1/studies/{id}/segmentations/manual` | Tạo phân đoạn vẽ tay không gọi AI. Body `{slices: {z: rle}, note?}` (≥ 1 lát không rỗng) → `sid`, số đo; `origin: "manual"` |
| `GET` | `/api/v1/studies/{id}/segmentations` | Danh sách phân đoạn trong phiên: `sid`, `origin`, `revision`, số đo, cờ, ghi chú |
| `GET` | `/api/v1/studies/{id}/segmentations/{sid}` | Mặt nạ RLE + provenance + số đo; `?layer=ai_raw` trả bản AI gốc của mặt nạ `ai_edited` |
| `PATCH` | `/api/v1/studies/{id}/segmentations/{sid}` | Body `{base_revision, slices: {z: rle \| null}, note?}` (`null` = xóa mặt nạ lát đó) → `revision` mới, số đo tính lại, `origin` (`ai` → `ai_edited` ở lần sửa đầu), `ai_vs_edited`. `base_revision` lệch → `409` |
| `DELETE` | `/api/v1/studies/{id}/segmentations/{sid}` | Xóa một phân đoạn khỏi phiên |
| `POST` | `/api/v1/studies/{id}/segmentations/import` | Nạp một mặt nạ `.nii`/`.nii.gz` từ phần mềm ngoài (ví dụ 3D Slicer) lên ca đang mở, kiểm tra hình học như bước 5 của `package` → `sid`; `origin: "manual"`, `source: "external_import"` |
| `GET` | `/api/v1/studies/{id}/segmentations/{sid}/export?format=nifti\|json\|png` | Tải kết quả lẻ của một phân đoạn (`dicom-seg` thêm ở `M1`) |
| `GET` | `/api/v1/studies/{id}/export-package` | Tải **gói kết quả** `.zip` của cả ca (`?sids=s001,s003` để lọc, mặc định mọi phân đoạn; `?include_ai_raw=true` mặc định), stream từ tệp tạm |
| `GET` | `/api/v1/studies/{id}` | Thông tin ca (hình học, `kind`, cảnh báo miền) + `expires_at`; đồng thời gia hạn phiên (dùng cho cảnh báo sắp hết phiên, `Y18`) |
| `DELETE` | `/api/v1/studies/{id}` | Xóa ngay phiên và mọi dữ liệu |
| `POST` | `/api/v1/admin/reload-registry` | Đọc lại `registry.yaml`, nạp và tự kiểm bundle `production` mới; lỗi thì giữ bundle cũ. Cần `ADMIN_TOKEN`; đã làm ở Phase 20.3 (ẩn khỏi OpenAPI để không đổi hợp đồng với frontend) |

- Giới hạn: dung lượng tải lên (`MAX_UPLOAD_MB`, mặc định 1024), số lát (≤ 1.500), thời gian xử lý; chống zip-slip, zip bomb, tệp không phải ảnh.
- Mã lỗi thống nhất: `400` dữ liệu sai dạng (kể cả body sai schema; thông điệp không lặp lại giá trị gửi lên), `404` không có ca / phân đoạn / lát (hoặc phiên đã hết hạn), `409` xung đột `revision`, `413` vượt dung lượng (tải lên, số lát, zip / gzip bomb), `415` định dạng không hỗ trợ, `422` gói hoặc mặt nạ không qua kiểm tra toàn vẹn / schema / hình học, hoặc không thấy nốt tại điểm click, `503` chưa nạp được mô hình hoặc đã đạt `MAX_SESSIONS`. Thân lỗi `{"error": {"code", "message"}, "request_id"}`.
- **Định dạng mặt nạ RLE theo lát** (`caafseg.edit`): `slices = {"<z>": [n0, n1, n0, n1, ...]}` là độ dài các đoạn chạy xen kẽ 0 / 1 **bắt đầu bằng 0** (đoạn đầu có thể dài 0), hàng-ưu-tiên trên lưới `(Y, X)` của lát, tổng = `Y·X`; chỉ gửi lát không rỗng (trong `PATCH`, `null` = xóa lát). Ví dụ lát `[[0,1,1],[0,0,1]]` → `[1, 2, 2, 1]`.
- Mọi response gắn với một ca có header `X-Session-Expires-At` (UTC); mọi response có `X-Request-ID`. Tệp tải lên được nhận diện theo nội dung (magic bytes) và đặt lại tên cố định; tên tệp gốc không được lưu hay ghi log.
- **Nguồn gốc mặt nạ (provenance)** lưu cùng mỗi phân đoạn: `origin ∈ {"ai", "ai_edited", "manual"}`, `source ∈ {"app", "external_import"}`, `model` (`id@version`, `null` với `manual`), `click_zyx`, `z_range`, `revision`, `created_at`, `edited_at` (thời điểm thao tác trên công cụ, không phải ngày chụp), `measure_version`, `ai_vs_edited` (`{dice_3d, volume_change_pct}` khi `ai_edited`), `flags`, `note`. Ghi chú `note` là văn bản tự do ≤ 500 ký tự, giao diện nhắc **không nhập thông tin định danh**, không bao giờ ghi vào log (`Y14`).

**Gói kết quả CT + SEG** (`export-package` / `import-package`, `package_schema_version: 1`):

```
caafseg_study_<id>_<YYYYMMDD-HHMM>.zip
  package.json                    # mô tả gói (schema bên dưới)
  SHA256SUMS                      # SHA-256 của mọi tệp còn lại trong gói
  ct.nii.gz                       # CT int16 HU gốc, đã ép hướng như §11.3 io, đủ spacing/origin/direction, không metadata DICOM
  segmentations/<sid>.nii.gz      # mặt nạ uint8 {0,1} từng phân đoạn, cùng lưới voxel & affine với ct.nii.gz
  segmentations/<sid>_ai_raw.nii.gz   # chỉ với origin = ai_edited (mặc định có): bản AI gốc để đối chiếu khi mở lại
```

```json
{
  "package_schema_version": 1,
  "app_version": "1.0.0",
  "measure_version": 1,
  "created_at": "2026-12-08T10:15:00Z",
  "disclaimer": "Công cụ nghiên cứu, không phải thiết bị y tế, không dùng cho chẩn đoán.",
  "ct": {
    "file": "ct.nii.gz", "dtype": "int16",
    "shape_zyx": [300, 512, 512], "spacing_zyx_mm": [1.25, 0.7, 0.7],
    "origin_xyz_mm": [-180.0, -200.0, -350.0], "direction": [1, 0, 0, 0, 1, 0, 0, 0, 1],
    "source_format": "dicom", "domain_warnings": []
  },
  "segmentations": [
    {
      "sid": "s001", "file": "segmentations/s001.nii.gz", "ai_raw_file": "segmentations/s001_ai_raw.nii.gz",
      "origin": "ai_edited", "source": "app", "model": "caafseg-lidc-caaf_hausdorff@1.0.0",
      "click_zyx": [152, 240, 301], "z_range": [146, 158], "revision": 3,
      "created_at": "2026-12-08T10:02:11Z", "edited_at": "2026-12-08T10:09:40Z",
      "measurements": {"n_slices": 13, "volume_mm3": 1234.5, "diam_3d_mm": 13.3, "diam_2d_max_mm": 14.1,
                       "long_axis_mm": 15.8, "short_axis_mm": 11.2, "hu_mean": -120.4, "hu_std": 210.7,
                       "hu_min": -812, "hu_max": 190, "hu_median": -95, "solidity_max_slice": 0.91,
                       "n_components": 1, "touches_image_border": false},
      "ai_vs_edited": {"dice_3d": 0.91, "volume_change_pct": -7.5},
      "flags": [], "note": "tổn thương thùy trên phải"
    }
  ]
}
```

Trường `origin` của phân đoạn là **nguồn gốc mặt nạ**; tọa độ hình học của ảnh nằm ở `ct.origin_xyz_mm` để không nhầm hai khái niệm. Gói không chứa tag DICOM nào (không `PatientID`, `StudyDate`, `InstitutionName`, tên tệp gốc). Ví dụ số liệu ở trên chỉ minh họa định dạng.
- Phiên lưu trong thư mục tạm **trên đĩa** (volume riêng, không dùng `tmpfs` vì `tmpfs` chiếm RAM và một CT 300 lát đã ~150 MiB, `Y13`): khối HU lưu dạng `.npy` và mở bằng memory-map, mặt nạ và tệp gói tạm nằm cùng thư mục. TTL mặc định 60 phút, **trượt theo hoạt động** (mỗi request gia hạn), giao diện cảnh báo 5 phút trước khi hết hạn kèm nút tải gói kết quả (`Y18`); `MAX_SESSIONS` (mặc định 8) giới hạn số phiên đồng thời; khi khởi động backend xóa mọi thư mục phiên còn sót.
- Đồng bộ trong v1 (một request = một lần segment); nếu đo được p95 vượt SLO thì chuyển sang hàng đợi tác vụ `[M5]` (ghi ở `OPEN_ISSUES` Y7; quy tắc chặng 3).
- Xác thực: v1 dựa vào reverse proxy (Basic Auth hoặc mạng nội bộ) + `ADMIN_TOKEN` cho tác vụ quản trị (`POST /api/v1/admin/reload-registry`); OIDC để sau `[M6]`.

#### 12.3 Frontend Next.js

- **Trang**: Tải lên → Trình xem → Kết quả. Banner cảnh báo "Công cụ nghiên cứu, không dùng cho chẩn đoán" luôn hiển thị.
- **Một ô tải lên duy nhất** với 2 lựa chọn rõ ràng: "Tải ảnh CT mới" (DICOM `.zip` / NIfTI / MHD) hoặc "Mở lại gói kết quả `.zip` đã lưu"; backend tự nhận diện gói (`package.json` ở gốc) nên chọn nhầm vẫn chạy đúng.
- **Trình xem lát** (canvas): thanh trượt lát, cuộn chuột, preset cửa sổ (phổi / trung thất), zoom/pan, hiển thị tọa độ & HU dưới con trỏ; **click để đặt điểm** → gọi segment; chồng mặt nạ (độ mờ chỉnh được, viền), danh sách nốt đã phân đoạn, bảng số đo, cờ cảnh báo, nút xuất.
- Ảnh lát lấy từ backend dạng PNG (frontend không tự đọc DICOM) để hướng ảnh luôn đồng nhất với phía suy luận.
- **Tải nền ảnh lát** (`lib/viewer/preload.ts`): mở ca xong, giao diện tải sẵn PNG của cả khối theo cửa sổ đang xem (lát hiện tại trước, rồi 15 lát theo hướng kéo, rồi hai phía; ≤ 3 kết nối nền). HU của lát chỉ tải khi dừng lại 150 ms. Đo trên ca 129 lát, mạng giả lập trễ 250 ms / 20 Mbps, kéo 80 ms mỗi lát: khung hình có ảnh 29% → 99% sau khi tải nền xong (khoảng 14 giây).
- **Ánh xạ màn hình ↔ voxel** (`Y15`): 1 pixel PNG = 1 voxel; voxel `(y, x)` chiếm ô `[x, x+1) × [y, y+1)` trong hệ tọa độ ảnh; một hàm duy nhất `screenToVoxel` = nghịch đảo phép zoom/pan (kể cả hệ số co giãn khi spacing `y` ≠ `x`) rồi lấy `floor`; lớp mặt nạ vẽ với `imageSmoothingEnabled = false`. Mọi công cụ vẽ đi qua hàm này, có test vitest.
- **Chỉnh sửa & vẽ tay mặt nạ** (chặng A):
  - **Cọ vẽ / Tẩy** (`Brush` / `Eraser`): bán kính theo px hoặc mm (mm quy đổi riêng theo spacing `y`, `x` → hình elip trên lưới voxel); tùy chọn **kẹp theo ngưỡng HU** dùng mảng `slices/{z}/hu`: cọ chỉ tô voxel có HU trong `[lo, hi]` (mặc định chỉ cận dưới −800 HU để không lem ra khí; người dùng hạ ngưỡng khi vẽ nốt kính mờ).
  - **Đa giác / Lasso** (`Polygon` / `Lasso`): tô đặc hoặc xóa; voxel thuộc vùng khi **tâm** voxel nằm trong đa giác.
  - **Undo / Redo** theo từng nét / từng đa giác (`Ctrl+Z` / `Ctrl+Y`, tối đa 100 bước, lịch sử nằm ở client và mất khi tải lại trang; bản đã lưu trên server không mất).
  - Bật/tắt và đổi màu **lớp AI gốc** (`ai_raw`) để so với lớp đã sửa; xóa mặt nạ của lát hiện tại; tạo **phân đoạn vẽ tay mới** không cần click AI; xóa cả phân đoạn.
  - **Lưu** gửi `PATCH` (hoặc `POST .../manual`) chỉ với các lát đã đổi kèm `base_revision`; bảng số đo cập nhật từ phản hồi của server (server là nguồn sự thật, client hiện trạng thái "chưa lưu"); lỗi `409` → báo có tab khác đã sửa và tải lại bản mới nhất.
  - Ô **ghi chú** ≤ 500 ký tự với nhắc nhở cố định "Không nhập tên, mã bệnh nhân, ngày sinh hay thông tin định danh".
- **Chế độ mở lại gói kết quả**: sau `import-package`, mở thẳng trình xem với CT + mọi mặt nạ, bảng số đo (số tính lại), nguồn gốc `ai` / `ai_edited` / `manual`, ghi chú, lớp AI gốc nếu có, và nhãn "Thông tin nguồn gốc do gói tự khai báo, chưa xác thực"; cờ `measurement_mismatch` hiển thị rõ. Từ đây người dùng chỉnh tiếp, chạy AI trên nốt khác, rồi tải gói phiên bản mới.
- Nút **"Tải gói kết quả (CT + mặt nạ)"** kèm thông báo: gói chứa ảnh CT đã bỏ thông tin định danh trong header nhưng vẫn là dữ liệu y tế, người dùng chịu trách nhiệm lưu trữ an toàn trên máy mình (`Y14`).
- Hiển thị tên đọc được của mô hình (rê chuột để xem `model_id@version`) và liên kết model card trên mọi kết quả, cho cả bộ phân đoạn và bộ phát hiện. Hồ sơ nằm ở `app/models/MODEL_CARD_<id>_v<version>.md`, dòng tiêu đề có `id@version`; `scripts/sync-model-cards.mjs` chép vào `public/model-cards/` theo tên đó và ghi danh sách `src/lib/modelCards.json`. Hai tệp cũ `MODEL_CARD_v1.0.0.md` và `MODEL_CARD_v2.0.0.md` giữ tên vì bundle và biên bản trỏ tới. Mô hình không có hồ sơ trong bản dựng thì không hiện liên kết.
- Tiếng Việt mặc định, cấu trúc sẵn i18n (`vi`, `en`); khả năng truy cập cơ bản (phím tắt, tương phản).
- Client API sinh từ OpenAPI của backend (`openapi-typescript`), CI kiểm tra client không lệch schema.

### Phase 13 — Đóng gói & Vận hành (DevOps)

#### 13.1 Docker *(chặng A)*

- **`Dockerfile.backend`**: multi-stage `python:3.12-slim`, cài bằng `uv sync --frozen --no-dev`, chạy **`uvicorn --workers 1`**, user không phải root, `HEALTHCHECK` gọi `/readyz`, không chứa trọng số mô hình.
  - **v1 chỉ 1 tiến trình** vì 3 lý do: (1) `reload-registry` chỉ đổi mô hình trong tiến trình nhận request, nhiều worker sẽ chạy lẫn phiên bản mô hình; (2) mỗi worker nạp riêng một phiên ONNX Runtime nên RAM nhân theo số worker; (3) phiên tạm và bộ đệm volume nằm trong bộ nhớ tiến trình. Song song hóa nằm **bên trong** ONNX Runtime (`ORT_NUM_THREADS`). Cần thêm thông lượng thì chạy thêm replica container sau proxy, và khi đó đổi mô hình bằng khởi động lại cuốn chiếu thay vì `reload-registry`.
- **`Dockerfile.frontend`**: multi-stage `node:20-alpine` (hoặc LTS hiện hành), `next build` với `output: "standalone"`, user không phải root.
- **Reverse proxy**: Caddy (chặng A/B chạy HTTP nội bộ hoặc Basic Auth; TLS tự động khi có tên miền thuộc `M4`), định tuyến `/api`, `/healthz`, `/readyz` → backend, còn lại → frontend; `/metrics` chỉ mở trong mạng nội bộ. Khai báo rõ timeout ≥ 120 s cho `.../segmentations`, và ≥ 300 s (cấu hình được) cho các đường truyền tệp lớn `POST /api/v1/studies`, `POST /api/v1/studies/import-package` và `GET .../export-package` (gói ~100 MB qua đường 5 Mbps mất ~3 phút, `Y13`); giới hạn kích thước body khớp `MAX_UPLOAD_MB`; không bật buffer toàn bộ response ở proxy để giữ stream; frontend hiển thị tiến độ tải lên / tải xuống.
- Image gắn nhãn OCI (`org.opencontainers.image.revision`, `version`, `source`).

#### 13.2 docker compose

- *(A)* `compose.yaml` (dev/local): `backend`, `frontend`, `proxy`; volume `./models:/models:ro`, `tmp-sessions`; `.env` từ `.env.example`.
- *(A, B)* Hai registry gắn vào container bằng **thư mục** (`REGISTRY_DIR_HOST`, mặc định `app/models` → `/config`, chỉ đọc), không gắn từng tệp: `git pull` thay tệp cũ bằng tệp mới, gắn từng tệp thì container vẫn giữ tệp cũ và lệnh nạp lại không có tác dụng.
- *(B)* `compose.prod.yaml`: image từ GHCR theo tag cố định (không `latest`), giới hạn CPU/RAM, `restart: unless-stopped`, log JSON có xoay vòng; profile `monitoring` (Prometheus + Grafana) thêm ở `M2`.
- Biến môi trường chính: `MODEL_STORE`, `REGISTRY_PATH`, `MODEL_OVERRIDE` (ép `id@version`), `ORT_NUM_THREADS`, `MAX_UPLOAD_MB`, `SESSION_TTL_MIN`, `CORS_ORIGINS`, `ADMIN_TOKEN`, `LOG_LEVEL`.

#### 13.3 CI/CD (GitHub Actions)

- *(A)* `ci.yml` (mỗi PR/push): `uv run pytest -q` phía nghiên cứu (không torch) + backend (ruff, mypy, pytest gồm golden test với bundle thử nhỏ); frontend (eslint, `tsc`, vitest, `next build`); kiểm tra client OpenAPI; build image (không push). *(B)* thêm bước quét lỗ hổng (Trivy) và sinh SBOM.
- *(B)* `release.yml` (tag `app-vX.Y.Z`): build `linux/amd64` (`arm64` thêm ở `M3`), push GHCR (`ghcr.io/<owner>/mv-caafnet-{backend,frontend}:X.Y.Z`), ký/attest provenance, tạo GitHub Release kèm changelog.
- *(B, Phase 14)* `model-validate.yml` (PR sửa `app/models/registry.yaml`, `app/models/registry_detect.yaml`, `app/models/promotions/` hoặc `app/models/promotions_detect/`): runner GitHub không có `MODEL_STORE`, nên kiểm tra tách theo loại URI:
  - **Luôn kiểm**: schema registry, `sha256` đúng định dạng, đúng một `production`, mỗi bundle lên `staging`/`production` có `promotion_report.md` + `promotion.json` trong git, `promotion.json` đạt tiêu chí §14.2 và `sha256` trong đó khớp `registry.yaml`.
  - **`uri: https://`** (ví dụ GitHub Release asset): tải bundle về và tính lại SHA-256.
  - **`uri: file://`**: CI không xác minh được trọng số; backend tự kiểm SHA-256 lúc nạp (§11.1) và `/readyz` báo lỗi nếu lệch.
- *(A)* **E2E**: Playwright chạy trên `docker compose` dựng trong CI với bundle thử, 2 kịch bản:
  1. Tải ca mẫu → click → nhận mặt nạ → xuất NIfTI.
  2. **Vòng đời chỉnh sửa & gói kết quả**: tải CT → click AI → sửa mặt nạ bằng Brush (thêm) và Polygon (xóa) tại tọa độ voxel xác định trước (chuyển sang tọa độ màn hình bằng cùng hàm `screenToVoxel`) → lưu, kiểm số đo thay đổi và `origin = ai_edited` → tạo một phân đoạn `manual` có ghi chú → tải gói `.zip` → `DELETE` phiên → tải lên **duy nhất** gói vừa tải → xác nhận số lát, mọi mặt nạ (so RLE từng lát), số đo, `origin`, ghi chú và lớp AI gốc khớp 100%, không có cờ `measurement_mismatch`.
- Bí mật chỉ qua GitHub Secrets / biến môi trường; không commit `.env`.

#### 13.4 Triển khai, cập nhật & khôi phục (runbook `app/deploy/RUNBOOK.md`) *(chặng B)*

- Máy chủ đích ở chặng B là máy Local của sinh viên hoặc một máy chủ trong mạng nội bộ; VPS công khai thuộc `M4`. Chạy nội bộ **không cần Docker** và chế độ Colab GPU: xem Phase 21. Máy đích dùng Docker chỉ cần Docker + compose: `docker compose -f compose.prod.yaml pull && docker compose -f compose.prod.yaml up -d`.
- **Cập nhật ứng dụng**: đổi tag image → `up -d`; **khôi phục**: quay lại tag trước.
- **Cập nhật mô hình** (không build lại image): chép bundle mới vào `MODEL_STORE`, cập nhật registry bằng `git pull` → `POST /api/v1/admin/reload-registry` hoặc `reload-detect-registry`, không cần khởi động lại backend; **khôi phục mô hình**: đặt lại `production` về phiên bản cũ.
- Máy Local của sinh viên chưa có WSL2/Docker Desktop: cài `wsl --install` + Docker Desktop để chạy compose cục bộ, hoặc dựa hoàn toàn vào CI để build/kiểm thử image.

#### 13.5 Bảo mật & quyền riêng tư

*Chặng A* (tối thiểu, bắt buộc từ bản chạy cục bộ đầu tiên):
- Không ghi PHI ra log/đĩa lâu dài; ẩn danh hóa header DICOM ngay khi đọc (chỉ giữ thông tin hình học); xóa phiên theo TTL và khi `DELETE`.
- Kiểm tra loại tệp theo nội dung (magic bytes), giới hạn dung lượng giải nén, chặn đường dẫn tương đối trong zip.
- **Nạp gói kết quả và mặt nạ rời**: danh sách mục cho phép cố định, kiểm kích thước từ header NIfTI trước khi giải nén từng `.nii.gz` (chống gzip bomb lồng trong zip), `package.json` ≤ 1 MB kiểm bằng schema, `SHA256SUMS`, khớp hình học (§11.3 `package`); thông báo lỗi và log chỉ ghi mã lỗi, không ghi nội dung ghi chú hay tên tệp gốc.
- **Xuất gói**: chỉ dựng từ mảng pixel + hình học, không chép metadata DICOM; tệp gói tạm xóa ngay sau khi tải xong hoặc theo TTL.
- CORS chỉ cho origin cấu hình; container chạy user không phải root; phụ thuộc được ghim (`uv.lock`, `pnpm-lock.yaml`).

*Chặng B* (khi triển khai từ GHCR):
- Header bảo mật (CSP; HSTS khi có TLS ở `M4`) đặt ở proxy; filesystem container chỉ đọc trừ thư mục tạm.
- Dependabot cập nhật, Trivy chặn lỗ hổng mức HIGH/CRITICAL chưa có ngoại lệ.

#### 13.6 Quan sát & SLO

- *(A)* Log JSON có `request_id`, `model_id@version`, thời gian từng bước (đọc ảnh, tiền xử lý, suy luận, hậu xử lý); không có PHI.
- *(A)* Endpoint `/metrics` (Prometheus format). `[M2]` Prometheus + dashboard Grafana mẫu (profile `monitoring`).
- **SLO đề xuất (đo sơ bộ ở `11.4`, đo trên máy đích và chốt ở `CP-13B`)**: trên máy tham chiếu 4 vCPU / 8 GB RAM, p95 thời gian `segment` ≤ 15 s cho nốt ≤ 40 lát; tải và đọc CT 300 lát ≤ 20 s; lưu một lần chỉnh sửa (`PATCH` + tính lại số đo) ≤ 2 s; dựng gói kết quả CT 300 lát ≤ 30 s và nạp lại gói ≤ 30 s (không tính thời gian truyền mạng); bộ nhớ backend ≤ 3 GB với `MAX_SESSIONS` phiên mở. **Đã đo ngày 2026-12-24** trên i3-1005G1, chạy trực tiếp, một ca 304 lát: các mức thời gian đều đạt (`reports/app/slo_v0.2.0.md`); chưa đo với 8 phiên mở và chưa đo trong Docker.

### Phase 14 — Vòng đời mô hình (cập nhật mô hình tốt hơn về sau)

*Viết lại ngày 2026-12-24 cho hệ thống hai giai đoạn. Bản cũ chỉ xét mô hình phân đoạn và chỉ dùng NSCLC làm tập ngoại viện.*

#### 14.0 Bốn vai trò và hai đường cập nhật

| Vai trò | Làm ở đâu | Việc chính | Không làm |
|---|---|---|---|
| **Nghiên cứu mô hình** | Kho mã, Colab | Huấn luyện, xuất bundle, chạy benchmark, mở PR thăng hạng | Không tự duyệt mô hình của mình |
| **Phát triển ứng dụng** | Kho mã | Sửa backend, giao diện, thêm `preproc_version` / `interface_version` mới | Không sửa trọng số hay tiêu chí thăng hạng |
| **Vận hành** | Máy chủ | Chép bundle vào `MODEL_STORE`, nạp mới, theo dõi, khôi phục | Không nạp bundle chưa được duyệt |
| **Quản trị ứng dụng** | Trang quản trị (§21.4) | Quản lý tài khoản, xem nhật ký; bấm nạp lại mô hình khi vận hành yêu cầu | Không xem ảnh CT |

Bên duyệt thăng hạng là `Gemini 4 Carbon`, chủ dự án quyết định cuối. Một người có thể giữ nhiều vai trò, nhưng **người huấn luyện không là người duyệt duy nhất**. Hai vai trò đầu không cần tài khoản trong ứng dụng.

- **Đường 1 — Đổi mô hình:** §14.1. Không build lại image nếu `interface_version` / `preproc_version` đã được hỗ trợ.
- **Đường 2 — Sửa hệ thống:** nhánh → Pull Request → `ci.yml` xanh → tag `app-vX.Y.Z` → `release.yml` → máy chủ đổi tag (§13.4). Mô hình cần tiền xử lý mới thì đi đường 2 trước, đường 1 sau.

#### 14.1 Quy trình đưa một mô hình mới vào sản phẩm

1. **Nghiên cứu & huấn luyện**; chọn cấu hình và điểm lưu **chỉ trên `val`**. Mô hình phải tuân thủ `interface_version` / `preproc_version` mà ứng dụng hỗ trợ; nếu cần khác thì cài nhánh mới trong `caafseg` kèm golden test và phát hành phiên bản ứng dụng mới.
2. **Xuất bundle** với `stage: candidate`, parity ONNX bắt buộc đạt: `src/export_bundle.py` (phân đoạn 2D), `src/rgsn/export_bundle_v2.py` (phân đoạn 2.5D), `src/detect/export_det_bundle.py` (phát hiện).
3. **Đánh giá chuẩn hóa** bằng `app/backend/caafseg/eval/evaluate_bundle.py` với `--kind seg|det`: so **ghép cặp** ứng viên với bundle `production` cùng loại, giữ nguyên bundle còn lại của cặp, rồi sinh `promotion_report.md` + `promotion.json`. Ứng viên và mốc phải chạy cùng mã, cùng ca, cùng điểm bấm. Dùng lại thuật toán của `clinical_eval_suite` / `clinical_stats`, không viết lại chỉ số. Script đọc báo cáo ngoại viện đã có cả hai mô hình, hoặc tự chạy bộ đánh giá đó khi có `--run-suite`; kết quả nội bộ và số đo vận hành được truyền vào bằng tệp. Với bộ phân đoạn, `caafseg.eval.internal_click` chạy mọi mô hình cần so trên cả LUNA16 test và LIDC-IDRI test và ghi mã `id@version` ở từng dòng; với bộ phát hiện, dùng thư mục `eval_det_luna16_test_*`, số ca lấy đủ theo split (184 ca, kể cả ca không có nốt lẫn ứng viên). `--reproduce` tính lại số của cặp `production` rồi đối chiếu với `eval/` trong bundle và `clinical_eval.json`. Thiếu bằng chứng cho cổng nào thì cổng đó không đạt.
4. **Thăng hạng** qua Pull Request sửa `app/models/registry.yaml` hoặc `app/models/registry_detect.yaml` (`candidate → staging → production`), kèm báo cáo ở `app/models/promotions/` hoặc `app/models/promotions_detect/`. CI `model-validate.yml` (`caafseg.eval.validate_promotions`) chặn nếu thiếu báo cáo hoặc không đạt §14.2; từng cổng được tính lại từ số trong `promotion.json`, không tin cờ `passed`, và `promotion_report.md` phải trùng bản sinh tự động. Mô hình cũ chuyển `archived`, giữ để khôi phục.
5. **Nạp mới** không tắt máy chủ: `reload-registry` hoặc `reload-detect-registry`. Bundle hỏng thì máy chủ từ chối và giữ mô hình cũ.
6. **Theo dõi sau khi nạp:** phiên bản ở `/api/v1/info`, tỷ lệ lỗi, thời gian quét và phân đoạn ở `/metrics`. Bất thường thì khôi phục trước, tìm nguyên nhân sau.

Nếu thay **cả hai** mô hình, đánh giá lần lượt từng mô hình với mô hình `production` còn lại, rồi đánh giá cặp mới. Cách này cho biết phần tăng hay giảm đến từ giai đoạn nào.

#### 14.2 Tiêu chí thăng hạng (khai báo trước, áp dụng cho mọi mô hình mới)

Quy ước: Δ = mới − cũ, ghép cặp theo bệnh nhân (CPM: theo ca chụp), KTC 95% bootstrap `n_boot = 10000`, `seed = 2024`. **Không kém hơn** nghĩa là cận dưới KTC 95% của Δ `> −1,0` điểm %. Mốc so sánh đầu tiên là cặp `production` v2.0.0 (`D3` + `RGSN A3 LUNA16`, tức hệ thống `S5`).

| # | Điều kiện | Bộ phân đoạn mới | Bộ phát hiện mới |
|---|---|---|---|
| **G1** | Nội bộ, tập `test` | Dice theo bệnh nhân không giảm quá 1 điểm % trên LUNA16 **và** LIDC-IDRI | CPM trên LUNA16: Δ > 0 **hoặc** không kém hơn |
| **G2** | **LNDb, đứng riêng** *(cổng ngoại viện chính)* | Tầng 2, Dice 3D tại điểm bấm lệch 0 px **và** 6 px: không kém hơn | Tầng 1, CPM trên 177 ca có từ hai bác sĩ đọc: không kém hơn; `Recall@5` không giảm |
| **G3** | **LNDb, ghép nối** | Tầng 3, Dice 3D `Assisted Top-5` theo bệnh nhân: không kém hơn | Như bên trái; tỷ lệ bỏ sót không tăng |
| **G4** | NSCLC-Radiogenomics *(chốt chặn cho khối u lớn)* | Dice 3D ghép nối `Assisted Top-5`: không kém hơn; tỷ lệ thất bại không tăng | Như bên trái; `Recall@5` không giảm |
| **G5** | Vận hành | Parity ONNX đạt; p95 `segment` trong SLO §13.6 | Parity ONNX đạt; tổng RAM đỉnh của cặp `≤ 2,2 GB`; thời gian quét dài nhất trên máy tham chiếu có biên an toàn so với hạn chờ 360 s |
| **G6** | Hồ sơ | Model card, `SHA256SUMS`, báo cáo thăng hạng đầy đủ | Như bên trái |

- **Số hóa G5 cho bộ phát hiện** (2026-12-24, trước khi có ứng viên nào): "biên an toàn" = lượt quét dài nhất ≤ **324 s** (90% hạn chờ). Bản `production` v2.0.0 đo được 336,5 s nên **chính nó cũng không đạt** mức này trên i3-1005G1.
- **Đạt cả G1–G6** mới được lên `production`. Không cổng nào bù cho cổng khác.
- **LNDb tính trên toàn tập** (371 nốt, 164 bệnh nhân) làm số quyết định. Nhóm nốt 3/3 là thước đo chính của báo cáo nhưng chỉ có 33 bệnh nhân, khoảng tin cậy quá rộng để kết luận "không kém hơn"; nhóm này và nhóm từ hai bác sĩ **bắt buộc in kèm** trong báo cáo thăng hạng.
- **"Không kém hơn" khác "tốt hơn".** Chỉ ghi mô hình mới *tốt hơn* khi `p_Holm < 0,05` ở phép so đã khai báo. Nếu chỉ đạt không kém hơn thì PR phải nêu lý do thay, ví dụ nhanh hơn hoặc nhẹ hơn.
- **Không đổi tiêu chí sau khi đã xem kết quả ứng viên.** Muốn đổi thì sửa mục này trong một PR riêng trước lượt đánh giá kế tiếp.
- **Không áp dụng ngược:** v2.0.0 đã vào `production` theo Phase 20.3, không phải theo bảng này. Ba cổng §17.3 đã khóa trong `e2e_eval.py` giữ nguyên làm hồ sơ của `D1..D3`; ứng viên bộ phát hiện từ nay dùng bảng trên.

#### 14.3 Truy vết & khôi phục

- Mỗi kết quả segment ghi `model_id@version` và `app_version`; model card liên kết tới run nguồn (`commit.txt`, `config_resolved.yaml`) và báo cáo.
- Lưu trữ bundle ngoài git: thư mục `MODEL_STORE` trên máy chủ + bản sao trên Google Drive (và/hoặc GitHub Release asset riêng tư); `registry.yaml` và `registry_detect.yaml` trong git là nguồn sự thật về phiên bản đang chạy.
- **Khôi phục mô hình:** đổi chỗ `production` ↔ `archived` rồi gọi lệnh nạp lại. Đã diễn tập v1.0.0 → v2.0.0 → v1.0.0 → v2.0.0 trên máy chủ `uvicorn` chạy trực tiếp: 15/15 mục đạt, 430 yêu cầu nền không lỗi (`reports/app/hotswap_rehearsal_v2.0.0.md`). Trong Docker (2026-12-24, image build tại chỗ): `git pull` đổi cả hai registry rồi gọi hai lệnh nạp lại, cặp v2.0.0 → v1.0.0 → v2.0.0 đổi đúng, container không khởi động lại. Trên image GHCR 0.2.1 (cùng ngày, `tools/rehearse_ghcr.py`): đạt 6/6 mục, nạp lại cả hai mô hình mất 2,6 giây, khôi phục mất 5,4 giây (`reports/app/ghcr_rehearsal_v0.2.1.md`). **Chưa** đi qua PR + CI.

#### 14.4 Diễn tập thăng hạng (cho `14.3` trong PLAN)

- **Ca bị chặn:** ứng viên `caafseg-lidc-a3_gauss_prior@2.0.0` so với `production`. Theo số đã có (`S6` so với `S5`, LNDb toàn tập, `Assisted Top-5`): Δ = −0,77 điểm, KTC 95% `[−1,2; −0,4]`, nên cổng **G3 phải chặn**. Trên NSCLC Δ = +0,25, cho thấy chỉ xét NSCLC thì không phát hiện được mức giảm này. **Đã chạy ngày 2026-12-24** trên báo cáo ngoại viện thật: G3 chặn đúng với các số trên. Chấm lại cùng ngày với đủ bằng chứng nội bộ, số đo vận hành và model card (`reports/app/gate_checks/`, không cổng nào thiếu số liệu): G1 cũng chặn (LUNA16 test −0,65 `[−1,91; +0,72]`, LIDC-IDRI test −0,94 `[−2,35; +0,47]`), còn G2, G4, G5, G6 đạt. Với `--kind det`, ứng viên `caafdet-luna16-scpm_official@2.0.0` (D4) bị chặn ở G1–G4, đạt G5 và G6. Hai báo cáo này chỉ để kiểm chứng, không nằm trong `app/models/promotions*/`. Phép thử nằm trong `test_promotion.py`.
- **Ca được qua:** dùng `promotion.json` giả đạt đủ tiêu chí để kiểm luồng, ghi rõ là dữ liệu kiểm thử và không gộp vào `main`. Đã kiểm bằng test tự động trong thư mục tạm; **chưa** chạy qua một PR thật trên GitHub.
- **Khôi phục:** lặp lại quy trình §14.3 từ image GHCR. Đã làm ngày 2026-12-24 với bản 0.2.1, xem §14.3.

#### 14.5 Hạn chế của vòng đời & việc tương lai (`M8`)

- **Dùng lại LNDb và NSCLC cho nhiều mô hình liên tiếp sẽ dần khớp quá mức vào chính hai tập này.** Khi LNDb bắt đầu được dùng để quyết định thăng hạng, nó không còn là ước lượng độc lập cho các mô hình sau. Mỗi báo cáo thăng hạng phải ghi đây là lượt dùng thứ mấy; cần tập ngoại viện thứ ba (`M8`) trước khi công bố hiệu năng của mô hình mới.
- **Giấy phép LNDb** (`CC BY-NC-ND 4.0`): không đưa ảnh, mặt nạ hay bảng nhãn vào git; báo cáo thăng hạng chỉ chứa số tổng hợp. Phải xem lại điều kiện phi thương mại trước khi dùng cho mục đích khác nghiên cứu.
- **Benchmark không chạy trên GitHub Actions** vì cần dữ liệu CT và `MODEL_STORE`; người nghiên cứu chạy ở Local / Colab, CI chỉ kiểm hồ sơ.
- **Dữ liệu người dùng tải lên không được dùng để huấn luyện lại:** ca tự xóa, phần bác sĩ sửa không được giữ. Muốn thu thập phản hồi thì cần một đề án riêng, có đồng ý, ẩn danh, duyệt nhãn và hội đồng đạo đức.

---

## Phase 15–18 (Chặng D) — Phát hiện Nốt phổi Tự động 3D (`SCPM-Net`) & Ghép nối 2 Giai đoạn (`Detector → CAAF-ResUNet`)

> **Tài liệu gốc**: *SCPM-Net: An Anchor-Free 3D Lung Nodule Detection Network using Sphere Representation and Center Points Matching* (`docs/PDF/2104.05215v2.pdf`, Luo, Song, Wang et al., *Medical Image Analysis* 2022). Điểm mù kỹ thuật & quyết định thiết kế: `OPEN_ISSUES.md` Mục I5 (`Z1–Z12`).
>
> **Triết lý triển khai 4 bước (MLOps-first)**:
> 1. **Phase 15 (`CP-15`)**: Tiền xử lý thể tích 3D sạch 0% rò rỉ + huấn luyện **mạng Baseline `SCPM-Net` (`v1.0.0`)** gọn nhẹ + xuất ONNX bundle chạy tốt trên CPU 4 luồng.
> 2. **Phase 16 (`CP-16`)**: Tích hợp ngay Baseline `v1.0.0` vào `app/backend` và `app/frontend` (nút **"Quét gợi ý nốt (AI)"** 2 bước có bác sĩ duyệt → truyền tọa độ `(z, y, x)` sang `CAAF-ResUNet`).
> 3. **Phase 17 (`CP-17`)**: Xây dựng **bộ đánh giá chuẩn hóa ghép nối 2 mô hình (`e2e_eval.py`)** chạy trực tiếp trên 2 ONNX bundle và chốt bảng số liệu mốc Baseline `v1.0.0` (đối chiếu với `click_eval.md` của Phase 11.5).
> 4. **Phase 18 (`CP-18`)**: Cải tiến từng khối của `SCPM-Net` có kiểm soát (SE-3D + Coordinate Maps + Re-Focal + 2-level Head + $L_{SIoU++}$ + Aug 3D), chứng minh vượt Baseline bằng chính bộ thước đo Phase 17 và **thay nóng (`hot-swap`)** vào ứng dụng qua `registry_detect.yaml` mà không sửa code UI hay build lại Docker.
>
> **Ranh giới bất khả xâm phạm**: Tuyệt đối **không sửa** bất kỳ tệp nào thuộc code freeze `v3.3-phase8-freeze` (`src/models/`, `src/losses/`, `src/data/{ct_utils,preprocess_lidc,preprocess_luna16,pack_h5,dataset}.py`, `src/train.py`, `src/evaluate.py`, `src/metrics.py`, `configs/*.yaml` gốc) và không ghi đè bất kỳ kết quả nào của `CP-9`, `CP-10`, `CP-11`. Toàn bộ mã nghiên cứu mới đặt trong `src/detect/` và `configs/detect/`. Mọi thay đổi/bổ sung bắt buộc đi kèm kiểm thử tự động đầy đủ (Phụ lục C).

### Phase 15 — Dữ liệu 3D & Mạng Baseline `SCPM-Net` (`v1.0.0`)

#### 15.1 Tiền xử lý thể tích 3D, Hộp bao phổi & Chia tập 0% rò rỉ (`src/detect/coords_3d.py`, `src/detect/preprocess_3d.py`)

- **Một nguồn sự thật cho hình học 3D (`src/detect/coords_3d.py` — thuần Python/NumPy/SimpleITK/SciPy, không import `torch`)**: dùng chung cho cả tiền xử lý huấn luyện và `app/backend/caafseg/detect.py` khi phục vụ (`Z8`):
  1. Đọc CT và ép về hướng chuẩn **`LPS`** (direction đơn vị, trục mảng `(Z, Y, X)`, tọa độ thế giới giữ nguyên — gọi/tương thích 100% quy ước `caafseg.io`).
  2. **Resample đẳng hướng `[P]`**: nội suy tuyến tính `SimpleITK.ResampleImageFilter` về spacing **`1.0 × 1.0 × 1.0 mm³`** (giữ nguyên `Origin` tại tâm voxel `[0, 0, 0]`, giá trị đệm ngoài biên `-1000 HU`).
  3. **Hộp bao chữ nhật 3D hai lá phổi bảo toàn u sát màng phổi (`Z4`)**: tách vùng khí nội cơ thể (`-1000 < HU < -320`, loại thành phần khí nối thông biên ảnh, đóng hình thái học 3D) → lấy hộp bao `[z0:z1, y0:y1, x0:x1]` mở rộng lề an toàn **`margin_mm = 20.0`** mỗi phía (kẹp trong biên ảnh; fallback toàn khối kèm cờ `lung_crop_fallback` nếu thể tích khí < 0,3 lít). **Không xóa (zero-out) mô mềm bên trong hộp bao** để giữ nguyên 100% nốt dính thành ngực / trung thất.
  4. **Lưu HU nguyên bản `int16` — không lượng tử hóa `uint8` (`Z3`, `preproc_version = 2`) `[P, A]`**: áp `floor_hu(-1000)` (chặn giá trị ngoài khung quét `-3024/-2048`), làm tròn số nguyên `1 HU` sang **`vol_hu` (`int16`)** (không cắt trần `+400 HU`, không lượng tử 256 mức), lưu tệp `<scan_id>.npz` nén gồm `vol_hu`, `hu_mean` (`float32`), `hu_std` (`float32`), `orig_shape_zyx`, `orig_spacing_zyx`, `resampled_shape_zyx`, `crop_zyx` (`[z0, z1, y0, y1, x0, x1]`), `origin_xyz`, `direction`, `spacing_1mm`, `lung_crop_fallback` (`bool`). Đệm ngoài biên cửa sổ trượt dùng `-1000` (`int16`). Thực đo ~24–31 MB/scan trên 3 ca CT thật: 888 scan LUNA16 ≈ **21–27 GB**, 1.018 scan LIDC độc lập ≈ **24–31 GB**, 66 ca NSCLC ≈ **1,5–2,0 GB** (tổng trên Google Drive ≈ **47–60 GB**; mỗi phiên train Colab L4 chỉ chép 1 tập + NSCLC ≈ **23–33 GB** vào `/content/`).
  5. **Biến đổi tọa độ thuận/nghịch chính xác (`Z8`)**: hàm `world_to_crop1mm`, `orig_voxel_to_crop1mm`, `crop1mm_to_orig_voxel` và `grid_to_crop1mm` tính theo đúng tâm vật lý ITK; khứ hồi đạt sai số **`< 1e-5 mm`**.
- **Chia tập, Nhãn & Tách biệt 3 bộ dữ liệu độc lập (`data/splits/detect_{luna16,lidc,nsclc}.json`, `targets.csv`, `ignored.csv` — `Z2`)**:
  - Ba thư mục `data/detect_3d/{luna16,lidc,nsclc}/` **hoàn toàn độc lập nhau** (mỗi thư mục tự chứa 100% tệp `<scan_id>.npz` của chính nó, không phụ thuộc chéo `../luna16/`). Toàn bộ tiền xử lý 3D chạy trực tiếp trên **Colab Pro CPU High-RAM (8 vCPU)** đọc dữ liệu thô & ghi kết quả trên Google Drive qua **`notebooks/02_colab_preprocess_detect.ipynb`** (hoặc chạy Local CLI bằng cùng lệnh `src.detect.preprocess_3d`; resume atomic qua `meta/<scan_id>.json`, retry khi Drive FUSE lỗi I/O tạm thời).
  - **`luna16` (888 scan độc lập)**: khóa cứng **100% bệnh nhân `val` và `test`** từ `data/splits/luna16.json` và đẩy các BN trùng `val`/`test` của `lidc.json` ra khỏi `train` để **0% bệnh nhân `val`/`test` của `CAAF-ResUNet` (cả LUNA16 lẫn LIDC) lọt vào tập `train` của Detector**. Nhãn dương (`targets.csv`) từ `LUNA16/annotations.csv` (1.186 nốt, $r^* = d_{\text{mm}} / 2$); vùng bỏ qua (`ignored.csv`) từ `annotations_excluded.csv`.
  - **`lidc` (1.018 scan độc lập — cập nhật 2026-12-16)**: đọc toàn bộ 1.018 scan từ `LIDC-IDRI` gốc qua `data/index/ct_scans.csv` và `seg_index.csv` bằng hàm đọc DICOM đã đóng băng của `preprocess_lidc` (xử lý đủ ca nằm sấp `P1-BUG2`, ghi `<series_uid>.npz` trực tiếp vào `data/detect_3d/lidc/`; các ca lát không đều ghi rõ vào `errors.csv` bước `nonuniform_slices`). Loại `label_anomaly == True` (90 ca QIN CT challenge theo `P1-BUG1`); gộp mặt nạ theo `nodule_key` bằng đồng thuận `≥ 50%` bác sĩ: cụm có **`≥ 3` bác sĩ** → nhãn dương (`targets.csv`, tâm 3D, $r^* = d_{\text{2D}} / 2$ đồng bộ NSCLC), cụm có **`1–2` bác sĩ** → vùng bỏ qua (`ignored.csv`). Split `detect_lidc.json` khóa cứng **100% BN `val`/`test`** của cả `lidc.json` lẫn `luna16.json` ra khỏi `train` (chia phần BN âm tính theo `patient_id`, `seed = 42`).
  - **`nsclc` (66 ca độc lập, chỉ `test`)**: từ mặt nạ SEG thật của 66 BN `NSCLC-Radiogenomics` (tâm 3D + bán kính $r^* = d_{\text{2D}} / 2$).
- **4 kiểm tra bắt buộc sau `15.1` (ghi vào `preprocess_3d_summary.json` + vẽ QC ≥ 10 ca trong `--qc-dir`, mặc định `reports/detect/qc/`)**:
  1. Đủ `888/888` scan LUNA16 (`1.186/1.186` nốt dương), đủ `1.018` scan LIDC độc lập (`n_scans + n_skipped_nonuniform = 1.018`, ghi rõ mọi ca lát không đều nếu có) và `66/66` ca NSCLC.
  2. **100% nốt dương** nằm trọn trong hộp bao phổi với khoảng cách từ tâm nốt tới mặt hộp do cắt `≥ r* + 8 mm` (`0` nốt bị cắt cụt bởi hộp bao).
  3. Sai số khứ hồi tọa độ tâm `orig → crop_1mm → orig` `< 1e-5 mm`; vẽ chồng vòng tròn $(c^*, r^*)$ lên 3 mặt cắt trực giao (axial, coronal, sagittal) của ≥ 10 ca mỗi bộ (gồm nốt 3 mm nhỏ nhất, u lớn nhất, nốt sát màng phổi, ca nằm sấp Prone, ca lát dày LIDC > 2,5 mm) khớp đúng tổn thương.
  4. **0 trùng `patient_id` / `series_uid`** giữa `train` của `detect_luna16.json` / `detect_lidc.json` với `val`/`test` của cả `luna16.json`, `lidc.json` và `nsclc_selected.csv`.

#### 15.2 Kiến trúc `SCPM-Net` Cấu hình sâu từng khối (`src/detect/model.py`, `configs/detect/*.yaml`)

Mọi thành phần kiến trúc đều điều khiển được qua file cấu hình YAML (`Z5`) mà không phải sửa code khi làm Ablation ở Phase 18:

- **Đầu vào**: khối 3D `x` kích thước `[B, C_in, 96, 96, 96]` `float32` chuẩn hóa từ `vol_hu` (`int16`, 0 lượng tử hóa) theo `data.norm_mode`: mặc định **`"zscore"`** `(hu - hu_mean) / max(hu_std, 1e-6)` theo khối phổi `[P]` (đúng §3.5 bài báo `SCPM-Net`), hoặc **`"window"`** `clip(hu, -1000, 400) → [0, 1]` `[A]` (đồng bộ `CAAF-ResUNet`, giữ nguyên độ mịn `1 HU`); trong đó `C_in = 1` khi `coord_maps: false` (Baseline) hoặc `C_in = 4` khi `coord_maps: true` (ghép thêm 3 kênh tọa độ tương đối `(z_rel, y_rel, x_rel) ∈ [0, 1]` tính trong hệ quy chiếu hộp bao phổi `[P, Z5]`).
- **Backbone Encoder 3D (4 tầng)**:
  - Danh sách kênh `channels: [C1, C2, C3, C4]` (Baseline `scpm_baseline.yaml`: **`[16, 32, 64, 128]`**; bản đầy đủ Phase 18: **`[24, 48, 96, 192]`**).
  - Mỗi tầng gồm 2 khối `ResBlock3D` (`Conv3d 3×3×3` + **`GroupNorm(8, C)`** + `SiLU/ReLU`, nhánh tắt `1×1×1` khi đổi số kênh); giảm mẫu giữa các tầng bằng `MaxPool3d(2)` → kích thước không gian `96³ → 48³ → 24³ → 12³` (tùy chọn tầng thứ 5 `6³` hoặc **Dilated Fusion Block** ba nhánh `dilation ∈ {1, 2, 3}` cộng gộp tại đáy encoder `[P]` khi `dilated_fusion: true`).
  - Khi `coord_maps: true`, 3 kênh tọa độ được `AvgPool3d` xuống đúng kích thước từng tầng rồi ghép (`concat`) trước khối chú ý; khi `se_3d: true`, gắn khối **3D Squeeze-and-Excitation** (`reduction = 4`) ở cuối mỗi tầng `[P]`.
- **Decoder 3D & Đầu dự đoán Anchor-Free (`stride = 4`, tùy chọn 2 mức `stride ∈ {4, 2}`)**:
  - Khôi phục độ phân giải bằng `ConvTranspose3d(kernel=2, stride=2)` (hoặc `Upsample(trilinear) + Conv3d 3×3×3`) ghép skip-connection từ encoder → đặc trưng $F_4$ kích thước `[B, C3, 24, 24, 24]` (bước lưới $R = 4\text{ mm}$); khi `two_level_head: true` (`CPM-Net1 + CPM-Net2` `[P]`), giải mã thêm một bậc lên $F_2$ kích thước `[B, C2, 48, 48, 48]` ($R = 2\text{ mm}$).
  - Tại mỗi mức đầu ra được bật, 3 nhánh đầu dự đoán độc lập (`Conv3d 3×3×3 → GroupNorm → SiLU → Conv3d 1×1×1`) sinh:
    1. **`M_C`** (`[B, 1, D/R, H/R, W/R]`): xác suất điểm tâm sau `sigmoid` (khởi tạo bias lớp cuối `= -2.19` để xác suất ban đầu $\approx 0{,}1$, chống bùng nổ loss đầu epoch 1).
    2. **`M_R`** (`[B, 1, D/R, H/R, W/R]`): bán kính hình cầu dự đoán (mm), ép dương chặt $r = \mathrm{softplus}(\hat{r}) + 1{,}0$ (`Z1`).
    3. **`M_O`** (`[B, 3, D/R, H/R, W/R]`): vector độ lệch tâm $(\Delta z, \Delta y, \Delta x)$ tính theo đơn vị bước lưới $R$ (tâm dự đoán trong không gian crop `1 mm` là $((i_z + 0{,}5 + \Delta z)R,\ (i_y + 0{,}5 + \Delta y)R,\ (i_x + 0{,}5 + \Delta x)R)$).

#### 15.3 Gán nhãn Động (*Top-$K$ Center-Points Matching*) & Bộ Hàm Mất mát (`src/detect/losses.py`)

- **Lấy mẫu patch 3D khi huấn luyện (`src/detect/dataset_3d.py`)**: mỗi epoch duyệt mọi scan `train`, cắt patch `96×96×96`: với xác suất `pos_fraction = 0.7` cắt quanh một nốt dương ngẫu nhiên (dịch tâm ngẫu nhiên trong $\pm 28\text{ mm}$ sao cho nốt vẫn nằm trong patch), với `0.3` cắt ngẫu nhiên trong hộp bao phổi (tùy chọn lấy mẫu âm khó từ `candidates_V2.csv` ở Phase 18).
- **Top-$K$ Center-Points Matching & OHEM (`Z6`) `[P, A]`**:
  - Với mỗi nốt thật $(c^*, r^*)$ trong patch, chọn đúng **$K = 7$** điểm lưới gần $c^*$ nhất (trong phạm vi $\le \max(r^*, \sqrt{3}R)$) vào tập dương $\mathcal{P}$; các điểm $p \notin \mathcal{P}$ có $d(p, c^*) \le \max(r^*, 1{,}5 R)$ hoặc nằm trong vùng `ignored.csv` đưa vào tập bỏ qua $\mathcal{I}$; các điểm còn lại được OHEM sắp giảm theo loss phân loại để giữ đúng $N = \min(|\mathcal{N}_{\text{cand}}|, n \cdot \max(|\mathcal{P}|, 1))$ ($n = 100$) điểm âm khó nhất vào $\mathcal{N}'$.
- **Tổng hợp hàm mất mát (Eq. 16–20 bài báo + hiệu chỉnh an toàn `Z1`)**:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{cls}} + \mathbb{I}[|\mathcal{P}| > 0] \cdot \left( \mathcal{L}_{\text{radius}} + \mathcal{L}_{\text{offset}} + \lambda_s \mathcal{L}_{SIoU++} \right)$$
  - `cls_loss_mode ∈ {"focal", "refocal"}`: Baseline dùng `focal` chuẩn ($\alpha = 0{,}375, \gamma = 2$); bản nâng cấp dùng `refocal` (Eq. 16–17: nhân trọng số $w = 4$ cho điểm dương khó có $p_j < t = 0{,}9$).
  - $\mathcal{L}_{\text{radius}}$: `SmoothL1Loss` ($\beta = 1/9$ trên bán kính chuẩn hóa hoặc $\beta = 1{,}0\text{ mm}$); $\mathcal{L}_{\text{offset}}$: chuẩn Euclid $L_2$ trung bình trên $\mathcal{P}$.
  - $\mathcal{L}_{SIoU++}$ (`Z1` `[F]`): tính hoàn toàn ở `fp32`, tách đủ 3 miền (rời nhau / **lồng nhau** / cắt nhau) và `clamp` đối số `arccos` vào $[-1 + 10^{-5}, 1 - 10^{-5}]$. Baseline Phase 15 đặt $\lambda_s = 0{,}0$; Phase 18 bật $\lambda_s = 2{,}0$.

#### 15.4 Huấn luyện Baseline, Đánh giá FROC/CPM & Xuất Detector Bundle ONNX `v1.0.0`

- **Huấn luyện (`src/detect/train_det.py` + `notebooks/14_colab_train_detect.ipynb`)**: chạy trên **Colab GPU `L4` (Standard RAM)** với AMP, `batch_size = 4`, `grad_accum = 6` (`effective_bs = 24`), `150–170 epochs` (~5–7 giờ, ~10–14 Compute Units), lưu atomic `last.pt` và `best.pt` (theo `val_cpm`), hỗ trợ `--resume`, `--overfit-steps`, `--max-batches` và tự ngắt phiên `_AUTO_DISCONNECT`.
- **Đánh giá FROC & CPM chuẩn LUNA16 (`src/detect/froc.py`, `src/detect/eval_det.py`)**:
  - Suy luận toàn khối bằng cửa sổ trượt `96³` trên hộp bao phổi + lấy đỉnh cục bộ `MaxPool3d(3)` + **3D Sphere NMS** (`Z10`).
  - Quy tắc khớp dựa trên LUNA16 `[A]` *(bản gốc: `d ≤ r_gt` và bỏ qua dự đoán trùng)*: một dự đoán $(\hat{c}, \hat{r}, s)$ trúng nốt thật $(c_{\text{gt}}, r_{\text{gt}})$ nếu $d(\hat{c}, c_{\text{gt}}) \le \max(r_{\text{gt}}, 3{,}0\text{ mm})$; nếu nhiều dự đoán trúng cùng 1 nốt thật thì chỉ ứng viên điểm cao nhất tính là `TP`, các ứng viên còn lại tính là `FP`; ứng viên rơi vào vùng `annotations_excluded.csv` bị bỏ qua (không tính `TP`, không tính `FP`).
  - Tính đường cong **FROC** và chỉ số **CPM** = trung bình Sensitivity tại đúng 7 mốc `0.125, 0.25, 0.5, 1, 2, 4, 8 FP/scan`, kèm KTC 95% bootstrap theo bệnh nhân (`n_boot = 1000, seed = 2024`), **Recall@Top-K (`K = 1, 3, 5, 10`)** và **Center Error (mm)**.
- **Xuất Detector Bundle ONNX (`src/detect/export_det_bundle.py`)**:
  - Thư mục `models/caafdet-<train_ds>-<config>/<X.Y.Z>/` có cùng chuẩn toàn vẹn như §11.1 (`bundle.yaml` với `task: detect`, `interface_version: 1`, `preproc_version: 2`, `storage_dtype: int16`, `norm_mode: zscore | window`, `in_channels: 1 | 4`, `patch_size_3d: [96, 96, 96]`, `sw_stride_cpu`, `nms_siou_thresh`, `default_score_thresh`; `model.onnx` trục batch động; `weights.pt`; `config_resolved.yaml`; `eval/`; `SHA256SUMS`).
  - **Cổng parity ONNX ↔ PyTorch**: trên 16 cửa sổ 3D thật (gồm cả cửa sổ có nốt và không nốt), `max |M_C_onnx − M_C_torch| ≤ 1e-3`, `max |M_R_onnx − M_R_torch| ≤ 5e-3` mm **trên các ô ứng viên** (`M_C ≥ eval.score_thresh = 0,05` ở ít nhất một bản) và **trùng 100% tập ứng viên Top-5** sau Sphere NMS (lệch tâm `< 0,1 mm`). Không đạt → hủy không ghi bundle. *(v3.15, 2026-12-22, `Z14`: trước đó `ΔM_R` xét mọi ô lưới. Đổi **sau khi** `D3` trượt với `ΔM_R = 0,0057 mm`, `ΔM_C = 1,1e-4`, Top-5 trùng 100%; giới hạn `5e-3` mm giữ nguyên, `ΔM_C` vẫn xét mọi ô, mức lệch bán kính trên mọi ô vẫn ghi ở `max_abs_radius_mm`. Nếu hạ `DECODE_SCORE_FLOOR` của `caafseg.detect` hoặc `eval.score_thresh` xuống dưới `0,05` thì phải kiểm lại parity các bundle với ngưỡng mới.)*
  - **Benchmark CPU 4 luồng (`15.4`, `Z7`)**: đo bảng đánh đổi FROC/CPM vs giây/ca và RAM đỉnh cho `sw_stride ∈ {32, 48, 64}` và `batch ∈ {1, 2}` trên máy tham chiếu 4 vCPU; chốt `sw_stride_cpu` (mặc định `64`) và `max_batch` (mặc định `1`) sao cho tổng RAM tiến trình khi nạp đồng thời cả `caafseg` + `caafdet` **≤ 2,2 GB (< 3 GB)**.

---

### Phase 16 — Tích hợp Baseline Detector vào Ứng dụng (`app/backend` + `app/frontend`)

#### 16.1 Lõi suy luận Detector phía phục vụ (`app/backend/caafseg/detect.py` — không phụ thuộc `torch`)

- Gọi lại trực tiếp `src.detect.coords_3d` (`Z8`) để tính hộp bao phổi (`margin = 20 mm`), resample `1 mm³`, lưu/chuẩn hóa HU đúng `norm_mode` trong `bundle.yaml` (`zscore` theo `(hu_mean, hu_std)` khối phổi hoặc `window [-1000, 400] HU`), cắt lưới cửa sổ trượt `96³` theo `sw_stride_cpu` của bundle, chạy phiên `onnxruntime` CPU dùng lại giữa các request, trích đỉnh cục bộ từng cửa sổ + chạy **3D Sphere NMS** (`Z10`), rồi ánh xạ ngược chính xác từng ứng viên về tọa độ voxel nguyên `(z, y, x)` trên `caafseg.io.Volume` gốc kèm `diameter_mm = 2 * r_mm` và `score`.
- Quản lý qua **`app/models/registry_detect.yaml`** (`DETECT_REGISTRY_PATH`, `Z9`): cùng quy tắc `SHA256SUMS` và tối đa một `stage: production`. Nếu `registry_detect.yaml` rỗng hoặc chưa có `production`, ứng dụng khởi động bình thường ở chế độ *chỉ phân đoạn thủ công/click* (*graceful degradation*).
- **Phiên bản hộp phổi theo bundle (`Z8`, chốt 2026-12-20)**: `coords_3d.lung_bounding_box` có 2 phiên bản (`1` = thuật toán `f35479e` của dữ liệu Phase 15 LUNA16 / NSCLC, `2` = hiện hành, mặc định của `preprocess_3d`); `caafseg.detect` tiền xử lý bằng đúng `preprocessing.lung_box_version` của bundle (bundle v1.0.0 niêm phong ở `CP-15` thiếu trường này → ánh xạ theo mã băm: LUNA16 → 1, LIDC → 2; bundle mới thiếu trường → từ chối nạp).
- **Phiên ORT & bộ nhớ (`Z7`)**: phiên Detector `enable_cpu_mem_arena = False`, `intra_op_num_threads = ORT_NUM_THREADS`, `inter_op_num_threads = 1`, lô `runtime.max_batch` (`DET_MAX_BATCH` ghi đè); khối `1 mm` và mảng trung gian giải phóng ngay khi `detect` trả về; API chỉ cho **một lượt phát hiện tại một thời điểm** (lượt thứ hai → `503 detector_busy` + `Retry-After`).
- **Golden test `16.1` (`app/backend/tests/test_golden_detect.py`)**: trên 5 ca LUNA16 (hướng đơn vị) và 5 ca NSCLC đọc từ DICOM/MHD gốc qua `caafseg.io`, danh sách ứng viên Top-5 của `caafseg.detect` khớp đầu ra PyTorch của cùng run (`|Δscore| ≤ 1e-3`, khoảng cách tâm 3D `≤ 0,5 mm`).

#### 16.2 Mở rộng Hợp đồng REST API (`/api/v1`)

| Phương thức | Đường dẫn | Chức năng & Hợp đồng |
|---|---|---|
| `GET` | `/api/v1/info` | Bổ sung 2 trường không phá tương thích ngược: `detector_available: bool`, `detector_model: str \| null` (`id@version` của bundle detector `production`). |
| `GET` | `/api/v1/models` | Trả thêm danh sách `detectors` từ `registry_detect.yaml` (tách rõ với `bundles` phân đoạn). |
| `POST` | `/api/v1/studies/{id}/detect` | Chạy phát hiện tự động trên ca đang mở; body tùy chọn `{model?, min_score? (mặc định default_score_thresh của bundle), max_candidates?: 10 (1–100)}`; trả `{detector_model, elapsed_s, candidates: [{cid, zyx: [z, y, x], score, diameter_mm}], flags, min_score, n_windows}` (cờ `lung_crop_fallback`, `out_of_domain:*`); trả `503 detector_unavailable` nếu chưa nạp detector, `503 detector_busy` (+ `Retry-After`) nếu đang có lượt khác chạy. Không tạo / sửa phân đoạn nào. Gia hạn TTL phiên (trước và sau lượt chạy); log JSON không chứa PHI (không tọa độ). Proxy: route `@detect` với `DETECT_TIMEOUT` (mặc định `360s`). |
| `POST` | `/api/v1/studies/{id}/segmentations` | Mở rộng tương thích ngược: body nhận thêm trường tùy chọn `seed_source?: "manual_click" \| "auto_detect"` (mặc định `"manual_click"`) và `detector_model?: str \| null`; lưu vào bản ghi phân đoạn và `package.json` để truy vết nguồn gốc điểm khởi tạo (`Z11`). |
| `POST` | `/api/v1/admin/reload-detect-registry` | *(Dùng ở Phase 18.3, cần `ADMIN_TOKEN` qua `Authorization: Bearer`; chưa đặt token → `403`, sai → `401`)* Kiểm SHA-256 + chạy thử 1 cửa sổ `96³` giả trước khi tráo phiên ONNX Detector; lỗi thì giữ nguyên bundle cũ; trả `{swapped, detector_model, previous_model, error}`. |

*(Cập nhật `app/backend/openapi.json` và chạy `pnpm gen:api` để đồng bộ kiểu TypeScript 100%.)*

#### 16.3 Giao diện Web 2 Bước có Bác sĩ Duyệt (`app/frontend`, `Z11`)

- **Nguyên tắc thiết kế thị giác**: tuân thủ nghiêm ngặt hệ thống giao diện workstation nền tối tinh gọn đã chuẩn hóa ở Phase 12 — **không dùng icon nhiều màu sắc hay biểu tượng phức tạp**, chỉ dùng typography rõ ràng, số `tabular-nums`, badge trạng thái phẳng và vòng tròn đánh dấu nét đứt mảnh đơn sắc (`1.5px`) trên canvas.
- **Luồng tương tác 2 bước**:
  1. Ở cột phải (hoặc thanh công cụ AI), thêm khối **"Gợi ý nốt tự động (AI)"** gồm nút **`Quét gợi ý nốt`** (`data-testid="detect-run"`, tự disable kèm chú thích khi `detector_available === false`), nút **`Hủy`** khi đang quét (`AbortController`), và thanh lọc ngưỡng tin cậy `min_score` + nút ẩn/hiện vòng tròn gợi ý trên ảnh.
  2. Khi có kết quả: hiển thị danh sách gọn các ứng viên (`data-testid="detect-item"`): thứ hạng `#1..#K`, lát `z`, đường kính ước lượng (`mm`) và độ tin cậy (`%`). **Chạy quét tự động tuyệt đối không sửa đổi hay làm `dirty` bất kỳ phân đoạn nào đang có**.
  3. Bấm chọn một dòng gợi ý → trình xem tự nhảy tới lát `z` và tâm ứng viên được đánh dấu bằng vòng tròn nét đứt mảnh trên canvas; bấm nút **`Phân đoạn điểm này`** (`data-testid="detect-segment"`) → gọi `POST .../segmentations` tại `(z, y, x)` với `seed_source: "auto_detect"` và `detector_model` → tạo mặt nạ `CAAF-ResUNet` chuẩn để bác sĩ xem số đo hoặc chỉnh tay bằng Brush/Polygon như bình thường.
  4. Luôn hiển thị dòng lưu ý cố định bên dưới danh sách gợi ý: *"Gợi ý tự động có thể bỏ sót nốt hoặc báo nhầm mạch máu — không thay thế việc duyệt toàn bộ các lát CT"* (đủ song ngữ `vi`/`en`).

---

### Phase 17 — Bộ Đánh giá Chuẩn hóa Ghép nối 2 Mô hình (`Detector → CAAF-ResUNet`)

#### 17.1 Công cụ Đánh giá Đầu–Cuối (`app/backend/caafseg/eval/e2e_eval.py`)

- Chạy hoàn toàn trong môi trường `app/backend` (**không cần `torch`**), nạp trực tiếp 1 bundle Detector (`caafdet`) và 1 bundle Segmentor (`caafseg`, mặc định `production v1.0.0`) để đo đúng hệ thống phục vụ thật trên tập `test` LUNA16 và **66 BN `NSCLC-Radiogenomics`** (đọc từ DICOM/MHD gốc).
- **Chấm đồng thời 2 tầng chỉ số (`Z12`)**:
  1. **Tầng 1 — Hiệu năng Detector độc lập**: đường cong FROC (Sensitivity tại 7 mốc `0.125..8 FP/scan`) và **CPM**, **Recall@Top-K (`K = 1, 3, 5, 10`)**, **Sai số định tâm 3D (`Center Error`, mm)** và sai số bán kính (mm) trên các nốt phát hiện trúng, thời gian `detect` trung bình & `p95` (giây/ca).
  2. **Tầng 2 — Hiệu năng Ghép nối `Detector → CAAF-ResUNet`** theo 2 giao thức khóa cứng trước khi chạy (`Z12`):
     - **`Auto Top-1`** *(tự động hoàn toàn)*: truyền ứng viên có `score` cao nhất của ca vào `caafseg.segment`.
     - **`Assisted Top-K` (`K = 3` và `K = 5`)** *(mô phỏng bác sĩ chọn từ 3 hoặc 5 gợi ý đầu trên UI)*: nếu trong Top-$K$ có ít nhất 1 ứng viên rơi trúng khối u mục tiêu ($d(\hat{c}, c_{\text{gt}}) \le \max(r_{\text{gt}}, 3{,}0\text{ mm})$), truyền ứng viên trúng có `score` cao nhất vào `caafseg.segment`; nếu không có ứng viên nào trúng → ca đó ghi nhận **`Miss` (`Dice 3D = 0`)**.
     - Với mỗi giao thức, báo cáo: **Tỷ lệ bỏ sót (`Miss rate`, %)**, **Dice 3D toàn tập** (66 BN, ca trượt = 0), **Dice 3D có điều kiện trên các ca trúng**, sai số thể tích & đường kính 2D, và tổng thời gian `detect + segment` (giây/ca), kèm KTC 95% bootstrap theo bệnh nhân (`n_boot = 10000, seed = 2024`).

- **Vận hành** (bản cài đặt 2026-12-20): đọc CT gốc bằng `caafseg.io.read_volume`; khớp ứng viên ↔ nốt trong **tọa độ thế giới (mm)** bằng chính `src.detect.froc` (`hit_matrix`, `match_scan`, `summarize`, `bootstrap_cpm`); Tầng 1 giải mã `score ≥ 0,05`, ≤ 100 ứng viên (như `eval_det`); Tầng 2 dùng đúng danh sách giao diện hiện (`score ≥ --min-score`, mặc định `default_score_thresh` của bundle, ≤ 10 gợi ý). NSCLC: nốt thật = trọng tâm 3D mặt nạ SEG, `r = d_2D / 2` (như `preprocess_3d`); LUNA16 thô không có SEG 3D nên Tầng 2 chỉ chạy trên NSCLC (ghi `available: false`). Ca phân đoạn thất bại (`SegmentError`) = trúng với Dice 0 (`seg_failure`). Biến môi trường: `ORT_PROVIDER` (`cpu` mặc định | `cuda`, áp cho cả `OnnxModel` và `OnnxDetector`, thiếu CUDA → rơi về CPU kèm cảnh báo), `DET_MAX_BATCH`, `E2E_EVAL_RESUME=1` (cache JSON atomic từng ca ở `<out-dir>/.cache/<tag>/`), `E2E_EVAL_TAG`. Đầu ra `<out-dir>/e2e_<tag>.{md,json}` (`<tag>` = `baseline_v<ver>` khi Detector là `production`) + `e2e_<tag>_<ds>_{candidates,nodules,froc,scans}.csv` + `e2e_<tag>_nsclc_cases.csv`; JSON lưu `per_patient` (điểm TP/FP Tầng 1, Dice Tầng 2 theo BN) để chấm cổng §17.3 ghép cặp theo BN bằng hàm thuần `check_promotion_gates(candidate_report, baseline_report, *, parity_passed, peak_rss_mb, has_model_card, sha256_ok)`. Notebook `15_colab_e2e_eval.ipynb` (Phụ lục B 7).

#### 17.2 Báo cáo Mốc chuẩn Baseline & Phân rã Nguồn Sai số (`reports/detect/e2e_baseline_v1.0.0.md`)

- Đặt bảng ghép nối `e2e_baseline_v1.0.0.md` cạnh bảng `reports/external/click_eval.md` (`jitter = 0 px`: Dice 3D = `71,4%`, `failure = 0,0%`) trên cùng 66 BN NSCLC để **tách định lượng 3 thành phần**:
  1. **Sụt giảm do bỏ sót của Detector**: chênh lệch giữa Dice 3D toàn tập và Dice 3D trên nhóm trúng (= ảnh hưởng của `Miss rate`).
  2. **Sụt giảm do lệch tâm tự động**: chênh lệch giữa Dice 3D trên nhóm trúng của Detector và Dice 3D khi click tâm thật (`jitter = 0 px` của `11.5`, đối chiếu với `jitter = 3, 6 px`).
  3. **Giới hạn nội tại của Segmentor**: phần chênh lệch từ `100%` xuống `71,4%` đã phân tích ở Phase 10–11.

#### 17.3 Tiêu chí Thăng hạng Mô hình Detector Khai báo trước (`SPECS §17.3`)

> Ba cổng dưới đây là hồ sơ đã khóa của `D1..D3`. Bộ phát hiện sau v2.0.0 áp dụng bảng G1–G6 ở §14.2.

Một bundle Detector ứng viên mới chỉ được thăng hạng thay thế bundle Detector `production` hiện hành khi đạt đồng thời trên cùng bộ `e2e_eval.py`:
1. **Trên tập `test` nội bộ LUNA16**: chỉ số **CPM** tăng, hoặc cận dưới KTC 95% bootstrap của hiệu `ΔCPM` (mới − cũ) `> −0,01` (không giảm quá 1 điểm %).
2. **Trên 66 BN `NSCLC-Radiogenomics` ngoại viện**: `Recall@Top-5` không giảm, và cận dưới KTC 95% bootstrap theo bệnh nhân của hiệu **`ΔDice 3D` ghép nối (`Assisted Top-5`, mới − cũ) `> −1,0` điểm %** (khuyến nghị thăng hạng chính thức khi cải thiện dương có ý nghĩa hoặc giảm rõ tỷ lệ giả dương/độ trễ).
3. **Vận hành & Toàn vẹn**: Parity ONNX đạt (§15.4); thời gian `detect` trên CPU 4 luồng và tổng RAM đỉnh (`caafseg + caafdet ≤ 2,2 GB`) vẫn nằm trong ngân sách vận hành (`Z7`); có model card và `SHA256SUMS` hợp lệ.

---

### Phase 18 — Phục dựng Đối chứng Công bằng `CAAF-ResUNet` theo Lát (`Slice-level`)

- Chạy đầy đủ ma trận cấu hình bài báo gốc `CAAF-ResUNet` (*Medicina* 2025, 61, 1126) theo đúng chế độ chia lát ngẫu nhiên `mode = "slice"` (`seed = 2024`, `test = 1.200` patch) trên **mã đóng băng `v3.3-phase8-freeze`** cho cả **LUNA16** (11 cấu hình) và **LIDC-IDRI** (8 cấu hình tương ứng cột theo bệnh nhân), từ `data/processed_s1_slice/{luna16,lidc}/`.
- Xuất báo cáo đối chiếu song song **3 cột (`Theo lát` | `Theo bệnh nhân` | `Bài báo gốc`)** tại `reports/compare_slice_vs_patient.md` và cập nhật `README.md`. **Quy tắc chống rò rỉ**: các checkpoint `slice-level` (`*__s1-slice`) chỉ dùng để đối chứng học thuật công bằng 1–1 với bài báo gốc, **tuyệt đối không xuất lên `app/models/registry.yaml` và không chấm ngoại viện NSCLC**.

---

### Phase 18B — Tái hiện Giao thức Dữ liệu Cắt dịch tâm (`BCBIC`) của Bài tiền nhiệm [12] trên LUNA16 *(chặng E — Phản biện Công bằng Bài báo 1)*

> **Nguồn:** [12] = Lai, K.D.; Le, T.H.; Nguyen, T.T. *ResUNet Model Enhanced with Multiple Attention Mechanisms for Effective Pulmonary Nodule Segmentation in CT Images*. VNU J. Sci. Comput. Sci. Commun. Eng. **41**(1), 2025, 1–29, DOI `10.25073/2588-1086/vnucsce.3423` (`docs/PDF/vnucsce-41-1-3423_PCAM-ResUNet_ref12.pdf`; bài **không công bố mã nguồn**). Điểm mù & giả định: `OPEN_ISSUES.md` `N1` (cập nhật 2026-12-21) và **`W1–W7`** (Mục I6). Toàn bộ §18B.1–18B.5 được **khóa trước khi dựng dữ liệu**; mọi thay đổi sau đó chỉ để sửa lỗi cài đặt và phải ghi lại lý do.

#### 18B.0 Mục tiêu, bằng chứng & phạm vi

- **Câu hỏi:** khoảng cách Dice giữa bài báo (LUNA16 `90,88%`) và dự án đến từ **mô hình** hay từ **giao thức dữ liệu**?
- **Bằng chứng từ [12]** (§4.1.2–4.1.3, Figure 11–12, Eq. 7, Table 1–2):
  - 1.186 lát 512×512 (1 lát cho mỗi nốt `annotations.csv`) × **10 bản cắt dịch tâm** 64×64 = `11.847` mẫu (train `9.847` / test `2.000`). Bài không nêu cách chia theo bệnh nhân.
  - Table 2 của [12] cho Dice ResUnet++ `83,89` / PAM `82,79` / CAM `84,44` / PCAM `85,96`, trùng khít 4 dòng đầu Table 7 của bài CAAF. Bài CAAF (Table 4) ghi LUNA16 train `9.800` / test `1.200`.
- **Dấu vân tay đo được (2026-12-21)** trên 1.182 nốt đã ghép của dự án × 10: nhóm `< 5 / 5–<10 / ≥ 10 mm` = `2.700 / 6.320 / 2.800`, so với Table 1 của [12] là `2.700 / 6.330 / 2.817`.
- **Bản chất:** đây là **thí nghiệm độ nhạy**, không thay các bảng chính. Bảng 5–7 chuẩn vẫn là theo bệnh nhân (Phase 8), đối chứng theo lát là Phase 18.
- **Phạm vi dữ liệu: chỉ LUNA16** *(quyết định chủ dự án 2026-12-21)*. **Không áp dụng cho LIDC-IDRI**, vì 3 lý do:
  1. **[12] không dùng LIDC.** Trong toàn văn, LIDC chỉ xuất hiện ở phần tổng quan và bảng trích kết quả của nhóm khác.
  2. **Số mẫu LIDC của bài CAAF (`13.928 + 1.200 = 15.128`) không cho dấu vân tay BCBIC rõ ràng.** Đếm trên `data/interim/lidc/patches.csv` (2.647 nốt, 872 bệnh nhân, 2026-12-21), các trùng hợp gần nhất chỉ về các hướng khác nhau. Vì vậy chạy BCBIC trên LIDC là đoán giao thức, không phải tái hiện:

     | Cách dựng dữ liệu LIDC | Số mẫu | So với bài CAAF |
     |---|---:|---|
     | Mọi lát, nốt ≥ 1 bác sĩ (cách hiện tại, Phase 5B) | `14.664` | tổng `15.128`, thiếu 3% |
     | 10 bản cắt × nốt ≥ 1 bác sĩ (`2.647` nốt) | `26.470` | gần gấp đôi |
     | 10 bản cắt × nốt ≥ 2 bác sĩ (`1.877` nốt) | `18.770` | dư 24% |
     | 10 bản cắt × nốt ≥ 3 bác sĩ (`1.389` nốt) | `13.890` | gần số train `13.928`, nhưng không còn chỗ cho `1.200` mẫu test |
     | 10 bản cắt × nốt ≥ 4 bác sĩ (`909` nốt) | `9.090` | thiếu 40% |

  3. **Dice của B-rand không đo mức cải thiện mô hình**, vì tập test chứa bản dịch vài pixel của chính các lát có trong train. Chạy B-rand trên LIDC chỉ cho ra một con số rò rỉ lớn hơn, với chi phí khoảng 3,8 lần dữ liệu LUNA16 theo bệnh nhân (≈ 5 giờ mỗi run có PAM trên `L4`, ≈ 80 units cho 8 run).
- **Câu hỏi liên quan được trả lời ở chỗ khác:**
  - Khoảng lệch LIDC (`caaf_hausdorff` `75,49` so với `85,92` của bài báo) được đo phần do rò rỉ theo lát ở **Phase 18.3**.
  - Câu hỏi "dịch tâm khi train có cải thiện mô hình thật không" được kiểm ở **Phase 20**: nhiễu tâm/bán kính chỉ áp lên train, hiệu chỉnh từ sai số Detector trên `val`, chấm trên tập test chuẩn theo bệnh nhân của LUNA16 và LIDC cùng NSCLC.
  - Kết quả B-pat của Phase 18B chỉ là tín hiệu sớm tham khảo, vì tập test của nó khác tập chuẩn.
- **Mã đóng băng:**
  - Dùng nguyên `src/models`, `src/losses`, `src/train.py`, `src/evaluate.py`, `src/metrics.py`, `configs/*.yaml` gốc, `make_splits`, `pack_h5`.
  - Chỉ thêm tệp mới: `src/data/make_bcbic.py`, `configs/bcbic/luna16_bcbic.yaml`, `tests/test_bcbic.py`, `tools/report_bcbic.py`.
  - `make_bcbic` chỉ **import** (không sửa) `build_jobs`, `build_luna_clusters`, `match_clusters`, `MATCH_COLUMNS` của `preprocess_luna16`; `extract_scan_patches` (dùng cho khứ hồi), `merge_by_scan`, `save_scan_outputs`, `DONE` của `preprocess_lidc`; `crop_patch`, `floor_hu`, `compute_nodule_diameters`, `compute_patch_morphology`, `run_parallel`, `save_json_atomic` của `ct_utils`; `make_splits` (chạy trước 2 cách chia).
  - Kiểm `git diff v3.3-phase8-freeze` trên các tệp đóng băng = 0 dòng.

#### 18B.1 Thuật toán & tham số khóa

| Bước | Theo [12] | Hiện thực của dự án | Nhãn |
|---|---|---|---|
| Nốt | 1.186 nốt `annotations.csv` | 1.182 nốt đã ghép 1-1 với cụm DICOM-SEG ở Phase 5 (`data/interim/luna16/patches.csv` + `match_report.csv`); 4 nốt không ghép được bị loại như Phase 5 | `[P]`/`[A]` |
| Chọn lát | "1186 slice images", không nói lát nào | Lát chứa tâm annotation $z_{ann} = \operatorname{round}(\text{world→voxel}(\text{coordZ}))$; nếu mask đồng thuận của nốt tại $z_{ann}$ rỗng thì lấy lát gần nhất có mask (hòa → lát có diện tích lớn hơn); ghi `z_shift` | `[A]` `W1` |
| Tâm gốc $(C_x, C_y)$ | Tọa độ tâm trong annotation | $\operatorname{round}(\text{world→voxel}(\text{coordX}, \text{coordY}))$ qua `MhdGeometry`; ghi khoảng cách tới trọng tâm 2D của mask | `[P]` `W2` |
| Độ lệch | $X \sim \mathcal{U}\{a..b\}$ (Eq. 7); dải phụ thuộc $D$, $W$ sao cho nốt nằm trong khung | $d_x, d_y$ độc lập $\sim \mathcal{U}\{-m..m\}$ với $m = \max(0,\ W/2 - 1 - r_{px} - \text{margin})$, $r_{px} = \lceil D_{mm} / (2\min(s_x, s_y)) \rceil$, $W = 64$, `margin = 2` px. Chấp nhận khi 100% mask của nốt đích tại lát đó nằm trong khung và cách mép ≥ `margin`; tối đa `max_tries = 100` lần mỗi bản, quá thì dùng $(0, 0)$ và đặt `fallback = true` | `[A]` `W3` |
| Số bản | 10 bản cho mỗi lát gốc | `n_crops = 10` cặp $(d_x, d_y)$ **khác nhau** (rút không hoàn lại; nếu tập offset hợp lệ có < 10 phần tử thì cho lặp, đặt `repeat = true`); không ép có bản đúng tâm | `[P]`/`[A]` `W4` |
| Ngẫu nhiên | Không nêu seed | `np.random.default_rng([seed, crc32("<series_uid>/<nodule_key>")])`, `seed = 2024`: tất định, không phụ thuộc thứ tự scan hay số worker | `[A]` |
| Ảnh & mask | Không nêu nguồn mask, cửa sổ HU | Giống hệt Phase 5: CT `.mhd` spacing gốc, `hu_floor` / `pad_value_hu = -1000`, mask đồng thuận ≥ 50% (hàm đóng băng), `include_other_nodules: true`, cửa sổ `[-1000, 400] → [0, 1]` tại `pack_h5` | `[A]` `W5` |
| Định danh | — | `patch_id = <patient>_sNN_nNN_zNNN_cK` (`K = 0..9`); cột thêm vào `patches.csv`: `src_patch_id` (= `patch_id` Phase 5 của lát gốc, dùng gom 10 bản), `crop_k, dx, dy, m_px, r_px, z_ann, z_shift, ann_cx, ann_cy, ann_dist_px, n_reject_outside, n_reject_dup, fallback, repeat, fully_inside` | — |

Tệp tham số `configs/bcbic/luna16_bcbic.yaml` nằm trong thư mục con mới, không chạm `configs/*.yaml` gốc:

```yaml
bcbic:
  n_crops: 10              # [P] [12] §4.1.3: 10 ảnh cắt cho mỗi ảnh gốc
  crop_size: 64            # [P]
  slice_rule: ann_center   # [A] W1 — lát chứa tâm annotation (fallback lát có mask gần nhất)
  center_rule: ann         # [P] W2 — tâm theo annotations.csv, không theo trọng tâm mask
  margin_px: 2             # [A] W3
  max_tries: 100           # [A] W3
  distinct_offsets: true   # [A] W4
  include_centered: false  # [A] W4
  seed: 2024               # [A]
```

#### 18B.2 Dựng dữ liệu & chia tập (Local `D:\` → `E:\`, 0 unit)

```powershell
uv run python -m src.data.make_bcbic --raw-dir <D:\...\LUNA16> --lidc-dir <D:\...\LIDC-IDRI> --index-dir data/index --src-interim-dir data/interim/luna16 --out-dir data/interim/luna16_bcbic --config configs/data.yaml --bcbic-config configs/bcbic/luna16_bcbic.yaml
uv run python -m src.data.make_splits --index data/interim/luna16_bcbic/patches.csv --out data/splits_bcbic_rand/luna16.json --mode slice
uv run python -m src.data.make_splits --index data/interim/luna16_bcbic/patches.csv --out data/splits_bcbic_pat/luna16.json --mode patient
uv run python -m src.data.pack_h5 --interim-dir data/interim/luna16_bcbic --splits data/splits_bcbic_rand/luna16.json --out-dir data/processed_bcbic_rand/luna16
uv run python -m src.data.pack_h5 --interim-dir data/interim/luna16_bcbic --splits data/splits_bcbic_pat/luna16.json --out-dir data/processed_bcbic_pat/luna16
```

- **Resume:** theo `_DONE` từng scan như Phase 5. Đầu ra cùng định dạng Phase 5: `{patches_hu.npy, masks.npy, patches.csv, match_report.csv, errors.csv, bcbic_summary.json, qc_crops.png, by_scan/}`. Lần chạy thử `--limit 3` (2026-12-21): 3 scan, 7/7 nốt → 70 patch, khứ hồi 87/87 patch Phase 5 trùng từng bit, ~11 s/scan với `--workers 1` (ước tính toàn bộ ~80 phút với `--workers 2`, như Phase 5).
- **Vết kiểm toán:** `bcbic_summary.json` ghi `git.head`, trạng thái git của `luna16_bcbic.yaml` (`clean` khi đã commit) và SHA-256 của tệp tham số.
- **Chia tập (`W6`):**
  - **B-rand** (`--mode slice`): xáo theo patch, mô phỏng [12].
  - **B-pat** (`--mode patient`): 0% rò rỉ bệnh nhân.
  - Cả hai: `seed = 2024`, test `1.200` (`[P]` Table 4 bài CAAF), val 10% phần còn lại (`[A]`).
  - Giữ đủ `11.820` mẫu, không cắt về `11.000`, vì không biết bài báo bỏ 820 mẫu nào. Dự kiến B-rand: train `9.558` / val `1.062` / test `1.200`.
- **Lên Colab:** up 2 thư mục `data/processed_bcbic_{rand,pat}/` lên Drive. Notebook 10/11 **không đổi cấu trúc**, chỉ đặt `DRIVE_DATA_SUBDIR` và `RUN_QUEUE`.

#### 18B.3 Kiểm tra dấu vân tay bắt buộc (trước khi lên GPU, ghi vào `bcbic_summary.json`)

1. `n_nodules = 1.182`, `n_patches = 11.820`, `0` lỗi.
2. Nhóm đường kính theo `diameter_mm` của annotation (`< 5`, `5–<10`, `≥ 10 mm`): `2.700 / 6.320 / 2.800`. Ghi chênh lệch so với Table 1 của [12]; **không chỉnh tham số để khớp**.
3. **Khứ hồi:** dựng lại thể tích + mask, cắt đúng tâm 3D và lát của Phase 5. Kết quả phải trùng từng bit với `data/interim/luna16` (cả HU lẫn mask) trên 100% lát được chọn, chứng minh mask đồng thuận không đổi.
4. Ràng buộc trong khung: `fully_inside = 100%`, trừ nốt có $m = 0$ vì quá lớn (báo cáo số ca). `fallback` và `repeat` báo cáo số ca (kỳ vọng `0`).
5. Phân phối độ lệch: gộp $u = (d + m) / (2m + 1)$ của mọi bản có $m \ge 3$, kiểm định KS so với $\mathcal{U}(0, 1)$. Chỉ báo cáo; nếu $p < 0{,}001$ thì rà lại lỗi cài đặt.
6. Thống kê rò rỉ (`split_preview`, chạy trước bằng chính hàm `make_splits` với khối `split` của `configs/data.yaml`; tệp split ghi bằng CLI sau đó phải trùng kết quả này):
   - B-rand: % patch test có ít nhất 1 bản cùng lát gốc nằm trong train (kỳ vọng ≈ 100%).
   - B-pat: `patient_overlap = 0`.
7. Lưới ảnh QC `<out-dir>/qc_crops.png`: 10 bản của 6 nốt chọn tất định, để so mắt với Figure 12 của [12].

#### 18B.4 Ma trận chạy (Colab `L4`, mã đóng băng)

Cấu hình `[P]` gốc, `seed 42`, 100 epoch, StepLR 30/0,1. Bảng chính lấy ckpt `last`, ckpt `best` để đối chiếu. Tên run `<cfg>_s42__bcbic-rand` hoặc `<cfg>_s42__bcbic-pat`.

- **Đợt 1 (bắt buộc, 8 run):** `{baseline_resunetpp, pcam_dice, caaf_dice, caaf_hausdorff}` × `{B-rand, B-pat}`.
- **Đợt 2 (có điều kiện, 7 run):** `{pa_resunet, ca_resunet, pcam_sobel, pcam_laplacian, pcam_hausdorff, caaf_sobel, caaf_laplacian}` × B-rand. Chủ dự án quyết định sau báo cáo đợt 1. **Không dùng kết quả test để chỉnh `W1–W7` hay cấu hình.**
- **Ước lượng chi phí** (tỉ lệ thuận số patch train, ≈ 1,6× LUNA16 theo bệnh nhân):
  - run có PAM ≈ 2,2 giờ, `baseline_resunetpp` ≈ 0,5 giờ;
  - đợt 1 ≈ 14 giờ L4 (~38 units), đợt 2 ≈ 13–14 giờ (~37 units);
  - đo lại thực tế sau run đầu tiên.
- **Đánh giá:** notebook 11 với `SPLIT = "test"`, `CKPTS = ["last", "best"]`.

#### 18B.5 Báo cáo & quy tắc đọc kết quả (khóa trước khi chạy)

- **Công cụ:** `tools/report_bcbic.py` (hậu kiểm, chỉ đọc `results.json` / `per_patch_metrics.csv`), sinh ra `reports/compare_bcbic.md` và `reports/stats/bcbic_summary.json`.
- **Bảng:** mỗi cấu hình × `{Theo bệnh nhân (P8) | Theo lát (P18) | B-pat | B-rand | Bài báo CAAF / [12]}`, gồm Dice, IoU, Sensitivity, Pred/GT, `Dice < 50`.
- **Đại lượng chính:** $\Delta_{leak} = \text{Dice(B-rand)} - \text{Dice(B-pat)}$, tức cùng dữ liệu, chỉ khác cách chia.
- **Đơn vị thống kê:** báo cáo song song theo patch, theo lát gốc (gom 10 bản `_cK`) và theo bệnh nhân. Kiểm định ghép cặp chỉ làm ở mức lát gốc / bệnh nhân.
- **Lưu ý diễn giải:**
  - Test B-* chỉ gồm lát chứa tâm annotation (thiết diện lớn, dễ hơn). Vì vậy B-pat khác "Theo bệnh nhân" **không** phải do rò rỉ.
  - Huấn luyện 2 giai đoạn (512×512 → 64×64) chỉ có ở [12], bài CAAF không nhắc, nên **không mô phỏng**.
- **Khung kết luận:**
  - Nếu B-rand tiến gần mức bài báo trong khi B-pat ≈ mức chuẩn → khoảng cách chủ yếu do giao thức dữ liệu.
  - Nếu cả hai đều thấp → nguyên nhân nằm ngoài giao thức dữ liệu.
- **Quy tắc chống rò rỉ:** checkpoint `__bcbic-*` chỉ dùng phản biện học thuật. Không đưa vào `registry.yaml`, không dùng làm khởi tạo cho Phase 20. Ngoại lệ duy nhất (chủ dự án duyệt 2026-12-23): hai bundle trong `models_bench/` để chấm đối chứng ngoại viện ở §20.7.

---

### Phase 19 — Phục dựng Đầy đủ Chuỗi Tối ưu `SCPM-Net` (`D1..D3`) *(kế thừa §18.1–18.3 của SPECS v3.11–v3.12)*

#### 19.1 Chuỗi Cải tiến theo Từng Khối (`Ablation` có kiểm soát trên Colab `L4`)

Tất cả các lượt huấn luyện cải tiến đều dùng **cùng chia tập `detect_luna16.json`**, cùng seed `42`, và **chỉ dùng tập `val` LUNA16 để chọn checkpoint / siêu tham số** (`Z12`):
- **`D0` (`scpm_baseline.yaml` — đã có từ Phase 15)**: `channels=[16,32,64,128]`, 1-level head (`24³`), `GroupNorm`, Top-$K=7$ + OHEM + Focal Loss, $\lambda_s = 0$.
- **`D1` (`scpm_se_coord_refocal.yaml`)**: bật **`coord_maps: true` + `se_3d: true` + `dilated_fusion: true` + `Re-Focal Loss`** (tái lập đóng góp của Table 1 (chiến lược loss) & Table 2 (SE, tọa độ) trong bài báo `SCPM-Net`, trên kiến trúc của dự án).
- **`D2` (`scpm_full_sioupp.yaml`)**: bật tiếp **`two_level_head: true` (`24³ + 48³`) + hàm mất mát hình cầu $\mathcal{L}_{SIoU++}$ ($\lambda_s = 2{,}0$, bản 3 miền an toàn `Z1`)** và nâng kênh `[24, 48, 96, 192]` (đủ các thành phần của `SCPM-Net` ở Table 3 nhưng **khác kiến trúc tác giả**; bản đúng kiến trúc là `D4`, §19B).
- **`D3` (`scpm_full_aug3d_cos.yaml`)**: bổ sung **3D Augmentation bảo toàn hình cầu** (lật ngẫu nhiên 3 trục, xoay $90^\circ$ trong mặt phẳng axial, co giãn đẳng hướng `scale ∈ [0.85, 1.15]` có nhân đồng bộ bán kính $r^*$, dịch nhẹ độ sáng/nhiễu HU) + lịch **`CosineAnnealingLR`** (áp dụng bài học chống lệch miền NSCLC từ `imp-karimi-aug-cos` của Phase 8–10). *(Tùy chọn chạy thêm cấu hình thắng trên `detect_lidc.json` với kiểm tra 0% trùng `patient_id` `val`/`test` theo `Z2`.)*

#### 19.2 Đối sánh Thống kê với Bài báo `MedIA 2022` (`reports/detect/ablation_scpm.md`)

- **Công cụ:** `tools/report_detect_ablation.py`, tính lại mọi số từ `candidates.csv` theo hai luật chấm và đối chiếu `results.json`. Phần ghép nối `End-to-End` thực hiện ở §20.7.

- Chấm FROC/CPM trên `test` LUNA16 cho `D0..D3`; chọn ứng viên tốt nhất theo `val_cpm` (và đạt trần CPU `Z7`) để xuất bundle ONNX ứng viên mới.
- Chạy `caafseg.eval.e2e_eval` trên Colab GPU `T4` đối sánh ghép cặp trực tiếp với Baseline `v1.0.0` (kiểm định Wilcoxon signed-rank ghép cặp theo bệnh nhân $n = 66$ có hiệu chỉnh Holm cho `End-to-End Dice 3D` và `Center Error`, kèm bootstrap hiệu `ΔCPM`). Việc thay nóng cặp mô hình tốt nhất vào Web App được hợp nhất thực hiện tại **Phase 20.3** sau khi hoàn tất cải tiến Segmentor.

---

### Phase 19B — Chuẩn hóa Kiến trúc `SCPM-Net` theo Mã Chính thức của Tác giả (`D4`, tùy chọn `D5`) *(chặng D/E — Phản biện Bài báo 2; đặc tả khóa 2026-12-22, trước khi huấn luyện)*

> **Nguồn:** bài báo `docs/PDF/2104.05215v2.pdf` (§3.1–3.5, Hình 1, Table 1–5) và mã kiến trúc chính thức `https://github.com/HiLab-git/SCPM-Net` (`SCPMNet.py`, `siou_plus_plus_loss.py`). Tác giả **không** công bố mã huấn luyện, gán nhãn hay suy luận trong kho đó.

#### 19B.0 Lý do & phạm vi

Đối chiếu ngày 2026-12-22 cho thấy `D0..D3` đúng công thức loss, siêu tham số chính và lịch học của bài, nhưng **khác kiến trúc**. Vì vậy `D0..D3` chỉ được gọi là "bộ phát hiện xây dựng dựa trên `SCPM-Net`". Phase 19B thêm đúng **một** run bắt buộc trên kiến trúc của tác giả, không chạy lại chuỗi ablation.

| Mục | Mã chính thức / bài báo | `D0..D3` |
|---|---|---|
| Lưới dự đoán | Cả hai đầu ra ở `48³` (`R = 2 mm`) theo mã và Hình 1 | `D0`, `D1`: `24³`; `D2`, `D3`: `24³ + 48³` |
| Độ sâu encoder | `48³ → 24³ → 12³ → 6³` sau thân `96³` | `96³ → 48³ → 24³ → 12³` |
| Decoder & đầu ra | FPN 64 kênh cộng gộp, 3 lớp `1³` dùng chung cho hai đầu ra | U-Net ghép kênh, 3 nhánh riêng mỗi mức |
| Tọa độ | Ghép sau FPN ở `48³, 24³, 12³, 6³` | Ghép trong encoder ở `96³ … 12³` |
| SE | `Linear(C, C)`, không giảm kênh, ReLU | Giảm 4 lần, SiLU |
| Chuẩn hóa / kích hoạt | `BatchNorm3d` / ReLU | `GroupNorm(8)` / SiLU |
| Số tham số | 3.140.517 | `D0` 2.804.901; `D1` 4.166.913; `D2`, `D3` 9.786.436 |
| Loss bán kính, số epoch | `β = 1/9` trên bán kính chuẩn hóa; 170 epoch | `β = 1` theo mm; 160 epoch |

Bằng chứng về lưới: với `K = 7` trên 1.186 nốt LUNA16, **52,7%** điểm dương nằm ngoài nốt khi `R = 4 mm`, so với **4,6%** khi `R = 2 mm`. Đây là giả thuyết giải thích độ nhạy thấp ở nốt nhỏ, chưa phải kết luận.

#### 19B.1 Kiến trúc khóa (`model.arch: cpmnet`, lớp `CPMNet` trong `src/detect/model.py`)

**Quy tắc chọn nguồn (`Z13`)**: chữ và Hình 1 cùng nói → theo bài báo; bài mơ hồ hoặc chữ và hình mâu thuẫn → theo mã chính thức.

- **Thân**: 2 × (`Conv3d 3³` 32 kênh + chuẩn hóa + ReLU) ở `96³` → `MaxPool3d(3, stride 2, pad 1)` → SE.
- **Encoder**: 4 tầng khối dư `[2, 2, 3, 3]`, kênh `[32, 64, 64, 64]`, tầng 2–4 giảm mẫu bằng `stride = 2`; SE sau tầng 1–3; khối gộp giãn nở (`dilation 1, 2, 3`, trọng số softmax học được, lớp `SAC`) ở đáy `6³`.
- **FPN** 64 kênh: `1³` lateral → phóng `nearest` ×2 rồi cộng → `3³` ở 4 mức.
- **Tọa độ**: 3 kênh `AvgPool3d` xuống từng mức, ghép vào đầu ra FPN rồi `Conv3d 3³` về 64 kênh.
- **Hai đầu ra đều ở `48³`**: `Cls1/Reg1/Off1` từ mức `P2`; `Cls2/Reg2/Off2` từ nhánh giải mã cuối (`6³ → 12³ → 24³ → 48³`, cộng gộp). Ba lớp `Conv3d 1³` dùng chung. `level_strides = [2, 2]`; tên đầu ra ONNX `*_s2` và `*_s2b`; gộp hai mức bằng Sphere NMS như `Z10`.
- **Giữ khác mã gốc có chủ ý**: `GroupNorm(8)` thay `BatchNorm3d` (batch vật lý 4, `Z5` `[A]`); khối `SAC` bật ở đáy encoder theo chữ §3.1 và Hình 1 (mã gốc khai báo nhưng để tắt); bias lớp phân loại `-2,19` và `r = softplus(r̂) + 1 mm` (`Z1`); tọa độ chuẩn hóa theo hộp phổi (`[A]`).
- Khóa mới (`arch`, `fpn_channels`, danh sách `blocks_per_stage`, `upsample: nearest`) là **tùy chọn**: vắng mặt thì giữ nguyên hành vi `D0..D3`, nên các run đang chạy vẫn `--resume` được.

#### 19B.2 Ma trận chạy (Colab `L4`)

| Nhãn | Config | Tương ứng bài báo | Trạng thái |
|---|---|---|---|
| **`D4`** | `configs/detect/scpm_official.yaml` | `SCPM-Net` = `CPM-Net + L_SIoU++` (`λ_s = 2`), cấu hình tốt nhất của Table 3–4 | **Bắt buộc, 1 run** |
| `D5` | `configs/detect/cpm_official.yaml` | `CPM-Net` (`λ_s = 0`) | Tùy chọn, chỉ để tách đóng góp của `L_SIoU++` |

- Cùng `detect_luna16.json`, seed `42`, batch hiệu dụng `4 × 6 = 24`, SGD, `paper_step`, **170 epoch** `[P]`, Re-Focal `w = 4, t = 0,9`, OHEM `n = 100`, `K = 7`, `β = 1/9`. Không augmentation (bài không nêu).
- Suy luận giữ `eval.sw_stride = 64` như `D0..D3` để so sánh cùng thước đo. Chấm thêm một lần `--stride 24` `[P]` cho `D4` vào `--out-dir` riêng là tùy chọn; không dùng kết quả này để chọn mô hình.
- Chọn checkpoint chỉ theo `val_cpm` (`Z12`). Kết quả `test` của `D4` được báo cáo dù cao hay thấp hơn `D0..D3`; không chỉnh config rồi chạy lại dựa trên `test`.

#### 19B.3 Kiểm chứng trước khi huấn luyện & cách báo cáo

1. Đặt `norm: batchnorm`, `dilated_fusion: false` → đúng **3.140.517** tham số, và sau khi chép trọng số từ `scpmnet18()` thì hai đầu ra trùng mã gốc ở cả chế độ `train` lẫn `eval`.
2. `D0..D3` không đổi: trọng số khởi tạo, đầu ra, loss và gradient trùng từng bit trước và sau khi sửa mã.
3. Parity ONNX ↔ PyTorch với hai mức cùng bước lưới; `pytest tests/test_detect_*.py` xanh.
4. Bảng §19.2 mở rộng thành `D0..D4` (và `D5` nếu chạy). Cột "Bài báo" ghi rõ giao thức khác nhau: bài dùng 10-fold (CPM `89,2`) và 9 tập con để train, dự án dùng 1 lần chia `575 / 129 / 184` ca. Báo cáo thêm CPM theo luật LUNA16 gốc (`d ≤ r_gt`, bỏ qua dự đoán trùng) cạnh luật của dự án (`d ≤ max(r_gt, 3 mm)`, dự đoán trùng tính `FP`).

---

### Phase 20 — Đóng góp Kiến trúc Mới: `RGSN-CAAFNet-2.5D` (*Radius-Guided Scale-Normalized 2.5D Fast-CAAF-ResUNet*) & Thay nóng Cặp Mô hình Tốt nhất

*(Đặc tả kỹ thuật đã khóa ngày 2026-12-20 trên cơ sở đồng thuận phản biện độc lập 2-AI `Gemini 4 Carbon` × `Claude Opus 5.5` và 3 phép đo thực nghiệm chỉ đọc trên tập nội bộ `train`/`val` — `0%` tinh chỉnh theo tập ngoại viện NSCLC).*

#### 20.1 Chẩn đoán Định lượng 3 Điểm Gãy của `CAAF-ResUNet` Gốc & Giả thuyết Khoa học

1. **Co mặt nạ trong mặt phẳng do lệch tỷ lệ kích thước (*In-Plane Scale Domain Shift*)**:
   - Phân tích `click_eval_runs.csv` (`production v1.0.0`, `jitter = 0 px`, `Dice 3D = 71,4%`, hụt thể tích `−25,3%`) cho thấy riêng sai số đường kính 2D (`−2,72 mm` trên khối u trung bình `19,0 mm`) đã giải thích `−23,5 / −25,3` điểm % thể tích hụt (tương quan Pearson $r = 0{,}86$).
   - Cùng một mô hình có tỉ số thể tích `Pred/GT = 0,96` trên tập nội bộ nhưng sụt xuống `0,63–0,67` trên NSCLC (tệ nhất ở dải `15–25 mm` với `Dice = 0,68`), khớp với độ lệch phân bố kích thước: trung vị nốt LIDC nội bộ là **`5,7 mm`**, trong khi trung vị khối u NSCLC là **`18,9 mm`** (≈ phân vị 95 của dữ liệu huấn luyện).
   - **Giả thuyết chính (`H1`, kiểm định ở `A2 vs A1`)**: Chuẩn hóa khung cắt vật lý trong mặt phẳng theo bán kính $\hat{r}$ của Detector đưa tổn thương về kích thước biểu kiến ổn định trên lưới `64×64`, xóa bỏ hiện tượng co mặt nạ trên u lớn mà vẫn giữ nguyên độ phân giải ở nốt nhỏ.
2. **Lan truyền quá đà dọc trục `z` (*Runaway Z-Propagation*)**:
   - Có `136/462` lượt chạy (`29%`) chạm trần `max_half_extent_mm = 20 mm`; nhóm này trung bình sinh **`5,55` lát dương tính giả** và tụt `Dice 3D` xuống **`0,672`** (so với `1,23` lát và `Dice = 0,730` ở các lượt còn lại), dù không khối u NSCLC nào dài quá `35 mm` theo trục `z` (`p95 = 28,6 mm`).
   - Nguyên nhân gốc trong `app/backend/caafseg/segment.py::_propagate`: `pr.nonempty(p)` kiểm tra `(prob >= thr).any()` trên **toàn bộ khung `64×64`** mà không bám thành phần liên thông của lát trước, nên mạch máu/thành ngực lọt vào rìa khung giữ vòng lặp chạy mãi tới trần.
   - **Giả thuyết phụ (`H2`, kiểm định ở `A0+stop` và `A3`)**: Kết hợp ngữ cảnh 3 lát gốc `(z-1, z, z+1)`, kênh tiên nghiệm Gauss 3D mềm, trần vật lý `2,0·r̂ + 4,0 mm` và quy tắc dừng theo thành phần liên thông chồng lấp 2D cắt đứt hiện tượng lan quá đà mà cắt cụt `< 0,5%` nốt thuôn dọc thật.
3. **Chi phí `PAM 64×64` dư thừa & bất định danh `AAC`–`γ`**:
   - Khối `PAM` ở tầng 1 (`64×64`, $N = 4.096$) chiếm tới **`88%`** tổng khối lượng tính toán của cả 3 tầng `PAM`; đồng thời trọng số toàn cục `AAC` $(w_1, w_2)$ không định danh với hệ số vô hướng $\gamma$ bên trong `PAM`/`CAM` nên kẹt ở $w_2 \approx 0{,}92$.
   - **Giả thuyết hiệu năng & tiền đăng ký (`H3` cho `Fast-CAAF` / `A3-SE`; `H4` cho cổng không gian `A4`; `H5` cho nhãn mềm đa bác sĩ `A5`)**: Bỏ `PAM` tầng 1 (dùng `SE`) tăng tốc suy luận **`~2,7×`** không giảm Dice; cổng không gian có `GroupNorm` từng nhánh (`A4`) và nhãn mềm đa bác sĩ căn ngưỡng `0,5` (`A5`) được khai báo trước làm thực nghiệm Ablation độc lập (báo cáo trung thực kể cả khi kết quả là âm tính `p ≥ 0,05`).

#### 20.2 Trích xuất Dữ liệu Cửa sổ Rộng ở Độ phân giải Gốc & Nhãn Đa Bác sĩ (`data/interim_25d/`, `data/processed_25d/`)

- **Tuyệt đối không dùng lưới `1 mm` cố định của `detect_3d`** (phép đo khứ hồi chứng minh lưới `1 mm` cố định làm nốt `< 4 mm` mất `−28%` thể tích, trần Dice chỉ đạt `77,6%`) và **không sửa mã đóng băng `v3.3-phase8-freeze`** hay dữ liệu `data/interim/` cũ (cửa sổ `64 px` cũ chỉ rộng `~45 mm`, không đủ cho $L_{\max} = 96\text{ mm}$).
- Viết module tiền xử lý độc lập cho Phase 20, đọc từ CT + DICOM-SEG gốc qua hàm đọc đã đóng băng và **khóa cứng 100% chia tập bệnh nhân `data/splits/{luna16,lidc}.json`** (`0%` rò rỉ bệnh nhân):
  1. Cắt cửa sổ vật lý rộng **`≥ 112 mm × 112 mm`** quanh tâm nốt ở **spacing `(sy, sx)` gốc** (`int16` HU nguyên bản, đủ chứa hộp `96 mm` cộng biên dịch tâm `xy`), lưu kèm chồng 3 lát gốc liên tiếp **`(z - 1, z, z + 1)`** (kẹp biên `clip(z, 0, Z-1)` ở đầu/cuối scan) và vector `(sz, sy, sx)`, độ lệch vật lý `Δz_mm = (z - z_center_3d) * sz`, bán kính thật $r_{\text{gt}}$.
  2. Trích đồng thời bản đồ số phiếu bác sĩ **`votes` (`uint8`, giá trị `0..R`)** và tổng số bác sĩ đọc cụm **`num_raters = R`** từ các frame DICOM-SEG của cụm nốt:
     - Loại trừ các cụm gộp lỗi có **`R > 4`** (`11` cụm ở LUNA16, `14` cụm ở LIDC — ghi rõ vào báo cáo QC).
     - Mặt nạ chuẩn nhị phân để chấm điểm và tính EDT vẫn giữ nguyên định nghĩa đồng thuận chuẩn `mask = (votes >= ceil(R / 2))` (`≥ 50%`).

#### 20.3 Chuẩn hóa Tỷ lệ Mặt phẳng theo Bán kính $\hat{r}$, Tiên nghiệm Hình cầu 3D Mềm & Mô hình Nhiễu Huấn luyện

1. **Hộp cắt vật lý chuẩn hóa tỷ lệ (*Scale-Normalized In-Plane FOV*) `[A — khóa từ Phép đo 1]`**:
   - Khi có bán kính ước lượng $\hat{r}\text{ (mm)}$, cạnh hộp cắt vật lý trong mặt phẳng `(y, x)` là:
     $$L(\hat{r}) = \operatorname{clip}(2{,}5 \cdot 2\hat{r},\; 24{,}0,\; 96{,}0)\text{ mm} = \operatorname{clip}(5{,}0\,\hat{r},\; 24{,}0,\; 96{,}0)\text{ mm}$$
   - Lấy mẫu *bilinear* vùng `[cy_mm - L/2, cy_mm + L/2] × [cx_mm - L/2, cx_mm + L/2]` của 3 lát `(z - 1, z, z + 1)` về lưới **`(3, 64, 64)`**, chuẩn hóa cửa sổ HU `[-1000, 400] → [0, 1]` (đệm ngoài biên ảnh bằng `-1000 HU`). Khi suy luận, nội suy *bilinear* bản đồ xác suất `64×64` ngược về lưới pixel gốc `(Y, X)` trước khi áp ngưỡng `0,5`.
   - *Căn cứ Phép đo 1 (`2.415` nốt LIDC nội bộ: `2.155` train, `260` val)*: cặp $(\alpha = 2{,}5,\; L_{\min} = 24\text{ mm},\; L_{\max} = 96\text{ mm})$ đạt **trần Dice khứ hồi trung bình `99,91%`** (`< 4 mm: 100,0%`, `4–6 mm: 100,0%`, `6–10 mm: 100,0%`, `10–20 mm: 99,8%` [p5 `98,9%`], `> 20 mm: 98,2%` [p5 `97,0%`]; sai số thể tích trong `±0,6%`), giữ đường kính biểu kiến `9,6 / 13,1 / 19,3 / 25,6 / 25,6 px` và để lại `~10 mm` ngữ cảnh nhu mô mỗi phía cho nốt `4 mm` ($L_{\max} = 96\text{ mm}$ chỉ kẹp khi đường kính vượt `38,4 mm`).
2. **Kênh Tiên nghiệm Hình cầu 3D Mềm có Sàn (*Soft Floored 3D Gaussian Prior*, kênh thứ 4)**:
   - Với tâm gợi ý $(\hat{z}_0, \hat{y}_0, \hat{x}_0)$, bán kính $\hat{r}\text{ (mm)}$, khoảng cách dọc trục vật lý $\Delta z_{\text{mm}} = (z - \hat{z}_0)\cdot s_z\text{ (mm)}$ và khoảng cách mặt phẳng $d_{xy}(y, x)\text{ (mm)}$ từ tâm hộp trên lưới `64×64`:
     $$P(z, y, x) = \max\!\left(\exp\!\left(-\frac{d_{xy}^2}{2\hat{r}^2} - \frac{\Delta z_{\text{mm}}^2}{2\hat{r}^2}\right),\; p_{\text{floor}} \cdot \mathbb{I}\!\left[|\Delta z_{\text{mm}}| \le 2{,}0\hat{r} + 4{,}0 \;\land\; d_{xy} \le 1{,}5\hat{r}\right]\right)$$
     với sàn dương $p_{\text{floor}} = 0{,}10$ (`float32 ∈ [0, 1]`). Việc nhân đúng `sz (mm)` và giữ sàn dương trong suốt phạm vi trần lan truyền ngăn tuyệt đối hiện tượng prior sụp về `0` sớm gây cắt cụt các nốt thuôn dọc trục `z`.
   - Tensor đầu vào mạng `A3..A5` có kích thước **`(B, 4, 64, 64)`** gồm `3` kênh CT `(z - 1, z, z + 1)` và `1` kênh `P` (`A1`, `A2` dùng `in_channels = 3`, hoặc `4` với `P ≡ 0` để đồng nhất giao diện).
3. **Mô hình Nhiễu $(c, r)$ lúc Huấn luyện — Độc lập 100% với Đầu ra Detector `[A — khóa từ Phép đo 2]`**:
   - Để tránh rò rỉ và tránh phụ thuộc vòng tròn vào một phiên bản Detector cụ thể, lúc huấn luyện **tuyệt đối không chạy Detector**, mà sinh $(\tilde{c}, \tilde{r})$ trực tiếp từ nhãn thật $(c_{\text{gt}}, r_{\text{gt}})$ theo phân bố sai số thực nghiệm đo trên `val` nội bộ (`n = 406` lượt trúng: LUNA16 `188/201`, LIDC `218/228`; tỉ số hai định nghĩa bán kính LUNA16/LIDC khớp trung vị `1,002`):
     - **Với xác suất `1 - prior_dropout = 0,70` (nhánh có dẫn hướng $\hat{r}$)**:
       + *Nhiễu bán kính* (tái hiện xu hướng co về trung bình $\text{std} \approx 0{,}113$): $\log \tilde{r} = \log r_{\text{gt}} + \varepsilon$, trong đó $95\%$ mẫu lấy $\varepsilon \sim \mathcal{N}(\mu_{\text{bin}}, 0{,}12^2)$ theo 4 dải đường kính $2r_{\text{gt}}$ ($\le 6\text{ mm}: \mu = +0{,}037$; $6\text{–}10\text{ mm}: \mu = -0{,}007$; $10\text{–}20\text{ mm}: \mu = -0{,}039$; $> 20\text{ mm}: \mu = -0{,}082$) và $5\%$ mẫu lấy $\varepsilon \sim \mathcal{N}(0, 0{,}25^2)$ để phủ phần đuôi sai số.
       + *Nhiễu tâm 3D*: mỗi trục $a \in \{z, y, x\}$ cộng nhiễu độc lập $\Delta c_a \sim \mathcal{N}\!\big(0, (0{,}45 + 0{,}05\,r_{\text{gt}})^2\big)\text{ mm}$ (khớp trung vị lệch tâm `0,40 mm` ở nốt nhỏ và `1,70 mm` ở nốt `> 20 mm`).
     - **Với xác suất `prior_dropout = 0,30` (nhánh dự phòng cho click bác sĩ không qua Detector & `4,4–6,5%` ca Detector bỏ sót)**:
       + Bỏ bán kính $\hat{r}$, cắt khung cố định `64×64` pixel ở spacing gốc (tương đương chế độ `v1.0.0`), đặt kênh prior $P \equiv 0$, và dịch tâm đều ngẫu nhiên `±6 px` trên mặt phẳng `(y, x)`.
   - *(Ghi chú đồng bộ sau `CP-19`: nếu mô hình Detector thắng cổng `CP-19` là `D2`/`D3` có $\mathcal{L}_{SIoU++}$, cho phép chạy lại script đo chỉ đọc trên `val` nội bộ để cập nhật bảng $(\mu_{\text{bin}}, \sigma_r, \sigma_c)$ một lần duy nhất trước khi mở `20.2` — tuyệt đối không đo trên `test` hay `NSCLC`).*

#### 20.4 Kiến trúc `Fast-CAAF` 2.5D, Cổng Không gian Chuẩn hóa Nhánh & Nhãn Mềm Đa Bác sĩ Căn Ngưỡng

- **Bảo toàn kiến trúc cũ 100%**: toàn bộ tệp thuộc `v3.3-phase8-freeze` và bundle `v1.0.0` giữ nguyên không chạm 1 dòng; kiến trúc mới đặt trong module riêng (ví dụ `src/models/rgsn_caaf.py` + `configs/rgsn_*.yaml`), xuất bundle ONNX với `interface_version: 2` (`in_channels: 3 | 4`, khai báo khối `scale_norm` & `propagation` trong `bundle.yaml`), trong khi `app/backend/caafseg` hỗ trợ song song cả `interface_version: 1` (2D cũ) và `2` (`RGSN-CAAFNet-2.5D`) để có thể chuyển đổi / so sánh trực tiếp bất kỳ lúc nào.
- **Khung mạng `Fast-CAAF` (`A1..A5`)**:
  - Thay khối `AAF` (`PAM + CAM`) ở tầng 1 (`64×64`, kênh `32`) bằng `SEBlock(32, reduction=8)`; giữ chú ý không gian–kênh ở tầng 2 (`32×32`, kênh `64`) và tầng 3 (`16×16`, kênh `128`), giữ `ASPP` + `Decoder` của `CAAF-ResUNet`.
  - Đo thực tế trên ONNX Runtime CPU: giảm thời gian suy luận từ `78,6 ms` xuống **`28,9 ms/lát` (nhanh gấp `2,7×`)** và giảm RSS từ `192 MiB` xuống **`126 MiB` (`−34%`)**.
  - Cấu hình huấn luyện chuẩn kế thừa mốc mạnh nhất của Phase 10–11: `patient-level` split `0%` rò rỉ, `100 epochs`, `AdamW (lr = 1e-4)`, `CosineAnnealingLR`, biến đổi đẳng cự vuông `D4`, hàm loss `Dice + 0,2·BCE + Karimi Squared-EDT` (`boundary_warmup_epochs = 5`).
- **Biến thể `A4` — Cổng Không gian Theo Voxel Chuẩn hóa `GroupNorm` (*GN-Normalized Spatial Gate*, giả thuyết tiền đăng ký)**:
  - Tại tầng 2 (`32×32`) và tầng 3 (`16×16`), loại bỏ tham số vô hướng $\gamma$ bên trong `PAM` và `CAM` (lấy phần chú ý thuần $\tilde{O}_{\text{PA}} = V_{\text{PA}}\cdot A_{\text{PA}}$, $\tilde{O}_{\text{CA}} = A_{\text{CA}}\cdot X$), chuẩn hóa biên độ từng nhánh bằng `GroupNorm(8, C, affine=False)` trước khi trộn qua bản đồ cổng không gian $G_l = \sigma(\operatorname{Conv}_{1\times 1}(\operatorname{SiLU}(\operatorname{GN}(\operatorname{Conv}_{3\times 3}([\operatorname{GN}(\tilde{O}_{\text{PA}}), \operatorname{GN}(\tilde{O}_{\text{CA}})]))))) \in (0, 1)^{B \times 1 \times H_l \times W_l}$:
    $$Y_l = X_l + \operatorname{Conv}_{3\times 3}\!\Big(G_l \odot \operatorname{GN}(\tilde{O}_{\text{PA}}) + (1 - G_l) \odot \operatorname{GN}(\tilde{O}_{\text{CA}})\Big)$$
  - Khởi tạo bias lớp cuối của cổng bằng `0,0` ($G_l^{(0)} = 0{,}5$) và ghi vào `train_log.csv` trung bình cùng độ lệch chuẩn không gian `std_xy(G_l)` mỗi epoch để kiểm toán tính không suy biến.
- **Biến thể `A5` — Nhãn Mềm Đa Bác sĩ Căn Ngưỡng `0,5` (*Threshold-Aligned Multi-Rater Soft Target*, giả thuyết tiền đăng ký)**:
  - Với cụm có $R \in \{3, 4\}$ bác sĩ và số phiếu $v(y, x) \in \{0, \dots, R\}$ trên lưới `64×64`:
    $$t(y, x) = \begin{cases} 0 & \text{nếu } v = 0 \\ 1 & \text{nếu } v = R \\ 0{,}5 + \dfrac{v - \lceil R/2 \rceil + 0{,}5}{R + 1} & \text{nếu } 0 < v < R \end{cases}$$
  - Công thức đảm bảo **bất biến ngưỡng nhị phân `0,5`**: $t(y, x) > 0{,}5 \iff v(y, x) \ge \lceil R/2 \rceil$ (với $R = 4$: $v \in \{0, 1, 2, 3, 4\} \mapsto t \in \{0{,}00,\; 0{,}40,\; 0{,}60,\; 0{,}80,\; 1{,}00\}$; với $R = 3$: $v \in \{0, 1, 2, 3\} \mapsto t \in \{0{,}00,\; 0{,}375,\; 0{,}625,\; 1{,}00\}$).
  - Hàm mất mát `Soft-Dice + 0,2·Soft-BCE` tính với đích mềm $t$, còn nhánh biên `Karimi Squared-EDT` tính với mặt nạ đồng thuận nhị phân $(v \ge \lceil R/2 \rceil)$ để giữ sắc nét biên đồng thuận. Các mẫu LIDC chỉ có $R \in \{1, 2\}$ bác sĩ giữ nhãn nhị phân $\{0, 1\}$.
- **Ghi chú cài đặt Đợt 20B** (các điểm đặc tả trên chưa nêu, `[A]`, chốt trước khi huấn luyện):
  - Cấu hình nằm ở `configs/rgsn/a*.yaml`, phần chung (gồm cả bảng nhiễu $(\mu_{\text{bin}}, \sigma_r, \sigma_c)$) ở `configs/rgsn/base_rgsn.yaml`: đồng bộ lại sau `CP-19` chỉ sửa một chỗ.
  - `A1` đi nhánh cắt cố định ở mọi mẫu, có cùng dịch tâm `±6 px` như nhánh `prior_dropout`, để `A2 vs A1` chỉ khác ở chuẩn hóa tỷ lệ.
  - Nốt khác nằm trong khung được tính dương như nhãn Phase 5 (`data.other_nodules: positive`); khi tính Dice khung gốc thì bỏ khỏi phép đếm.
  - Cổng `A4`: số kênh ẩn `C/4`, trọng số `Conv1×1` cuối khởi tạo `N(0, 0{,}01²)` để lúc đầu $G \approx 0{,}5$ mà gradient vẫn tới các lớp trước.
  - `val` / `test` rút nhiễu theo `(eval.noise_seed = 2024, patch_id)`, giống nhau ở mọi epoch, cấu hình và seed. `val_loss` luôn tính với mặt nạ đồng thuận nhị phân, kể cả `A5`.
  - `eval_25d` chấm hai chế độ `guided` (có $\tilde{r}$) và `click` (không có), trên lưới `64×64` và ở **khung pixel gốc** qua `paste_prob`. So sánh giữa các cấu hình dùng Dice khung gốc, vì lưới `64×64` của `A1` và `A2..A5` có tỷ lệ khác nhau.
  - Dữ liệu huấn luyện chỉ gồm lát dương, như Phase 5; việc dừng ở lát không có nốt do §20.5 đảm nhiệm.

#### 20.5 Kiểm soát Lan truyền Dọc trục `z` khi Suy luận 3D (`app/backend/caafseg/segment.py`)

1. **Trần bán trục dọc thích ứng theo bán kính (`max_half_extent_mm`) `[A — khóa từ Phép đo 3]`**:
   - Khi điểm khởi tạo đi kèm bán kính $\hat{r}\text{ (mm)}$ từ Detector (`seed_source = "auto_detect"`):
     $$\text{max\_half\_extent\_mm}(\hat{r}) = 2{,}0\,\hat{r} + 4{,}0\text{ mm}$$
   - *Căn cứ Phép đo 3 (mô phỏng Monte Carlo 200 mẫu/nốt trên `2.155` nốt train & `260` nốt val LIDC)*: tỉ số bán trục dọc thực tế `half_z / r_gt` có đuôi dài (`p95 = 1,47`, `p99 = 1,91`, `max = 2,67`); công thức `2,0·r̂ + 4,0 mm` là công thức chặt nhất giữ tỷ lệ cắt cụt **`< 0,5%`** trên cả hai tập (`0,19%` train / `0,41%` val) đồng thời rút trần trung vị từ `20,0 mm` xuống **`10,0 mm`** cho nốt nhỏ/vừa. Khi click tay không có $\hat{r}$, giữ mặc định `20,0 mm`.
2. **Quy tắc dừng bám thành phần liên thông (*Tracked-Component Propagation Stopping*, kiểm định độc lập ở `A0+stop`)**:
   - Vì với u lớn `15–20 mm` công thức `2,0·r̂ + 4,0 ≈ 19–24 mm` không đủ chặn lan quá đà, sửa tiêu chí tiếp tục lan truyền trong `_propagate` (bật theo cờ cấu hình `tracked_propagation: true` của bundle `v2.0.0`, giữ mặc định `false` cho bundle `v1.0.0` để bảo toàn 100% golden tests cũ):
     - Tại lát gốc `z0`, xác định thành phần liên thông 2D (8-liên thông) $M_{z_0}$ chứa điểm click `(cy, cx)` (hoặc gần `(cy, cx)` nhất trong phạm vi bán kính cho phép).
     - Khi lan truyền từng bước từ $z_{\text{prev}}$ sang $z_{\text{next}} = z_{\text{prev}} \pm 1$, chỉ giữ hợp của các thành phần liên thông 2D $C$ trên lát $z_{\text{next}}$ thỏa đồng thời: **(i) chồng lấp diện tích 2D dương** $(C \cap M_{z_{\text{prev}}}) \neq \emptyset$, và **(ii) độ dịch trọng tâm mặt phẳng** $\|\mathbf{c}_{xy}(C) - \mathbf{c}_{xy}(M_{z_{\text{prev}}})\|_2 \le \delta \cdot r_{\text{ref}}$ (với $r_{\text{ref}} = \hat{r}$ khi có Detector, hoặc bán kính tương đương của $M_{z_0}$ khi click tay; hệ số $\delta$ khởi đầu `0,5`, chọn cố định trên tập `val` nội bộ ở bước `A0+stop`).
     - Nếu $M_{z_{\text{next}}}$ rỗng sau bước lọc trên → tăng bộ đếm `n_empty` và dừng ngay khi `n_empty >= stop_after_empty`.

#### 20.6 Bậc thang Ablation Khóa cứng, Điều kiện Tiên quyết & Giao thức Thăng hạng Web App

- **Bước tiên quyết bắt buộc trước khi huấn luyện `A1..A5`**: chạy `caafseg.eval.click_eval` 3D cho `A0` (`production v1.0.0`) trên tập `val` và `test` nội bộ của **LUNA16** (`51` BN `val`, `94` BN `test`) và **LIDC-IDRI** (`84` BN `test`) từ CT + SEG gốc để lập đường cơ sở `Dice 3D` nội bộ chuẩn `0%` rò rỉ.
- **Ma trận Bậc thang Ablation (cùng split `patient-level`, `seed = 42`, chọn model thuần túy theo `val` nội bộ)**:

| Mã | Cấu hình thử nghiệm | Yếu tố được cô lập kiểm định |
|---|---|---|
| **`A0`** | `caafseg` Production `v1.0.0` (2D `1×64×64`, FOV cố định `64 px`, `_propagate` cũ) | Đường cơ sở tham chiếu nội bộ & ngoại viện |
| **`A0+stop`** | `A0` + trần `2,0·r̂ + 4,0 mm` + quy tắc dừng bám thành phần chồng lấp 2D (§20.5) | Hiệu quả thuần túy của kiểm soát lan truyền dọc trục `z` (0 train lại) |
| **`A1`** | `2.5D` 3 lát `(z-1, z, z+1)` + `Fast-CAAF` (bỏ `PAM 64×64`), FOV cố định `64 px` | Đóng góp của ngữ cảnh 3 lát + xác nhận `Fast-CAAF` nhanh `2,7×` không tụt Dice |
| **`A2`** | `A1` + **Chuẩn hóa tỷ lệ mặt phẳng $L = \operatorname{clip}(5{,}0\,\hat{r}, 24, 96)\text{ mm}$** (nhiễu $\tilde{r}, \tilde{c}$ từ Phép đo 2) | **Giả thuyết chính (`H1`)**: triệt tiêu lỗi co mặt nạ do lệch tỷ lệ kích thước |
| **`A3`** | `A2` + **Kênh tiên nghiệm Gauss 3D mềm có sàn** (`prior_dropout = 0,30`) + dừng §20.5 | Đóng góp của dẫn hướng không gian 3D & độ bền với lệch tâm / click tay |
| **`A3-SE`** | `A3` nhưng thay toàn bộ `PAM/CAM` tầng 2–3 bằng `SEBlock` | Đối chứng thẳng: chú ý `PAM/CAM` ở `32×32, 16×16` có thắng `SE` thuần hay không |
| **`A4`** | `A3` + **Cổng không gian theo voxel $G_l$ có `GroupNorm` từng nhánh** (bỏ $\gamma$) | Giả thuyết tiền đăng ký (`H4`): cổng không gian định danh vs trọng số toàn cục `AAC` |
| **`A5`** | `A3` (hoặc cấu hình thắng giữa `A3`/`A4` trên `val`) + **Nhãn mềm đa bác sĩ căn ngưỡng `0,5`** | Giả thuyết tiền đăng ký (`H5`): khai thác độ bất định biên 3–4 bác sĩ |
| **`Best × 3 seeds`** | Cấu hình thắng trên `val` chạy đủ **3 seed (`42, 7, 123`)** trên LUNA16 + 1 run đối chứng trên LIDC | Độ ổn định `mean ± std` và chọn bundle ONNX `v2.0.0` |

  *(Mở rộng tùy chọn `A6`: nếu `A2` thắng có ý nghĩa thống kê trên `val` nội bộ và ngân sách Colab còn dư rộng, cho phép chạy thêm 1 cấu hình đối chứng `Full-3D 48³ Scale-Normalized` với $L = \operatorname{clip}(6\,\hat{r}, 24, 96)\text{ mm}$, kênh `[24, 48, 96, 192]`, chú ý trục ở `24³/12³` để có bảng so sánh trực diện `2.5D vs Full-3D` trong Chương 5 Niên luận).*
- **Kiểm định thống kê & Thay nóng vào Web App (`20.2–20.3`)**:
  - Tập ngoại viện **66 BN `NSCLC-Radiogenomics`** chỉ chạy đánh giá **một lần duy nhất** sau khi đã khóa toàn bộ mô hình từ `val` nội bộ.
  - Phép kiểm định chính trên `click_eval` và `e2e_eval.py` (kết hợp cùng Detector tốt nhất của Phase 19): **Wilcoxon signed-rank ghép cặp theo bệnh nhân (`n = 66` NSCLC và `n = 94` LUNA16 `test`) có hiệu chỉnh Holm** cho `A2 vs A1` và `Best v2.0.0 vs Baseline v1.0.0`, kèm sai số thể tích (%), `|Δd_2D|` (mm), số lát dương giả/ca và KTC 95% bootstrap (`n_boot = 10000, seed = 2024`).
  - Xuất bundle Segmentor `v2.0.0` (đạt parity ONNX ↔ PyTorch và tổng RAM đỉnh `caafseg v2 + caafdet v2 ≤ 2,2 GB`), cập nhật `app/models/registry.yaml` & `registry_detect.yaml` (giữ các bundle `v1.0.0` ở `stage: archived` để luôn khôi phục/so sánh tức thì), và diễn tập `Hot-Swap & Rollback` trên Web App thật với **`0` dòng sửa ở `app/frontend` và `Dockerfile*`**.

#### 20.7 Đánh giá Ngoại viện 3 Tầng trên `NSCLC` + `LNDb` (PLAN 20.2b — khóa trước khi chấm, 2026-12-23)

- **Công cụ:** `src.rgsn.lndb_adapter` (tải, giải nén, nhãn, đọc ca), `src.rgsn.clinical_eval_suite` (3 bước `detect → segment → report`, cache từng ca), `src.rgsn.clinical_stats` (thống kê). Kết quả ghi vào `reports/clinical/`.
- **Dữ liệu LNDb:** Zenodo `7153205`, CC BY-NC-ND 4.0. 236 CT nằm trong **6** gói `data0.rar … data5.rar` (~24 GB), kiểm MD5. CT, mặt nạ và bảng nhãn không vào git, không vào gói kết quả.
- **Cấu trúc nhãn đã kiểm trên 480 mặt nạ thật:** voxel = `FindingID` riêng của từng bác sĩ, tra bằng cặp `RadID` ↔ `RadFindingID` của `trainNodules_gt.csv`. Cột `Volume` bị chặn dưới ở `4/3·π·1,5³ = 14,137 mm³`: nốt `< 3 mm` có **đúng** giá trị này, nên điều kiện `≥ 3 mm` là `Volume` **lớn hơn** mức chặn.
- **Nốt đích** (dùng cho cả 3 tầng): `Nodule = 1`, `≥ 3 mm`, `AgrLevel ≥ 2` (ca chỉ 1 bác sĩ đọc: `≥ 1`). Mặt nạ chuẩn = đồng thuận `votes ≥ ceil(n_seg / 2)` giữa các bác sĩ đã vẽ nốt. Kết quả đếm: **371 nốt / 164 bệnh nhân**, trong đó 219 nốt / 109 bệnh nhân thuộc ca có từ 2 bác sĩ.
- **Vùng bỏ qua** (không thưởng TP, không phạt FP): nốt `< 3 mm`, nốt thiếu đồng thuận, `Nodule = 0`. Bán kính `[A]`: tổn thương có kích thước `max(d/2; 3 mm)`; không có kích thước `5 mm` (như vùng loại trừ LUNA16).
- **CT nghiêng `[A]`:** 17/236 CT nghiêng quá 5° nên `caafseg.io` từ chối. Bộ chấm thay ma trận hướng bằng hướng trục gần nhất (HU, spacing, khoảng cách không đổi), gắn cờ `oblique_snapped` và đếm trong báo cáo. Ứng dụng web giữ nguyên giới hạn 5°.
- **Tầng 1:** `D0..D4`, `score ≥ 0,05`, ≤ 100 ứng viên, 7 mốc FROC, CPM theo luật dự án và luật LUNA16 gốc, Recall@1/3/5/10, lệch tâm, sai số bán kính.
- **Tầng 2:** 5 Segmentor (`BCBIC caaf_hausdorff`, `BCBIC pa_resunet`, `v1.0.0`, `A3 LUNA16 v2.0.0`, `A3 LIDC v2.0.0`), click = trọng tâm lát lớn nhất + nhiễu `0/3/6 px` (3 lần lặp khi `> 0`), không truyền bán kính.
- **Tầng 3:** `S1 = D0 + v1.0.0`; `S2 = D3 + BCBIC caaf`; `S3 = D3 + BCBIC pa`; `S4 = D3 + v1.0.0`; **`S5 = D3 + A3 LUNA16`**; `S6 = D3 + A3 LIDC`; `S7 = D4 + A3 LUNA16`. Giao thức `auto_top1`, `assisted_top3`, `assisted_top5`, thêm `assisted_top10` cho LNDb. `D3` được chọn theo `val_cpm`.
- **Thống kê:** lần lặp → nốt → bệnh nhân; KTC 95% bootstrap theo bệnh nhân (`10000`, `seed = 2024`); Wilcoxon signed-rank ghép cặp + Holm trong từng tập × mức nhiễu (Tầng 2) hoặc từng tập × giao thức (Tầng 3). Phép so khai báo trước nằm ở `TIER2_PAIRS`, `TIER3_PAIRS`. Báo cáo thêm phân tích độ nhạy "chỉ ca LNDb có ≥ 2 bác sĩ đọc".
- **Ngoại lệ của §18B.5:** hai bundle BCBIC chỉ nằm ở `models_bench/` (gitignore) để làm đối chứng ở bước này; không vào `registry.yaml`, không dùng khởi tạo.
- **Lưu ý đọc kết quả:** `v1.0.0` từng được chọn trên NSCLC (§11.6) nên số của nó trên NSCLC lạc quan. Không chỉnh mô hình, ngưỡng hay quy tắc nhãn sau khi xem kết quả.

#### 20.7b Mở rộng Đánh giá Ngoại viện 3 Tầng trên Bộ 3 Tập Dữ liệu IDC (`NSCLC-Radiogenomics` + `RIDER Lung CT` + `NSCLC-Radiomics`) — Đưa vào Báo cáo Niên luận (2026-12-23)

- **Chủ trương của chủ dự án:** Giữ nguyên `src.rgsn.lndb_adapter` và cờ `--lndb-dir` trong mã nguồn, nhưng **không đưa số liệu và văn bản về `LNDb` vào báo cáo Niên luận (`Phase 22`)**. Thay vào đó, báo cáo Niên luận đánh giá ngoại viện 3 tầng trên **bộ 3 tập dữ liệu bệnh viện độc lập từ NCI IDC**:
  1. **`NSCLC-Radiogenomics`** (`collection_id = "nsclc_radiogenomics"`, Stanford / VA Palo Alto, Mỹ — `66` bệnh nhân đã niêm phong ở §10.1, dùng lại trực tiếp từ cache theo mã băm bundle).
  2. **`RIDER Lung CT`** (`collection_id = "rider_lung_ct"`, Memorial Sloan Kettering Cancer Center — MSKCC, Mỹ, lát mỏng `1,25 mm`).
  3. **`NSCLC-Radiomics`** (`collection_id = "nsclc_radiomics"`, tức *Lung1* — Maastro Clinic, Hà Lan, lát mô phỏng xạ trị `≤ 3,0 mm`).
- **Công cụ tải & chuẩn hóa (`src.rgsn.idc_external_adapter`, không cần `torch`):** Truy vấn `idc-index` + tải song song qua `s5cmd` theo 3 pha (tải tệp `DICOM-SEG` nhẹ → đọc header & mặt nạ để lọc ca, kiểm độc lập UID và xuất `<dataset>_selected.csv` kèm `SHA-256` + phễu loại trừ `<dataset>_selection_summary.json` → chỉ tải đúng chuỗi `DICOM CT` được tham chiếu):
  - **Loại nhãn tự động & trùng lặp bệnh nhân:** Loại mọi `SEG` có `AlgorithmType` chứa `AUTOMATIC` (như `QIN CT challenge: alg01..03` trên `rider_lung_ct` hay `TotalSegmentator` trên `nsclc_radiomics`). Trên `rider_lung_ct`, loại các chuỗi `RETEST` (chụp lặp sau 15 phút), chỉ lấy **đúng 1 ca `TEST` lát mỏng nhất mỗi `PatientID`** (ưu tiên bản vẽ thủ công đơn nhất `RIDER-<PatientID>_*_TEST` của `RIDER-LungCT-Seg`; dự phòng `Tumor Segmentation` thủ công đầu tiên theo `SeriesInstanceUID` tăng dần).
  - **Trích xuất đúng `GTV-1` từ `DICOM-SEG` đa cơ quan (`nsclc_radiomics`):** Đọc `SegmentSequence` để tìm đúng `SegmentNumber` của khối u phổi nguyên phát **`GTV-1`** (khớp không phân biệt hoa thường `SegmentLabel` / `SegmentDescription == "GTV-1"`; dự phòng segment khối u nguyên phát đơn nhất nếu đặt tên `"GTV1"` / `"GTV"` hoặc `Tumor` khi `total_segments == 1`; tuyệt đối loại `GTV-2..N`, hạch `LN` và các cơ quan lành `Lung*`, `Heart`, `Esophagus`, `Spinal*`, `Cord`, `Trachea`, `Body`). Chỉ đọc các frame trong `PerFrameFunctionalGroupsSequence` có `ReferencedSegmentNumber` khớp `SegmentNumber` đã chọn.
  - **Tiêu chí hình học khóa cứng trước khi chấm (áp dụng đồng nhất cho `rider` và `radiomics`):**
    1. Chuỗi `CT` đều lát (`regularly_spaced_3d_volume != False`), độ dày lát và khoảng cách lát **`≤ 3,05 mm`** (bao hàm chuẩn `1,25 mm` của RIDER và `3,0 mm` của Maastro), **`≥ 3` lát dương tính**.
    2. Đường kính tương đương 2D ở lát lớn nhất thuộc đúng chuẩn lâm sàng **nốt phổi (*pulmonary nodule*, Fleischner Society)** đồng nhất với §10.1: **`3,0 mm ≤ diameter_2d_mm ≤ 30,0 mm`** (loại khối *mass* `> 30 mm` nằm ngoài miền kích thước huấn luyện LUNA16 của Detector). **Không** áp điều kiện "lọt khung cố định `64×64 px`" của §10.1 để kiểm định công bằng cơ chế co giãn khung nhìn $L(\hat{r}) \in [24, 96]\text{ mm}$ của `RGSN-CAAFNet-2.5D` so với khung cố định `64×64 px` của `v1.0.0`.
    3. **`0%` trùng `SeriesInstanceUID` và `PatientID`** với `LIDC-IDRI` (`data/index/ct_scans.csv`), `NSCLC-Radiogenomics` (`nsclc_selected.csv`) và giữa hai tập mới; đúng **1 chuỗi CT & 1 khối u mục tiêu `GTV-1` mỗi bệnh nhân**.
- **Ghi chú hiện thực từ khảo sát dữ liệu thật (IDC v26, 2026-12-23, trước khi chạy bất kỳ mô hình nào):**
  - 30 SEG `RIDER-<PatientID>_*_TEST` có `total_segments = 2` (`GTVp_test_man` — `MANUAL`, `GTVp_test_auto` — `AUTOMATIC`), nên `AlgorithmType` của chuỗi là `AUTOMATIC,MANUAL`. Quy tắc "loại nhãn tự động" vì vậy áp ở **mức segment** (`SegmentAlgorithmType`): chuỗi chỉ bị loại ngay từ chỉ mục khi mọi segment đều `AUTOMATIC`; với RIDER chỉ đọc `GTVp_test_man`. Kết quả `QIN CT challenge` tự khai là `SEMIAUTOMATIC` nên bị loại theo tên chuỗi.
  - Danh sách `rider` đã khóa (`--max-diameter-mm 30.0`): 32 → **18** bệnh nhân (loại 1 ca không đều lát, 13 ca `> 30 mm`); `rider_selected.csv` SHA-256 `7256aafaff1ee3cb3c99ec1efb71fe9d6e794cb73f8e39ae3e7406d5a0d15e84` (`idc-index 0.14.0`). Danh sách `radiomics` đã khóa (`--max-diameter-mm 30.0`): 422 → **133** bệnh nhân (loại 281 ca ngoài dải `3–30 mm`); `radiomics_selected.csv` SHA-256 `749f345b97d9a171e54f04a2a064f1bf973fbd87a2a1a79aaa1a6ef9da3bf76a` (tổng 3 tập = **217 bệnh nhân ngoại viện**). Ca `LUNG1-158` (`11,67 mm`) có nhãn gốc lệch vài lát so với khối u; giữ nguyên danh sách, chất lượng nhãn mọi ca được ghi ở `cohorts/label_qc.csv` và chỉ dùng để báo cáo.
- **Giao thức chấm & tổng hợp (`src.rgsn.clinical_eval_suite`):**
  - Thêm `--rider-dir` (`dataset = "rider"`) và `--radiomics-dir` (`dataset = "radiomics"`), giữ nguyên `--nsclc-dir` và `--lndb-dir`; đặt mặc định `--seg-parallel = 1` để tránh tràn VRAM tại khối `PAM 64×64`.
  - Khi đọc CT của `rider` / `radiomics`, nếu góc nghiêng trục `> 5°` (gantry xạ trị) thì áp cùng phép `snap_direction` + gắn cờ `oblique_snapped` như §20.7 để không làm rơi ca.
  - Giữ nguyên 100% 5 Detector (`D0..D4`), 5 Segmentor, 7 Hệ thống (`S1..S7`), các cặp kiểm định `TIER2_PAIRS` / `TIER3_PAIRS`, giao thức Tầng 3 `("auto_top1", "assisted_top3", "assisted_top5")`, `n_boot = 10000`, `seed = 2024` và phép hiệu chỉnh Holm trong từng tập × mức nhiễu / giao thức. Chỉ sinh bảng báo cáo cho các `VIEWS` có dữ liệu trong lượt chạy.

#### 20.7c Giao thức Đánh giá & Báo cáo Niên luận theo Chuẩn Nốt Đồng thuận Tuyệt đối Đa Bác sĩ (`4/4` Nội bộ & `3/3` Ngoại viện `LNDb` + Tiểu mục Mở rộng Khác Bệnh học `NSCLC-Radiogenomics`) — Khóa ngày 2026-12-24

- **Cơ sở khoa học & Quyết định biên tập của chủ dự án (2026-12-24, thay thế chủ trương chọn tập của §20.7b cho `Phase 22`):**
  1. Trong chuẩn chú giải CT lồng ngực đa bác sĩ (`LIDC-IDRI`, Armato et al., 2011; `LNDb`, Pedrosa et al., 2019), các tổn thương chỉ được `1–2` bác sĩ đánh dấu có độ nhiễu nhãn rất lớn (mạch máu cắt ngang, sẹo nhu mô, dày màng phổi đỉnh phổi) và không thuộc miền nhãn đồng thuận dùng khi huấn luyện `LUNA16` / `SCPM-Net` (`≥ 3` bác sĩ). Ngược lại, hai tập xạ trị `RIDER Lung CT` và `NSCLC-Radiomics` (`§20.7b`) chứa nhiều khối thể tích u thô xạ trị (`GTV-1`) xâm lấn rộng thành ngực/trung thất trên CT không cản quang.
  2. Để đo lường công bằng, sạch nhiễu nhãn và thống nhất miền bệnh học **nốt phổi (*pulmonary nodule*)** từ nội bộ sang ngoại viện mà **không huấn luyện lại bất kỳ mô hình nào** và **giữ nguyên 100% quyết định chọn mô hình / điểm lưu / ngưỡng trên tập `val` nội bộ**:
     - **Đánh giá `test` nội bộ trên `LUNA16` và `LIDC-IDRI` (Chương 5: Mục `5.2 CAAF-ResUNet`, `5.3 Detector D0..D4`, `5.4 RGSN-CAAFNet-2.5D` + Ghép nối `End-to-End` nội bộ):** Lấy **nhóm nốt đồng thuận tuyệt đối `4/4` bác sĩ** làm **thước đo báo cáo chính** khi đối chiếu với hai bài báo gốc và so sánh giữa các kiến trúc:
       + *Phân đoạn 2D `CAAF-ResUNet` (`P1, P2, P3, P4`)*: lọc các mảnh/nốt `test` có `n_readers ≥ 4` từ `data/interim/{luna16,lidc}/patches.csv` và `data/interim/luna16_bcbic/patches.csv` (báo cáo kèm cột hoặc bảng đối chiếu `Toàn tập (All)` ở Phụ lục B để giữ tính truy vết hoàn chỉnh với 1.200 mẫu gốc).
       + *Phát hiện 3D `SCPM-Net` (`D0..D4`, `D4 bước 24 mm` trên `LUNA16 test`; `D0 [train LIDC]` trên `LIDC test`)*: nốt đích là các nốt `4/4` bác sĩ (`145` nốt trên `184` scan `LUNA16 test`; `159` nốt trên `172` scan `LIDC test`); mọi nốt có `< 4` bác sĩ (`1/4`, `2/4`, `3/4`) được chuyển vào danh sách **`ignored`** khi chấm FROC/CPM (không thưởng `TP`, không phạt oan `FP`), kèm bảng `Toàn tập ≥ 3/4 (238 nốt)` để đối chiếu trực diện giao thức chuẩn `LUNA16`.
       + *Phân đoạn dẫn hướng `RGSN-CAAFNet-2.5D` (`A0/A0+stop`, `A1..A5`, `3 seed`, `A3 LIDC`) và Ghép nối `End-to-End` nội bộ (`S1, S4, S5` trên `LUNA16`; `S1-LIDC, S5-LIDC` trên `LIDC-IDRI`, nguồn `experiments/rgsn/internal_e2e/{luna16,lidc}/ghep.csv`)*: lọc các nốt `test` có `num_raters == 4` (`98` nốt / `72` BN trên `LUNA16 test`; `81` nốt / `58` BN trên `LIDC-IDRI test`, sau khi đã loại các cụm gộp `R > 4` ở §20.2), báo cáo kèm dòng/bảng `Toàn tập` ở Phụ lục B.
     - **Đánh giá lâm sàng ngoại viện chính trên `LNDb` (Chương 5: Mục `5.5`, nguồn `reports/clinical/` SHA-256 `0f28f529...` tại commit `77b7c16`):** Khôi phục **`LNDb` (Hospital São João, Bồ Đào Nha — `236` ca chụp)** làm **bộ dữ liệu kiểm định ngoại viện chính cho bài toán nốt phổi**. Vì mỗi ca `LNDb` chỉ có tối đa **3 bác sĩ** đọc, thước đo ngoại viện chính tương ứng với `4/4` nội bộ là **nhóm nốt đồng thuận tuyệt đối `3/3` bác sĩ (`agr_level = 3`, `44` nốt trên `33` bệnh nhân)**:
       + *Tầng 2 (`tier2_runs.csv`, 5 Segmentor × độ lệch click `0, 3, 6 px`)* và *Tầng 3 (`tier3_runs.csv`, 7 Hệ thống `S1..S7` × `auto_top1, assisted_top3, assisted_top5, assisted_top10`)*: lọc chính xác theo `target_id` có `agr_level == 3` trong `reports/clinical/targets.csv`, tính trung bình `lần lặp → nốt → bệnh nhân` (kèm chỉ số theo nốt để đối chiếu), KTC 95% bootstrap theo bệnh nhân (`n_boot = 10000, seed = 2024`) và kiểm định Wilcoxon ghép cặp + hiệu chỉnh Holm (`max_diff < 1e-12`). Các mức đồng thuận thấp hơn (`1`, `2` bác sĩ, nhóm `≥ 2` bác sĩ `219` nốt / `109` BN và `Toàn tập` `371` nốt / `164` BN) được trình bày minh bạch trong bảng phân tầng theo mức đồng thuận ở Phụ lục B để lý giải định lượng ảnh hưởng của nhiễu nhãn đơn bác sĩ.
       + *Tầng 1 (`tier1_candidates.csv`, 5 Detector `D0..D4` trên `LNDb`) — Quy tắc chính xác `< 1e-12`, cấm xấp xỉ chia điểm:* Do FROC/CPM là chỉ số mức toàn ca chụp (`FP/scan`) và `tier1_candidates.csv` không lưu `target_id` trên từng dòng ứng viên, báo cáo Tầng 1 trên `LNDb` sử dụng **100% số liệu chính xác từ CSV nguồn**: (i) FROC/CPM toàn ca chụp cho cả 5 Detector `D0..D4` trên nhóm ca đa bác sĩ đồng thuận (`n_readers ≥ 2`: `177` ca, `219` nốt `agr_level ≥ 2`, và nhóm `67` ca có đủ `3` bác sĩ đọc `n_readers == 3` / toàn tập `236` ca), kết hợp với (ii) tỷ lệ phát hiện trúng chính xác trên đúng **`44` nốt đồng thuận `3/3` (`agr_level = 3`)** tại ngưỡng vận hành giao diện (`Hit Rate @Top-1/3/5/10` tính trực tiếp từ `tier3_runs.csv` cho `D0, D3, D4`). Tuyệt đối không dùng phép chia đều điểm nội suy trong scan nhiều nốt.
       + *Tuân thủ giấy phép `CC BY-NC-ND 4.0`:* Tuyệt đối không đưa ảnh CT gốc, mặt nạ hay `trainNodules_gt.csv` của `LNDb` vào git; chỉ đọc các bảng chỉ số dẫn xuất trong `reports/clinical/`.
     - **Kiểm nghiệm mở rộng khác miền bệnh học trên `NSCLC-Radiogenomics` (`66` bệnh nhân — tách thành Tiểu mục riêng trong Chương 5):** Trình bày trong một **tiểu mục độc lập** có ghi chú rõ bản chất bệnh học riêng biệt: đây là tập **khối u ung thư phổi không tế bào nhỏ (`NSCLC`) giai đoạn phẫu thuật** (`10–29 mm`, trung vị `18,9 mm`, nhãn đơn không có mức đồng thuận đa bác sĩ, biên thường kèm tua gai/kính mờ và `CAAF-ResUNet v1.0.0` từng được chọn trên tập này ở Phase 11), chỉ dùng làm phép thử mở rộng trái miền bệnh học để chứng minh kiến trúc `RGSN-CAAFNet-2.5D` và hệ thống `S5/S6` vẫn duy trì ưu thế trước `CAAF-ResUNet` (`S1/S2/S3/S4`).
     - **Loại bỏ `RIDER Lung CT` và `NSCLC-Radiomics` khỏi báo cáo Niên luận:** Giữ nguyên `src/rgsn/idc_external_adapter.py`, `tests/test_idc_external_adapter.py` và thư mục kết quả `reports/clinical_3cohorts/` trong kho mã/ổ đĩa, nhưng **không đưa `RIDER Lung CT` và `NSCLC-Radiomics` vào văn bản, bảng biểu hay tài liệu tham khảo của báo cáo Niên luận (`docs/THESIS/REPORTS/latex/`)**.
     - **Kỷ luật diễn giải thống kê không đổi:** Chỉ gọi là *"có ý nghĩa thống kê"* khi $p_{\text{Holm}} < 0{,}05$; mọi phép so có $\Delta > 0$ nhưng $p_{\text{Holm}} \ge 0{,}05$ (ví dụ khi cỡ mẫu bệnh nhân thu hẹp còn $n = 33$ ở nhóm `3/3` bác sĩ) đều phải ghi trung thực giá trị $\Delta$, KTC 95% và $p_{\text{Holm}}$.

### Phase 21 — Hai chế độ máy chủ: Laptop nội bộ & Colab GPU

#### 21.1 Nguyên tắc chung

Cả hai option dùng **cùng giao diện, cùng backend, cùng gói mô hình**; chỉ khác máy chạy backend. Người dùng luôn mở địa chỉ của laptop và không phải cài gì ngoài trình duyệt.

```
Option 1:  Máy trong mạng ──Wi-Fi/LAN──► Laptop [giao diện :3000 → backend 127.0.0.1:8000 → mô hình CPU]

Option 2:  Máy trong mạng ──Wi-Fi/LAN──► Laptop [giao diện :3000]
                                              └──Internet──► link ngrok / cloudflared ──► Colab [backend → mô hình GPU]
```

| Tiêu chí | Option 1 — Laptop nội bộ | Option 2 — Colab GPU |
|---|---|---|
| Nơi chạy mô hình | Laptop (CPU) | Colab GPU `T4` |
| `ngrok` / `cloudflared` | Không cần | Cần, vì Colab không có địa chỉ công khai |
| Internet | Không cần | Bắt buộc trong suốt lúc dùng |
| Ảnh CT đi đâu | Ở lại mạng nội bộ | Rời mạng nội bộ, qua đường hầm tới máy của Google |
| Thời gian quét một ca | 3,9–5,6 phút (đo trên i3-1005G1, 2 ca NSCLC) | Dự kiến 2–4 giây, **chưa đo** |
| Khi nào dùng | Mặc định; demo chắc chắn; dùng chung trong phòng | Cần quét nhanh và có Internet ổn định |

**Phạm vi:** không mở ứng dụng lên web công khai. VPS, tên miền, TLS tự động vẫn thuộc `M4`; đăng nhập qua hệ thống tài khoản của bệnh viện (OIDC) thuộc `M6`.

**Dữ liệu:** Option 2 **chỉ** dùng dữ liệu nghiên cứu công khai. Option 1 cũng chỉ dùng dữ liệu công khai cho tới khi có cả đăng nhập (§21.4) lẫn HTTPS (chưa lên lịch). Ứng dụng là công cụ nghiên cứu, không dùng cho chẩn đoán.

#### 21.2 Option 1 — `app/start_lan.bat`

- **Chế độ chạy thật là bắt buộc.** `start.bat` chạy `next dev`; Next.js chặn tài nguyên phát triển từ địa chỉ khác `localhost`. Phép thử ngày 2026-12-24 bằng Chrome qua IP của laptop: với `next dev`, trang hiện nhưng nút **không hoạt động**; với bản đã build, trang và nút hoạt động, `/api/v1/info` trả `200`. Phép thử này chạy từ chính laptop, **chưa** thử từ máy thứ hai.
- **Đã làm** (2026-12-24): phần bật giao diện nằm ở `app/frontend/scripts/lan.mjs` (`build` / `serve` / `urls`).
- Trình tự: kiểm `uv`, `pnpm` → tạo quản trị viên đầu tiên nếu chưa có → build giao diện nếu chưa có bản build hoặc mã / `BACKEND_URL` đã đổi → bật backend ở `127.0.0.1:8000`, 1 tiến trình → đợi `/readyz` → bật giao diện ở `0.0.0.0:3000` → in mọi địa chỉ IPv4 đang dùng dạng `http://<IP>:3000`.
- Giao diện chạy bằng `node .next/standalone/server.js` kèm thư mục `static`, đúng chế độ `standalone` như trong Docker. Máy chủ Next không tự ghi địa chỉ người dùng và chuyển nguyên header giả, nên `scripts/lan-client-ip.mjs` ghi đè `X-Forwarded-For` bằng địa chỉ kết nối thật; backend chỉ tin header này từ `127.0.0.1`.
- Không mở cổng `8000` ra mạng: mọi yêu cầu đi qua giao diện.
- **Tường lửa:** script không tự sửa tường lửa; chỉ in hướng dẫn cho phép cổng `3000` trên mạng tin cậy.
- **Giới hạn đã biết:** Wi-Fi công cộng hoặc Wi-Fi khách có thể chặn các máy thấy nhau; IP đổi khi đổi mạng; laptop không được ngủ; mỗi lúc chỉ quét một ca, tối đa `MAX_SESSIONS = 8` phiên. Lượt quét dài nhất đã đo là 5,6 phút, sát hạn chờ 6 phút (`proxyTimeout = 360 s`), nên cần đo lại khi có nhiều máy dùng.

#### 21.3 Option 2 — `notebooks/21_colab_demo_server.ipynb`

- **Đã viết** notebook và test hợp đồng (2026-12-24), **chưa chạy trên Colab**. Mặc định `TUNNEL = "auto"`: có secret `NGROK_AUTHTOKEN` thì dùng `ngrok` (thêm `NGROK_DOMAIN` để link cố định), không có thì dùng `cloudflared` với link đổi mỗi lần chạy. Giao diện trong Docker nối tới link qua `app/deploy/compose.colab.yaml`.
- [Điều khoản Colab](https://research.google.com/colaboratory/faq.html) cấm cung cấp dịch vụ web không liên quan tới tính toán tương tác, và gói miễn phí có thể ngắt phiên. Vì vậy Option 2 chỉ dùng cho buổi demo ngắn có người trông, không làm máy chủ thường trực.
- Notebook lấy mã nguồn, chép hai gói `production` từ Drive (kiểm SHA-256 với `app/models/registry*.yaml`), cài phụ thuộc không có `torch`, đặt `ORT_PROVIDER=cuda`, bật backend rồi mở đường hầm. Phải kiểm `CUDAExecutionProvider` thật sự được dùng, vì mã hiện tại tự rơi về CPU khi thiếu GPU.
- **Chọn đường hầm:** `TUNNEL = "auto" | "ngrok" | "cloudflared"`. `NGROK_AUTHTOKEN` và mật khẩu của tài khoản quản trị chỉ đọc từ Colab Secrets; không in ra, không ghi vào notebook.
- **Nối với laptop:** giao diện trên laptop đọc `BACKEND_URL`. Giá trị này được **ghi cố định lúc build**, nên link đổi thì phải build lại; `start_lan.bat` phải phát hiện thay đổi và build lại. Ưu tiên link cố định nếu tài khoản đường hầm có.
- **Phải thử trong lần chạy Colab đầu tiên** (`tools/check_server_case.py --mode option2`)**:**
  1. Trang cảnh báo của `ngrok` miễn phí có chen vào phản hồi `/api` do giao diện chuyển tiếp hay không. Nếu có và không gửi được header `ngrok-skip-browser-warning` thì dùng `cloudflared`.
  2. Đường hầm có ngắt yêu cầu dài hoặc giới hạn dung lượng tải lên hay không (ca CT có thể trên 150 MB, dù `MAX_UPLOAD_MB = 1024`).
  3. Hạn mức dữ liệu của gói miễn phí có đủ cho một buổi demo hay không.
- **Dự phòng:** Colab ngắt hoặc mất Internet → chạy lại `start_lan.bat` với `BACKEND_URL` mặc định để quay về Option 1. Phiên đang mở trên Colab sẽ mất, nên người dùng phải tải gói kết quả về trước.
- Kết thúc demo: đóng đường hầm và ngắt phiên Colab.

#### 21.4 Tài khoản, phân quyền, đăng nhập & nhật ký truy cập

*Phạm vi do chủ dự án chốt ngày 2026-12-24; đã viết mã và kiểm thử cùng ngày (`caafseg_api/services/auth.py`, `auth_gate.py`, `routers/auth.py`, `users.py`).*

**Bật / tắt.** `AUTH_ENABLED` ở backend, mặc định tắt để `start.bat`, test và demo trên chính laptop giữ hành vi cũ. `start_lan.bat` và notebook 21 **luôn bật**; backend từ chối khởi động nếu bật mà chưa có tài khoản quản trị nào.

**Tài khoản.** Lưu trong SQLite `AUTH_DIR/auth.db`, tách khỏi thư mục phiên và không đưa vào git. Mật khẩu băm bằng `hashlib.scrypt` với muối riêng, không thêm phụ thuộc mới. Tài khoản quản trị đầu tiên tạo bằng lệnh nhập mật khẩu ẩn; **không có mật khẩu mặc định**. Không có tự đăng ký.

**Phiên đăng nhập.** Mã ngẫu nhiên trong cookie `HttpOnly`, `SameSite=Strict`; máy chủ chỉ lưu bản băm. Hết hạn sau 60 phút không dùng hoặc 12 giờ, khi đăng xuất hoặc bị khóa tài khoản. Người dùng tự đổi được mật khẩu. Yêu cầu ghi / xóa phải có header `X-CAAFSEG-CSRF: 1`; trang web khác không gửi được header tự đặt này nếu không được CORS cho phép. Không dùng `Origin` như bản nháp vì qua giao diện và đường hầm, `Host` mà backend nhận khác địa chỉ người dùng mở. Sai mật khẩu 5 lần liên tiếp thì khóa tạm 5 phút; thông báo lỗi không cho biết tên tài khoản có tồn tại hay không.

**Phân quyền.**

| Việc | Bác sĩ | Quản trị |
|---|---|---|
| Tải lên, quét, phân đoạn, sửa, xuất, xóa ca **của mình** | Có | Không |
| Mở ca của người khác | Không (`404`, không tiết lộ ca có tồn tại) | Không |
| Tạo, khóa tài khoản; đặt lại mật khẩu | Không (`403`) | Có |
| Xem nhật ký truy cập | Không (`403`) | Có |
| Nạp lại mô hình | Không | Có; `ADMIN_TOKEN` vẫn dùng được cho script |

Mỗi ca ghi chủ sở hữu lúc tải lên. Quản trị không xem ảnh CT để giữ nguyên tắc quyền tối thiểu. Chia sẻ ca giữa các bác sĩ chưa làm.

**Giao diện.** Thêm trang đăng nhập, nút đăng xuất kèm tên người dùng, và một trang quản trị gồm danh sách tài khoản và nhật ký. Phiên hết hạn giữa chừng thì báo rõ và không âm thầm mất phần sửa chưa lưu. Có đủ `vi` và `en`; client API sinh lại từ OpenAPI. Mục này **được phép sửa `app/frontend`**.

**Nhật ký truy cập.** Bảng chỉ thêm, tách khỏi log kỹ thuật ở §13.6.

- Mỗi dòng gồm: thời điểm (UTC), tài khoản, hành động, 8 ký tự đầu của mã ca, kết quả, địa chỉ IP, `request_id`. Địa chỉ IP phải lấy đúng khi yêu cầu đi qua giao diện, và chỉ tin header chuyển tiếp từ chính máy chạy giao diện.
- Hành động: đăng nhập (đạt / lỗi), đăng xuất, tải ca lên, mở ca, quét, phân đoạn, sửa, xóa, xuất, thay đổi tài khoản, nạp mô hình, ca tự xóa do hết hạn. **Mở ca** ghi một lần cho mỗi lượt mở, không ghi từng lát.
- Yêu cầu của tài khoản đang đăng nhập bị chặn vì sai quyền hoặc thiếu header chống giả mạo được ghi **từng lượt** với kết quả *bị từ chối*, đúng việc định làm (suy từ đường dẫn vì router chưa chạy), lý do `forbidden` / `csrf` ở cột chi tiết. Đường dẫn không thuộc việc nào ở trên ghi là `admin` hoặc `csrf`.
- **Không** ghi mật khẩu, tên tệp gốc, nội dung ghi chú hay tag DICOM. Vì ca được tự xóa và mã ca là ngẫu nhiên, nhật ký cho biết ai làm gì với ca nào, không cho biết ca đó thuộc bệnh nhân nào.
- Giữ `AUDIT_RETENTION_DAYS` ngày (mặc định 365); xuất được CSV.
- Người có quyền trên máy chủ vẫn sửa được tệp nhật ký; chống sửa nằm ngoài phạm vi.

**Riêng Option 2.** Đường hầm mở thẳng tới backend nên bắt buộc bật đăng nhập; notebook dừng nếu thiếu. Đĩa Colab mất khi ngắt phiên, nên `auth.db` phải chép từ Drive lúc bắt đầu và chép ngược định kỳ; Colab ngắt đột ngột có thể mất các dòng nhật ký cuối.

**Chưa làm ở giai đoạn này:** HTTPS, mã hóa dữ liệu trên đĩa, sao lưu, quy trình sự cố, kiểm thử xâm nhập. Hệ quả: trong mạng nội bộ, mật khẩu và ảnh CT đi qua HTTP không mã hóa, người cùng mạng có thể nghe lén. Vì vậy vẫn chỉ dùng dữ liệu công khai, và không dùng lại mật khẩu của tài khoản khác.

#### 21.5 Kiểm thử & nghiệm thu

- Test API tự động: chưa đăng nhập / sai / đúng / hết hạn / bị khóa; hai bác sĩ không chạm được ca của nhau trên **mọi** đường dẫn ca chụp (test duyệt danh sách route để đường dẫn mới không bị bỏ sót); quyền quản trị; miễn trừ `/healthz`, `/readyz`; `ADMIN_TOKEN` vẫn hoạt động; nhật ký đủ dòng và không chứa thông tin cấm; tắt đăng nhập thì test cũ xanh.
- Vitest và Playwright: đăng nhập, đăng xuất, hết phiên khi đang sửa, trang quản trị.
- Test hợp đồng notebook 21: không có token cứng, tham số ở cell đầu.
- Công cụ `tools/check_server_case.py` chạy một ca CT thật qua đúng đường người dùng đi và đo từng bước; `--repeat` đo SLO §13.6.
- Thử tay, ghi biên bản: Option 1 từ máy thứ hai khi laptop ngắt Internet; Option 2 kèm thời gian quét thật; chuyển Option 2 → Option 1.
- Không đổi mã đóng băng `v3.3-phase8-freeze`, `src/detect`, `src/rgsn` hay gói mô hình.

#### 21.6 Option 3 — laptop quản lý mọi thứ, Colab chỉ chạy hai mô hình

*Yêu cầu của chủ dự án ngày 2026-12-24. Là chế độ **thêm vào**: Option 1 và Option 2 giữ nguyên hành vi. Hướng dẫn chạy (RUNBOOK mục 1) chọn hai cách chính, đều bằng Docker: **Cách 1** = Option 1 trong Docker, **Cách 2** = Option 3 này; `start.bat`, `start_lan.bat` và Option 2 là cách phụ.*

```
Máy trong mạng ──Wi-Fi/LAN──► Laptop [giao diện + backend: tài khoản, ca, mặt nạ, nhật ký, mô hình dự phòng]
                                              └──Internet──► đường hầm ──► Colab [worker: Detector + bộ phân đoạn trên GPU]
```

- **Bật:** `REMOTE_MODEL_URL` + `REMOTE_MODEL_KEY` ở backend; trong Docker là `app/deploy/compose.gpu.yaml` đọc `COLAB_URL`, `COLAB_KEY` từ `.env`. Để trống thì backend chạy như Option 1. Phía Colab là `notebooks/22_colab_gpu_worker.ipynb`, chạy `caafseg_api.worker:create_worker_app`.
- **Ảnh CT:** mở ca là gửi nền, mỗi ca một lần, chia nhóm 8 MB, nén không mất dữ liệu (đo trên `R01-001`, 304 lát: 159 MB còn khoảng 92 MB). Chỉ gửi voxel, hình học và độ dày lát; không gửi mã ca, tài khoản, tên tệp hay tag DICOM. Worker giữ ảnh trong RAM, xóa khi laptop xóa ca, khi ca hết hạn, sau 90 phút không dùng hoặc khi vượt 3 GB.
- **Cùng một mô hình:** mỗi yêu cầu kèm `id@version` và mã băm bundle; worker từ chối nếu khác (`409 model_mismatch`). Hậu xử lý dùng đúng `caafseg.detect` và `caafseg.segment`, nên kết quả từ xa trùng kết quả tại chỗ, chỉ khác sai số làm tròn giữa CPU và GPU.
- **Dự phòng tự động:** Colab tắt, mất mạng, sai khóa, khác mô hình, mất kết nối giữa lượt quét hoặc gửi ảnh quá 240 giây → backend tự quét bằng mô hình tại chỗ; người dùng không gặp lỗi, ca đang mở không mất. Phân đoạn khi ảnh chưa gửi xong cũng chạy tại chỗ. Worker khởi động lại thì ảnh được gửi lại.
- **Giao diện:** `/info` có `compute` (`local` / `remote` / `remote_down`), kết quả quét có `ran_on`; khung gợi ý nốt hiện đang chạy ở đâu.
- **Bảo mật:** mọi đường dẫn `/worker/v1/*` cần khóa ít nhất 32 ký tự, so sánh thời gian hằng; notebook kiểm `401` khi không có khóa rồi mới mở đường hầm. Client không đi theo chuyển hướng nên khóa không sang máy khác. Khóa chỉ nằm trong `.env` và Colab Secrets.
- **Kiểm thử:** `app/backend/tests/test_api_remote.py` chạy worker thật trên cổng nội bộ. **Đã chạy trên Colab thật ngày 2026-12-24** (chủ dự án thử, một ca): theo nhật ký truy cập, từ lúc tải ca xong tới khi có kết quả quét là 53 giây, gồm cả gửi ảnh qua đường hầm và thời gian người dùng bấm nút; quét bằng laptop trong Docker cùng ngày mất 377 và 404 giây (hai ca). Thời gian quét riêng trên GPU **chưa ghi lại được**, vì nhật ký container của lượt đó mất khi đổi về Cách 1.

---

## Phụ lục A — Bảng tổng hợp CLI của toàn bộ script

*(Hợp đồng kiểm thử tự động với `tests/test_notebooks_contract.py` — mọi thay đổi cờ CLI bắt buộc cập nhật đồng bộ tại `build_parser()`, cell 1 của notebook tương ứng và bảng dưới đây)*

| Phase | Script | Tham số CLI đầy đủ | Số lượng |
|---|---|---|---|
| P1 | `src.data.build_index` | `--lidc-dir`, `--luna16-dir`, `--out-dir`, `--workers` | 4 |
| P5 | `src.data.preprocess_lidc` | `--raw-dir`, `--index-dir`, `--out-dir`, `--config`, `--workers`, `--limit` | 6 |
| P5 | `src.data.preprocess_luna16` | `--raw-dir`, `--lidc-dir`, `--index-dir`, `--out-dir`, `--config`, `--workers`, `--limit` | 7 |
| P5 | `src.data.make_splits` | `--index`, `--out`, `--config`, `--mode` | 4 |
| P5 | `src.data.pack_h5` | `--interim-dir`, `--splits`, `--out-dir`, `--config`, `--copy-to-drive-dir` | 5 |
| P6 | `src.train` | 5 chung (`--config`, `--dataset`, `--data-dir`, `--out-dir`, `--set`) + 4 điều khiển (`--resume`, `--run-name`, `--max-batches`, `--overfit-steps`) + 11 cờ tắt (§6.1.1: `--model`, `--aaf-mode`, `--loss`, `--lambda`, `--epochs`, `--batch-size`, `--lr`, `--weight-decay`, `--amp`/`--no-amp`, `--augment`/`--no-augment`, `--seed`) | 20 |
| P6 | `src.evaluate` | `--run-dir`, `--data-dir`, `--dataset`, `--ckpt`, `--split`, `--batch-size`, `--threshold`, `--save-preds`/`--no-save-preds` | 8 |
| P9 | `src.stats_test` | `--a`, `--b`, `--metric`, `--out` | 4 |
| P9 | `src.report` | `--exp-root`, `--out-dir`, `--ckpt`, `--seed`, `--include-sensitivity` | 5 |
| P9 | `src.visualize` | `--run-dirs`, `--kind`, `--out-dir`, `--data-dir`, `--ckpt`, `--split`, `--patch-ids`, `--layer`, `--dataset` | 9 |
| P10 | `tools/download_external_nsclc.py` *(công cụ, ngoài hợp đồng notebook)* | `--out-dir`, `--lidc-index`, `--max-diameter-mm`, `--max-slice-thickness-mm`, `--min-margin-px`, `--min-slices`, `--max-patients`, `--seg-batch-size`, `--ct-batch-size`, `--estimate-only` / `--dry-run` | 11 |
| P10 | `src.data.preprocess_nsclc` | `--raw-dir`, `--selected`, `--out-dir`, `--config`, `--workers`, `--limit` | 6 |
| P10 | `src.evaluate_external` | `--run-dir`, `--data-dir`, `--ext-dataset`, `--ckpt`, `--batch-size`, `--save-preds`/`--no-save-preds` | 6 |
| P10 | `src.external_report` | `--exp-root`, `--ext-dataset`, `--ckpt`, `--seed`, `--selected`, `--n-boot`, `--boot-seed`, `--out-dir` | 8 |
| P11 | `src.export_bundle` | `--run-dir`, `--ckpt`, `--version`, `--bundle-id`, `--out-dir`, `--opset`, `--parity-data`, `--parity-n` | 8 |
| P11 | `caafseg.eval.click_eval` | `--raw-dir`, `--selected`, `--model-store`, `--model`, `--jitter-px`, `--repeats`, `--seed`, `--n-boot`, `--out-dir` | 9 |
| P14 | `caafseg.eval.evaluate_bundle` | `--kind`, `--candidate`, `--baseline`, `--partner`, `--model-store`, `--clinical-dir`, `--run-suite`, `--nsclc-dir`, `--lndb-dir`, `--cache-dir`, `--internal-candidate`, `--internal-baseline`, `--ops`, `--model-card`, `--out-dir`, `--n-boot`, `--seed`, `--reproduce`, `--data-dir`, `--exp-root` | 20 |
| P14 | `caafseg.eval.internal_click` *(chạy Local, ngoài hợp đồng notebook)* | `--models`, `--luna16-dir`, `--lidc-dir`, `--model-store`, `--index-dir`, `--splits-dir`, `--config`, `--cache-dir`, `--out`, `--limit` | 10 |
| P14 | `caafseg.eval.validate_promotions` *(chạy trong `model-validate.yml`, ngoài hợp đồng notebook)* | `--models-dir`, `--no-download` | 2 |
| P21 | `tools/check_server_case.py` *(công cụ, ngoài hợp đồng notebook)* | `--base-url`, `--ct`, `--username`, `--password-env`, `--mode`, `--max-detect-s`, `--click`, `--repeat`, `--out` | 9 |
| P15 | `src.detect.preprocess_3d` | `--dataset`, `--raw-dir`, `--out-dir`, `--splits`, `--config`, `--workers`, `--limit`, `--qc-dir` | 8 |
| P15 | `src.detect.train_det` | `--config`, `--data-dir`, `--splits`, `--out-dir`, `--set`, `--resume`, `--run-name`, `--epochs`, `--batch-size`, `--grad-accum`, `--lr`, `--amp`/`--no-amp`, `--seed`, `--max-batches`, `--overfit-steps` | 15 |
| P15 | `src.detect.eval_det` | `--run-dir`, `--data-dir`, `--splits`, `--dataset`, `--ckpt`, `--stride`, `--score-thresh`, `--nms-siou`, `--n-boot`, `--seed`, `--out-dir` | 11 |
| P15 | `src.detect.export_det_bundle` | `--run-dir`, `--ckpt`, `--version`, `--bundle-id`, `--out-dir`, `--opset`, `--parity-data`, `--parity-n`, `--sw-stride-cpu` | 9 |
| P17 | `caafseg.eval.e2e_eval` | `--luna16-dir`, `--nsclc-dir`, `--splits`, `--selected`, `--model-store`, `--detect-model`, `--seg-model`, `--top-k`, `--min-score`, `--n-boot`, `--seed`, `--out-dir` | 12 |
| P18B | `src.data.make_bcbic` *(Phase 18B — chạy Local, ngoài hợp đồng notebook)* | `--raw-dir`, `--lidc-dir`, `--index-dir`, `--src-interim-dir`, `--out-dir`, `--config`, `--bcbic-config`, `--workers`, `--limit` | 9 |
| P18B | `tools/report_bcbic.py` *(công cụ hậu kiểm, ngoài hợp đồng notebook)* | `--exp-root`, `--out-dir`, `--ckpt` | 3 |
| P20 | `src.rgsn.preprocess_25d` *(chạy Local, ngoài hợp đồng notebook)* | `--dataset`, `--raw-dir`, `--lidc-dir`, `--index-dir`, `--splits`, `--out-dir`, `--config`, `--workers`, `--limit` | 9 |
| P20 | `src.rgsn.pack_25d` *(chạy Local, ngoài hợp đồng notebook)* | `--interim-dir`, `--splits`, `--out-dir`, `--qc-dir`, `--ref-interim-dir`, `--qc-samples`, `--allow-partial` | 7 |
| P20 | `src.rgsn.eval_internal_click` *(chạy Local bằng `uv run --project app/backend`, ngoài hợp đồng notebook)* | `--luna16-dir`, `--lidc-dir`, `--index-dir`, `--splits-dir`, `--config`, `--model-store`, `--model`, `--out-dir`, `--cache-dir`, `--radius-repeats`, `--seed`, `--n-boot`, `--limit` | 13 |
| P20 | `src.rgsn.train_25d` | `--config`, `--dataset`, `--data-dir`, `--out-dir`, `--set`, `--resume`, `--run-name`, `--max-batches`, `--overfit-steps`, `--epochs`, `--batch-size`, `--lr`, `--amp`/`--no-amp`, `--seed` | 14 |
| P20 | `src.rgsn.eval_25d` | `--run-dir`, `--data-dir`, `--dataset`, `--ckpt`, `--split`, `--modes`, `--batch-size`, `--save-preds`/`--no-save-preds` | 8 |
| P20 | `src.rgsn.export_bundle_v2` | `--run-dir`, `--ckpt`, `--version`, `--bundle-id`, `--out-dir`, `--opset`, `--parity-data`, `--parity-n`, `--tracked-propagation`/`--no-tracked-propagation`, `--centroid-jump-factor`, `--adaptive-extent`/`--no-adaptive-extent` | 11 |
| P19 | `tools/report_detect_ablation.py` *(công cụ hậu kiểm, ngoài hợp đồng notebook)* | `--exp-root`, `--data-dir`, `--splits-dir`, `--out-dir`, `--n-boot`, `--seed` | 6 |
| P20 | `tools/report_rgsn_internal.py` *(công cụ hậu kiểm, ngoài hợp đồng notebook)* | `--exp-root`, `--baseline`, `--out-dir`, `--ckpt` | 4 |
| P20 | `src.rgsn.lndb_adapter` *(Colab, ngoài hợp đồng notebook — giữ trong mã nguồn)* | `--work-dir`, `--cache-dir`, `--save-cache`, `--parts`, `--workers`, `--labels-only` | 6 |
| P20 | `src.rgsn.idc_external_adapter` *(Colab, ngoài hợp đồng notebook)* | `--dataset`, `--work-dir`, `--lidc-index`, `--nsclc-selected`, `--min-diameter-mm`, `--max-diameter-mm`, `--max-slice-thickness-mm`, `--min-slices`, `--seg-batch-size`, `--ct-batch-size`, `--dry-run` | 11 |
| P20 | `src.rgsn.clinical_eval_suite` *(Colab GPU, ngoài hợp đồng notebook)* | `--stage`, `--nsclc-dir`, `--rider-dir`, `--radiomics-dir`, `--lndb-dir`, `--model-store`, `--bench-store`, `--cache-dir`, `--out-dir`, `--ref-dir`, `--n-boot`, `--seed`, `--load-workers`, `--det-parallel`, `--seg-parallel`, `--limit` | 16 |

---

## Phụ lục B — Đặc tả 12 Notebook (`notebooks/`, đủ 100% tham số CLI)

Mọi notebook đều tự đủ; **cell đầu tiên luôn là cell tham số** chứa 100% tham số CLI của Phụ lục A. Khuyến nghị chọn Runtime: **`L4 GPU` (Standard RAM)** hoặc **`T4 GPU` (Standard RAM, bật `AMP = True`)** cho các notebook `10, 11, 12, 14, 15, 16` và **Colab Pro CPU High-RAM (8 vCPU)** cho `02_colab_preprocess_detect.ipynb` để tối ưu ngân sách 160 Compute Units.

| Notebook | Runtime khuyến nghị | Script gọi | Mục đích |
|---|---|---|---|
| `00_colab_data_survey.ipynb` | Local CLI *(hoặc Colab CPU)* | `src.data.build_index` + khảo sát | Lập `data/index/`, kiểm tra 1.018 scan LIDC & 888 scan / 1.186 nốt LUNA16, vẽ chồng 5 scan, chốt `configs/data.yaml` |
| `01_colab_preprocess.ipynb` | Local CLI *(hoặc Colab CPU)* | `preprocess_lidc`, `preprocess_luna16`, `make_splits`, `pack_h5` | Tiền xử lý (resume theo `_DONE`), chia tập `patient` 0% rò rỉ, đóng gói `.h5` + SHA-256 + vẽ lưới 32 patch |
| `02_colab_preprocess_detect.ipynb` | **Colab Pro CPU High-RAM** *(8 vCPU)* | `pytest`, `src.detect.preprocess_3d` | Phase 15.1: tiền xử lý 3D độc lập trên Google Drive cho `luna16` (888 scan), `lidc` (1.018 scan) và `nsclc` (66 ca) ra `.npz` `int16` HU nguyên bản (0 lượng tử hóa `uint8`), tự động nạp metadata `data/index/` & `data/splits/` từ Drive, hỗ trợ giải nén tạm `.zip` về `/content/` hoặc đọc thư mục giải nén trên Drive, resume atomic theo `meta/*.json`, lưu split `detect_<ds>.json` + ảnh QC 3 mặt cắt ra Drive, kiểm 4 tiêu chí §15.1 + `verify_manifest`, cell cuối `_AUTO_DISCONNECT` |
| `10_colab_train.ipynb` | **Colab GPU `L4` / `T4`** (Standard RAM) | `pytest`, `src.train` | Chạy `pytest` đầy đủ, đo tham số/VRAM/EDT, smoke test 11 configs, `--overfit-steps`, train đơn lẻ hoặc `RUN_QUEUE`, `--resume` |
| `11_colab_evaluate.ipynb` | **Colab GPU `T4` / `L4`** (Standard RAM) | `src.evaluate`, `src.evaluate_external` | Đánh giá 1, nhiều run hoặc `"ALL"`, lặp qua `CKPTS` (`["last", "best"]`); Phase 10: `RUN_EXTERNAL = True` suy luận 16 run chính (hoặc `"MAIN16+EXTRA"`) trên `nsclc/test.h5` → `eval_ext-nsclc_<ckpt>/` |
| `12_colab_stats_figures.ipynb` | **Colab GPU `T4` / `L4`** (Standard RAM) | `src.report`, `src.stats_test`, `src.visualize` | Sinh bảng Markdown (kể cả `sensitivity.md`), kiểm định t-test + Wilcoxon (chặn cặp khác tập dữ liệu / khác tập test S1), lọc ứng viên C1–C5 **riêng từng nhóm** `luna16` / `lidc` / `luna16_s1` (176 `patch_id` trùng tên giữa test LUNA16 và LIDC), vẽ `dotplot`, `diffmap`, `gradcam`, `weights` theo nhóm với đúng `.h5` (`processed` hoặc `processed_s1_slice`) và Figure 2 gộp LUNA16 + LIDC bằng **một** lệnh `--kind loss` (`VIZ_LOSS_RUN_DIRS`) — một lần *Run all* |
| `13_colab_export_bundle.ipynb` | Colab **CPU** (GPU không bắt buộc) | `pytest`, `src.export_bundle` | Phase 11: xuất model bundle ONNX (`model.onnx`, `weights.pt`, `bundle.yaml`, `eval/`, `SHA256SUMS`) cho một run hoặc danh sách rút gọn sau `CP-10`, cổng parity ONNX ↔ PyTorch trên `nsclc/test.h5`, in dòng `registry.yaml` (`stage: candidate`) |
| `14_colab_train_detect.ipynb` | **Colab GPU `L4`** (Standard RAM) | `pytest`, `src.detect.train_det`, `src.detect.eval_det`, `src.detect.export_det_bundle` | Phase 15: chép độc lập `data/detect_3d/{DATASET,nsclc}` từ Drive về `/content/detect_3d` (kiểm SHA-256), `pytest tests/test_detect_*.py` (kể cả bài cần torch), `MODE` = `smoke` / `overfit` / `train` / `eval_only`, chấm FROC/CPM (`luna16` / `lidc` val + test, `nsclc` test), xuất bundle `caafdet-*` qua cổng parity ONNX ↔ PyTorch, cell cuối `_AUTO_DISCONNECT` |
| `15_colab_e2e_eval.ipynb` | **Colab GPU `T4` / `L4`** (Standard RAM), `onnxruntime-gpu`, không torch | `pytest`, `caafseg.eval.e2e_eval` | Phase 17: chép 2 bundle từ `DRIVE_ROOT/models` (kiểm SHA-256 với `app/models/registry*.yaml`), chép song song 8 luồng **đúng 184 scan `test`** LUNA16 (`detect_luna16.json`) + 66 BN NSCLC về `/content/e2e`, `pytest` (`test_e2e_eval.py`, `test_detect_runtime.py`, `test_no_torch.py`), chạy Tầng 1 + Tầng 2 + phân rã §17.2 → `OUT_DIR/e2e_<tag>.{md,json}` + CSV từng ca, cell cuối `_AUTO_DISCONNECT` |
| `16_colab_train_rgsn.ipynb` | **Colab GPU `L4`** (Standard RAM) | `pytest`, `src.rgsn.train_25d`, `src.rgsn.eval_25d`, `src.rgsn.export_bundle_v2` | Phase 20: chép `data/processed_25d/<dataset>` từ Drive về đĩa máy ảo (kiểm SHA-256), `pytest tests/test_rgsn_*.py`, `MODE` = `smoke` / `overfit` / `train` / `eval_only`, hàng đợi `RGSN_RUN_QUEUE` cho `A1..A5` và 3 seed (tự chạy mới / chạy tiếp / bỏ qua), chấm `val` + `test`, xuất bundle `interface_version: 2` qua cổng parity, bảng tổng hợp, cell cuối `_AUTO_DISCONNECT` |
| `20_user_inference.ipynb` | Local (môi trường `app/backend`) *hoặc* Colab CPU, không torch | `caafseg` (thư viện) / REST API, `caafseg.eval.click_eval` | Phase 11: dùng mô hình như người dùng (đọc CT, click, mặt nạ 3D, số đo, cờ, xuất NIfTI/JSON/PNG) và đánh giá click hàng loạt trên 66 BN NSCLC |
| `21_colab_demo_server.ipynb` | Colab GPU `T4`, `onnxruntime-gpu`, không torch | `caafseg_api` (backend) + `cloudflared` / `ngrok` | Phase 21.2: máy chủ demo cho giao diện ở laptop; không có CLI. Bí mật `GH_TOKEN`, `ADMIN_PASSWORD`, `NGROK_AUTHTOKEN` chỉ đọc từ Colab Secrets (§21.3) |
| `22_colab_gpu_worker.ipynb` | Colab GPU `T4`, `onnxruntime-gpu`, không torch | `caafseg_api.worker` + `cloudflared` / `ngrok` | Phase 21, Option 3: chỉ chạy hai mô hình cho backend trên laptop; không có tài khoản hay ca lưu trên Colab. Bí mật `GH_TOKEN`, `COLAB_KEY`, `NGROK_AUTHTOKEN` chỉ đọc từ Colab Secrets (§21.6) |

### Cell tham số đầy đủ (ánh xạ 1-1 tới Phụ lục A)

#### 1. `00_colab_data_survey.ipynb` (Colab CPU)
```python
REPO_URL = "https://github.com/NguyenMinhTri24072005/MV_CAAFNet.git"
BRANCH = "main"
DRIVE_ROOT = "/content/drive/MyDrive/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/MV_CAAFNet"

RAW_LIDC_DIR = f"{DRIVE_ROOT}/data/raw/Extracted/LIDC-IDRI"             # --lidc-dir
RAW_LUNA16_DIR = f"{DRIVE_ROOT}/data/raw/Extracted/LUNA16"              # --luna16-dir
INDEX_OUT_DIR = f"{DRIVE_ROOT}/data/index"                              # --out-dir
WORKERS = 4                                                             # --workers
RUN_BUILD_INDEX = True                                                  # False nếu data/index đã có sẵn trên Drive
DATA_CFG = "configs/data.yaml"
SAMPLE_HU_SCANS = 50                                                    # số scan lấy mẫu vẽ histogram HU (B9)
SAMPLE_OVERLAY_SCANS = 5                                                # số scan LUNA16 vẽ chồng mask kiểm tra bằng mắt
```

#### 2. `01_colab_preprocess.ipynb` (Colab CPU)
```python
REPO_URL = "https://github.com/NguyenMinhTri24072005/MV_CAAFNet.git"
BRANCH = "main"
DRIVE_ROOT = "/content/drive/MyDrive/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/MV_CAAFNet"

DATASET = "luna16"                                                      # "luna16" | "lidc"
DATA_CFG = "configs/data.yaml"                                          # --config
RAW_LIDC_DIR = f"{DRIVE_ROOT}/data/raw/Extracted/LIDC-IDRI"             # --lidc-dir / --raw-dir
RAW_LUNA16_DIR = f"{DRIVE_ROOT}/data/raw/Extracted/LUNA16"              # --raw-dir (khi luna16)
INDEX_DIR = f"{DRIVE_ROOT}/data/index"                                  # --index-dir
INTERIM_DIR = f"{DRIVE_ROOT}/data/interim/{DATASET}"                    # --out-dir (có _DONE để resume nếu ngắt phiên)
SPLITS_OUT = f"{DRIVE_ROOT}/data/splits/{DATASET}.json"                 # --out (make_splits)
LOCAL_PACK_TMP = f"/content/processed_tmp/{DATASET}"                    # --out-dir (pack_h5 ghi SSD cục bộ trước)
DRIVE_PROCESSED_OUT = f"{DRIVE_ROOT}/data/processed/{DATASET}"          # --copy-to-drive-dir (đổi thành processed_s1_slice khi làm S1)

SPLIT_MODE = None                                                       # --mode (None = theo data.yaml | "patient" | "slice")
WORKERS = 4                                                             # --workers (2-4 tối ưu Drive FUSE)
LIMIT_SCANS = None                                                      # --limit (None = toàn bộ; ví dụ 5 để chạy thử nhanh)
RUN_PREPROCESS = True
RUN_SPLIT = True
RUN_PACK = True
```

#### 2b. `02_colab_preprocess_detect.ipynb` *(Phase 15.1 — Colab Pro CPU High-RAM 8 vCPU; đủ 100% 8 CLI arg của `src.detect.preprocess_3d`)*
```python
# ==== THAM SỐ (cell duy nhất cần sửa) — đủ 8 CLI arg của src.detect.preprocess_3d ====
REPO_URL = "https://github.com/NguyenMinhTri24072005/MV_CAAFNet.git"
BRANCH = "main"
DRIVE_ROOT = "/content/drive/MyDrive/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/MV_CAAFNet"

DATASET = "luna16"                                                      # --dataset ("luna16" | "lidc" | "nsclc")
DATASETS_QUEUE = None                                                   # None = chỉ chạy DATASET; hoặc ["luna16", "lidc", "nsclc"]
CONFIG = "configs/detect/preprocess_3d.yaml"                            # --config
RAW_LUNA16_DIR = f"{DRIVE_ROOT}/data/raw/Extracted/LUNA16"              # --raw-dir khi luna16
RAW_LIDC_DIR = f"{DRIVE_ROOT}/data/raw/Extracted/LIDC-IDRI"             # --raw-dir khi lidc
RAW_NSCLC_DIR = f"{DRIVE_ROOT}/data/NSCLC-Radiogenomics"                # --raw-dir khi nsclc
RAW_ARCHIVE_ZIP = None                                                  # tùy chọn: path .zip trên Drive (hoặc dict {ds: path}) để giải nén cục bộ về /content/raw_tmp/
OUT_ROOT = f"{DRIVE_ROOT}/data/detect_3d"                               # --out-dir = f"{OUT_ROOT}/{ds}" (mỗi bộ độc lập, ghi atomic + meta/*.json để resume)
SPLITS_ROOT = f"{DRIVE_ROOT}/data/splits"                               # --splits = f"{SPLITS_ROOT}/detect_{ds}.json"
QC_DIR = f"{DRIVE_ROOT}/reports/detect/qc"                              # --qc-dir
WORKERS = 4                                                             # --workers (4 tối ưu Drive FUSE trên Colab 8 vCPU; 6–8 khi đọc cục bộ /content)
LIMIT = None                                                            # --limit (None = toàn bộ; ví dụ 3 để kiểm nhanh)
RUN_TESTS = True                                                        # chạy pytest tests/test_detect_coords_preprocess.py trước khi xử lý
VERIFY_MANIFEST = True                                                  # chạy verify_manifest kiểm SHA-256 mọi .npz sau khi xử lý xong
```

- Cell setup tự chép các tệp metadata nhẹ (~3 MB) từ `DRIVE_ROOT/data/{index,splits,NSCLC-Radiogenomics/nsclc_selected.csv}` vào `/content/MV_CAAFNet/data/` để `src.detect.preprocess_3d` đọc nhanh và nhất quán. Mỗi scan ghi atomic `<scan_id>.npz` (`int16` HU nguyên bản) + `meta/<scan_id>.json` trực tiếp lên `OUT_ROOT/<ds>/` nên ngắt phiên giữa chừng chỉ cần chạy lại sẽ tự động resume. Cuối notebook in 4 kiểm tra bắt buộc §15.1, hiển thị ảnh QC 3 mặt cắt, và có cell độc lập `_AUTO_DISCONNECT = False` (`flush_and_unmount` + `runtime.unassign`). Đăng ký trong `NOTEBOOKS`, `EXPOSURE` của `tests/test_notebooks_contract.py`.

#### 3. `10_colab_train.ipynb` (Colab GPU — đủ 100% 20 CLI arg của `src.train` + `pytest`)
```python
REPO_URL = "https://github.com/NguyenMinhTri24072005/MV_CAAFNet.git"
BRANCH = "main"
DRIVE_ROOT = "/content/drive/MyDrive/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/MV_CAAFNet"
DRIVE_DATA_SUBDIR = "data/processed"   # đổi thành "data/processed_s1_slice" cho S1
LOCAL_DATA_DIR = "/content/processed"  # --data-dir
OUT_DIR = f"{DRIVE_ROOT}/experiments"  # --out-dir
VERIFY_H5_SHA256 = True

# Kiểm thử (Phase 3, 4, 6)
RUN_PYTEST = False
PYTEST_ARGS = "-q"
SMOKE = False
SMOKE_ALL_CONFIGS = False
OVERFIT_STEPS = None                   # --overfit-steps (ví dụ 150 ở P6.4b)
MAX_BATCHES = None                     # --max-batches

# Tham số run chính (src.train)
CONFIG = "caaf_hausdorff"              # --config configs/{CONFIG}.yaml
DATASET = "luna16"                     # --dataset ("luna16" | "lidc")
SEED = 42                              # --seed
RESUME = False                         # --resume
RUN_NAME = None                        # --run-name
RUN_QUEUE = None                       # list dict [{"config": ..., "dataset": ..., "seed": ...}] để chạy nối tiếp

# 10 cờ tắt còn lại (§6.1.1; None = giữ theo config)
MODEL = None                           # --model
AAF_MODE = None                        # --aaf-mode
LOSS = None                            # --loss
LAMBDA = None                          # --lambda
EPOCHS = None                          # --epochs
BATCH_SIZE = None                      # --batch-size
LR = None                              # --lr
WEIGHT_DECAY = None                    # --weight-decay
AMP = None                             # --amp / --no-amp
AUGMENT = None                         # --augment / --no-augment
EXTRA_SET = []                         # lặp --set
```

#### 4. `11_colab_evaluate.ipynb` (Colab GPU — đủ 100% 8 CLI arg của `src.evaluate` + 6 CLI arg của `src.evaluate_external`)
```python
REPO_URL = "https://github.com/NguyenMinhTri24072005/MV_CAAFNet.git"
BRANCH = "main"
DRIVE_ROOT = "/content/drive/MyDrive/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/MV_CAAFNet"
DRIVE_DATA_SUBDIR = "data/processed"
LOCAL_DATA_DIR = "/content/processed"  # --data-dir
EXP_ROOT = f"{DRIVE_ROOT}/experiments"
VERIFY_H5_SHA256 = True

RUN_DIRS = [                           # danh sách đường dẫn tương đối theo EXP_ROOT, hoặc "ALL"
    "luna16/baseline_resunetpp_s42",
    "luna16/caaf_hausdorff_s42",
]
CKPTS = ["last"]                       # --ckpt (ví dụ ["last", "best"] cho S2)
SPLIT = "test"                         # --split ("test" | "val")
DATASET_OVERRIDE = None                # --dataset (None = đọc từ config_resolved.yaml)
BATCH_SIZE = None                      # --batch-size
THRESHOLD = None                       # --threshold
SAVE_PREDS = True                      # --save-preds / --no-save-preds

# Phase 10 — kiểm định ngoại viện (src.evaluate_external; LOCAL_DATA_DIR, BATCH_SIZE, SAVE_PREDS dùng chung với khối trên)
RUN_EXTERNAL = False                   # True = chạy thêm src.evaluate_external sau src.evaluate
EXT_DATASET = "nsclc"                  # --ext-dataset (đọc <LOCAL_DATA_DIR>/nsclc/test.h5)
EXT_RUN_DIRS = "MAIN16"                # --run-dir: "MAIN16" (16 run *_s42 của Table 5–7) | "MAIN16+EXTRA" (thêm imp-karimi-aug-cos, 2 run S3, seed 7/123) | list
EXT_CKPTS = ["last"]                   # --ckpt (phân tích chính "last"; "best" chỉ là phân tích phụ)
# Không có THRESHOLD: evaluate_external luôn dùng eval.threshold của run (SPECS §10.0.1, OPEN_ISSUES X6)
```

Cell `## 2b` của notebook: `"MAIN16"` → 8 run `luna16/*_s42` + 8 run `lidc/*_s42` (`baseline_resunetpp`, `pa_resunet`, `ca_resunet`, `pcam_dice`, `caaf_dice`, `caaf_sobel`, `caaf_laplacian`, `caaf_hausdorff`); `"MAIN16+EXTRA"` thêm `luna16/caaf_hausdorff_s42__{imp-karimi-aug-cos,s3-lam-0.2,s3-karimi-sq}` và `luna16/caaf_hausdorff_s{7,123}`; mọi run `__s1-slice` bị từ chối. Dữ liệu được chép từ `DRIVE_ROOT/data/processed/nsclc` và kiểm SHA-256 như các tập nội bộ; `RUN_DIRS = []` để chỉ chạy phần ngoại viện. Phân tích theo bệnh nhân (`src.external_report`) chạy Local, không thuộc notebook.

#### 4b. `13_colab_export_bundle.ipynb` *(Phase 11 — Colab CPU là đủ, đủ 100% 8 CLI arg của `src.export_bundle`)*
```python
REPO_URL = "https://github.com/NguyenMinhTri24072005/MV_CAAFNet.git"
BRANCH = "main"
DRIVE_ROOT = "/content/drive/MyDrive/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/MV_CAAFNet"
DRIVE_DATA_SUBDIR = "data/processed"
LOCAL_DATA_DIR = "/content/processed"  # nơi chép .h5 parity (kiểm SHA-256 theo manifest.json)
EXP_ROOT = f"{DRIVE_ROOT}/experiments"
VERIFY_H5_SHA256 = True
RUN_TESTS = True                       # chạy tests/test_export_bundle.py (cần torch) trước khi xuất

RUN_DIR = "lidc/caaf_hausdorff_s42"    # --run-dir (tương đối theo EXP_ROOT)
CKPT = "last"                          # --ckpt
VERSION = "1.0.0"                      # --version
BUNDLE_ID = None                       # --bundle-id (None = caafseg-<dataset>-<config_stem>)
OUT_DIR = f"{DRIVE_ROOT}/models"       # --out-dir
OPSET = 17                             # --opset
PARITY_DATA = "/content/processed/nsclc/test.h5"  # --parity-data
PARITY_N = 256                         # --parity-n
```

`RUN_DIR` có thể là list (danh sách rút gọn sau `CP-10`, §11.2; khi đó `BUNDLE_ID = None`). Notebook chép `nsclc/test.h5` từ `DRIVE_ROOT/data/processed` (kiểm SHA-256), chạy `tests/test_export_bundle.py` (torch), gọi `python -m src.export_bundle` cho từng run, rồi kiểm lại bundle bằng `caafseg.bundle.load_bundle` và in dòng `registry.yaml` (`stage: candidate`). Cell setup cài thêm `onnx`, `onnxruntime` (không đưa vào `requirements-colab.txt` để giữ danh sách gói Phase 0).

#### 4c. `20_user_inference.ipynb` *(Phase 11 — Local (kernel môi trường `app/backend`) hoặc Colab CPU, không cần GPU/torch; đủ 100% 9 CLI arg của `caafseg.eval.click_eval`)*
```python
REPO_URL = "https://github.com/NguyenMinhTri24072005/MV_CAAFNet.git"
BRANCH = "main"
DRIVE_ROOT = "/content/drive/MyDrive/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/MV_CAAFNet"
MODE = "library"                       # "library" (gọi caafseg trực tiếp) | "client" (gọi REST API đã deploy)
API_URL = None                         # ví dụ "https://caafseg.example.org" khi MODE = "client"
MODEL_STORE = "models"                 # --model-store
MODEL = None                           # --model ("id@version"; None = bundle production trong registry)
CT_PATH = "data/NSCLC-Radiogenomics/CT/<PatientID>__<SeriesUID>"  # thư mục DICOM, .zip, .nii.gz hoặc .mhd
CLICK_ZYX = None                       # tọa độ click (z, y, x); None = chọn trên ảnh trong notebook
RUN_BATCH_EVAL = False                 # True = chạy click_eval trên 66 BN NSCLC
RAW_DIR = "data/NSCLC-Radiogenomics"   # --raw-dir
SELECTED = f"{RAW_DIR}/nsclc_selected.csv"  # --selected
JITTER_PX = [0, 3, 6]                  # --jitter-px
REPEATS = 3                            # --repeats
SEED = 2024                            # --seed
N_BOOT = 10000                         # --n-boot
OUT_DIR = "reports/external"           # --out-dir
VIEW_SLICES = 6                        # số lát xem trước khi CLICK_ZYX = None
```

Đường dẫn tương đối tính theo gốc repo. Cell setup: trên Colab clone repo (GH_TOKEN qua Colab Secrets) và `pip install` thư viện của `caafseg` (không torch); ở Local dùng repo chứa notebook (`cd app/backend && uv run --with jupyter jupyter lab ../../notebooks/20_user_inference.ipynb`). Phần hàng loạt gọi `python -m caafseg.eval.click_eval` với `PYTHONPATH = app/backend + gốc repo`; `MODE = "client"` dùng hợp đồng REST §12.2 (tải ảnh, `POST .../segmentations`, tải mặt nạ NIfTI) — chạy được khi Phase 12 xong.

#### 5. `12_colab_stats_figures.ipynb` (Colab GPU — đủ 100% CLI của `report`, `stats_test`, `visualize`)
```python
REPO_URL = "https://github.com/NguyenMinhTri24072005/MV_CAAFNet.git"
BRANCH = "main"
DRIVE_ROOT = "/content/drive/MyDrive/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/MV_CAAFNet"
DRIVE_DATA_SUBDIR = "data/processed"
LOCAL_DATA_DIR = "/content/processed"  # --data-dir
DRIVE_DATA_SUBDIR_S1 = "data/processed_s1_slice"   # .h5 riêng của run S1 (chia theo lát cắt, tập test khác)
LOCAL_DATA_DIR_S1 = "/content/processed_s1_slice"  # --data-dir cho run có hậu tố S1_RUN_SUFFIX
S1_RUN_SUFFIX = "__s1-slice"           # run có hậu tố này được chấm trên processed_s1_slice
EXP_ROOT = f"{DRIVE_ROOT}/experiments" # --exp-root
OUT_REPORTS_DIR = f"{DRIVE_ROOT}/reports" # --out-dir (tự mirror về D:\GG_1)

REPORT_CKPT = "last"                   # --ckpt
REPORT_SEED = 42                       # --seed
INCLUDE_SENSITIVITY = True             # --include-sensitivity (sinh sensitivity.md cho các run hậu tố __* của Phase 8C)

STATS_PAIRS = [                        # list (run_a_rel, run_b_rel) -> --a, --b (cùng tập dữ liệu và cùng tập test)
    ("luna16/caaf_dice_s42", "luna16/pcam_dice_s42"),
    ("lidc/caaf_dice_s42", "lidc/pcam_dice_s42"),
    ("lidc/caaf_sobel_s42", "lidc/caaf_dice_s42"),
    ("lidc/caaf_hausdorff_s42", "lidc/caaf_dice_s42"),
    ("luna16/caaf_hausdorff_s42__imp-karimi-aug-cos", "luna16/caaf_hausdorff_s42"),
    ("luna16/caaf_hausdorff_s42__imp-karimi-aug-cos", "luna16/baseline_resunetpp_s42"),
]
STATS_METRIC = "dice"                  # --metric
STATS_OUT_DIR = f"{OUT_REPORTS_DIR}/stats"  # --out (stats_test: <STATS_OUT_DIR>/<a>__vs__<b>_<metric>.json)

VIZ_KINDS = ["loss", "dotplot", "diffmap", "gradcam", "weights"] # --kind
VIZ_RUN_DIRS = [                       # --run-dirs
    # trộn được LUNA16 + LIDC (+ run S1): notebook tự tách nhóm theo (tập dữ liệu, thư mục .h5) — mục 3
    "luna16/caaf_sobel_s42",
    "luna16/caaf_laplacian_s42",
    "luna16/caaf_hausdorff_s42",
    "luna16/caaf_hausdorff_s42__imp-karimi-aug-cos",
    "lidc/caaf_sobel_s42",
    "lidc/caaf_laplacian_s42",
    "lidc/caaf_hausdorff_s42",
]
VIZ_LOSS_RUN_DIRS = [                  # --run-dirs riêng cho kind "loss" (Figure 2: mỗi loss một hình, LUNA16 + LIDC chung trục); [] = dùng VIZ_RUN_DIRS
    "luna16/caaf_sobel_s42", "lidc/caaf_sobel_s42",
    "luna16/caaf_laplacian_s42", "lidc/caaf_laplacian_s42",
    "luna16/caaf_hausdorff_s42", "lidc/caaf_hausdorff_s42",
]
VIZ_CKPT = "last"                      # --ckpt
VIZ_SPLIT = "test"                     # --split
VIZ_DATASET_OVERRIDE = None            # --dataset (chỉ đặt khi mọi run cùng một tập; None = đọc config_resolved.yaml)
PATCH_IDS = {}                         # --patch-ids: {} = gợi ý C1–C5 riêng từng nhóm; {"luna16": [...], "lidc": [...], "luna16_s1": [...]}; list = áp cho mọi nhóm
GRADCAM_LAYERS = ["aaf1", "aaf2", "aaf3"] # --layer
```

#### 6. `14_colab_train_detect.ipynb` *(Phase 15 + hàng đợi Phase 19 — Colab GPU `L4` Standard RAM; đủ 100% 15 CLI arg của `src.detect.train_det`, 11 của `src.detect.eval_det`, 9 của `src.detect.export_det_bundle`)*
```python
# ==== THAM SỐ (cell duy nhất cần sửa) — đủ 15 CLI arg của src.detect.train_det, 11 của eval_det, 9 của export_det_bundle ====
REPO_URL = "https://github.com/NguyenMinhTri24072005/MV_CAAFNet.git"
BRANCH = "main"
DRIVE_ROOT = "/content/drive/MyDrive/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/MV_CAAFNet"
DRIVE_DATA_SUBDIR = "data/detect_3d"    # .npz 3D + targets.csv + ignored.csv + manifest.json (preprocess_3d ở Local)
LOCAL_DATA_ROOT = "/content/detect_3d"  # chép về đĩa máy ảo (đọc .npz nhanh hơn Drive FUSE)
VERIFY_SHA256 = True
RUN_TESTS = True                        # pytest tests/test_detect_*.py (kể cả bài cần torch) trước khi train
MODE = "train"                          # "smoke" | "overfit" | "train" | "eval_only"
DET_RUN_QUEUE = None                    # None = 1 cấu hình (CONFIG / DATASET bên dưới); list job → hàng đợi khi MODE = "train"
# Hàng đợi Phase 19 (SPECS §19.1): bỏ comment ĐÚNG 1 khối. Job kế thừa biến bên dưới nếu không ghi đè (khóa: config,
# dataset, version, epochs, run_name, extra_set, eval_datasets, export, bundle_id, eval_ckpt, export_ckpt, batch_size,
# grad_accum, lr, amp, seed); mỗi job tự fresh / resume / skip_done → eval_det [dataset, "nsclc"] → export_det_bundle,
# bỏ qua bước đã có kết quả mới hơn best.pt (ngắt phiên chỉ cần Run all lại).
# DET_RUN_QUEUE = [                                                                  # LUNA16: D1 → D2 → D3
#     {"config": "configs/detect/scpm_se_coord_refocal.yaml", "dataset": "luna16", "version": "2.0.0"},
#     {"config": "configs/detect/scpm_full_sioupp.yaml", "dataset": "luna16", "version": "2.0.0"},
#     {"config": "configs/detect/scpm_full_aug3d_cos.yaml", "dataset": "luna16", "version": "2.0.0"},
# ]
# DET_RUN_QUEUE = [                                                                  # LIDC-IDRI: D2, D3 (Z2)
#     {"config": "configs/detect/scpm_full_sioupp.yaml", "dataset": "lidc", "version": "2.0.0"},
#     {"config": "configs/detect/scpm_full_aug3d_cos.yaml", "dataset": "lidc", "version": "2.0.0"},
# ]
# DET_RUN_QUEUE = [                                                                  # LUNA16: D4 (Phase 19B, SPECS §19B)
#     {"config": "configs/detect/scpm_official.yaml", "dataset": "luna16", "version": "2.0.0"},
# ]

DATASET = "luna16"                      # tập huấn luyện Detector: "luna16" | "lidc" (lidc ≠ config → --set dataset=lidc)
CONFIG = "configs/detect/scpm_baseline.yaml"                # --config
DATA_DIR = f"{LOCAL_DATA_ROOT}/{DATASET}"                   # --data-dir
SPLITS = f"{DRIVE_ROOT}/data/splits/detect_{DATASET}.json"  # --splits
OUT_DIR = f"{DRIVE_ROOT}/experiments/detect"             # --out-dir
EXTRA_SET = []                          # --set (list "khóa=giá_trị")
RESUME = False                          # --resume
RUN_NAME = None                         # --run-name (None = tên tất định)
EPOCHS = None                           # --epochs (None = theo config; MODE="smoke" mặc định 2)
BATCH_SIZE = None                       # --batch-size
GRAD_ACCUM = None                       # --grad-accum
LR = None                               # --lr
AMP = None                              # --amp / --no-amp (None = theo config)
SEED = None                             # --seed
MAX_BATCHES = None                      # --max-batches (MODE="smoke" mặc định 2)
OVERFIT_STEPS = None                    # --overfit-steps (MODE="overfit" mặc định 300)

EVAL_RUN_DIR = None                     # --run-dir của eval_det (None = run vừa train; tương đối theo OUT_DIR được)
EVAL_DATA_DIR = None                    # --data-dir (None = LOCAL_DATA_ROOT/<dataset>)
EVAL_SPLITS = None                      # --splits (None = DRIVE_ROOT/data/splits/detect_<dataset>.json)
EVAL_DATASETS = [DATASET, "nsclc"]      # --dataset (luna16 / lidc: val + test; nsclc: test ngoại viện)
EVAL_CKPT = "best"                      # --ckpt
EVAL_STRIDE = None                      # --stride (None = eval.sw_stride của config)
SCORE_THRESH = None                     # --score-thresh
NMS_SIOU = None                         # --nms-siou
N_BOOT = 1000                           # --n-boot
BOOT_SEED = 2024                        # --seed của eval_det
EVAL_OUT_DIR = None                     # --out-dir (None = thư mục run)

EXPORT = True                           # xuất Detector bundle ONNX sau khi đánh giá
EXPORT_RUN_DIR = None                   # --run-dir của export_det_bundle (None = như EVAL_RUN_DIR)
EXPORT_CKPT = "best"                    # --ckpt
VERSION = "1.0.0"                       # --version
BUNDLE_ID = None                        # --bundle-id (None = caafdet-<dataset>-<config_stem>)
MODEL_OUT_DIR = f"{DRIVE_ROOT}/models"  # --out-dir
OPSET = 17                              # --opset
PARITY_DATA = None                      # --parity-data (None = DATA_DIR)
PARITY_N = 16                           # --parity-n
SW_STRIDE_CPU = 64                      # --sw-stride-cpu
```

- Gọi `pytest` (`tests/test_detect_*.py`, gồm các bài test cần `torch`), `src.detect.train_det`, `src.detect.eval_det`, và `src.detect.export_det_bundle`; cell 1 lộ đủ 100% tham số CLI tương ứng của Phụ lục A; cell cuối có `_AUTO_DISCONNECT = False` (`flush_and_unmount` + `runtime.unassign`). Dữ liệu `data/detect_3d/{luna16,lidc,nsclc}` (`int16` HU nguyên bản, 3 thư mục độc lập) và `data/splits/detect_<ds>.json` do `02_colab_preprocess_detect.ipynb` (hoặc Local CLI) sinh sẵn trên Drive; notebook chỉ chép đúng `DATASET` + `EVAL_DATASETS` (và khi có `DET_RUN_QUEUE`: thêm tập huấn luyện + `eval_datasets` của mọi job, `needed |= ...`) về `/content/detect_3d`. Đăng ký trong `NOTEBOOKS`, `SCRIPTS`, `EXPOSURE` của `tests/test_notebooks_contract.py`.
- **Hàng đợi `DET_RUN_QUEUE` (Phase 19, §19.1)** — `None` giữ nguyên 100% luồng 1 cấu hình (`smoke` / `overfit` / `train` / `eval_only`). Là danh sách job và `MODE = "train"` → cell 3–5 nhường cho cell 6 (`src.detect.det_queue`, không torch ở cấp module): mỗi job gộp với biến cell 1 (`job_settings`), dựng tham số `train_det` không `--resume`, suy ra thư mục run tất định bằng `train_det.resolve_config`, rồi chọn trạng thái theo `last.pt` (`epoch` đã lưu + 1, dự phòng dòng cuối hợp lệ của `train_log.csv`): **`fresh`** (chưa có `last.pt` → chạy không `--resume`, tránh `SystemExit`), **`resume`** (`saved_epoch < train.epochs` → thêm `--resume`), **`skip_done`** (đủ epoch → in `[skip train] đã đủ <ep>/<ep> epoch`). Sau đó `eval_det` trên `job.eval_datasets` (mặc định `[dataset, "nsclc"]`; bỏ qua tập đã có `results.json` của mọi split mới hơn checkpoint — `eval_det` không có cờ chọn split nên bỏ qua theo tập) và `export_det_bundle` nếu `job.export` (phiên bản `job.version`, mẫu `D1..D3` dùng `"2.0.0"`; bỏ qua nếu bundle đã có `SHA256SUMS` mới hơn checkpoint). Cell 7 in bảng so sánh mọi run trong `OUT_DIR` (`D0..D3` × `luna16`/`lidc`: tham số, `val CPM`, `test CPM [KTC 95%]`, `NSCLC CPM`, `R@1`, `R@5`, `Center Error`, bundle ONNX). Config `D1..D3`: `configs/detect/scpm_se_coord_refocal.yaml`, `scpm_full_sioupp.yaml`, `scpm_full_aug3d_cos.yaml` (kế thừa nối tiếp, `D0` niêm phong); `D4`, `D5` (Phase 19B): `scpm_official.yaml`, `cpm_official.yaml`.

#### 7. `15_colab_e2e_eval.ipynb` *(Phase 17 — Colab GPU `T4` / `L4` Standard RAM, `onnxruntime-gpu`, không torch; đủ 100% 12 CLI arg của `caafseg.eval.e2e_eval`)*
```python
# ==== THAM SỐ (cell duy nhất cần sửa) — đủ 12 CLI arg của caafseg.eval.e2e_eval (SPECS §17.1, Phụ lục B 7) ====
REPO_URL = "https://github.com/NguyenMinhTri24072005/MV_CAAFNet.git"
BRANCH = "main"
DRIVE_ROOT = "/content/drive/MyDrive/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/MV_CAAFNet"
ORT_PROVIDER = "cuda"                   # "cuda" (onnxruntime-gpu, T4 / L4) | "cpu"; thiếu CUDA → tự rơi về CPU
DET_MAX_BATCH = 8                       # số cửa sổ 96³ mỗi lô Detector (GPU: 8; CPU: 1)
E2E_EVAL_RESUME = True                  # cache từng ca ở OUT_DIR/.cache/<tag>/ → ngắt phiên chạy lại không chạy lại ca cũ
RUN_TESTS = True                        # pytest app/backend (test_e2e_eval, test_detect_runtime, test_no_torch) trước khi chạy
VERIFY_SHA256 = True                    # kiểm SHA256SUMS của 2 bundle với registry trước khi chạy
COPY_WORKERS = 8                        # số luồng chép Drive → /content

DRIVE_LUNA16_DIR = f"{DRIVE_ROOT}/data/raw/Extracted/LUNA16"   # subset*/<uid>.mhd|.raw + annotations*.csv
DRIVE_NSCLC_DIR = f"{DRIVE_ROOT}/data/NSCLC-Radiogenomics"     # CT/, SEG/, nsclc_selected.csv
DRIVE_MODEL_STORE = f"{DRIVE_ROOT}/models"                      # bundle caafdet-* / caafseg-* (registry đọc từ app/models của repo)
LOCAL_ROOT = "/content/e2e"                                     # đĩa máy ảo (đọc CT nhanh hơn Drive FUSE)

LUNA16_DIR = f"{LOCAL_ROOT}/LUNA16"                             # --luna16-dir (None = bỏ LUNA16; chỉ chép 184 scan test)
NSCLC_DIR = f"{LOCAL_ROOT}/NSCLC-Radiogenomics"                 # --nsclc-dir (None = bỏ NSCLC; chép 66 BN)
SPLITS = f"{DRIVE_ROOT}/data/splits/detect_luna16.json"         # --splits
SELECTED = None                                                 # --selected (None = NSCLC_DIR/nsclc_selected.csv)
MODEL_STORE = f"{LOCAL_ROOT}/models"                            # --model-store
DETECT_MODEL = None                                             # --detect-model ("id@version"; None = production trong registry_detect.yaml)
SEG_MODEL = None                                                # --seg-model ("id@version"; None = production trong registry.yaml)
TOP_K = [3, 5]                                                  # --top-k (Assisted Top-K)
MIN_SCORE = None                                                # --min-score (None = default_score_thresh của bundle Detector)
N_BOOT = 10000                                                  # --n-boot
SEED = 2024                                                     # --seed
OUT_DIR = f"{DRIVE_ROOT}/reports/detect"                        # --out-dir → e2e_<tag>.{md,json} + CSV
E2E_TAG = None                                                  # E2E_EVAL_TAG (None = baseline_v<ver> khi Detector là production)```

- Biến môi trường do cell setup đặt cho tiến trình con: `ORT_PROVIDER` (`cuda` → `["CUDAExecutionProvider", "CPUExecutionProvider"]` nếu có, ngược lại rơi về CPU kèm cảnh báo; mặc định của ứng dụng / Docker vẫn là `cpu`), `DET_MAX_BATCH`, `E2E_EVAL_RESUME=1` (cache JSON atomic từng ca ở `OUT_DIR/.cache/<tag>/`, khóa theo digest 2 bundle + tham số chấm), `E2E_EVAL_TAG` (từ `E2E_TAG`). Cài `onnxruntime-gpu` + thư viện của `caafseg` (gỡ `onnxruntime` CPU nếu có), **không** cài torch; chạy `python -m caafseg.eval.e2e_eval` trong `app/backend` với `PYTHONPATH = app/backend + gốc repo`.
- Bundle: đọc registry trong `app/models/` của repo (không sửa), chép thư mục `uri` từ `DRIVE_MODEL_STORE` sang `MODEL_STORE` rồi so `bundle_digest` với `sha256` của registry — khác thì dừng và in tên bundle lệch. Dữ liệu: LUNA16 chỉ chép `.mhd` + tệp dữ liệu (`ElementDataFile`) của 184 scan `test` theo `mhd_rel_path` trong `data/index/luna16_scans.csv` (+ `annotations.csv`, `annotations_excluded.csv`, `luna16_scans.csv`); NSCLC chép `CT/<PatientID>__<ref_ct_uid>/` + `SEG/<PatientID>__<seg_uid>/` của các BN trong `nsclc_selected.csv`. Chép 8 luồng, ghi `.part` rồi đổi tên, bỏ qua tệp đã có cùng kích thước (resume). Đăng ký trong `NOTEBOOKS`, `SCRIPTS`, `EXPOSURE` của `tests/test_notebooks_contract.py`.

#### 8. `16_colab_train_rgsn.ipynb` *(Phase 20 — Colab GPU `L4` Standard RAM; đủ 100% 14 CLI arg của `src.rgsn.train_25d`, 8 của `src.rgsn.eval_25d`, 11 của `src.rgsn.export_bundle_v2`)*
```python
# ==== THAM SỐ (cell duy nhất cần sửa) — đủ 14 CLI arg của src.rgsn.train_25d, 8 của eval_25d, 11 của export_bundle_v2 ====
REPO_URL = "https://github.com/NguyenMinhTri24072005/MV_CAAFNet.git"
BRANCH = "main"
DRIVE_ROOT = "/content/drive/MyDrive/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/MV_CAAFNet"
DRIVE_DATA_SUBDIR = "data/processed_25d"        # <dataset>/{train,val,test}.h5 + manifest.json do pack_25d ghi ở Local
RUN_TESTS = True                                # pytest tests/test_rgsn_*.py trước khi huấn luyện
MODE = "train"                                  # "smoke" | "overfit" | "train" | "eval_only"
RGSN_RUN_QUEUE = None                           # None = 1 job theo CONFIG / DATASET / SEED bên dưới; list = chạy lần lượt
# Bỏ comment ĐÚNG 1 khối (chia khối cho từng tài khoản). Mỗi job tự chọn chạy mới / chạy tiếp / bỏ qua theo last.pt, rồi chấm
# và xuất bundle; ngắt phiên chỉ cần Run all lại. Khóa cho phép: config, dataset, seed, version, epochs, batch_size, lr, amp,
# extra_set, run_name, eval_splits, eval_modes, export, bundle_id.
# RGSN_RUN_QUEUE = [                                                               # LUNA16: A1 → A2 → A3
#     {"config": "configs/rgsn/a1_fast_25d.yaml"},
#     {"config": "configs/rgsn/a2_scale_norm.yaml"},
#     {"config": "configs/rgsn/a3_gauss_prior.yaml"},
# ]
# RGSN_RUN_QUEUE = [                                                               # LUNA16: A3-SE → A4 → A5
#     {"config": "configs/rgsn/a3_se_only.yaml"},
#     {"config": "configs/rgsn/a4_spatial_gate.yaml"},
#     {"config": "configs/rgsn/a5_soft_rater.yaml"},
# ]
# RGSN_RUN_QUEUE = [                                                               # seed 7, 123 + LIDC: thay config bằng cấu hình thắng trên val
#     {"config": "configs/rgsn/a3_gauss_prior.yaml", "seed": 7},
#     {"config": "configs/rgsn/a3_gauss_prior.yaml", "seed": 123},
#     {"config": "configs/rgsn/a3_gauss_prior.yaml", "dataset": "lidc"},
# ]

CONFIG = "configs/rgsn/a1_fast_25d.yaml"        # --config
DATASET = "luna16"                              # --dataset: "luna16" | "lidc"
DATA_DIR = "/content/processed_25d"             # --data-dir (đĩa máy ảo)
OUT_DIR = f"{DRIVE_ROOT}/experiments/rgsn"      # --out-dir của train_25d
EXTRA_SET = []                                  # --set, ví dụ ["model.mid_attn=spatial_gate"]
RESUME = True                                   # --resume khi last.pt chưa đủ epoch (False = báo lỗi nếu run đã tồn tại)
RUN_NAME = None                                 # --run-name (None = tên tất định)
EPOCHS = None                                   # --epochs (None = 100 theo config; MODE="smoke" dùng 2)
BATCH_SIZE = None                               # --batch-size (None = 16)
LR = None                                       # --lr (None = 1e-4)
AMP = None                                      # --amp / --no-amp (None = theo config)
SEED = 42                                       # --seed
MAX_BATCHES = None                              # --max-batches (MODE="smoke" dùng 2)
OVERFIT_STEPS = None                            # --overfit-steps (MODE="overfit" dùng 150)

EVAL_RUN_DIR = None                             # --run-dir của eval_25d (None = run vừa huấn luyện)
EVAL_DATASET = None                             # --dataset (None = theo config của run)
EVAL_CKPT = "best"                              # --ckpt
EVAL_SPLITS = ["val", "test"]                   # --split; chọn cấu hình chỉ theo val
EVAL_MODES = None                               # --modes (None = mọi chế độ hỗ trợ: "guided" có r̂, "click" click tay)
EVAL_BATCH_SIZE = None                          # --batch-size của eval_25d
SAVE_PREDS = False                              # --save-preds / --no-save-preds

EXPORT = True                                   # xuất bundle ONNX interface_version 2 sau khi chấm
EXPORT_RUN_DIR = None                           # --run-dir của export_bundle_v2 (None = như EVAL_RUN_DIR)
EXPORT_CKPT = "best"                            # --ckpt
VERSION = "2.0.0"                               # --version
BUNDLE_ID = None                                # --bundle-id (None = caafseg-<dataset>-<config>[-s<seed>])
MODEL_OUT_DIR = f"{DRIVE_ROOT}/models"          # --out-dir của export_bundle_v2
OPSET = 17                                      # --opset
PARITY_DATA = None                              # --parity-data (None = val.h5 của dataset huấn luyện)
PARITY_N = 256                                  # --parity-n
TRACKED_PROPAGATION = True                      # --tracked-propagation / --no-tracked-propagation (§20.5)
CENTROID_JUMP_FACTOR = 0.5                      # --centroid-jump-factor: δ đã khóa trên luna16 val ở bước A0+stop
ADAPTIVE_EXTENT = True                          # --adaptive-extent / --no-adaptive-extent
```

- **Hàng đợi `RGSN_RUN_QUEUE`** (`src.rgsn.rgsn_queue`, không torch ở cấp module): mỗi job gộp với biến cell 1; `last.pt` chưa có → chạy mới, chưa đủ epoch → thêm `--resume`, đủ epoch → bỏ qua. Chấm và xuất bundle bị bỏ qua khi kết quả đã có và mới hơn checkpoint, nên ngắt phiên chỉ cần *Run all* lại. Seed khác 42 và biến thể `--set` có `bundle-id` riêng.
- Bảng cuối notebook là Dice khung gốc trung bình theo nốt; chọn cấu hình thắng chỉ theo hai cột `val`.

#### 9. `21_colab_demo_server.ipynb` *(Phase 21.2 — Colab GPU `T4`, `onnxruntime-gpu`, không torch; không gọi script CLI)*
```python
# ==== THAM SỐ (cell duy nhất cần sửa) — máy chủ demo trên Colab GPU (SPECS §21.3, Phụ lục B 9) ====
REPO_URL = "https://github.com/NguyenMinhTri24072005/MV_CAAFNet.git"
BRANCH = "main"
DRIVE_ROOT = "/content/drive/MyDrive/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/MV_CAAFNet"
TUNNEL = "auto"                                       # "auto" = dùng ngrok nếu có secret NGROK_AUTHTOKEN, không thì cloudflared | "ngrok" | "cloudflared"
NGROK_DOMAIN = None                                   # tên miền cố định, ví dụ "ten-cua-ban.ngrok-free.dev"; None = đọc Colab Secrets NGROK_DOMAIN (nếu có)
PORT = 8000                                           # cổng backend trong máy ảo
REQUIRE_GPU = True                                    # True = dừng nếu mô hình không thật sự chạy trên GPU
DET_MAX_BATCH = 8                                     # số cửa sổ 96³ mỗi lô Detector
MAX_UPLOAD_MB = 1024                                  # giới hạn tệp tải lên của backend
DRIVE_MODEL_STORE = f"{DRIVE_ROOT}/models"            # bundle production (registry đọc từ app/models của repo)
DRIVE_AUTH_DB = f"{DRIVE_ROOT}/private/auth/auth.db"  # tài khoản + nhật ký, giữ lại giữa các phiên
ADMIN_USERNAME = "admin"                              # quản trị viên đầu tiên; mật khẩu ở Colab Secrets ADMIN_PASSWORD
MAX_HOURS = 3                                         # tự tắt máy chủ và trả GPU sau số giờ này
```

#### 10. `22_colab_gpu_worker.ipynb` *(Phase 21, Option 3 — Colab GPU `T4`, `onnxruntime-gpu`, không torch; không gọi script CLI)*
```python
# ==== THAM SỐ (cell duy nhất cần sửa) — mượn GPU Colab cho backend trên laptop (SPECS §21.6, Phụ lục B 10) ====
REPO_URL = "https://github.com/NguyenMinhTri24072005/MV_CAAFNet.git"
BRANCH = "main"
DRIVE_ROOT = "/content/drive/MyDrive/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/MV_CAAFNet"
TUNNEL = "auto"                                       # "auto" = dùng ngrok nếu có secret NGROK_AUTHTOKEN, không thì cloudflared | "ngrok" | "cloudflared"
NGROK_DOMAIN = None                                   # tên miền cố định, ví dụ "ten-cua-ban.ngrok-free.dev"; None = đọc Colab Secrets NGROK_DOMAIN (nếu có)
PORT = 8000                                           # cổng dịch vụ mô hình trong máy ảo
REQUIRE_GPU = True                                    # True = dừng nếu mô hình không thật sự chạy trên GPU
DET_MAX_BATCH = 8                                     # số cửa sổ 96³ mỗi lô Detector
DRIVE_MODEL_STORE = f"{DRIVE_ROOT}/models"            # bundle production (registry đọc từ app/models của repo)
MAX_HOURS = 3                                         # tự tắt và trả GPU sau số giờ này
```

---

## Phụ lục C — Tổng hợp Kiểm thử Tự động (`tests/`) & Ma trận Truy vết

| Giai đoạn | Tệp kiểm thử | Nội dung kiểm chứng bắt buộc |
|---|---|---|
| P2 / P0B | `test_config.py` | Merge `base` + config con; `--set` đúng kiểu; khóa lạ $\to$ `KeyError`; `make_run_name` tất định; kiểm tra `format_eta` & `progress_iter` |
| P0B / P6 / P11 / P15 | `test_notebooks_contract.py` | Hợp đồng 3 chiều AST `build_parser()` ↔ Cell 1 của 11 Notebooks (gồm `02_colab_preprocess_detect.ipynb`, `14_colab_train_detect.ipynb`, `15_colab_e2e_eval.ipynb` và `16_colab_train_rgsn.ipynb`) ↔ `SPECS.md` Phụ lục A & B (gồm `src.export_bundle`, `caafseg.eval.click_eval` và `caafseg.eval.e2e_eval` ở `app/backend`); chống lộ secret / `pylidc` (quét cả `app/backend`); `src.export_bundle` và các script `src.detect.*` không import torch ở mức module; `app/backend` không import torch / `src.models`, `pyproject.toml` + `uv.lock` không kéo torch |
| P3 / P0B | `test_shapes.py` | Đủ **11 config** (gồm `caaf_dice.yaml`), `shortcut_kernel ∈ {1, 3}`, `att_sigmoid ∈ {False, True}`, shape mọi tầng §3.6 |
| P3 | `test_aac.py`, `test_aaf_modes.py` | `w.shape == (B, 2)`, `sum == 1`, tách biệt tham số giữa `se / pa / ca / static / adaptive` |
| P3 / P4 | `test_grad_flow.py` | Gradient khác 0 cho mọi loss, đạo hàm chiều FN âm chặt của `bidir_soft` (**`N2`**), kiểm tra không bão hòa `CAM` ở `64×64` (`C14`) |
| P4 | `test_edt.py`, `test_losses.py`, `test_metrics.py` | Kiểm chứng bằng tay ca dịch 1 pixel, dự đoán rỗng `empty_value = 90.51`, `Miss Rate = 1 - Sensitivity`, thang `[0,1]` vs `%` |
| P5 / P0B | `test_ct_utils.py`, `test_data.py` | Không sửa mảng tại chỗ; `center_mode ∈ {"3d", "2d"}` (**`N6`**); `drop_last` khi `N % B == 1` (**`N8`**); 0% rò rỉ bệnh nhân; SHA-256 `manifest.json` |
| P10 | `test_external.py` | `preprocess_nsclc` trên CT + SEG DICOM tổng hợp (ánh xạ frame → lát, mặt nạ không bị cắt cụt, `patch_id` đúng mẫu, kiểm tra SHA-256 danh sách chọn); `evaluate_external` từ chối ghi vào `eval_test_*`/`eval_val_*` và không có cờ `--threshold`; `external_report` tổng hợp Dice theo bệnh nhân, bootstrap tất định theo `boot_seed`, Wilcoxon ghép cặp theo bệnh nhân, Holm |
| P11 | `app/backend/tests/test_golden_{preprocess,inference,io}.py` (dữ liệu Local; tự bỏ qua khi thiếu) | 5 ca NSCLC + 5 ca LUNA16 (hướng đơn vị): patch `caafseg` từ ảnh gốc trùng từng bit với `image` trong `test.h5`; `prob` ONNX của mọi bundle trong `models/` khớp `preds.npz` (≤ 1e-3, `pred_bin` ≥ 99,99%); 1 ca NSCLC ở DICOM zip / NIfTI / MHD cho cùng mảng HU, spacing, origin, hướng |
| P11 | `app/backend/tests/test_io.py`, `test_segment.py`, `test_measure.py`, `test_bundle.py`, `test_export_preprocess.py`, `test_click_eval.py`, `test_no_torch.py` | DICOM tổng hợp: HU, ép hướng (ca nằm sấp lật về LPS, tọa độ thế giới không đổi), từ chối ảnh xiên > 5° / không axial / không CT / lát không đều, zip-slip & zip bomb, không PHI trong `meta`; mô hình ONNX tổng hợp: lan truyền dừng đúng, kết quả độc lập cỡ lô, `z_range`, định tâm lại, thành phần liên thông gần click, cờ `touches_patch_border` / `max_half_extent_reached` / `out_of_domain:*`; `measure` khớp `compute_nodule_diameters`, Feret có spacing không đẳng hướng; bundle sai SHA-256 / thừa-thiếu tệp / `interface_version`, `preproc_version` lạ bị từ chối, registry đúng một `production`; NIfTI xuất cùng hình học CT và chồng khít DICOM gốc; `click_eval` tất định, gộp theo BN, đối chiếu GT với `mask` của `test.h5`; không import torch / `src.models` |
| P11 | `tests/test_export_bundle.py` | CLI 8 tham số; `config_stem` / id mặc định; cổng parity (`max\|Δprob\|` ≤ 1e-3, ≥ 99,99%; ca `1,1e-4` thực đo phải đạt); khối `preprocessing` chép từ `configs/data.yaml`; bundle do `export_bundle` ghi được `caafseg.bundle` nạp, `SHA256SUMS` + dòng registry; xuất ONNX thật + parity trên mô hình khởi tạo ngẫu nhiên (cần torch/onnx/onnxruntime → chạy Colab) |
| P12 | `app/backend/tests/test_api_basic.py`, `test_api_edit.py`, `test_api_package.py`, `test_api_security.py` | Hợp đồng REST/OpenAPI (đủ endpoint §12.2 trừ `reload-registry`; `openapi.json` đã commit khớp app), health/readyz/info/models, `/metrics` theo mẫu đường dẫn + nhãn `model_id`/`model_version`; tải DICOM zip / NIfTI / MHA / MHD + RAW, lát PNG 1 pixel = 1 voxel, HU `int16`; segment AI trùng mặt nạ biết trước, `z_range`, `model` chỉ nhận mục registry; xuất NIfTI / JSON / PNG; manual, `PATCH` `ai` → `ai_edited` + `layer=ai_raw`, `409`, xóa phân đoạn; export-package → `DELETE` → mở lại (tự nhận diện và `import-package`) khớp 100%; `segmentations/import`; giới hạn tải lên `413`, số lát, zip-slip / zip bomb, TTL trượt (đồng hồ giả) & `DELETE` xóa thư mục, `MAX_SESSIONS` `503`, dọn phiên khi khởi động chỉ thư mục của mình, CORS; log JSON không tên tệp gốc / tag DICOM / ghi chú |
| P12 | `app/frontend/tests/unit/*.test.ts` (vitest), `app/frontend/tests/e2e/lifecycle.spec.ts` (Playwright) | vitest cho viewer/state (xem dòng dưới) + i18n vi/en cùng khóa, đồng hồ phiên, client OpenAPI không lệch `openapi.json`; Playwright 2 kịch bản §13.3 = 4 test — kịch bản 1 chạy trên cả 3 định dạng tải lên (DICOM `.zip`, NIfTI, MHD + RAW; cùng khối cầu do `tests/e2e/serve_backend.py` sinh) và thêm bước nạp lại mặt nạ NIfTI vừa xuất qua `segmentations/import`. Cục bộ: `pnpm e2e` tự dựng backend thử + `next dev` (`PW_CHANNEL=msedge` để dùng Edge có sẵn); CI: đặt `E2E_BASE_URL` + `E2E_CT_FIXTURE` / `E2E_CT_DICOM_ZIP` / `E2E_CT_MHD` |
| P12 | `app/backend/tests/test_measure.py`, `test_edit.py` | `measure` trên khối cầu / elip tổng hợp có thể tích và trục biết trước (spacing đẳng hướng và không đẳng hướng), khớp `ct_utils.compute_nodule_diameters`; RLE mã hóa ↔ giải mã; `PATCH` đổi `ai` → `ai_edited`, giữ `ai_raw`, tính `ai_vs_edited`; xóa lát bằng `null`; `base_revision` cũ → `409`; `manual` không có `model` |
| P12 | `app/backend/tests/test_package.py` | **Round-trip** export → import trên CT tổng hợp: mảng HU và mọi mặt nạ trùng từng bit, số đo / provenance / ghi chú giữ nguyên, không cờ `measurement_mismatch`; đọc lại bằng nibabel: affine CT = affine mặt nạ, `qform` ≈ `sform`, tọa độ thế giới của một voxel mốc khớp SimpleITK; không có chuỗi định danh nào trong header NIfTI và `package.json`. **Từ chối** (`422` / `400`): sai một byte so với `SHA256SUMS`, mặt nạ lệch `shape` / `spacing` / `origin` / `direction`, mặt nạ nhiều nhãn, `package_schema_version` lạ, mục ngoài danh sách, `../` / đường dẫn tuyệt đối / symlink (zip-slip), zip bomb và `.nii.gz` có header khai kích thước vượt giới hạn; `segmentations/import` cùng các kiểm tra hình học |
| P12 | `app/frontend/tests/unit/` (vitest) | `screenToVoxel` đúng ở mọi mức zoom/pan và khi spacing `y` ≠ `x`; bán kính mm → elip voxel; tô đa giác theo tâm voxel; kẹp HU; Undo/Redo; chỉ gửi các lát đã đổi |
| P13 / P14 | CI `ci.yml`, `release.yml`, `model-validate.yml` | Build image, Trivy, SBOM, e2e trên compose; schema `registry.yaml`, SHA-256 bundle, đúng một `production`, có `promotion_report.md` đạt tiêu chí §14.2 |
| P15 | `tests/test_detect_coords_preprocess.py` *(chạy Local / Colab CPU không cần torch)* | Khứ hồi tọa độ 4 tầng `orig ↔ crop_1mm ↔ grid_offset` sai số `< 1e-5 mm` trên spacing không đẳng hướng `(2.5, 0.62, 0.62)` (`Z8`); hộp bao 2 lá phổi trên CT tổng hợp có nốt dính thành ngực (`HU = +40`) không cắt mất nốt và không zero-out mô mềm trong hộp (`Z4`); lưu **`vol_hu: int16`** (0 lượng tử hóa `uint8`, không cắt trần `+400 HU`, giữ đúng `hu_mean`/`hu_std`) + chuẩn hóa `norm_mode ∈ {"zscore", "window"}` (`Z3`); kiểm tra 0% rò rỉ `patient_id` giữa `detect_luna16.json` / `detect_lidc.json` (`train`) với `val`/`test` của `luna16.json`, `lidc.json`, `nsclc_selected.csv` (`Z2`); nhánh `lidc` độc lập tổng hợp: nhãn từ SEG trùng đồng thuận trên lưới CT của hàm đóng băng (kể cả `P1-BUG2`), mọi scan hợp lệ ghi `.npz` độc lập trong chính `out_dir`, cụm `≥ 3` bác sĩ → `targets`, `1–2` → `ignored`, loại `label_anomaly`, scan lát không đều → `errors.csv`, `--qc-dir` ghi đúng ảnh QC |
| P15 / P19 | `tests/test_detect_model_losses.py` *(numpy chạy Local; nhánh torch chạy Colab L4)* | 4 YAML `scpm_baseline` / `scpm_se_coord_refocal` / `scpm_full_sioupp` / `scpm_full_aug3d_cos` nạp & qua `validate_det_config` (khóa augmentation tùy chọn `aug_scale_range` `0,5 ≤ lo ≤ 1 ≤ hi ≤ 1,5`, `aug_hu_shift` / `aug_noise_std` ≥ 0, không bắt buộc); 3D Augmentation bảo toàn hình cầu: qua mọi tổ hợp lật 3 trục × xoay 90° axial × `scale ∈ [0,85; 1,15]`, tâm / bán kính tương đương của mặt nạ cầu khớp nhãn `(c*, r*)` sau biến đổi (`< 0,5 voxel`), 3 kênh `coord_maps` trong `[0, 1]` và tăng đơn điệu dọc đúng trục; forward / shape đầy đủ của `D1`, `D2`, `D3` (`24³ + 48³`, `coord_maps`, kênh `[24, 48, 96, 192]`, nhánh torch); Kiểm shape `(M_C, M_R, M_O)` cho mọi YAML trong `configs/detect/` (`1-level`/`2-level`, `coord_maps=false/true`, `se_3d=false/true`, `GroupNorm`); Top-$K=7$ Center-Points Matching + vùng `ignored` thích ứng theo $r^*$ + vùng `annotations_excluded` + OHEM chọn đúng $N$ điểm âm khó nhất (`Z6`); **`L_SIoU++` (`Z1`)**: đối chiếu giá trị giải tích & kiểm đạo hàm khác 0, **0 `NaN`/`Inf`** dưới cả `fp32` và `autocast(fp16)` trên đủ **5 ca biên hình học** (trùng tâm $d^{AB}=0$, cầu nhỏ lọt trọn trong cầu lớn $d^{AB} < \|r^a - r^b\|$, tiếp xúc trong, cắt nhau một phần, rời nhau $d^{AB} > r^a + r^b$); overfit 1 khối tổng hợp 2 quả cầu đạt lệch tâm `< 1,5 mm` |
| P15 | `tests/test_detect_froc_export.py` *(Local + Colab)* | `compute_froc` trên dữ liệu tổng hợp biết đáp án: quy tắc trúng $d \le \max(r_{\text{gt}}, 3\text{ mm})$, nhiều dự đoán trùng 1 nốt thật chỉ tính 1 `TP` + còn lại là `FP`, dự đoán trúng `annotations_excluded` không tính `TP`/`FP`, nội suy đúng 7 mốc LUNA16 → `CPM`; `export_det_bundle` import lười `torch`, cổng parity ONNX ↔ PyTorch (`max\|ΔM_C\| ≤ 1e-3`, trùng 100% Top-5 sau Sphere NMS), `SHA256SUMS` hợp lệ; cập nhật `test_notebooks_contract.py` cho notebook 14 (kể cả hợp đồng `DET_RUN_QUEUE` và logic `fresh / resume / skip_done` của `src.detect.det_queue`), cổng parity ONNX cho mô hình `two_level_head + coord_maps` (nhánh torch + onnx), và xác nhận `git diff v3.3-phase8-freeze` trên các tệp đóng băng = 0 dòng |
| P16 | `app/backend/tests/test_detect_runtime.py`, `test_golden_detect.py`, `test_api_detect.py` *(`app/backend`, 0 `torch`)*; `tests/test_detect_coords_preprocess.py` (hộp phổi v1/v2) | `caafseg.detect` trên Detector ONNX tổng hợp (trọng tâm khối đặc): 3D Sphere NMS (`Z10`) là đúng hàm `src.detect.froc` (không chép công thức), gộp trùng giữa cửa sổ chồng lấp, tìm đúng tâm quả cầu ở hướng LPS, spacing bất đẳng hướng `(2.5, 0.7, 0.7)` và ca Prone lật trục đọc qua `caafseg.io` (voxel nguyên + tọa độ thế giới); phiên bản hộp phổi theo bundle (`Z8`); `registry_detect.yaml` tách riêng không ảnh hưởng `registry.yaml`, *graceful degradation* khi vắng / rỗng / 2 production / thiếu bundle / sai SHA-256 (`detector_available: false`, `/detect` trả `503`); phiên ORT `enable_cpu_mem_arena = False`, `intra = ORT_NUM_THREADS`, `inter = 1`; tracemalloc xác nhận 2 lượt `detect` nối tiếp không giữ lại khối 1 mm (`Z7`). **Golden 10 ca thật** (5 NSCLC gồm `R01-081` + 5 LUNA16 hướng đơn vị, đọc DICOM / MHD gốc): tiền xử lý khớp `scans.csv` của `preprocess_3d` từng voxel; `R01-081` bộ đọc app = bộ đọc đóng băng từng bit, hộp v1/v2 = `(269, 202, 292)` / `(269, 246, 316)`; ONNX ↔ PyTorch trên cửa sổ chứa nốt 10/10 (`|Δscore| ≤ 1e-3`, lệch tâm `≤ 0,5 mm`, cùng voxel gốc); full-scan Top-5 khớp PyTorch (mặc định 1 ca nhỏ nhất, `CAAFSEG_GOLDEN_DETECT_FULL=1` → 10 ca; `CAAFSEG_GOLDEN_REQUIRED=1` → thiếu dữ liệu là lỗi). API `GET /info` (`detector_available`, `detector_model`), `GET /models` (`detectors`), `POST /studies/{id}/detect` (200 + gia hạn TTL, 503 khi tắt / bận, 400/404 sai `model`, log JSON không PHI, không tọa độ, chỉ số Prometheus), `seed_source="auto_detect"` + `detector_model` trong `POST .../segmentations` (giữ nguyên khi `ai` → `ai_edited`) & `export-package` → `import-package` round-trip, gói cũ chưa có 2 trường vẫn nạp (`manual_click`), `reload-detect-registry` (tráo thành công, giữ bundle cũ khi bundle mới sai SHA-256 / registry hỏng, `401` / `403`); `openapi.json` khớp app |
| P21 | `app/backend/tests/test_api_remote.py` *(`app/backend`, 0 `torch`)* | Option 3 (§21.6): nén ảnh / mặt nạ khôi phục đúng từng voxel và từ chối dữ liệu hỏng; quét + phân đoạn từ xa trùng kết quả tại chỗ; ảnh gửi một lần, không kèm mã ca hay tên tệp; xóa ca và ca hết hạn đều xóa bản trên worker; worker tắt / đứt giữa lượt quét / sai khóa / khác mô hình / mạng chậm → tự chạy tại chỗ; worker khởi động lại → gửi lại ảnh; mọi đường dẫn cần khóa; giới hạn RAM và dung lượng; trang lỗi của đường hầm và chuyển hướng |
| P16 | `app/frontend/tests/unit/detect.test.ts` (vitest), `app/frontend/tests/e2e/detect.spec.ts` (Playwright); `app/frontend/tests/e2e/serve_backend.py` sinh thêm Detector ONNX tổng hợp + `registry_detect.yaml` | Vitest: lọc ứng viên theo `min_score` (biên, thứ tự hạng, thanh lọc không hạ dưới ngưỡng máy chủ), nút **"Quét gợi ý nốt"** tắt kèm chú thích khi `detector_available === false` / chưa có `/info` (dựng `DetectPanel` bằng `renderToStaticMarkup`), đồng bộ i18n `vi`/`en` (cùng khóa + tham số, dòng lưu ý lâm sàng nguyên văn, lỗi riêng `503 detector_busy` / `detector_unavailable`), `voxelCenterToScreen` ↔ `screenToVoxel` ở mọi zoom / pan / spacing `y` ≠ `x` và vòng tròn gợi ý đúng bán kính mm trên cả 2 trục, thiết diện khối cầu theo lát, `DetectController` (thành công / `503` / hủy `AbortController`, một lượt tại một thời điểm) không đổi mặt nạ, lịch sử Undo hay trạng thái `dirty` của phân đoạn đang sửa (`Z11`), thân `seed_source: "auto_detect"` + `detector_model`. Playwright kịch bản 3 (2 test): tải CT mẫu → đứng ở lát 5 → **"Quét gợi ý nốt"** (thân `{max_candidates: 10}`) → ứng viên #1 `(20, 48, 48)`, không tạo phân đoạn nào → lọc 100% / về ngưỡng → chọn (nhảy `z = 20`, vòng tròn tại `(48, 48)` khớp con trỏ qua `voxelCenterToScreen`, ẩn / hiện) → **"Phân đoạn điểm này"** → mặt nạ `CAAF-ResUNet` `seed_source = "auto_detect"` + `detector_model`, không `dirty`; quét lại không đổi phân đoạn → gói `.zip` → xóa phiên → mở lại gói: `seed_source`, `detector_model`, RLE, số đo khớp 100%; test phụ (giả lập bằng `page.route`): Detector chưa nạp → nút tắt + chú thích, `503 detector_busy` → thông báo, quét chậm → đồng hồ `0:01` + **Hủy** |
| P17 / P18 | `app/backend/tests/test_e2e_eval.py` *(P17 — `app/backend`, 0 torch, < 30 s CPU)* | Logic chấm `Auto Top-1` / `Assisted Top-K` (`K = 3, 5`) trên tình huống biên (Top-1 trượt nhưng Top-2 trúng → `Auto Top-1` `Miss` / `Dice = 0`, `Assisted Top-3` trúng đúng tọa độ ứng viên hạng 2; cả $K$ trượt → `Miss`, Dice 0 vẫn tính vào trung bình toàn tập; nhiều ứng viên trúng → chọn `score` cao nhất; biên `d ≤ max(r_gt, 3 mm)` với `r_gt` < 3 và > 3); bootstrap BN tất định theo `seed 2024` và tái tính từ CSV sai số `< 1e-12`; phân rã §17.2 với `click_eval.json` giả (tổng thành phần = `1 − Dice toàn tập`); từng cổng §17.3 đạt / trượt (cổng 1 ΔCPM, cổng 2 Recall@5 hoặc ΔDice, cổng 3 RAM / parity); `ORT_PROVIDER=cuda` rơi về CPU; `E2E_EVAL_RESUME=1` không chạy lại ca đã cache; chạy thật đầu–cuối trên CT tổng hợp + 2 bundle ONNX tổng hợp. *(P18: `reload-detect-registry` giữ bundle cũ khi bundle mới sai SHA-256 — thêm khi làm Phase 18.)* |
| P18B | `tests/test_bcbic.py` *(Local, 0 torch, 26 test, ~10 s CPU)* | Trên CT + mask tổng hợp biết đáp án: (1) độ lệch $d_x, d_y \in [-m, m]$ đúng công thức $m$ của §18B.1, 10 cặp khác nhau, tất định theo `(seed, nodule_key)` và không đổi khi đổi thứ tự scan / số worker; (2) quy tắc chấp nhận: 100% mask nốt đích nằm trong khung cách mép ≥ `margin`, ca $m = 0$ / hết `max_tries` bật đúng cờ `fallback` / `repeat`; (3) chọn lát `W1` (tâm annotation, fallback lát có mask gần nhất) và tâm `W2` (world→voxel); (4) khứ hồi: cắt đúng tâm 3D + lát Phase 5 trùng từng bit `extract_scan_patches`; (5) `patch_id` dạng `..._zNNN_cK` duy nhất và `make_splits --mode {slice, patient}` + `pack_h5` chạy được trên interim tổng hợp (`patient` → `patient_overlap = 0`); (6) CLI đúng 9 tham số Phụ lục A, không import `torch`, `git diff v3.3-phase8-freeze` trên tệp đóng băng = 0 dòng |
| P20 | `tests/test_rgsn_model.py` *(phần NumPy chạy Local; nhánh torch / ONNX cần `--with torch --with onnx --with onnxruntime` hoặc Colab)* | 6 YAML `configs/rgsn/`; nhiễu đọc từ YAML trùng `sampling_25d`; nhánh cắt cố định trùng từng bit patch `v1.0.0`; `val` tất định theo mẫu; D4 đồng bộ ảnh / `P` / nhãn / EDT; shape và gradient mọi biến thể; cổng `A4` (công thức, khởi tạo `0,5`, có biến thiên không gian, có gradient); loss nhãn mềm `A5`; học thuộc 1 batch; train → resume → chấm khung gốc → xuất bundle v2 (parity) → `segment()`; hàng đợi notebook 16 |
| P20 | `app/backend/tests/test_bundle_v2.py` *(0 torch)* | Bundle `interface_version: 2` tổng hợp: nạp và từ chối hằng số lạ; đầu vào đúng 3 lát, đúng hộp `L(r̂)`, đúng kênh Gauss theo `Δz`, `P = 0` và khung `64×64` px khi không có `r̂`; dán về khung gốc trùng `paste_prob` cả lát; `δ` lấy từ bundle; `e2e_eval` truyền bán kính Detector; API `detect → auto_detect segment` tự tra `radius_mm` qua `last_detect.json` |
| P20 | `tests/test_lndb_clinical.py` *(Local, 0 torch, 0 ONNX)* | LNDb giả lập `.mhd` + `trainNodules_gt.csv`: quy tắc nốt đích / vùng bỏ qua, mức chặn `Volume`, `RadFindingID`, hình học ảnh lật trục và nghiêng 10°, tải nối tiếp + MD5; bootstrap CPM trùng `froc.cpm`; phân đoạn trên khối con trùng cả khối; 3 tầng, chạy tiếp từ cache, ca lỗi bị loại khỏi mọi tầng |
| P18B–P20 | `tests/test_phase20_reports.py` *(Local, 0 torch)* | Ba công cụ báo cáo nội bộ trên dữ liệu biết đáp án: Δ_leak theo 3 đơn vị, hai luật CPM, từ chối nguồn lệch `results.json`, gộp nốt |
| P6 / P9 | `test_report_stats.py`, `test_e2e_pipeline.py` | Kiểm thử tích hợp đầu-cuối từ `make_splits → pack_h5 → train (steplr/plateau) → resume → evaluate → stats_test → report → visualize` |
