# CAAF-ResUNet — Phục dựng & Kiểm toán phản biện cho phân đoạn nốt phổi 2D (LUNA16, LIDC-IDRI)

> **Niên luận ngành Khoa học Máy tính — học phần CT208E (Trường Công nghệ Thông tin & Truyền thông, Đại học Cần Thơ).**
> Tái hiện nghiêm ngặt bài báo *CAAF-ResUNet* (**Medicina 2025, 61, 1126**; bản PDF: [`docs/PDF/medicina-61-01126.pdf`](docs/PDF/medicina-61-01126.pdf)) trên hai bộ dữ liệu công khai **LUNA16** và **LIDC-IDRI**, với giao thức chia tập theo bệnh nhân (*patient-level*, 0 % rò rỉ), và đối chiếu từng bảng/hình định lượng với bài báo gốc.

| Mục | Giá trị |
|---|---|
| Mã nguồn / nhánh | `github.com/NguyenMinhTri24072005/MV_CAAFNet` (riêng tư), nhánh `main` |
| Mã đóng băng thực nghiệm | tag `v3.3-phase8-freeze` (`commit 93ea34b`) — mọi run Phase 8 dùng chung mã này, trừ 2 run Phase 7 ở `commit b609fe5` (khác biệt duy nhất là bổ sung log, không đổi số học) |
| Số run đã hoàn tất | **26** (18 trên LUNA16 gồm 13 run chuẩn + 5 run độ nhạy; 8 trên LIDC-IDRI), mỗi run 100 epoch |
| Tài liệu tác giả (gốc) | [`docs/PLANNING/SPECS.md`](docs/PLANNING/SPECS.md) (v3.2), [`docs/PLANNING/PLAN.md`](docs/PLANNING/PLAN.md), [`docs/PLANNING/OPEN_ISSUES.md`](docs/PLANNING/OPEN_ISSUES.md) (v3.0), [`docs/SPEC_REVIEW.md`](docs/SPEC_REVIEW.md) |
| Bản tổng hợp luận điểm | [`reports/thesis_synthesis.md`](reports/thesis_synthesis.md) |

> **Tóm tắt kết luận (đọc trước).** Khóa luận **không tái lập được các con số tuyệt đối của bài báo**: Dice của chúng tôi thấp hơn từ **−1,44** đến **−10,43** điểm % (Table 5/7), thứ tự `Hausdorff > Sobel > Laplacian` **không** tái lập, và ưu thế có ý nghĩa thống kê của `AAC` so với `PCAM` tĩnh ở Table 6 **không** tái lập (cả 3 cặp trên LUNA16 đều `p > 0,05` ở mức patch). Ngược lại, **hiện tượng định tính `w2 (CA) > w1 (PA)`** và **độ chênh LUNA16 > LIDC-IDRI (~5 điểm %)** được tái lập. Phần lớn khoảng chênh được truy về khác biệt giao thức dữ liệu (`N1`, thực nghiệm đối chứng `S1`) và một khiếm khuyết đạo hàm của Hausdorff-EDT (`N2`, `P6-BUG1`). Chi tiết ở các Mục 3–4. Mọi khẳng định dưới đây đều gắn với tệp sinh ra từ thực nghiệm.

---

## Mục lục

1. [Giới thiệu đề tài, cấu trúc kho mã & nguyên tắc dữ liệu](#1-giới-thiệu-đề-tài-cấu-trúc-kho-mã--nguyên-tắc-dữ-liệu)
2. [Thống kê bộ dữ liệu thực tế sau tiền xử lý & chia tập](#2-thống-kê-bộ-dữ-liệu-thực-tế-sau-tiền-xử-lý--chia-tập)
3. [Bảng giả định & hiệu chỉnh kỹ thuật `[P]/[A]/[F]`, các phát hiện `N1–N9`, lỗi thực địa và giới hạn `MEF-PN35`](#3-bảng-giả-định--hiệu-chỉnh-kỹ-thuật-pafn-các-phát-hiện-n1n9-lỗi-thực-địa-và-giới-hạn-mef-pn35)
4. [Kết quả thực nghiệm đối chiếu với bài báo](#4-kết-quả-thực-nghiệm-đối-chiếu-với-bài-báo)
5. [Hướng dẫn tái lập đầu-cuối](#5-hướng-dẫn-tái-lập-đầu-cuối)
6. [Hạn chế, trung thực khoa học & tài liệu tham khảo](#6-hạn-chế-trung-thực-khoa-học--tài-liệu-tham-khảo)

---

## 1. Giới thiệu đề tài, cấu trúc kho mã & nguyên tắc dữ liệu

### 1.1. Bài toán và mô hình

Bài toán là **phân đoạn nhị phân nốt phổi trên lát cắt CT 2D** với patch `64×64` lấy tâm theo nốt. Bài báo đề xuất **CAAF-ResUNet**: một ResUNet++ trong đó khối chú ý ở encoder được thay bằng **AAF** (*Adaptive Attention Fusion*) — trộn có trọng số hai nhánh chú ý kiểu DANet, **PAM** (*Position Attention*) và **CAM** (*Channel Attention*), với trọng số `w = (w1, w2)` do bộ điều phối **AAC** (*Adaptive Attention Controller*) học theo từng mẫu — kết hợp hàm mất mát nhạy biên (Sobel / Laplacian / Hausdorff-EDT).

Mục tiêu của khóa luận: **phục dựng** các Table 5, 6, 7 và Figure 2, 3 của bài báo, đồng thời **kiểm toán** các điểm bài báo không công bố, mơ hồ hoặc tự mâu thuẫn (sổ đăng ký 9 điểm mù mới `N1–N9` cùng các mục `A*–H*` trong [`OPEN_ISSUES.md`](docs/PLANNING/OPEN_ISSUES.md)).

Cài đặt (mọi biến thể là một mạng `ResUNetFamily` tham số hóa bởi loại chú ý encoder `enc_attn`):

| Biến thể (config) | Khối chú ý encoder | Hàm mất mát | Dùng cho |
|---|---|---|---|
| `baseline_resunetpp` | SE (ResUNet++) | Dice | Table 7 |
| `pa_resunet` / `ca_resunet` | chỉ PAM / chỉ CAM | Dice | Table 7 |
| `pcam_dice` | PAM+CAM tĩnh `0.5/0.5` | Dice | Table 7 |
| `pcam_{sobel,laplacian,hausdorff}` | PAM+CAM tĩnh `0.5/0.5` | Dice + biên | Table 6 |
| `caaf_dice` | AAF + AAC thích nghi | Dice | cầu nối ablation (`N1`) |
| `caaf_{sobel,laplacian,hausdorff}` | AAF + AAC thích nghi | Dice + biên | Table 5, 6, 7 |

Tổng 11 config trong [`configs/`](configs/). Hàm mất mát `BoundaryAwareLoss` = `Dice + λ·s·Boundary + 0,2·BCEWithLogits` (hai thành phần sau chi tiết ở Mục 3, nhãn `[F]`).

### 1.2. Cấu trúc kho mã

```text
MV_CAAFNet/
├── configs/            # base.yaml + 11 config thực nghiệm (khai báo base: base.yaml, chỉ ghi phần khác) + data.yaml
├── src/
│   ├── models/         # ResUNet++ / CAAF-ResUNet: blocks, attention (PAM/CAM), aac, aaf, aspp
│   ├── losses/         # dice, sobel, laplacian, hausdorff_edt, bal (BoundaryAwareLoss)
│   ├── data/           # build_index → preprocess_{luna16,lidc} → make_splits → pack_h5, dataset, compute_edt, ct_utils
│   ├── train.py        # huấn luyện (checkpoint nguyên tử, --resume, --overfit-steps)
│   ├── evaluate.py     # đánh giá trên test/val, ghi per_patch_metrics.csv, results.json, preds.npz
│   ├── metrics.py      # Dice/IoU/Sens/Spec/Miss theo patch
│   ├── stats_test.py   # paired t-test + Wilcoxon
│   ├── report.py       # sinh reports/*.md
│   ├── visualize.py    # Figure 2/3, diffmap, Grad-CAM, phân bố trọng số AAC
│   └── utils.py        # tải/ghép cấu hình, đặt tên run, checkpoint (không phụ thuộc torch)
├── notebooks/          # 5 notebook Colab: 00 survey, 01 preprocess, 10 train, 11 evaluate, 12 stats+figures
├── tests/              # pytest (một phần cần torch → tự bỏ qua ở máy Local)
├── tools/              # local_survey_and_prep.py, view_raw_samples.py
├── docs/               # PDF bài báo, SPECS / PLAN / OPEN_ISSUES, SPEC_REVIEW, ISSUES/
├── reports/            # bảng Markdown, stats/*.json, figures/*.png sinh từ thực nghiệm
├── data/ , experiments/  # (gitignore) dữ liệu & kết quả; bản đầy đủ nằm trên Google Drive
└── requirements-{local,colab}.txt
```

Mỗi run ghi vào `experiments/<dataset>/<run_name>/` gồm `config_resolved.yaml`, `overrides.json`, `commit.txt`, `env.json`, `train_log.csv`, `train.log`, `last.pt`, `best.pt` và `eval_<split>_<ckpt>/` (`per_patch_metrics.csv`, `results.json`, `preds.npz`). Tên run xác định: `{config}_s{seed}` (+ token của cờ/`--set` khác mặc định).

### 1.3. Nguyên tắc dữ liệu: không gộp, không train chéo

> **LUNA16 là tập con của LIDC-IDRI** (cùng nguồn ca chụp). Vì vậy **không bao giờ** gộp hai bộ hoặc huấn luyện trên bộ này rồi kiểm tra trên bộ kia: mỗi bộ có quy trình tiền xử lý, chia tập, huấn luyện và đánh giá **độc lập**, kết quả báo cáo **riêng từng bộ**. Một bệnh nhân chỉ thuộc đúng một trong `train / val / test` của cùng một bộ (**0 % rò rỉ bệnh nhân**, được kiểm tra tự động ở `make_splits` và kiểm toán lại ở cổng `CP-5A`/`CP-5B`).

Các nguyên tắc vận hành khác:

- **Trung thực văn bản** (*text-first fidelity*): bảng chính dùng cấu hình `[P]` (StepLR 30/0,1; không augmentation; `λ = 1`; checkpoint `last`); không tinh chỉnh siêu tham số theo kết quả test. Các thử nghiệm cải thiện chỉ nằm ở nhóm *độ nhạy* (Phase 8C) và được tách riêng.
- **Một lát cắt = một patch**, khớp 1-1 với `annotations.csv` (LUNA16) hoặc cụm DICOM-SEG (LIDC-IDRI) — không nhân bản patch bằng cắt dịch tâm (xem `N1`).
- **Đóng băng mã** trước khi chạy Phase 8 (tag `v3.3-phase8-freeze`).

---

## 2. Thống kê bộ dữ liệu thực tế sau tiền xử lý & chia tập

Nguồn số liệu: `data/index/index_summary.json`, `data/interim/{luna16,lidc}/preprocess_summary.json`, `data/splits/{luna16,lidc}.json` (khóa `stats`), `data/processed/*/manifest.json`; đã được kiểm toán ở các cổng `CP-1`, `CP-5A`, `CP-5B` trong [`PLAN.md`](docs/PLANNING/PLAN.md). Tiền xử lý chạy **Local** (`D:\` → `E:\`), cấu hình `configs/data.yaml`: cắt `64×64` quanh **trọng tâm 3D** của nốt, cửa sổ HU `[-1000, 400] → [0, 1]`, giữ spacing gốc, đồng thuận đa bác sĩ 50 %, `seed = 2024`.

### 2.1. Từ dữ liệu thô đến tập patch

| Chỉ tiêu | LUNA16 | LIDC-IDRI |
|---|---|---|
| Scan CT thô được lập chỉ mục | 888 | 1.018 |
| Số nốt tham chiếu | 1.186 (`annotations.csv`) | 2.651 cụm nốt / 14.696 lát (khảo sát Phase 1, sau khi loại 90 nhãn QIN — `P1-BUG1`) |
| Scan xử lý thành công | 888 / 888 (0 lỗi) | 1.015 / 1.018 (loại 3 scan lỗi gốc TCIA trùng lát `z`: `LIDC-IDRI-0085`, `-0146`, `-0572`; 0 lỗi hệ thống) |
| Scan dương tính (có patch) | 601 | 880 |
| Bệnh nhân có patch | 600 | 872 |
| Khớp nốt | 1.182 / 1.186 = **99,66 %** (4 `unmatched`, 0 `multi_cand`) | 2.647 cụm nốt |
| **Tổng patch `64×64`** | **7.938** | **14.664** |
| Thời gian tiền xử lý | 4.896,6 s | 5.982,4 s |

### 2.2. Kết quả chia tập theo bệnh nhân (`mode = patient`, `seed = 2024`)

**LUNA16** (`data/splits/luna16.json`):

| Tập | Số patch | Bệnh nhân | Scan | Nốt | Đường kính nốt TB (mm) |
|---|---|---|---|---|---|
| `train` | **5.978** | 455 | 456 | 902 | 10,82 |
| `val` | **755** | 51 | 51 | 112 | 10,24 |
| `test` | **1.200** | 94 | 94 | 168 | 9,58 |
| `dropped` | **5** | 1 (`LIDC-IDRI-0703`) | 1 | 1 | 6,92 |
| **Tổng** | **7.938** | | | | |

**LIDC-IDRI** (`data/splits/lidc.json`):

| Tập | Số patch | Bệnh nhân | Scan | Nốt | Đường kính nốt TB (mm) |
|---|---|---|---|---|---|
| `train` | **11.988** | 709 | 715 | 2.155 | 10,05 |
| `val` | **1.466** | 79 | 79 | 260 | 9,63 |
| `test` | **1.200** | 84 | 86 | 231 | 9,55 |
| `dropped` | **10** | 1 (`LIDC-IDRI-0484`) | 2 | 4 | 12,95 |
| **Tổng** | **14.664** | | | | |

Ghi chú về cách đọc bảng:

- `test` được cố định **đúng 1.200 patch** (bằng bài báo) bằng cách lấy trọn bệnh nhân; **bệnh nhân ranh giới** (LUNA16: `LIDC-IDRI-0703`, LIDC-IDRI: `LIDC-IDRI-0484`) thuộc `test` nhưng phần patch vượt quá 1.200 được đưa vào `dropped`, nên cột bệnh nhân/scan/nốt của `test` và `dropped` có một phần trùng (tổng cột lớn hơn số duy nhất).
- **Rò rỉ bệnh nhân giữa các tập: 0** trên cả ba cặp `train–val`, `train–test`, `val–test` ở cả hai bộ (`patient_overlap = 0`; đã tính lại độc lập từ `patches.csv`).
- `test` của LUNA16 gồm 1.200 patch từ **168 nốt** (≈ 7 lát/nốt) và của LIDC-IDRI gồm 1.200 patch từ **231 nốt**: các patch trong cùng nốt **không độc lập**, nên kiểm định ở mức patch lạc quan về cỡ mẫu (xem Mục 4.3).
- 8 bệnh nhân LIDC-IDRI có 2 scan CT: `patch_id` định danh theo `series_uid` + `scan_idx` (188/188 duy nhất).
- Bộ `.h5` đóng gói (`image`, `mask`, `dist` EDT, `patch_id`, …): LUNA16 ≈ 65,74 MiB, LIDC-IDRI ≈ 119,85 MiB (tổng 5 tệp liệt kê trong `manifest.json`: 3 `.h5` + `patches.csv` + `<dataset>.json`); kèm `manifest.json` SHA-256 khớp 100 %, `image ∈ [0, 1]`, 0 mask rỗng, `dist == 0` bên trong mask và `dist > 0` bên ngoài.

### 2.3. So với số liệu mà bài báo công bố (Table 4)

| Tập dữ liệu | Bài báo (Table 4) | Khóa luận (thực đo) | Ghi chú |
|---|---|---|---|
| LUNA16 | 11.000 patch (9.800 train + 1.200 test) | **7.938** (5.978 / 755 / 1.200, 5 `dropped`) | Chuẩn vàng `annotations.csv` chỉ sinh ~6.000–8.000 lát một cách tự nhiên; xem `N1` |
| LIDC-IDRI | 15.128 patch | **14.664** (11.988 / 1.466 / 1.200, 10 `dropped`) | Lệch −464 patch so với 15.128 nhưng là cấu hình khớp sát nhất trong mọi tổ hợp lọc đã khảo sát (`N7`) |
| `test` | 1.200 | **1.200** (cả hai bộ) | Khớp |

---

## 3. Bảng giả định & hiệu chỉnh kỹ thuật `[P]/[A]/[F]`, các phát hiện `N1–N9`, lỗi thực địa và giới hạn `MEF-PN35`

Ba nhãn nguồn gốc (nhúng trực tiếp trong chú thích của mọi config):

- **`[P]`** — lấy từ văn bản, công thức, bảng hoặc hình của bài báo;
- **`[A]`** — **giả định** của nhóm phục dựng vì bài báo không nêu;
- **`[F]`** — **hiệu chỉnh** một lỗi chế bản, mâu thuẫn hoặc đứt gãy đạo hàm của bài báo (kèm lập luận ở [`OPEN_ISSUES.md`](docs/PLANNING/OPEN_ISSUES.md)).

### 3.1. Bảng giả định & hiệu chỉnh

| Nhóm | Hạng mục | Giá trị được chọn | Nhãn | Mã tham chiếu |
|---|---|---|---|---|
| Kiến trúc | Kênh encoder | `32 / 64 / 128 / 256` (patch 64×64×32 … 8×8×256) | `[P]` | §2.1 |
| | ASPP | tỉ lệ giãn `6, 12, 18`; không nhánh GAP | `[P]` / `[A]` | A12 |
| | AAC | pool `8×8` (`H'=W'=8`); nhận `F0 = stem(x)` (32 kênh); Q/K/V không bias | `[P]` / `[A]` | A5, C3 |
| | PAM/CAM | theo DANet (`pam_reduction = 8`, `γ` khởi tạo `0`, softmax fp32) | `[A]` | C1 |
| | AAF | `x + w1·γ_PA·PAM' + w2·γ_CA·CAM'` rồi `Conv3×3` không BN/ReLU | `[A]` | C2 |
| | Decoder | `AttentionModule` kiểu ResUNet++ (không AAF), không sigmoid mặc định; skip lấy **trước** AAF | `[P]` (Fig. 1) / `[A]` | A3, N5, C7 |
| | `ATT1` nhận `RCM2` | theo Figure 1 gốc, trái với câu văn §2.1 | `[P]` (hình) | A1, A2 |
| | Upsample | `ConvTranspose2d(ch→ch, k=2, s=2)` | `[A]` | C5 |
| | Shortcut RCM | `Conv3×3(stride=2)+BN` (tùy chọn `1×1` = ResUNet++ gốc) | `[A]` | N4 |
| | Baseline ResUNet++ | SE (`reduction = 8`), chung decoder với CAAF | `[A]` | C8 |
| Hàm mất mát | Dice | theo mẫu, `ε = 1e-6` | `[A]` | D1 |
| | Sobel / Laplacian | lấy **trung bình** theo pixel (khớp thang Fig. 2a/b ≈ 0,7) | `[A]` (E: đồ thị) | A6 |
| | Hausdorff-EDT | trung bình khoảng cách có hướng (Eq. 33–38, ~ASSD), đơn vị pixel; `empty_value = 90,51 = 64·√2` | `[P]` / `[A]` | A8, D4 |
| | Chế độ khả vi Hausdorff | **`bidir_soft`** (`G·(1−P)·D_P`) thay cho `soft_pg_detach_gp` | **`[F]`** | A9, N2 |
| | Hệ số `λ` | `1,0` | `[P]` | Eq. 14 |
| | Neo `BCEWithLogits` | `bce_weight = 0,2` | **`[F]`** | P6-BUG1 |
| | Khởi động biên | tuyến tính `0 → 1` trong 5 epoch đầu (chỉ pha train; `validate` luôn `s = 1`) | **`[F]`** | P6-BUG1 |
| Huấn luyện | Tối ưu | AdamW, `lr = 1e-4` | `[P]` | |
| | Weight decay, betas | `0,01`; `(0.9, 0.999)` | `[A]` | E-nhóm |
| | Lịch LR | `StepLR(step=30, γ=0.1)`; tùy chọn `plateau`, `cosine` | `[P]` | N3 |
| | Epoch / batch | `100` / `16` (`drop_last` chỉ khi `N % B == 1`) | `[P]` / `[A]` | N8 |
| | Augmentation | tắt (nhóm đẳng cự D4 bảo toàn EDT chỉ dùng ở run cải tiến) | `[A]` | B11 |
| | AMP, grad-clip | tắt, không | `[A]` | |
| | Seed | `42` (run chính); `7, 123` (độ lệch giữa seed, chỉ `caaf_hausdorff` LUNA16) | `[A]` | E-nhóm |
| Đánh giá | Ngưỡng nhị phân | `0,5` | `[A]` | F1 |
| | Checkpoint báo cáo | **`last`** (bài báo không có tập val); `best` chỉ ở thử nghiệm `S2` | `[A]` | E3 |
| | Chỉ số | theo patch; `std` với `ddof = 1`; dự đoán rỗng ⇒ Dice = 0 | `[A]` | F2–F4 |
| | Kiểm định | paired t-test hai phía + Wilcoxon (`d_i = Dice_A − Dice_B`) | `[P]` / bổ sung | Table 6 |
| Dữ liệu | Cách chia | theo **bệnh nhân**, 0 % rò rỉ, đúng 1.200 patch test | `[A]` | B1, B12 |
| | Validation | ~10 % bệnh nhân còn lại sau khi tách test | `[A]` | B2 |
| | Chọn nốt LIDC-IDRI | cụm DICOM-SEG, `min_readers = 1`, đồng thuận 50 %, `min_diameter_mm = 0,0` | **`[F]`** | B3, B4, N7 |
| | Mask LUNA16 | ánh xạ DICOM-SEG của LIDC sang lưới `.mhd`, khớp 1-1 `annotations.csv` | `[A]` | B5, B15 |
| | Chọn lát | mọi lát có `area ≥ 1 px` | `[A]` | B6 |
| | Tâm cắt | trọng tâm **3D** cố định, không jitter | `[A]` | B7, N6 |
| | Nốt khác lọt vào patch | gộp mask các nốt đạt chuẩn (`2,49 %` patch) | `[A]` | B8 |
| | Cửa sổ HU, spacing | `[-1000, 400] → [0, 1]`; giữ spacing gốc (`PixelSpacing` LIDC trung vị `0,6986 mm`) | `[A]` | B9, B10 |
| | Loại nhãn thuật toán | loại 90 nhãn *QIN CT challenge* | **`[F]`** | P1-BUG1 |
| | Scan nằm sấp (*prone*) | chấp nhận SEG có `IOP` bị `dcmqi` ghi cứng | **`[F]`** | P1-BUG2 |

### 3.2. Chín điểm mù kỹ thuật mới `N1–N9` (OPEN_ISSUES, mục I)

| Mã | Điểm mù | Quyết định / Kết quả thực đo |
|---|---|---|
| **`N1`** | **Số mẫu LUNA16 (11.000 ở Table 4) vs 1.186 nốt chuẩn; ablation Table 7 bị lẫn biến.** Bốn số baseline của Table 7 (`83,89 / 82,79 / 84,44 / 85,96`) trùng khít với bài tiền nhiệm *PCAM-ResUNet* của cùng nhóm tác giả (dùng nhân bản patch bằng cắt dịch tâm trên tập test 2.000 mẫu); dòng `CAAF` bật **đồng thời** AAC và Hausdorff nên không tách được đóng góp. | Giữ chuẩn **1 lát = 1 patch + patient-level**; tự huấn luyện lại mọi baseline trên đúng tập này; **thêm config thứ 11 `caaf_dice`** để khép chuỗi ablation. Thực đo: khớp `annotations.csv` = **7.938** lát (1.182 nốt) so với 13.343 lát (2.281 nốt) nếu lấy mọi cụm SEG trên 888 scan. |
| **`N2`** | **Đứt đạo hàm chiều False Negative** của `soft_pg_detach_gp`: số hạng `d_GP` không phụ thuộc `P` nên Hausdorff chỉ phạt FP, mù trước FN — mâu thuẫn với lập luận "giảm Miss Rate" của bài báo. | Mặc định `bidir_soft` (`G·(1−P)·D_P`, trùng Eq. 33 trên mask nhị phân, có đạo hàm âm kéo FN); giữ `soft_pg_detach_gp` và `karimi_sq` làm đối chứng `S3`. |
| **`N3`** | Mô tả `StepLR(30, 0,1)` không khớp bậc thang quan sát trên Figure 2 gốc (gãy ở epoch 6, 11, 22, 40→41). | Giữ `StepLR` làm `[P]`; thêm `plateau`/`cosine` để đối chứng. Run cải tiến dùng `cosine`. |
| **`N4`** | Shortcut `Conv1×1` (ResUNet++) vs `Conv3×3`. | Mặc định `shortcut_kernel: 3` (chống răng cưa khi `stride = 2`), có khóa chuyển `1`. |
| **`N5`** | `AttentionModule` decoder không sigmoid (Fig. 1) và `γ = 0` làm `AAC` chậm dịch chuyển khỏi `(0,5; 0,5)` ở các bước đầu. | Giữ `att_sigmoid: false`, `γ = 0`; theo dõi `mean_w1/w2`. |
| **`N6`** | Tâm 3D cố định vs tâm 2D theo lát (tâm 2D ghim nốt về `(32, 32)`, nguy cơ học vẹt vị trí). | `center_mode: "3d"`. Thực đo lệch tâm 3D–2D: trung vị `1,0 px`, `p95 = 6 px`, tối đa `29 px` (LIDC). |
| **`N7`** | Ngưỡng lọc đường kính 3 mm và sai khác `diam_3d` / `diam_2d`. | `min_diameter_mm = 0,0` `[F]` (tôn trọng phân loại `≥ 3 mm` của bác sĩ). Thực đo **2.651 cụm / 14.696 lát** (`Δ = −432` so với mục tiêu 15.128), gần nhất trong mọi tổ hợp đã khảo sát. |
| **`N8`** | `BatchNorm2d` có thể sập khi batch cuối chỉ có 1 mẫu (`N % B == 1`). | `drop_last = (len(ds) > B and len(ds) % B == 1)` chỉ cho `train`. |
| **`N9`** | Nghẽn I/O Google Drive FUSE trên 267.852 tệp nhỏ LIDC-IDRI; lãng phí Compute Units với GPU quá mạnh. | **Kiến trúc Hybrid**: tiền xử lý Local (`D:\` → `E:\`, 0 Compute Unit; gói `.h5` thực tế ≈ 185,6 MiB), huấn luyện trên Colab `L4` (Standard RAM) kèm tự ngắt runtime. Hoàn tất 26 run (2.600 epoch GPU). |

### 3.3. Lỗi thực địa đã sửa & kiểm chứng

| Mã | Lỗi | Sửa & kiểm chứng |
|---|---|---|
| `P1-BUG1` | 90 dòng nhãn *QIN CT challenge* (kết quả thuật toán, không phải bác sĩ vẽ) lẫn vào cụm nốt; 4 ca LUNA16 khớp nhầm cụm `Segmentation`. | `common.exclude_label_anomaly: true` `[F]`; LIDC = đúng 2.651 cụm / 14.696 lát; LUNA16 `matched = 1.182`, 0 `multi_cand`. Test: `TestLabelAnomalyExclusion`. |
| `P1-BUG2` | 14 scan nằm sấp có SEG bị `dcmqi` ghi cứng `IOP = [1,0,0,0,1,0]`, làm tọa độ SEG lệch khung. | Chấp nhận trường hợp đặc hiệu *prone* (không nới lỏng các kiểm tra khác); `n_general_frames = 0`, `n_scan_errors = 0`. Test: `TestProneDcmqiBug`. |
| `P6-BUG1` | `caaf_hausdorff` kẹt `Dice(batch) = 87,46 %` (`14/16`) ở bài kiểm tra overfit: cú sốc biên đầu kỳ, bão hòa sigmoid, điểm dừng giả khi `TP = 0`. | `bce_weight = 0,2` + `boundary_warmup_epochs = 5` `[F]`; lịch overfit `CP6-FIX-v4` (warmup 10 bước + một nhịp cosine) cho `96,66 %` (seed 42) và `97,11 %` (seed 43), 0/16 patch chết. Chi tiết: [`docs/ISSUES/`](docs/ISSUES/). |

### 3.4. Giới hạn: không phục dựng tập nội bộ `MEF-PN35`

Bài báo còn đánh giá trên **MEF-PN35** (804 lát CT của 35 bệnh nhân tại Trung tâm Y khoa Đại học Y Dược TP.HCM; Table 8, 9, Figure 3 phần MEF và minh họa lâm sàng `C1–C5`). Đây là **dữ liệu nội bộ, không công khai** (OPEN_ISSUES `B14`; SPEC_REVIEW), nên **không thể phục dựng** và **không được thay thế bằng dữ liệu khác để giả lập con số**. Khóa luận xử lý như sau: (i) bỏ Table 8/9 liên quan MEF-PN35; (ii) Figure 3 (phân bố Dice theo patch) và các hình minh họa `C1–C5` được thực hiện lại trên **tập test của LUNA16 và LIDC-IDRI** với các ca đại diện tương đương lọc từ hai bộ này; (iii) mọi kết luận về "khả năng áp dụng lâm sàng" của bài báo vì vậy **không được kiểm chứng** trong khóa luận này.

---

## 4. Kết quả thực nghiệm đối chiếu với bài báo

### 4.0. Giao thức và cách đọc bảng

- Mọi số của khóa luận ở cột "Ta" là **tập `test` (1.200 patch)**, checkpoint **`last`**, run chuẩn `{config}_s42`, cấu hình `[P]` (StepLR 30/0,1; không augmentation; `λ = 1`), chia theo bệnh nhân. Đơn vị `%`, độ lệch chuẩn `ddof = 1` **giữa các patch**; `Δ = ta − bài báo`; `—` = chưa có run hoặc bài báo không công bố.
- Các bảng 4.1–4.6 là **nhúng nguyên văn** từ `reports/compare_table{5,6,7}.md`, `reports/seed_variance.md`, `reports/sensitivity.md`, `reports/model_params.md` (sinh tự động bởi `src.report` ngày 2026-12-07 10:29 từ thư mục `experiments/` trên Drive). **Không làm tròn lại.** Mọi con số nằm ngoài các tệp đó được ghi rõ nguồn (`results.json`, `reports/stats/*.json`, hoặc tính lại từ `per_patch_metrics.csv`).
- Phần chênh lệch giữa hai bộ dữ liệu: LIDC-IDRI **chỉ có 8 run** (không có `pcam_{sobel,laplacian,hausdorff}` ⇒ Table 6 của LIDC-IDRI để `—`).

### 4.1. Table 5 — CAAF-ResUNet với 3 boundary loss

| Dataset | Config | Chỉ số | Ta (mean ± std) | Bài báo | Δ (ta − bài báo) |
|---|---|---|---|---|---|
| LUNA16 | `caaf_sobel` | Dice (%) | 81.03 ± 19.53 | 88.97 ± 9.33 | -7.94 |
| LUNA16 | `caaf_sobel` | IoU (%) | 71.57 ± 21.48 | 81.22 ± 13.07 | -9.65 |
| LUNA16 | `caaf_sobel` | Sensitivity (%) | 83.60 ± 20.84 | 89.63 ± 11.96 | -6.03 |
| LUNA16 | `caaf_sobel` | Miss rate (%) | 16.40 ± 20.84 | 10.37 ± 11.96 | +6.03 |
| LUNA16 | `caaf_sobel` | Specificity (%) | 99.64 ± 0.83 | 99.46 ± 0.98 | +0.18 |
| LUNA16 | `caaf_sobel` | w1 (PA) | 0.273 | 0.27 | +0.003 |
| LUNA16 | `caaf_sobel` | w2 (CA) | 0.727 | 0.73 | -0.003 |
| LUNA16 | `caaf_laplacian` | Dice (%) | 81.19 ± 19.00 | 85.37 ± 22.20 | -4.18 |
| LUNA16 | `caaf_laplacian` | IoU (%) | 71.64 ± 21.05 | 78.99 ± 23.56 | -7.35 |
| LUNA16 | `caaf_laplacian` | Sensitivity (%) | 83.51 ± 20.49 | 87.30 ± 22.13 | -3.79 |
| LUNA16 | `caaf_laplacian` | Miss rate (%) | 16.49 ± 20.49 | 12.70 ± 22.13 | +3.79 |
| LUNA16 | `caaf_laplacian` | Specificity (%) | 99.62 ± 1.06 | 99.44 ± 0.90 | +0.18 |
| LUNA16 | `caaf_laplacian` | w1 (PA) | 0.411 | 0.36 | +0.051 |
| LUNA16 | `caaf_laplacian` | w2 (CA) | 0.589 | 0.64 | -0.051 |
| LUNA16 | `caaf_hausdorff` | Dice (%) | 80.99 ± 19.39 | 90.88 ± 6.16 | -9.89 |
| LUNA16 | `caaf_hausdorff` | IoU (%) | 71.49 ± 21.49 | 83.83 ± 9.88 | -12.34 |
| LUNA16 | `caaf_hausdorff` | Sensitivity (%) | 80.40 ± 21.08 | 91.08 ± 10.20 | -10.68 |
| LUNA16 | `caaf_hausdorff` | Miss rate (%) | 19.60 ± 21.08 | 8.92 ± 10.20 | +10.68 |
| LUNA16 | `caaf_hausdorff` | Specificity (%) | 99.75 ± 0.58 | 99.49 ± 1.06 | +0.26 |
| LUNA16 | `caaf_hausdorff` | w1 (PA) | 0.081 | 0.26 | -0.179 |
| LUNA16 | `caaf_hausdorff` | w2 (CA) | 0.919 | 0.74 | +0.179 |
| LIDC-IDRI | `caaf_sobel` | Dice (%) | 75.86 ± 21.73 | 85.67 ± 16.96 | -9.81 |
| LIDC-IDRI | `caaf_sobel` | IoU (%) | 65.21 ± 23.83 | 77.93 ± 20.58 | -12.72 |
| LIDC-IDRI | `caaf_sobel` | Sensitivity (%) | 76.71 ± 25.13 | 91.33 ± 17.63 | -14.62 |
| LIDC-IDRI | `caaf_sobel` | Miss rate (%) | 23.29 ± 25.13 | 8.67 ± 17.63 | +14.62 |
| LIDC-IDRI | `caaf_sobel` | Specificity (%) | 99.68 ± 0.60 | 99.38 ± 0.99 | +0.30 |
| LIDC-IDRI | `caaf_sobel` | w1 (PA) | 0.459 | 0.24 | +0.219 |
| LIDC-IDRI | `caaf_sobel` | w2 (CA) | 0.541 | 0.76 | -0.219 |
| LIDC-IDRI | `caaf_laplacian` | Dice (%) | 75.97 ± 22.07 | 85.33 ± 17.86 | -9.36 |
| LIDC-IDRI | `caaf_laplacian` | IoU (%) | 65.44 ± 23.95 | 77.62 ± 21.07 | -12.18 |
| LIDC-IDRI | `caaf_laplacian` | Sensitivity (%) | 77.01 ± 25.32 | 90.31 ± 18.41 | -13.30 |
| LIDC-IDRI | `caaf_laplacian` | Miss rate (%) | 22.99 ± 25.32 | 9.69 ± 18.41 | +13.30 |
| LIDC-IDRI | `caaf_laplacian` | Specificity (%) | 99.67 ± 0.72 | 99.31 ± 1.23 | +0.36 |
| LIDC-IDRI | `caaf_laplacian` | w1 (PA) | 0.234 | 0.31 | -0.076 |
| LIDC-IDRI | `caaf_laplacian` | w2 (CA) | 0.766 | 0.69 | +0.076 |
| LIDC-IDRI | `caaf_hausdorff` | Dice (%) | 75.49 ± 22.25 | 85.92 ± 16.70 | -10.43 |
| LIDC-IDRI | `caaf_hausdorff` | IoU (%) | 64.87 ± 24.14 | 78.24 ± 20.37 | -13.37 |
| LIDC-IDRI | `caaf_hausdorff` | Sensitivity (%) | 74.10 ± 25.41 | 92.38 ± 16.88 | -18.28 |
| LIDC-IDRI | `caaf_hausdorff` | Miss rate (%) | 25.90 ± 25.41 | 7.62 ± 16.88 | +18.28 |
| LIDC-IDRI | `caaf_hausdorff` | Specificity (%) | 99.73 ± 0.67 | 99.28 ± 1.18 | +0.45 |
| LIDC-IDRI | `caaf_hausdorff` | w1 (PA) | 0.422 | 0.22 | +0.202 |
| LIDC-IDRI | `caaf_hausdorff` | w2 (CA) | 0.578 | 0.78 | -0.202 |

**Nhận xét (đọc từ bảng).**

- Cả 6 ô Dice thấp hơn bài báo: LUNA16 `−7,94` (Sobel), `−4,18` (Laplacian), `−9,89` (Hausdorff); LIDC-IDRI `−9,81`, `−9,36`, `−10,43`.
- Thứ tự mà bài báo nêu (`Hausdorff > Sobel > Laplacian`) **không tái lập**: trên LUNA16 `Laplacian` (81,19) ≳ `Sobel` (81,03) ≳ `Hausdorff` (80,99); trên LIDC-IDRI `Laplacian` (75,97) ≳ `Sobel` (75,86) > `Hausdorff` (75,49). Chênh lệch giữa ba loss nằm trong ~0,2–0,5 điểm % — nhỏ hơn rất nhiều so với `std` giữa patch (19–22 %).
- `Hausdorff` có **Miss rate cao nhất** (19,60 % LUNA16; 25,90 % LIDC-IDRI) nhưng **Specificity cao nhất** (99,75 %; 99,73 %), ngược với tuyên bố của bài báo (Miss rate thấp nhất). Cơ chế được phân tích ở 4.7.
- Trọng số `AAC` của `caaf_sobel` trên LUNA16 (`0,273 / 0,727`) khớp bài báo (`0,27 / 0,73`, lệch `0,003`); các ô khác lệch lớn hơn (ví dụ `caaf_hausdorff` LUNA16: `0,081 / 0,919` so với `0,26 / 0,74`). Vì `w1 + w2 = 1` và `γ` được học, `w` và `γ` **không độc lập định danh**; chỉ nên đọc `w` cùng `γ`.

### 4.2. Table 6 — PCAM tĩnh vs CAAF (paired t-test hai phía)

Ký hiệu: `d_i = Dice_CAAF − Dice_PCAM` trên cùng tập test (`t > 0` ⇔ CAAF tốt hơn); cột "bài báo" là giá trị công bố; `p` hai phía.

| Dataset | Cặp (A vs B) | Dice PCAM ta | Dice PCAM bài báo | Δ Dice PCAM | Dice CAAF ta | CAAF − PCAM ta | t ta | t bài báo | Δ t | p ta | p bài báo |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LUNA16 | `caaf_sobel` vs `pcam_sobel` | 81.46 ± 19.00 | 87.46 ± 7.32 | -6.00 | 81.03 | -0.42 | -1.87 | 5.98 | -7.85 | 0.0611 | 2.74e-09 |
| LUNA16 | `caaf_laplacian` vs `pcam_laplacian` | 80.91 ± 19.68 | 84.14 ± 16.90 | -3.23 | 81.19 | +0.28 | 1.15 | 2.38 | -1.23 | 0.249 | 0.017 |
| LUNA16 | `caaf_hausdorff` vs `pcam_hausdorff` | 81.43 ± 19.05 | 88.40 ± 7.04 | -6.97 | 80.99 | -0.43 | -1.73 | 15.91 | -17.64 | 0.084 | 6.18e-52 |
| LIDC-IDRI | `caaf_sobel` vs `pcam_sobel` | — | — | — | 75.86 | — | — | — | — | — | — |
| LIDC-IDRI | `caaf_laplacian` vs `pcam_laplacian` | — | — | — | 75.97 | — | — | — | — | — | — |
| LIDC-IDRI | `caaf_hausdorff` vs `pcam_hausdorff` | — | — | — | 75.49 | — | — | — | — | — | — |

**Nhận xét.**

- **Ưu thế của AAC so với PCAM tĩnh ở Table 6 không tái lập**: cả ba cặp trên LUNA16 có hiệu `CAAF − PCAM` bằng `−0,42`, `+0,28`, `−0,43` điểm % với `p = 0,0611; 0,249; 0,084` (đều `> 0,05`), trong khi bài báo công bố `t = 5,98; 2,38; 15,91`. Với độ lệch chuẩn của hiệu cặp đo được (≈ 8,70 điểm %, `n = 1200`), `t = 15,91` (`p = 6,18e-52`) của bài báo tương ứng một chênh lệch trung bình ≈ 4 điểm % giữa `CAAF` và `PCAM`; chúng tôi chỉ đo được `−0,43`.
- Bảng LIDC-IDRI để `—` vì không có run `pcam_*` có boundary loss.
- Kiểm định Wilcoxon cho cùng ba cặp (`reports/stats/*.json`): `p = 0,0599` (Sobel), `0,477` (Laplacian), `0,0148` (Hausdorff, nghiêng về PCAM tốt hơn).

### 4.3. Cầu nối ablation `caaf_dice` vs `pcam_dice` (tách đóng góp của AAC khỏi boundary loss)

Đây là so sánh **không có trong bài báo** (`N1`). Nguồn: `reports/stats/*_caaf_dice_*__vs__*_pcam_dice_*.json` (mức patch) và tính lại từ `per_patch_metrics.csv` (mức nốt, mức bệnh nhân — gộp trung bình Dice trong cùng nốt / bệnh nhân rồi paired t-test):

| Bộ dữ liệu | Dice `caaf_dice` | Dice `pcam_dice` | `Δ` | Mức patch (`n=1200`): `t`, `p` t-test; `p` Wilcoxon | Mức nốt: `Δ`, `t`, `p` | Mức bệnh nhân: `Δ`, `t`, `p` |
|---|---|---|---|---|---|---|
| LUNA16 | 81,47 | 81,10 | +0,37 | `t = +1,53`, `p = 0,126`; Wilcoxon `p = 0,0138` | `n = 168`: `+0,94`, `+2,84`, `0,00513` | `n = 94`: `+0,78`, `+2,64`, `0,00981` |
| LIDC-IDRI | 76,43 | 75,85 | +0,59 | `t = +1,83`, `p = 0,0670`; Wilcoxon `p = 0,0921` | `n = 231`: `+0,48`, `+1,43`, `0,155` | `n = 84`: `−0,19`, `−0,52`, `0,604` |

**Đọc kết quả một cách thận trọng:** trung bình theo patch nghiêng về `AAC` ở cả hai bộ (`+0,37` và `+0,59` điểm %), mức nốt/bệnh nhân trên LUNA16 đạt `p < 0,01`, nhưng t-test mức patch **không** đạt `p < 0,05` ở cả hai bộ, và trên LIDC-IDRI mức nốt không có ý nghĩa (`p = 0,155`) còn mức bệnh nhân **đảo chiều** (`−0,19`, `p = 0,604`). Đây là bằng chứng **yếu–vừa** cho đóng góp của `AAC`, không phải mức ý nghĩa mạnh mà bài báo công bố. Do mỗi nốt trải trên ~7 lát nên kiểm định mức patch lạc quan về cỡ mẫu, và mức nốt/bệnh nhân là cách đánh giá đúng đắn hơn (chưa hiệu chỉnh đa so sánh).

### 4.4. Table 7 — Ablation khối chú ý (Dice loss)

Ghi chú: dòng `caaf_hausdorff` lấy số bài báo từ Table 5; dòng `caaf_dice` (`N1`, AAC + Dice thuần) bài báo không công bố nên cột bài báo là `—`.

| Dataset | Config | Dice ta (%) | Dice bài báo (%) | Δ (ta − bài báo) |
|---|---|---|---|---|
| LUNA16 | `baseline_resunetpp` | 81.34 ± 18.86 | 83.89 | -2.55 |
| LUNA16 | `pa_resunet` | 81.35 ± 18.97 | 82.79 | -1.44 |
| LUNA16 | `ca_resunet` | 81.10 ± 19.70 | 84.44 | -3.34 |
| LUNA16 | `pcam_dice` | 81.10 ± 19.29 | 85.96 | -4.86 |
| LUNA16 | `caaf_dice` | 81.47 ± 18.89 | — | — |
| LUNA16 | `caaf_hausdorff` | 80.99 ± 19.39 | 90.88 | -9.89 |
| LIDC-IDRI | `baseline_resunetpp` | 76.08 ± 21.22 | — | — |
| LIDC-IDRI | `pa_resunet` | 75.60 ± 22.13 | — | — |
| LIDC-IDRI | `ca_resunet` | 75.86 ± 21.88 | — | — |
| LIDC-IDRI | `pcam_dice` | 75.85 ± 21.45 | 85.37 | -9.52 |
| LIDC-IDRI | `caaf_dice` | 76.43 ± 20.91 | — | — |
| LIDC-IDRI | `caaf_hausdorff` | 75.49 ± 22.25 | 85.92 | -10.43 |

**Nhận xét.**

- Chuỗi tiến hóa của bài báo (`ResUNet++ → PA/CA → PCAM → CAAF`) **không tái lập thành đơn điệu**. Trên LUNA16 (`last`) bốn mô hình đầu nằm trong `81,10–81,35`; `caaf_dice` (`81,47`) dẫn đầu nhưng chỉ hơn `baseline` `0,13` điểm. Trên LIDC-IDRI các giá trị là `75,60–76,43`, `caaf_dice` (`76,43`) dẫn đầu.
- Dòng bài báo `PCAM 85,96 → CAAF 90,88` (`+4,92`) **bị lẫn biến** (đổi đồng thời AAC và Hausdorff); khi tách bằng `caaf_dice`, hiệu ứng của riêng `AAC` chỉ khoảng `+0,4 → +0,6` điểm % (mục 4.3).
- `caaf_hausdorff` (`80,99` / `75,49`) **thấp hơn** `caaf_dice` (`81,47` / `76,43`) ở cả hai bộ: cấu hình `[P]` với Hausdorff `λ = 1` **không** cải thiện Dice so với Dice thuần (hiệu `−0,94` điểm % ở LIDC-IDRI: `t = −2,82`, `p = 0,00489`, `reports/stats/lidc_caaf_hausdorff_s42__vs__lidc_caaf_dice_s42_dice.json`).
- Tất cả biến thể bó hẹp trong dải ~1 điểm % trên tập test độc lập bệnh nhân, trong khi `1 − train_dice_loss` ở epoch 100 đạt `0,9423–0,9552` (LUNA16) và `0,9219–0,9358` (LIDC-IDRI) cho các run không dùng Hausdorff (`train_log.csv`): khoảng cách train–test lớn, đúng với trần khái quát hóa của giao thức không augmentation. Các run Hausdorff `λ = 1` có `1 − train_dice_loss` thấp hơn (`0,8602–0,8718` LUNA16; `0,8332` LIDC-IDRI), phù hợp với hiện tượng co mặt nạ ở 4.7.

### 4.5. Dao động giữa các seed

#### LUNA16 — `caaf_hausdorff` (3 seed)

| Seed | Dice (%) | IoU (%) | Sens. (%) | Miss (%) | Spec. (%) | w1 | Dice bài báo | Δ Dice |
|---|---|---|---|---|---|---|---|---|
| 7 | 81.30 ± 19.19 | 71.85 ± 21.15 | 81.38 ± 20.70 | 18.62 ± 20.70 | 99.76 ± 0.54 | 0.212 | 90.88 | -9.58 |
| 42 | 80.99 ± 19.39 | 71.49 ± 21.49 | 80.40 ± 21.08 | 19.60 ± 21.08 | 99.75 ± 0.58 | 0.081 | 90.88 | -9.89 |
| 123 | 81.88 ± 18.78 | 72.60 ± 21.01 | 82.37 ± 19.96 | 17.63 ± 19.96 | 99.73 ± 0.73 | 0.129 | 90.88 | -9.00 |
| **mean ± std giữa các seed** | 81.39 ± 0.45 | 71.98 ± 0.57 | 81.38 ± 0.98 | 18.62 ± 0.98 | 99.75 ± 0.02 | 0.141 ± 0.066 | 90.88 | -9.49 |

#### LIDC-IDRI — `caaf_hausdorff` (1 seed)

| Seed | Dice (%) | IoU (%) | Sens. (%) | Miss (%) | Spec. (%) | w1 | Dice bài báo | Δ Dice |
|---|---|---|---|---|---|---|---|---|
| 42 | 75.49 ± 22.25 | 64.87 ± 24.14 | 74.10 ± 25.41 | 25.90 ± 25.41 | 99.73 ± 0.67 | 0.422 | 85.92 | -10.43 |
| **mean ± std giữa các seed** | 75.49 | 64.87 | 74.10 | 25.90 | 99.73 | 0.422 | 85.92 | -10.43 |

Độ lệch chuẩn **giữa 3 seed** (`0,45` điểm % Dice) nhỏ hơn rất nhiều so với khoảng cách tới bài báo (`−9,49`): khoảng chênh với bài báo **không** do nhiễu ngẫu nhiên khởi tạo. LIDC-IDRI chỉ có 1 seed.

### 4.6. Thử nghiệm độ nhạy (Phase 8C) và checkpoint `best` vs `last`

#### Run thử nghiệm độ nhạy (hậu tố `__*`, S1/S3/S4/S5)

| Dataset | Run | Run chuẩn | Hậu tố | Dice ta (%) | Dice run chuẩn | Δ so với run chuẩn | Dice bài báo | Δ (ta − bài báo) |
|---|---|---|---|---|---|---|---|---|
| LUNA16 | `baseline_resunetpp_s42__s1-slice` | `baseline_resunetpp_s42` | `s1-slice` | 86.10 ± 12.56 | 81.34 | +4.76 | 83.89 | +2.21 |
| LUNA16 | `caaf_hausdorff_s42__imp-karimi-aug-cos` | `caaf_hausdorff_s42` | `imp-karimi-aug-cos` | 83.80 ± 16.26 | 80.99 | +2.81 | 90.88 | -7.08 |
| LUNA16 | `caaf_hausdorff_s42__s1-slice` | `caaf_hausdorff_s42` | `s1-slice` | 84.11 ± 14.98 | 80.99 | +3.11 | 90.88 | -6.77 |
| LUNA16 | `caaf_hausdorff_s42__s3-karimi-sq` | `caaf_hausdorff_s42` | `s3-karimi-sq` | 81.31 ± 18.81 | 80.99 | +0.32 | 90.88 | -9.57 |
| LUNA16 | `caaf_hausdorff_s42__s3-lam-0.2` | `caaf_hausdorff_s42` | `s3-lam-0.2` | 81.83 ± 18.50 | 80.99 | +0.83 | 90.88 | -9.05 |

#### S2 — checkpoint `best` vs `last`

| Dataset | Run | Dice last | Dice best | Δ (best − last) | Dice bài báo | Δ last − bài báo | Δ best − bài báo |
|---|---|---|---|---|---|---|---|
| LIDC-IDRI | `baseline_resunetpp_s42` | 76.08 | 77.37 | +1.30 | — | — | — |
| LIDC-IDRI | `ca_resunet_s42` | 75.86 | 77.12 | +1.26 | — | — | — |
| LIDC-IDRI | `caaf_dice_s42` | 76.43 | 77.62 | +1.19 | — | — | — |
| LIDC-IDRI | `caaf_hausdorff_s42` | 75.49 | 76.16 | +0.67 | 85.92 | -10.43 | -9.76 |
| LIDC-IDRI | `caaf_laplacian_s42` | 75.97 | 77.82 | +1.85 | 85.33 | -9.36 | -7.51 |
| LIDC-IDRI | `caaf_sobel_s42` | 75.86 | 77.23 | +1.37 | 85.67 | -9.81 | -8.44 |
| LIDC-IDRI | `pa_resunet_s42` | 75.60 | 77.36 | +1.77 | — | — | — |
| LIDC-IDRI | `pcam_dice_s42` | 75.85 | 77.29 | +1.44 | 85.37 | -9.52 | -8.08 |
| LUNA16 | `baseline_resunetpp_s42` | 81.34 | 81.28 | -0.07 | 83.89 | -2.55 | -2.61 |
| LUNA16 | `baseline_resunetpp_s42__s1-slice` | 86.10 | 86.31 | +0.21 | 83.89 | +2.21 | +2.42 |
| LUNA16 | `ca_resunet_s42` | 81.10 | 82.00 | +0.89 | 84.44 | -3.34 | -2.44 |
| LUNA16 | `caaf_dice_s42` | 81.47 | 81.63 | +0.16 | — | — | — |
| LUNA16 | `caaf_hausdorff_s123` | 81.88 | 82.03 | +0.15 | 90.88 | -9.00 | -8.85 |
| LUNA16 | `caaf_hausdorff_s42` | 80.99 | 81.40 | +0.40 | 90.88 | -9.89 | -9.48 |
| LUNA16 | `caaf_hausdorff_s42__imp-karimi-aug-cos` | 83.80 | 83.62 | -0.19 | 90.88 | -7.08 | -7.26 |
| LUNA16 | `caaf_hausdorff_s42__s1-slice` | 84.11 | 84.11 | +0.00 | 90.88 | -6.77 | -6.77 |
| LUNA16 | `caaf_hausdorff_s42__s3-karimi-sq` | 81.31 | 81.64 | +0.33 | 90.88 | -9.57 | -9.24 |
| LUNA16 | `caaf_hausdorff_s42__s3-lam-0.2` | 81.83 | 82.12 | +0.29 | 90.88 | -9.05 | -8.76 |
| LUNA16 | `caaf_hausdorff_s7` | 81.30 | 81.60 | +0.30 | 90.88 | -9.58 | -9.28 |
| LUNA16 | `caaf_laplacian_s42` | 81.19 | 81.43 | +0.24 | 85.37 | -4.18 | -3.94 |
| LUNA16 | `caaf_sobel_s42` | 81.03 | 81.78 | +0.74 | 88.97 | -7.94 | -7.19 |
| LUNA16 | `pa_resunet_s42` | 81.35 | 82.05 | +0.71 | 82.79 | -1.44 | -0.74 |
| LUNA16 | `pcam_dice_s42` | 81.10 | 82.01 | +0.90 | 85.96 | -4.86 | -3.95 |
| LUNA16 | `pcam_hausdorff_s42` | 81.43 | 81.81 | +0.38 | 88.40 | -6.97 | -6.59 |
| LUNA16 | `pcam_laplacian_s42` | 80.91 | 82.10 | +1.19 | 84.14 | -3.23 | -2.04 |
| LUNA16 | `pcam_sobel_s42` | 81.46 | 82.37 | +0.91 | 87.46 | -6.00 | -5.09 |

Các run độ nhạy đã thực hiện (5 run trên LUNA16, seed 42, cùng `commit 93ea34b`: 4 run `caaf_hausdorff` và 1 run `baseline_resunetpp_s42__s1-slice`):

| Hậu tố | Thay đổi so với run chuẩn | Lệnh/`--set` tương ứng |
|---|---|---|
| `s1-slice` | **chia theo lát** (ngẫu nhiên, có rò rỉ bệnh nhân/nốt) thay vì theo bệnh nhân; áp dụng cho cả `baseline_resunetpp` | dữ liệu `data/processed_s1_slice/luna16` (`make_splits --mode slice`) |
| `s3-lam-0.2` | `λ = 0,2` | `--lambda 0.2` |
| `s3-karimi-sq` | Hausdorff dạng bình phương đối xứng `(P−G)²(D_G+D_P)` | `--set loss.hausdorff_mode=karimi_sq` |
| `imp-karimi-aug-cos` | **cải tiến đề xuất**: `karimi_sq` + augmentation D4 + `CosineAnnealingLR` | `--set loss.hausdorff_mode=karimi_sq --set train.scheduler.name=cosine --augment` |

(Tiêu đề bảng "S1/S3/S4/S5" do `src.report` sinh tự động là nhãn chung; các run thực có trong bảng chỉ là những hậu tố liệt kê ở trên.) Các thử nghiệm `S4` (AAF ở decoder), `S5` (jitter tâm) và `S6` (`plateau`) **không có trong báo cáo** và không được kết luận ở đây. `S2` (so `best` với `last`) được thực hiện cho mọi run bằng cách đánh giá lại checkpoint, không huấn luyện lại; ở bảng trên `best` luôn không thấp hơn `last` đáng kể (trong khoảng `−0,19 … +1,85` điểm %), nên chọn `last` làm checkpoint báo cáo là **thận trọng, không thiên vị**.

### 4.7. Chẩn đoán sâu: hiện tượng "co mặt nạ" của Hausdorff `bidir_soft`, vai trò dữ liệu và run cải tiến

Số liệu dưới đây lấy từ `results.json` (`summary`) trong `experiments/<ds>/<run>/eval_test_last/` (tập test, checkpoint `last`; `Pred/GT` là tỉ số diện tích dự đoán / nhãn):

| Bộ | Run | Dice theo patch (%) | Dice theo bệnh nhân (%) | Dice gộp toàn cục (%) | `Pred/GT` | FP/patch (px) | FN/patch (px) | Dự đoán rỗng (/1200) |
|---|---|---|---|---|---|---|---|---|
| LUNA16 | `baseline_resunetpp_s42` | 81,34 | 81,54 | 84,82 | 0,9586 | 15,26 | 20,19 | 4 |
| LUNA16 | `caaf_dice_s42` | 81,47 | 82,07 | 85,28 | 0,9612 | 14,89 | 19,51 | 5 |
| LUNA16 | `caaf_sobel_s42` | 81,03 | 81,24 | 85,21 | 0,9473 | 14,02 | 20,30 | 13 |
| LUNA16 | `caaf_hausdorff_s42` (`λ=1`) | 80,99 | 81,64 | 84,87 | **0,8749** | **9,45** | **24,36** | 10 |
| LUNA16 | `…__s3-lam-0.2` | 81,83 | 81,65 | 85,10 | 0,9514 | 14,43 | 20,22 | 5 |
| LUNA16 | `…__s3-karimi-sq` | 81,31 | 81,44 | 85,26 | 0,9453 | 13,82 | 20,34 | 8 |
| LUNA16 | `…__imp-karimi-aug-cos` | **83,80** | **84,23** | **87,66** | 0,9654 | 12,39 | 16,51 | **1** |
| LIDC-IDRI | `caaf_dice_s42` | 76,43 | 78,10 | 79,20 | 0,8250 | 13,45 | 36,47 | 4 |
| LIDC-IDRI | `caaf_hausdorff_s42` (`λ=1`) | 75,49 | 78,25 | 78,50 | **0,7747** | **10,28** | **39,90** | 11 |

Diễn giải:

1. **Co mặt nạ (*under-segmentation*) của `bidir_soft` ở `λ = 1`.** `caaf_hausdorff` cho `Pred/GT = 0,8749` (LUNA16) và `0,7747` (LIDC-IDRI), FP/patch thấp nhất nhưng FN/patch cao nhất — khớp với cơ chế giải tích ở `N2`/Mục 3: lực đẩy xuống pixel ngoài biên GT vẫn tồn tại khi xác suất vượt ngưỡng `0,5`, còn lực kéo FN tắt ngay khi `D_P` triệt tiêu. Điều này giải thích Miss rate cao và Specificity cao ở Table 5.
2. **Sửa bằng `λ = 0,2` hoặc `karimi_sq`** khôi phục `Pred/GT` về `0,9514` / `0,9453`, và Dice lên `81,83` / `81,31` (`+0,83` / `+0,32` so với `80,99`). **Cần thận trọng thống kê**: với `λ = 0,2`, t-test cặp mức patch cho `p = 0,0027` (`t = +3,01`), nhưng ở mức nốt `Δ = +0,46`, `p = 0,23` và mức bệnh nhân `Δ = +0,01`, `p = 0,977` (tính lại từ `per_patch_metrics.csv`): **cải thiện không bền vững khi gộp cụm**. Với `karimi_sq`, `t = +1,20`, `p = 0,229` (mức patch). Vì vậy `S3` chứng minh được *cơ chế co mặt nạ*, nhưng **không** chứng minh được một cải thiện Dice có ý nghĩa.
3. **Run cải tiến `imp-karimi-aug-cos`** (kết hợp ba thay đổi — `karimi_sq`, augmentation D4, `cosine` — nên **không phân tách được** đóng góp từng thành phần): Dice `83,80 ± 16,26 %`, tăng `+2,81` so với `caaf_hausdorff_s42` và `+2,46` so với `baseline_resunetpp_s42`; trọng số `AAC = 0,239 / 0,761`; dự đoán rỗng `1/1200`. Ý nghĩa thống kê (tính lại từ `per_patch_metrics.csv`; patch ở `reports/stats/*.json`):

| So với | Mức patch (`n=1200`) | Mức nốt (`n=168`) | Mức bệnh nhân (`n=94`) |
|---|---|---|---|
| `caaf_hausdorff_s42` | `Δ=+2,81`; `t=+8,11`; `p=1,27e-15`; Wilcoxon `p=8,18e-18` | `+2,33`; `t=+4,32`; `p=2,71e-05` | `+2,59`; `t=+3,22`; `p=0,00178` |
| `baseline_resunetpp_s42` | `Δ=+2,46`; `t=+7,62`; `p=5,31e-14`; Wilcoxon `p=1,21e-18` | `+2,27`; `t=+4,18`; `p=4,69e-05` | `+2,69`; `t=+3,13`; `p=0,00235` |

   Lưu ý: đây là **cấu hình hậu nghiệm** (đề xuất sau khi quan sát kết quả trên tập test của chính giao thức); chưa có tập kiểm chứng ngoài, và không dùng cho bảng chính.
4. **Vai trò của giao thức dữ liệu (`S1`).** Với chia **theo lát** (có rò rỉ bệnh nhân), `baseline_resunetpp` nhảy từ `81,34` lên `86,10 ± 12,56` (`+4,76`), `caaf_hausdorff` từ `80,99` lên `84,11 ± 14,98` (`+3,11`) và `std` giữa patch co từ `18,86` xuống `12,56` (baseline); Dice gộp toàn cục của baseline đạt `90,07 %` (`results.json`; tập test S1 gồm 461 bệnh nhân vì chia theo lát). Điều này **phù hợp** với giả thuyết rằng một phần đáng kể của khoảng chênh với bài báo đến từ khác biệt giao thức (bài báo không nói chia theo bệnh nhân), nhưng **không chứng minh** bài báo đã rò rỉ dữ liệu — vì bài báo còn khác về số mẫu (`N1`) và các chi tiết huấn luyện.

### 4.8. Số tham số & tài nguyên

Đo bằng `10_colab_train.ipynb` — `commit 4cc805f`, GPU **Tesla T4**, PyTorch 2.14.1+cu130 (các run huấn luyện chính chạy trên `L4`).

| Biến thể | Config | Số tham số | Tham số AAC | VRAM đỉnh batch 16 (GB) | AMP |
|---|---|---|---|---|---|
| ResUNet++ (SE) | `baseline_resunetpp` | 6,432,800 | 0 | 0.44 | False |
| PA | `pa_resunet` | 6,648,095 | 0 | 5.13 | False |
| CA | `ca_resunet` | 6,620,935 | 0 | 0.53 | False |
| PCAM tĩnh 0.5/0.5 | `pcam_dice` | 6,648,098 | 0 | 5.13 | False |
| CAAF (AAC thích nghi) | `caaf_hausdorff` | 6,651,732 | 3,634 | 5.13 | False |

#### Tốc độ Hausdorff EDT (batch 16, `caaf_hausdorff`)

- Một bước train đầy đủ: **181.5 ms**; riêng `BoundaryAwareLoss` (gồm EDT trên CPU): **7.8 ms** = **4.3%**.
- ≤ 30% → không cần tối ưu EDT.

`AAC` chỉ tốn `3.634` tham số; chi phí tính toán nằm ở `PAM` với ma trận `4096 × 4096` ở độ phân giải `64×64` (mô hình có PAM chậm ~4–5 lần so với SE-baseline trên GPU `L4`).

### 4.9. Đối chiếu bốn tiêu chí định tính của bài báo

| # | Tiêu chí của bài báo | Kết quả tái lập | Phán quyết |
|---|---|---|---|
| 1 | Thứ tự `Hausdorff > Sobel > Laplacian` (Table 5), Miss rate thấp nhất ở Hausdorff | Thứ tự **không** giữ; Hausdorff `λ = 1` có Miss rate **cao nhất** (co mặt nạ) | **Không tái lập**; có giải thích cơ chế (`N2`) |
| 2 | `AAC` thắng `PCAM` tĩnh ở cả 3 loss, `t > 0`, `p < 0,05` (Table 6) | `p = 0,0611; 0,249; 0,084` (LUNA16, patch); `caaf_dice` vs `pcam_dice`: ưu thế nhỏ, LUNA16 `p<0,01` ở mức nốt/BN nhưng `p=0,126` mức patch; LIDC-IDRI không có ý nghĩa ở mọi mức | **Không tái lập** ở mức ý nghĩa của bài báo; **xu hướng** ủng hộ AAC rất nhẹ |
| 3 | Ablation tăng dần `ResUNet++ → PA/CA → PCAM → CAAF` (Table 7) | Bó hẹp trong ~1 điểm %; `caaf_dice` cao nhất nhưng không đơn điệu; bước nhảy `+4,92` bị lẫn biến | **Không tái lập** về độ lớn; `caaf_dice` cao nhất ở cả 2 bộ |
| 4 | `w2 (CA) > w1 (PA)` và LUNA16 > LIDC-IDRI | **14/14** run `CAAF` (adaptive) trong `results.json` có `mean_w2 > mean_w1`. Chênh LUNA16–LIDC-IDRI theo Dice `last`: Sobel `5,17`, Laplacian `5,22`, Hausdorff `5,50` điểm % (bài báo: `3,30`, `0,04`, `4,96`) | **Tái lập** (chiều); độ lớn chênh ~5 điểm % ổn định, lớn hơn bài báo |

### 4.10. Hình ảnh (thư mục [`reports/figures/`](reports/figures/))

45 hình đã được kiểm toán trực quan (`Gemini 4 Carbon`, 2026-12-07): `Figure 2` (đường cong loss/Dice), `Figure 3` (dotplot phân bố Dice theo patch), phân bố trọng số `AAC`, bản đồ sai khác `diffmap` và `Grad-CAM` ở ba tầng `aaf1, aaf2, aaf3` trên 6 ca đại diện mỗi bộ.

| Figure 2 — đường cong loss/Dice, `Hausdorff` | Figure 3 — dotplot LUNA16 `caaf_hausdorff` |
|---|---|
| ![Figure 2 Hausdorff](reports/figures/fig2_loss_dice_hausdorff.png) | ![Figure 3 LUNA16](reports/figures/fig3_dotplot_luna16_caaf_hausdorff_s42_test_last.png) |

| Phân bố trọng số AAC — LUNA16 `caaf_sobel` | Bản đồ sai khác — LUNA16 `caaf_hausdorff` |
|---|---|
| ![weights](reports/figures/weights_luna16_caaf_sobel_s42_test_last.png) | ![diffmap](reports/figures/diffmap_luna16_caaf_hausdorff_s42_test_last.png) |

Danh sách đầy đủ: `fig2_loss_dice_{sobel,laplacian,hausdorff}.png`, `fig3_dotplot_*`, `weights_*`, `diffmap_*`, `gradcam_*_aaf{1,2,3}_*`. Bản phân tích định tính chi tiết: [`reports/thesis_synthesis.md`](reports/thesis_synthesis.md).

---

## 5. Hướng dẫn tái lập đầu-cuối

### 5.0. Kiến trúc vận hành Hybrid

| Thành phần | Vai trò |
|---|---|
| **Máy Local Windows** (`uv`, CPython `3.12.10`, SSD `E:\`) | Viết mã, kiểm thử không cần torch, **Phase 1 (lập chỉ mục) và Phase 5 (tiền xử lý, chia tập, đóng gói `.h5`)**; đọc dữ liệu thô từ HDD `D:\`, ghi kết quả sang `E:\` (0 Compute Unit) |
| **GitHub** (`main`) | Kênh đưa mã nguồn lên Colab (token trong Colab Secrets `GH_TOKEN`) |
| **Google Drive** | Điểm bàn giao sang Colab; chứa dữ liệu thô, `data/processed`, `experiments/`, `reports/` |
| **Google Colab Pro, GPU `L4` (Standard RAM)** | Huấn luyện, đánh giá, thống kê/hình ảnh (notebook `10`, `11`, `12`) |

> **Lưu ý:** `data/`, `experiments/` ở máy Local có thể trống hoặc chỉ là bản sao một phần; kết quả huấn luyện nằm trên Drive. Không tải toàn bộ dữ liệu thô (~233 GB) về máy khác. Torch **không** cài ở Local: các test cần torch sẽ tự bỏ qua và được xác nhận trên Colab.

### 5.1. Chuẩn bị môi trường Local (`uv`)

```powershell
uv venv --python 3.12.10
uv pip install -r requirements-local.txt
uv run pytest -q                      # test cần torch tự bỏ qua ở máy không có torch
```

Mọi lệnh Python đều chạy qua `uv run` (không dùng `python`/`pytest` trần). Khi in tiếng Việt ra console Windows dùng `uv run python -X utf8 ...`.

### 5.2. Luồng Local — Phase 1 & Phase 5 (`D:\` → `E:\`)

Cấu trúc dữ liệu thô mong đợi: `D:\...\DATASET\LIDC-IDRI` (DICOM + DICOM-SEG, 1.018 scan) và `D:\...\DATASET\LUNA16` (`.mhd` + `annotations.csv`, 888 scan). Tham số `--raw-dir/--out-dir/--index-dir` ghi đè đường dẫn Colab mặc định trong `configs/data.yaml`.

```powershell
# Phase 1 — lập chỉ mục (chỉ đọc header DICOM)
uv run python -m src.data.build_index --lidc-dir "D:\...\DATASET\LIDC-IDRI" --luna16-dir "D:\...\DATASET\LUNA16" --out-dir data/index

# Phase 5A — LUNA16: chạy thử 5 scan rồi chạy đầy đủ
uv run python -m src.data.preprocess_luna16 --raw-dir "D:\...\DATASET\LUNA16" --lidc-dir "D:\...\DATASET\LIDC-IDRI" --index-dir data/index --out-dir data/interim/luna16 --workers 2 --limit 5
uv run python -m src.data.preprocess_luna16 --raw-dir "D:\...\DATASET\LUNA16" --lidc-dir "D:\...\DATASET\LIDC-IDRI" --index-dir data/index --out-dir data/interim/luna16 --workers 2
uv run python -m src.data.make_splits --index data/interim/luna16/patches.csv --out data/splits/luna16.json
uv run python -m src.data.pack_h5 --interim-dir data/interim/luna16 --splits data/splits/luna16.json --out-dir data/processed/luna16

# Phase 5B — LIDC-IDRI
uv run python -m src.data.preprocess_lidc --raw-dir "D:\...\DATASET\LIDC-IDRI" --index-dir data/index --out-dir data/interim/lidc --workers 2
uv run python -m src.data.make_splits --index data/interim/lidc/patches.csv --out data/splits/lidc.json
uv run python -m src.data.pack_h5 --interim-dir data/interim/lidc --splits data/splits/lidc.json --out-dir data/processed/lidc
```

Ghi chú: `--workers 2` tránh giật đầu đọc HDD; `preprocess_*` có đánh dấu `_DONE` theo scan nên chạy lại sẽ tiếp tục; `pack_h5` kiểm tra SHA-256 (`manifest.json`). Kiểm tra tại cổng: số patch `train/val/test/dropped` và `patient_overlap = 0` như Mục 2. Sau đó tải `data/processed/{luna16,lidc}/` (~190 MB tổng) và `data/index`, `data/interim` lên Drive. Phương án dự phòng: notebook `00`/`01` làm lại Phase 1/5 ngay trên Colab.

### 5.3. Luồng Colab — 5 notebook

Mỗi notebook có **cell tham số đầu tiên** phơi bày 100 % cờ CLI của script tương ứng (hợp đồng được kiểm thử tự động bởi `tests/test_notebooks_contract.py`); đầu mỗi notebook clone/pull repo và mount Drive (`DRIVE_ROOT = /content/drive/MyDrive/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/MV_CAAFNet`).

| Notebook | Nội dung | GPU |
|---|---|---|
| `00_colab_data_survey.ipynb` | Phase 1: khảo sát & lập chỉ mục (dự phòng nếu không chạy Local) | Không |
| `01_colab_preprocess.ipynb` | Phase 5: tiền xử lý/chia tập/đóng gói (dự phòng) | Không |
| `10_colab_train.ipynb` | pytest có torch, đo `model_params`, smoke test, `--overfit-steps`, **huấn luyện hàng đợi `RUN_QUEUE`** | `L4` |
| `11_colab_evaluate.ipynb` | đánh giá `test` cho `"ALL"` run, `CKPTS = ["last", "best"]` | `L4` |
| `12_colab_stats_figures.ipynb` | `stats_test`, `report`, Figure 2/3, `diffmap`, Grad-CAM, `weights` | `L4` |

Các lệnh tương đương mà notebook gọi (chạy từ gốc repo trên Colab):

```bash
# 1) Kiểm thử trước khi tốn Compute Unit (trên GPU)
python -m pytest -q
python -m src.train --config configs/caaf_hausdorff.yaml --dataset luna16 --data-dir <processed> --out-dir <experiments> --max-batches 2 --epochs 2   # smoke test
python -m src.train --config configs/caaf_hausdorff.yaml --dataset luna16 --data-dir <processed> --out-dir <experiments> --overfit-steps 150           # phải đạt Dice > 95 %

# 2) Huấn luyện (mỗi run 100 epoch; có thể --resume)
python -m src.train --config configs/caaf_hausdorff.yaml --dataset luna16 --data-dir <processed>/luna16 --out-dir <experiments>
#   Biến thể độ nhạy: thêm --lambda 0.2 | --set loss.hausdorff_mode=karimi_sq | --augment | --set train.scheduler.name=cosine | --run-name <tên>

# 3) Đánh giá
python -m src.evaluate --run-dir <experiments>/luna16/caaf_hausdorff_s42 --ckpt last --split test
python -m src.evaluate --run-dir <experiments>/luna16/caaf_hausdorff_s42 --ckpt best --split test

# 4) Kiểm định thống kê, bảng & hình
python -m src.stats_test --a <A>/eval_test_last/per_patch_metrics.csv --b <B>/eval_test_last/per_patch_metrics.csv --out <json>
python -m src.report --exp-root <experiments> --out-dir reports --ckpt last --seed 42
python -m src.visualize --run-dirs <run_dir> --kind {loss,dotplot,diffmap,gradcam,weights}
```

**Ma trận run đã thực hiện.** LUNA16 (13 run chuẩn): 11 config × seed 42 = `baseline_resunetpp, pa_resunet, ca_resunet, pcam_{dice,sobel,laplacian,hausdorff}, caaf_{dice,sobel,laplacian,hausdorff}`, cộng `caaf_hausdorff_s7` và `caaf_hausdorff_s123`. LIDC-IDRI (8 run): `baseline_resunetpp, pa_resunet, ca_resunet, pcam_dice, caaf_{dice,sobel,laplacian,hausdorff}` (seed 42). Cộng 5 run độ nhạy ở Mục 4.6. Thời gian tham khảo trên `L4`: ~11 s/epoch với SE-baseline và ~50 s/epoch với mô hình có PAM (~84 phút cho 100 epoch).

**Quy tắc để kết quả so sánh được:** mọi run trong cùng một cổng dùng **cùng một `commit`** (tag `v3.3-phase8-freeze`); không sửa `src/models`, `src/losses`, `src/data`, `src/train.py`, `src/evaluate.py`, `src/metrics.py`, `configs/` khi đang chạy Phase 8; không tinh chỉnh cấu hình theo kết quả test.

### 5.4. Tái sinh bảng/hình chỉ từ CSV/JSON (không cần GPU)

`src.stats_test`, `src.report`, `src.visualize` chỉ đọc CSV/JSON/`.npz` đã sinh, nên có thể chạy lại ở Local khi sao chép các thư mục run về `experiments/<ds>/<run>/`. `data/processed/luna16/{train,val,test}.h5` ở Local cho phép tính lại các kiểm tra rò rỉ/chỉ số mà không cần GPU.

### 5.5. Kiểm thử

```powershell
uv run pytest -q                                              # toàn bộ (test cần torch tự bỏ qua ở Local)
uv run pytest tests/test_config.py tests/test_ct_utils.py     # nhóm có ý nghĩa ở Local
uv run pytest tests/test_losses.py -k hausdorff               # một tập con
```

---

## 6. Hạn chế, trung thực khoa học & tài liệu tham khảo

**Hạn chế.**

1. **Không tái lập con số tuyệt đối** của bài báo; khoảng chênh `−1,44 … −10,43` điểm % (Table 5/7) và các giá trị `t`, `p` của Table 6. Khóa luận không khẳng định bài báo sai; chỉ báo cáo rằng dưới giao thức *patient-level* công khai, không nhân bản patch, không đạt được các con số đó.
2. **Một seed cho hầu hết run** (3 seed chỉ cho `caaf_hausdorff` trên LUNA16); LIDC-IDRI chỉ 1 seed; chưa hiệu chỉnh đa so sánh cho các kiểm định.
3. **Kiểm định ở mức patch lạc quan** vì các patch cùng nốt tương quan; ưu tiên số liệu mức nốt/bệnh nhân khi kết luận về chênh lệch.
4. **Cấu hình cải tiến `imp-karimi-aug-cos`** là hậu nghiệm, đồng thời đổi ba yếu tố (mất khả năng quy kết), và chưa kiểm chứng trên tập ngoài; **thử nghiệm `S4/S5/S6` chưa thực hiện**.
5. **LIDC-IDRI** thiếu các run `pcam_{sobel,laplacian,hausdorff}` nên không có Table 6 cho bộ này.
6. **MEF-PN35** không có dữ liệu; mọi kết luận lâm sàng của bài báo nằm ngoài phạm vi kiểm chứng (Mục 3.4).
7. `w` và `γ` không độc lập định danh; tương quan theo patch giữa `w1` và diện tích nốt gần `0`, nên không nên diễn giải `AAC` như cơ chế điều phối theo kích thước nốt.

**Trạng thái kiểm toán.** Tệp này do tác giả `README` (`Claude Sonnet 5.5`) soạn từ dữ liệu thực tế; **`Claude Opus 5.5` đã đối soát số học độc lập và ký cổng `CP-9` ngày 2026-12-07** (xem `docs/PLANNING/PLAN.md`, mục `9.4`): mọi bảng khớp nguyên văn `reports/*.md`, số trong lời bình được tính lại từ `results.json` / `per_patch_metrics.csv`. Khi có khác biệt với `reports/thesis_synthesis.md`, số trong README là chuẩn.

**Tài liệu tham khảo chính.**

- Bài báo gốc: *CAAF-ResUNet* — **Medicina 2025, 61, 1126** (`docs/PDF/medicina-61-01126.pdf`; bản Markdown ở `docs/MARKDOWN/`).
- Lai, K.D.; Le, T.H.; Nguyen, T.T. *PCAM-ResUNet*. **VNU J. Sci. 2025, 41(1), 1–29** (bài tiền nhiệm, tham khảo [12] của bài báo).
- Armato, S.G. et al. *The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI)*. **Med. Phys. 2011** (tham khảo [13]).
- Jha, D. et al. *ResUNet++* (tham khảo [11]); Fu, J. et al. *Dual Attention Network (DANet)*; Karimi, D.; Salcudean, S.E. *Reducing the Hausdorff Distance in Medical Image Segmentation with CNNs*.
- Sổ đăng ký điểm mù: [`docs/PLANNING/OPEN_ISSUES.md`](docs/PLANNING/OPEN_ISSUES.md); đặc tả: [`docs/PLANNING/SPECS.md`](docs/PLANNING/SPECS.md); kế hoạch & cổng kiểm soát: [`docs/PLANNING/PLAN.md`](docs/PLANNING/PLAN.md).
