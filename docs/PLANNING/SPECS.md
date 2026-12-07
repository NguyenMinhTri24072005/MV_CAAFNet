# SPECS — Đặc tả Kỹ thuật Phục dựng CAAF-ResUNet (v3.0 — Theo từng Phase & Cổng Kiểm soát)

| Mục | Giá trị |
|---|---|
| Bài báo gốc | *CAAF-ResUNet: Adaptive Attention Fusion with Boundary-Aware Loss for Lung Nodule Segmentation*, Medicina 2025, 61, 1126 |
| Bài báo tiền nhiệm đối chiếu | *ResUNet Model Enhanced with Multiple Attention Mechanisms for Effective Pulmonary Nodule Segmentation in CT Images* (Lai, Le, Nguyen — VNU J. Sci. 2025, 41(1), 1–29, Tài liệu tham khảo [12]) |
| Nguồn tham khảo nội bộ | `docs/PDF/medicina-61-01126.pdf`, `docs/MARKDOWN/caaf_resunet_markdown/paper.md`, `caaf_unet_architecture.md`, `configs/paths.yaml` |
| Lộ trình & Sổ điểm mù | `docs/PLANNING/PLAN.md` (**v3.3** — kèm Checklist `[ ]`/`[x]` do Model Review ký nhận, 12 Prompt chuẩn & phân vai `Gemini 4` / `Claude 5.5`) & `docs/PLANNING/OPEN_ISSUES.md` (**v3.0**, gồm `A*–G*` và **`N1–N9`**) |
| Phiên bản | **v3.2 — 2026-11-30** (chuẩn hóa trình quản lý môi trường **`uv 0.13.9`** trên Local SSD `E:`; cập nhật kiến trúc Hybrid HDD `D:` (>270 GB trống) → SSD `E:` (>70 GB trống, tổng đỉnh dự án ~4,4 GB) + Colab GPU `L4/T4`, chuẩn hóa `tqdm + ETA`, lấp đầy 9 điểm mù `N1–N9`, bổ sung `caaf_dice.yaml`, quy trình kiểm định chéo `Claude Opus 5.5 / Claude Sonnet 5.5 / Gemini 4 Carbon / Gemini 4 Neon / Gemini 4 Hydrogen / Sinh viên`) |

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

---

## Phụ lục B — Đặc tả 5 Notebook Colab Pro (`notebooks/`, đủ 100% tham số CLI)

Mọi notebook đều tự đủ; **cell đầu tiên luôn là cell tham số** chứa 100% tham số CLI của Phụ lục A. Khuyến nghị chọn Runtime: **`L4 GPU` (Standard RAM)** hoặc **`T4 GPU` (Standard RAM, bật `AMP = True`)** cho các notebook `10, 11, 12` để tối ưu ngân sách 160 Compute Units.

| Notebook | Runtime khuyến nghị | Script gọi | Mục đích |
|---|---|---|---|
| `00_colab_data_survey.ipynb` | Local CLI *(hoặc Colab CPU)* | `src.data.build_index` + khảo sát | Lập `data/index/`, kiểm tra 1.018 scan LIDC & 888 scan / 1.186 nốt LUNA16, vẽ chồng 5 scan, chốt `configs/data.yaml` |
| `01_colab_preprocess.ipynb` | Local CLI *(hoặc Colab CPU)* | `preprocess_lidc`, `preprocess_luna16`, `make_splits`, `pack_h5` | Tiền xử lý (resume theo `_DONE`), chia tập `patient` 0% rò rỉ, đóng gói `.h5` + SHA-256 + vẽ lưới 32 patch |
| `10_colab_train.ipynb` | **Colab GPU `L4` / `T4`** (Standard RAM) | `pytest`, `src.train` | Chạy `pytest` đầy đủ, đo tham số/VRAM/EDT, smoke test 11 configs, `--overfit-steps`, train đơn lẻ hoặc `RUN_QUEUE`, `--resume` |
| `11_colab_evaluate.ipynb` | **Colab GPU `T4` / `L4`** (Standard RAM) | `src.evaluate` | Đánh giá 1, nhiều run hoặc `"ALL"`, lặp qua `CKPTS` (`["last", "best"]`) |
| `12_colab_stats_figures.ipynb` | **Colab GPU `T4` / `L4`** (Standard RAM) | `src.report`, `src.stats_test`, `src.visualize` | Sinh bảng Markdown (kể cả `sensitivity.md`), kiểm định t-test + Wilcoxon (chặn cặp khác tập dữ liệu / khác tập test S1), lọc ứng viên C1–C5 **riêng từng nhóm** `luna16` / `lidc` / `luna16_s1` (176 `patch_id` trùng tên giữa test LUNA16 và LIDC), vẽ `dotplot`, `diffmap`, `gradcam`, `weights` theo nhóm với đúng `.h5` (`processed` hoặc `processed_s1_slice`) và Figure 2 gộp LUNA16 + LIDC bằng **một** lệnh `--kind loss` (`VIZ_LOSS_RUN_DIRS`) — một lần *Run all* |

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

#### 4. `11_colab_evaluate.ipynb` (Colab GPU — đủ 100% 8 CLI arg của `src.evaluate`)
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
```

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

---

## Phụ lục C — Tổng hợp Kiểm thử Tự động (`tests/`) & Ma trận Truy vết

| Giai đoạn | Tệp kiểm thử | Nội dung kiểm chứng bắt buộc |
|---|---|---|
| P2 / P0B | `test_config.py` | Merge `base` + config con; `--set` đúng kiểu; khóa lạ $\to$ `KeyError`; `make_run_name` tất định; kiểm tra `format_eta` & `progress_iter` |
| P0B / P6 | `test_notebooks_contract.py` | Hợp đồng 3 chiều AST `build_parser()` ↔ Cell 1 của 5 Notebooks ↔ `SPECS.md` Phụ lục A & B; chống lộ secret / `pylidc` |
| P3 / P0B | `test_shapes.py` | Đủ **11 config** (gồm `caaf_dice.yaml`), `shortcut_kernel ∈ {1, 3}`, `att_sigmoid ∈ {False, True}`, shape mọi tầng §3.6 |
| P3 | `test_aac.py`, `test_aaf_modes.py` | `w.shape == (B, 2)`, `sum == 1`, tách biệt tham số giữa `se / pa / ca / static / adaptive` |
| P3 / P4 | `test_grad_flow.py` | Gradient khác 0 cho mọi loss, đạo hàm chiều FN âm chặt của `bidir_soft` (**`N2`**), kiểm tra không bão hòa `CAM` ở `64×64` (`C14`) |
| P4 | `test_edt.py`, `test_losses.py`, `test_metrics.py` | Kiểm chứng bằng tay ca dịch 1 pixel, dự đoán rỗng `empty_value = 90.51`, `Miss Rate = 1 - Sensitivity`, thang `[0,1]` vs `%` |
| P5 / P0B | `test_ct_utils.py`, `test_data.py` | Không sửa mảng tại chỗ; `center_mode ∈ {"3d", "2d"}` (**`N6`**); `drop_last` khi `N % B == 1` (**`N8`**); 0% rò rỉ bệnh nhân; SHA-256 `manifest.json` |
| P6 / P9 | `test_report_stats.py`, `test_e2e_pipeline.py` | Kiểm thử tích hợp đầu-cuối từ `make_splits → pack_h5 → train (steplr/plateau) → resume → evaluate → stats_test → report → visualize` |
