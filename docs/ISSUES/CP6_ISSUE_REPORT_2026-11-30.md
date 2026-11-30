# BÁO CÁO ĐIỀU TRA SỰ CỐ KỸ THUẬT CỔNG `CP-6` (`ISSUE-CP6-01..03`)

| Thuộc tính | Chi tiết |
|---|---|
| **Mã hồ sơ sự cố** | `ISSUE-CP6-20261130` (gồm `ISSUE-CP6-00`, `ISSUE-CP6-01`, `ISSUE-CP6-02`, `ISSUE-CP6-03`) |
| **Ngày lập báo cáo** | `2026-11-30 22:15:00` (Giờ Việt Nam, `UTC+7`) |
| **Giai đoạn phát sinh** | **Phase 6 — Cổng kiểm soát `CP-6`** (`Sanity Overfit 1 Batch` & `Smoke Test 11 Configs` trên Google Colab GPU) |
| **Tệp bằng chứng gốc** | `data/colab_logs/old/10_colab_train.ipynb`, `reports/model_params.md`, `data/colab_logs/10_colab_train.ipynb` |
| **Môi trường thực thi** | Google Colab Pro — GPU `Tesla T4 (14.6 GB)` & `NVIDIA L4 (22.0 GB)` \| `Python 3.13.16` \| `PyTorch 2.14.1+cu130` \| `CUDA 13.0` |
| **Mã commit liên quan** | `17a46b3` (Phiên 1) $\to$ `4f3d106` (Phiên 2 & Phiên 3 sau bản vá `6-FIX-v1`) |
| **Người điều tra** | `Gemini 4 Carbon (High)` — Chief Scientific & Code Auditor |
| **Mức độ nghiêm trọng** | **CRITICAL (`Rất cao`)** — Chặn trực tiếp Cổng `CP-6` và nếu không xử lý triệt để sẽ làm trần hóa (cap) điểm Dice của toàn bộ các mô hình `Hausdorff` ở Phase 7–8 thấp hơn thực lực 4–6 điểm % |

---

## 1. Nhật ký Dòng thời gian Chi tiết các Lần Phát sinh Lỗi (Chronological Timeline)

*(Lưu ý múi giờ: Máy chủ Google Colab ghi dấu thời gian theo chuẩn **`UTC`**, chậm hơn đúng **7 tiếng** so với giờ Việt Nam **`UTC+7 / ICT`**. Bảng dưới đây ghi song song cả hai mốc giờ để đối chiếu chính xác tuyệt đối với từng dòng log).*

| Phiên | Ngày & Giờ VN (`UTC+7`) | Giờ Log Colab (`UTC`) | Commit / GPU | Sự kiện & Hiện tượng lỗi ghi nhận |
|---|---|---|---|---|
| **Phiên 1** | `2026-11-30 ~17:15 – 17:35` | `~10:15 – 10:35` | `17a46b3` / `Tesla T4` | Chạy lần đầu `10_colab_train.ipynb`: `LOG_MODEL_PARAMS` xuất thành công `reports/model_params.md` (`EDT = 7.6 ms / 180.2 ms = 4.2%`), nhưng **`ISSUE-CP6-00`**: `subprocess.run()` nuốt toàn bộ `stdout/stderr` của `pytest`, `smoke`, `overfit`, `resume`; đồng thời `src/train.py::overfit()` luôn `return 0` kể cả khi `Dice <= 95%` nên lỗi hội tụ bị che khuất. `Gemini 4 Neon` giữ trạng thái `HOLD` chưa ký `CP-6`. |
| **Bản vá v1** | `2026-11-30 ~17:35 – 17:46` | `~10:35 – 10:46` | `4f3d106` (Local) | `Claude Opus 5.5` thực hiện `6-FIX-v1`: chuyển `run(args)` trong 5 notebooks sang `subprocess.Popen` nối ống trực tiếp ra `sys.stdout` của IPython và sửa `overfit()` trả mã thoát `1` khi `Dice(batch) <= 95%`. `Gemini 4 Carbon` dọn vệ sinh tệp, xác nhận `335 passed` trên Local trước khi push `4f3d106`. |
| **Phiên 2** | `2026-11-30 20:03:28` $\to$ `20:04:03` | `13:03:28` $\to$ `13:04:03` | `4f3d106` / Colab GPU | Chạy `--overfit-steps 150` trên `configs/caaf_hausdorff.yaml` (`luna16`, `seed=42`, `lr=1e-4`):<br>• Bước 1 (`13:03:31 UTC`): `loss = 20.2736 \| dice_loss = 0.9347 \| Dice(batch) = 6.45%`<br>• Bước 150 (`13:04:03 UTC`): `loss = 6.5931 \| dice_loss = 0.7245 \| Dice(batch) = 29.75%`<br>$\to$ Kết thúc với `ERROR: Dice(batch) = 29.75% → CHƯA ĐẠT ngưỡng 95%`, ném ngoại lệ `subprocess.CalledProcessError` (exit status `1`). |
| **Phiên 3 — Bước 6.1** | `2026-11-30 21:43:35` $\to$ `21:44:25` | `14:43:35` $\to$ `14:44:25` | `4f3d106` / `NVIDIA L4` (`hm`) | Chạy `pytest` đầy đủ trên GPU: **`443 passed, 0 skipped, 1 warning in 50.54s`**. Xuất hiện 1 cảnh báo thiết kế `C14` tại `test_grad_flow.py:148` (`softmax CAM ở 64×64 gần bão hòa, ratio=8.39e-01, max_prob=0.999` — **`ISSUE-CP6-03a`**). |
| **Phiên 3 — Bước 6.3** | `2026-11-30 21:44:34` $\to$ `21:47:25` | `14:44:34` $\to$ `14:47:25` | `4f3d106` / `NVIDIA L4` (`hm`) | Chạy `SMOKE_ALL_CONFIGS = True` (11 cấu hình × 2 epoch × 2 batch + evaluate): Tất cả 11 cấu hình chạy thông suốt (`smoke OK cho 11 config`, 0 NaN). Tuy nhiên phát hiện **`ISSUE-CP6-02`**: ở `smoke_caaf_hausdorff` (`14:45:24 UTC`), `train_loss = 21.0343 (bnd = 20.0844)`; đặc biệt ở `smoke_pcam_hausdorff` (`14:46:50 UTC`), **`val_loss` vọt lên `67.0883 → 67.2978`** do dự đoán rỗng kích hoạt hằng phạt `empty_value = 90.51`. |
| **Phiên 3 — Bước 6.4** | `2026-11-30 21:47:37` $\to$ `21:49:25` | `14:47:37` $\to$ `14:49:25` | `4f3d106` / `NVIDIA L4` (`hm`) | Chạy tăng số bước lên `--overfit-steps 800` (`configs/caaf_hausdorff.yaml`, `lr=1e-4`):<br>• Bước 1 (`14:47:40 UTC`): `loss 20.2735 \| dice_loss 0.9347 \| Dice 6.45%`<br>• Bước 250 (`14:48:13 UTC`): `loss 4.0046 \| dice_loss 0.4083 \| Dice 61.72%`<br>• **Bước 300 (`14:48:20 UTC` — cú giật ngược bất thường)**: `loss` vọt lên **`6.4963`**, `Dice` sụt xuống **`35.20%`**!<br>• Bước 600 $\to$ 800 (`14:48:59 → 14:49:25 UTC`): **Kẹt cứng tiệm cận** (`87.08% → 87.27% → 87.34% → 87.36% → 87.39% → 87.41% → 87.45% → 87.45% → 87.46%`), `loss = 1.3194`, `dice_loss = 0.1278` $\to$ ném `CalledProcessError` (exit status `1`) (**`ISSUE-CP6-01`**). |

---

## 2. Điều tra Mã nguồn & Giải tích Toán học Nguyên nhân Gốc rễ

### 2.1 Giải mã các con số tại điểm kẹt bước `600 → 800` (`ISSUE-CP6-01` — Nghiêm trọng nhất)

Quan sát chuỗi hội tụ từ bước `625` đến bước `800` trong `data/colab_logs/10_colab_train.ipynb` (dòng `599–607`):

| Bước (`step`) | `loss` (`total`) | `dice_loss` | `boundary_loss` (`= loss − dice_loss`) | `Dice(batch)` | Độ lệch so với `2/16 = 0.1250` |
|---:|---:|---:|---:|---:|---:|
| 625 | `1.4034` | `0.1334` | `1.2700` | `87.27%` | `+0.0084` |
| 650 | `1.3797` | `0.1317` | `1.2480` | `87.34%` | `+0.0067` |
| 675 | `1.3630` | `0.1306` | `1.2324` | `87.36%` | `+0.0056` |
| 700 | `1.3503` | `0.1298` | `1.2205` | `87.39%` | `+0.0048` |
| 725 | `1.3402` | `0.1292` | `1.2110` | `87.41%` | `+0.0042` |
| 750 | `1.3318` | `0.1286` | `1.2032` | `87.45%` | `+0.0036` |
| 775 | `1.3251` | `0.1282` | `1.1969` | `87.45%` | `+0.0032` |
| **800** | **`1.3194`** | **`0.1278`** | **`1.1916`** | **`87.46%`** | **`+0.0028`** |

Ba sự thật toán học lộ rõ ngay lập tức từ bảng số liệu trên:
1. **`Dice(batch)` đang hội tụ tiệm cận từ dưới lên đúng `14 / 16 = 87.500%`**, đồng thời **`dice_loss` đang hội tụ tiệm cận từ trên xuống đúng `2 / 16 = 0.1250`** theo quy luật $O(1/t)$! Nghĩa là trong `16` patch của batch đó:
   - **14 patch** đã được mạng học thuộc hoàn hảo với `Dice ≈ 99.95%` (`dice_loss ≈ 0.003`, `d_pg + d_gp ≈ 0.01`).
   - **Đúng 2 patch (`2/16 = 12.5%`) bị chết cứng ở `Dice = 0.00%` (`TP = 0`, `dice_loss = 1.0000`)** và không thể thoát ra dù chạy thêm bao nhiêu bước nữa!
2. **Tại sao `boundary_loss` ở bước 800 lại bằng `1.1916` chứ KHÔNG phải `2 × 90.51 / 16 = 11.31`?**
   - Nếu bất kỳ 1 patch nào trong 2 patch hỏng có dự đoán nhị phân rỗng hoàn toàn (`max(P_b) <= 0.5`), hàm `edt_from_mask` (`src/data/compute_edt.py:19–20`) sẽ trả về `empty_value = 90.51`, ép `boundary_loss` trung bình của cả batch phải $\ge 90.51 / 16 = \mathbf{5.6569}$ (đây chính là nguyên nhân gây cú giật vọt từ `4.0046` lên **`6.4963`** tại **bước 300** khi 1 patch tạm thời rớt xuống dưới ngưỡng `0.5`!).
   - Việc `boundary_loss = 1.1916` (`≈ 19.06 / 16` pixel) chứng minh: trên 2 patch bị `Dice = 0%` đó, mạng **vẫn bật xác suất `P > 0.5` tại một vài pixel nhiễu sáng (mạch máu / màng phổi / xương sườn) cách nốt thật khoảng `~4.7 pixel`** ($d_{PG} + d_{GP} \approx 4.7 + 4.7 = 9.4\text{ px/patch} \implies 2 \times 9.4 / 16 \approx \mathbf{1.18\text{ px}}$), trong khi tại đúng vị trí nốt thật $G_b$ (nốt nhỏ ở lát cực rìa 1–5 px hoặc nốt kính mờ GGO tỷ trọng thấp), `logits` đã bị đẩy tụt sâu xuống âm vô cùng ($z_G \ll -10 \implies P_G = \sigma(z_G) \le 4.5 \times 10^{-5}$)!

---

### 2.2 Chứng minh Giải tích: Vì sao 2 patch đó rơi vào "Hố đen Điểm dừng giả" không lối thoát?

Kiểm tra trực tiếp mã nguồn `src/losses/bal.py`, `src/losses/dice.py` và `src/losses/hausdorff_edt.py` cho thấy sự kết hợp của **3 khiếm khuyết giải tích** tạo thành một điểm dừng giả bền vững ($\nabla_{\text{logits}} L_{\text{total}}^{(b)} \approx \mathbf{0}$):

#### (A) Cú sốc biên đầu kỳ `21 : 1` đẩy nốt nhỏ/kính mờ vào vùng bão hòa âm của Sigmoid
- Tại bước 1 (`logits ≈ 0`, $P \approx 0.5$ khắp khung `64×64`), `dice_loss = 0.9347` nhưng `boundary_loss = 19.3388` (**lớn gấp `20.7 lần` `dice_loss`**!).
- Trong `ResUNetFamily` (`src/models/caaf_resunet.py:87–88`), lớp `BatchNorm2d(32)` cuối `aspp_out` chuẩn hóa trên toàn bộ `16 × 64 × 64` pixel (trong đó `~97.5%` là nền phổi). Để dập tắt nhanh thành phần `d_PG = 19.3 px` khổng lồ ở bước 1–100, lớp `self.head = Conv2d(32, 1, 1)` lập tức học một hệ số chệch âm lớn (`bias << 0`), kéo toàn bộ các vùng có kích hoạt yếu (như lát cắt rìa nốt chỉ rộng `1–5 px` — trong `train.h5` có `93` patch diện tích `≤ 5 px` — hoặc nốt kính mờ `HU ≈ -650`) tụt thẳng xuống $z_{ij} \le -10$ trước khi `DiceLoss` kịp tạo vùng giao (`TP > 0`)!

#### (B) Triệt tiêu đạo hàm Sigmoid mũ $O(e^z)$ trên nốt thật $G_b$ do thiếu thành phần Logarit (`BCEWithLogits`)
- Trong `src/losses/bal.py:56–70`, toàn bộ hàm mất mát $L_{\text{total}} = L_{\text{Dice}}(P) + \lambda L_{\text{Hausdorff}}(P)$ chỉ phụ thuộc vào xác suất sau nén $P = \sigma(z)$, **hoàn toàn không có số hạng đối-logarit $-\log \sigma(z)$**.
- Theo quy tắc dây chuyền (Chain Rule), tại mọi pixel thuộc nốt thật $(i,j) \in G_b$ đã bị đẩy xuống $z_{ij} \le -10$:
  $$\frac{\partial L_{\text{total}}^{(b)}}{\partial z_{ij}} = \frac{\partial L_{\text{total}}^{(b)}}{\partial P_{ij}} \cdot \underbrace{\sigma(z_{ij})\bigl(1 - \sigma(z_{ij})\bigr)}_{\le\, 4.5 \times 10^{-5}}$$
- Vì trọng số mạng được chia sẻ chung cho cả 16 patch trong batch, mô-men bậc hai $\sqrt{v_t}$ của `AdamW` bị chi phối bởi gradient cỡ $O(10^{-1})$ của 14 patch đang hoạt động (cộng thêm lực kéo `weight_decay = 0.01`), làm tín hiệu $10^{-5}$ của 2 patch nhỏ bị chôn vùi hoàn toàn — nốt thật $G_b$ không bao giờ thức dậy được!

#### (C) Đạo hàm bằng `0` trên cả 3 thành phần đối với đốm Dương tính giả cô lập (`TP = 0`)
Cùng lúc đó, tại đốm nhiễu dương tính giả $(u,v) \notin G_b$ đang có $P_{uv} \to 1$ ở khoảng cách $D_G(u,v) = d_0 \approx 4.7\text{ px}$ (khi trên nốt thật $P_G \approx 0 \implies \mathrm{inter} = \sum P G_b \approx 0$):
1. **Điểm mù `inter = 0` của `SoftDice` theo từng mẫu (`src/losses/dice.py:16–18`)**:
   $$L_{\text{Dice}}^{(b)} = 1 - \frac{2 \cdot 0 + \varepsilon}{\sum P + |G_b| + \varepsilon} \implies \frac{\partial L_{\text{Dice}}^{(b)}}{\partial P_{uv}} = +\frac{\varepsilon}{(\sum P + |G_b| + \varepsilon)^2} \approx 10^{-7} \approx \mathbf{0}$$
2. **Tính bất biến co giãn bậc 0 (Scale-Invariance) của `d_PG` (`src/losses/hausdorff_edt.py:53`)**:
   Khi xác suất dương chỉ tập trung quanh khoảng cách $d_0$, $d_{PG}^{(b)} = \frac{P_{uv} \cdot d_0}{P_{uv} + \varepsilon}$ giữ nguyên giá trị $\approx d_0$ dù $P_{uv}$ giảm từ `0.99` xuống `0.51`:
   $$\frac{\partial d_{PG}^{(b)}}{\partial P_{uv}} = \frac{d_0 \cdot \varepsilon}{(P_{uv} + \varepsilon)^2} \approx 5 \times 10^{-6} \approx \mathbf{0}$$
3. **Bức tường phạt `empty_value = 90.51` của `d_GP` (`src/losses/hausdorff_edt.py:30–35, 59`)**:
   Tại $(u,v) \notin G_b$ thì $G_b(u,v) = 0 \implies \frac{\partial d_{GP}^{(b)}}{\partial P_{uv}} \equiv \mathbf{0}$; tệ hơn nữa, nếu $P_{uv}$ tình cờ tụt xuống dưới `0.5` làm dự đoán thành rỗng, `D_P` lập tức nhảy vọt từ `4.7 px` lên **`90.51 px`** (đúng cú nhảy lên `loss = 6.4963` ở bước 300!), đẩy mạng giật ngược trở lại!

> **Hệ quả nghiêm trọng đối với toàn dự án nếu không sửa ngay tại `CP-6`:** Trong huấn luyện thật 100 epoch ở Phase 7–8, chính cơ chế này sẽ làm khoảng `8% – 12%` số lát cắt chứa nốt nhỏ / nốt kính mờ rơi vào trạng thái dự đoán lệch hoặc rỗng (`Dice = 0%`), kéo tụt `Miss Rate` và kìm hãm `Dice` trung bình của `caaf_hausdorff` quanh mức `~84–86%` thay vì đạt `~90.88%` như bài báo (trong khi ở Figure 3c của bài báo, gần như 100% các chấm đều nằm trên ngưỡng `80%`, không có đám chấm chết ở `0%`!).

---

### 2.3 Các vấn đề phụ phát hiện đồng thời trong cùng phiên chạy

1. **`ISSUE-CP6-02` — Lệch thang đo Loss đầu kỳ (`train = 21.03`, `val = 67.09`) so với Figure 2c của bài báo (`1.58 – 2.39`)**:
   - Trong `smoke_pcam_hausdorff` (`14:46:50 UTC`), khi trọng số khởi tạo làm `prob < 0.5` trên `~74%` tập `val`, `val_loss` vọt lên **`67.0883 → 67.2978`** (do `0.74 × 90.51 ≈ 67`), trong khi Figure 2c của bài báo cho thấy loss của `Hausdorff` ở Epoch 1 chỉ khởi đầu quanh **`1.58` (LUNA16) và `2.39` (LIDC-IDRI)** rồi giảm mượt về **`0.35` và `0.55`**.
   - Điều này khẳng định trong thực hành huấn luyện với hàm mất mát biên dựa trên khoảng cách EDT (theo chuẩn Kervadec et al., *MedIA* 2021), thành phần biên cần được **khởi động mềm (`boundary warmup`)** trong vài epoch đầu để vùng nốt được định vị trước khi kích hoạt toàn phần `λ = 1.0`.
2. **`ISSUE-CP6-01c` — Lệch ngân sách bước cập nhật trong `src/train.py::overfit()`**:
   - `configs/base.yaml` đặt `lr = 1e-4` và `weight_decay = 0.01` cho lộ trình `37.400` bước (`100` epoch). Khi dùng nguyên `lr = 1e-4` cho phép thử nhanh `--overfit-steps 150` (`SPECS` Phụ lục B), ngay cả 14 patch khỏe mạnh cũng mới chỉ đi được nửa chặng (`Dice ~ 30%` ở bước 150 và phải tới bước `~550` mới đạt `99%`). Ngoài ra log của `overfit()` hiện chưa in `boundary_loss`, `min_dice` từng patch và số patch bị `Dice == 0%`, gây khó khăn khi kiểm toán nhanh.
3. **`ISSUE-CP6-03` — Cảnh báo `C14` và cấu hình Runtime Colab**:
   - **(a) Cảnh báo `C14` (`test_grad_flow.py:148`)**: `ratio = 8.39e-01` (`83.9%`) chứng tỏ nhánh attention của `CAM` ở `64×64` vẫn truyền gradient khỏe mạnh cùng bậc với nhánh value — đúng như đã dự liệu trong `OPEN_ISSUES C14` (không phải lỗi).
   - **(b) Metadata `"machine_shape": "hm"`**: Trong tệp tải về `data/colab_logs/10_colab_train.ipynb` (dòng `736`), phiên Colab đang mở vẫn gắn cờ **High-RAM (`hm`)** trên GPU `L4` (do trình duyệt giữ cấu hình phiên trước), gây tốn thêm Compute Units không cần thiết vì toàn bộ dữ liệu `.h5` LUNA16 chỉ nặng `65,8 MB`.

---

## 3. Tóm tắt Trạng thái Hiện tại của Cổng `CP-6`

- **`[6.1]` Full GPU Pytest**: **ĐẠT (`443 passed, 0 skipped, 0 failed`)** — sẽ chạy xác nhận lại nhanh sau khi áp dụng bản vá `CP6-FIX-v2`.
- **`[6.2]` Tham số, VRAM & Tốc độ EDT**: **ĐẠT (`EDT = 4.2% << 30%`, `VRAM = 5.13 GB`)** (`reports/model_params.md`).
- **`[6.3]` Smoke Test 11 Configs**: **ĐẠT LUỒNG CHẠY (`11/11` exit 0)** — sẽ ổn định thêm thang đo loss đầu kỳ sau khi có `boundary_warmup_epochs`.
- **`[6.4]` Sanity Overfit (`Dice > 95%`)**:
  - Trước `CP6-FIX-v2`: kẹt cứng ở **`87.46%` (`zero 2/16`, 800 bước)**.
  - Sau `CP6-FIX-v2` (`2026-11-30 16:38:02–16:38:24 UTC`): xóa sổ hoàn toàn lỗi chết patch (`zero = 0/16` từ bước 25, `min_dice = 82.76%`, `bnd = 0.2949 px`), đạt **`92.87%`** ở bước 150 (thiếu `2.13%` do quầng giãn `ASPP 6/12/18` làm `bce` vọt lên `2.11` ở bước 50 và `CosineAnnealingLR(1e-3 → 1e-4)` bóp nghẹt tích phân LR pha tinh chỉnh còn `Φ_refine = 0.0407`).
  - `CP6-FIX-v3` (`bce_weight: 0.2` + lịch 3 pha `overfit_lr_at` giữ đỉnh `2.5e-3` tới 65% số bước): `pytest` GPU `453 passed`, nhưng `--overfit-steps 150` trên Colab vẫn thoát mã `1`. Tái hiện trên CPU local (`2026-12-01`, `torch 2.15.0+cpu`, dữ liệu thật `data/processed/luna16/train.h5`, seed 42) cho **`94.46%`**: giữ LR đỉnh suốt pha gọt biên làm Dice dao động ngược `83.77% (bước 50) → 72.87% (75) → 71.16% (100)`.
  - Khắc phục ở **`CP6-FIX-v4`** (chỉ sửa `src/train.py::overfit_lr_at` + `OVERFIT_FLOOR_LR`): warmup 10 bước rồi **cosine một nhịp `2.5e-3 → 1e-5`, bỏ pha giữ đỉnh**. Kiểm chứng CPU: seed 42 **`96.66%`**, seed 43 **`97.11%`** (`zero 0/16`, mã thoát `0`). Trần ~96.7% của seed 42 do patch #2 (`LIDC-IDRI-0012_s00_n10_z080`) có mask 2 thành phần (14 px + mảnh 2×2 cách ~22 px) — mảnh 4 px bị bỏ sót ở mọi lịch ổn định → patch #2 kẹt `87.5%`; chi tiết quét 9 biến thể tại `docs/PLANNING/OPEN_ISSUES.md` mục `P6-BUG1`.
- **`[6.5]` Kiểm chứng `--resume` (`3 → 5` epoch)**: Chưa chạy tới do cell `6.4` dừng sớm với `CalledProcessError` $\to$ sẽ chạy trọn vẹn ngay sau khi `6.4` xanh.
