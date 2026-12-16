# OPEN_ISSUES — Sổ đăng ký các điểm mù kỹ thuật & quyết định phục dựng

| Mục | Giá trị |
|---|---|
| Phạm vi | Toàn bộ các điểm bài báo **không công bố**, **mô tả mơ hồ**, **tự mâu thuẫn**, hoặc **ẩn chứa rủi ro toán học / vận hành** khi phục dựng `CAAF-ResUNet` (`Medicina 2025, 61, 1126`) và mở rộng module phát hiện tự động 3D **`SCPM-Net`** (`Med. Image Anal. 2022` / `arXiv:2104.05215v2`) |
| Tài liệu đồng bộ | `docs/PLANNING/SPECS.md` (v3.12) và `docs/PLANNING/PLAN.md` (v3.10) |
| Phiên bản | **v3.8 — 2026-12-16**: cập nhật `Z3` theo quyết định chủ dự án — bỏ lượng tử hóa `uint8` và tách độc lập 100% thư mục `luna16` / `lidc` / `nsclc`: lưu thể tích 3D dạng **`int16` HU nguyên bản** (không mất độ phân giải HU, hỗ trợ `data.norm_mode ∈ {"zscore", "window"}` để train đúng `z-score` của bài báo `SCPM-Net` §3.5 hoặc đối chứng cửa sổ `[-1000, 400]`), và bổ sung notebook `02_colab_preprocess_detect.ipynb` chạy tiền xử lý 3D trực tiếp trên Colab Pro CPU High-RAM (8 vCPU) + Google Drive. **v3.7 — 2026-12-15**: thêm **Mục I5 — Phát hiện nốt phổi tự động 3D (`SCPM-Net`) & Ghép nối 2 giai đoạn (`Z1–Z12`, Phase 15–18)**, phân tích đa phương án và chốt giải pháp tối ưu trước khi viết code (bắt lỗi suy biến hình cầu lồng nhau & nổ `NaN` của `arccos` trong $L_{SIoU++}$, chống rò rỉ chéo Stage 1 ↔ Stage 2, hộp bao phổi bảo toàn nốt sát màng phổi, `GroupNorm` cho batch nhỏ trên 1 GPU L4, ánh xạ khứ hồi tọa độ 4 tầng, `stride` CPU trong trần RAM 3 GB, `registry_detect.yaml` tách biệt, và giao thức chấm ghép nối `Auto Top-1` / `Assisted Top-K`). **v3.6 — 2026-12-09**: thêm `Y19` (11 scan LUNA16 nằm sấp được huấn luyện trên mảng chưa lật; phục vụ ép hướng chuẩn) và `Y20` (nới cổng parity ONNX `max|Δprob|` từ `1e-4` lên `1e-3`, giữ ≥ 99,99% pixel nhị phân trùng) phát hiện khi làm Phase 11. **v3.5 — 2026-12-08**: thêm `Y13–Y18` cho công cụ chỉnh sửa mặt nạ và **gói kết quả CT + SEG** (dung lượng / RAM / timeout, ẩn danh bản sao CT, hướng trục NIfTI & ánh xạ canvas ↔ voxel, "bảo toàn hình học" ≠ thiết bị y tế, toàn vẹn ≠ xác thực, mất chỉnh sửa do hết phiên). **v3.4 — 2026-12-08**: gắn các quyết định `Y6`, `Y7`, `Y12` với mục mở rộng `M8`, `M5`, `M7` của chặng C (SPECS §11–14.0b). **v3.3 — 2026-12-08**: bổ sung `Y7` (trần cỡ lô do attention N² của PAM, backend 1 tiến trình) và `Y10` (CI không đọc được bundle `file://`) theo phản biện của `Gemini 4 Neon`. **v3.2 — 2026-12-08**: thêm **Mục I4 — Từ mô hình nghiên cứu đến sản phẩm (`Y1–Y12`)** cho Phase 11–14. **v3.1 — 2026-12-08**: thêm **Mục I3 — Kiểm định ngoại viện NSCLC-Radiogenomics (`X1–X8`)**, chốt trước khi chạy mô hình. **v3.0 — 2026-11-29** (giữ nguyên toàn bộ mã tham chiếu lịch sử `A*–G*`, `S1–S5` đang được trích dẫn trong docstring mã nguồn; bổ sung **Mục I: 9 Điểm mù kỹ thuật chuyên sâu mới `N1–N9`** kèm phân tích các phương án, lựa chọn tối ưu và cơ sở lý thuyết) |

## Ký hiệu quy ước

**Mức độ ảnh hưởng tới kết quả / vận hành**
- **Rất cao**: Có thể làm sai lệch bản chất thực nghiệm, gãy gradient, làm lệch Dice > 3–5 điểm %, hoặc đốt cạn ngân sách 160 Colab Compute Units.
- **Cao**: Có thể làm Dice lệch vài điểm %, hoặc đổi kết luận kiểm định thống kê.
- **TB**: Ảnh hưởng vừa phải tới độ ổn định hoặc thời gian/bộ nhớ.
- **Thấp**: Chủ yếu mang tính hình thức hoặc quy ước biên.

**Phương pháp chốt**
- **E** (*Evidence*): Suy luận toán học / đối chiếu trực tiếp từ hình vẽ, đồ thị, bảng số hoặc bài báo tiền nhiệm của cùng nhóm tác giả.
- **T** (*Theory*): Chốt bằng chứng minh giải tích / lý thuyết tối ưu hóa học sâu & xử lý ảnh y khoa.
- **X** (*eXperiment*): Chạy thử nghiệm đối chứng để đo độ nhạy thực tế.
- **D** (*Decide*): Tự chốt theo chuẩn mực cộng đồng và công khai minh bạch trong `README.md` / báo cáo Niên luận.

**Trạng thái**
- ✅ Đã chốt và có trong mã nguồn hiện tại.
- 🔧 Đã chốt phương án tối ưu ở v3.0 — cần nâng cấp nhẹ vào mã nguồn ở **Phase 0B** (trước khi chạy dữ liệu).
- 🟡 Đã chọn mặc định hợp lý — sẽ xác nhận số liệu thực nghiệm tại cổng **Phase 1** hoặc **Phase 7**.

---

## I. 9 Điểm mù kỹ thuật chuyên sâu phát hiện mới ở v3.0 (`N1` → `N9`)

Đây là các điểm mù trọng yếu phát hiện qua truy vết chéo bài báo tiền nhiệm **PCAM-ResUNet** (*Lai, K.D.; Le, T.H.; Nguyen, T.T., VNU J. Sci. 2025, 41(1), 1–29* — Tài liệu tham khảo [12]), đối chiếu đồ thị gốc `Figure 1–2`, giải tích đạo hàm hàm mất mát và kiểm toán hạ tầng phần cứng (CPU i3-1005G1 + HDD 1TB + SSD 256GB + quỹ 160 Colab Compute Units).

### `N1` [Rất cao | E + X] — Bất đẳng thức số lượng patch LUNA16 (11.000 mẫu Table 4 vs 1.186 nốt chuẩn) & Lẫn biến (Confounding) ở Table 7

- **Điểm mù & Bằng chứng phát hiện**:
  1. **Nghịch lý số lượng mẫu LUNA16**: `annotations.csv` của LUNA16 chỉ có đúng **1.186 nốt dương tính** (đường kính trung bình ~8,3 mm, độ dày lát `spacing_z` trung bình ~1,5–2,0 mm $\Rightarrow$ mỗi nốt chỉ trải trên trung bình **5–6 lát cắt**). Nếu cắt 1 patch `64×64` trên mỗi lát chứa nốt chuẩn, tổng số patch tự nhiên của LUNA16 chỉ rơi vào khoảng **~6.000 – 7.200 mẫu**, không thể tự nhiên đạt **11.000 mẫu** (`9.800 train + 1.200 test`) như Table 4!
  2. **Truy vết từ bài báo tiền nhiệm [12] của cùng tác giả (Khai Dinh Lai & Thai Hoang Le)**: Trong bài [12], nhóm tác giả công bố mô hình `PCAM-ResUNet` với bộ 4 con số Dice **`83.89%` (ResUNet++), `82.79%` (PA), `84.44%` (CA), `85.96%` (PCAM)** — trùng khít 100% từng chữ số thập phân với 4 dòng đầu của **Table 7** trong bài `CAAF-ResUNet`! Trong bài [12], tác giả dùng thuật toán *Generalized Center-Based Image Cropping (BCBIC)* (cắt dịch tâm nhiều lần trên cùng lát để nhân bản mẫu) và đánh giá trên tập test 2.000 mẫu. Ngoài ra, một khả năng khác tạo ra ~11.000 mẫu trên LUNA16 là lấy toàn bộ cụm `SEG` trên 888 scan LUNA16 (kể cả nốt chỉ có 1–2 bác sĩ vẽ, không thuộc `annotations.csv`).
  3. **Lỗ hổng thiết kế thực nghiệm (Confounded Ablation) ở Table 7**: Dòng 4 (`PCAM + ResUNet = 85.96%`) dùng **Dice thuần**, nhưng dòng 5 (`CAAF-ResUNet = 90.88%`) lại bật đồng thời **AAC + Hausdorff Loss**! Bài báo thiếu hẳn thực nghiệm **`CAAF-ResUNet + Dice thuần` (`caaf_dice`)**, khiến người đọc (và hội đồng chấm Niên luận) không tách biệt được mức tăng +4,92% trên Table 7 đến từ `AAC` hay từ `Hausdorff` nếu chỉ nhìn Table 7.
- **Các phương án đề xuất**:
  - *Phương án N1-A*: Nhân bản mỗi lát nhiều lần bằng cắt dịch tâm (multi-crop) trên cả tập train lẫn tập test để ép tổng số mẫu lên đúng 11.000. *Nhược điểm*: Các bản crop dịch tâm của cùng một lát trong tập test (1.200 mẫu) vi phạm nghiêm trọng giả định độc lập thống kê của kiểm định `paired t-test` (Table 6) và gây rò rỉ cấu trúc.
  - *Phương án N1-B*: Bỏ đối sánh `annotations.csv`, lấy toàn bộ cụm `DICOM-SEG` (1–4 bác sĩ) của 888 scan LUNA16. *Nhược điểm*: Xóa nhòa bản chất chuẩn vàng của LUNA16 (chỉ giữ nốt $\ge 3\text{ mm}$ đồng thuận bởi $\ge 3/4$ bác sĩ), làm LUNA16 suy biến thành bản sao 87% của LIDC-IDRI và làm mất độ chênh ~5% Dice đặc trưng giữa LUNA16 (`90.88%`) và LIDC-IDRI (`85.92%`).
  - *Phương án N1-C (**ĐƯỢC CHỌN — TỐT NHẤT**)*:
    1. Tại Phase 1 (`00_colab_data_survey.ipynb`), thống kê minh bạch **cả hai con số** trên LUNA16 (số lát khớp 1-1 `annotations.csv` vs tổng số lát mọi cụm `SEG` trên 888 scan) để đưa vào bảng giải trình khoa học trong báo cáo Niên luận.
    2. Giữ chuẩn **1 lát = 1 patch khớp `annotations.csv` + chia theo bệnh nhân (`patient-level`, 0% rò rỉ, đúng `1.200` patch test)** làm tập chuẩn chính thức; tự huấn luyện lại toàn bộ các baseline của Table 7 trên đúng cùng tập dữ liệu này để đảm bảo so sánh công bằng tuyệt đối (*apples-to-apples*).
    3. **Bổ sung cấu hình thứ 11 `configs/caaf_dice.yaml`** (`model: caaf_resunet, aaf: adaptive, loss: dice`) vào ma trận chạy chuẩn để khép kín hoàn toàn chuỗi Ablation: `ResUNet++ (Dice)` $\to$ `PA (Dice)` $\to$ `CA (Dice)` $\to$ `PCAM (Dice)` $\to$ **`CAAF (Dice)`** $\to$ `CAAF (Hausdorff)`.
- **Lý giải lý thuyết**: Chuẩn mực cao nhất của tái lập khoa học không phải là bắt chước một lỗi rò rỉ dữ liệu hay ghép số khác giao thức, mà là thiết lập thí nghiệm kiểm soát biến chặt chẽ (*controlled ablation*) để kiểm chứng giả thuyết cốt lõi của bài báo (AAC cải thiện có ý nghĩa thống kê so với PCAM tĩnh; Hausdorff cải thiện biên so với Dice/Sobel/Laplacian).
- *(Trạng thái: ✅ Phase 1 thực đo trên dữ liệu thật: LUNA16 khớp 1-1 `annotations.csv` = `7.938` lát (1.182 nốt) vs mọi cụm SEG = `13.343` lát (2.281 nốt) trên 888 scan — cả hai con số đã ghi nhận minh bạch; giữ chuẩn khớp `annotations.csv` + `configs/caaf_dice.yaml` làm cấu hình thứ 11.)*

---

### `N2` [Rất cao | T + E] — Đứt đạo hàm chiều False Negative trong `Hausdorff-EDT Loss` (`soft_pg_detach_gp` vs `bidir_soft`)

- **Điểm mù & Phân tích toán học**:
  Trong Eq. 33–34, bài báo viết trên mặt nạ nhị phân $P, G \in \{0,1\}^{H \times W}$:
  $$d(P \to G) = \frac{1}{|P|} \sum_{p \in P} D_G(p), \qquad d(G \to P) = \frac{1}{|G|} \sum_{g \in G} D_P(g)$$
  Khi hiện thực hóa cho mạng nơ-ron với xác suất mềm $P \in [0, 1]^{H \times W}$, bản đồ khoảng cách $D_P = \mathrm{EDT}(1 - \mathbb{I}[P > 0.5])$ được tính bằng thuật toán rời rạc trên CPU nên $\nabla_P D_P \equiv 0$.
  - Nếu viết ngây thơ $d_{GP} = \frac{\sum G \cdot D_P}{\sum G + \varepsilon}$ (`soft_pg_detach_gp`, mặc định cũ trong `base.yaml`), toàn bộ số hạng $d_{GP}$ trở thành **hằng số đối với $P$** ($\frac{\partial d_{GP}}{\partial P} \equiv 0$)! Khi đó:
    - Nếu mô hình dự đoán co cụm chỉ đúng 1 vài pixel nằm lọt bên trong lòng nốt thật ($P \subset G$, bỏ sót 90% vùng nốt — lỗi False Negative nặng), vì $D_G \equiv 0$ bên trong $G$, ta có $d_{PG} = \mathbf{0}$ và $\nabla_P L_{\text{Hausdorff}} = \mathbf{0}$! Tức là thành phần Hausdorff **chỉ tạo lực ép co nhỏ dự đoán (phạt FP) mà mù hoàn toàn trước lỗi bỏ sót biên (FN)** — mâu thuẫn trực tiếp với kết luận trung tâm của bài báo (Abstract & §3.1) rằng Hausdorff giảm mạnh False Negatives và đạt **Miss Rate thấp nhất** (`8.92%` trên LUNA16, `7.62%` trên LIDC-IDRI)!
  - Xét đồng nhất thức toán học trên miền nhị phân $P \in \{0, 1\}$:
    Vì $D_P(i,j) = 0$ tại mọi pixel có $P_{i,j} = 1$, nên $\mathrm{supp}(D_P) = \{(i,j) : P_{i,j} = 0\} = \mathrm{supp}(1 - P)$. Do đó, với mọi mặt nạ nhị phân $P \in \{0, 1\}^{H \times W}$, ta có **đẳng thức chính xác tuyệt đối**:
    $$G \cdot D_P \equiv G \cdot (1 - P) \cdot D_P$$
    Khi nới lỏng liên tục sang $P \in [0, 1]$ theo vế phải (`bidir_soft`):
    $$d_{GP}^{\text{soft}} = \frac{\sum_{i,j} G_{i,j}(1 - P_{i,j}) D_P(i,j)}{\sum_{i,j} G_{i,j} + \varepsilon} \implies \frac{\partial d_{GP}^{\text{soft}}}{\partial P_{i,j}} = -\frac{G_{i,j} D_P(i,j)}{\sum G + \varepsilon} \le 0$$
    Mọi pixel thuộc nốt thật ($G_{i,j}=1$) đang bị mô hình bỏ sót ($P_{i,j}$ nhỏ, xa vùng dự đoán nên $D_P(i,j)$ lớn) đều nhận gradient âm kéo thẳng $P_{i,j} \to 1$ tỷ lệ thuận với khoảng cách hụt biên $D_P(i,j)$!
- **Các phương án đề xuất**:
  - *Phương án N2-A*: Giữ `soft_pg_detach_gp` làm mặc định. *Nhược điểm*: Thiên lệch co nhỏ vùng dự đoán (under-segmentation bias), dễ đẩy `empty_pred_frac` tăng cao ở đầu quá trình học và làm giảm Sensitivity.
  - *Phương án N2-B*: Dùng `karimi_sq` ($\mathrm{mean}((P-G)^2(D_G+D_P))$). *Nhược điểm*: Chia trung bình cho toàn bộ $4096$ pixel nên giá trị loss khởi tạo chỉ ~0,05–0,15, **trái ngược hoàn toàn** với bằng chứng đồ thị Figure 2c (loss khởi tạo ở **1,6 – 2,4**).
  - *Phương án N2-C (**ĐƯỢC CHỌN — TỐT NHẤT**)*: **Chuyển mặc định `loss.hausdorff_mode` trong `configs/base.yaml` sang `bidir_soft`**, đồng thời giữ nguyên `soft_pg_detach_gp` và `karimi_sq` trong `src/losses/hausdorff_edt.py` để làm đối chứng ở Phase 8b (`S3`).
- **Lý giải lý thuyết**: `bidir_soft` là phép mở rộng khả vi chính tắc (*canonical differentiable relaxation*) duy nhất thỏa mãn đồng thời cả 3 điều kiện: (1) trùng khít 100% giá trị với Eq. 33–34 trên mặt nạ nhị phân, (2) khớp đúng thang độ lớn pixel `[1.6 – 2.4]` của Figure 2c, và (3) bảo toàn tính đối xứng hai chiều của khoảng cách Hausdorff có hướng để triệt tiêu đồng thời cả FP lẫn FN. *(Trạng thái: 🔧 cập nhật 1 dòng trong `configs/base.yaml` ở Phase 0B).*

---

### `N3` [TB | E] — Bất nhất giữa mô tả `StepLR(30, 0.1)` và hình dáng bậc thang thực tế của Figure 2

- **Điểm mù & Bằng chứng**: Văn bản §2.6.3 nêu dùng `StepLR(step_size=30, gamma=0.1)` (giảm LR tại epoch 30, 60, 90). Tuy nhiên, soi trực tiếp ảnh gốc `fig2a_training_curve_sobel.png`, `fig2b_training_curve_laplacian.png`, `fig2c_training_curve_hausdorff.png` cho thấy các điểm gãy bậc thang xuất hiện tại **epoch 6, 11, 22 và đặc biệt là epoch 40→41** (dấu hiệu của `ReduceLROnPlateau` hoặc lịch giảm LR khác trong một số lần chạy của tác giả), trong khi tại epoch 30 và 60 đường cong hoàn toàn phẳng.
- **Các phương án đề xuất**:
  - *Phương án N3-A*: Bỏ `StepLR`, đoán mò tham số `ReduceLROnPlateau`. *Nhược điểm*: Mất căn cứ trích dẫn `[P] §2.6.3`.
  - *Phương án N3-B (**ĐƯỢC CHỌN — TỐT NHẤT**)*: **Giữ `StepLR(step_size=30, gamma=0.1)` làm cấu hình chuẩn chính thức `[P]`**, nhưng mở rộng `src/train.py` cho phép chọn thêm `train.scheduler.name ∈ {"steplr", "plateau", "cosine"}` (mặc định `"steplr"`). Nếu ở Phase 7 thấy LR rơi xuống `1e-6` sau epoch 60 làm mô hình chững sớm, chạy thêm 1 thử nghiệm độ nhạy `S6` với `plateau` (`factor=0.5, patience=8`).
- **Lý giải lý thuyết**: Tuân thủ nguyên tắc trung thực văn bản (*text-first fidelity*) cho bảng chính, nhưng chuẩn bị sẵn công cụ thực nghiệm để giải thích trọn vẹn hiện tượng đồ thị Figure 2 nếu hội đồng đặt câu hỏi. *(Trạng thái: 🔧 bổ sung nhánh scheduler tùy chọn ở Phase 0B).*

---

### `N4` [TB | T] — Nhánh tắt (Shortcut) trong `StemBlock` & `ResidualConvModule`: `Conv3x3` vs chuẩn `Conv1x1` của ResUNet++

- **Điểm mù**: Hộp vàng `Residual Convolution Module` trên Figure 1 vẽ sơ sài nhánh trái chỉ có `Batch Norm → ReLU` (không thể khớp chiều khi `in_ch != out_ch` và `stride = 2`). Bài báo gốc **ResUNet++ [11]** dùng tích chập chiếu **`1×1` (`kernel_size=1, stride=stride`) + BN** cho shortcut, trong khi `src/models/blocks.py` hiện tại dùng `Conv3×3(stride=stride) + BN` (~6,6M tham số so với ~5,5M nếu dùng `1×1`).
- **Các phương án đề xuất**:
  - *Phương án N4-A*: Đổi cứng sang `1×1`.
  - *Phương án N4-B (**ĐƯỢC CHỌN — TỐT NHẤT**)*: Giữ mặc định `shortcut_kernel: 3` như mã nguồn hiện tại (đã vượt qua 306 unit tests, bảo toàn vùng tiếp nhận biên cho nốt nhỏ), thêm khóa cấu hình tùy chọn `model.shortcut_kernel: 3` (`1 | 3`) vào `base.yaml` & `blocks.py` để có thể báo cáo cả hai con số tham số trong `reports/model_params.md`.
- **Lý giải lý thuyết**: Ở ảnh patch nhỏ `64×64` với `stride=2`, phép chiếu `1×1` bỏ qua 3/4 số điểm ảnh lân cận trên lưới chẵn/lẻ (hiệu ứng *aliasing* khi downsample), trong khi `Conv3×3(stride=2)` đóng vai trò bộ lọc chống răng cưa (*anti-aliasing projection*) giữ thông tin viền nốt tốt hơn mà chỉ tăng ~1,1M tham số (vẫn rất nhẹ). *(Trạng thái: 🔧 thêm khóa tùy chọn `shortcut_kernel`, mặc định `3` ở Phase 0B).*

---

### `N5` [TB | T] — Cổng chú ý `AttentionModule` ở Decoder không chặn miền giá trị (`att_sigmoid: false` vs `true`) và khởi tạo $\gamma = 0$ làm chậm nhịp học đầu của `AAC`

- **Điểm mù**:
  1. Trong ResUNet++ gốc của Debesh Jha, lớp cuối của `AttentionModule` có hàm kích hoạt `Sigmoid` để đưa hệ số cổng về $(0, 1)$, nhưng Figure 1 của bài báo không vẽ `Sigmoid` ở khối này (dù có vẽ `Sigmoid` ở đầu ra cuối mạng).
  2. Trong `PAM` và `CAM`, tham số $\gamma$ khởi tạo bằng `0` nên ở bước đầu tiên $\mathrm{PAM}(x) = \mathrm{CAM}(x) = x \implies \nabla_w L = 0$ (`test_grad_flow.py` đã chứng minh); `AAC` chỉ bắt đầu dịch chuyển khỏi $(0.5, 0.5)$ sau khi $\gamma$ tách khỏi `0` vài bước cập nhật.
- **Phương án ĐƯỢC CHỌN (TỐT NHẤT)**: Giữ nguyên mặc định `model.attention.att_sigmoid: false` (bám sát Figure 1 100%) và `gamma = 0` (đảm bảo tính đồng nhất residual lúc khởi tạo, tránh nổ kích hoạt ở `64×64`), nhưng theo dõi sát `train_mean_w1`, `train_mean_w2` trong `train_log.csv`. Nếu ở Phase 7 thấy `Laplacian` dao động mạnh hoặc `w` đứng yên ở `0.500` quá 15 epoch, kiểm tra ngay biến thể `--set model.attention.att_sigmoid=true`. *(Trạng thái: ✅ đã hỗ trợ sẵn trong code & tests).*

---

### `N6` [Cao | T + E] — Trọng tâm 3D cố định (`3D Centroid`) vs Trọng tâm 2D theo từng lát (`2D Slice Centroid`) khi cắt patch `64×64`

- **Điểm mù**: Khi một nốt phổi phát triển xiên góc hoặc bám dọc mạch máu qua nhiều lát cắt `z`, trọng tâm 2D của mặt cắt trên các lát rìa có thể lệch khỏi trọng tâm 3D của toàn khối nốt. Trong Table 10 (`t10_C1_patch.png` … `t10_C5_patch.png`), các nốt minh họa đều nằm rất cân đối ở vùng tâm patch.
- **Các phương án đề xuất**:
  - *Phương án N6-A*: Lấy tâm 2D riêng biệt trên từng lát (`center_of_mass(m[z])`). *Nhược điểm*: Mọi nốt trên cả tập train và test đều bị ghim cứng tại đúng tọa độ pixel `(32, 32)` với phương sai vị trí bằng `0`, dễ làm nhánh `PAM` (Position Attention) học vẹt thiên kiến vị trí giữa ảnh (*center-pixel shortcut bias*) thay vì học biên giới hình thái thực sự!
  - *Phương án N6-B (**ĐƯỢC CHỌN — TỐT NHẤT**)*: **Dùng trọng tâm 3D cố định (`common.center_mode: "3d"`) làm chuẩn chính thức**, đồng thời thêm hỗ trợ `common.center_mode ∈ {"3d", "2d"}` vào `configs/data.yaml` & `extract_scan_patches` và đo độ lệch tâm cực đại `max(|cx_2d - cx_3d|, |cy_2d - cy_3d|)` trong Phase 1 Survey.
- **Lý giải lý thuyết**: Trọng tâm 3D bảo toàn tính nhất quán không gian dọc trục $Z$ của khối u (một hộp bao 3D `64×64×Z_nodule` duy nhất) và tạo ra độ dịch chuyển tự nhiên nhỏ (1–6 pixel) giữa các lát cắt, đóng vai trò điều chuẩn không gian tự nhiên chống học vẹt tâm ảnh, trong khi kích thước nốt trung bình (~12–22 pixel) vẫn nằm trọn vẹn bên trong khung `64×64`. *(Trạng thái: ✅ Phase 1 thực đo: lệch tâm 3D vs 2D trung vị `1,0 px`, `p95 = 6 px`, tối đa `29 px` trên 2.651 cụm LIDC — đúng thang 1–6 px dự đoán, xác nhận `center_mode: "3d"` làm chuẩn chính thức).*

---

### `N7` [Cao | E + T] — Ngưỡng lọc đường kính `3.0 mm` trên LIDC-IDRI: Bản chất của `NCI IDC DICOM-SEG` và sai lệch giữa `diam_3d_mm` vs `diam_2d_mm`

- **Điểm mù & Phát hiện y khoa**:
  - Theo giao thức gốc của LIDC-IDRI (Armato et al., *Med. Phys.* 2011 [13]), bác sĩ chẩn đoán hình ảnh **chỉ vẽ đường viền phân đoạn (contour $\to$ sinh ra tệp `SEG_*.dcm`) cho các tổn thương được phân loại là `Nodule >= 3 mm` trên mặt phẳng lát cắt trục**; các tổn thương `< 3 mm` chỉ lưu 1 điểm tọa độ tâm duy nhất, hoàn toàn không có tệp `SEG_*.dcm`!
  - Tuy nhiên, khi gộp đồng thuận 50% (`votes >= ceil(0.5 * R)`) trên các ca CT lát mỏng, thể tích phần giao 3D có thể nhỏ hơn từng bác sĩ vẽ riêng lẻ, làm đường kính cầu tương đương 3D `diam_3d_mm` rơi nhẹ xuống `2.5 – 2.99 mm` dù đường kính ngang lớn nhất `diam_2d_mm` hoặc đánh giá gốc của bác sĩ vẫn $\ge 3.0\text{ mm}$!
- **Phương án ĐƯỢC CHỌN (TỐT NHẤT)**: Tại Phase 1 Survey, lập bảng đối chiếu số lượng nốt và tổng số patch LIDC ứng với 3 chế độ lọc đường kính: (a) `min_diameter_mm = 0.0` (giữ mọi cụm DICOM-SEG có consensus khác rỗng — tôn trọng phân loại `≥ 3 mm` gốc của bác sĩ LIDC), (b) `diam_2d_mm >= 3.0`, và (c) `diam_3d_mm >= 3.0`; chọn chế độ khớp sát nhất với mốc `15.128` patch của Table 4! *(Trạng thái: ✅ Phase 1 thực đo trên `survey_lidc_n7.csv`: `(a) min_diameter_mm=0.0` — đã sau khi loại 90 ca QIN (**`P1-BUG1`**) — cho **2.651 cụm / 14.696 lát** (`delta=-432`), khớp sát nhất trong mọi tổ hợp `min_readers ∈ {1..4} × min_mask_area_px ∈ {1,5,10} × {0.0, diam_3d≥3, diam_2d≥3}`; chỉ `7` cụm có `diam_3d < 3mm` nhưng `diam_2d ≥ 3mm` (lọc kép). Đã đổi `lidc.min_diameter_mm` mặc định sang `0.0` [F] trong `configs/data.yaml`.)*

---

### `N8` [TB-Cao | T] — Nguy cơ sập `BatchNorm2d` khi batch cuối epoch lẻ đúng 1 mẫu (`len(train_ds) % batch_size == 1`)

- **Điểm mù kỹ thuật**: `make_loaders` hiện đặt `drop_last=False` cho cả `train_loader`. Nếu số patch tập train sau khi tách `val` vô tình chia `batch_size = 16` dư `1` (ví dụ `8.801` mẫu), batch cuối cùng của mọi epoch có kích thước `(1, C, 64, 64)`:
  - Nếu bật `aspp.gap: true` (`AdaptiveAvgPool2d(1) → Conv → ReLU → BatchNorm2d` trên tensor `(1, C, 1, 1)`), PyTorch sẽ ném ngoại lệ `ValueError` làm sập tiến trình train ngay cuối epoch 1!
  - Kể cả khi `aspp.gap: false`, thống kê phương sai batch của `BatchNorm2d` trên đúng 1 mẫu đơn lẻ gây nhiễu lớn cho running stats và bước cập nhật trọng số cuối epoch.
- **Phương án ĐƯỢC CHỌN (TỐT NHẤT)**: Trong `src/data/dataset.py::make_loaders`, với `split == "train"`, đặt `drop_last = (len(ds) > batch_size and len(ds) % batch_size == 1)` (chỉ bỏ đúng 1 mẫu lẻ ở mỗi epoch ngẫu nhiên khi `N % B == 1`, giữ nguyên 100% các trường hợp khác và giữ `drop_last=False` tuyệt đối cho `val`/`test`). *(Trạng thái: 🔧 cập nhật trong `dataset.py` ở Phase 0B).*

---

### `N9` [Rất cao | Vận hành & Chi phí] — Bẫy nghẽn I/O Google Drive FUSE trên `267.852` tệp nhỏ LIDC-IDRI & Chiến lược bảo toàn ngân sách `160 Colab Compute Units`

- **Điểm mù vận hành**:
  1. Theo `scan_report.txt`, bộ dữ liệu gốc gồm **3.588 tệp LUNA16 (111,58 GB)** và **267.852 tệp nhỏ LIDC-IDRI (121,70 GB, 100% tệp < 1 MB)**. Trên Google Drive FUSE (`/content/drive`), việc giải nén rồi đọc hàng trăm nghìn tệp nhỏ chịu độ trễ mạng 20–100 ms/lần mở tệp, thường kéo dài **6–15+ giờ**, dễ chạm ngưỡng giới hạn API của Google Drive (`Errno 5: Input/output error` / khóa quota 24h) và làm tiêu hao vô ích **15–30 Compute Units**.
  2. Ngoài ra, metadata của 3 notebook GPU (`10`, `11`, `12`) hiện đang để mặc định `"gpuType": "A100", "machine_shape": "hm"` (**~5,5 – 6,8 units/giờ**), trong khi ảnh `64×64` chỉ cần **~2,5 – 3,5 GB VRAM** và **< 2 GB System RAM**! Do CPU `pred_edt` và Python overhead chiếm tỷ trọng cố định ở ảnh nhỏ `64×64`, **A100 chỉ nhanh hơn L4 khoảng `1,3–1,5×` nhưng lại đắt gấp `~3×` Compute Units!**
- **Các phương án đề xuất**:
  - *Phương án N9-A (Cũ)*: Giải nén toàn bộ ra Drive và đọc qua FUSE trên Colab; train bằng A100 High-RAM. *Nhược điểm*: Nguy cơ treo FUSE rất cao, có thể ngốn 80–120 units chỉ riêng phần phục dựng.
  - *Phương án N9-B (**ĐƯỢC CHỌN LÀM NHÁNH CHÍNH CHO DỮ LIỆU — TỐT NHẤT**)*: **Kiến trúc Tiền xử lý Hybrid (Local HDD→SSD = 0 Units) + Huấn luyện L4/T4 Standard RAM + Tự động ngắt Runtime (`runtime.unassign()`)**:
    1. **Khâu dữ liệu (Phase 1 & Phase 5)**: Tận dụng bản dữ liệu gốc đã giải nén sẵn trên ổ cứng cục bộ `D:\GG_1\COMPUTER SCIENCE\NAM4_HK1_(2026-2027)\CT208E\DATASET\{LIDC-IDRI, LUNA16}`! Chạy `build_index`, `preprocess_luna16` (~30 phút) và `preprocess_lidc` (~1,5–2,5 giờ, có resume `_DONE` và thanh `tqdm` + ETA) ngay trên laptop `i3-1005G1 + 20 GB RAM` với `--workers 2` (tránh giật đầu đọc HDD 5200rpm), ghi đầu ra `.h5` sang ổ SSD `E:\`! Tổng sản phẩm đóng gói (`train/val/test.h5` nén gzip của cả 2 bộ + `index`) chỉ nặng **~500 – 600 MB**, upload lên Google Drive mất **2–3 phút**, tốn **ĐÚNG 0,0 Compute Units**! *(Vẫn giữ nguyên phương án dự phòng Colab SSD-Batch giải nén từ zip vào `/content/` theo lô nếu sinh viên muốn chạy trên Colab).*
    2. **Khâu huấn luyện (Phase 6 → Phase 9)**: Mặc định chọn **GPU `L4` (Standard RAM, ~1,8–2,2 units/giờ)** hoặc **`T4` (Standard RAM, bật `--amp`, ~1,2–1,4 units/giờ)** thay vì `A100 High-RAM`; gắn cơ chế tự động `drive.flush_and_unmount()` + `runtime.unassign()` ngay sau khi `RUN_QUEUE` hoàn tất để không mất 1 phút treo máy nhàn rỗi nào!
- **Lý giải lý thuyết & kinh tế**: Đưa tác vụ tuần tự đọc đĩa dung lượng lớn nhưng nhẹ tính toán (NumPy/SciPy 2D crop) về máy Local có sẵn 20 GB RAM giúp triệt tiêu 100% độ trễ mạng FUSE, trong khi ghép cặp mô hình nhỏ (~6,6M tham số, `64×64`) với GPU tầm trung `L4/T4` đạt điểm ngọt tối đa trên đường cong *Pareto Tốc độ – Chi phí*, giúp hoàn thành **toàn bộ 17–21 runs phục dựng chỉ với ~18 – 28 / 160 Compute Units** (giữ lại > 130 units dự phòng!).

---

## I2. Lỗi thực địa phát hiện ở Phase 1 (`P1-BUG1`, `P1-BUG2`) & Phase 6 (`P6-BUG1`) — Đã sửa & kiểm chứng trên dữ liệu thật

Phát hiện bởi `Gemini 4 Carbon` khi phân tích trực tiếp `data/index/seg_index.csv` và `luna16_scans.csv` thực tế
(`D:\...\DATASET\{LIDC-IDRI, LUNA16}`, 1.018 scan LIDC + 888 scan LUNA16); kiểm tra chéo & sửa bởi `Claude Sonnet 5.5`
tại Cổng `CP-1`. Đã chạy lại `tools/local_survey_and_prep.py` trên dữ liệu thật sau khi sửa — cả 7/7 kiểm tra toàn
vẹn `[1.1]` đều ✔ (xem `data/index/survey_summary.json::integrity_1_1`).

### `P1-BUG1` — 90 ca "QIN CT challenge" (nhãn dị biệt thuật toán máy tính) lẫn vào cụm nốt bác sĩ

- **Phát hiện**: Toàn bộ 90 dòng `label_anomaly == True` trong `seg_index.csv` đều có `nodule_key == "Segmentation"`,
  xuất phát từ các tệp `SEG_*` mang nhãn `"QIN CT challenge: alg0{1..3} run{1..3} segmentation result"` — đây là
  **kết quả thuật toán phân đoạn tự động** (QIN challenge), không phải đường viền bác sĩ chẩn đoán hình ảnh vẽ tay.
  Nếu không lọc, 90 ca này tạo thêm cụm giả trên LIDC (2.661 thay vì 2.651 nốt chuẩn) và làm 4 ca LUNA16 khớp nhầm
  `nodule_key == "Segmentation"` thay vì `"Nodule 1"` thật (hiện tượng `multi_cand`).
- **Sửa**: Thêm `common.exclude_label_anomaly: true` [F] vào `configs/data.yaml`; lọc các dòng `label_anomaly == True`
  ngay trong `preprocess_lidc.py::build_jobs`, `preprocess_luna16.py::build_jobs` và `tools/local_survey_and_prep.py`
  **trước khi** gom cụm (`group_clusters`); `integrity_checks` của công cụ khảo sát cập nhật để ghi nhận đúng 90 ca
  QIN đã nhận diện & loại trừ hợp lệ, không còn báo lỗi `n_label_anomaly != 0`.
- **Kiểm chứng trên dữ liệu thật**: `survey_summary.json::lidc_1_2a` = **đúng 2.651 cụm nốt / 14.696 lát** (khớp
  100% con số dự kiến trong mô tả lỗi); `luna16_1_2b.match_status` = `{"matched": 1182, "unmatched": 4}` — **0
  `multi_cand` còn lại** (trước đây có 4 ca khớp nhầm). Unit test: `tests/test_data.py::TestLabelAnomalyExclusion`.

### `P1-BUG2` — 14 scan tư thế Prone (CT/.mhd `IOP = [-1,0,0,0,-1,0]`) có SEG ghi cứng `IOP = [1,0,0,0,1,0]` (lỗi `dcmqi`)

- **Phát hiện**: 14 `series_uid` (cùng ở LIDC & LUNA16, `512×512`) có ma trận `Direction` của CT/`.mhd` là
  `diag(-1,-1,1)` (tư thế nằm sấp), nhưng công cụ tạo DICOM-SEG `dcmqi` ghi cứng
  `ImageOrientationPatient = [1,0,0,0,1,0]` cho mọi SEG bất kể tư thế thật. Đã kiểm chứng bằng tay: ma trận pixel
  `(row, col)` và góc `ImagePositionPatient[:2]` của `SEG_*.dcm` trùng khít 1-1 với lát CT/.mhd thật (`max_dist`
  0,629 mm; HU trong mask = -212 HU, không phải -776 HU nếu bị lật) — đây là lỗi ghi metadata của `dcmqi`, không
  phải lệch hình học thật. Trước khi sửa: `preprocess_luna16.py::luna_reader_slices` rơi vào nhánh tổng quát
  (per-pixel) nhưng dùng sai `seg.iop` (bị ghi đè nhầm) nên tọa độ tính ra lệch khỏi khung ảnh (`unmatched`);
  `preprocess_lidc.py::lidc_reader_slices` sẽ ném `StageError("seg_geometry")` trên các scan này.
- **Sửa**: Thêm trường hợp đặc hiệu (không nới lỏng kiểm tra `(h, w)`, `PixelSpacing`, hay vị trí `ipp` — vẫn chặt
  chẽ 100%):
  - `preprocess_lidc.py::lidc_reader_slices`: chấp nhận `seg.iop ≈ PRONE_SEG_IOP = [1,0,0,0,1,0]` đồng thời
    `ct.iop ≈ PRONE_CT_IOP = [-1,0,0,0,-1,0]` như một ca hợp lệ (ngoài điều kiện `seg.iop == ct.iop` thông thường).
  - `preprocess_luna16.py::luna_reader_slices`: mở rộng `grid_ok` để chấp nhận `Direction ∈ {eye(3), diag(-1,-1,1)}`
    (`PRONE_DIRECTION`) khi `seg.iop ≈ IDENTITY_IOP` và `PixelSpacing` khớp — đặt thẳng frame SEG lên lưới `.mhd`
    mà không cần đi qua phép biến đổi tổng quát (vốn sẽ dùng nhầm `seg.iop` sai).
- **Kiểm chứng trên dữ liệu thật**: `survey_summary.json::luna16_1_2b.n_general_frames = 0` (14 scan Prone đều đi
  qua nhánh đặt thẳng, không còn rơi vào nhánh tổng quát bị lỗi); `n_scan_errors = 0`; `match_rate = 99,66%`
  (1.182/1.186 nốt khớp, chỉ còn 4 ca `unmatched` không liên quan hình học). 5 ảnh `survey_overlay_*.png` mới đều
  gắn nhãn `Dir=I:False` (ưu tiên vẽ scan Prone), đường viền mask đỏ ôm khít nốt phổi, tâm 3D/2D và dấu `+`
  `annotations.csv` trùng khít (khoảng cách khớp 0,1–0,5 mm trên 3 ảnh kiểm tra trực tiếp) — không có dấu hiệu
  lật/lệch trục. Unit test: `tests/test_data.py::TestProneDcmqiBug`.

### `P6-BUG1` — `Hausdorff` kẹt `Dice(batch) = 87,46%` (`14/16`) ở Sanity Overfit `CP-6`: bão hòa sigmoid + bất biến co giãn `d_PG` khi `TP = 0` + cú sốc biên đầu kỳ

- **Phát hiện** (Colab `L4`, commit `4f3d106`, `configs/caaf_hausdorff.yaml`, LUNA16, `lr = 1e-4`; chi tiết
  `docs/ISSUES/CP6_ISSUE_REPORT_2026-11-30.md`): `--overfit-steps 150` dừng ở `Dice(batch) = 29,75%`;
  `--overfit-steps 800` hội tụ tiệm cận **`87,46% → 14/16 = 87,5%`** (`dice_loss → 2/16 = 0,125`): 14 patch học
  thuộc (`Dice ≈ 99,95%`), **đúng 2 patch nốt nhỏ/kính mờ chết cứng ở `Dice = 0%`**. Smoke 11 config: ở epoch 1
  `bnd ≈ 20` (gấp ~21 lần `dice_loss`), `val_loss` của `pcam_hausdorff` tới `67,1` (dự đoán rỗng → hằng
  `empty_value = 90,51`), lệch xa thang `~1,6 – 2,4` của Figure 2c. Bước 300 có cú giật `loss 4,00 → 6,50` khi
  1 patch tạm rơi về dự đoán rỗng.
- **Nguyên nhân gốc (3 khiếm khuyết giải tích của `L_Dice + λ·L_Hausdorff` thuần xác suất)**:
  1. *Cú sốc biên đầu kỳ*: `bnd ≫ dice_loss` ở các bước đầu khiến lớp `head` học bias âm lớn, đẩy nốt nhỏ (`≤ 5 px`)
     / kính mờ xuống `z ≪ −10` trước khi Dice kịp tạo vùng giao.
  2. *Bão hòa sigmoid*: loss chỉ phụ thuộc `P = σ(z)`, không có số hạng `−log σ(z)`, nên mọi đạo hàm theo logit
     trên nốt thật bị nhân `σ(z)(1 − σ(z)) ≤ 4,5·10⁻⁵`, bị `AdamW` (mô-men chia sẻ với 14 patch khỏe + `wd`) chôn vùi.
  3. *Điểm dừng giả khi `TP = 0`*: tại đốm dương tính giả cô lập, SoftDice có đạo hàm `≈ ε/(·)² ≈ 0`, `d_PG` bất
     biến co giãn bậc 0 (`≈ d₀` dù `P` giảm từ 0,99 về 0,51) và `d_GP` không phụ thuộc `P` ngoài `G`.
- **Sửa [F] (`CP6-FIX-v2 → CP6-FIX-v3 → CP6-FIX-v4`)**:
  - `loss.bce_weight: 0.2` — `total = L_Dice + λ·s·L_boundary + 0,2·BCEWithLogits` (`src/losses/bal.py`);
    đạo hàm neo `0,2·(σ(z) − G)/HW` không phụ thuộc độ sâu bão hòa, vừa kéo nốt thật thoát vùng chết sigmoid (`zero = 0/16`
    ngay từ bước 25), vừa kìm quầng giãn `ASPP (rates = 6, 12, 18)` trước `head` không cho phình logit dương quá mức;
    `→ 0` khi `P → G`, nên cuối kỳ tổng loss tiệm cận đúng `[P] Eq. 14`.
  - `loss.boundary_warmup_epochs: 5` — hệ số biên `s = min(1, epoch/5)` (`0,2; 0,4; 0,6; 0,8; 1,0`) chỉ ở pha
    train, `s = 1` từ epoch 5 → 100 (96% thời lượng) và **luôn `s = 1` trong `validate`** (thước đo `val_loss` đồng
    nhất cho `ReduceLROnPlateau`). `train_boundary_loss` trong `train_log.csv` là giá trị biên thô (chưa nhân `λ·s`).
  - `src/train.py::overfit()`: ở `CP6-FIX-v2` (`bce_weight = 0.1`, `CosineAnnealingLR(1e-3 → 1e-4)` toàn trình),
    mô hình đã xóa sạch lỗi chết patch (`zero = 0/16`, `min_dice = 82,76%`) nhưng dừng ở `Dice(batch) = 92,87%` tại
    bước 150 do 51% tích phân LR tiêu vào pha đầu và cosine bóp LR giảm 10× ở bước 100–150 (`Φ_refine = 0,0407`).
    `CP6-FIX-v3` đổi sang lịch 3 pha (`warmup 10% → giữ đỉnh 2,5e-3 tới 65% → cosine về 2e-4`, `wd = 0`,
    `grad_clip = 5,0`, trừ khi `--lr` ghi đè) + warmup biên `0,2 → 1,0` trong 20% bước đầu + đo trọng số sau bước cập
    nhật cuối — nhưng trên Colab vẫn thoát mã `1`. Tái hiện trên CPU local (`luna16/train.h5`, seed 42) cho `94,46%`
    và chỉ ra nguyên nhân: **giữ LR đỉnh 2,5e-3 suốt pha gọt biên làm Dice dao động ngược** `83,77% (bước 50) →
    72,87% (75) → 71,16% (100, min_dice 8%)`, chỉ ~50 bước cosine cuối để lắng.
    `CP6-FIX-v4` (chỉ sửa `overfit_lr_at()` + `OVERFIT_FLOOR_LR`): **warmup 10 bước `0,2·peak → peak` rồi cosine một nhịp
    `2,5e-3 → 1e-5`, bỏ pha giữ đỉnh**; giữ nguyên `wd = 0`, `grad_clip = 5`, warmup biên, `bce_weight = 0,2`. Quét 9
    biến thể trên CPU (seed 42): hạ đỉnh `1e-3 / 5e-4` chậm hẳn ở pha phình–co quầng (Dice bước 50 chỉ `49,7% / 33,0%`);
    giữ đỉnh 30% vẫn dao động; sàn `2,5e-4` → `96,40%`; `β2 = 0,99` → `96,01%`; đỉnh `4e-3` → `90,10%` (patch #2 mất khối
    chính); đỉnh `6e-3` → `96,52%`; `grad_clip = 1` / `β2 = 0,95` không cải thiện và làm patch #2 chết một phần. Lịch v4
    cho `96,66%` (seed 42) và `97,11%` (seed 43), `zero 0/16`, thoát mã `0`. Trần ~96,7% của seed 42 là do **patch #2
    (`LIDC-IDRI-0012_s00_n10_z080`, 18 px) gồm 2 thành phần cách nhau ~22 px (khối 14 px + mảnh 2×2)**: mọi lịch ổn định
    đều bắt khối 14 px nhưng bỏ mảnh 4 px (bão hòa sigmoid, đúng cơ chế P6-BUG1) → patch #2 kẹt ở `2·14/(14+18) = 87,5%`
    (`d_GP` của mảnh ≈ `4·22/18 / 16 ≈ 0,31` chiếm ~80% `bnd = 0,38` cuối kỳ). Đặt `--set loss.bce_weight=0.0 --set
    loss.boundary_warmup_epochs=0` để quay về Eq. 14 thuần.
- **Kiểm chứng**: unit test `tests/test_losses.py::test_bce_anchor_prevents_dead_sigmoid_vanishing_grad` (ca nốt
  2×2 ở `z = −15/−25` + đốm FP `z = +5`: không BCE thì `|∂L/∂z| < 10⁻⁵`; có BCE `0,2` thì `> 4·10⁻⁵`, tăng ~25× / ~5·10⁵×
  trên `G` và ~600× tại FP), `test_bal_warmup_scale_and_boundary_scale`, `test_overfit_lr_schedule_profile`,
  `test_e2e_pipeline.py` (train/resume ghi `×0.20 → ×0.60`). CPU local (`torch 2.15.0+cpu`, venv tạm): `--overfit-steps
  150` seed 42 = `96,66%`, seed 43 = `97,11%` (cả hai `zero 0/16`, mã thoát `0`). Kết quả GPU (`> 95%`) xác nhận tại Cổng `CP-6`.

---

## I3. Kiểm định lâm sàng ngoại viện NSCLC-Radiogenomics (`X1–X8`, Phase 10 — chốt 2026-12-08, trước khi chạy mô hình)

> Các quyết định dưới đây được ghi **trước** khi bất kỳ mô hình nào suy luận trên NSCLC-Radiogenomics. Danh sách ca được niêm phong bằng SHA-256 của `nsclc_selected.csv` (`833ab5249f8121ca8db98b851e902199784102f411483d33ce0722e1bc436307`, SPECS §10.1). Mọi thay đổi sau khi có kết quả chỉ được báo cáo như phân tích phụ.

| ID | Vấn đề | Các phương án | Quyết định & căn cứ | Mức |
|---|---|---|---|---|
| **X1** | Nguồn ground truth: collection có 515 SEG, gồm mặt nạ gốc (ePAD DSO / 3D Slicer, bán tự động, 1 segment) và mặt nạ AIMI (AI tự động; hoặc 2 segment phổi + u; một phần vẽ trên PET). Bộ lọc theo `SeriesDescription` cũ ("TotalSegmentator") không khớp gì và để lọt mặt nạ AI. | (a) mọi SEG; (b) lọc theo tên; (c) lọc theo `seg_index` của IDC | **(c)**: `AlgorithmType` không chứa `AUTOMATIC`, `total_segments == 1`, tham chiếu CT → 144 SEG / 144 BN. Mặt nạ AI không phải chuẩn tham chiếu. | **Rất cao** |
| **X2** | Ground truth chỉ 1 người vẽ bán tự động, trong khi LIDC/LUNA16 dùng đồng thuận ≥ 50% của tới 4 người đọc → khác biệt định nghĩa biên. | Chấp nhận + ghi hạn chế; hoặc bỏ dự án ngoại viện | Chấp nhận, ghi rõ là hạn chế; không so sánh trực tiếp Dice ngoại viện với "giới hạn liên người đọc" của LIDC. | Cao |
| **X3** | Lệch miền kích thước: khối u NSCLC trung vị 26,9 mm (25% > 38 mm, trên 144 SEG) so với LUNA16 train 3,3–27,4 mm (trung vị 8,8 mm). | Không lọc; lọc ≤ 35 mm; lọc ≤ 30 mm | **≤ 30 mm** đường kính 2D tương đương: ranh giới lâm sàng nodule/mass, sát cận trên LUNA16 test (32,3 mm). Còn 83/139 BN. Kết quả không đại diện cho khối u > 30 mm. | **Rất cao** |
| **X4** | Hình học patch: mô hình nhận `64×64` cắt quanh trọng tâm 3D cố định ở spacing gốc; hộp bao từng lát không đảm bảo khối u nằm trọn trong khung. | Hộp bao từng lát ≤ 54 px; lề quanh tâm 3D | **Lề ≥ 5 px quanh trọng tâm 3D** (đúng `center_mode: 3d`): mặt nạ không bị cắt cụt ở mọi lát → loại thêm 17 BN, còn 66. | Cao |
| **X5** | Tham số chụp: độ dày lát 0,625–3,0 mm; kernel lẫn lộn (LUNG/STANDARD/BONE, Siemens B*); thuốc cản quang có ghi ở 32/66 ca, 34 ca để trống. | Lọc theo tất cả; chỉ lọc độ dày lát; không lọc | **Chỉ lọc độ dày & khoảng cách lát ≤ 2,5 mm** (như LUNA16, loại 5 BN). Kernel, thuốc cản quang, hãng máy là chính lệch miền cần đo → chỉ phân tầng mô tả. Ô thuốc cản quang trống = "không rõ", không suy ra "không tiêm". | TB |
| **X6** | Tránh "tinh chỉnh ngầm" trên tập ngoại viện. | Cho phép chọn ngưỡng/checkpoint/mô hình theo NSCLC; cố định | **Cố định**: ngưỡng 0,5, `ckpt = last`, 16 run seed 42 của Table 5–7, không huấn luyện lại. `evaluate_external` không có cờ `--threshold`. `best`, seed 7/123, `imp-karimi-aug-cos` và 2 run `S3` chỉ là phân tích phụ/khám phá (gói `imp` được chọn sau khi đã xem kết quả nội bộ nên không thể làm giả thuyết chính). | **Rất cao** |
| **X7** | Đơn vị thống kê: 1.073 patch nhưng chỉ 66 BN (1 khối u/BN, 6–44 lát/khối u) → kiểm định theo patch phóng đại cỡ mẫu. | Theo patch; theo bệnh nhân | **Theo bệnh nhân** (n = 66): Dice trung bình theo BN, KTC 95% bootstrap theo BN (10.000 lần, `seed 2024`), Wilcoxon ghép cặp. Giả thuyết chính H1 = `caaf_hausdorff` vs `baseline_resunetpp` (2 kiểm định LUNA16/LIDC, Holm); các so sánh khác là phụ (Holm trong nhóm). | Cao |
| **X8** | Không được ghi đè kết quả đã ký ở `CP-9`: `src/evaluate.py` ghi cố định vào `eval_<split>_<ckpt>/` và chỉ nhận `luna16`/`lidc`; sửa nó vi phạm code freeze. | Sửa `evaluate.py`; giả dạng dữ liệu thành `luna16`; thêm tệp mới | **Thêm `src/evaluate_external.py`** gọi lại `predict` / `per_patch_table` / `write_eval_outputs`, ghi vào `eval_ext-nsclc_<ckpt>/`. Giả dạng dữ liệu bị cấm vì sẽ ghi đè `eval_test_*`. | **Rất cao** |

**Sơ đồ chọn ca** (số bệnh nhân): 211 trong collection → 144 có SEG người vẽ trên CT (X1) → 139 sau độ dày lát (X5) → 139 sau ≥ 3 lát → 83 sau ≤ 30 mm (X3) → **66** sau lọt khung 64×64 (X4). Toàn bộ 66 BN thuộc nhóm `R01` (Stanford).

---

## I4. Từ mô hình nghiên cứu đến sản phẩm (`Y1–Y20`, Phase 11–14 — ghi 2026-12-08, trước khi viết code; `Y13–Y18` thêm cho công cụ chỉnh sửa và gói kết quả CT + SEG)

> Phase 11–14 chia 3 chặng (SPECS §11–14.0b): **A** bản chạy được cục bộ + đánh giá lâm sàng (`CP-10` → `CP-13A`), **B** triển khai từ GHCR + vòng đời mô hình (`CP-13B` → `CP-14`), **C** mở rộng tùy chọn `M1–M9` không chặn cổng. Các phương án "để sau" trong bảng dưới đây được theo dõi thành mục `M*`.

| ID | Vấn đề | Các phương án | Quyết định & căn cứ | Mức |
|---|---|---|---|---|
| **Y1** | Lệch tiền xử lý giữa huấn luyện và phục vụ (training–serving skew): viết lại cửa sổ HU / cắt patch trong backend dễ sai lệch âm thầm. | Viết lại trong backend; import `src.data.ct_utils` | **Import `src.data.ct_utils`** (một nguồn sự thật) + golden test trùng từng bit với `.h5` huấn luyện (SPECS §11.4). | **Rất cao** |
| **Y2** | Lúc huấn luyện tâm patch là **trọng tâm 3D của mặt nạ thật**; lúc dùng chỉ có **điểm click** của người dùng (lệch tâm). | Cắt thẳng quanh click; định tâm lại theo mặt nạ dự đoán | **Click → dự đoán → định tâm lại theo trọng tâm 3D của mặt nạ dự đoán → dự đoán lại** (SPECS §11.3); đo độ nhạy với `jitter ∈ {0, 3, 6}` px ở §11.5. | **Rất cao** |
| **Y3** | LUNA16/LIDC **không có patch mặt nạ rỗng** khi huấn luyện → mô hình chưa từng thấy lát nằm ngoài nốt; lan truyền lát có thể "mọc" dương tính giả ở trên/dưới khối u. | Lan truyền tự động; người dùng tự đặt khoảng lát; huấn luyện thêm với patch rỗng | v1: **lan truyền tự động có giới hạn** (`stop_after_empty`, `max_half_extent_mm`) + cho phép người dùng chỉnh `z_range`; **đo tỷ lệ dương tính giả ngoài khối u** ở §11.5. Nếu tỷ lệ cao → hướng nghiên cứu cho mô hình kế tiếp (huấn luyện kèm patch rỗng), đưa vào qua Phase 14. | **Rất cao** |
| **Y4** | Ảnh tải lên đa dạng hướng trục, spacing, độ dày lát; mô hình học trên hướng & spacing gốc của LUNA16/LIDC. | Chấp nhận mọi ảnh; chuẩn hóa hướng + cảnh báo ngoài miền | **Ép về hướng trục huấn luyện**, từ chối ảnh xiên > 5° / không đều lát; **cảnh báo** khi spacing, độ dày lát, đường kính nằm ngoài khối `domain` của bundle. | Cao |
| **Y5** | Khối u lớn hơn khung 64×64 hoặc > 30 mm (ngoài miền đã kiểm định ở Phase 10). | Từ chối; vẫn chạy + cảnh báo | **Vẫn chạy + cờ "mặt nạ chạm biên patch, có thể bị cắt cụt"** và cờ ngoài miền; không hiển thị như kết quả tin cậy. | Cao |
| **Y6** | Chọn mô hình triển khai trên chính NSCLC làm con số NSCLC lạc quan. | Chọn theo test nội bộ (không so được giữa LUNA16 và LIDC); chọn theo NSCLC | **Chọn theo Dice theo BN trên NSCLC**, luật hòa < 1 điểm % ưu tiên mô hình nhanh hơn; **ghi rõ thiên lệch chọn lọc** trong model card; cần tập ngoại viện thứ hai cho ước lượng không thiên lệch (SPECS §11.6, §14.4; mục `M8`). | Cao |
| **Y7** | Độ trễ CPU: mô hình có PAM tính attention ở 64×64 (N = 4.096), chậm ~4–5× baseline SE trên GPU; trên CPU có thể vượt SLO khi khối u nhiều lát. | PyTorch CPU; ONNX Runtime; hàng đợi tác vụ bất đồng bộ | **ONNX Runtime CPU** (image nhẹ, không torch), đo ở `11.4`; v1 xử lý đồng bộ; vượt SLO thì chuyển hàng đợi tác vụ (`M5`, khi đó thành bắt buộc ở `CP-13B`) hoặc chọn mô hình nhanh hơn theo luật hòa §11.6. Suy luận theo lô nhưng có trần `MAX_BATCH` (mặc định 8): attention 4.096 × 4.096 fp32 ≈ 64 MiB mỗi patch nên lô lớn vượt trần RAM 3 GB. Backend chạy 1 tiến trình (`uvicorn --workers 1`), song song hóa trong ONNX Runtime; nhiều worker sẽ nhân RAM và làm `reload-registry` lệch phiên bản giữa các worker (SPECS §11.3, §13.1). | TB-Cao |
| **Y8** | Thông tin bệnh nhân (PHI) trong DICOM tải lên. | Lưu để gỡ lỗi; không lưu | **Không lưu lâu dài, không ghi log PHI**, ẩn danh header khi đọc, TTL + `DELETE`; dữ liệu người dùng không dùng để huấn luyện lại (SPECS §13.5, §14.4). | **Rất cao** |
| **Y9** | Nguy cơ hiểu nhầm là công cụ chẩn đoán. | — | **Cảnh báo "công cụ nghiên cứu, không dùng cho chẩn đoán"** ở UI, API (`/api/v1/info`), model card, README; không hiển thị con số hiệu năng không truy được về báo cáo. | Cao |
| **Y10** | Cập nhật mô hình về sau: kiến trúc/tiền xử lý mới có thể không tương thích với ứng dụng đang chạy. | Gắn trọng số vào image; bundle có hợp đồng phiên bản | **Model bundle ONNX + `interface_version` / `preproc_version`** + `registry.yaml` (`candidate/staging/production/archived`); đổi mô hình không build lại image; tiền xử lý mới → tăng `preproc_version` kèm golden test và phát hành ứng dụng mới (SPECS §11.1, §14). Trọng số không nằm trong git nên CI không kiểm được bundle `file://`: báo cáo thăng hạng (`promotion.json`) được commit để CI kiểm tiêu chí, còn SHA-256 do backend kiểm lúc nạp; chỉ bundle `https://` được CI tải về kiểm (SPECS §13.3). | **Rất cao** |
| **Y11** | Dùng lại NSCLC làm tiêu chí cho nhiều mô hình liên tiếp → khớp quá mức vào tập này theo thời gian. | — | Ghi là hạn chế; tiêu chí thăng hạng là **không kém hơn** (cận dưới KTC > −1 điểm %), không "tốt nhất"; bổ sung tập ngoại viện mới trước khi công bố số của mô hình mới (SPECS §14.2, §14.4). | TB |
| **Y12** | Đọc DICOM phía trình duyệt (Cornerstone/OHIF) có thể cho hướng ảnh khác phía suy luận. | Frontend tự đọc DICOM; backend dựng ảnh lát PNG | **Backend dựng ảnh lát** từ cùng mảng đã dùng để suy luận → tọa độ click và hướng ảnh luôn khớp; viewer DICOM đầy đủ để sau (`M7`). Máy Local chưa có WSL2/Docker Desktop → cài, hoặc dựa vào CI để build image. | TB |
| **Y13** | Gói CT + SEG lớn: CT 512 × 512 × 300 lát `int16` ≈ 150 MiB trong RAM; `ct.nii.gz` ước khoảng 60–100 MB (tỷ lệ nén gzip của CT thường ~1,5–2,5×, cần đo thật ở `12.6`); mặt nạ chỉ vài KB. Dựng zip trong RAM làm đỉnh bộ nhớ gấp 2–3 lần, nhiều phiên đồng thời mỗi phiên giữ một khối CT, và `tmpfs` cũng tính vào RAM → dễ vượt trần 3 GB (`Y7`). Gói ~100 MB qua đường 5 Mbps mất ~3 phút → timeout 120 s không đủ cho tải lên / tải xuống. | (a) Dựng zip trong `BytesIO`; (b) zip stream trực tiếp không qua đĩa; (c) ghi tệp tạm trong thư mục phiên rồi `FileResponse` | **(c)**: gói ghi ra đĩa, mục `.nii.gz` lưu `ZIP_STORED` (không nén hai lần), stream về client; tải lên dùng tệp spool trên đĩa, giải nén từng mục có trần. Thư mục phiên **trên đĩa, không `tmpfs`**; khối HU lưu `.npy` mở bằng memory-map; `MAX_SESSIONS` (mặc định 8). Timeout proxy ≥ 120 s cho segment, ≥ 300 s (cấu hình được) cho tải lên CT / gói và tải gói về, không buffer response. Đo đỉnh RAM và thời gian ở `CP-13A` (SPECS §11.3 `package`, §12.2, §13.1, §13.6). | Cao |
| **Y14** | Bản sao CT rời khỏi máy chủ: gói đưa ảnh CT về máy cá nhân của người dùng. Header NIfTI có trường văn bản (`descrip`, `aux_file`, `intent_name`, extension) có thể vô tình mang thông tin định danh; tên tệp gốc người dùng tải lên thường chứa tên / mã bệnh nhân; ghi chú tự do có thể bị nhập PHI; bản thân dữ liệu pixel vẫn có thể định danh (chữ in cứng trên ảnh, dựng lại khuôn mặt nếu ảnh có vùng mặt). | Xuất DICOM đã ẩn danh (cần profile ẩn danh DICOM PS3.15 đầy đủ); xuất NIfTI dựng từ mảng pixel | **NIfTI dựng từ mảng pixel + hình học**, không chép metadata DICOM; trường văn bản của header đặt giá trị cố định không định danh, không extension; `package.json` không chứa tag DICOM nào (không `PatientID`, `StudyDate`, `InstitutionName`); tên tệp gói chỉ gồm `study_id` rút gọn và thời điểm xuất; không giữ tên tệp gốc ở đâu cả; ghi chú ≤ 500 ký tự, nhắc không nhập PHI, không ghi log; `created_at` / `edited_at` là thời điểm thao tác trên công cụ, không phải ngày chụp. Giao diện nói rõ: gói đã bỏ thông tin định danh trong header **nhưng vẫn là dữ liệu y tế**, người dùng chịu trách nhiệm lưu trữ. Test tự động tìm chuỗi định danh trong header và JSON (SPECS §11.3, §12.3, §13.5, Phụ lục C). | Rất cao |
| **Y15** | Hướng trục & tọa độ: mảng trong bộ nhớ là `(Z, Y, X)` còn NIfTI trên đĩa là `(i, j, k)` = `(X, Y, Z)`; ITK / DICOM dùng hệ LPS còn NIfTI dùng RAS; `qform` và `sform` không nhất quán làm 3D Slicer và ITK-SNAP hiển thị khác nhau; header NIfTI lưu spacing / affine bằng số thực 32 bit nên đọc lại không trùng tuyệt đối số thực 64 bit; trên giao diện, sai nửa pixel hoặc bỏ quên hệ số co giãn khi spacing `y` ≠ `x` làm nét vẽ lệch voxel. | Tự ghi affine bằng nibabel; ghi bằng SimpleITK (tự đổi LPS ↔ RAS); so khớp hình học tuyệt đối hay có dung sai | **Một hàm ghi NIfTI duy nhất bằng SimpleITK**, mặt nạ lấy hình học bằng `CopyInformation(ct)`; ép hướng ở `io` cập nhật `direction` / `origin` để tọa độ thế giới không đổi. Khi nạp: `shape` khớp tuyệt đối, `spacing` / `origin` lệch ≤ 1e-3 mm, `direction` lệch ≤ 1e-5. Test đọc lại bằng nibabel: affine CT = affine mặt nạ, `qform` ≈ `sform`, voxel mốc cùng tọa độ thế giới với SimpleITK; kiểm tay bằng 3D Slicer và ITK-SNAP ở `12.6`. Giao diện: 1 pixel PNG = 1 voxel, voxel chiếm ô `[x, x+1) × [y, y+1)`, một hàm `screenToVoxel` có test, đa giác tính theo tâm voxel (SPECS §11.3 `package`, §12.3). | Cao |
| **Y16** | "Chuẩn hình học y khoa" dễ bị hiểu là số đo đã kiểm định lâm sàng. Công cụ vẽ + đo trên CT, nếu dùng cho quyết định lâm sàng, có thể bị xếp vào phần mềm thiết bị y tế (SaMD); mặt nạ `ai_edited` / `manual` dễ bị coi là "ground truth". | Gọi là "chuẩn y khoa"; gọi là "bảo toàn hình học" kèm tuyên bố phạm vi | **"Bảo toàn hình học"** nghĩa là: lưới voxel, spacing, affine và đơn vị mm được giữ nguyên qua mọi bước, số đo tái lập được từ cùng mặt nạ. **Không** nghĩa là: số đo đã kiểm định lâm sàng, tuân theo RECIST / Fleischner / Lung-RADS, hay dùng để ra quyết định điều trị. Mặt nạ chỉnh tay là chú thích của người dùng, không phải nhãn chuẩn. Tuyên bố `Y9` có trên giao diện, trong `package.json` (`disclaimer`) và trong mọi tệp xuất; dữ liệu và chỉnh sửa của người dùng không được dùng để huấn luyện lại (SPECS §11.3 `measure`, §14.4). | Cao |
| **Y17** | Toàn vẹn ≠ xác thực: `SHA256SUMS` chỉ phát hiện tệp hỏng; ai cũng sửa được mặt nạ rồi tính lại băm, hoặc sửa `origin: "manual"` thành `"ai"` trong `package.json`. | Chữ ký HMAC bằng khóa máy chủ (không dùng được giữa các bản triển khai, khó xoay khóa); chữ ký bất đối xứng theo bản triển khai; chấp nhận không xác thực | **v1 không xác thực**: giao diện gắn nhãn thông tin nguồn gốc đọc từ gói là "tự khai báo, chưa xác thực"; mọi số đo và `ai_vs_edited` luôn **tính lại** từ dữ liệu ảnh / mặt nạ thay vì tin JSON. Ký số gói là mục mở rộng `M9` (SPECS §11.3 `package`). | TB |
| **Y18** | Mất chỉnh sửa: phiên hết TTL 60 phút khi bác sĩ đang vẽ, tải lại trang làm mất lịch sử Undo, hai tab cùng sửa một phân đoạn ghi đè lẫn nhau. | TTL cố định; TTL trượt + cảnh báo; lưu lịch sử chỉnh sửa trên server | **TTL trượt theo hoạt động**, cảnh báo 5 phút trước khi hết hạn kèm nút tải gói; `revision` + `base_revision`, lệch → `409`; Undo / Redo ở client (mất khi tải lại trang, nhưng bản đã lưu trên server còn tới hết TTL); gói kết quả là cách duy nhất giữ kết quả lâu dài (SPECS §12.2, §12.3). | TB |
| **Y19** | *(phát hiện khi viết 11-W1, 2026-12-09)* 11 scan LUNA16 nằm sấp (`.mhd` direction `-1 0 0 0 -1 0 0 0 1`, cùng nhóm `P1-BUG2`) được `preprocess_luna16` (đóng băng) cắt patch trên **mảng gốc chưa lật** — mô hình đã thấy các ca này xoay 180° trong mặt phẳng; còn `caafseg.io` ép **mọi** ảnh về hướng chuẩn LPS (direction đơn vị) trước khi cắt. | Giữ hướng gốc khi phục vụ (để khớp từng bit cả 11 ca); ép hướng chuẩn | **Ép hướng chuẩn** đúng SPECS §11.3 (hướng của đa số dữ liệu huấn luyện — LUNA16 hướng đơn vị và toàn bộ LIDC/NSCLC IOP `[1,0,0,0,1,0]`; tọa độ thế giới không đổi nên mặt nạ vẫn chồng khít DICOM gốc). Golden test §11.4 chỉ chọn ca LUNA16 hướng đơn vị; 5 NSCLC + 5 LUNA16 trùng từng bit. Không sửa mã đóng băng; nếu cần, đánh giá riêng 11 ca nằm sấp ở `click_eval` mở rộng. | Thấp |
| **Y20** | *(thực đo trên Colab khi chạy notebook 13, 2026-12-09)* Cổng parity `max|Δprob| ≤ 1e-4` (SPECS §11.2) quá chặt cho sai số làm tròn fp32 giữa ONNX Runtime CPU và PyTorch CPU: thứ tự cộng dồn khác nhau trong softmax của PAM (4.096 vị trí) và MatMul lớn. Trên 256 patch NSCLC: `lidc/baseline_resunetpp` (không PAM) `2,2e-5`, `lidc/pcam_dice` `9,4e-5`, `lidc/caaf_laplacian` `1,1e-4` → bị chặn dù **`bin_agree = 1,0`** (mặt nạ trùng 100%). | Giữ `1e-4` và tắt tối ưu đồ thị ORT khi kiểm parity (không còn đo đúng runtime phục vụ); tính tham chiếu fp64; nới ngưỡng xác suất | **Nới `max|Δprob|` lên `1e-3`**, **giữ** `≥ 99,99%` pixel nhị phân trùng — điều kiện quyết định mặt nạ. `1e-3` trùng dung sai golden test §11.4. Đây là dung sai số học, không phải chỉ số hiệu năng, nên không ảnh hưởng việc chọn mô hình §11.6. Sửa `PARITY_MAX_ABS` [F] trong `src/export_bundle.py`, test, SPECS §11.2 + Phụ lục C, tiêu chí 11.1 ở PLAN; notebook 13 chạy hết danh sách và in bảng đạt/trượt thay vì dừng ở run trượt đầu tiên. | Thấp |

---

## I5. Phát hiện nốt phổi tự động 3D (`SCPM-Net`) & Ghép nối 2 giai đoạn (`Z1–Z12`, Phase 15–18 — ghi 2026-12-15, trước khi viết code)

> Tài liệu tham chiếu: *SCPM-Net: An Anchor-Free 3D Lung Nodule Detection Network using Sphere Representation and Center Points Matching* (`docs/PDF/2104.05215v2.pdf`, Luo, Song, Wang et al., *Medical Image Analysis* 2022). Lộ trình triển khai thuộc **Chặng D (`Phase 15 → Phase 18`)**: dựng Baseline `v1.0.0` chạy được trước (`CP-15`) → gắn vào ứng dụng Web (`CP-16`) → dựng bộ đánh giá chuẩn hóa ghép nối `Detector → CAAF-ResUNet` (`CP-17`) → cải tiến từng khối & thay nóng mô hình (`CP-18`). Mọi lỗ hổng kỹ thuật dưới đây được phân tích $n \ge 3$ phương án và chốt phương án tối ưu trước khi viết mã.

| ID | Vấn đề / Lỗ hổng kỹ thuật | Các phương án giải quyết ($n \ge 3$) | Giải pháp tối ưu được chọn & Căn cứ lý thuyết / thực tiễn | Mức |
|---|---|---|---|---|
| **Z1** | **Suy biến hình học & nổ đạo hàm `NaN` trong $L_{SIoU++}$ (Eq. 4–15 của `SCPM-Net`)**: (1) Eq. 4–6 chia cho $2 r^a d^{AB}$, $2 r^b d^{AB}$, $2 r^a r^b$ → chia cho 0 khi tâm dự đoán trùng tâm thật ($d^{AB} \to 0$) hoặc bán kính dự đoán $r^a \le 0$; (2) bài báo chỉ xét 2 nhánh ($d^{AB} > r^a + r^b$ và phần còn lại), **bỏ sót hoàn toàn miền lồng nhau** ($d^{AB} \le \|r^a - r^b\|$, cầu nhỏ nằm trọn trong cầu lớn): khi đó công thức chỏm cầu Eq. 7–9 cho thể tích sai và tỷ số trong Eq. 6 vượt ngoài $[-1, 1]$ làm `arccos` ở Eq. 14 trả `NaN`; (3) ngay sát tiếp điểm $\cos(\phi^{ab}) \to \pm 1$, đạo hàm $\frac{d}{dx}\arccos(x) = -1/\sqrt{1-x^2} \to -\infty$ gây nổ gradient dưới `fp16` AMP. | **(A)** Cài nguyên văn Eq. 4–15 của bài báo;<br>**(B)** Bỏ hẳn $L_{SIoU++}$, chỉ dùng SmoothL1 bán kính + L2 offset ở mọi phase;<br>**(C)** Bắt buộc $r^a > 0$, tách đủ **3 miền hình học** chính xác của 2 hình cầu, tính loss ở `fp32` và kẹp miền `arccos`. | **Chọn (C) `[F]`**: (1) Đầu ra bán kính ép dương chặt $r^a = \mathrm{softplus}(\hat{r}) + r_{\min}$ ($r_{\min} = 1{,}0\text{ mm}$); (2) Đặt $d^{AB} = \sqrt{\|A - B\|_2^2 + \varepsilon^2}$ ($\varepsilon = 10^{-6}$) và tách đủ **3 miền**: miền rời nhau ($d^{AB} \ge r^a + r^b \Rightarrow \|S^a \cap S^b\| = 0, \eta = 0$), **miền lồng nhau** ($d^{AB} \le \|r^a - r^b\| \Rightarrow \|S^a \cap S^b\| = \frac{4}{3}\pi \min(r^a, r^b)^3, \eta = 0$), và miền cắt nhau thật sự ($\|r^a - r^b\| < d^{AB} < r^a + r^b$); (3) Tính toàn bộ $L_{SIoU++}$ ở `fp32` (`autocast(enabled=False)`) và `clamp` đối số `arccos` vào $[-1 + 10^{-5}, 1 - 10^{-5}]$. Bắt buộc có unit test kiểm tra giá trị + gradient hữu hạn (`0 NaN/Inf`) trên đủ 5 ca biên hình học. *(Baseline Phase 15 đặt $\lambda_s = 0$ để đối chứng sạch; Phase 18 bật $\lambda_s = 2$).* | **Rất cao** |
| **Z2** | **Rò rỉ dữ liệu chéo giữa Stage 1 (Detector) và Stage 2 (`CAAF-ResUNet`) & xử lý `annotations_excluded.csv`**: (1) LUNA16 gốc chia 10-fold theo `subset0..9`, khác với chia tập `train/val/test` theo `patient_id` đã đóng băng ở `data/splits/luna16.json` của `CAAF-ResUNet` — nếu train Detector theo `subset0..8` thì ~90% bệnh nhân `test` của `CAAF-ResUNet` bị lộ vào tập train Detector; (2) LUNA16 có `annotations_excluded.csv` (nốt $< 3\text{ mm}$, nốt 1–2 bác sĩ, tổn thương phụ): theo chuẩn FROC LUNA16, phát hiện trúng vùng này không tính TP nhưng cũng **không phạt FP** — nếu ép làm mẫu âm lúc train sẽ dạy sai mô hình. | **(A)** Chia 10-fold theo `subset0..9` như bài báo SCPM-Net (gây rò rỉ sang `CAAF-ResUNet` + tốn 10× GPU);<br>**(B)** Chia ngẫu nhiên một bộ split mới riêng cho Detector;<br>**(C)** Khóa cứng theo đúng `patient_id` của `data/splits/luna16.json` và đưa `annotations_excluded.csv` vào tập `ignored`. | **Chọn (C)**: (1) Mọi bệnh nhân thuộc `val` và `test` trong `data/splits/luna16.json` được giữ nguyên làm `val`/`test` của Detector (**0% bệnh nhân `val`/`test` của `CAAF-ResUNet` xuất hiện trong `train` của Detector**); các scan LUNA16 không có nốt dương tính (chưa có trong `patches.csv` Phase 5) được phân vào `train`/`val`/`test` theo `patient_id` (tỷ lệ tương ứng, khóa SHA-256 trong `data/splits/detect_luna16.json`); (2) Mọi tọa độ trong `annotations_excluded.csv` đưa vào vùng **`ignored`** cả trong Center-Points Matching lúc train lẫn khi chấm FROC chuẩn LUNA16; (3) Giữ **66 BN `NSCLC-Radiogenomics`** độc lập 100% làm kiểm định ngoại viện; (4) Nếu gộp thêm scan LIDC ngoài LUNA16 ở Phase 18, chỉ lấy bệnh nhân `train` của `lidc.json` không trùng bất kỳ `patient_id` nào của `val`/`test`. | **Rất cao** |
| **Z3** | **Chuẩn hóa cường độ HU & Dung lượng thể tích 3D trên Google Drive / Colab**: Bài báo `SCPM-Net` (§3.5) chuẩn hóa *zero-mean unit-variance* (`z-score`) trên thể tích `1 mm³`; nếu lưu `float32` toàn bộ 3 tập tốn > 120 GB (vượt ổ `/content/` Colab L4 ~80–110 GB), còn nếu lượng tử hóa sớm sang `uint8` cố định `[-1000, 400] HU` thì mất độ chính xác `1 HU` và không bật lại được `z-score` đúng bài báo. | **(A)** Lưu `float32` (> 120 GB, tràn `/content/` Colab);<br>**(B)** Lượng tử hóa sớm sang `uint8` cửa sổ `[-1000, 400]` (~27–35 GB nếu tách riêng, mất độ mịn `1 HU`);<br>**(C)** Lưu **`int16` HU nguyên bản** (sau `floor_hu(-1000)` + cắt hộp phổi + nén `.npz`) kèm `hu_mean`/`hu_std` của khối phổi, và chọn `data.norm_mode ∈ {"zscore", "window"}` lúc nạp vào mạng. | **Chọn (C) `[P, A]` *(cập nhật 2026-12-16)***: Thực đo trên 3 ca CT thật cho thấy `.npz` nén **`int16` HU nguyên bản** chỉ nặng ~24–31 MB/scan (`1,70×` so với `uint8`, không chênh đáng kể so với `int16` cắt cửa sổ), bảo toàn **100% độ phân giải `1 HU` gốc** (0 lượng tử hóa) và cho phép tách độc lập hoàn toàn 3 thư mục trên Drive: `luna16/` (~21–27 GB), `lidc/` (~24–31 GB), `nsclc/` (~1,5–2,0 GB). Khi train trên Colab L4 chỉ chép 1 tập + `nsclc` (~23–33 GB) gọn trong `/content/`. Mặc định **`data.norm_mode: "zscore"`** `(hu - hu_mean) / max(hu_std, 1e-6)` bám sát nguyên văn §3.5 bài báo (đồng thời hỗ trợ `norm_mode: "window"` `[-1000, 400] HU → [0, 1]` không cần tiền xử lý lại); `bundle.yaml` ghi rõ `preproc_version: 2`, `norm_mode` để train ↔ serve khớp 100%. | **Rất cao** |
| **Z4** | **Cắt cụt khối u sát màng phổi / thành ngực (*juxta-pleural*) khi tách phổi**: Trên NSCLC (Phase 10) có nhiều khối u 15–29 mm dính chặt thành ngực có HU $\approx +30$ giống cơ thành ngực. Nếu xóa nền theo mặt nạ khí (`HU < -320`) hoặc crop sát rìa khí, khối u dính thành ngực sẽ bị cắt mất trước khi vào Detector. | **(A)** Không tách phổi, quét toàn bộ khối CT (chậm gấp 3×, nhiều FP ở xương/bàn chụp);<br>**(B)** Dùng mạng U-Net `lungmask` ngoài (kéo `torch` vào `app/backend`, vi phạm §12.1);<br>**(C)** Chỉ dùng vùng khí nội cơ thể để tìm **Hộp bao chữ nhật 3D (*3D Bounding Box*) cộng lề an toàn `20 mm`**, giữ nguyên 100% giá trị HU thật bên trong hộp. | **Chọn (C)**: Thuật toán thuần `numpy` + `scipy.ndimage` (dùng chung cho cả train và `caafseg/detect.py`, không `torch`, chạy ~0,3 s/ca): tách khí nội cơ thể (`-1000 < HU < -320`, loại khí thông biên ngoài, đóng hình thái học) → lấy hộp bao 3D `[z0:z1, y0:y1, x0:x1]` mở rộng **`margin = 20 mm`** mỗi chiều (kẹp trong biên ảnh; nếu không tách được 2 lá phổi hợp lệ thì fallback lấy toàn ảnh kèm cờ cảnh báo). Không zero-out mô mềm trong hộp nên nốt sát thành ngực / trung thất được giữ nguyên 100%. Kiểm tra bắt buộc ở `15.1`: **100% nốt thật LUNA16 (1.186/1.186) và NSCLC (66/66) nằm trọn trong hộp bao với lề thực tế ≥ 8 mm**. | **Cao** |
| **Z5** | **Bất ổn `BatchNorm3d` ở batch nhỏ trên 1 GPU L4 & thiết kế khối cấu hình sâu (kênh, Coordinate Maps)**: Bài báo dùng 8×1080Ti với `batch_size = 24`; trên 1 GPU L4 24 GB với patch `96³`, batch vật lý là `4–6` làm `BatchNorm3d` nhiễu mạnh. Ngoài ra bài báo không ghi cứng số kênh từng tầng và tạo Coordinate Maps trên toàn ảnh trước khi crop. | **(A)** Giữ `BatchNorm3d` với `bs = 4`, kênh lớn cố định `[32, 64, 128, 256]`;<br>**(B)** Dùng `InstanceNorm3d` và bỏ hẳn Coordinate Maps;<br>**(C)** Dùng **`GroupNorm` (8 nhóm)** + `gradient_accumulation` (`effective_bs = 24`), cấu hình hóa toàn bộ số kênh / SE-3D / Coordinate Maps / 2-level head qua YAML. | **Chọn (C) `[A]`**: (1) `GroupNorm(8, C)` ổn định tuyệt đối ở mọi `batch_size` vật lý (`2–6`) và xuất ONNX chuẩn (opset 17/18); dùng `grad_accum` để giữ `effective_bs = 24`; (2) Mọi khối đều bật/tắt qua `configs/detect/*.yaml`: **Baseline `Phase 15`** (`scpm_baseline.yaml`) dùng `channels: [16, 32, 64, 128]`, 1 mức đầu ra `stride = 4` (`24³`), `se_3d: false`, `coord_maps: false`, `loss_siou_weight: 0.0` (nhẹ, chạy CPU nhanh, cô lập rõ hiệu quả nâng cấp); **Phase 18** bật dần `coord_maps: true` (3 kênh tọa độ tương đối `(z, y, x) ∈ [0, 1]` chuẩn hóa theo **hộp bao phổi**, truyền thành đầu vào `[N, 4, 96, 96, 96]` và `AvgPool3d` nội bộ xuống `48³, 24³, 12³, 6³`), `se_3d: true`, `dilated_fusion: true`, `two_level_head: true` (`24³ + 48³`), `channels: [24, 48, 96, 192]`. | **Cao** |
| **Z6** | **Vùng đệm `ignored` mơ hồ trong *Top-$K$ Center-Points Matching* ($K=7$) & OHEM (§3.2, §3.4)**: Bài báo nói chọn $K=7$ điểm gần tâm nhất làm $\mathcal{P}$ và *"một lượng điểm quanh $\mathcal{P}$ đưa vào tập bỏ qua $\mathcal{I}$"*, không cho công thức bán kính $\mathcal{I}$. Nếu $\mathcal{I}$ quá hẹp, các điểm trong lòng khối u lớn (25 mm) bị gán vào $\mathcal{N}$ và bị OHEM chọn làm "âm khó", tự triệt tiêu đỉnh tâm. | **(A)** Không có vùng $\mathcal{I}$ (mọi điểm ngoài $K=7$ là âm);<br>**(B)** Bán kính $\mathcal{I}$ cố định 2 ô lưới cho mọi kích thước nốt;<br>**(C)** Bán kính $\mathcal{I}$ thích ứng theo bán kính thật $r^*$ của từng nốt: $d(p, c^*) \le \max(r^*, 1{,}5 R)$. | **Chọn (C) `[A]`**: Trên lưới đặc trưng bước $R \in \{4, 2\}\text{ mm}$: (1) Tập dương $\mathcal{P}$ của mỗi nốt $(c^*, r^*)$ gồm đúng $K=7$ điểm lưới gần $c^*$ nhất có khoảng cách $\le \max(r^*, \sqrt{3}R)$ (nếu 1 điểm gần 2 nốt thì gán cho nốt gần hơn); (2) Tập bỏ qua $\mathcal{I}$ gồm mọi điểm $p \notin \mathcal{P}$ có $d(p, c^*) \le \max(r^*, 1{,}5 R)$ cộng mọi điểm nằm trong bán kính của `annotations_excluded.csv`; (3) Trên các điểm âm ứng viên còn lại $\mathcal{N}_{\text{cand}}$, OHEM chọn đúng $N = \min(\|\mathcal{N}_{\text{cand}}\|, n \cdot \max(M, 1))$ ($n=100$, $M = \|\mathcal{P}\|$) điểm có loss phân loại cao nhất vào $\mathcal{N}'$, phần còn lại đặt trọng số $w_j = 0$. | **Cao** |
| **Z7** | **Độ trễ CPU & Trần RAM 3 GB khi chạy cả Detector 3D và Segmentor 2D trong 1 tiến trình Backend**: Bài báo (§3.5) trượt cửa sổ `96³` với `stride = 24` (~792 cửa sổ/phổi) → chạy GPU mất 8,37 s nhưng chạy CPU 4 luồng mất 3–6 phút. Đồng thời giữ 2 phiên ONNX trong `uvicorn --workers 1` có nguy cơ vượt trần RAM 3 GB (`Y7`). | **(A)** Giữ cứng `stride = 24` trên CPU (mất 3–6 phút/ca);<br>**(B)** Giảm độ phân giải xuống `2×2×2 mm³` (mất nốt nhỏ 3–5 mm);<br>**(C)** Giữ `1×1×1 mm³` + crop hộp bao phổi + cấu hình `sw_stride` tách bạch (`stride = 48` hoặc `64` trên CPU, chồng lấp $\ge 32\text{ mm} > 30\text{ mm}$) + `DET_MAX_BATCH = 1`. | **Chọn (C)**: Với patch `96 mm` và `stride = 64 mm` (chồng lấp `32 mm`), **mọi nốt đường kính ≤ 30 mm luôn nằm trọn 100% trong ít nhất một cửa sổ trượt**, trong khi số cửa sổ trên hộp phổi điển hình giảm từ ~792 xuống **~48–64 cửa sổ** (nhanh hơn **~12–15×**, đưa độ trễ CPU 4 luồng về **~8–22 giây/ca**). Tại `15.4`, đo thực nghiệm bảng đánh đổi FROC/CPM vs giây/ca và RAM đỉnh cho `stride ∈ {32, 48, 64}` và `batch ∈ {1, 2, 4}` để chốt vào `bundle.yaml.runtime`. Tổng RAM đỉnh của tiến trình backend khi nạp đồng thời cả 2 bundle (`caafseg` + `caafdet`) bắt buộc **≤ 2,2 GB (< trần 3 GB)**. | **Cao** |
| **Z8** | **Sai số lệch lát khi ánh xạ tọa độ ngược 4 tầng từ Detector sang `CAAF-ResUNet`**: Từ ô lưới đặc trưng `j` + offset `v_j` → khối crop phổi `1 mm` → khối resample `1 mm` → chỉ số voxel nguyên `(z, y, x)` của `caafseg.io.Volume` (hướng chuẩn LPS). Nhầm quy ước tâm voxel `(i + 0.5)` vs góc voxel `i` hoặc thứ tự trục `(X, Y, Z)` của SimpleITK vs `(Z, Y, X)` của NumPy sẽ làm lệch 2–5 lát trên CT lát dày `2,5 mm`. | **(A)** Nội suy tỷ lệ kích thước mảng `idx * shape_orig / shape_1mm`;<br>**(B)** Viết riêng 2 bản công thức ở `src/detect/` và `app/backend/`;<br>**(C)** Một module hình học thuần duy nhất dùng chung giữa train và serve, tính đúng tâm vật lý ITK kèm unit test khứ hồi `< 1e-5 mm`. | **Chọn (C)**: Đặt toàn bộ phép resample SimpleITK và biến đổi tọa độ thuận/nghịch `orig_zyx ↔ crop_1mm_zyx ↔ grid_offset` trong **một module thuần không phụ thuộc `torch`** (`src/detect/coords_3d.py`, được `app/backend/caafseg/detect.py` gọi trực tiếp giống cách gọi `src.data.ct_utils` ở `Y1`). SimpleITK `ResampleImageFilter` giữ nguyên `Origin` (tâm voxel `[0,0,0]`) và `Direction = I` (LPS), nên $p_{\text{mm}} = \text{idx}_{\text{orig}} \odot s_{\text{orig}} = (\text{idx}_{\text{crop}} + \text{crop\_start}) \odot s_{1\text{mm}}$. Unit test khứ hồi bắt buộc đạt sai số **`< 1e-5 mm`** trên spacing bất đối xứng `(2.5, 0.62, 0.62)`. | **Rất cao** |
| **Z9** | **Xung đột hợp đồng Registry giữa 2 tác vụ (`segment` vs `detect`)**: `app/models/registry.yaml` (Phase 11) quy định cứng *"đúng 1 bundle `production`"* và kiểm `interface_version = 1` cho tensor 2D `[N, 1, 64, 64]`. Đưa Detector 3D vào chung `registry.yaml` sẽ làm gãy `validate_registry` và các test đã ký ở `CP-11`. | **(A)** Sửa schema `registry.yaml` cũ và sửa các test `CP-11`;<br>**(B)** Hardcode đường dẫn `.onnx` của Detector, bỏ qua cơ chế bundle/registry;<br>**(C)** Dùng cùng chuẩn thư mục bundle (`bundle.yaml` có `task: detect` + `SHA256SUMS`), quản lý qua tệp tách biệt **`app/models/registry_detect.yaml`** kèm *graceful degradation*. | **Chọn (C)**: Tạo `app/models/registry_detect.yaml` (biến môi trường `DETECT_REGISTRY_PATH`, lưu trong `MODEL_STORE` tại `models/caafdet-<ds>-<cfg>/<ver>/`). Giữ nguyên 100% mã và test `CP-11`/`CP-12` của `registry.yaml`. Đặc biệt: khi `registry_detect.yaml` chưa có `production` (hoặc môi trường CI chỉ test phân đoạn), backend vẫn khởi động xanh, `/api/v1/info` trả `detector_available: false, detector_model: null`, endpoint `/detect` trả `503 detector_unavailable`, và giao diện tự disable nút Quét tự động kèm thông báo rõ. | **Cao** |
| **Z10** | **Gộp dự đoán trùng lặp giữa các cửa sổ trượt chồng lấp & giữa 2 đầu ra `24³ + 48³`**: Ghép bản đồ nhiệt `float32` toàn phổi trong RAM vừa tốn bộ nhớ vừa làm nhòe đỉnh ở biên cửa sổ; còn box-NMS truyền thống không khớp hình học hình cầu của `SCPM-Net`. | **(A)** Ghép trung bình bản đồ nhiệt toàn phổi trong RAM;<br>**(B)** Lọc khoảng cách tâm cố định (ví dụ `10 mm`);<br>**(C)** Lấy đỉnh cục bộ `3D MaxPool(3×3×3)` ngay trên từng cửa sổ + bỏ biên đệm nội bộ → chạy **3D Sphere NMS (`SIoU++` / tâm-trong-bán-kính)** trên danh sách ứng viên. | **Chọn (C)**: Trên mỗi cửa sổ (và mỗi mức đầu ra `24³`, `48³`), lấy các đỉnh cực đại cục bộ `M_C == MaxPool3D(M_C, 3)` có `score ≥ score_min` (bỏ dải rìa 8 mm ở các mặt cửa sổ nằm bên trong hộp phổi để tránh nhiễu padding biên), đổi ngay sang danh sách cầu `(z_mm, y_mm, x_mm, r_mm, score)` (chỉ vài KB RAM), sau đó chạy **3D Sphere NMS** sắp giảm theo `score`: loại cầu $b$ nếu $SIoU(a, b) > \tau_{\text{nms}}$ (mặc định `0.2`) hoặc $d^{AB} \le \max(r^a, r^b, 3{,}0\text{ mm})$. | **Cao** |
| **Z11** | **Thiết kế UX nút "Quét tự động" trên ứng dụng CPU & truy vết nguồn gốc điểm khởi tạo**: Tự động chạy `CAAF-ResUNet` cho tất cả 10 ứng viên sẽ khóa CPU ~80–120 s; không phân biệt mặt nạ AI sinh từ bác sĩ tự chấm với mặt nạ AI sinh từ điểm gợi ý tự động; nguy cơ bác sĩ ỷ lại (*automation bias*). | **(A)** 1 nút tự quét + tự phân đoạn toàn bộ ứng viên;<br>**(B)** Chỉ vẽ vòng tròn gợi ý, bắt bác sĩ tự chọn lại công cụ Click rồi bấm tay;<br>**(C)** **Luồng 2 bước có bác sĩ duyệt**: Quét ra danh sách Top-$K$ gợi ý → bấm dòng gợi ý để nhảy tới lát `z` xem xét → bấm **"Phân đoạn điểm này"** gọi `CAAF-ResUNet` kèm truy vết `seed_source`. | **Chọn (C)**: (1) `POST /api/v1/studies/{id}/detect` chỉ chạy Detector, trả danh sách gợi ý (`cid`, `zyx`, `score`, `diameter_mm`) + cờ cảnh báo, hiển thị thành bảng gọn bên phải và vòng tròn nét đứt mảnh đơn sắc trên lát `z` (tuyệt đối **không sửa / không làm `dirty`** các phân đoạn đang có); (2) Bác sĩ chọn 1 gợi ý → canvas nhảy tới `z` → bấm **"Phân đoạn điểm này"** gửi `POST .../segmentations` kèm `seed_source: "auto_detect"` và `detector_model: "id@ver"` lưu vào bản ghi phân đoạn và `package.json`; (3) Luôn hiện dòng nhắc: *"Gợi ý tự động có thể bỏ sót nốt hoặc báo nhầm mạch máu — không thay thế việc duyệt toàn bộ các lát CT"*. | **Cao** |
| **Z12** | **Định nghĩa thước đo đánh giá ghép nối 2 giai đoạn (`Detector → CAAF-ResUNet`) trên 66 BN NSCLC & kiểm soát thiên lệch chọn lọc**: Mỗi ca NSCLC chỉ có SEG vẽ 1 khối u mục tiêu (nhưng phổi có thể có nốt phụ thật khác không được vẽ SEG). Nếu chỉ chấm ứng viên Top-1 thì quá khắt khe khi Top-1 trúng nốt phụ còn u chính ở Top-2; nếu chỉ chấm *Oracle* tốt nhất trong Top-10 thì quá lạc quan. | **(A)** Chỉ chấm `Auto Top-1`;<br>**(B)** Chỉ chấm `Oracle Top-10`;<br>**(C)** Khóa cứng báo cáo song song **cả hai chế độ thực tế** (`Auto Top-1` tự động hoàn toàn & `Assisted Top-K` với `K ∈ {3, 5}` mô phỏng bác sĩ chọn từ 3–5 gợi ý đầu), tách rõ Dice toàn tập và Dice trên ca trúng, chọn siêu tham số chỉ trên `val` LUNA16. | **Chọn (C)**: Trong `caafseg/eval/e2e_eval.py` (Phase 17): (1) **`Auto Top-1`**: đưa ứng viên `score` cao nhất vào `CAAF-ResUNet`; (2) **`Assisted Top-K` (`K = 3, 5`)**: nếu trong $K$ gợi ý đầu có ứng viên rơi trúng khối u GT ($d(\hat{c}, c_{\text{gt}}) \le \max(r_{\text{gt}}, 3\text{ mm})$), chọn ứng viên có `score` cao nhất trong các ứng viên trúng đó đưa vào `CAAF-ResUNet`, ngược lại tính **`Miss` (`Dice 3D = 0`)**; (3) Báo cáo cả **Dice 3D toàn tập 66 BN** (ca trượt = 0) và **Dice 3D trên nhóm trúng** (đối chiếu trực tiếp với `click_eval` `71,4%` ở `11.5`), kèm KTC 95% bootstrap BN (`seed 2024`); (4) Mọi chọn lựa checkpoint / ngưỡng của Detector chỉ thực hiện trên `val` LUNA16 — tập `test` LUNA16 và 66 BN `NSCLC` chỉ dùng để chấm báo cáo & kiểm cổng không suy giảm ở Phase 18. | **Rất cao** |

---

## A. Bài báo tự mâu thuẫn (Giữ nguyên mã định danh lịch sử & cập nhật v3.0)

| ID | Vị trí | Mâu thuẫn | SPECS v3.0 chọn | Ảnh hưởng | Trạng thái |
|---|---|---|---|---|---|
| A1 | Figure 1 vs Mermaid cũ | Soi ảnh gốc `fig1_caaf_unet_architecture.png` thấy mũi tên tới `ATT1` đã xuất phát từ `RCM2` (`16×16`) | `ATT1` nhận **`RCM2`** (`16→8`), khớp Figure 1 gốc và ResUNet++ | TB | ✅ |
| A2 | §2.1 | Văn bản ghi "fuses bridge output (8×8×256) with deepest encoder features (8×8×256)" — mâu thuẫn với `MaxPool(2,2)` của `ATT1` trên Figure 1 | Theo Figure 1 (`ATT1` nhận `x3` từ `RCM2`) | TB | ✅ |
| A3 | **§2.1 & §2.2 vs Fig. 1** | §2.2 ghi *"AAF-based upsampling blocks"*, nhưng Figure 1 vẽ rõ **`Attention Module` kiểu ResUNet++** | Theo **Figure 1**: `AttentionModule` ở decoder, `AAF` chỉ ở encoder (biến thể khác để ở `S4`) | **Cao** | ✅ |
| A4 | Figure 1 §2 | `conv_Attention` ghi `Conv2D(k=1, p=1)` làm lệch kích thước +2 px | Sửa thành `padding=0` | Thấp | ✅ |
| A5 | §2.2 & Alg. 1 | §2.2 nói AAC nhận bản giảm mẫu của `X` (`C=1` $\Rightarrow C/2 = 0$), Alg. 1 nhận feature map $C$ kênh | AAC nhận **`F0 = stem(x)` (`C=32`)** | TB | ✅ |
| A6 | Eq. 19/25 vs Eq. 21/28 | Sobel/Laplacian lấy tổng hay trung bình theo pixel | Lấy **trung bình** (**E**: Fig. 2a/b bắt đầu ~0,7) | TB | ✅ |
| A7 | Eq. 16–17 vs Eq. 30 | Hai bộ kernel Sobel ngược dấu nhau | Không ảnh hưởng vì lấy độ lớn căn bậc hai | Thấp | ✅ |
| A8 | §2.5.4 | Gọi là Hausdorff (max, Eq. 29) nhưng công thức thực thi (Eq. 33–38) là trung bình khoảng cách có hướng (~ASSD) | Theo đúng Eq. 33–38 (trung bình) | TB | ✅ |
| A9 | Alg. 5 & văn bản | Alg. 5 ghi $P$ nhị phân, văn bản ghi *"fully differentiable"* (xem phân tích sâu tại **`N2`**) | Chuyển mặc định sang **`bidir_soft`** ($G(1-P)D_P$, đồng nhất Eq. 33 trên nhị phân & có đạo hàm phạt FN); giữ `soft_pg_detach_gp` và `karimi_sq` cho `S3` | **Rất cao** | 🔧 (`N2`) |
| A10 | §2.6.3 vs Table 6 | Exp. 2 ghi "LIDC-IDRI", nhưng Table 6 ghi **LUNA16, 1.200 ca** | Chạy LUNA16 (bắt buộc) + LIDC (khuyến nghị chạy đủ nếu dư units) | TB | ✅ |
| A11 | §4.1 | Ghép nhầm Dice `90.88%` (LUNA16) với Miss Rate `7.62%` (LIDC) trong cùng câu | Lấy số liệu từng ô trong Table 5 làm chuẩn | Thấp | ✅ |
| A12 | §2.1 vs Fig. 1 | Văn bản nhắc thêm nhánh GAP trong ASPP, Figure 1 không vẽ | Mặc định `aspp.gap: false` theo Figure 1, hỗ trợ bật qua config | TB | ✅ |
| A13 | Đánh số bảng | §3.4.1 và §4.3 gọi lệch số thứ tự Table 8 / Table 9 | Bỏ qua lỗi chế bản | Thấp | ✅ |

## B. Dữ liệu — Bài báo không tiết lộ

| ID | Hạng mục | SPECS v3.0 chọn | Ảnh hưởng | Cách chốt | Trạng thái |
|---|---|---|---|---|---|
| B1 | Cách chia train/test | Chia theo **bệnh nhân (`patient`)**, 0% rò rỉ | **Cao** | **X** (`S1`) | ✅ |
| B2 | Tập validation | 10% số bệnh nhân còn lại sau khi tách 1.200 patch test | TB | D | ✅ |
| B3 | Chọn nốt LIDC-IDRI | Cụm DICOM-SEG `Nodule <K>`, `min_readers=1`, `min_diameter_mm=0.0` [F] (**N7**) — thực đo **2.651 cụm / 14.696 lát** (`delta_vs_target=-432`, gần `15.128` nhất trong mọi tổ hợp khảo sát) | **Cao** | **E** P1 | ✅ |
| B4 | Gộp đa bác sĩ | Đồng thuận 50%: `votes >= max(1, ceil(0.5 * n_readers))` | **Cao** | D | ✅ |
| B5 | Mask của LUNA16 | Ánh xạ trực tiếp `DICOM-SEG` của LIDC sang lưới `.mhd` + khớp 1-1 `annotations.csv` (xem thêm **`N1`**, **`P1-BUG2`**) — thực đo **1.182/1.186 khớp (99,66%), 0 `multi_cand`** (đã sửa `P1-BUG1`), 4 `unmatched` | **Rất cao** | **E** P1 | ✅ |
| B6 | Chọn lát cắt patch | Mọi lát có `area_nodule_px >= min_mask_area_px`; chốt `min_mask_area_px=1` — thực đo `frac(area<5px)=1,61%`, `frac(area<10px)=4,4%` trên mẫu 682 patch | TB | **E** P1 | ✅ |
| B7 | Tâm cắt patch `64×64` | Mặc định trọng tâm 3D cố định (`center_mode: "3d"`), hỗ trợ `"2d"` (xem **`N6`**) và jitter `±8 px` (`S5`) — thực đo lệch tâm 3D vs 2D trung vị `1,0 px`, `p95=6 px`, `max=29 px` (LIDC) | **Cao** | D + **E** P1 | ✅ |
| B8 | Nốt khác lọt vào patch | `include_other_nodules: true` (gộp mask các nốt đạt chuẩn trong scan) — thực đo `2,49%` patch có nốt khác lọt vào | TB | **E** P1 | ✅ |
| B9 | Cửa sổ HU | Chốt `[-1000, 400] → [0, 1]` — thực đo HU trong mask: `p95=221`, `p99=777`, `frac(HU>150)=8,39%` không nhỏ $\Rightarrow$ giữ cửa sổ rộng hơn `[-1000, 150]` | TB | **E** P1 | ✅ |
| B10 | Resample spacing | Chốt `resample_mm: null` (giữ spacing gốc) — thực đo `PixelSpacing` LIDC trung vị `0,6986 mm`, `100%` scan `< 1 mm` | TB-Cao | **E** P1 | ✅ |
| B11 | Augmentation | Tắt mặc định (`augment: false`); hỗ trợ nhóm đẳng cự D4 bảo toàn EDT | TB | D | ✅ |
| B12 | Đúng 1.200 patch test | Lấy theo bệnh nhân; phần dư của bệnh nhân ranh giới đưa vào `dropped` | Thấp | D | ✅ |
| B13 | Số mẫu train thực tế | Ghi số thực tế vào `README.md` và thuyết minh rõ ở báo cáo Niên luận (xem **`N1`**) | TB | D | ✅ |
| B14 | Tập lâm sàng MEF-PN35 | Dữ liệu nội bộ BV ĐHYD TP.HCM, không công khai → không phục dựng; thay minh họa C1–C5 bằng các ca tương đương lọc từ LUNA16/LIDC | — | — | ✅ |
| B15 | Hệ tọa độ SEG ↔ `.mhd` | `TransformPhysicalPointToContinuousIndex` + nhánh tổng quát `world_to_voxel_batch` + nhánh đặt thẳng Prone (**`P1-BUG2`**); kiểm tra 100% 601 scan dương tính ở P1 — thực đo `n_general_frames=0`, `n_scan_errors=0` sau khi sửa | **Cao** | **E** P1 | ✅ |
| B16 | Bệnh nhân LIDC có >1 scan | Định danh theo `series_uid` + `scan_idx` trong `patch_id` | TB | D | ✅ |
| B17 | Nốt lớn chạm biên `64×64` | Lưu cờ `touches_border`, thống kê tỉ lệ ở P1 — thực đo `1,61%` patch chạm biên trên mẫu 682 patch | TB | **E** P1 | ✅ |

## C. Kiến trúc — Bài báo không tiết lộ

| ID | Hạng mục | SPECS v3.0 chọn | Ảnh hưởng | Trạng thái |
|---|---|---|---|---|
| C1 | Cấu trúc PAM / CAM | Theo DANet gốc (`pam_reduction=8`, `γ` khởi tạo `0`, softmax tính ở `fp32`) | TB | ✅ |
| C2 | AAF sau phép trộn | `Conv3×3` không kèm BN/ReLU theo Figure 1 | Thấp | ✅ |
| C3 | Bias của Q, K, V trong AAC | `qkv_bias: false` theo Eq. 3 | Thấp | ✅ |
| C4 | Nhánh tắt & giảm mẫu RCM | `Conv(stride=2)` ở nhánh chính + shortcut `Conv(stride=2) + BN` (`shortcut_kernel: 3`, tùy chọn `1` — xem **`N4`**) | TB | 🔧 (`N4`) |
| C5 | Upsample | `ConvTranspose2d(ch, ch, kernel_size=2, stride=2)` | Thấp | ✅ |
| C6, C13 | Kênh & kích hoạt `conv_Attention` | 1 kênh, mặc định `att_sigmoid: false` theo Figure 1 (xem **`N5`**) | TB | ✅ |
| C7 | Điểm lấy skip connection | Lấy **trước** khối AAF (`x1, x2, x3`) theo Figure 1 | TB | ✅ |
| C8 | Baseline `ResUNet++` | Dùng `SEBlock(reduction=8)` ở encoder, dùng chung decoder với CAAF để cô lập đúng hiệu quả khối chú ý encoder | TB | ✅ |
| C9 | `Position/Channel + ResUNet` | `aaf.mode = "pa"` / `"ca"` (giữ `Conv3×3` đầu ra của AAF) | TB | ✅ |
| C10, C11 | Khởi tạo & Dropout | Khởi tạo mặc định PyTorch; không dùng Dropout | Thấp | ✅ |
| C12 | Kênh ra của `UpSample` | Giữ nguyên `ch → ch` | Thấp | ✅ |
| C14 | Độ bão hòa `CAM` ở `64×64` | Đã kiểm chứng trong `test_grad_flow.py`: tỉ lệ gradient nhánh attention / value đạt `0.84`, học bình thường | TB | ✅ |

## D, E, F. Loss, Huấn luyện & Đánh giá

| ID | Hạng mục | SPECS v3.0 chọn | Ảnh hưởng | Trạng thái |
|---|---|---|---|---|
| D1–D5 | Dice theo mẫu (`eps=1e-6`), `λ=1.0`, zero-pad, `empty_value=90.51`, đơn vị pixel | Đã hiện thực hóa đầy đủ trong `src/losses/` và kiểm thử bằng tay ở `test_losses.py` | TB | ✅ |
| D6 | Loss của Table 7 & lỗ hổng Ablation | Table 7 dùng `dice` cho 4 dòng đầu; **bổ sung thêm `configs/caaf_dice.yaml`** để tách biệt hoàn toàn đóng góp của `AAC` và `Hausdorff` (xem **`N1`**) | **Cao** | 🔧 (`N1`) |
| E1–E7 | `batch_size=16`, AdamW `1e-4` (`wd=0.01`), `StepLR(30, 0.1)` (+ dự phòng `plateau`/`cosine` **`N3`**), `ckpt=last` (+ `best` ở `S2`), 3 seeds, bảo vệ `drop_last` khi `N % B == 1` (**`N8`**) | Chuẩn hóa trong `base.yaml`, `train.py` và `dataset.py` | TB-Cao | 🔧 (`N3, N8`) |
| F1–F6 | Ngưỡng `0.5`, metric theo patch, `std ddof=1`, dự đoán rỗng `Dice=0`, `mean_w1/w2`, Grad-CAM `aaf1..3` | Đã hiện thực hóa đầy đủ trong `metrics.py`, `evaluate.py`, `report.py`, `visualize.py` | TB | ✅ |

## G. Tiến trình giải quyết kỹ thuật qua các phiên bản

| Phiên bản | Các hạng mục đã giải quyết |
|---|---|
| v1.0 → v2.1 (`G1–G16`) | Hoàn thiện toàn bộ khung mã nguồn `src/`, `configs/`, 5 `notebooks/`, 12 tệp `tests/` (306 passed local), bỏ hoàn toàn `pylidc`, đọc trực tiếp IDC DICOM-SEG, hợp đồng AST `test_notebooks_contract.py`, SHA-256 `manifest.json`, checkpoint atomic. |
| **v3.0 (`G17–G20`)** | **G17**: Phát hiện và chốt giải pháp cho 9 điểm mù mới (`N1–N9`). **G18**: Thiết kế kiến trúc Tiền xử lý Hybrid (Local HDD→SSD 0 Compute Units + dự phòng Colab SSD-Batch) tránh bẫy 267k file Drive FUSE. **G19**: Chuẩn hóa bắt buộc thanh tiến trình `tqdm` + ước lượng `ETA` trên toàn bộ pipeline và tự ngắt runtime Colab bảo vệ quỹ 160 units. **G20**: Lập ma trận phân công đa tác tử (`Claude Code` / `Gemini Antigravity` / `Sinh viên`) và hệ thống Cổng kiểm soát `CP-0B → CP-9`. |

## H. Danh mục Thử nghiệm Độ nhạy (Phase 8b — Kích hoạt có điều kiện)

Chỉ kích hoạt nếu kết quả ở Cổng Phase 7 / Phase 8 lệch > 3 điểm % so với bài báo hoặc còn dư dả Compute Units muốn làm sâu sắc thêm chương Thực nghiệm của cuốn Niên luận:

| ID | Điểm mù kiểm chứng | Cấu hình chạy thử (trên LUNA16, `caaf_hausdorff`) | Chi phí ước tính (L4) |
|---|---|---|---|
| **S2** | `E3` (`last.pt` vs `best.pt`) | Chạy `11_colab_evaluate.ipynb` với `CKPTS = ["last", "best"]` | **0,05 unit** (~2 phút, không train lại) |
| **S3** | `N2 / A9` (`bidir_soft` vs `soft_pg_detach_gp` vs `karimi_sq`) | `--set loss.hausdorff_mode=soft_pg_detach_gp` (đối chứng với chuẩn mới `bidir_soft`) | **~0,6 unit** (~18 phút) |
| **S1** | `B1` (Chia theo bệnh nhân vs chia theo lát có rò rỉ) | `SPLIT_MODE = "slice"` $\to$ `data/processed_s1_slice/luna16/` | **~0,6 unit** (~18 phút) |
| **S6** | `N3` (`StepLR` vs `ReduceLROnPlateau` theo dấu vết Fig. 2) | `--set train.scheduler.name=plateau` | **~0,6 unit** (~18 phút) |
| **S5** | `B7 / N1` (Cắt dịch tâm `center_jitter_px: 8` kiểu BCBIC) | `center_jitter_px: 8` $\to$ `data/processed_s5_jitter/luna16/` | **~0,6 unit** (~18 phút) |
| **S4** | `A3` (`AttentionModule` vs `AAF` ở Decoder) | Bật nhánh thử nghiệm AAF trong decoder (nếu cần) | **~0,7 unit** (~20 phút + thêm code) |
