# KẾ HOẠCH KHẮC PHỤC SỰ CỐ CỔNG `CP-6` (`CP6-FIX-v2`) & PROMPT CHO `CLAUDE OPUS 5.5`

| Thuộc tính | Chi tiết |
|---|---|
| **Mã kế hoạch** | `CP6-FIX-v2` (khắc phục dứt điểm `ISSUE-CP6-01`, `ISSUE-CP6-02` và tối ưu vận hành `ISSUE-CP6-03`) |
| **Tài liệu sự cố gốc** | [CP6_ISSUE_REPORT_2026-11-30.md](./CP6_ISSUE_REPORT_2026-11-30.md) |
| **Ngày lập kế hoạch** | `2026-11-30 22:18:00` (`UTC+7`) |
| **Phân vai thực hiện** | **Làm (`Worker`)**: `Claude Opus 5.5` (`Effort: High`) $\to$ **Review bản vá**: `Gemini 4 Carbon` (`Effort: High`) $\to$ **Chạy GPU**: `Sinh viên` $\to$ **Ký duyệt `[x]` `CP-6`**: `Gemini 4 Neon` (`Effort: Medium/High`) |
| **Ràng buộc hợp đồng** | Giữ nguyên **100% danh sách 20 tham số CLI của `src.train`** và **Cell 1 của 5 Notebooks** theo `SPECS.md` Phụ lục A & B (`tests/test_notebooks_contract.py` xanh tuyệt đối) |

---

## 1. Đánh giá Các Phương án & Lý giải Lựa chọn Kiến trúc Tối ưu

Để phá vỡ triệt để **"Hố đen Điểm dừng giả Bão hòa Sigmoid + Bất biến Tỷ lệ"** (`Dice` kẹt ở `14/16 = 87.46%` do 2 patch nốt nhỏ/kính mờ bị chết ở `Dice = 0%`) đồng thời đưa quỹ đạo hội tụ về đúng chuẩn **Figure 2c** (`~1.6 – 2.4 → ~0.35 – 0.55`) và **Figure 3c** của bài báo, ta đối chiếu 3 phương án:

| Phương án | Mô tả | Ưu điểm | Nhược điểm / Rủi ro | Kết luận |
|---|---|---|---|---|
| **PA-1** *(Chỉ sửa `overfit()`)* | Chỉ tăng `lr = 1e-3` hoặc đổi batch khác trong `overfit()`, giữ nguyên `BoundaryAwareLoss`. | Qua được bài test `overfit` bề nổi. | **Nguy hiểm**: Che giấu lỗi thật! Khi vào Phase 7–8 train thật 100 epoch ở `lr = 1e-4`, cú sốc `bnd = 20–67 px` ở Epoch 1 vẫn sẽ đánh chết `~8–12%` các lát nốt nhỏ/kính mờ về `Dice = 0%`, kéo tụt kết quả Niên luận. | **Loại bỏ** |
| **PA-2** *(Đổi sang `karimi_sq`)* | Bỏ công thức Eq. 33–38 của bài báo, thay bằng `mean((P - G)^2 (D_G + D_P))`. | Mượt đạo hàm trên từng pixel. | Làm lệch thang đo loss `10–20 lần` (`~0.08` thay vì `1.6 – 2.4` của Figure 2c), mất tính trung thực với Algorithm 5 của bài báo gốc. | **Loại bỏ** *(chỉ giữ cho `S3`)* |
| **PA-3 *(ĐƯỢC CHỌN — TỐT NHẤT)*** | **Tổ hợp 3 Trụ cột Hiệu chỉnh `[F]`**:<br>1. Neo đạo hàm logit nhẹ `loss.bce_weight: 0.1` (`BCEWithLogits`) trong `BoundaryAwareLoss`.<br>2. Khởi động mềm hệ số biên `loss.boundary_warmup_epochs: 5` (`0 → 1` trong 5 epoch đầu; giữ nguyên `1.0` suốt Epoch `5 → 100` và trong `validate`).<br>3. Chuẩn hóa lịch `Cosine 1e-3 → 1e-4` (`wd=0`) + log từng patch (`min_dice`, `zero`) cho chế độ kiểm thử `overfit()`. | • Phá hủy hoàn toàn điểm dừng giả ở **mọi** giá trị logit ($z = -50$ vẫn có đạo hàm hằng `-0.10`).<br>• Phá tính bất biến co giãn bậc 0 của `d_PG` và điểm mù `TP = 0` của `SoftDice` trên đốm FP cô lập.<br>• Khớp sát thang đo Epoch 1 (`~1.6–2.4`) và Epoch 100 (`~0.35–0.55`, vì khi $P \to G$ thì `BCE → 0` và `warmup_scale = 1.0` suốt 96 epoch cuối!).<br>• Có thể tắt về `0.0 / 0` qua `--set` bất cứ lúc nào. | Cần cập nhật đồng bộ `test_config.py` và `test_losses.py` (khoảng 35 dòng test sạch). | **CHỌN THỰC THI** |

### Chứng minh Toán học cho Giải pháp PA-3

1. **Xóa sổ vĩnh viễn bão hòa Sigmoid trên nốt nhỏ/kính mờ**:
   Với $L_{\text{BCE}}(z, G) = -\frac{1}{HW}\sum_{i,j}\bigl[G_{ij}\log\sigma(z_{ij}) + (1-G_{ij})\log(1-\sigma(z_{ij}))\bigr]$, đạo hàm theo logit $z_{ij}$ là tuyến tính theo sai số xác suất (khử hoàn toàn thừa số suy giảm mũ $\sigma(z)(1-\sigma(z))$):
   $$\frac{\partial}{\partial z_{ij}}\bigl(\alpha_{\text{bce}} L_{\text{BCE}}\bigr) = \frac{\alpha_{\text{bce}}}{HW}\bigl(\sigma(z_{ij}) - G_{ij}\bigr)$$
   - Tại pixel nốt thật $(i,j) \in G_b$ bị tụt xuống $z_{ij} = -15$: thay vì đạo hàm `SoftDice`/`Hausdorff` bị nhân với $\sigma(-15) = 3 \times 10^{-7} \approx 0$, số hạng neo `bce_weight = 0.1` cung cấp gradient hằng định $-\frac{0.1}{HW}$ (**lớn hơn gấp `> 100.000 lần` ở vùng bão hòa**), kéo nốt thật vượt ngưỡng kích hoạt trở lại.
   - Tại pixel dương tính giả cô lập $(u,v) \notin G_b$ ($z_{uv} = +5$, khi `TP = 0` làm cả `SoftDice` lẫn `d_PG` đều có đạo hàm $\approx 0$): số hạng `bce_weight = 0.1` cung cấp gradient dương $+\frac{0.1}{HW}\sigma(z_{uv}) > 0$ dập tắt ngay đốm nhiễu giả.
   - Khi mô hình hội tụ ($P \to G$): $L_{\text{BCE}} \to 0$, nên tổng hàm mất mát ở Epoch `5 → 100` tiệm cận đúng tuyệt đối $L_{\text{Dice}} + \lambda L_{\text{boundary}}$ (`[P] Eq. 14`).

2. **Khớp quỹ đạo Figure 2c nhờ `boundary_warmup_epochs: 5`**:
   - Ở Epoch `e ∈ {1, 2, 3, 4}`, hệ số nhân biên trong `train_one_epoch` là `boundary_scale = e / 5` (`0.2, 0.4, 0.6, 0.8`); từ **Epoch `5 → 100` (`96%` thời lượng train)**, `boundary_scale = 1.0`.
   - Tại Epoch 1, thay vì chịu cú sốc `20.27` (hoặc `67.09`), `0.2 × L_Hausdorff + L_Dice` khởi đầu quanh mức **`~1.6 – 2.5`** (khớp sát đồ thị Figure 2c của bài báo!), cho phép `Dice + BCE` định vị chắc chắn 100% nốt phổi (`empty_pred_frac → 0`) trước khi `Hausdorff-EDT` phát huy 100% lực tinh chỉnh biên ở Epoch 5–100.
   - Trong hàm `validate()`, luôn giữ cố định `boundary_scale = 1.0` để thước đo `val_loss` đồng nhất tuyệt đối giữa mọi epoch (bảo vệ tính đúng đắn cho `ReduceLROnPlateau` ở `S6`).

---

## 2. Lộ trình Thực hiện 4 Bước (`Plan`)

- [x] **Bước 1 (`Worker` — `Claude Opus 5.5`, `Effort: High`)**: Thực thi bản vá `CP6-FIX-v2` theo đúng Prompt chuẩn ở **Mục 3** bên dưới (`configs/base.yaml`, `src/losses/bal.py`, `src/train.py`, `tests/test_config.py`, `tests/test_losses.py`, `tests/test_e2e_pipeline.py`, `docs/PLANNING/OPEN_ISSUES.md`) và chạy `uv run pytest -q` trên Local xanh 100% (`335 passed, 35 skipped, 0 failed`).
- [x] **Bước 2 (`Code Reviewer & Final Calibration` — `Gemini 4 Carbon`, `Effort: High`)**: Kiểm chứng thực tế trên Colab (`16:38 UTC`) cho thấy `CP6-FIX-v2` đã xóa sạch lỗi chết patch (`zero = 0/16` từ bước 25, `min_dice = 82.76%`), đạt `92.87%` ở bước 150 (thiếu `2.13%` do quầng giãn `ASPP 6/12/18` đầu kỳ và `CosineAnnealingLR(1e-3 → 1e-4)` bóp nghẹt LR cuối kỳ). Đã áp dụng nâng cấp dứt điểm **`CP6-FIX-v3`**: `loss.bce_weight: 0.2` + lịch 3 pha `overfit_lr_at` (`warmup 10% → giữ đỉnh 2.5e-3 tới 65% → cosine về 2e-4`, nâng tích phân LR tinh chỉnh biên `Φ_refine` gấp **5,85×** từ `0.0407 → 0.2379`) + warmup biên `0.2 → 1.0` trong 20% bước đầu + đo trọng số sau cập nhật bước cuối.
- [x] **Bước 2b (`Worker` — `Claude Opus 5.5`, kiểm chứng CPU local, `CP6-FIX-v4`)**: `CP6-FIX-v3` vẫn thoát mã `1` trên Colab; tái hiện trên CPU (`torch 2.15.0+cpu` trong venv tạm, dữ liệu thật `luna16/train.h5`) cho `94.46%` vì pha giữ đỉnh `2.5e-3` tới 65% làm Dice dao động ngược (`83.77% → 72.87% → 71.16%` ở bước 50/75/100). Sửa tối giản `overfit_lr_at()` thành warmup 10 bước → cosine một nhịp `2.5e-3 → 1e-5` (không giữ đỉnh; `configs/`, `src/losses/`, `src/models/`, CLI và notebook giữ nguyên). Kết quả CPU: seed 42 `96.66%`, seed 43 `97.11%`, `zero 0/16`, mã thoát `0`; trần seed 42 do patch #2 có mask 2 thành phần (xem `OPEN_ISSUES.md` `P6-BUG1`).
- [ ] **Bước 3 (`Operator` — `Sinh viên` trên Colab GPU `L4` Standard RAM — nhớ **TẮT High-RAM**!)**:
  - Mở `notebooks/10_colab_train.ipynb` mới trên Colab (**vào `Runtime → Change runtime type` chọn `L4 GPU` và gạt TẮT nút `High-RAM`** để không tốn thêm Compute Units).
  - Bật `RUN_PYTEST = True`, `SMOKE = True` (chỉ cần smoke 1 config `caaf_hausdorff` vì 11 configs đã kiểm ở Phiên 3, hoặc bật `SMOKE_ALL_CONFIGS = True` tùy ý — chỉ mất 2,5 phút), và **`OVERFIT_STEPS = 150`**.
  - Chạy thêm cell kiểm chứng `--resume` (`3 → 5` epoch) ở cuối notebook, rồi tải file kết quả lưu vào `data/colab_logs/10_colab_train_cp6_passed.ipynb` (tuyệt đối không lưu đè vào `notebooks/`).
- [ ] **Bước 4 (`Gate Sign-off` — `Gemini 4 Neon`, `Effort: Medium/High`)**: Gửi kết quả chạy cho `Gemini 4 Neon` xác nhận đủ 5 mục `6.1 → 6.5` và **trực tiếp tick `[x]` chốt Cổng `CP-6`** trong `docs/PLANNING/PLAN.md`, sẵn sàng bước ngay vào **Phase 7**!

---

## 3. Prompt Chuẩn Copy-Paste Giao `Claude Opus 5.5` (`Effort: High`)

*(Copy nguyên văn toàn bộ khối dưới đây dán vào **Claude Code — model `Opus 5.5` (`Effort: High`)**)*:

```text
Hãy đọc kỹ báo cáo điều tra sự cố `docs/ISSUES/CP6_ISSUE_REPORT_2026-11-30.md` và kế hoạch khắc phục `docs/ISSUES/CP6_REMEDIATION_PLAN.md`, cùng các tệp liên quan (`configs/base.yaml`, `src/losses/bal.py`, `src/train.py`, `tests/test_config.py`, `tests/test_losses.py`, `tests/test_e2e_pipeline.py`, `tests/test_notebooks_contract.py`, `docs/PLANNING/OPEN_ISSUES.md`).

Quy chế bắt buộc:
- Môi trường Local dùng `uv` (`uv run pytest -q`, `uv run python -m ...`).
- Bạn đóng vai Worker nên KHÔNG tự ý tick `[x]` vào `docs/PLANNING/PLAN.md`.
- TUYỆT ĐỐI KHÔNG thêm/bớt tham số CLI của `src/train.py` (giữ đúng 20 CLI args) và KHÔNG sửa Cell 1 của bất kỳ notebook nào trong `notebooks/` để giữ xanh 100% `tests/test_notebooks_contract.py`.

Hãy thực hiện chính xác bản vá `CP6-FIX-v2` gồm 5 hạng mục sau:

1. [`configs/base.yaml`] Trong khối `loss:`, bổ sung 2 khóa cấu hình mới kèm chú thích tiếng Việt gắn nhãn `[F]`:
   - `bce_weight: 0.1` — neo đạo hàm logit `BCEWithLogits` chống bão hòa sigmoid trên nốt nhỏ/kính mờ và phá điểm dừng giả bất biến tỷ lệ khi `TP = 0` (`0.0` để tắt).
   - `boundary_warmup_epochs: 5` — khởi động tuyến tính hệ số biên từ `0 → 1` trong 5 epoch đầu (`epoch / warmup_epochs`, từ epoch 5→100 bằng đúng `1.0`) để tránh cú sốc EDT đầu kỳ và khớp thang `~1.6–2.4` của Figure 2c (`0` để tắt).

2. [`src/losses/bal.py` — `BoundaryAwareLoss`]
   - Đọc `self.bce_weight = float(lc.get("bce_weight", 0.0))` và `self.boundary_warmup_epochs = int(lc.get("boundary_warmup_epochs", 0))` (ném `ValueError` nếu `< 0`). Dùng `.get(..., 0.0 / 0)` để tương thích ngược với các config rút gọn cũ, trong khi `base.yaml` đặt `0.1` và `5`.
   - Thêm phương thức `warmup_scale(self, epoch: int) -> float`: nếu `self.name == "dice"` hoặc `self.boundary_warmup_epochs <= 0` thì trả `1.0`; ngược lại trả `min(1.0, max(0.0, float(epoch) / float(self.boundary_warmup_epochs)))` (với `warmup=5`: epoch 1..5 trả `0.2, 0.4, 0.6, 0.8, 1.0`; epoch >= 5 trả `1.0`).
   - Mở rộng `forward(self, out: Any, batch: Mapping[str, torch.Tensor], *, boundary_scale: float = 1.0) -> tuple[torch.Tensor, dict[str, float]]`:
     + Bên trong `with torch.autocast(device_type=ref.device.type, enabled=False):`, tính `l_bce` ở `fp32`: nếu `isinstance(out, Mapping) and out.get("logits") is not None` thì dùng `F.binary_cross_entropy_with_logits(out["logits"].float(), mask)`, ngược lại dùng `F.binary_cross_entropy(prob.clamp(1e-6, 1.0 - 1e-6), mask)`.
     + Đặt `eff_lam = self.lam * float(boundary_scale)`.
     + Tính `total = l_dice + eff_lam * boundary + (self.bce_weight * l_bce if self.bce_weight > 0.0 else 0.0)`.
     + Ghi thêm `"bce": float(l_bce.detach().item())` và `"boundary_scale": float(boundary_scale)` vào dict `parts`.

3. [`src/train.py` — `train_one_epoch`, `validate`, `overfit`, `main`]
   - Trong `train_one_epoch(..., boundary_scale: float = 1.0)`: truyền `boundary_scale=boundary_scale` vào `criterion(out, batch, boundary_scale=boundary_scale)`. Tại vòng lặp epoch chính của `main()`, truyền `boundary_scale=criterion.warmup_scale(epoch)`.
   - Trong `validate(...)`: LUÔN gọi `criterion(out, batch, boundary_scale=1.0)` để thước đo `val_loss` đồng nhất tuyệt đối xuyên suốt mọi epoch 1..100 (không gây trôi giả tạo làm nhiễu `ReduceLROnPlateau`).
   - Trong `overfit(cfg, loaders, device, steps, logger, *, lr_overridden: bool = False)` (truyền `lr_overridden=("train.optimizer.lr" in overrides)` từ `main()`):
     + Nếu `not lr_overridden`: dùng `overfit_lr = max(float(opt_cfg["lr"]), 1e-3)` và `weight_decay = 0.0` kèm `CosineAnnealingLR(optimizer, T_max=max(1, int(steps)), eta_min=float(opt_cfg["lr"]))` để ngân sách ngắn `--overfit-steps 150` hội tụ đủ biên độ logit mà không bị `weight_decay` cản trở; nếu `lr_overridden=True` thì tôn trọng đúng `lr` và `weight_decay` của `opt_cfg`.
     + Áp khởi động biên theo bước trong `overfit`: nếu `criterion.name != "dice" and criterion.boundary_warmup_epochs > 0` thì `b_scale = min(1.0, float(step) / max(1, int(0.3 * steps)))`, ngược lại `1.0` (đảm bảo 70% số bước cuối — gồm cả bước đánh giá cuối cùng `step == steps` — chạy với `boundary_scale == 1.0` đầy đủ 100%).
     + Nâng cấp dòng log chẩn đoán mỗi mốc trong `overfit()` để in rõ: `loss`, `dice`, `bnd`, `bce`, `Dice(batch)`, `min_dice` (Dice thấp nhất trong các patch của batch) và số patch có `Dice == 0` (`zero k/B`).

4. [Cập nhật & bổ sung Unit Tests trong `tests/`]
   - `tests/test_config.py`: cập nhật `test_base_yaml_values` kiểm tra `loss["bce_weight"] == 0.1` (`float`) và `loss["boundary_warmup_epochs"] == 5` (`int`).
   - `tests/test_losses.py`:
     + Cập nhật `test_bal_parts_and_total` khớp công thức `parts["dice"] + 0.7 * parts["boundary"] + cfg["loss"]["bce_weight"] * parts["bce"]` và kiểm tra cả trường hợp `bce_weight = 0.0`.
     + Thêm test `test_bal_warmup_scale_and_boundary_scale`: kiểm tra `warmup_scale` tại các epoch `1, 3, 5, 10` (cả với `dice+hausdorff` và `dice`) và kiểm tra truyền `boundary_scale=0.2` vào `forward`.
     + Thêm test `test_bce_anchor_prevents_dead_sigmoid_vanishing_grad`: tạo ca 1 nốt nhỏ có `logits = -15.0` trên vùng nốt `G` và `+5.0` tại 1 điểm nhiễu ngoài `G`; chứng minh khi `bce_weight = 0.0` thì `|grad_logits|` trên `G` bị suy biến `< 1e-5`, còn khi `bce_weight = 0.1` thì `|grad_logits|` trên cả `G` (kéo lên) và điểm nhiễu FP (kéo xuống) đều mạnh hơn gấp nhiều bậc độ lớn (`> 1e-5` / tỷ lệ cải thiện `> 100x`).
   - `tests/test_e2e_pipeline.py`: kiểm tra chuỗi train/eval/resume vẫn hoạt động trơn tru với cấu hình mới.

5. [`docs/PLANNING/OPEN_ISSUES.md`]
   - Bổ sung mục `P6-BUG1` vào phần `I2` (ngay sau `P1-BUG2`) tóm tắt ngắn gọn phát hiện thực nghiệm tại Cổng `CP-6` (`Dice` kẹt ở `14/16 = 87.46%` do bão hòa sigmoid + bất biến co giãn `d_PG` khi `TP=0` và cú sốc biên đầu kỳ) cùng giải pháp `[F]` (`bce_weight: 0.1`, `boundary_warmup_epochs: 5`) để làm tư liệu viết Chương Thực nghiệm – Bàn luận của cuốn Niên luận.

Sau khi hoàn tất, hãy chạy `uv run pytest -q` và kiểm tra `git status` để đảm bảo 100% bài kiểm thử trên Local đều xanh sạch (0 failed) trước khi báo cáo tóm tắt cho tôi.
```
