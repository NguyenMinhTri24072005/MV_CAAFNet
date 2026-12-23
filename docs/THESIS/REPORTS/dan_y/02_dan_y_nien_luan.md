# Dàn ý niên luận CT208E (Bản khóa chính thức)

Cập nhật ngày 24/12/2026 theo giao thức báo cáo ở `SPECS.md` §20.7c. Căn cứ quy cách: [`01_cau_truc_luan_van_tham_khao.md`](01_cau_truc_luan_van_tham_khao.md) và mẫu trình bày của Trường CNTT&TT — Đại học Cần Thơ (`docs/THESIS/REFERS/FORMAT/`). Đường dẫn nguồn số liệu tính từ gốc kho mã.

**Ký hiệu:** ✅ đã viết trong bản LaTeX, số liệu sinh tự động từ CSV/JSON.

**Giao thức báo cáo (chốt 24/12/2026, sau khi huấn luyện và chọn mô hình xong):** nhóm chính là nốt 4/4 bác sĩ trên tập kiểm thử nội bộ và nốt 3/3 bác sĩ trên `LNDb`. Kết quả toàn tập và từng mức đồng thuận nằm trong bảng hoặc ở Phụ lục B. Việc chọn mô hình trên `val` không đổi.

---

## 0. Thông tin hành chính & Quy cách Trang bìa (Đã chốt)

> **Lưu ý hành chính bắt buộc:** Đơn vị chủ quản hiện nay là **ĐẠI HỌC CẦN THƠ** (mô hình Đại học, **tuyệt đối không ghi** *"TRƯỜNG ĐẠI HỌC CẦN THƠ"* như mẫu cũ) và đơn vị đào tạo là **TRƯỜNG CÔNG NGHỆ THÔNG TIN VÀ TRUYỀN THÔNG** — **KHOA KHOA HỌC MÁY TÍNH**.

- **Tên đề tài chính thức (Tiếng Việt):**
  **PHÁT HIỆN VÀ PHÂN ĐOẠN NỐT PHỔI HAI GIAI ĐOẠN TRÊN ẢNH CT NGỰC VỚI KIẾN TRÚC RGSN-CAAFNET-2.5D DẪN HƯỚNG THEO BÁN KÍNH**
- **Tên đề tài chính thức (Tiếng Anh):**
  **Two-Stage Pulmonary Nodule Detection and Segmentation in Chest CT with Radius-Guided RGSN-CAAFNet-2.5D**
- **Học phần:** Niên luận ngành Khoa học Máy tính (`CT208E`)
- **Sinh viên thực hiện:** Nguyễn Minh Trí — **Mã số:** `B2308398` — **Khóa:** `K49`
- **Người hướng dẫn:** ThS. Võ Trí Thức
- **Địa danh & Thời gian:** `Cần Thơ, 12/2026`

**Bố cục 2 trang bìa (khung viền đơn đậm bao quanh trang A4):**
1. **Bìa chính:** `BỘ GIÁO DỤC VÀ ĐÀO TẠO` / `ĐẠI HỌC CẦN THƠ` / `TRƯỜNG CÔNG NGHỆ THÔNG TIN VÀ TRUYỀN THÔNG` → Logo ĐHCT → `NIÊN LUẬN NGÀNH KHOA HỌC MÁY TÍNH` → `Đề tài:` Tên đề tài (VI + EN) → `Sinh viên: Nguyễn Minh Trí` / `Mã số: B2308398` / `Khóa: K49` (*không ghi tên Người hướng dẫn ở bìa chính*) → `Cần Thơ, 12/2026`.
2. **Bìa phụ:** Thêm dòng thứ 4 **`KHOA KHOA HỌC MÁY TÍNH`** ngay dưới `TRƯỜNG CÔNG NGHỆ THÔNG TIN VÀ TRUYỀN THÔNG`; phần dưới chia **2 cột**: bên trái `Người hướng dẫn: ThS. Võ Trí Thức`, bên phải `Sinh viên thực hiện: Nguyễn Minh Trí` / `Mã số: B2308398` / `Khóa: K49` → `Cần Thơ, 12/2026`.

**Mạch lập luận xuyên suốt báo cáo**

> Phục dựng có kiểm chứng hai công trình nền tảng (`CAAF-ResUNet` cho phân đoạn 2D, `SCPM-Net` cho phát hiện 3D) → chẩn đoán định lượng nguyên nhân co mặt nạ và lan truyền quá đà trên dữ liệu khác nguồn → đề xuất kiến trúc **`RGSN-CAAFNet-2.5D`** chuẩn hóa tỷ lệ dẫn hướng theo bán kính kèm dừng lan truyền liên thông dọc trục `z` (nhanh hơn `1,5×` trên CPU, đo lại ở `cpu_latency_v2.0.0.json`) → ghép thành hệ thống hai giai đoạn `D3 + RGSN-CAAFNet-2.5D` → kiểm định ba tầng trên tập nốt phổi ngoại viện `LNDb`, kèm kiểm nghiệm mở rộng trên khối u của `NSCLC-Radiogenomics` → tích hợp thay nóng vào ứng dụng web hỗ trợ bác sĩ.

**Phân bổ trang** (quy định tối đa 80 trang không tính phụ lục; mục tiêu **64–74 trang**)

| Phần | Trang dự kiến | Tình trạng |
|---|---|---|
| Phần đầu (bìa chính/phụ, nhận xét GVHD, cảm ơn, cam đoan, tóm lược, abstract, mục lục, danh mục) | i–x | ✅ Đủ thông tin |
| Chương 1. Giới thiệu | 6–7 | ✅ |
| Chương 2. Cơ sở lý thuyết | 11–13 | ✅ |
| Chương 3. Phương pháp và thiết kế giải pháp | 16–17 | ✅ |
| Chương 4. Cài đặt hệ thống | 7–8 | ✅ |
| Chương 5. Kết quả thực nghiệm và đánh giá | 23–27 | ✅ |
| Chương 6. Kết luận và hướng phát triển | 2–3 | ✅ |
| Tài liệu tham khảo & Phụ lục A, B, C | Không tính vào trần 80 tr | ✅ |

---

## Phần đầu (Đánh số La Mã thường `i, ii, ...`)

Bìa chính → Bìa phụ → Nhận xét của Giảng viên hướng dẫn *(khung để trống cho ThS. Võ Trí Thức nhận xét & ký)* → Lời cảm ơn → Lời cam đoan → Tóm lược (Tiếng Việt, ≤ 500 từ) → Abstract (Tiếng Anh, ≤ 500 từ) → Mục lục → Danh mục bảng → Danh mục hình → Danh mục từ viết tắt.

**Tóm lược / Abstract** (khoảng 220–280 từ, ≤ 500 từ theo quy định, **viết sau cùng**), gồm 5 ý theo thứ tự:
1. Bối cảnh lâm sàng: tầm soát nốt phổi trên CT ngực hàng trăm lát và nhu cầu hỗ trợ đồng thời hai tác vụ định vị 3D và đo lường thể tích 3D.
2. Phương pháp: phục dựng `CAAF-ResUNet` và `SCPM-Net`, phát triển bộ phát hiện `D3`, đề xuất mô hình phân đoạn **`RGSN-CAAFNet-2.5D`** chuẩn hóa khung cắt mặt phẳng theo bán kính ước lượng kèm tiên nghiệm Gauss 3D mềm và dừng lan truyền liên thông dọc trục `z`.
3. Dữ liệu thực nghiệm: huấn luyện và chọn mô hình trên `LUNA16` và `LIDC-IDRI`; đánh giá ngoại viện ba tầng trên `LNDb` (236 ca); kiểm nghiệm mở rộng trên `NSCLC-Radiogenomics` (66 ca).
4. Kết quả định lượng chính: CPM của `D3` trên nốt 4/4 (`94,38%`; toàn tập `90,88%`), Dice của `RGSN-CAAFNet-2.5D` trên nốt 4/4 (`89,31 ± 0,05%` trên LUNA16, `89,74%` trên LIDC-IDRI), Dice 3D của hệ thống ghép nối trên LUNA16 (`80,27%`) và trên nốt 3/3 của `LNDb` (`72,85%`), kèm $p_{Holm}$ của từng phép so.
5. Ý nghĩa ứng dụng, giới hạn nghiên cứu và 5–6 từ khóa.

**Từ viết tắt cần có:** AAC, AAF, ASPP, ASSD, BCE, CAM, CPM, CT, DICOM, EDT, FP, FPN, FROC, GN, HU, IoU, KTC, LPS, NMS, OHEM, ONNX, PAM, RGSN, SE, SIoU.

---

## Chương 1. Giới thiệu (6–7 trang)

*(Đầy đủ 7/7 tiểu mục bắt buộc của Phần Giới thiệu trong mẫu Trường CNTT&TT)*

| Mục | Nội dung chính | Độ dài |
|---|---|---|
| **1.1 Đặt vấn đề** | Ung thư phổi và vai trò phát hiện sớm qua CT ngực liều thấp (hàng trăm lát/ca). Nốt phổi biến thiên kích thước rất rộng (`3 mm` đến `> 30 mm`), tương phản thấp, dễ dính mạch máu hoặc màng phổi. Nhu cầu kết hợp cả hai khâu: *phát hiện vị trí & cỡ nốt 3D* và *phân đoạn ranh giới 3D chính xác để tính thể tích*. | 1,5 tr |
| **1.2 Nghiên cứu liên quan** | Phân đoạn nốt phổi: U-Net, ResUNet++, chú ý đôi DANet (`PAM/CAM`), `PCAM-ResUNet` (2025) và `CAAF-ResUNet` (*Medicina* 2025). Phát hiện nốt 3D không dùng anchor: `CPM-Net`, `SCPM-Net` (*MedIA* 2022). **Bảng 1.1** tổng hợp các công trình tiêu biểu. Kết thúc bằng 3 khoảng trống nghiên cứu bên dưới. | 2,0 tr |
| **1.3 Mục tiêu đề tài** | Mục tiêu chung và 5 mục tiêu cụ thể `MT1–MT5` đánh số rõ ràng để Chương 6 đối chiếu nghiệm thu. | 0,5 tr |
| **1.4 Đối tượng và phạm vi nghiên cứu** | Ảnh CT ngực định dạng DICOM / MHD / NIfTI, tổn thương nốt/khối phổi `≥ 3 mm`. Không phân loại lành/ác tính mô bệnh học. Hệ thống là công cụ hỗ trợ nghiên cứu & tham khảo có bác sĩ duyệt, không thay thế chẩn đoán lâm sàng. | 0,5 tr |
| **1.5 Phương pháp nghiên cứu** | Thực nghiệm định lượng có kiểm soát: phục dựng chuẩn → chẩn đoán phân rã sai số trên tập nội bộ → thiết kế kiến trúc toán học → kiểm định bậc thang Ablation & kiểm định thống kê phi tham số → kiểm định ngoại viện độc lập một lượt → tích hợp hệ thống. | 0,5 tr |
| **1.6 Nội dung nghiên cứu và đóng góp** | Tóm tắt khối lượng thực nghiệm đã thực hiện và 4 đóng góp chính của niên luận. | 1,0 tr |
| **1.7 Bố cục của báo cáo** | Tóm tắt chức năng từng chương từ Chương 1 đến Chương 6 trong một đoạn ngắn. | 0,3 tr |

**Ba khoảng trống nghiên cứu làm động lực đề tài:**
1. Các mô hình phân đoạn 2D dùng khung cắt kích thước pixel cố định (`64×64 px`) bị lệch tỷ lệ biểu kiến nghiêm trọng khi gặp khối u lớn ở dữ liệu lâm sàng khác nguồn, dẫn đến co hẹp mặt nạ và hụt thể tích, trong khi khối chú ý không gian `PAM` ở độ phân giải `64×64` gây tốn kém bộ nhớ và thời gian suy luận.
2. Quá trình dựng mặt nạ 3D từ mô hình lát cắt bằng lan truyền dọc trục `z` thiếu cơ chế tận dụng bán kính ước lượng và bám thành phần liên thông nên dễ lan quá đà sang mạch máu lân cận.
3. Hai giai đoạn phát hiện 3D và phân đoạn thường được huấn luyện, đánh giá tách rời trên tập nội bộ mà thiếu bộ đánh giá ghép nối đầu–cuối có kiểm chứng thống kê trên nhiều tập dữ liệu ngoại viện độc lập.

**Năm mục tiêu cụ thể (`MT1–MT5`):**
- **MT1.** Phục dựng đầy đủ kiến trúc và chuỗi thực nghiệm của `CAAF-ResUNet` trên hai bộ dữ liệu `LUNA16` và `LIDC-IDRI`.
- **MT2.** Phục dựng kiến trúc chính thức của `SCPM-Net` (`D4`) và phát triển chuỗi cải tiến bộ phát hiện 3D (`D0 → D3`).
- **MT3.** Thiết kế và huấn luyện kiến trúc **`RGSN-CAAFNet-2.5D`** sử dụng bán kính từ bộ phát hiện để chuẩn hóa tỷ lệ mặt phẳng, dẫn hướng tiên nghiệm Gauss 3D mềm, tối ưu tốc độ suy luận (`Fast-CAAF`) và kiểm soát dừng lan truyền dọc trục `z`.
- **MT4.** Xây dựng khung đánh giá lâm sàng ngoại viện 3 tầng (Detector độc lập, Segmentor 3D độc lập, Hệ thống ghép nối 2 giai đoạn) trên dữ liệu độc lập: `LNDb` là tập đánh giá chính, `NSCLC-Radiogenomics` là kiểm nghiệm mở rộng.
- **MT5.** Xây dựng ứng dụng web workstation hai giai đoạn chạy mượt trên CPU (`ONNX Runtime`, `RAM ≤ 2,2 GB`), hỗ trợ kiến trúc mô hình kép (`v1.0.0` / `v2.0.0`) và thay nóng cặp mô hình tốt nhất (`D3 + RGSN-CAAFNet-2.5D`).

**Bốn đóng góp chính của niên luận:**
1. Phục dựng đầy đủ, minh bạch toàn bộ họ mô hình phân đoạn `CAAF-ResUNet` và bộ phát hiện 3D `SCPM-Net`, kèm bộ hiệu chỉnh ổn định đạo hàm biên và chuẩn hóa không gian tọa độ 3D.
2. Phát triển bộ phát hiện 3D cải tiến **`D3`** (kết hợp đầu ra hai mức `24³ + 48³`, hàm mất mát `SIoU++` an toàn dấu phẩy động và tăng cường hình học 3D bảo toàn cầu), đạt `CPM = 94,38%` trên nốt 4/4 và `90,88%` trên toàn tập `LUNA16 test`.
3. Đề xuất kiến trúc **`RGSN-CAAFNet-2.5D`** và thuật toán dừng lan truyền bám thành phần liên thông dọc trục `z`, đạt Dice theo nốt `89,31%` (LUNA16) và `89,74%` (LIDC-IDRI) trên nốt 4/4, đồng thời suy luận CPU nhanh hơn **`1,5×`** và huấn luyện GPU nhanh hơn **`3,0×`**.
4. Thiết lập chuẩn đánh giá ngoại viện 3 tầng trên `LNDb` và `NSCLC-Radiogenomics` (302 ca chụp) và tích hợp hoàn chỉnh cặp mô hình thắng cuộc vào ứng dụng web hỗ trợ đo đạc, chỉnh sửa và thay nóng mô hình không gián đoạn.

---

## Chương 2. Cơ sở lý thuyết (11–13 trang)

*Nguyên tắc: chỉ trình bày các nền tảng toán học và giải thuật được sử dụng trực tiếp tại Chương 3–5.*

| Mục | Nội dung chính | Hình / Công thức trọng tâm |
|---|---|---|
| **2.1 Ảnh CT ngực và đặc trưng nốt phổi** | Thang đo Hounsfield (`HU`), cửa sổ nhu mô phổi `[-1000, 400] HU`, khoảng cách điểm ảnh dị hướng `(sz, sy, sx)`, hệ tọa độ vật lý `LPS`, phân tầng kích thước nốt. | Hình 2.1: Lát cắt CT và mặt nạ đồng thuận đa bác sĩ |
| **2.2 Phát biểu bài toán hai giai đoạn** | Giai đoạn 1 (Phát hiện 3D): $V \mapsto \{(\hat{\mathbf{c}}_k, \hat{r}_k, \hat{s}_k)\}$. Giai đoạn 2 (Phân đoạn dẫn hướng): $(V, \hat{\mathbf{c}}, \hat{r}) \mapsto \hat{M} \in \{0,1\}^{Z\times Y\times X}$. | Công thức ánh xạ hai giai đoạn |
| **2.3 Mạng chữ U, khối dư và ResUNet++** | Cấu trúc Encoder–Decoder, kết nối tắt, khối tích chập dư (`RCM`), cơ chế giải mã của `ResUNet++`. | Hình 2.2: Khối dư và khung mạng chữ U |
| **2.4 Cơ chế chú ý không gian, kênh và trộn thích nghi** | Khối `SE`, chú ý vị trí `PAM` (chi phí bậc hai $\mathcal{O}(N^2)$ theo số điểm ảnh $N = H\times W$), chú ý kênh `CAM`, bộ điều phối `AAC` và khối trộn `AAF`. | Công thức `PAM`, `CAM`, `AAC`, `AAF` |
| **2.5 Khối gộp đa tỷ lệ giãn nở (`ASPP` & `SAC`)** | Tích chập giãn nở nhiều tốc độ ở cổ chai mạng 2D (`ASPP`) và 3D (`SAC`). | Hình 2.3: Tích chập giãn nở đa tỷ lệ |
| **2.6 Hàm mất mát cho phân đoạn nhạy biên** | `Soft-Dice`, `BCE`, mất mát đạo hàm biên `Sobel` / `Laplacian`, biến đổi khoảng cách Euclid (`EDT`) và mất mát `Hausdorff-EDT` / `Karimi bình phương`. | Công thức `Dice`, `EDT`, `Hausdorff` & `Karimi` |
| **2.7 Phát hiện 3D không dùng anchor (`SCPM-Net`)** | Xấp xỉ nốt bằng hình cầu, gán nhãn động `Top-K = 7` điểm tâm, `Focal` / `Re-Focal Loss`, `OHEM`, mất mát giao cầu 3 miền $\mathcal{L}_{\text{SIoU++}}$, lọc chồng lấp `3D Sphere NMS`. | Hình 2.4 & Công thức 3 miền $\mathcal{L}_{\text{SIoU++}}$ |
| **2.8 Hệ thống chỉ số đánh giá** | Phân đoạn 2D/3D: `Dice`, `IoU`, `Sensitivity`, `Specificity`, tỉ số thể tích `Pred/GT`, sai số đường kính 2D. Phát hiện 3D: đường cong `FROC` 7 mốc, `CPM`, `Recall@K`, sai số định vị tâm/bán kính (mm). | Công thức `Dice`, `IoU`, `CPM` |
| **2.9 Phương pháp ước lượng khoảng tin cậy & kiểm định thống kê** | Bootstrap phân tầng/theo bệnh nhân (`10.000` mẫu), kiểm định phi tham số `Wilcoxon signed-rank` ghép cặp theo bệnh nhân, hiệu chỉnh đa so sánh `Holm-Bonferroni`. | Giải thích đơn vị độc lập thống kê (bệnh nhân vs lát cắt) |

---

## Chương 3. Phương pháp và thiết kế giải pháp (16–17 trang)

### 3.1 Đặc tả yêu cầu và kiến trúc tổng thể giải pháp (1,5 tr) ✅
- Đầu vào: ca chụp CT ngực 3D (`DICOM` chuỗi lát, `MetaImage .mhd/.raw` hoặc `NIfTI .nii.gz`). Đầu ra: danh sách ứng viên nốt 3D `(tâm, đường kính, điểm tin cậy)`, mặt nạ phân đoạn 3D trên lưới gốc, bảng số đo hình thái – mật độ HU và gói lưu trữ chuẩn.
- Yêu cầu chức năng (quy trình 2 bước có bác sĩ duyệt): quét gợi ý nốt tự động → chọn gợi ý hoặc click thủ công để phân đoạn 3D → chỉnh sửa mặt nạ (cọ vẽ, tẩy, đa giác, hoàn tác) → đo tự động & xuất kết quả.
- Yêu cầu phi chức năng: vận hành hoàn toàn trên CPU phổ thông không cần `PyTorch` khi triển khai (`ONNX Runtime`, tổng RAM đỉnh `≤ 2,2 GB`), hỗ trợ song song nhiều phiên bản giao diện mô hình và thay nóng không cần sửa giao diện.
- **Hình 3.1: Sơ đồ quy trình tổng thể của đề tài và luồng vận hành hệ thống hai giai đoạn.**

### 3.2 Bộ dữ liệu và quy trình tiền xử lý đa chế độ (3 tr) ✅
- Vai trò tách biệt của 4 bộ dữ liệu (**Bảng 3.1**): `LUNA16` (888 scan) và `LIDC-IDRI` (1.018 scan) dùng để huấn luyện, chọn mô hình trên `val` và đánh giá nội bộ; `LNDb` là tập ngoại viện chính, cùng bài toán nốt phổi; `NSCLC-Radiogenomics` là kiểm nghiệm mở rộng trên khối u ung thư phổi.
- Bốn giao thức chuẩn bị dữ liệu và chia tập, mô tả trung lập: chia theo bệnh nhân, chia theo lát, cắt dịch tâm chia theo bệnh nhân, cắt dịch tâm chia ngẫu nhiên theo mẫu.
- Mức đồng thuận của bác sĩ và lý do lấy nốt 4/4 làm nhóm báo cáo chính.
- Tiền xử lý phân đoạn 2D chuẩn: ánh xạ mặt nạ đồng thuận đa bác sĩ `≥ 50%` (loại 90 nhãn thuật toán QIN và chuẩn hóa ca chụp nằm sấp), cửa sổ `[-1000, 400] HU → [0, 1]`, bảng chia tập tách biệt theo bệnh nhân (**Bảng 3.2**: `LUNA16` `7.938` lát; `LIDC-IDRI` `14.664` lát) cùng các giao thức chuẩn bị dữ liệu đối chiếu với bài báo gốc (chia theo lát và giao thức cắt dịch tâm `BCBIC` `11.820` mẫu theo bài tiền nhiệm [12]).
- Tiền xử lý khối 3D cho Detector (`int16` HU nguyên bản ở lưới đẳng hướng `1,0 mm³`, tách hộp bao phổi bảo toàn mô mềm thành ngực với lề `20 mm`, chuẩn hóa `z-score`, sai số khứ hồi tọa độ `< 10⁻⁵ mm`) và tiền xử lý cửa sổ rộng `≥ 112 mm` ở độ phân giải gốc cho `RGSN-CAAFNet-2.5D` (trích kèm số phiếu `votes` 3–4 bác sĩ, lọc cụm lỗi `R > 4`).
- Quy trình tuyển chọn hai tập ngoại viện (**Hình 3.2**): `LNDb` 236 ca có nhãn công khai → 371 nốt đích → 219 nốt có từ hai bác sĩ → 44 nốt 3/3; `NSCLC-Radiogenomics` 211 → 66 bệnh nhân.

### 3.3 Thiết kế phục dựng họ mô hình `CAAF-ResUNet` (2,5 tr) ✅
- **Hình 3.3**: Sơ đồ kiến trúc `CAAF-ResUNet` (`ResUNetFamily` 4 tầng kênh `32/64/128/256`, `AAC` pool `8×8`, `AAF` trộn `PAM + CAM`, `ASPP` giãn `6/12/18`) và ma trận 11 cấu hình thành phần.
- **Bảng 3.3**: Bảng tổng hợp các thông số kỹ thuật hoàn thiện khi phục dựng (nhãn `[P]` từ bài báo, `[A]` giả định chuẩn hóa, `[F]` hiệu chỉnh đạo hàm hai chiều cho mất mát biên và neo `0,2·BCE` + khởi động biên 5 epoch).

### 3.4 Thiết kế phục dựng và cải tiến bộ phát hiện 3D `SCPM-Net` (`D0..D4`) (2,5 tr) ✅
- Phân tích hai nhánh kiến trúc trong **Bảng 3.4**:
  - **`D4` (`CPMNet`, bản phục dựng sát mã chính thức của tác giả):** FPN 64 kênh, ghép bản đồ tọa độ sau FPN, cả hai đầu ra dự đoán trên lưới mịn `48³` (`stride = 2 mm`), `3,47M` tham số, 170 epoch.
  - **Chuỗi Ablation kiến trúc đề tài `D0 → D1 → D2 → D3`:** phát triển từ khung U-Net 3D nhẹ `GroupNorm(8)` (`D0`), bổ sung `CoordMaps + SE-3D + Dilated Fusion + Re-Focal` (`D1`), nâng lên đầu ra hai mức `24³ + 48³` kèm $\mathcal{L}_{\text{SIoU++}}$ chạy chặt ở `fp32` (`D2`), và tích hợp tăng cường hình học 3D bảo toàn hình cầu nhân đồng bộ bán kính $r^*$ cùng lịch `CosineAnnealingLR` (**`D3` — ứng viên cải tiến chính**).

### 3.5 Kiến trúc đề xuất `RGSN-CAAFNet-2.5D` — *Trọng tâm đóng góp khoa học* (5 tr) ✅
- **3.5.1 Chẩn đoán định lượng 3 điểm nghẽn của mô hình 2D gốc và 3 phép đo tiền thiết kế** *(chỉ dùng tập `train/val` nội bộ & mốc ghép nối cơ sở, 0% tinh chỉnh trên tập ngoại viện)*:
  1. *Co mặt nạ do lệch tỷ lệ kích thước mặt phẳng:* Phân rã 3 nguồn sai số hệ thống cơ sở chỉ ra giới hạn nội tại của Segmentor chiếm **`92,4%`** tổng hao hụt ở chế độ bác sĩ duyệt (`28,59 / 30,95` điểm %), làm hụt `−25,3%` thể tích khối u lớn (`r = 0,86` với sai số đường kính 2D do trung vị nốt huấn luyện `5,7 mm` lệch xa khối u `18,9 mm`). Phép đo khứ hồi trên `2.415` nốt nội bộ chứng minh lưới `1 mm` cố định làm nốt `< 4 mm` mất trần chỉ còn `77,6%`, trong khi chuẩn hóa hộp cắt mặt phẳng $L(\hat{r}) = \operatorname{clip}(5{,}0\,\hat{r},\; 24{,}0,\; 96{,}0)\text{ mm} \to 64\times 64$ trên 3 lát gốc `(z-1, z, z+1)` đạt **trần Dice khứ hồi `99,91%`** (**Bảng 3.5**).
  2. *Lan truyền quá đà dọc trục `z`:* `29%` lượt chạy cơ sở chạm trần `20 mm` (sinh trung bình `5,55` lát dương giả, kéo Dice giảm từ `0,730` xuống `0,672`). Phép đo phân bố sai số thực của Detector trên `val` ($n = 406$, $\sigma_{\log r} = 0{,}113$, trung vị lệch tâm `0,45 mm`) và mô phỏng Monte Carlo xác định trần thích ứng $\text{max\_half\_extent}(\hat{r}) = 2{,}0\hat{r} + 4{,}0\text{ mm}$ giữ tỷ lệ cắt cụt **`< 0,5%`**.
  3. *Nút cổ chai tính toán `PAM 64×64`:* Chiếm `88%` tổng phép tính của cả 3 tầng `PAM`; thay tầng 1 bằng `SEBlock` (`Fast-CAAF`) giúp tăng tốc suy luận CPU **`2,7×`** (`78,6 → 28,9 ms/lát`) và giảm `34%` RAM.
- **3.5.2 Chuẩn hóa tỷ lệ mặt phẳng dẫn hướng bán kính, Tiên nghiệm Gauss 3D mềm có sàn & Mô hình nhiễu huấn luyện độc lập Detector:**
  - Công thức hộp cắt $L(\hat{r})$, nội suy song tuyến hai chiều (`crop` & `paste_prob`), kênh thứ 4 là tiên nghiệm Gauss 3D mềm có sàn dương $p_{\text{floor}} = 0{,}10$ chống sụp mặt nạ ở nốt thuôn dọc (**Hình 3.4, Hình 3.5**).
  - Huấn luyện độc lập Detector bằng mô hình nhiễu hỗn hợp hiệu chuẩn từ `val` kèm `prior_dropout = 0,30` để mạng hoạt động bền vững cả khi bác sĩ click tay không qua Detector.
- **3.5.3 Khung mạng `Fast-CAAF`, hai giả thuyết tiền đăng ký (`A4` Cổng không gian chuẩn hóa `GroupNorm`, `A5` Nhãn mềm đa bác sĩ căn ngưỡng `0,5`) và Thuật toán dừng lan truyền bám thành phần liên thông (`δ = 0,5`, Hình 3.6).**

### 3.6 Cơ chế ghép nối hai giai đoạn và khung đánh giá 3 tầng (1,5 tr) ✅
- Giao thức truyền tự động tâm gợi ý $\hat{\mathbf{c}}$ và bán kính $\hat{r} = \hat{d}/2$ từ Detector sang `RGSN-CAAFNet-2.5D` (**Hình 3.7**).
- Định nghĩa chặt chẽ các chế độ vận hành: tự động hoàn toàn (`Auto Top-1`) và có bác sĩ duyệt danh sách ngắn (`Assisted Top-3 / Top-5`), quy tắc gán `Dice 3D = 0` cho mọi ca bỏ sót để không làm phồng chỉ số.

---

## Chương 4. Cài đặt hệ thống (7–8 trang) ✅

| Mục | Nội dung chính | Nguồn đối chiếu |
|---|---|---|
| **4.1 Kiến trúc huấn luyện Hybrid & Môi trường thực thi** | Tiền xử lý dữ liệu thô quy mô lớn trên máy cá nhân (0 chi phí đám mây), huấn luyện GPU `NVIDIA L4` trên Google Colab với cơ chế checkpoint nguyên tử & tự động chạy tiếp (`--resume`), phục vụ suy luận CPU bằng `ONNX Runtime`. | `README.md` mục 5 |
| **4.2 Cấu hình tham số huấn luyện tổng hợp** | **Bảng 4.1**: Đặt cạnh nhau toàn bộ siêu tham số của 3 họ mô hình (`CAAF-ResUNet`, `SCPM-Net D0..D4`, `RGSN-CAAFNet-2.5D A1..A5`). | `configs/`, `configs/detect/`, `configs/rgsn/` |
| **4.3 Xử lý ổn định số học khi huấn luyện** | Khắc phục hiện tượng bão hòa đạo hàm của `Hausdorff-EDT` (neo `BCE` + khởi động biên) và bảo vệ chống `NaN/Inf` dưới `AMP fp16` cho 3 miền hình học của $\mathcal{L}_{\text{SIoU++}}$. | `docs/ISSUES/`, `src/detect/losses.py` |
| **4.4 Chuẩn đóng gói Bundle ONNX kép (`v1` & `v2`) và Thay nóng (`Hot-Swap`)** | Cấu trúc gói niêm phong `SHA256SUMS`, cổng kiểm tra tương đương số học `PyTorch ↔ ONNX` (`max_diff < 10⁻⁵`), phục vụ song song `interface_version: 1` & `2` và diễn tập tráo nóng / khôi phục cặp mô hình `production` **`D3@2.0.0 + RGSN A3@2.0.0`** không sửa giao diện (`20.3`). | `app/backend/caafseg/bundle.py`, `SPECS.md` §11 & §20.4 |
| **4.5 Kiến trúc phần mềm ứng dụng Web** | Backend `FastAPI` (0 phụ thuộc `torch`, tắt `CPU memory arena` giữ đỉnh RAM `≤ 2,2 GB`), Frontend `Next.js + TypeScript` đồng bộ hợp đồng `OpenAPI`. **Hình 4.1**: Sơ đồ thành phần hệ thống; **Bảng 4.2**: Các điểm cuối REST API chính. | `app/backend/`, `app/frontend/` |
| **4.6 Giao diện workstation và quy trình sử dụng** | Giao diện nền tối chuyên dụng chẩn đoán hình ảnh: tải ca chụp, quét gợi ý nốt 3D (vòng tròn nét đứt đơn sắc), phân đoạn 3D dẫn hướng bán kính, chỉnh sửa cọ/đa giác, bảng số đo hình thái & HU, xuất/nạp gói kết quả không chứa thông tin định danh bệnh nhân (`PHI`). **Hình 4.2–4.4**. | `reports/app/screenshots/` (+ ảnh UI `v2.0.0` sau `20.3`) |
| **4.7 Kiểm thử phần mềm tự động đa tầng** | **Bảng 4.3**: Tổng hợp hơn `1.000` bài kiểm thử đơn vị, kiểm thử vàng (`golden tests`), kiểm thử giao diện (`Vitest`, `Playwright E2E`) và kiểm thử chịu lỗi (bundle sai mã băm, CT nghiêng, hết phiên). | `tests/`, `app/backend/tests/`, `app/frontend/tests/` |

---

## Chương 5. Kết quả thực nghiệm và đánh giá (23–27 trang)

*Mỗi tiểu mục theo một nhịp: câu hỏi → bảng tự sinh → hình → phân tích kèm kiểm định.*

### 5.1 Thiết lập đánh giá ✅
- Chọn mô hình trên `val` nội bộ với toàn bộ nốt; đơn vị kiểm định là bệnh nhân; `n_boot = 10.000, seed = 2024`; hiệu chỉnh `Holm`.
- Nhóm nốt chính 4/4 (nội bộ) và 3/3 (`LNDb`): nêu lý do, nêu rõ nhóm được xác định ở giai đoạn tổng hợp báo cáo và nốt 4/4 thường dễ hơn.

### 5.2 Kết quả phục dựng `CAAF-ResUNet` ✅
- **Bảng 5.1:** Dice dưới hai giao thức chia ngẫu nhiên, cột 4/4 và toàn tập đặt cạnh số công bố. Đối chiếu với bài báo chỉ dùng cột toàn tập.
- **Bảng 5.2:** đường cơ sở chia theo bệnh nhân (Dice, Sens., Pred/GT trên 4/4 và Dice toàn tập).
- Kiểm định `CAAF` với `PCAM` và `A0` với `CAAF + Hausdorff` trên 4/4 (Bảng B.5). **Hình 5.1, 5.2.**

### 5.3 Kết quả bộ phát hiện 3D ✅
- **Bảng 5.3:** `val` toàn tập, `LUNA16 test` 4/4 (145 nốt) và toàn tập (238 nốt), `LIDC test` 4/4 (159 nốt, D0). Nốt dưới bốn bác sĩ chuyển sang danh sách bỏ qua.
- **Bảng 5.4:** đối chiếu `SCPM-Net` theo luật LUNA16. **Hình 5.3:** FROC trên nốt 4/4.
- `D3 − D0` trên `test`: `+2,07` điểm ở 4/4 và `+3,18` điểm ở toàn tập, đều có $p_{Holm} \ge 0{,}05$.

### 5.4 Kết quả nội bộ của `RGSN-CAAFNet-2.5D` ✅
- **Bảng 5.5:** quy tắc dừng lan truyền. **Bảng 5.6:** các cấu hình A1–A5. **Bảng 5.7:** A3 trên hai tập theo đường kính.
- **Bảng 5.8:** ghép nối hai giai đoạn nội bộ (`S1`, `S4`, `S5`; `S1-LIDC`, `S5-LIDC`) ở Top-1/3/5/10. S5 đạt `80,27%` ở Top-5 và `81,34%` ở Top-10 trên LUNA16.
- Nêu rõ: khi cùng điểm bấm và cùng quy tắc dừng, RGSN không vượt `A0 + stop`.
- **Bảng 5.9:** hiệu năng tính toán. **Hình 5.4:** minh họa định tính.

### 5.5 Đánh giá lâm sàng ngoại viện ba tầng trên tập nốt phổi `LNDb` ✅
| Bảng | Nội dung trình bày |
|---|---|
| **Bảng 5.10** (Tầng 1) | `D0..D4` ở mức ca chụp: 177 ca có từ hai bác sĩ đọc và toàn bộ 236 ca. |
| **Bảng 5.11** | Số nốt 3/3 được bắt trúng ở Top-1/3/5/10. |
| **Bảng 5.12** (Tầng 2) | Năm bộ phân đoạn trên 44 nốt 3/3, điểm bấm lệch 0/3/6 px. |
| **Bảng 5.13** (Tầng 3) | Bảy hệ thống `S1..S7` ở bốn giao thức. |
| **Bảng 5.14** | Kiểm định ở Assisted Top-5 trên ba nhóm nốt: 3/3, từ hai bác sĩ, toàn tập. |

- **Hình 5.5:** (a) Tầng 2 theo mức đồng thuận, (b) Tầng 3 theo số gợi ý.
- S5 so với S1 trên 3/3: `+5,89` điểm, $p_{Holm} = 0{,}824$ → không viết "có ý nghĩa thống kê"; ở nhóm từ hai bác sĩ và toàn tập, $p_{Holm} < 0{,}001$.

### 5.6 Kiểm nghiệm mở rộng khác miền bệnh học trên `NSCLC-Radiogenomics` ✅
- Đoạn mở đầu nêu bản chất tập dữ liệu (khối u lớn, một mặt nạ, `v1.0.0` từng được chọn trên tập này) và mục đích duy nhất của mục.
- **Bảng 5.15–5.17:** ba tầng, trình bày gọn. **Hình 5.6:** ba ca có Dice cao nhất, trung vị và thấp nhất.
- Nguồn của 5.5 và 5.6: `reports/clinical/{cases,targets,tier1_candidates,tier2_runs,tier3_runs}.csv`, `clinical_eval.json`.

### 5.7 Thảo luận và hạn chế ✅
- Thảo luận: dữ liệu và cách huấn luyện so với khối chú ý; vai trò của bán kính; ý nghĩa của giao thức dữ liệu; mức đồng thuận của bác sĩ.
- Hạn chế: cỡ mẫu nhóm chính và thời điểm xác định nhóm; số hạt giống; các thay đổi gộp chung; chưa so với `nnU-Net` 3D; phụ thuộc vào bán kính; phạm vi ngoại viện.

---

## Chương 6. Kết luận và hướng phát triển (2–3 trang)

- **6.1 Kết quả đạt được:** Lập **Bảng 6.1** đối chiếu trực tiếp 1–1 với 5 mục tiêu `MT1–MT5` đã đề ra ở Mục 1.3, nêu con số định lượng cốt lõi và trạng thái hoàn thành của từng mục tiêu.
- **6.2 Hạn chế chính:** Tóm lược súc tích 4 giới hạn cốt lõi từ Mục 5.7.
- **6.3 Hướng phát triển:** (i) Mở rộng đối sánh với `nnU-Net` 3D và nhánh `Full-3D Scale-Normalized` (`48³`); (ii) Huấn luyện kiến trúc chính thức `D4` kết hợp tăng cường hình học 3D của `D3` trên đủ 10-fold để tách biệt hoàn toàn đóng góp của kiến trúc FPN `48³` và tăng cường dữ liệu; (iii) Bổ sung công cụ kéo vòng tròn bán kính thủ công nhanh trên giao diện web cho các ca click tay để luôn kích hoạt được chế độ chuẩn hóa tỷ lệ của `RGSN-CAAFNet-2.5D`; (iv) Đánh giá trải nghiệm người dùng thực tế (`reader study`) với bác sĩ chẩn đoán hình ảnh.

## Phụ lục
- **Phụ lục A (Bắt buộc theo mẫu Trường CNTT&TT):** Hướng dẫn cài đặt môi trường, vận hành ứng dụng web phát hiện – phân đoạn nốt phổi và quy trình thay nóng mô hình (`Hot-Swap`).
- **Phụ lục B:** Kết quả toàn tập và từng mức đồng thuận (1/4–4/4 trên LIDC-IDRI, 3/4–4/4 trên LUNA16, 1–3 bác sĩ trên `LNDb`), ma trận kiểm định đầy đủ và phân tầng đường kính.
- **Phụ lục C:** Cấu trúc kho mã nguồn và danh mục lệnh dòng lệnh (`CLI`) tái lập toàn bộ kết quả thực nghiệm.

---

## Danh mục Tài liệu tham khảo dự kiến

*(Đánh số `[1], [2], ...` theo thứ tự xuất hiện trong văn bản; kiểm chứng chính xác tên tác giả, tập, trang trong BibTeX)*

| Nhóm | Công trình cốt lõi |
|---|---|
| Hai bài báo gốc phục dựng | `CAAF-ResUNet` (*Medicina* 2025, 61, 1126); `SCPM-Net` (Luo et al., *Medical Image Analysis* 2022, 75, 102287) |
| Bài tiền nhiệm của nhóm CAAF | `PCAM-ResUNet` (Lai, Le, Nguyen, *VNU J. Sci.: Comput. Sci. Commun. Eng.* 2025, 41(1), 1–29) |
| Bốn bộ dữ liệu công khai | `LIDC-IDRI` (Armato et al., *Med. Phys.* 2011); `LUNA16` (Setio et al., *MedIA* 2017); `LNDb` (Pedrosa et al., arXiv:1911.08434, 2019); `NSCLC-Radiogenomics` (Bakr et al., *Sci. Data* 2018), tải qua `NCI Imaging Data Commons` (Fedorov et al., *Cancer Res.* 2021) |
| Kiến trúc & Cơ chế chú ý nền tảng | `U-Net` (Ronneberger et al., 2015); `ResNet` (He et al., 2016); `ResUNet++` (Jha et al., 2019); `SE-Net` (Hu et al., 2018); `DANet` (Fu et al., 2019); `DeepLab / ASPP` (Chen et al., 2017); `FPN` (Lin et al., 2017) |
| Hàm mất mát & Thống kê | `V-Net / Dice Loss` (Milletari et al., 2016); `Focal Loss` (Lin et al., 2017); `Hausdorff Distance Loss` (Karimi & Salcudean, *IEEE TMI* 2020); `Holm-Bonferroni` (Holm, 1979) |

---

## Quy tắc biên tập bắt buộc khi sinh mã LaTeX (`Phase 22`)

1. **Tuyệt đối không gõ tay con số thực nghiệm:** Mọi bảng số liệu ở Chương 5 được sinh tự động bằng script Python từ các tệp JSON/CSV đã kiểm toán sang `docs/THESIS/REPORTS/latex/generated/*.tex` và nhúng bằng `\input{...}` (`sai số < 10⁻¹²`).
2. **Quy tắc thuật ngữ giao thức dữ liệu:** Sử dụng thuật ngữ mô tả trung tính, khách quan (*giao thức cắt dịch tâm BCBIC theo [12]*, *chia ngẫu nhiên theo lát*, *chia tách biệt theo bệnh nhân*). **Tuyệt đối không sử dụng cụm từ hay bình luận phê phán cách chia dữ liệu của công trình khác** trong toàn bộ báo cáo.
3. **Chuẩn mực kết luận thống kê:** Chỉ khẳng định *"cải thiện / vượt trội có ý nghĩa thống kê"* khi $p_{\text{Holm}} < 0{,}05$; các trường hợp $p_{\text{Holm}} \ge 0{,}05$ nêu rõ giá trị độ chênh, khoảng tin cậy 95% và ghi nhận khách quan. Báo cáo trung thực cả các giả thuyết không mang lại cải thiện (`A4`, `A5`, `D1`).
4. **Quy cách định dạng `XeLaTeX` chuẩn Trường CNTT&TT — ĐH Cần Thơ:** Khổ A4, lề `trái 3,5 cm / phải 2,0 cm / trên 3,0 cm / dưới 3,0 cm`, phông chữ `Times New Roman 13 pt`, giãn dòng `1,2`, dấu phẩy `,` cho số thập phân tiếng Việt, chú thích Bảng đặt ở **trên**, chú thích Hình đặt ở **dưới**.
