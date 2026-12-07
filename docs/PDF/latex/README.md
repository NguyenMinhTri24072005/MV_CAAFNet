# Bản dịch tiếng Việt của bài báo CAAF-ResUNet (LaTeX)

Bản dịch LaTeX của bài báo gốc `../medicina-61-01126.pdf` (*Medicina* 2025, 61, 1126 — CAAF-ResUNet: Adaptive Attention Fusion với Boundary-Aware Loss cho Lung Nodule Segmentation).

- **Phần văn xuôi** được dịch sang tiếng Việt.
- **Thuật ngữ chuyên ngành** Khoa học Máy tính và Y khoa **giữ nguyên tiếng Anh** (xem mục [Quy ước dịch](#quy-ước-dịch)).
- **Cấu trúc** (các mục, thứ tự bảng/hình/thuật toán, đánh số công thức 1–43) **giống bài gốc**.
- **Hình ảnh** được lấy trực tiếp từ các ảnh nhúng trong PDF gốc.

File kết quả đã biên dịch sẵn: [`main.pdf`](main.pdf) (34 trang A4).

## Biên dịch

Cần **XeLaTeX** (bắt buộc vì dùng `fontspec`, `unicode-math`, `polyglossia` cho tiếng Việt) và font **TeX Gyre Pagella / Heros** (có sẵn trong TeX Live / MiKTeX).

```powershell
cd docs\PDF\latex
latexmk -xelatex main.tex
```

`.latexmkrc` đã đặt sẵn chế độ XeLaTeX, nên `latexmk main.tex` cũng đủ. Nếu không dùng `latexmk`, chạy `xelatex main.tex` **hai lần** để cập nhật tham chiếu chéo (`\ref`, mục lục bookmark).

Dọn file phụ:

```powershell
latexmk -c
```

Gói dùng: `fontspec`, `unicode-math`, `polyglossia`, `graphicx`, `xcolor`, `booktabs`, `longtable`, `array`, `float`, `caption`, `subcaption`, `enumitem`, `fancyhdr`, `url`, `hyperref`. Cố ý **không** dùng `multirow` và `titlesec` (không có trong bản TeX Live cài trên máy này); ô gộp được thay bằng ô trống và các tiêu đề mục được định dạng bằng `\@startsection`.

## Cấu trúc thư mục

```
latex/
├── main.tex               # preamble + \input các section theo thứ tự bài gốc
├── .latexmkrc             # cấu hình latexmk (XeLaTeX)
├── main.pdf               # bản đã biên dịch
├── images/                # 55 ảnh trích từ PDF gốc
└── sections/
    ├── 00_title.tex       # tiêu đề, tác giả, đơn vị, ghi chú của người dịch
    ├── 00_abstract.tex    # Abstract + Keywords + khung thông tin bài báo
    ├── 01_introduction.tex   # §1 Introduction (gồm 1.1, 1.2), Bảng 1
    ├── 02_methods.tex     # §2: Hình 1, Thuật toán 1–5, công thức (1)–(43), Bảng 2–4
    ├── 03_results.tex     # §3: Hình 2–3, Bảng 5–13
    ├── 04_discussion.tex  # §4
    ├── 05_conclusions.tex # §5
    ├── 06_backmatter.tex  # Author Contributions, Funding, IRB, Data Availability, ...
    ├── 07_abbreviations.tex  # Abbreviations
    ├── 08_appendix.tex    # Phụ lục A — Bảng A1 (35 ca MEF-PN35)
    └── 09_references.tex  # Tài liệu tham khảo [1]–[22]
```

## Quy ước dịch

| Giữ nguyên tiếng Anh | Dịch sang tiếng Việt |
| --- | --- |
| Thuật ngữ CS/AI: *segmentation, attention, encoder/decoder, skip connection, loss, backbone, Ground Truth, Grad-CAM, ...* | Văn xuôi: câu mô tả, lập luận, nhận xét |
| Thuật ngữ y khoa: *lung nodule, CT, patch, slice, sensitivity, specificity, Miss Rate, ...* | Tiêu đề mục, chú thích hình/bảng (*Figure → Hình*, *Table → Bảng*, *Algorithm → Thuật toán*) |
| Tên mô hình, dataset, tổ chức, tác giả: *CAAF-ResUNet, AAC, AAF, ASPP, LUNA16, LIDC-IDRI, MEF-PN35* | Các từ nối, kết luận, mô tả quy trình thí nghiệm |
| Công thức, ký hiệu toán, số liệu, đơn vị | |
| Tài liệu tham khảo (giữ nguyên bản gốc, chỉ dịch tiêu đề mục) | |

Bản dịch **trung thành với bài gốc, kể cả khi bài gốc có sai sót**. Mỗi chỗ phát hiện sai sót được ghi chú bằng chú thích chân trang **"Ghi chú của người dịch"** (macro `\ghichu{...}` trong `main.tex`), thay vì sửa ngầm:

| Vị trí | Nội dung ghi chú |
| --- | --- |
| §3 (`03_results.tex`) | Bài gốc ghi "Table 8" nhưng bảng MEF-PN35 được nhắc tới thực ra là Table 9; ghi "Table 11" nhưng phần tóm tắt các thách thức segmentation là Table 10 (Table 11 là bảng chi tiết đầu tiên) |
| §4 (`04_discussion.tex`) | "Euclidean gap Transform" → tên đúng là *Euclidean Distance Transform*; tham chiếu sai "Table 7" (bảng so sánh với mô hình hiện có là Table 8) và "Table 8" (bảng MEF-PN35 là Table 9); chú thích về Dice 90.88% (LUNA16) và Miss Rate 7.62% (LIDC-IDRI) lấy từ hai dataset khác nhau |
| Phụ lục A (`08_appendix.tex`) | Hàng Case 24 trong Bảng A1 trùng hoàn toàn với hàng Tổng / Trung bình (95.34 / 91.47 / 95.40 / 4.60 / 98.64) |

## Hình ảnh

Ảnh được trích bằng `pdfimages -all -p` nên **giữ nguyên byte JPEG gốc** (không nén lại). Đặt tên theo vai trò trong bài:

| File | Nội dung | Trang PDF gốc |
| --- | --- | --- |
| `fig1_caaf_unet_architecture.jpg` | Hình 1 — kiến trúc CAAF-ResUNet | 7 |
| `fig2{a,b,c}_training_curve_{sobel,laplacian,hausdorff}.jpg` | Hình 2 — đường cong huấn luyện của 3 cấu hình loss | 18 |
| `fig3{a,b,c}_dice_dotplot_*.jpg` | Hình 3 — dot-plot phân bố Dice trên MEF-PN35 | 21 |
| `t10_C{1,2,3a,3b,4,5}_{slice,patch}.*` | Bảng 10 — ảnh CT slice và patch của từng case C1–C5 | 22–23 |
| `seg_C*_{sobel,laplacian,hausdorff}.jpg` | Bảng 11–13 — kết quả segmentation theo từng loss | 24–26 |
| `attn_C*_{sobel,laplacian,hausdorff}.*` | Bảng 11–13 — bản đồ attention (Grad-CAM) theo từng loss | 24–26 |

Lưu ý:

- `t10_C1_slice.png` là ảnh **ghép lại** bằng Pillow: trong PDF gốc ảnh CT slice của C1 bị lưu thành hai nửa trên/dưới, ghép lại cho khớp bố cục bài.
- Một số ảnh có định dạng PNG (do PDF gốc nhúng PNG), phần còn lại là JPEG.
- **Chữ bên trong hình** (nhãn trục, chú thích, tiêu đề panel) vẫn là **tiếng Anh** vì là một phần của ảnh gốc, không được vẽ lại.

## Kiểm tra đã thực hiện

- Văn bản nguồn là `../../MARKDOWN/caaf_resunet_markdown/paper.md`, đã đối chiếu từng từ với PDF gốc (và xem lại bằng mắt các công thức).
- Toàn bộ số thập phân trong bản dịch được đối chiếu tự động với `paper.md`; không còn sai lệch (lỗi duy nhất — thiếu "804" ở hàng Tổng của Bảng A1 — đã được sửa).
- Biên dịch sạch bằng `latexmk -xelatex` (exit 0, không có `Overfull`/`Undefined reference`; chỉ còn 2 cảnh báo `Underfull \hbox` vô hại ở danh mục tài liệu tham khảo).
- Thứ tự các ảnh trong Bảng 10–13 đã được kiểm tra bằng mắt trên PDF đã biên dịch.
