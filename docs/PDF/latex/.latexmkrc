# latexmk: dùng XeLaTeX (cần cho fontspec / unicode-math / polyglossia tiếng Việt).
$pdf_mode = 5;          # 5 = xelatex
$xelatex = 'xelatex -interaction=nonstopmode -file-line-error -synctex=1 %O %S';
$bibtex_use = 0;        # tài liệu tham khảo dùng thebibliography, không dùng BibTeX
