"""Hàm dùng chung cho script sinh số liệu, bảng, hình nội bộ (Chương 3, 4, Mục 5.1-5.4, Phụ lục B).

Quy ước số giống `sinh_muc_5_5.py`: dấu phẩy thập phân trong bản tiếng Việt, dấu chấm trong Abstract, dấu trừ LaTeX.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
GEN = Path(__file__).resolve().parents[1] / "generated"
CAM = re.compile("RID" + "ER|NSCLC-Radio" + "mics|rò rỉ dữ " + "liệu|data lea" + "kage", re.I)      # từ không được xuất hiện trong báo cáo


def doc_json(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def num(v, nd=2, k=1.0, sign=False, en=False):
    if v is None or v != v:
        return "--"
    s = f"{abs(v * k):.{nd}f}"
    zero = float(s) == 0
    s = s if en else s.replace(".", ",")
    return ("" if zero else r"$-$" if v < 0 else "+" if sign else "") + s


def nghin(n, en=False):
    """5978 → 5.978 (Việt), 5,978 (Anh)."""
    s = f"{int(n):,}"
    return s if en else s.replace(",", ".")


def ci(c, nd=2, k=1.0, sign=False, en=False):
    return f"[{num(c[0], nd, k, sign, en)}{', ' if en else '; '}{num(c[1], nd, k, sign, en)}]"


def pval(p, en=False, rel=True):
    s = "<0.001" if p < 0.001 else f"{p:.3f}" if p < 0.9995 else "1.000"
    s = s if en else s.replace(".", "{,}")
    return f"$p{'' if s[0] == '<' else '='}{s}$" if rel else f"${s}$"


def pm(m, s, nd=2):
    return f"{num(m, nd)} $\\pm$ {num(s, nd)}"


def bold(cells, on):
    return [rf"\textbf{{{c}}}" if o else c for c, o in zip(cells, on)]


def best(vals, hi=True, nd=2):
    r = [None if v is None or v != v else round(v, nd) for v in vals]
    m = (max if hi else min)([x for x in r if x is not None])
    return [x == m for x in r]


def group(text, ncol, first=False):
    return ([] if first else [r"\addlinespace[3pt]"]) + [rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\textit{{{text}}}}}\\", r"\addlinespace[1pt]"]


class SoLieu:
    """Bộ `khóa → (số kiểu Việt, số kiểu Anh)` cho lời văn; mỗi khóa ghi một lần kèm nguồn."""

    def __init__(self):
        self.d = {}

    def put(self, key, vi, en=None, src=""):
        assert key not in self.d, key
        self.d[key] = (str(vi), str(vi if en is None else en), src)

    def num(self, key, v, nd=2, k=1.0, sign=False, src=""):
        self.put(key, num(v, nd, k, sign), num(v, nd, k, sign, True), src)

    def int(self, key, n, src=""):
        self.put(key, nghin(n), nghin(n, True), src)

    def test(self, key, t, src=""):
        """Kết quả của `clinical_stats.paired_family` (hiệu ở điểm %); .yn chỉ là "có" khi p Holm < 0,05."""
        d, p = t["mean_diff"], t["wilcoxon_p_holm"]
        self.num(key, d, 2, 1, True, src)
        self.num(key + ".do", abs(d), 2, src=src)
        self.put(key + ".ci", ci(t["diff_ci95"], 2, 1, True), ci(t["diff_ci95"], 2, 1, True, True), src)
        self.put(key + ".p", pval(p), pval(p, True), src)
        self.put(key + ".tho", pval(t["wilcoxon_p"]), pval(t["wilcoxon_p"], True), src)
        self.put(key + ".huong", "cao hơn" if d > 0 else "thấp hơn", "higher" if d > 0 else "lower", src)
        self.put(key + ".yn", "có ý nghĩa thống kê" if p < 0.05 else "không có ý nghĩa thống kê",
                 "statistically significant" if p < 0.05 else "not statistically significant", src)

    def tex(self):
        return "".join(f"\\dinhso{{{k}}}{{{v}}}{{{e}}}{' % ' + s if s else ''}\n" for k, (v, e, s) in self.d.items())


class Trich:
    """Lấy số từ văn bản đã kiểm toán bằng biểu thức chính quy; không khớp thì dừng, nên không có số nào nằm ngoài nguồn."""

    def __init__(self, path):
        self.path, self.text = path, (ROOT / path).read_text(encoding="utf-8")

    def __call__(self, pat, *, n=1):
        m = re.search(pat, self.text, re.S)
        if not m:
            raise LookupError(f"{self.path}: không khớp {pat!r}")
        g = [float(x.replace("−", "-").replace(".", "").replace(",", ".")) for x in m.groups()]
        assert len(g) == n, (pat, g)
        return g[0] if n == 1 else g


class Ghi:
    def __init__(self, script):
        self.head = f"% TỰ SINH bởi scripts/{script}. Không sửa tay.\n"

    def write(self, name, body):
        assert not CAM.search(body), name
        (GEN / name).write_text(self.head + body, encoding="utf-8", newline="\n")
        print("→", name)

    def table(self, name, caption, label, spec, head, rows, note="", size=r"\footnotesize", sep="3pt", pos="!htbp", stretch=None):
        """Bảng kéo hết bề ngang: `spec` có cột X/L thì dùng tabularx, không thì tabular*."""
        x = "L" in spec
        op = rf"\begin{{tabularx}}{{\linewidth}}{{@{{}}{spec}@{{}}}}" if x else \
            rf"\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}{spec}@{{}}}}"
        self.write(name + ".tex", "\n".join([
            rf"\begin{{table}}[{pos}]", r"\centering", rf"\caption{{{caption}}}\label{{{label}}}",
            rf"{size}\setlength{{\tabcolsep}}{{{sep}}}" + (rf"\renewcommand{{\arraystretch}}{{{stretch}}}" if stretch else ""),
            op, r"\toprule", head, r"\midrule", *rows, r"\bottomrule", r"\end{tabularx}" if x else r"\end{tabular*}",
            *([r"\par\vspace{3pt}", rf"\begin{{minipage}}{{\linewidth}}\footnotesize {note}\end{{minipage}}"] if note else []),
            r"\end{table}", ""]))

    def longtable(self, name, caption, label, spec, head, rows, size=r"\scriptsize", sep="4pt"):
        self.write(name + ".tex", "\n".join([
            rf"{{{size}\renewcommand{{\arraystretch}}{{1.05}}\setlength{{\tabcolsep}}{{{sep}}}", rf"\begin{{longtable}}{{@{{}}{spec}@{{}}}}",
            rf"\caption{{{caption}}}\label{{{label}}}\\", r"\toprule", head, r"\midrule\endfirsthead", r"\toprule", head,
            r"\midrule\endhead", r"\bottomrule\endfoot", *rows, r"\end{longtable}}", ""]))
