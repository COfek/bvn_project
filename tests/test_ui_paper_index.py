"""Paper figures tab: which generated file is which figure or table, read from the paper's .tex."""
from src.ui import paper_index


def test_numbers_follow_the_environments(tmp_path):
    (tmp_path / "main_paper.tex").write_text(r"""
\begin{figure}\includegraphics[width=1cm]{plots_pdf/a.pdf}\end{figure}
\begin{table}hand-written, no input\end{table}
% \begin{figure}\includegraphics{plots_pdf/commented.pdf}\end{figure}
\begin{figure*}\includegraphics{plots_pdf/b1.pdf}\includegraphics{plots_pdf/b2.pdf}\end{figure*}
\begin{table}\resizebox{1cm}{!}{\input{tables/t.tex}}\end{table}
""", encoding="utf-8")
    got = [(i["kind"], i["num"], i["stems"]) for i in paper_index.items("main", tmp_path)]
    assert got == [("Figure", 1, ["a"]), ("Figure", 2, ["b1", "b2"]), ("Table", 2, ["t"])]


def test_no_paper_gives_nothing(tmp_path):
    assert paper_index.items("main", tmp_path) == []
