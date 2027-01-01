"""Table 6.1 of the thesis: the weighted-sum workload against the traffic model, on the 100 matrices of
run/tm100_2026_12, every Radix base and Euler depth 4. Written to a file of its own,
tables/tm_tab_comparison_thesis.tex, because tables/tm_tab_comparison.tex is the papers' table on 10
matrices (the submitted SAND 2027 version).
"""
import os

os.environ.setdefault("BVN_CAMPAIGN", "2026_12")
os.environ.setdefault("BVN_RUN_ROOT", "run/tm100_2026_12")      # before the import, which reads the data

from src.tables.tm_paper_figures import tab_compare  # noqa: E402
from src.utils.paths import TABLES  # noqa: E402

NAMES = {"BvN": "Unsplit", **{f"B{b}": f"Radix $B={b}$" for b in (16, 8, 4, 2)}, "Euler d4": "Euler depth 4"}

if __name__ == "__main__":
    tab_compare(fname="tm_tab_comparison_thesis.tex", names=NAMES)
    path = TABLES / "tm_tab_comparison_thesis.tex"
    path.write_text(path.read_text(encoding="utf8").replace("{,}", ""), encoding="utf8")   # as in Tables 5.1-5.4
