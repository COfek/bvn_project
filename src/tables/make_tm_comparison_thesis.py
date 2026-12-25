"""Table 6.1 of the thesis: the weighted-sum workload against the traffic model, on the 100 matrices of
run/tm100_2026_12. Written to a file of its own, tables/tm_tab_comparison_thesis.tex, because
tables/tm_tab_comparison.tex is the papers' table on 10 matrices (the submitted SAND 2027 version).
"""
import os

os.environ.setdefault("BVN_CAMPAIGN", "2026_12")
os.environ.setdefault("BVN_RUN_ROOT", "run/tm100_2026_12")      # before the import, which reads the data

from src.tables.tm_paper_figures import tab_compare  # noqa: E402

if __name__ == "__main__":
    tab_compare(fname="tm_tab_comparison_thesis.tex")
