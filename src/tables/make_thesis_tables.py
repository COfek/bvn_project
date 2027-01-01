"""The thesis's layout of four tables it shares with the papers: the same numbers, written to files of
their own (<name>_thesis.tex), so the papers' tables stay as they are (review of 2026-12-26).

- one order of the engines in every table: Hungarian, GW Dynamic, GW Static, WWFA;
- one name per setup: "Radix $B=2$", "Euler depth 4"; numbers without a thousands separator;
- Euler against Radix: without the empty "Radix (none)" row.

Reads tables/<name>.tex as make_paper_tables.py wrote them, so run that first. The MoE table is the exception:
the thesis has its own campaign of 108 matrices (moe256_clean_campaign.py, 2026-12-27), the papers 36.
"""
import re

from src.tables.make_moe256_table import table as moe_table
from src.utils.paths import TABLES

ORDER = ["Hungarian", "GW Dynamic", "GW Static", "WWFA"]


def by_engine(text):
    """The same table with its blocks, one per engine, in the thesis's order."""
    head, body = text.split("\\midrule\n", 1)
    body, foot = body.split("\\bottomrule", 1)
    blocks = {re.search(r"\{\*\}\{(.+?)\}", b).group(1): b for b in body.split("\\midrule\n")}
    assert sorted(blocks) == sorted(ORDER), list(blocks)
    return head + "\\midrule\n" + "\\midrule\n".join(blocks[e] for e in ORDER) + "\\bottomrule" + foot


def write(name, change, old=None):
    old = old or (TABLES / f"{name}.tex").read_text(encoding="utf8")
    new = change(old)
    note = f"% The thesis's layout of {name}.tex, by src/tables/make_thesis_tables.py. Do not edit by hand.\n"
    (TABLES / f"{name}_thesis.tex").write_text(note + new, encoding="utf8")
    print("wrote", f"{name}_thesis.tex")


def no_empty_row(text):
    lines = [ln for ln in text.splitlines(keepends=True) if not ln.startswith("Radix (none)")]
    assert len(lines) == len(text.splitlines()) - 1
    return "".join(lines)


if __name__ == "__main__":
    write("tab_results_summary", by_engine)
    write("tab_euler_all_engines", lambda t: by_engine(re.sub(r"& depth (\d)      ", r"& Euler depth \1", t)))
    write("tab_euler_vs_radix", no_empty_row)
    write("moe256_tab_summary",
          lambda t: by_engine(t.replace("{,}", "").replace("  & $B=", "  & Radix $B=")),
          "\n".join(moe_table("run/moe108_2026_12", "run/moe108_2026_12/moe256/distinct_per_matrix.csv")) + "\n")
