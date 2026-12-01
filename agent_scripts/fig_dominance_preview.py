"""The setups that no other setup beats on all three costs: a preview kept for discussion, not in
any paper (Ofek 2026-12-01: "lets keep the non dominated figure for now at the side").

A setup is dominated if another setup is at least as good in all three of T_parallel, C and N and
better in at least one (the strict rule of §6.2-§6.3 of the SAND paper). The pool is all 36 setups
of the paper's tables: 4 engines x (unsplit, Radix B = 16, 8, 4, 2, Euler depth 1-4). Values are read
from the generated tables, so they match the paper exactly:
  tables/tab_results_summary.tex    unsplit and Radix (Table 1 of the SAND paper)
  tables/tab_euler_all_engines.tex  Euler (Table 2)

Writes PAPER/figure_options/dominance/: non_dominated.png (T against C, and T against N, for the
non-dominated setups) and README.md (the list, with each setup's T, C and N).
Run:  .venv/Scripts/python.exe agent_scripts/fig_dominance_preview.py
"""
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from _paths import PAPER, TABLES

OUT = PAPER / "figure_options" / "dominance"
OUT.mkdir(parents=True, exist_ok=True)
MULTI = re.compile(r"\\multirow\{\d+\}\{\*\}\{(.+?)\}")
ROW = re.compile(r"\s*&\s*(.+?)\s*&\s*(.+?)\s*&\s*(.+?)\s*&\s*(.+?)\s*\\\\")


def num(s):
    return float(re.sub(r"[^\d.]", "", s))


def parse(name, kind):
    rows, eng = [], None
    for line in (TABLES / name).read_text(encoding="utf-8").splitlines():
        m = MULTI.search(line)
        if m:
            eng = m.group(1)
            continue
        m = ROW.match(line)
        if m and eng:
            raw = m.group(1)
            if "Unsplit" in raw:
                split, lab = "unsplit", "unsplit"
            elif kind == "R":
                split, lab = "Radix", "B" + re.sub(r"\D", "", raw)
            else:
                split, lab = "Euler", "d" + re.sub(r"\D", "", raw)
            rows.append(dict(eng=eng, split=split, lab=lab, T=num(m.group(2)), C=num(m.group(3)),
                             N=num(m.group(4))))
    return rows


R = parse("tab_results_summary.tex", "R")
E = parse("tab_euler_all_engines.tex", "E")
ALL = R + [e for e in E if e["split"] != "unsplit"]
COL = {"Hungarian": "#0072B2", "GW Dynamic": "#D55E00", "GW Static": "#009E73", "WWFA": "#CC79A7"}
MKS = {"unsplit": "o", "Radix": "s", "Euler": "^"}
S = 8211


def dominated(s, pool):
    k = ("T", "C", "N")
    return any(all(o[x] <= s[x] for x in k) and any(o[x] < s[x] for x in k)
               for o in pool if o is not s)


def name(s):
    lab = {"unsplit": "unsplit"}.get(s["lab"]) or (
        f"Radix B={s['lab'][1:]}" if s["split"] == "Radix" else f"Euler depth {s['lab'][1:]}")
    return f"{s['eng']}, {lab}"


front = [s for s in ALL if not dominated(s, ALL)]
assert len(ALL) == 36, len(ALL)
# Radix alone (Ofek 2026-12-01: "only show me radix and not mixed with euler"): the pool is the
# unsplit decompositions and the Radix bases, 20 setups
front_r = [s for s in R if not dominated(s, R)]
assert len(R) == 20, len(R)


def draw(front, pool, fname, what, off=None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    OFF = {("C", "WWFA", "B4"): (6, -10), ("C", "GW Static", "B4"): (6, 4),
           ("N", "WWFA", "B4"): (6, -10), ("N", "GW Static", "B4"): (6, 4),
           ("C", "Hungarian", "d4"): (6, 6), ("C", "GW Dynamic", "d4"): (6, 0),
           ("C", "GW Static", "d3"): (6, -5), ("C", "GW Static", "d4"): (6, -11),
           ("N", "Hungarian", "B4"): (6, 6), ("N", "Hungarian", "d3"): (7, -5),
           ("N", "Hungarian", "d4"): (-7, -6), ("N", "GW Dynamic", "d4"): (-6, -11),
           ("N", "GW Static", "d3"): (-7, 7), ("N", "GW Static", "d4"): (-7, -6)}
    for ax, xk in zip(axes, ("C", "N")):
        for s in front:
            ax.plot(s[xk], s["T"], MKS[s["split"]], color=COL[s["eng"]], ms=8, markeredgecolor="k",
                    markeredgewidth=.4)
            lab = s["lab"].replace("B", "$B$=").replace("d", "depth ")
            dx, dy = {**OFF, **(off or {})}.get((xk, s["eng"], s["lab"]), (6, 2))
            ax.annotate(f"{s['eng']}, {lab}", (s[xk], s["T"]), xytext=(dx, dy),
                        textcoords="offset points", color=COL[s["eng"]], fontsize=7.5,
                        ha="right" if dx < 0 else "left", va="center")
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        lo, hi = ax.get_ylim()
        ax.yaxis.set_major_locator(FixedLocator([t for t in (10, 20, 50, 100, 200, 500, 1000)
                                                 if lo <= t <= hi]))
        ax.set_ylabel(r"$T_{\mathrm{parallel}}$ [ms]")
        ax.grid(True, ls=":", lw=.4, alpha=.7)
    axes[0].axvline(S, color="gray", ls=":", lw=1)
    axes[0].set_xlabel("cycle length $C$")
    axes[1].set_xscale("log")
    axes[1].xaxis.set_minor_locator(NullLocator())
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    lo, hi = axes[1].get_xlim()
    axes[1].xaxis.set_major_locator(FixedLocator([t for t in (500, 700, 1000, 2000, 3000, 5000, 10000)
                                                  if lo <= t <= hi]))
    axes[1].set_xlabel("number of configurations $N$")
    hand = [Line2D([], [], marker="o", ls="", color=c, label=e, ms=7) for e, c in COL.items()]
    hand += [Line2D([], [], marker=m, ls="", color="0.5", label=k, ms=7) for k, m in MKS.items()
             if any(s["split"] == k for s in front)]
    fig.legend(handles=hand, loc="upper center", ncol=7, frameon=False, fontsize=9)
    fig.suptitle(f"{what}: the {len(front)} setups no other setup in it beats on all of $T$, $C$ and $N$ "
                 f"({len(pool) - len(front)} of {len(pool)} dropped)", y=0.9, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(OUT / fname, dpi=160)
    plt.close(fig)



draw(front, ALL, "non_dominated.png", "All 36 setups")
draw(front_r, R, "non_dominated_radix.png", "Radix and unsplit only",
     off={("N", "Hungarian", "B4"): (5, -15), ("N", "GW Dynamic", "B4"): (6, -7),
          ("N", "GW Static", "B16"): (6, 6), ("N", "GW Static", "unsplit"): (-7, 0),
          ("C", "GW Dynamic", "B4"): (6, 5), ("C", "Hungarian", "B4"): (6, -5)})

lines = [
    "# Non-dominated setups (preview, not in any paper)",
    "",
    "Kept for discussion (Ofek 2026-12-01: \"lets keep the non dominated figure for now at the",
    "side\"). Drawn by `bvn_project/agent_scripts/fig_dominance_preview.py` from the paper's tables",
    "(`tables/tab_results_summary.tex`, `tables/tab_euler_all_engines.tex`), uniform workload.",
    "",
    "A setup is **dominated** if another setup is at least as good in all three of T_parallel, C and",
    "N and better in at least one. Pool: the 36 setups of the tables (4 engines x unsplit, Radix",
    "B = 16, 8, 4, 2, Euler depth 1-4).",
    "",
    f"**{len(front)} of the {len(ALL)} setups are not dominated:**",
    "",
    "| Setup | T_parallel (ms) | C | N |",
    "|---|---:|---:|---:|",
]
for s in sorted(front, key=lambda s: s["T"]):
    lines.append(f"| {name(s)} | {s['T']:g} | {s['C']:g} | {s['N']:g} |")
lines += ["", "Figure: `non_dominated.png` (T against C, and T against N).", "",
          "## Radix alone",
          "",
          "The same rule with the pool restricted to the unsplit decompositions and the Radix bases",
          f"(20 setups, no Euler). **{len(front_r)} of them are not dominated:**",
          "",
          "| Setup | T_parallel (ms) | C | N |",
          "|---|---:|---:|---:|"]
for s in sorted(front_r, key=lambda s: s["T"]):
    lines.append(f"| {name(s)} | {s['T']:g} | {s['C']:g} | {s['N']:g} |")
lines += ["", "Figure: `non_dominated_radix.png`."]
(OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(len(front), "non-dominated:", [name(s) for s in front])
print(len(front_r), "non-dominated, Radix only:", [name(s) for s in front_r])
