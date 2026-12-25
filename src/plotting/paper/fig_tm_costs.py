"""The traffic model (TM) in the thesis, Section 6.1: one panel per cost, the Radix base or the Euler
depth on the x axis (Ofek 2026-12-25: with T_parallel against C the line went back and forth, since C is
not monotone in the base). Radix on top, Euler below; T_parallel, C/S and N from left to right.

Reads  <BVN_RUN_ROOT, default run/tm100_2026_12>/tm_workload/tm_results.csv, regime "TM dense"
Writes tm_costs.pdf|png to the figure folder of the venue; draw it with BVN_VENUE=sand (the thesis's font).
The papers' figure of the same workload is fig_tm_tradeoffs.py.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

from src.plotting.venue import FONT_PREAMBLE, FULL_W
from src.utils.paths import PLOTS, REPO

RUN = os.environ.get("BVN_RUN_ROOT", "run/tm100_2026_12")
ENG = [("Hungarian", "#0072B2", "o"), ("GW Dynamic", "#D55E00", "s"),
       ("GW Static", "#009E73", "^"), ("WWFA", "#CC79A7", "D")]
ROWS = [(["BvN", "B16", "B8", "B4", "B2"], ["unsplit", "16", "8", "4", "2"], "Radix base $B$"),
        (["BvN"] + [f"Euler d{d}" for d in (1, 2, 3, 4)], ["unsplit", "1", "2", "3", "4"], "Euler depth")]
COSTS = [("runtime_ms", r"$T_{\mathrm{parallel}}$ [ms]", [10, 20, 50, 100, 200, 500, 1000], (10, 1050)),
         ("C_over_S", "cycle ratio $C/S$", None, (.98, 1.42)),
         ("N", "configurations $N$", [500, 1000, 2000, 5000, 10000], (350, 14000))]
X = [-.3, 1, 2, 3, 4]                       # room for the word "unsplit"

FS = 9
plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS, "xtick.labelsize": FS,
                     "ytick.labelsize": FS, "legend.fontsize": FS, "text.usetex": True,
                     "font.family": "serif", "text.latex.preamble": FONT_PREAMBLE})

res = pd.read_csv(REPO / RUN / "tm_workload" / "tm_results.csv")
res = res[res.regime == "TM dense"]
mean = res.groupby(["engine", "config"])[["N", "C_over_S", "runtime_ms"]].mean()
print(f"TM dense: {res.matrix.nunique()} matrices")

fig, axes = plt.subplots(2, 3, figsize=(FULL_W, 3.7))
for row, (configs, ticks, xlabel) in zip(axes, ROWS):
    for ax, (cost, title, yticks, ylim) in zip(row, COSTS):
        for name, col, mk in ENG:
            ax.plot(X, [mean.loc[(name, c), cost] for c in configs], "-" + mk, color=col, ms=4.5, lw=1.2,
                    mec="white", mew=.5, label=name)
        if yticks:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(FixedLocator(yticks))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(*ylim)
        ax.set_xlim(-.75, 4.3)
        ax.set_xticks(X, ticks)
        ax.set_xlabel(xlabel, labelpad=1)
        ax.set_title(title, pad=3)
        ax.grid(True, ls=":", lw=.35, alpha=.6)
        ax.tick_params(pad=1.5)
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False,
           handletextpad=.4, columnspacing=1.4, borderaxespad=0.1)
fig.tight_layout(rect=(0, 0, 1, .95), h_pad=.6, w_pad=.5)
for ext in ("pdf", "png"):
    fig.savefig(PLOTS / f"tm_costs.{ext}", dpi=200)
print("saved tm_costs")
