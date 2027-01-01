"""MoE traffic at n = 256 in the thesis, Section 6.2: one panel per cost, the Radix base on the x axis
(Ofek 2026-12-26: with T_parallel against C/S or N the lines went back and forth, as they did on the traffic
model). Throughput traces on top, MMLU below; T_parallel, C/S and N from left to right. Each point is the
mean over the 54 matrices of the family, the numbers of the table moe256_tab_summary.

Reads  <BVN_RUN_ROOT, default run/moe108_2026_12>/moe256/moe256_results.csv
Writes moe_costs.pdf|png to the figure folder of the venue; draw it with BVN_VENUE=sand (the thesis's font).
The papers' figure of the same workload is fig_moe_tradeoffs.py, and the traffic model's is fig_tm_costs.py.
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

RUN = os.environ.get("BVN_RUN_ROOT", "run/moe108_2026_12")
ENG = [("Hungarian", "#0072B2", "o"), ("GW Dynamic", "#D55E00", "s"),
       ("GW Static", "#009E73", "^"), ("WWFA", "#CC79A7", "D")]
CONFIGS, TICKS = ["BvN", "B16", "B8", "B4", "B2"], ["unsplit", "16", "8", "4", "2"]
FAMILIES = ["MoE throughput", "MoE mmlu"]            # top row, bottom row
COSTS = [("runtime_ms", r"$T_{\mathrm{parallel}}$ [ms]", [10, 30, 100, 300, 1000, 3000, 10000], (8, 12000)),
         ("C_over_S", "cycle ratio $C/S$", None, (.98, 1.5)),
         ("N", "configurations $N$", [1000, 2000, 5000, 10000, 20000], (650, 27000))]
X = [-.3, 1, 2, 3, 4]                       # room for the word "unsplit"

FS = 9
plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS, "xtick.labelsize": FS,
                     "ytick.labelsize": FS, "legend.fontsize": FS, "text.usetex": True,
                     "font.family": "serif", "text.latex.preamble": FONT_PREAMBLE})

res = pd.read_csv(REPO / RUN / "moe256" / "moe256_results.csv")
mean = res.groupby(["regime", "engine", "config"])[["N", "C_over_S", "runtime_ms"]].mean()
for fam in FAMILIES:
    d = res[res.regime == fam]
    print(f"{fam}: {len(d.groupby(['trace', 'sample']))} matrices")

fig, axes = plt.subplots(2, 3, figsize=(FULL_W, 3.7))
for row, fam in zip(axes, FAMILIES):
    for ax, (cost, title, yticks, ylim) in zip(row, COSTS):
        for name, col, mk in ENG:
            ax.plot(X, [mean.loc[(fam, name, c), cost] for c in CONFIGS], "-" + mk, color=col, ms=4.5, lw=1.2,
                    mec="white", mew=.5, label=name)
        if yticks:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(FixedLocator(yticks))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(*ylim)
        ax.set_xlim(-.75, 4.3)
        ax.set_xticks(X, TICKS)
        ax.set_xlabel("Radix base $B$", labelpad=1)
        ax.set_title(title, pad=3)
        ax.grid(True, ls=":", lw=.35, alpha=.6)
        ax.tick_params(pad=1.5)
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False,
           handletextpad=.4, columnspacing=1.4, borderaxespad=0.1)
fig.tight_layout(rect=(0, 0, 1, .95), h_pad=.6, w_pad=.5)
for ext in ("pdf", "png"):
    fig.savefig(PLOTS / f"moe_costs.{ext}", dpi=200)
print("saved moe_costs")
