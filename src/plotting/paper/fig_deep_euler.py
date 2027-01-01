"""Euler splitting from depth 0 (unsplit) to full depth, for the appendix on deeper splits of the
shortened SAND copy (Ofek, 2026-12-10: "maybe we should just move this to an appendix put the image of
the deeper split there and explain there that time stops falling after a certain depth").

Data: run/deep_euler_2026_12 (experiments/run_deep_euler_2026_12.ps1): the paper's uniform workload,
n = k = 256, seed 42, 105 matrices of which the first 5 are warm-up, so the 100 kept are the first 100
of the paper's 995; split heuristic_ruined; every engine at depths 0-8, 10, 12, 14.

(a) T_parallel = split + slowest component matrix, in ms, per engine; the split alone dashed (it is
    the same procedure for every engine, so one dashed line, their mean, would hide nothing: drawn per
    engine all the same, in the engine's color, thin).
(b) the number of configurations N, per engine, with N = S marked.

Run (PowerShell): $env:BVN_VENUE='sand'; .venv\\Scripts\\python.exe -m src.plotting.paper.fig_deep_euler
Output: PLOTS/deep_euler.pdf|png, and the numbers it draws in run/deep_euler_2026_12/summary.txt
"""
import glob
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.paths import REPO, PLOTS
from src.plotting.winner_colors import PAPER_RC
from src.plotting.venue import FULL_W

RUN = REPO / "run" / "deep_euler_2026_12"
WARMUP = 5
DEPTHS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14]
# Figure 4's engine colors and markers (fig_paper_tradeoffs.py)
ENG = [("Hungarian", "maximum", "#0072B2", "o"), ("GW Dynamic", "heavy", "#D55E00", "s"),
       ("GW Static", "heavy_static", "#009E73", "^"), ("WWFA", "wwfa", "#CC79A7", "D")]


def load(engine):
    f = sorted(glob.glob(str(RUN / engine / "*" / "results_stats.csv")))[-1]
    d = pd.read_csv(f).iloc[WARMUP:]
    rows = []
    for k in DEPTHS:
        if k == 0:
            rows.append((k, 0.0, d.bvn_runtime.mean() * 1e3, d.bvn_cycle.mean(), d.bvn_perms.mean()))
        else:
            p = f"euler_heuristic_ruined_depth{k}_"
            rows.append((k, d[p + "split"].mean() * 1e3, d[p + "time"].mean() * 1e3,
                         d[p + "cycle"].mean(), d[p + "perms"].mean()))
    out = pd.DataFrame(rows, columns=["depth", "split_ms", "leaf_ms", "C", "N"])
    out["T_ms"] = out.split_ms + out.leaf_ms
    return out, len(d)


THESIS = os.environ.get("BVN_THESIS") == "1"   # the thesis: labelled time ticks, own file (2026-12-26)
plt.rcParams.update(PAPER_RC)
L_IN, R_IN, GAPX_IN, MAP_H, TOP_IN, BOT_IN = 0.50, 0.08, 0.55, 1.35, 0.06, 0.78
W = (FULL_W - L_IN - R_IN - GAPX_IN) / 2
H_IN = TOP_IN + MAP_H + BOT_IN
fig = plt.figure(figsize=(FULL_W, H_IN))
axes = [fig.add_axes([(L_IN + j * (W + GAPX_IN)) / FULL_W, BOT_IN / H_IN, W / FULL_W, MAP_H / H_IN])
        for j in range(2)]
lines = []
S = None
for name, eng, col, mk in ENG:
    t, n = load(eng)
    if eng == "maximum":
        S = t.C.iloc[0]          # Hungarian's unsplit cycle is S
    lines.append(f"{name} ({n} matrices)\n" + t.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    axes[0].plot(t.depth, t.T_ms, "-", marker=mk, color=col, ms=3.5, lw=1, markeredgecolor="white",
                 markeredgewidth=.4, label=name)
    axes[0].plot(t.depth[1:], t.split_ms[1:], "--", color=col, lw=0.7)
    axes[1].plot(t.depth, t.N, "-", marker=mk, color=col, ms=3.5, lw=1, markeredgecolor="white",
                 markeredgewidth=.4, label=name)
axes[1].axhline(S, color="k", ls=":", lw=0.8)
axes[1].annotate(r"$N = S$", (12, S), textcoords="offset points", xytext=(0, -3), va="top", ha="center", fontsize=8)
axes[0].set_yscale("log")
axes[0].set_ylabel(r"$T_{\mathrm{parallel}}$ (ms)", labelpad=1)
axes[1].set_ylabel(r"configurations $N$", labelpad=1)
for j, ax in enumerate(axes):
    ax.set_xticks(DEPTHS)
    ax.set_xticklabels([str(k) if k in (0, 1, 2, 3, 4, 6, 8, 10, 12, 14) else "" for k in DEPTHS])
    ax.set_xlabel("Euler depth", labelpad=1)
    ax.tick_params(pad=1.5)
    ax.annotate(f"({'ab'[j]})", (0.5, 0), xycoords="axes fraction", xytext=(0, -23),
                textcoords="offset points", ha="center", va="top")
axes[0].set_ylim(top=1000)
if THESIS:
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    axes[0].yaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 500]))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylabel(r"$T_{\mathrm{parallel}}$ [ms]", labelpad=1)
NAME = "deep_euler_thesis" if THESIS else "deep_euler"
h, l = axes[0].get_legend_handles_labels()
h.append(plt.Line2D([], [], color="0.3", ls="--", lw=0.7)); l.append("split alone")
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.0),
           handlelength=1.8, columnspacing=1.2)
fig.savefig(PLOTS / f"{NAME}.pdf")
fig.savefig(PLOTS / f"{NAME}.png", dpi=140)
open(RUN / "summary.txt", "w", encoding="utf-8").write("\n\n".join(lines) + "\n")
print("\n\n".join(lines))
