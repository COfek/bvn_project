"""GW Static with Euler splitting at every depth 0..14: T_parallel against N, and the DCT of
configurations alone (Ofek 2026-12-03: "run with only gw static until depth 14 and make the tcompute
to permutations and the DCT of one parameter only the configurations because we dont care for cycle
and draw the whole map of the DCT").

GW Static is strong, so C = S at every depth (checked on every matrix below) and C * T_unit is the
same for every depth; the DCT then differs between depths only by T_parallel + N * T_config.

Data: run/gw_static_full_depth_2026_12/heavy_static/<latest>/results_stats.csv (105 matrices, the first
5 dropped as warm-up). T_parallel = split + slowest component; depth 0 is the unsplit decomposition.

(a) T_parallel against N, one point per depth, error bars one standard deviation across matrices.
(b) DCT of each depth relative to the best depth at that T_config, from 1 ns to 1 ms, with the
    winning depth along the top.

Output: <paper>/figure_options/gw_static_full_depth/gw_static_full_depth.{pdf,png}; the table and the
switch points are printed.
"""
from __future__ import annotations
import glob
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from _paths import PAPER, REPO
from _venue import FULL_W
from winner_colors import PAPER_RC, tex_time

RUN = sorted(glob.glob(str(REPO / "run/gw_static_full_depth_2026_12/heavy_static/2*/results_stats.csv")))
RUN = [r for r in RUN if not os.path.exists(os.path.join(os.path.dirname(r), "ABORTED.txt"))][-1]
OUT = PAPER / "figure_options" / "gw_static_full_depth"
OUT.mkdir(parents=True, exist_ok=True)

d = pd.read_csv(RUN).iloc[5:]                    # the first 5 matrices are warm-up
P = "euler_heuristic_ruined_depth"
DEPTHS = list(range(15))
t_cols = [d.bvn_runtime] + [d[f"{P}{k}_split"] + d[f"{P}{k}_time"] for k in DEPTHS[1:]]
n_cols = [d.bvn_perms] + [d[f"{P}{k}_perms"] for k in DEPTHS[1:]]
c_cols = [d.bvn_cycle] + [d[f"{P}{k}_cycle"] for k in DEPTHS[1:]]
assert all((c == d.bvn_cycle).all() for c in c_cols), "C differs between depths on some matrix"
T = np.array([t.mean() * 1e3 for t in t_cols])  # ms
TS = np.array([t.std() * 1e3 for t in t_cols])
N = np.array([n.mean() for n in n_cols])

print(f"{RUN}\n{len(d)} matrices, C = S = {d.bvn_cycle.mean():.1f} on average at every depth")
print("depth  T_parallel ms (sd)   N")
for k in DEPTHS:
    print(f"{k:5d}  {T[k]:8.2f} ({TS[k]:5.2f})  {N[k]:8.1f}")

tc = np.logspace(-6, 0, 3001)                    # T_config in ms: 1 ns .. 1 ms
DCT = T[:, None] + N[:, None] * tc[None, :]
best = DCT.min(axis=0)
win = DCT.argmin(axis=0)
edges = [0] + list(np.flatnonzero(np.diff(win)) + 1) + [len(tc)]
for a, b in zip(edges[:-1], edges[1:]):
    print(f"depth {win[a]:2d} wins for T_config {tex_time(tc[a])} .. {tex_time(tc[b - 1])}".replace("\\,", " ").replace("$\\mu$", "u"))

plt.rcParams.update(PAPER_RC)
fig, (axa, axb) = plt.subplots(1, 2, figsize=(FULL_W, 0.40 * FULL_W),
                               gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.30})

# (a) T_parallel against N
axa.errorbar(N, T, yerr=TS, fmt="o-", color="#009E73", ms=3, lw=0.8, elinewidth=0.6, capsize=1.5)
for k in DEPTHS:
    if k >= 9:                                   # crowd at N = S; labelled as a group below
        continue
    axa.annotate(f"${k}$", (N[k], T[k]), xytext=(4, 2), textcoords="offset points", fontsize=7)
axa.annotate("$9$--$14$", (N[14], T[14]), xytext=(-8, 6), textcoords="offset points", fontsize=7,
             ha="center")
axa.set_yscale("log")
axa.set_yticks([40, 60, 100, 200, 400])
axa.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"${v:g}$"))
axa.yaxis.set_minor_formatter(FuncFormatter(lambda v, _p: ""))
axa.set_xlabel("configurations $N$")
axa.set_ylabel(r"$T_{\mathrm{parallel}}$ (ms)")
axa.set_title("(a) one point per Euler depth $d$", fontsize=9, pad=3)

# (b) DCT relative to the best depth, configurations only
cmap = plt.get_cmap("viridis")
for k in DEPTHS:
    rel = (DCT[k] / best - 1) * 100
    if rel.min() > 30:                           # depths 0 and 1 stay far above the drawn range
        continue
    axb.plot(tc, rel, color=cmap(k / 14), lw=1.4 if k in set(win) else 0.7,
             ls="-" if k in set(win) else "--")
# the winning depth along the top: a strip in the depth's colour, its number inside
strip = axb.inset_axes([0, 1.02, 1, 0.09], sharex=axb)
for a, b in zip(edges[:-1], edges[1:]):
    strip.axvspan(tc[a], tc[b - 1] if b < len(tc) else tc[-1], color=cmap(win[a] / 14), lw=0)
    if a:
        axb.axvline(tc[a], color="0.6", lw=0.4, zorder=0)
    strip.text(np.sqrt(tc[a] * tc[b - 1]), 0.5, f"${win[a]}$", ha="center", va="center", fontsize=7,
               color="white")
strip.set_yticks([])
strip.tick_params(labelbottom=False, bottom=False, which="both")
strip.text(-0.01, 0.5, "best $d$", transform=strip.transAxes, ha="right", va="center", fontsize=7)
for sp in strip.spines.values():
    sp.set_visible(False)
axb.set_xscale("log")
axb.set_xlim(tc[0], tc[-1])
axb.set_ylim(0, 30)
axb.xaxis.set_major_formatter(FuncFormatter(tex_time))
axb.set_xlabel(r"$T_{\mathrm{config}}$")
axb.set_ylabel(r"DCT above the best depth (\%)")
axb.set_title(r"(b) $T_{\mathrm{parallel}} + N \cdot T_{\mathrm{config}}$", fontsize=9, pad=16)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 14))
cb = fig.colorbar(sm, ax=axb, pad=0.02, aspect=18)
cb.set_label("Euler depth $d$", fontsize=8)
cb.ax.tick_params(labelsize=7)

for ext in ("pdf", "png"):
    fig.savefig(OUT / f"gw_static_full_depth.{ext}", dpi=200, bbox_inches="tight")
print("saved", OUT / "gw_static_full_depth.pdf")
