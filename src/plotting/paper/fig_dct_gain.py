"""How much does the best setup gain over the earlier design, PD(radix-split(D,2), WWFA)?

Chen's note on the fast-engines results (2026-12-09, p. 4 of for_chen/fast_engines_2026_12.pdf, via Ofek):
"a DCT graph comparing, at each point of the map, the winner against Radix B=2, to see how much we gain
over previous work (maybe not much)". In the paper since 2026-12-10, as an appendix of the shortened SAND
copy (Ofek: "I want this to also be an appendix with a short paragraph"); moved from agent_scripts/.

Same setups, data and grid as Figure 5 (src/plotting/paper/winner_map_tcalc_sensitivity.py with
BVN_TCFG_LO_EXP=-6, BVN_PANELS=256): every engine x {unsplit, Radix B=16..2, Euler d=1..4},
DCT = s * T_parallel + T_config * (N + C * r), with r = T_unit / T_config from 5 to 1000 and T_config
from 1 ns to 1 ms; s = 1 (measured) and s = 1/256. Plotted: DCT(WWFA B=2) / min over all setups of DCT.
1 means the earlier design is the best setup at that point.

Run (PowerShell): $env:BVN_CAMPAIGN='2026_12'; $env:BVN_RUN_ROOT='run/fast_engines_2026_12'
                  $env:BVN_VENUE='sand'; .venv\\Scripts\\python.exe -m src.plotting.paper.fig_dct_gain
Output: PLOTS/dct_gain_over_bhavan.pdf|png (the figure), run/dct_gain_2026_12/summary.txt (the numbers)
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter

from src.utils.paths import REPO, PLOTS
from src.plotting.winner_colors import PAPER_RC, tex_time
from src.plotting.venue import FULL_W
from src.utils.campaign_data import CAMPAIGN, radix_frame, euler_frame, EULER_WINDOW

assert CAMPAIGN == "2026_12", "set BVN_CAMPAIGN=2026_12 (the campaign Figure 5 is drawn from)"
OUT = REPO / "run" / "dct_gain_2026_12"
OUT.mkdir(parents=True, exist_ok=True)

ENG = [("Hungarian", "max", "maximum"), ("WWFA", "wwfa", "wwfa"),
       ("GW Dynamic", "heavy", "heavy"), ("GW Static", "heavy_static", "heavy_static")]
configs = {}
for name, re_, pre in ENG:                      # exactly as winner_map_tcalc_sensitivity.py
    dr = radix_frame(re_, rows=EULER_WINDOW)
    for b in [16, 8, 4, 2]:
        configs[f"{name} B{b}"] = (dr[f"{pre}_{b}_perms"].mean(), dr[f"{pre}_{b}_cycle"].mean(),
                                   dr[f"{pre}_{b}_time"].mean() * 1000)
    de = euler_frame(pre)
    configs[f"{name} unsplit"] = (de["bvn_perms"].mean(), de["bvn_cycle"].mean(), de["bvn_runtime"].mean() * 1000)
    for d in [1, 2, 3, 4]:
        tc = (de[f"euler_heuristic_ruined_depth{d}_time"].mean()
              + de[f"euler_heuristic_ruined_depth{d}_split"].mean()) * 1000
        configs[f"{name} Euler d{d}"] = (de[f"euler_heuristic_ruined_depth{d}_perms"].mean(),
                                         de[f"euler_heuristic_ruined_depth{d}_cycle"].mean(), tc)
labels = list(configs)
NCT = np.array([configs[l] for l in labels])
BASE = labels.index("WWFA B2")

tcfg = np.logspace(-6, 0, 440)                  # 1 ns .. 1 ms, in ms
rgrid = np.logspace(np.log10(5), 3, 220)
TC, R = np.meshgrid(tcfg, rgrid)


def tfmt(v, _p):
    if v >= 1: return f"{v:g} ms"
    if v >= 1e-3: return f"{v * 1e3:g} µs"
    return f"{v * 1e6:g} ns"


lines = [f"baseline WWFA B=2: N={NCT[BASE,0]:.0f}, C={NCT[BASE,1]:.0f}, T_parallel={NCT[BASE,2]:.2f} ms"]
# In the style of Figure 5 (winner_map_tcalc_sensitivity.py with BVN_SIDE=1): the text width, two maps
# side by side, (a) and (b) below them, the dashed line at T_unit = 10 T_config.
THESIS = os.environ.get("BVN_THESIS") == "1"   # the thesis: contour labels inside the frame, own file
NAME = "dct_gain_thesis" if THESIS else "dct_gain_over_bhavan"
plt.rcParams.update(PAPER_RC)
L_IN, R_IN, GAPX_IN, CB_IN, CBGAP_IN, MAP_H, TOP_IN, BOT_IN = 0.50, 0.50, 0.38, 0.08, 0.10, 1.25, 0.06, 0.55
MAP_W = (FULL_W - L_IN - R_IN - GAPX_IN - CBGAP_IN - CB_IN) / 2
H_IN = TOP_IN + MAP_H + BOT_IN
fig = plt.figure(figsize=(FULL_W, H_IN))
axes = [fig.add_axes([(L_IN + j * (MAP_W + GAPX_IN)) / FULL_W, BOT_IN / H_IN, MAP_W / FULL_W, MAP_H / H_IN])
        for j in range(2)]
cax = fig.add_axes([(L_IN + 2 * MAP_W + GAPX_IN + CBGAP_IN) / FULL_W, BOT_IN / H_IN, CB_IN / FULL_W, MAP_H / H_IN])
for j, (ax, (s, title)) in enumerate(zip(axes, [(1.0, r"measured $T_{\mathrm{parallel}}$"),
                                                (1 / 256, r"$T_{\mathrm{parallel}}/256$")])):
    allD = np.stack([s * NCT[i, 2] + TC * (NCT[i, 0] + NCT[i, 1] * R) for i in range(len(labels))])
    best = allD.min(axis=0)
    win = allD.argmin(axis=0)
    ratio = allD[BASE] / best
    pc = ax.pcolormesh(TC, R, ratio, cmap="viridis", vmin=1, vmax=1.4, shading="auto", rasterized=True)
    cs = ax.contour(TC, R, ratio, levels=[1.05, 1.1, 1.2, 1.3], colors="w", linewidths=0.6)
    if THESIS:   # labels at chosen heights, inside the frame (the automatic ones were cut by it)
        spots = []
        for lev, y in zip((1.05, 1.1, 1.2, 1.3), ((30, 110, 50, 200) if j == 0 else (None, None, 14, 60))):
            if y is None:
                continue
            row = np.abs(np.log(rgrid / y)).argmin()
            col = np.argmax(ratio[row] >= lev)
            if 0 < col:
                spots.append((tcfg[col], rgrid[row], lev))
        for x_, y_, lev in spots:
            ax.text(x_, y_, f"{lev:g}", fontsize=6.5, color="w", ha="center", va="center",
                    bbox=dict(boxstyle="square,pad=0.08", fc="#31688e", ec="none"))
    else:
        ax.clabel(cs, fmt=lambda v: f"{v:g}", fontsize=6)
    ax.axhline(10, color="k", ls="--", lw=1.0)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(tex_time))
    ax.tick_params(pad=1.5)
    if j:
        ax.tick_params(labelleft=False)
    ax.set_xlabel(r"$T_{\mathrm{config}}$", labelpad=1)
    ax.annotate(f"({'ab'[j]}) " + title, (0.5, 0), xycoords="axes fraction",
                xytext=(0, -23), textcoords="offset points", ha="center", va="top")
    on10 = np.abs(np.log(rgrid / 10)).argmin()
    lines += [f"\n{title}",
              f"  ratio DCT(WWFA B2) / best: min {ratio.min():.3f}, median {np.median(ratio):.3f}, max {ratio.max():.2f}",
              f"  share of the map where WWFA B2 is within 5% of the best: {(ratio <= 1.05).mean() * 100:.1f}%,"
              f" where the best is at least 2x better: {(ratio >= 2).mean() * 100:.1f}%",
              f"  on the line T_unit = 10 T_config: from {ratio[on10].min():.2f}x to {ratio[on10].max():.2f}x"]
    for w in sorted(set(win.ravel().tolist())):
        m = win == w
        lines.append(f"  where {labels[w]:18s} wins ({m.mean() * 100:5.1f}% of the map): "
                     f"gain {ratio[m].min():.2f}x to {ratio[m].max():.2f}x, median {np.median(ratio[m]):.2f}x")
axes[0].set_ylabel(r"ratio $r = T_{\mathrm{unit}}/T_{\mathrm{config}}$", labelpad=1)
fig.colorbar(pc, cax=cax).set_label("gain", labelpad=2)
fig.savefig(PLOTS / f"{NAME}.pdf", dpi=600)
fig.savefig(PLOTS / f"{NAME}.png", dpi=140)
open(OUT / "summary.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
