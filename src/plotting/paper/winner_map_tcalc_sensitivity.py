"""Winner maps sensitivity sweep:
  - y axis: ratio r = T_unit/T_config starting at 5 (up to 1000)
  - x axis: T_config over realistic optical-switch values (1 us .. 1 ms)
  - three panels: T_compute full, /8 and /64, enough to show the trend; the
    finer sweep (/4 .. /128 and 0) is still printed to stdout for the text
Configs: all 4 engines x {BvN, B16..B2, Euler d1..d4}; Euler T_compute split-inclusive.
"""
from src.utils.paths import PLOTS, REPO  # repository-relative paths
import glob
import numpy as np
import pandas as pd
import os as _os, sys as _sys
# Chapter 6's tables and these figures must agree, so both read the
# three-sweep variance campaign rather than the older rerun_2026.
from src.utils.campaign_data import CAMPAIGN, radix_frame, euler_frame, EULER_WINDOW
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from src.plotting.winner_colors import color_of, label_regions
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
def _tfmt(v, _p):
    if v >= 1: return f"{v:g} ms"
    if v >= 1e-3: return f"{v*1e3:g} µs"
    return f"{v*1e6:g} ns"
TFMT = FuncFormatter(_tfmt)

plt.rcParams.update({"font.family": "serif", "font.size": 11})
ROOT = str(REPO)
OUT = str(PLOTS)
ENG = [("Hungarian", "max", "maximum"), ("WFA", "wfa", "wfa"),
       ("GW Dynamic", "heavy", "heavy"), ("GW Static", "heavy_static", "heavy_static")]
if CAMPAIGN != "variance_2026":   # the November rerun: WWFA is the weak engine, in place of WFA
    ENG = [("WWFA", "wwfa", "wwfa") if e[1] == "wfa" else e for e in ENG]

def rerun(e): return sorted(glob.glob(f"{ROOT}/run/rerun_2026/{e}/*/results_stats.csv"))[-1]
def euler(p): return sorted(glob.glob(f"{ROOT}/euler_exp/eng_{p}_dense_d4/*/results_stats.csv"))[-1]

configs = {}
for name, re_, pre in ENG:
    dr = radix_frame(re_, rows=EULER_WINDOW)
    for b in [16, 8, 4, 2]:
        configs[f"{name} B{b}"] = (dr[f"{pre}_{b}_perms"].mean(), dr[f"{pre}_{b}_cycle"].mean(), dr[f"{pre}_{b}_time"].mean()*1000)
    de = euler_frame(pre)
    # BvN from the SAME run as Euler (same matrices) so BvN-vs-Euler is artifact-free
    configs[f"{name} unsplit"] = (de["bvn_perms"].mean(), de["bvn_cycle"].mean(), de["bvn_runtime"].mean()*1000)
    for d in [1, 2, 3, 4]:
        tc = (de[f"euler_heuristic_ruined_depth{d}_time"].mean() + de[f"euler_heuristic_ruined_depth{d}_split"].mean())*1000
        configs[f"{name} Euler d{d}"] = (de[f"euler_heuristic_ruined_depth{d}_perms"].mean(), de[f"euler_heuristic_ruined_depth{d}_cycle"].mean(), tc)
# BVN_HW=1 (Ofek 2026-12-25, thesis Section 5.9): the times, N and C of the simulated circuits
# (hls/rtl/hw_table.csv, at an assumed 1 GHz), in two panels, 1 GHz and 100 MHz; writes hw_winner_map
HW = _os.environ.get("BVN_HW") == "1"
if HW:
    _h = pd.read_csv(REPO / "hls" / "rtl" / "hw_table.csv")
    configs = {f"{e} " + s.replace("Radix B=", "B").replace("Euler depth ", "Euler d"): (n, c, us / 1e3)
               for e, s, n, c, us in zip(_h.engine, _h.setup, _h.N_hw, _h.C_hw, _h.hw_us)}
labels = list(configs)
NCT = np.array([configs[l] for l in labels])

# Options for the shortened SAND copy (Ofek 2026-12-01: "can you also do that for figure 5, also
# make sure to keep the new style of figure 4"), none of which changes the default output:
#   BVN_TCFG_LO_EXP=-6   T_config from 1 ns (10^-6 ms) instead of 1 us, same grid density per decade
#   BVN_ENGINE_STYLE=1   the style of the shortened copy's Figure 4: colour = engine, white stripes =
#                        Radix, dots = unsplit, plain = Euler; regions labelled d=depth or B=base
#   BVN_OUT_SUFFIX=...   added to the output file names
LO = int(_os.environ.get("BVN_TCFG_LO_EXP", "-3"))
ENGINE_STYLE = _os.environ.get("BVN_ENGINE_STYLE") == "1"
SUF = _os.environ.get("BVN_OUT_SUFFIX", "")
tcfg = np.logspace(LO, 0, round(220 * -LO / 3))  # 1 us .. 1 ms by default
rgrid = np.logspace(np.log10(5), 3, 220)       # ratio 5 .. 1000
TC, R = np.meshgrid(tcfg, rgrid)

# Fine sweep of the computation-time budget; only the PANELS are drawn, the rest
# are printed so the shares quoted in the text can be checked.
# the two reduced budgets drawn next to the measured one; BVN_PANELS=64,256 for the shortened SAND
# copy (Ofek 2026-12-01: "can you change the division to tparallel/64 and /256")
PANELS = (1.0,) + tuple(1 / int(d) for d in _os.environ.get("BVN_PANELS", "8,64").split(","))
SCALES = [
    (1.0,     r"$T_{\mathrm{parallel}}$ (full)"),
    (0.25,    r"$T_{\mathrm{parallel}}/4$"),
    (0.125,   r"$T_{\mathrm{parallel}}/8$"),
    (1/16.,   r"$T_{\mathrm{parallel}}/16$"),
    (1/32.,   r"$T_{\mathrm{parallel}}/32$"),
    (1/64.,   r"$T_{\mathrm{parallel}}/64$"),
    (1/128.,  r"$T_{\mathrm{parallel}}/128$"),
    (1/256.,  r"$T_{\mathrm{parallel}}/256$"),
    (0.0,     r"$T_{\mathrm{parallel}}=0$ (prescheduled)"),
]
if HW:   # the factor on every time: a clock ten times slower takes ten times longer
    PANELS = (1.0, 10.0)
    SCALES = [(1.0, "1 GHz"), (10.0, "100 MHz")]
bvn_i = labels.index("Hungarian unsplit")
wins = []
for s, _ in SCALES:
    allD = np.stack([NCT[i, 2]*s + TC*(NCT[i, 0] + NCT[i, 1]*R) for i in range(len(labels))])
    wins.append(allD.argmin(axis=0))

winners_all = sorted(set(np.concatenate([w.ravel() for w in wins]).tolist()))
remap = {w: i for i, w in enumerate(winners_all)}
cmap = ListedColormap([color_of(labels[w]) for w in winners_all])
norm = BoundaryNorm(np.arange(-0.5, len(winners_all)+0.5), cmap.N)

for w, (s, ttl) in zip(wins, SCALES):
    share = {labels[x]: (w == x).mean()*100 for x in sorted(set(w.ravel().tolist()))}
    print(ttl, {k: f"{v:.0f}%" for k, v in share.items()})

# BVN_HALF=1 (Ofek 2026-12-03: "take the second and third figures of this figure put them in one
# column, take figure 7 put it in another column"): only the reduced budgets, half the text width,
# the legend on two rows, so the figure stands next to the multigraph figure
HALF = _os.environ.get("BVN_HALF") == "1"
if HALF:
    PANELS = tuple(p for p in PANELS if p != 1.0)
keep = [i for i, (s, _) in enumerate(SCALES) if s in PANELS]
wins = [wins[i] for i in keep]
SCALES = [SCALES[i] for i in keep]
winners_all = sorted(set(np.concatenate([w.ravel() for w in wins]).tolist()))
remap = {w: i for i, w in enumerate(winners_all)}
cmap = ListedColormap([color_of(labels[w]) for w in winners_all])
norm = BoundaryNorm(np.arange(-0.5, len(winners_all)+0.5), cmap.N)

# stacked, one column wide, so the figure fits the column under its subsection heading
# Drawn on a finer grid than the 220 x 220 one the shares are computed on, as one raster image
# without antialiasing between cells: at 220 cells the boundaries showed as steps and the cell
# seams as faint white lines when zoomed in (Ofek, Chen K15).
FINE = 1200
TCf, Rf = np.meshgrid(np.logspace(LO, 0, FINE), np.logspace(np.log10(5), 3, FINE))
# In the style of Figures 3-7 and 8 (2026-11-28, Ofek: every figure in the same format): LaTeX
# text in the paper's font at 9 pt, printed at its own size (3.33 in wide, fixed margins, no bbox
# cropping), setups named as the paper names them, titles all in the same weight.
from src.plotting.winner_colors import PAPER_RC, paper_name, tex_time, COLORS
plt.rcParams.update(PAPER_RC)
SCALES = [(s, r"measured $T_{\mathrm{parallel}}$" if s == 1.0
           else rf"$T_{{\mathrm{{parallel}}}}/{round(1 / s)}$") for s, _ in SCALES]
from src.plotting.venue import FULL_W, SAND
if HW:
    SCALES = [(1.0, r"clock of $1$\,GHz"), (10.0, r"clock of $100$\,MHz")]
# SAND (LIPIcs): the whole text width, each map a little taller (Ofek 2026-11-29)
W_IN, L_IN, R_IN, MAP_H, GAP_IN, TOP_IN, BOT_IN = (FULL_W, 0.62, 0.16, 1.4 if SAND else 1.2,
                                                   0.33, 0.28, 0.42)
LEG_IN = 0.3 if ENGINE_STYLE else 0.0   # the engine-style legend, one row below the maps
NPAN = len(SCALES)
if HALF:
    W_IN, L_IN, R_IN, MAP_H = 0.49 * FULL_W, 0.50, 0.10, 1.25
    LEG_IN = 0.42 if ENGINE_STYLE else 0.0
# BVN_SIDE=1 (Ofek 2026-12-04: "take the figure which has the tparallel divided by 256 side by side
# to the figure in the dct analysis"): the panels in one row across the text width, sharing the
# y axis and the legend; with BVN_PANELS=256 the measured map next to the map at T_parallel/256
SIDE = _os.environ.get("BVN_SIDE") == "1"
GAPX_IN = 0.38
YLABEL = r"ratio $r = T_{\mathrm{unit}}/T_{\mathrm{config}}$"
if SIDE:   # narrower margins than the stacked maps, so each map is as wide as the text allows
    # each map is as tall as its y-axis label is long, and the titles (a), (b) go below the maps,
    # as in the other figures (Chen 2026-12-04, R2: "the height should be the same as the length
    # of the T axes. Also (a) and (b) should be below the subfigures")
    _f = plt.figure()
    _t = _f.text(0, 0, YLABEL, rotation=90)
    YLABEL_IN = _t.get_window_extent(_f.canvas.get_renderer()).height / _f.dpi
    plt.close(_f)
    MAP_H = float(_os.environ.get("BVN_MAP_H", YLABEL_IN))
    L_IN, R_IN, BOT_IN, TOP_IN = 0.50, 0.12, BOT_IN - 0.06 + 0.17, 0.06
BOT_IN += LEG_IN
H_IN = (TOP_IN + MAP_H + BOT_IN) if SIDE else TOP_IN + NPAN * MAP_H + (NPAN - 1) * GAP_IN + BOT_IN
ENGCOL = {"Hungarian": "#0072B2", "GW Dynamic": "#D55E00", "GW Static": "#009E73",
          "WWFA": "#CC79A7"}


# BVN_THESIS=1 (the thesis, 2026-12-26): every region also carries its engine's letter, given in the
# legend, so that the map reads in greyscale; use BVN_OUT_SUFFIX for a file of its own
THESIS = _os.environ.get("BVN_THESIS") == "1"
TAG = {"Hungarian": "H", "GW Dynamic": "D", "GW Static": "S", "WWFA": "W"}


def split_name(lab):
    for e in ENGCOL:
        if lab.startswith(e):
            return e, lab[len(e):].strip()
    return lab, ""


def draw_engine_style(ax, wf, w):
    """The shortened copy's Figure 4 style on one map: wf is the fine grid (drawing), w the share
    grid (labels)."""
    engs = sorted({split_name(labels[x])[0] for x in winners_all}, key=list(ENGCOL).index)
    ecode = np.vectorize(lambda x: engs.index(split_name(labels[x])[0]))(wf)
    ax.pcolormesh(TCf, Rf, ecode, cmap=ListedColormap([ENGCOL[e] for e in engs]),
                  norm=BoundaryNorm(np.arange(-0.5, len(engs) + 0.5), len(engs)),
                  shading="auto", rasterized=True, antialiased=False, linewidth=0)
    kind = np.vectorize(lambda x: 0 if "Euler" in labels[x] else (2 if "unsplit" in labels[x] else 1))(wf)
    with plt.rc_context({"hatch.linewidth": 0.8, "hatch.color": "white"}):
        ax.contourf(TCf, Rf, (kind == 1).astype(float), levels=[0.5, 1.5], colors="none", hatches=["///"])
        ax.contourf(TCf, Rf, (kind == 2).astype(float), levels=[0.5, 1.5], colors="none", hatches=[".."])
    for x in sorted(set(wf.ravel().tolist())):
        ax.contour(TCf, Rf, (wf == x).astype(float), levels=[0.5], colors="k", linewidths=0.6)
    lx, ly = np.log10(TC), np.log10(R)
    for x in sorted(set(w.ravel().tolist())):
        m = w == x
        if m.mean() < 0.015:
            continue
        fx = (lx[m] - lx.min()) / (lx.max() - lx.min())
        fy = (ly[m] - ly.min()) / (ly.max() - ly.min())
        k = np.argmin((fx - fx.mean()) ** 2 + (fy - fy.mean()) ** 2)
        rest = split_name(labels[x])[1]
        lab = ("$d{=}" + rest[len("Euler d"):] + "$") if rest.startswith("Euler d") else (
            "unsplit" if rest == "unsplit" else "$B{=}" + rest[1:] + "$")
        if THESIS:   # the engine's letter as well, so the map can be read without its colours
            lab = TAG[split_name(labels[x])[0]] + r"\," + lab
        small = m.mean() < 0.03
        # at the usual height when the region reaches it there, else at the region's centre
        reaches = np.any((np.abs(fx - fx[k]) < 0.02) & (np.abs(fy - 0.62) < 0.02))
        narrow = SIDE and (fx.max() - fx.min()) < (0.09 if not THESIS or rest.startswith("B") else 0.2 if rest == "unsplit" else 0.125)   # half-width maps: on its side, centred
        if narrow:
            ax.text((fx.min() + fx.max()) / 2, 0.62, lab, transform=ax.transAxes, ha="center",
                    va="center", fontsize=6, rotation=90,
                    bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.9))
            continue
        if SIDE and small:
            # small regions of the side-by-side maps (the thin Radix strips at the lower left): a
            # smaller label along the strip, at the region's centre (Ofek 2026-12-10: "B 2 is kind of
            # ruined can we make it small and diagonal")
            pts = np.c_[fx * MAP_W, fy * MAP_H]
            v = np.linalg.svd(pts - pts.mean(0), full_matrices=False)[2][0]
            ang = np.degrees(np.arctan2(v[1], v[0]))
            ang = ang - 180 if ang > 90 else ang + 180 if ang <= -90 else ang
            ax.text(fx[k], fy[k], lab, transform=ax.transAxes, ha="center", va="center",
                    fontsize=5.5 if THESIS else 4.5, rotation=ang, rotation_mode="anchor",
                    bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.9))
            continue
        if HW and rest.startswith("B"):   # the Radix regions are triangles: the label at their centre
            reaches = False
        ax.text(fx.min() + 0.006 if small else max(fx[k], 0.09) if THESIS else fx[k], fy[k] if (small or not reaches) else 0.62, lab,
                transform=ax.transAxes, ha="left" if small else "center", va="center",
                fontsize=5.5 if HALF else 6 if SIDE else 7,
                bbox=dict(fc="white", ec="none", pad=0.5 if HALF else 1.0, alpha=0.9))
    return engs
fig = plt.figure(figsize=(W_IN, H_IN))
axes = []
MAP_W = (W_IN - L_IN - R_IN - (NPAN - 1) * GAPX_IN) / NPAN if SIDE else W_IN - L_IN - R_IN
for j in range(NPAN):
    b = BOT_IN if SIDE else BOT_IN + (NPAN - 1 - j) * (MAP_H + GAP_IN)
    l = L_IN + j * (MAP_W + GAPX_IN) if SIDE else L_IN
    axes.append(fig.add_axes([l / W_IN, b / H_IN, MAP_W / W_IN, MAP_H / H_IN],
                             sharex=axes[0] if axes else None, sharey=axes[0] if axes else None))
for ax, w, (s, ttl) in zip(axes, wins, SCALES):
    wf = np.stack([NCT[i, 2]*s + TCf*(NCT[i, 0] + NCT[i, 1]*Rf)
                   for i in range(len(labels))]).argmin(axis=0)
    assert set(wf.ravel().tolist()) <= set(winners_all), "the fine grid finds another winner"
    print("fine grid (drawing only)", ttl, {labels[x]: f"{(wf == x).mean()*100:.1f}%"
                                            for x in sorted(set(wf.ravel().tolist()))})
    if ENGINE_STYLE:
        engs_used = draw_engine_style(ax, wf, w)
    else:
        ax.pcolormesh(TCf, Rf, np.vectorize(remap.get)(wf), cmap=cmap, norm=norm, shading="auto",
                      rasterized=True, antialiased=False, linewidth=0)
        label_regions(ax, np.vectorize(remap.get)(w), TC, R,
                      {remap[x]: labels[x] for x in winners_all}, fontsize=6.5, min_share=0.015,
                      short=paper_name)
    ax.axhline(10, color="k", ls="--", lw=1.0)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(tex_time))
    ax.tick_params(pad=1.5)
    if SIDE:
        if ax is not axes[0]:
            ax.tick_params(labelleft=False)
        ax.set_xlabel(r"$T_{\mathrm{config}}$", labelpad=1)
    elif ax is not axes[-1]:
        ax.tick_params(labelbottom=False)
    bvn_pct = (w == bvn_i).mean() * 100
    # BVN_PLAIN_TITLE=1: the budget alone, no share of the map (Ofek 2026-12-02, shortened SAND copy)
    if SIDE:   # below the map, under the T_config label
        ax.annotate(f"({'ab'[axes.index(ax)]}) " + ttl, (0.5, 0), xycoords="axes fraction",
                    xytext=(0, -23), textcoords="offset points", ha="center", va="top")
    elif _os.environ.get("BVN_PLAIN_TITLE") == "1":
        ax.set_title(ttl, pad=3)
    else:
        ax.set_title(f"{ttl}: unsplit Hungarian wins {bvn_pct:.0f}\\%", pad=3)
axes[-1].set_xlabel(r"$T_{\mathrm{config}}$", labelpad=1)
fig.text(0.08 / W_IN, (BOT_IN + (MAP_H if SIDE else NPAN * MAP_H + (NPAN - 1) * GAP_IN) / 2) / H_IN,
         YLABEL, rotation=90, ha="left", va="center")
# no legend: every region carries its setup's name, and the caption says what the dashed line is
# [point 27] title moved to caption: fig.suptitle("Winner map vs the computation-time budget ($T_{config}$: 1$\\mu$s--1ms, $r\\geq5$) --- "
# [point 27] title moved to caption: "the plain Hungarian BvN region emerges gradually as $T_{compute}$ shrinks\n"
# [point 27] title moved to caption: "Dense, n=256, k=256, $W_{max}$=64; BvN cycle-consistent with Euler (same run, $C=S$)",
# [point 27] title moved to caption: fontsize=13, y=1.005)
if ENGINE_STYLE:   # the legend of the shortened copy's Figure 4, one row below the maps
    engs = sorted({split_name(labels[x])[0] for x in winners_all}, key=list(ENGCOL).index)
    with plt.rc_context({"hatch.linewidth": 0.8, "hatch.color": "white"}):
        h = [Patch(color=ENGCOL[e], label=f"{e} ({TAG[e]})" if THESIS else e) for e in engs]
        h += [Patch(facecolor="#888888", label="Euler" if THESIS else "Euler splitting"),
              Patch(facecolor="#888888", hatch="///", edgecolor="white", label="Radix"),
              Patch(facecolor="#888888", hatch="..", edgecolor="white", label="unsplit")]
        fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.0),
                   ncol=3 if HALF else len(h),
                   frameon=False, handlelength=1.2, columnspacing=0.6 if THESIS else 0.8, handletextpad=0.3,
                   fontsize=7.2 if THESIS else 8)
NAME = "hw_winner_map" if HW else "winner_map_tcalc_sensitivity"
fig.savefig(f"{OUT}/{NAME}{SUF}.pdf", dpi=600)
fig.savefig(f"{OUT}/{NAME}{SUF}.png", dpi=140)
print(f"saved {NAME}{SUF}")
