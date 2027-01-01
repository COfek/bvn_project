"""Wide two-column trade-off figures for the paper.

Both are single-column (not figure*) so LaTeX can place them inside the subsection.
Each has two side-by-side panels giving computation time against BOTH other metrics,
scaled to fit within a single column horizontally.

  scaled_tradeoff_{a,b,c}.pdf  Radix across engines, the data of Table 2, unscaled (Figure 3;
                               the file name is historical: the scale was removed on 2026-11-24)
  euler_tradeoff_paper.pdf  Euler depths             -- for "Euler splitting across engines"
"""
from __future__ import annotations
from src.utils.paths import PLOTS, REPO  # repository-relative paths
import os, glob
import numpy as np
import pandas as pd
import sys as _sys, os as _os
from src.utils.radix_extraction import correct_summary, correct_scale_results  # noqa: E402
import os as _os, sys as _sys
# same campaign as Chapter 6's tables and Chapter 7's figures
from src.utils.campaign_data import CAMPAIGN, radix_frame, euler_frame
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif"})
ROOT = str(REPO)
PLOTS = str(PLOTS)
# panel height in inches, and a suffix for every file name: the shortened SAND copy draws
# Figures 2 and 3 a quarter shorter with BVN_PANEL_H=1.55 BVN_OUT_SUFFIX=_short (Ofek 2026-12-01),
# leaving the files of the full-length papers as they are
PANEL_H = float(os.environ.get("BVN_PANEL_H", "2.05"))
SUF = os.environ.get("BVN_OUT_SUFFIX", "")
ENG =[("Hungarian", "#0072B2", "o"), ("GW Dynamic", "#D55E00", "s"),
       ("GW Static", "#009E73", "^"), ("WFA", "#CC79A7", "D")]
# the workloads of a rerun live under BVN_RUN_ROOT (default run/), as their campaign scripts write them
RUN = os.environ.get("BVN_RUN_ROOT", "run/rerun_2026_11e")
if CAMPAIGN != "variance_2026":   # the November rerun: WWFA is the weak engine, in place of WFA
    ENG = [("WWFA", c, m) if n == "WFA" else (n, c, m) for n, c, m in ENG]
BASES = [16, 8, 4, 2]
DEPTHS = [1, 2, 3, 4]
# BVN_CAMPAIGN=custom (BvN Lab, one run): leave out what the run lacks, printing "not in this run: ...",
# and let the axes fit the data (the fixed ticks and limits below are the paper's matrices, S ~ 8200)
CUSTOM = CAMPAIGN == "custom"


def _style(ax, xlab, ylab, logx=False, logy=True):
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlab, fontsize=5.5, labelpad=1)
    ax.set_ylabel(ylab, fontsize=5.5, labelpad=1)
    ax.tick_params(labelsize=5, pad=1)
    ax.grid(True, which="both", ls=":", lw=.35, alpha=.6)


# ============================== RADIX ==============================
# Figure 3 draws Table 2: the main Radix campaign (all matrices, mean over the three sweeps),
# unscaled, every engine from its BvN baseline down to B=2 (Ofek, 2026-11-24: the scale is
# removed from the paper). Same frames as make_paper_tables.py table_radix().
RADIX_KEYS = {"Hungarian": ("max", "maximum"), "WWFA": ("wwfa", "wwfa"), "WFA": ("wfa", "wfa"),
              "GW Dynamic": ("heavy", "heavy"), "GW Static": ("heavy_static", "heavy_static")}

# Three separate panels, scaled_tradeoff_{a,b,c}.pdf, each one column wide, so the paper sets the
# panel labels (a)-(c) as LaTeX subcaptions below each panel. All text is the paper's body font
# (Linux Libertine, 9 pt) at the size it is printed: the PDF is as wide as the column (3.33 in),
# so \includegraphics[width=\columnwidth] does not rescale it.
from src.plotting.venue import PANEL_W, FONT_PREAMBLE, SIDE_BY_SIDE, PANEL_FS, LEG_NCOL, thin_ticks
from src.plotting.venue import LEG_H as _LEG_H
from matplotlib import patheffects
import matplotlib.text
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter, NullFormatter
FS = PANEL_FS
# Text is set by LaTeX with the fonts acmart uses (Linux Libertine, newtxmath), so it is the
# paper's own font. (Matplotlib draws the Libertine OpenType outlines wrongly.)
rc = {"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
      "legend.fontsize": FS, "text.usetex": True, "font.family": "serif",
      "text.latex.preamble": FONT_PREAMBLE}
LABELS = ["unsplit"] + [str(B) for B in BASES]
N_TICKS = thin_ticks([500, 700, 1000, 1500, 3000, 5000])   # Chen K3: more numbers on the axes
T_TICKS = [10, 20, 50, 100, 200, 500, 1000]    # ms (10: the fast engines of 2026-12 go below 20 ms)
# where a base label sits, in points from its marker, when the default (3, 3) would hit a point,
# a line or another label: (panel 0-2, engine, base) -> offset
# a third element "r" sets the label right-aligned and centred on its marker, to its left
LABEL_OFFSET = {(0, "Hungarian", "unsplit"): (-4, 0, "r"), (0, "GW Static", "unsplit"): (-4, 0, "r"),
                (0, "GW Dynamic", "unsplit"): (-4, 0, "r"),
                (0, "WWFA", "unsplit"): (-4, 0, "r"), (0, "Hungarian", "8"): (3, -11),
                (0, "Hungarian", "4"): (4, -11),
                (1, "WWFA", "unsplit"): (-4, 3, "r"), (1, "GW Static", "unsplit"): (0, -5, "c"),
                (1, "Hungarian", "8"): (-11, -2), (1, "Hungarian", "4"): (-11, -2),
                (1, "Hungarian", "2"): (-10, -2),
                # GW Static and WWFA nearly coincide from B = 16 down: GW Static's labels go
                # below or left, WWFA's keep the default, so both are read (Ofek 2026-11-26)
                (0, "Hungarian", "16"): (3, -10), (0, "GW Static", "16"): (0, -6, "c"),
                (0, "GW Static", "8"): (-4, -6, "r"), (0, "GW Static", "4"): (-4, -6, "r"),
                (0, "GW Static", "2"): (-4, -4, "r"),
                (1, "GW Static", "16"): (4, -9), (1, "GW Static", "8"): (4, -9),
                (1, "GW Static", "4"): (4, -9), (1, "GW Static", "2"): (5, -3),
                (2, "Hungarian", "unsplit"): (-6, 6), (2, "Hungarian", "2"): (6, -4),
                (2, "GW Dynamic", "8"): (5, -12), (2, "GW Dynamic", "16"): (3, -11)}
# panel (d), N against the cycle: the engines meet at B = 2, 4 and 8, so their labels are spread
# around the shared points (Ofek 2026-12-01)
LABEL_OFFSET.update({
    (3, "GW Static", "unsplit"): (-4, 0, "r"), (3, "WWFA", "unsplit"): (4, 2),
    (3, "GW Static", "16"): (3, -9), (3, "WWFA", "16"): (3, 4),
    (3, "GW Static", "8"): (-4, 2, "r"), (3, "WWFA", "8"): (3, 4), (3, "GW Dynamic", "8"): (2, -10),
    (3, "GW Static", "4"): (-4, 3, "r"), (3, "WWFA", "4"): (3, 4), (3, "GW Dynamic", "4"): (2, -10),
    (3, "Hungarian", "4"): (2, -10),
    (3, "WWFA", "2"): (3, 4), (3, "GW Static", "2"): (-4, 4, "r"), (3, "GW Dynamic", "2"): (-4, -5, "r"),
    (3, "Hungarian", "2"): (2, -10)})
if PANEL_H < 2.0:   # the shorter panels of the shortened SAND copy: the four "unsplit" labels of
    # (a) no longer fit one under another at the left, so WWFA's goes to the right of its point
    LABEL_OFFSET.update({(0, "WWFA", "unsplit"): (5, 2), (0, "GW Dynamic", "unsplit"): (-4, 2, "r"),
                         (0, "GW Static", "unsplit"): (-4, -3, "r")})
    if CAMPAIGN == "2026_12":   # the fast engines: GW Static's unsplit point (341 ms) sits just under
        # Hungarian's (640 ms), so their two labels move apart
        LABEL_OFFSET.update({(0, "Hungarian", "unsplit"): (-4, 4, "r"), (0, "GW Static", "unsplit"): (-4, 0, "r"),
                             (0, "GW Dynamic", "unsplit"): (-4, -1, "r")})
# BVN_THESIS=1 (the thesis, 2026-12-26): labels that hid a point or were dropped are moved, and the
# SAND settings of the environment stay as they are; the papers' files are not touched (own suffix)
THESIS = os.environ.get("BVN_THESIS") == "1"
if THESIS:
    LABEL_OFFSET.update({(0, "WWFA", "unsplit"): (4, -9), (0, "Hungarian", "16"): (4, 3),
                         (3, "GW Dynamic", "unsplit"): (-4, 0, "r"), (3, "Hungarian", "unsplit"): (-4, 2, "r"),
                         (3, "GW Dynamic", "16"): (3, -10), (3, "Hungarian", "16"): (3, -10),
                         (3, "GW Static", "16"): (-4, -2, "r"), (3, "WWFA", "16"): (4, 3),
                         (3, "Hungarian", "8"): (2, -10), (3, "GW Dynamic", "8"): (-4, -5, "r"),
                         (3, "GW Dynamic", "4"): (-4, -4, "r")})
plt.rcParams.update(rc)
figs = [plt.subplots(figsize=(PANEL_W, PANEL_H)) for _ in range(4)]
axes = [ax for _, ax in figs]
BASE_LABELS = [[], [], [], []]   # (x, y, base, colour, offset) per panel, placed after the axes
S_ALL = []
RADIX_DRAWN = []
for name, col, mk in ENG:
    key, pre = RADIX_KEYS[name]
    try:
        d = radix_frame(key)
    except FileNotFoundError:
        if not CUSTOM:
            raise
        print(f"not in this run: {name} (Radix and unsplit)")
        continue
    bases = [B for B in BASES if f"{pre}_{B}_cycle" in d.columns]
    unsplit = not d["bvn_cycle"].isna().all()
    if CUSTOM and len(bases) < len(BASES):
        print(f"not in this run: {name} Radix " + ", ".join(str(B) for B in BASES if B not in bases))
    if CUSTOM and not unsplit:
        print(f"not in this run: {name} unsplit")
    labels = (["unsplit"] if unsplit else []) + [str(B) for B in bases]
    if not labels:
        continue
    RADIX_DRAWN.append(name)
    head = [0] if unsplit else []
    Cs = [d["bvn_cycle"].mean() for _ in head] + [d[f"{pre}_{B}_cycle"].mean() for B in bases]
    Ns = [d["bvn_perms"].mean() for _ in head] + [d[f"{pre}_{B}_perms"].mean() for B in bases]
    Ts = [d["bvn_runtime"].mean() * 1000 for _ in head] + [d[f"{pre}_{B}_time"].mean() * 1000 for B in bases]
    # standard deviation across the matrices: dashed lines at T +- sd, the band between them
    # shaded at 15% (Chen K10, Ofek 2026-11-26)
    Tsd = [d["bvn_runtime"].std() * 1000 for _ in head] + [d[f"{pre}_{B}_time"].std() * 1000 for B in bases]
    if name != "WWFA" and unsplit:           # the strong engines' baseline cycle is S
        S_ALL.append(Cs[0])
    print(name, [f"{x:.1f}" for x in Ts], [f"{x:.0f}" for x in Cs], [f"{x:.0f}" for x in Ns])
    # (a) time against cycle, (b) time against N, (c) cycle against N, (d) N against cycle: Radix's
    # price is the cycle, so the SAND figure puts C on the x axis of both its panels, (a) and (d)
    # (Chen, relayed by Ofek 2026-12-01)
    for k, (ax, xs, ys) in enumerate(((axes[0], Cs, Ts), (axes[1], Ns, Ts), (axes[2], Ns, Cs),
                                      (axes[3], Cs, Ns))):
        if k < 2:
            up, lo = [y + s for y, s in zip(Ts, Tsd)], [y - s for y, s in zip(Ts, Tsd)]
            ax.fill(list(xs) + list(xs)[::-1], up + lo[::-1], color=col, alpha=.15, lw=0)
            for ys_ in (up, lo):
                ax.plot(xs, ys_, "--", color=col, lw=.7, alpha=.8, dashes=(3, 2))
        ax.plot(xs, ys, "-", color=col, lw=1.3, alpha=.95)
        ax.plot(xs, ys, mk, color=col, ms=5, markeredgecolor="white",
                markeredgewidth=.5, label=name)
        for x, y, t in zip(xs, ys, labels):   # the base of each point, labelled below
            BASE_LABELS[k].append((x, y, t, col, LABEL_OFFSET.get((k, name, t), (3, 3))))
# C = S line: the strong engines' baseline cycle, S of the campaign's matrices
S0 = float(np.mean(S_ALL)) if S_ALL else None
if CUSTOM:   # free axes: room at the edges for the labels beside the outer points
    for ax in axes:
        ax.margins(x=0.18, y=0.12)


def _style9(ax, xlab, ylab, logx=False, logy=True):
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlab, labelpad=1)
    ax.set_ylabel(ylab, labelpad=1)
    ax.tick_params(pad=1.5)
    ax.grid(True, which="both", ls=":", lw=.35, alpha=.6)


NC = "number of configurations $N$"
_style9(axes[0], "cycle length $C$", r"$T_{\mathrm{parallel}}$ [ms]")
_style9(axes[1], NC, r"$T_{\mathrm{parallel}}$ [ms]", logx=True)
_style9(axes[2], NC, "cycle length $C$", logx=True, logy=False)
for ax in ((axes[1], axes[2]) if not CUSTOM else ()):   # labelled ticks on the N axis
    lo, hi = ax.get_xlim()
    ax.xaxis.set_major_locator(FixedLocator([t for t in N_TICKS if lo <= t <= hi]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
# cycle-length ticks every 1000: a label at 11500 would stand past the right edge of (a)
if not CUSTOM:
    axes[0].xaxis.set_major_locator(FixedLocator([8000, 9000, 10000, 11000]))
    # room left of C = S for the unsplit labels, which sit to the left of their markers; the shorter
    # panels of the shortened SAND copy need more, or the labels run out of the frame (Ofek 2026-12-01)
    axes[0].set_xlim(left=7650 if PANEL_H >= 2.0 else 7200)
for ax in (axes[0], axes[1]):   # headroom, so the labels of the top points stay inside the frame
    ax.set_ylim(top=ax.get_ylim()[1] * 1.5)
for ax in ((axes[0], axes[1]) if not CUSTOM else ()):   # labelled time ticks in plain ms (Chen K3)
    lo, hi = ax.get_ylim()
    ax.yaxis.set_major_locator(FixedLocator([v for v in T_TICKS if lo <= v <= hi]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
# the dotted line C = S, labelled S
if S0 is not None:
    axes[0].axvline(S0, color="gray", ls=":", lw=1.0)
    axes[0].annotate("$S$", (S0, 0), xycoords=("data", "axes fraction"), xytext=(3, 3),
                     textcoords="offset points", color="gray")
    axes[2].axhline(S0, color="gray", ls=":", lw=1.0)
    axes[2].annotate("$S$", (0.62, S0), xycoords=("axes fraction", "data"), xytext=(0, 2),
                     textcoords="offset points", color="gray", ha="center")
# (d) N against the cycle: the same cycle axis as (a), N on a log axis with labelled ticks
_style9(axes[3], "cycle length $C$", NC)
if not CUSTOM:
    axes[3].xaxis.set_major_locator(FixedLocator([8000, 9000, 10000, 11000]))
_lo, _hi = axes[0].get_xlim()
axes[3].set_xlim(_lo, _hi + 0.05 * (_hi - _lo))   # room for the B = 2 labels at the right edge
axes[3].set_ylim(top=axes[3].get_ylim()[1] * 1.5)
if THESIS:
    axes[3].set_ylim(bottom=330)   # room for the labels below Hungarian's points
lo, hi = axes[3].get_ylim()
if not CUSTOM:
    axes[3].yaxis.set_major_locator(FixedLocator([v for v in N_TICKS + [10000] if lo <= v <= hi]))
    axes[3].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[3].yaxis.set_minor_locator(NullLocator())
if S0 is not None:
    axes[3].axvline(S0, color="gray", ls=":", lw=1.0)
    axes[3].annotate("$S$", (S0, 1), xycoords=("data", "axes fraction"), xytext=(3, -12),
                     textcoords="offset points", color="gray")
def place_labels(ax, labs):
    """Label each point (x, y, text, colour, offset) in its engine's colour. (Until 2026-11-26,
    the same text of several engines close together became one dark-grey label; Ofek: those
    could not be told apart, so every point now has its own.)"""
    for x, y, t, col, off in labs:
        # "r": left of the marker; "c": centred below it; "a": centred above it; "b": below it,
        # starting at it; "l": high above it, with a thin arrow in its colour pointing to it
        mode = off[2] if len(off) == 3 else ""
        ax.annotate(
            t, (x, y), xytext=off[:2], textcoords="offset points", fontsize=FS, color=col,
            ha={"r": "right", "c": "center", "a": "center", "c+": "center"}.get(mode, "left"),
            va={"r": "center", "c": "top", "a": "bottom", "c+": "bottom", "b": "top", "l": "bottom"}.get(mode, "baseline"),
            arrowprops=(dict(arrowstyle="-|>", mutation_scale=5, color=col, lw=0.6, shrinkA=0, shrinkB=3,
                             relpos=(0.1, 0)) if mode == "l" else None),
            path_effects=[patheffects.withStroke(linewidth=2, foreground="white")])


LINEAR = os.environ.get("BVN_LINEAR") == "1"
# BVN_LOG_Y=1, with BVN_LINEAR=1: the vertical axes of Figure 3 (a) and (b) and of Figure 4 (a), the
# time and the configurations, stay logarithmic, so the small values can be told apart (Ofek
# 2026-12-06); the configuration axis of Figure 4 stays linear, shared by its two panels
LOG_Y = LINEAR and os.environ.get("BVN_LOG_Y") == "1"


def linearise(ax, x=False, y=False, xmax=None):
    """BVN_LINEAR=1 (the shortened SAND copy, Ofek 2026-12-01: "we wanted linear graphs"): the
    time and configuration axes on a linear scale from 0 to just above the highest point, with
    evenly spaced ticks. The log axes of the full papers are not touched."""
    from matplotlib.ticker import MaxNLocator
    for on, axis, setscale, setlim, data in (
            (x, ax.xaxis, ax.set_xscale, ax.set_xlim, lambda l: l.get_xdata()),
            (y, ax.yaxis, ax.set_yscale, ax.set_ylim, lambda l: l.get_ydata())):
        if not on:
            continue
        setscale("linear")
        top = max(float(np.nanmax(data(l))) for l in ax.lines if len(data(l)))
        setlim(0, xmax if (xmax and axis is ax.xaxis) else top * (1.18 if axis is ax.yaxis else 1.06))
        axis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def declutter(fig, ax):
    """BVN_LINEAR=1: on linear axes the points of small bases and deep splits crowd together, and
    their labels pile up (Ofek 2026-11-30: "remove numbers which are too clustered"). Keep a label
    only if it overlaps no label kept before it and lies inside the frame; "S" and the "unsplit"
    labels are kept first, then the others in the order they were placed."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    frame = ax.get_window_extent(r)
    texts = sorted(ax.texts, key=lambda t: (t.get_text() not in ("$S$", "unsplit")))
    kept = []
    for t in texts:
        # the text alone, not a leader line drawn from it (matplotlib.text.Text's own extent)
        bb = matplotlib.text.Text.get_window_extent(t, r).expanded(1.05, 1.1)
        inside = (bb.x0 >= frame.x0 - 1 and bb.x1 <= frame.x1 + 1 and
                  bb.y0 >= frame.y0 - 1 and bb.y1 <= frame.y1 + 1)
        if t.get_text() == "$S$" or (inside and not any(bb.overlaps(k) for k in kept)):
            kept.append(bb)
        else:
            t.set_visible(False)


# BVN_SHARED_B2=1 (the shortened SAND copy; Chen, relayed by Ofek 2026-12-07): at B = 2 every engine
# sits at the same cycle length, so in (a) and in (d), Figure 3(a) and (b), the engines' own "2"
# labels give way to one grey "2" above the topmost B = 2 point, which names the whole column
if os.environ.get("BVN_SHARED_B2") == "1":
    for k in (0, 3):
        b2 = [lab for lab in BASE_LABELS[k] if lab[2] == "2"]
        BASE_LABELS[k] = [lab for lab in BASE_LABELS[k] if lab[2] != "2"]
        x_top, y_top = max(((lab[0], lab[1]) for lab in b2), key=lambda p: p[1])
        BASE_LABELS[k].append((x_top, y_top, "2", "0.3", (0, 4, "a")))

# the base of every point
for ax, labs in zip(axes, BASE_LABELS):
    place_labels(ax, labs)
if LINEAR:   # (a) time against the cycle, (d) configurations against the cycle
    if LOG_Y:   # Figure 4(a) gets the same time range as Figure 3(a) (Ofek 2026-12-06)
        TIME_YLIM = axes[0].get_ylim()
    if not LOG_Y:
        linearise(axes[0], y=True)
        linearise(axes[3], y=True)
        # four-digit tick labels would run into the axis title: 2k, 4k, ...
        axes[3].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v else "0"))
# legend in one row above (a) (Chen K2); panel (c) is no longer in the paper (Chen K8, Ofek
# 2026-11-25: dropped rather than added to Figure 4 as well), but is still written
LEG_H = _LEG_H                                 # inches added on top of (a) for the legend


def legend_strip(handles, labels, name):
    """SAND: the engine legend as a strip of its own, one row across the whole text width, set
    above both panels in LaTeX, so neither panel carries it and the two plots line up (Ofek
    2026-12-01: "the legend of figure 3 should be a long line")."""
    from src.plotting.venue import FULL_W
    fl = plt.figure(figsize=(FULL_W, 0.22))
    fl.legend(handles, labels, loc="center", ncol=len(labels), frameon=False, handlelength=0.8,
              handletextpad=0.3, columnspacing=1.6, borderaxespad=0)
    for e in ("pdf", "png"):
        fl.savefig(os.path.join(PLOTS, f"{name}{SUF}.{e}"), dpi=200)
    plt.close(fl)


if SIDE_BY_SIDE:
    # the dashed standard-deviation lines get a legend entry of their own (Chen, meeting of
    # 2026-12-06: "add it to the legend, dashed line STD"); the strip serves Figures 3 and 4
    from matplotlib.lines import Line2D
    _h, _l = axes[0].get_legend_handles_labels()
    _h.append(Line2D([], [], ls="--", dashes=(3, 2), color="0.35", lw=.7))
    _l.append("std")
    legend_strip(_h, _l, "tradeoff_legend")
    LEG_H = 0.0
else:
    figs[0][0].set_size_inches(PANEL_W, PANEL_H + LEG_H)
    figs[0][0].legend(*axes[0].get_legend_handles_labels(), loc="upper center",
                      bbox_to_anchor=(0.5, 1.0), ncol=LEG_NCOL, frameon=False, handlelength=0.8,
                      handletextpad=0.25, columnspacing=0.7, borderaxespad=0.1)
# the same margins in inches for every panel, so the plotting areas of (a) and (b) line up
# when stacked (tight_layout fitted each panel to its own tick labels, and they did not)
ML, MR, MB, MT = 0.50, 0.06, 0.40, 0.06
for (fig, _), tag in zip(figs, "abcd"):
    w, h = fig.get_size_inches()
    if SIDE_BY_SIDE and tag != "a":
        fig.set_size_inches(PANEL_W, PANEL_H + LEG_H)
        w, h = fig.get_size_inches()
    top = MT + (LEG_H if tag == "a" or SIDE_BY_SIDE else 0)
    fig.subplots_adjust(left=ML / w, right=1 - MR / w, bottom=MB / h, top=1 - top / h)
    if LINEAR:
        declutter(fig, fig.axes[0])
    for e in (("pdf", "png") if RADIX_DRAWN or not CUSTOM else ()):   # a run without Radix: none
        fig.savefig(os.path.join(PLOTS, f"scaled_tradeoff_{tag}{SUF}.{e}"), dpi=200)
    plt.close(fig)
print("saved scaled_tradeoff_a/b/c (three panels, one column wide each)")

# ============================== EULER ==============================
def rerun(e): return sorted(glob.glob(f"{ROOT}/run/rerun_2026/{e}/*/results_stats.csv"))[-1]
def euler(p): return sorted(glob.glob(f"{ROOT}/euler_exp/eng_{p}_dense_d4/*/results_stats.csv"))[-1]
KEYS = [("Hungarian", "max", "maximum"), ("GW Dynamic", "heavy", "heavy"),
        ("GW Static", "heavy_static", "heavy_static"), ("WFA", "wfa", "wfa")]
COL = {n: c for n, c, _ in ENG}
MK = {n: m for n, _, m in ENG}
if CAMPAIGN != "variance_2026":
    KEYS = [("WWFA", "wwfa", "wwfa") if k[1] == "wfa" else k for k in KEYS]

# Two separate panels, euler_tradeoff_{a,b}.pdf, one column wide, set as LaTeX subfigures; text
# as in Figure 3 (LaTeX, Linux Libertine, 9 pt), and in Figure 3's order (Chen K9): (a) time
# against cycle length, (b) time against N. Every point in (b) carries its depth (unsplit, 1-4).
# In (a) the three strong engines sit on the line C = S at overlapping heights, so there only
# WWFA's points are labelled; the strong engines' depths are read from (b), at the same height.
DLABELS = ["unsplit"] + [str(d) for d in DEPTHS]
# (panel, engine, depth) -> offset in points, where the default (3, 3) hits a point or a line
# GW Static's points in (b) stand just left of WWFA's, so its labels go on the left
DEPTH_OFFSET = {(1, "GW Static", "unsplit"): (-4, 0, "r"),
                (1, "WWFA", "unsplit"): (-5, 0, "r"),   # inside the right edge
                (2, "WWFA", "unsplit"): (-5, 0, "r"),
                (2, "WWFA", "4"): (-5, -2, "r")}   # inside the right edge of (b)
DEPTH_OFFSET.update({(1, "GW Static", str(d)): (-9, -3) for d in DEPTHS})
# BVN_FULL_DEPTH_LABELS=1 (the shortened SAND copy; Chen, via Ofek 2026-12-08: every point labelled,
# so the caption need not say "where the labels do not overlap"): in (a) the depth-3 labels of
# Hungarian and GW Static, which the declutter dropped, move to the free side of their markers, and
# in (b) Hungarian's nearly coinciding depths 1-4 share one label, as GW Static's do. The unsplit
# points of the strong engines get a label in (b) as well: Hungarian's and GW Dynamic's stand too
# close together for two labels on the line, so theirs sit higher, each joined to its point by a
# thin line, and Hungarian's "1-4" goes below the line, out of the way of those lines
FULL_DEPTH_LABELS = os.environ.get("BVN_FULL_DEPTH_LABELS") == "1"
if FULL_DEPTH_LABELS:
    DEPTH_OFFSET.update({(1, "Hungarian", "3"): (-4, 0, "r"), (1, "GW Static", "3"): (4, -2)})
if THESIS:
    DEPTH_OFFSET.update({(1, "WWFA", "unsplit"): (-2, 5, "c+"), (1, "Hungarian", "4"): (0, -5, "c")})
efigs = [plt.subplots(figsize=(PANEL_W, PANEL_H)) for _ in range(3)]
eaxes = [ax for _, ax in efigs]
DEPTH_LABELS = [[], [], []]
S_ref = None
EULER_DRAWN = []
for name, re_, pre in KEYS:
    try:
        de = euler_frame(pre)
    except FileNotFoundError:
        if not CUSTOM:
            raise
        print(f"not in this run: {name} (Euler splitting)")
        continue
    depths = [d for d in DEPTHS if f"euler_heuristic_ruined_depth{d}_cycle" in de.columns]
    if CUSTOM and len(depths) < len(DEPTHS):
        print(f"not in this run: {name} Euler depth " + ", ".join(str(d) for d in DEPTHS if d not in depths)
              + " (the paper's split, heuristic_ruined)")
    if not depths:
        continue
    EULER_DRAWN.append(name)
    DLABELS = ["unsplit"] + [str(d) for d in depths]
    N = [de["bvn_perms"].mean()] + [de[f"euler_heuristic_ruined_depth{d}_perms"].mean() for d in depths]
    C = [de["bvn_cycle"].mean()] + [de[f"euler_heuristic_ruined_depth{d}_cycle"].mean() for d in depths]
    T = [de["bvn_runtime"].mean()*1000] + [
        (de[f"euler_heuristic_ruined_depth{d}_time"].mean()
         + de[f"euler_heuristic_ruined_depth{d}_split"].mean())*1000 for d in depths]
    # standard deviation across the matrices of split + slowest component (Chen K10)
    Tsd = [de["bvn_runtime"].std()*1000] + [
        (de[f"euler_heuristic_ruined_depth{d}_time"]
         + de[f"euler_heuristic_ruined_depth{d}_split"]).std()*1000 for d in depths]
    if name == "Hungarian" or (CUSTOM and S_ref is None and name != "WWFA"):
        S_ref = C[0]
    for k, (ax, xs) in enumerate(((eaxes[0], C), (eaxes[1], N))):
        up, lo = [y + s for y, s in zip(T, Tsd)], [y - s for y, s in zip(T, Tsd)]
        ax.fill(list(xs) + list(xs)[::-1], up + lo[::-1], color=COL[name], alpha=.15, lw=0)
        for ys_ in (up, lo):
            ax.plot(xs, ys_, "--", color=COL[name], lw=.7, alpha=.8, dashes=(3, 2))
        ax.plot(xs, T, "-", color=COL[name], lw=1.3, alpha=.95)
        ax.plot(xs, T, MK[name], color=COL[name], ms=5,
                markeredgecolor="white", markeredgewidth=.5, label=name)
        if k == 1 or name == "WWFA":
            for x, y, t in zip(xs, T, DLABELS):
                DEPTH_LABELS[k].append((x, y, t, COL[name], DEPTH_OFFSET.get((k, name, t), (3, 3))))
    # (c) the cycle against N: Euler's price is configurations, so the SAND figure puts N on the x
    # axis of both its panels, (b) and (c) (Chen, relayed by Ofek 2026-12-01). The strong engines
    # lie on C = S; their depths are read from (b), at the same N, so only WWFA is labelled here.
    eaxes[2].plot(N, C, "-", color=COL[name], lw=1.3, alpha=.95)
    eaxes[2].plot(N, C, MK[name], color=COL[name], ms=5, markeredgecolor="white",
                  markeredgewidth=.5, label=name)
    if name == "WWFA":
        for x, y, t in zip(N, C, DLABELS):
            DEPTH_LABELS[2].append((x, y, t, COL[name], DEPTH_OFFSET.get((2, name, t), (4, -3))))
    # the strong engines' depths on C = S as well (Ofek 2026-12-01: "the depth is missing"),
    # placed above the line so that the axes stay as they are: Hungarian's points are close
    # together, so its digits alternate between two heights; GW Static's depths 1-4 nearly
    # coincide (N within 2%), so they share one label, left of the group
    elif name == "Hungarian" and FULL_DEPTH_LABELS:
        DEPTH_LABELS[2].append(((min(N[1:]) + max(N[1:])) / 2, C[1], "1--4", COL[name], (0, -3, "c")))
        DEPTH_LABELS[2].append((N[0], C[0], "unsplit", COL[name], (-2, 30, "l")))
    elif name == "Hungarian":
        for d, x, y in zip(depths, N[1:], C[1:]):
            DEPTH_LABELS[2].append((x, y, str(d), COL[name], (0, 3 if d % 2 else 10, "a")))
    elif name == "GW Dynamic":
        for d, x, y in zip(depths, N[1:], C[1:]):
            DEPTH_LABELS[2].append((x, y, str(d), COL[name], (0, 3, "a")))
        if FULL_DEPTH_LABELS:
            DEPTH_LABELS[2].append((N[0], C[0], "unsplit", COL[name], (-2, 15, "l")))
    elif name == "GW Static":
        DEPTH_LABELS[2].append((min(N[1:]), C[1], "1--4", COL[name],
                                (-5, 0, "r") if os.environ.get("BVN_LINEAR") == "1" else (-4, 5, "r")))
        if FULL_DEPTH_LABELS:
            DEPTH_LABELS[2].append((N[0], C[0], "unsplit", COL[name], (-3, -3, "b")))
if CUSTOM:
    for ax in eaxes:
        ax.margins(x=0.18, y=0.12)
if CUSTOM and not EULER_DRAWN:
    print("not in this run: Euler splitting (no euler/<engine>/ results), so no Euler figure")
    raise SystemExit(0)
_style9(eaxes[2], NC, "cycle length $C$", logx=True, logy=False)
_style9(eaxes[0], "cycle length $C$", r"$T_{\mathrm{parallel}}$ [ms]")
_style9(eaxes[1], NC, r"$T_{\mathrm{parallel}}$ [ms]", logx=True)
# room on the right of (a), so its last tick label (10000) is not cut by the panel edge (Ofek 2026-11-30)
lo, hi = eaxes[0].get_xlim()
eaxes[0].set_xlim(lo, hi + 0.06 * (hi - lo))
lo, hi = eaxes[1].get_xlim()
if not CUSTOM:
    eaxes[1].xaxis.set_major_locator(FixedLocator([t for t in N_TICKS + [10000] if lo <= t <= hi]))
    eaxes[1].xaxis.set_minor_locator(NullLocator())
    eaxes[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
eaxes[2].set_xlim(eaxes[1].get_xlim())   # the same N axis as (b), so the depths line up
if not CUSTOM:
    eaxes[2].xaxis.set_major_locator(FixedLocator([t for t in N_TICKS + [10000] if lo <= t <= hi]))
    eaxes[2].xaxis.set_minor_locator(NullLocator())
    eaxes[2].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
if S_ref is not None:
    eaxes[2].axhline(S_ref, color="gray", ls=":", lw=1.0)
    eaxes[2].annotate("$S$", (0.5 if os.environ.get("BVN_LINEAR") == "1" else 0.69, S_ref), xycoords=("axes fraction", "data"), xytext=(0, 3),
                      textcoords="offset points", color="gray", ha="center")
    # room below the line C = S; with BVN_FULL_DEPTH_LABELS a row of labels stands there
    eaxes[2].set_ylim(S_ref - (0.2 if THESIS else 0.15 if FULL_DEPTH_LABELS else 0.08) * (eaxes[2].get_ylim()[1] - S_ref),
                      eaxes[2].get_ylim()[1])
for ax in eaxes[:2]:
    ax.set_ylim(top=ax.get_ylim()[1] * 1.5)
    if CUSTOM:
        continue
    lo, hi = ax.get_ylim()   # the same plain-ms time ticks as Figure 3 (Chen K3)
    ax.yaxis.set_major_locator(FixedLocator([v for v in T_TICKS if lo <= v <= hi]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
if S_ref is not None:
    eaxes[0].axvline(S_ref, color="gray", ls=":", lw=1.0)
    eaxes[0].annotate("$S$", (S_ref, 1), xycoords=("data", "axes fraction"), xytext=(3, -12),
                      textcoords="offset points", color="gray")
for ax, labs in zip(eaxes, DEPTH_LABELS):
    place_labels(ax, labs)
if LINEAR:   # (b) time against N, (c) the cycle against N, on the same N axis
    linearise(eaxes[1], x=True, y=not LOG_Y)
    if LOG_Y:
        eaxes[1].set_ylim(TIME_YLIM)
        lo, hi = TIME_YLIM
        eaxes[1].yaxis.set_major_locator(FixedLocator([v for v in T_TICKS if lo <= v <= hi]))
    linearise(eaxes[2], x=True, xmax=eaxes[1].get_xlim()[1])
# legend in one row above (a) and the same fixed margins as Figure 3, so the panels of both
# figures line up (Chen K9)
if not SIDE_BY_SIDE:   # SAND: the strip tradeoff_legend, drawn with Figure 3, serves this figure too
    efigs[0][0].set_size_inches(PANEL_W, PANEL_H + LEG_H)
    efigs[0][0].legend(*eaxes[0].get_legend_handles_labels(), loc="upper center",
                       bbox_to_anchor=(0.5, 1.0), ncol=LEG_NCOL, frameon=False, handlelength=0.8,
                       handletextpad=0.25, columnspacing=0.7, borderaxespad=0.1)
for (fig, _), tag in zip(efigs, "abc"):
    w, h = fig.get_size_inches()
    if SIDE_BY_SIDE and tag != "a":
        fig.set_size_inches(PANEL_W, PANEL_H + LEG_H)
        w, h = fig.get_size_inches()
    top = MT + (LEG_H if tag == "a" or SIDE_BY_SIDE else 0)
    # the shortened SAND copy: the N axis of (b) and (c) ends on its 10000 tick, whose label was
    # cut by the panel edge (Ofek 2026-12-01), so these two panels get more room on the right;
    # the axis range is unchanged
    mr = 0.2 if PANEL_H < 2.0 and tag in "bc" else MR
    fig.subplots_adjust(left=ML / w, right=1 - mr / w, bottom=MB / h, top=1 - top / h)
    if LINEAR:
        declutter(fig, fig.axes[0])
    for e in ("pdf", "png"):
        fig.savefig(os.path.join(PLOTS, f"euler_tradeoff_{tag}{SUF}.{e}"), dpi=200)
    plt.close(fig)
print(f"saved euler_tradeoff_a/b/c (three panels, one column wide each)  C=S={S_ref:.0f}"
      if S_ref is not None else "saved euler_tradeoff_a/b/c")
