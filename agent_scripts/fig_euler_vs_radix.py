"""Table 4 as a figure: Euler against Radix at equal parallelism, Hungarian engine (Chen K19).

Same numbers as tab_euler_vs_radix.tex (make_paper_tables.table_evr: identical matrices, mean of
the three sweeps, T_parallel = split + slowest component, the Radix digit extraction counted as
its split), plotted against the number of component matrices K:
  evr_a.pdf  T_parallel against K
  evr_b.pdf  DCT at T_config = 10 us, T_unit = 100 us (Table 4's column) against K
Euler: depth 1-4 (K = 2, 4, 8, 16). Radix: B = 16, 8, 4, 2 (K = 3, 3, 5, 9 planes).
Drawn as Figure 3 (LaTeX text, 9 pt, one column wide, fixed margins).
Run with BVN_CAMPAIGN=2026_11 BVN_RUN_ROOT=run/rerun_2026_11e.
"""
from __future__ import annotations
from _paths import PLOTS
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter, NullFormatter
from src.tables import make_paper_tables as mp

FS = 9
plt.rcParams.update({
    "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
    "legend.fontsize": FS, "text.usetex": True, "font.family": "serif",
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{libertine}"
                           r"\usepackage[libertine]{newtxmath}"})
ML, MR, MB, MT, LEG_H = 0.50, 0.06, 0.40, 0.06, 0.30   # inches, as Figure 3
EUL, RAD = ("Euler", "#0072B2", "o", "-"), ("Radix", "#E69F00", "s", "--")

n = len(mp.frame(1, "euler", "maximum"))
S_e = mp.fixed("euler", "maximum", "bvn_cycle")
S_r = mp.fixed("radix", "max", "bvn_cycle", rows=n)
assert abs(S_e - S_r) < 1e-6
planes = {b: int(mp.frame(1, "radix", "max", n)[f"maximum_{b}_planes"].mode().iloc[0])
          for b in mp.BASES}


def dct(t, c_over_s, N, S):
    return t + N * mp.EVR_TCFG_MS + c_over_s * S * mp.EVR_TUNIT_MS


rows = {"Euler": [], "Radix": []}   # (label, K, T_parallel, DCT)
for d in (1, 2, 3, 4):
    pre = f"euler_heuristic_ruined_depth{d}"
    t = (mp.across("euler", "maximum", f"{pre}_time") + mp.across("euler", "maximum", f"{pre}_split")) * 1000
    cs = mp.fixed("euler", "maximum", f"{pre}_cycle") / S_e
    N = mp.fixed("euler", "maximum", f"{pre}_perms")
    rows["Euler"].append((f"d{d}", 2 ** d, t, dct(t, cs, N, S_e)))
for b in (16, 8, 4, 2):
    t = mp.across("radix", "max", f"maximum_{b}_time", rows=n) * 1000
    cs = mp.fixed("radix", "max", f"maximum_{b}_cycle", rows=n) / S_r
    N = mp.fixed("radix", "max", f"maximum_{b}_perms", rows=n)
    rows["Radix"].append((f"B={b}", planes[b], t, dct(t, cs, N, S_r)))
for k, v in rows.items():
    print(k, [(lab, K, round(t, 1), round(dc)) for lab, K, t, dc in v])

# label offsets (points) where the default (4, 3) collides; "r" puts a label left of its marker
OFF = {("a", "B=16"): (4, 3), ("a", "B=8"): (5, -9), ("b", "B=16"): (4, 3), ("b", "B=8"): (5, -9)}
figs = []
for tag, col_i, ylab in (("a", 2, r"$T_{\mathrm{parallel}}$ [ms]"), ("b", 3, "DCT [ms]")):
    fig, ax = plt.subplots(figsize=(3.33, 2.05 + (LEG_H if tag == "a" else 0)))
    for name, colr, mk, ls in (EUL, RAD):
        xs = [r[1] for r in rows[name]]
        ys = [r[col_i] for r in rows[name]]
        ax.plot(xs, ys, ls, color=colr, lw=1.3)
        ax.plot(xs, ys, mk, color=colr, ms=5, markeredgecolor="white", markeredgewidth=.5,
                label=f"{name}, \\Hung" if False else name)
        for r in rows[name]:
            off = OFF.get((tag, r[0]), (4, 3))
            mode = off[2] if len(off) == 3 else ""
            ax.annotate(r[0], (r[1], r[col_i]), xytext=off[:2], textcoords="offset points",
                        fontsize=FS, color=colr, ha="right" if mode == "r" else "left",
                        va="center" if mode == "r" else "baseline",
                        path_effects=[patheffects.withStroke(linewidth=2, foreground="white")])
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator([2, 3, 4, 5, 8, 9, 16]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(1.7, 24)
    ax.set_xlabel("number of component matrices $K$", labelpad=1)
    ax.set_ylabel(ylab, labelpad=1)
    if tag == "a":
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 500, 1000]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(30, 1200)
    else:
        ax.set_ylim(top=1720)                  # room for the B=16 label
    ax.tick_params(pad=1.5)
    ax.grid(True, which="both", ls=":", lw=.35, alpha=.6)
    if tag == "a":
        fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 1.0),
                   ncol=2, frameon=False, handlelength=0.8, handletextpad=0.25, columnspacing=1.2,
                   borderaxespad=0.1)
    w, h = fig.get_size_inches()
    top = MT + (LEG_H if tag == "a" else 0)
    fig.subplots_adjust(left=ML / w, right=1 - MR / w, bottom=MB / h, top=1 - top / h)
    for e in ("pdf", "png"):
        fig.savefig(os.path.join(str(PLOTS), f"evr_{tag}.{e}"), dpi=200)
    plt.close(fig)
print("saved evr_a/b")
