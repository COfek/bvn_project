"""Figure 2 (chosen by Ofek, 2026-11-10): one line per communication pair on Figure 1's matrix.

Same matrix and colourings as fig_euler_bipartite_paper.py ((a) alternating colouring,
(b) sparse Euler splitting, four tiers), but each communication pair (i,j) is ONE straight
line of width proportional to D_ij instead of D_ij parallel edges:
    consistent pair      one colour, width D_ij
    non-consistent pair  two side-by-side strips, red of width (red edges), blue of width
                         (blue edges), together D_ij
Widths are drawn as polygons in data units on an equal-aspect axis, so a width of w edges is
exactly w times one edge's width everywhere.

Output: paper/plots_pdf/euler_bipartite_paper.pdf|png (the name the paper includes)
"""
from __future__ import annotations
from src.utils.paths import PLOTS, REPO  # repository-relative paths
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from src.algorithms.euler_splitting import euler_split_once
from src.utils.matrix_generator import generate_matrix

OUT = str(PLOTS)
# BVN_HALF=1 (Ofek 2026-12-03: "take figure 7 put it in another column"): drawn at half the text
# width of the shortened SAND copy, smaller vertices and text; written to euler_bipartite_paper_half
HALF = os.environ.get("BVN_HALF") == "1"
# BVN_BIP_HORIZONTAL=1 (Ofek 2026-12-04, "columns on top"): each panel lies on its side, column-
# vertices c0..c5 in a row along the top, row-vertices r0..r5 along the bottom, labels upright, the
# two panels side by side across the text width; written to euler_bipartite_paper_h
HORIZ = os.environ.get("BVN_BIP_HORIZONTAL") == "1"
MS, VFS, TFS, LFS = (9, 5, 6.5, 6.5) if HALF else (11, 6, 7.5, 7.5) if HORIZ else (17, 8, 9, 8.5)
plt.rcParams.update({"font.family": "serif"})

N, SEED, MAXW = 6, 40, 4.0          # the matrix of fig_splitting_paper.py
C_RED, C_BLUE = "#D62728", "#0072B2"
X_ROW, X_COL, DY = 0.0, 3.0, 1.0    # vertex columns and row spacing (data units)
# BVN_BIP_GAP (HORIZ only): distance between the top and bottom vertex rows, in row spacings
# (Ofek 2026-12-04: "you can make it shorter"); default 3, the width of the upright drawing
GAP = float(os.environ.get("BVN_BIP_GAP", X_COL - X_ROW))
if HALF:   # stretched to the height of the maps beside it (Ofek 2026-12-03: "stretch figure 7 to
    DY = 1.8   # the whole length"): rows further apart, widths still in edge units

UNIT = 0.040                       # width of one edge (data units)


def strip(ax, p, q, off0, off1, color, z, edge=None, lw=0.0, alpha=1.0):
    """Quadrilateral between offsets off0 and off1 (perpendicular to p->q)."""
    d = q - p
    nrm = np.array([-d[1], d[0]]) / np.hypot(*d)
    pts = [p + nrm * off0, q + nrm * off0, q + nrm * off1, p + nrm * off1]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor=edge or color, lw=lw,
                         zorder=z, alpha=alpha))


def pos(v, side):
    """Position of vertex v; side 0 = row-vertex, 1 = column-vertex."""
    if HORIZ:   # columns along the top, rows along the bottom, 0 at the left
        return np.array([v * DY, GAP * side])
    return np.array([X_COL if side else X_ROW, (N - 1 - v) * DY])


def draw(ax, red, blue, title):
    consistent = total = 0
    for i in range(N):
        for j in range(N):
            r, b = int(red[i, j]), int(blue[i, j])
            if r + b == 0:
                continue
            total += 1
            consistent += (r == 0) or (b == 0)
            p, q = pos(i, 0), pos(j, 1)
            w = (r + b) * UNIT
            # red on one side of the centre line, blue on the other, together width D_ij
            # a white outline around the whole pair line (not between its two colours)
            # separates it from the lines it crosses
            # non-consistent pairs (both colours) at half opacity, behind every consistent one
            mixed = r > 0 and b > 0
            a = 0.5 if mixed else 1.0
            z = (2 if mixed else 4) + 0.01 * total
            lo = -w / 2
            strip(ax, p, q, lo, w / 2, "white", z, edge="white", lw=1.2, alpha=a)
            if r:
                strip(ax, p, q, lo, lo + r * UNIT, C_RED, z + 0.001, lw=0.2, alpha=a)
            if b:
                strip(ax, p, q, lo + r * UNIT, w / 2, C_BLUE, z + 0.001, lw=0.2, alpha=a)
    for side, tag, col in ((0, "r", "#444444"), (1, "c", "#888888")):
        for v in range(N):
            x, y = pos(v, side)
            ax.plot(x, y, "o", color=col, ms=MS, zorder=6)
            ax.text(x, y, f"{tag}{v}", ha="center", va="center", fontsize=VFS,
                    color="white", fontweight="bold", zorder=7)
    if HORIZ:
        ax.set_xlim(-0.35, (N - 1) * DY + 0.35)
        ax.set_ylim(-0.35, GAP + 0.35)
    else:
        ax.set_xlim(X_ROW - 0.35, X_COL + 0.35)
        ax.set_ylim(-0.6, (N - 1) * DY + 0.4)
    ax.set_aspect("equal")
    sep = ",\n" if HALF else ", "
    ax.text(0.5, -0.01, f"{title}\n{consistent} consistent{sep}{total - consistent} non-consistent",
            transform=ax.transAxes, ha="center", va="top", fontsize=TFS)
    ax.axis("off")
    return consistent, total


rng = np.random.default_rng(SEED)
D = generate_matrix(N, k=N, max_weight=MAXW, rng=rng).astype(np.int64)
r_e, b_e = euler_split_once(D, split_method="euler")
r_h, b_h = euler_split_once(D, split_method="heuristic_ruined")

if HALF or HORIZ:
    from src.plotting.venue import FULL_W
fig, axes = plt.subplots(1, 2, figsize=(0.49 * FULL_W, 3.95) if HALF else
                         (FULL_W, (0.087 + 0.096 * GAP) * FULL_W) if HORIZ else (7.2, 4.6))
# The horizontal figure is in the shortened SAND copy, which is in US English (Chen 2026-12-05, R3:
# "alternating coloring"); the other versions keep the British spelling of their papers.
ca = draw(axes[0], r_e, b_e, "(a) alternating coloring" if HORIZ else "(a) alternating colouring")
cb = draw(axes[1], r_h, b_h, "(b) sparse Euler splitting")

# legend of the two colours. The horizontal (SAND) figure has none (Chen 2026-12-04, R1: "remove
# from the figure the legend of the red and blue edges; I think it is clear from the context and
# caption and can save space"), so it is shorter by the legend's strip, the panels keeping their size.
if HORIZ:
    fig.tight_layout()
else:
    from matplotlib.patches import Patch
    handles = [Patch(color=C_RED, label="red edges"), Patch(color=C_BLUE, label="blue edges")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=LFS, frameon=False,
               bbox_to_anchor=(.5, -.02))
    fig.tight_layout(rect=[0, .06, 1, 1])
for ext in ("pdf", "png"):
    suffix = "_half" if HALF else "_h" if HORIZ else ""
    fig.savefig(os.path.join(OUT, f"euler_bipartite_paper{suffix}.{ext}"), dpi=200,
                bbox_inches="tight")
plt.close(fig)
print(f"weighted: consistent (a) {ca[0]} of {ca[1]}, (b) {cb[0]} of {cb[1]}; "
      f"max D_ij {int(D.max())}")
