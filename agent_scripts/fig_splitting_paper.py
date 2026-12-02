"""Visualization of the two splittings, for the framework chapter (Figure 3).

Four columns, one per splitting, all applied to the SAME demand matrix; each
column reads top-down as the arithmetic it represents (Chen, 2026-10-12: vertical,
panels named (a)-(d) in the caption):

    (a) radix-split(D,2)   D = 2^2*Delta_2 + 2^1*Delta_1 + 2^0*Delta_0   NOT regular
    (b) radix-split(D,4)   D = 4^1*Delta_1 + 4^0*Delta_0                 NOT regular
    (c) euler-split(D,1)   D = red + blue                    both halves (S/2)-regular
    (d) sparse-euler-split(D,1)  same-direction heuristic     also regular, and sparser

Layout notes:
  * each column is titled by the operator name of Section 5, on two lines, so the
    figure and the text name the same things; the panel letter sits below the column,
    all four level, and a thin rule separates neighbouring columns (Chen M3, 2026-10-29);
  * each Radix plane carries its weight as a left-hand label, written as a power of
    the base, which shows where the weight comes from. Euler halves carry no label:
    they are summed with coefficient 1;
  * no row or column sums are drawn -- the regularity claim is left to the caption;
  * the figure is one text column wide (3.4 in); a full-width version
    (figsize 7.0 x 1.45*nrow+0.5) is pending Chen's view.

Output: paper/plots_pdf/splitting_overview.pdf  (vector, one column wide)
"""
from __future__ import annotations
from _paths import PLOTS, REPO  # repository-relative paths

import os
import sys


import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.algorithms.euler_splitting import euler_split_once
from src.utils.matrix_generator import generate_matrix

PLOTS = str(PLOTS)
N = 6


def is_regular(M):
    return len(set(M.sum(1))) == 1 and len(set(M.sum(0))) == 1


def planes_of(M, base):
    """Digit planes, most significant first."""
    out, tmp = [], M.copy()
    while tmp.max() > 0:
        out.append(tmp % base)
        tmp //= base
    return out[::-1]


def draw(ax, M, fs=6.4, cell_pt=None):
    """One matrix, cells square, value in each cell, a dot for zero.

    With cell_pt (the side of a cell in points) each digit is placed on a baseline that centres
    its height in the cell: va="center" centres the box including the descent, which puts digits
    high and, at large sizes, over the top border."""
    n = M.shape[0]
    vmax = max(1, int(M.max()))
    ax.imshow(M, cmap="YlOrRd", vmin=0, vmax=vmax, aspect="equal")
    for i in range(n):
        for j in range(n):
            v = int(M[i, j])
            col = "black" if v < 0.65 * vmax else "white"
            if v and cell_pt:
                # DejaVu Sans digits are 0.729 em tall; the row index grows downwards
                ax.text(j, i + 0.729 * fs / 2 / cell_pt, str(v), ha="center", va="baseline",
                        fontsize=fs, color=col)
            else:
                ax.text(j, i, str(v) if v else "\u00b7", ha="center", va="center",
                        fontsize=fs, color=col)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)


def coeff(base, n_planes, i):
    return f"${base}^{{{n_planes - 1 - i}}}\\!\\cdot$"


rng = np.random.default_rng(40)
D = generate_matrix(N, k=N, max_weight=4.0, rng=rng).astype(np.int64)
S = int(D.sum(1)[0])
assert S % 2 == 0, f"S={S} must be even for a clean depth-1 split"

p2, p4 = planes_of(D, 2), planes_of(D, 4)
red, blue = (x.astype(int) for x in euler_split_once(D.astype(float)))
red_h, blue_h = (x.astype(int) for x in
                 euler_split_once(D.astype(float), split_method="heuristic_ruined"))

cols = [
    ("radix-split\n$(D,2)$", [(coeff(2, len(p2), i), m) for i, m in enumerate(p2)]),
    ("radix-split\n$(D,4)$", [(coeff(4, len(p4), i), m) for i, m in enumerate(p4)]),
    ("euler-split\n$(D,1)$", [("", red), ("", blue)]),
    ("sparse-euler-split\n$(D,1)$", [("", red_h), ("", blue_h)]),
]
nrow = 1 + max(len(parts) for _, parts in cols)

if os.environ.get("BVN_HORIZONTAL") == "1":
    # Horizontal layout for the shortened SAND copy (Chen, relayed by Ofek 2026-12-02: "chen
    # suggested changing it to be horizontal to save space"): each splitting is one equation read
    # left to right, D = w_1 M_1 + w_2 M_2 + ..., two splittings to a row, at the text width.
    # Written to splitting_overview_h.{pdf,png}; the vertical figure is not touched.
    from _venue import FULL_W
    MS, OP, CF, GAP = 0.46, 0.12, 0.19, 0.28      # matrix side, operator, weight label, group gap
    TITLE, LETTER, VGAP = 0.20, 0.18, 0.10        # inches above, below, between the rows
    rows = [[0, 1], [2, 3]]

    def group_width(parts):
        return MS + OP + sum((CF if lab else 0) + MS for lab, _ in parts) + OP * (len(parts) - 1)

    H = 2 * (TITLE + MS + LETTER) + VGAP
    # the columns share the spare width equally, so the wider left column ((a) has three planes)
    # gets more room and the dividing line sits right of the centre
    wmax = [max(group_width(cols[row[j]][1]) for row in rows) for j in (0, 1)]
    left = wmax[0] + (FULL_W - sum(wmax)) / 2
    colx = [(0, left), (left, FULL_W)]
    fig = plt.figure(figsize=(FULL_W, H))
    for r, row in enumerate(rows):
        y0 = H - (r + 1) * (TITLE + MS + LETTER) - r * VGAP + LETTER   # bottom of the matrices
        widths = [group_width(cols[c][1]) for c in row]
        for j, (c, w) in enumerate(zip(row, widths)):
            # a 2x2 grid (Ofek 2026-12-02: "make a square with a line dividing the matrices"):
            # each splitting is centred in its own half of the width
            x = (colx[j][0] + colx[j][1]) / 2 - w / 2
            title, parts = cols[c]
            gx = x
            seq = [("", D)] + parts
            for k, (lab, M) in enumerate(seq):
                if k == 1:
                    fig.text((x + OP / 2) / FULL_W, (y0 + MS / 2) / H, "=", ha="center",
                             va="center", fontsize=8)
                    x += OP
                elif k > 1:
                    fig.text((x + OP / 2) / FULL_W, (y0 + MS / 2) / H, "+", ha="center",
                             va="center", fontsize=8)
                    x += OP
                if lab:
                    fig.text((x + CF - 0.02) / FULL_W, (y0 + MS / 2) / H, lab, ha="right",
                             va="center", fontsize=7)
                    x += CF
                ax = fig.add_axes([x / FULL_W, y0 / H, MS / FULL_W, MS / H])
                draw(ax, M, fs=6.0, cell_pt=MS * 72 / M.shape[0])
                x += MS
            title1 = title.replace("\n", "")
            fig.text((gx + w / 2) / FULL_W, (y0 + MS + 0.06) / H, title1, ha="center",
                     va="bottom", fontsize=6.6)
            fig.text((gx + w / 2) / FULL_W, (y0 - 0.05) / H, f"({'abcd'[c]})", ha="center",
                     va="top", fontsize=7)
    # the dividing lines: one between the two columns, one between the two rows
    rule = dict(color="0.6", lw=0.5, transform=fig.transFigure)
    fig.add_artist(plt.Line2D([left / FULL_W] * 2, [0.02, 0.98], **rule))
    ymid = (TITLE + MS + LETTER + VGAP / 2) / H
    fig.add_artist(plt.Line2D([0.02, 0.98], [ymid, ymid], **rule))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(PLOTS, f"splitting_overview_h.{ext}"), dpi=240)
    print(f"saved splitting_overview_h  ({FULL_W:.2f} x {H:.2f} in)")
    sys.exit(0)

fig, axes = plt.subplots(nrow, len(cols), figsize=(3.4, 0.86 * nrow + 0.35))
fig.subplots_adjust(left=0.07, right=0.995, top=0.90, bottom=0.04,
                    wspace=0.75, hspace=0.42)

for c, (title, parts) in enumerate(cols):
    draw(axes[0][c], D)
    # va="bottom" keeps the top matrices level whatever the title's line count
    axes[0][c].set_title(title, fontsize=6.6, pad=3, va="bottom", linespacing=1.15)
    for r in range(1, nrow):
        ax = axes[r][c]
        if r - 1 < len(parts):
            lab, M = parts[r - 1]
            draw(ax, M)
            if lab:
                ax.set_ylabel(lab, fontsize=7, rotation=0, ha="right", va="center",
                              labelpad=4)
        else:
            ax.axis("off")
    # "=" below D, "+" between later parts, centred in the vertical gap
    for k in range(len(parts)):
        a, b = axes[k][c].get_position(), axes[k + 1][c].get_position()
        fig.text((a.x0 + a.x1) / 2, (a.y0 + b.y1) / 2, "=" if k == 0 else "+",
                 ha="center", va="center", fontsize=8)

# panel letters below the columns (Chen M3), level with each other under the lowest row
low = min(axes[nrow - 1][c].get_position().y0 for c in range(len(cols)))
for c in range(len(cols)):
    p = axes[0][c].get_position()
    fig.text((p.x0 + p.x1) / 2, low - 0.02, f"({'abcd'[c]})", ha="center", va="top",
             fontsize=7)
# delimiters between the columns (Chen M3): a thin rule just left of each plane label
for c in range(1, len(cols)):
    a, b = axes[0][c - 1].get_position(), axes[0][c].get_position()
    x = a.x1 + 0.3 * (b.x0 - a.x1)
    fig.add_artist(plt.Line2D([x, x], [low - 0.05, 0.99], color="0.6", lw=0.5,
                              transform=fig.transFigure))

for ext in ("pdf", "png"):
    fig.savefig(os.path.join(PLOTS, f"splitting_overview.{ext}"), dpi=240,
                bbox_inches="tight")

print(f"saved splitting_overview  (n={N}, S={S}, max entry {D.max()})")
print("  B=2 planes:", len(p2), "regular?", [is_regular(x) for x in p2])
print("  B=4 planes:", len(p4), "regular?", [is_regular(x) for x in p4])
print("  Euler halves regular?", is_regular(red), is_regular(blue),
      " nonzeros:", int((red > 0).sum()), int((blue > 0).sum()))
print("  Heuristic halves regular?", is_regular(red_h), is_regular(blue_h),
      " nonzeros:", int((red_h > 0).sum()), int((blue_h > 0).sum()))
