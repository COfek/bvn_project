"""Figure 2 of the shortened SAND copy (Chen 2026-12-05, request R7): the idea of the same-direction
heuristic on a 3x3 demand matrix, in place of the 6x6 multigraph of fig_euler_bipartite_weighted.py.

Chen: "The Euler heuristic is one of the contributions, so we should highlight it." His sketch
(paper_overleaf/.claude/sand2027/figure2_sketch/) gives the layout; the walks drawn here are the ones
the code produces, not worked out by hand:

    D = [[2,2,0],[0,2,2],[2,0,2]], n = 3, S = 4, two parallel edges per communication pair.
    (a) euler-split(D,1)         split_method="euler": the Euler circuit that _euler_tour_single
                                 returns, colored alternately along the circuit.
    (b) sparse-euler-split(D,1)  split_method="heuristic_ruined" (the variant of every experiment):
                                 the walk of _euler_split_heuristic_fast_jit, recorded step by step
                                 from a copy of the kernel's own source with one line added.

Every edge is an arrow numbered in circuit order; its color is its direction, red from a row-vertex to
a column-vertex, blue back. The script asserts that (i) each walk is one closed walk over all 12 edges,
(ii) red = row->col and blue = col->row along it, and (iii) the red and blue matrices it implies equal
euler_split_once(D, method) exactly.

Run (PowerShell):  $env:BVN_VENUE = 'sand'; .venv\\Scripts\\python.exe -m src.plotting.paper.fig_euler_walk_example
Output: PAPER/plots_pdf_sand/euler_walk_example.pdf|png
"""
from __future__ import annotations
from src.utils.paths import PLOTS, REPO  # repository-relative paths
import inspect
import os
import textwrap

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.path import Path

import src.algorithms.euler_splitting as es
from src.plotting.venue import FULL_W, FONT_PREAMBLE

C_RED, C_BLUE, C_VERT = "#D62728", "#0072B2", "#444444"   # as in fig_euler_bipartite_weighted.py
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "text.latex.preamble": FONT_PREAMBLE + r"\usepackage{xcolor}"
    + r"\definecolor{R}{HTML}{" + C_RED[1:] + "}" + r"\definecolor{B}{HTML}{" + C_BLUE[1:] + "}",
})

D = np.array([[2, 2, 0], [0, 2, 2], [2, 0, 2]], dtype=np.int64)
N = D.shape[0]


# ---------------------------------------------------------------------------------------------------
# The walks, from the code
# ---------------------------------------------------------------------------------------------------
def walk_euler(M):
    """The circuit of split_method="euler" (_euler_split: _build_adj, _all_euler_tours)."""
    circuits = es._all_euler_tours(es._build_adj(M))
    assert len(circuits) == 1, "the example graph is connected, so one circuit"
    return [(int(v), int(u)) for v, u in circuits[0]]


def walk_heuristic(M, ruined_tier=1):
    """The walk of split_method="heuristic_ruined", in the order the kernel takes the edges."""
    src = textwrap.dedent(inspect.getsource(es._euler_split_heuristic_fast_jit.py_func))
    src = "\n".join(l for l in src.splitlines() if not l.startswith("@")) + "\n"
    src = src.replace("def _euler_split_heuristic_fast_jit(M, n, ruined_tier):",
                      "def _traced(M, n, ruined_tier, trace):")
    hook = "            walk[top] = u\n"
    assert src.count(hook) == 1
    src = src.replace(hook, "            trace.append((int(v), int(u)))\n" + hook)
    ns = {"np": np}
    exec(src, ns)
    trace = []
    ns["_traced"](M.copy(), M.shape[0], ruined_tier, trace)
    return trace


def check(walk, method):
    """One closed walk over every edge; color = direction; same matrices as the code."""
    assert len(walk) == int(D.sum()), (method, len(walk))
    for (a, b), (c, _) in zip(walk, walk[1:] + walk[:1]):
        assert b == c, f"{method}: the walk is not one closed walk"
    red = np.zeros_like(D); blue = np.zeros_like(D)
    for k, (v, u) in enumerate(walk):
        if v < N:
            red[v, u - N] += 1
            if method == "euler":
                assert k % 2 == 0, "alternating coloring: red at even positions"
        else:
            blue[u, v - N] += 1
            if method == "euler":
                assert k % 2 == 1
    r_code, b_code = es.euler_split_once(D, split_method=method)
    assert (red == r_code).all() and (blue == b_code).all(), f"{method}: differs from the code"
    return red, blue


W_A = walk_euler(D)
W_B = walk_heuristic(D)
R_A, B_A = check(W_A, "euler")
R_B, B_B = check(W_B, "heuristic_ruined")


def name(v):
    return f"r{v + 1}" if v < N else f"c{v - N + 1}"


# ---------------------------------------------------------------------------------------------------
# Drawing (data units are inches, one axes over the whole figure)
# ---------------------------------------------------------------------------------------------------
H = float(os.environ.get("BVN_R7_H", 1.07))       # about 77 pt, Chen's target
# BVN_R7_VSTYLE, how the vertices are marked (Ofek 2026-12-06: "the only thing I dont like is marking
# r1 and c1"): rc = r1..c3 in the vertices; num = 1..3 in both rows; hollow = 1..3, the column-vertices
# white with a dark outline (the paper's, chosen by Chen and Ofek 2026-12-06); none = plain dots
# without labels
VSTYLE = os.environ.get("BVN_R7_VSTYLE", "hollow")
THESIS = os.environ.get("BVN_THESIS") == "1"   # the thesis: blue edges dashed (greyscale), larger numbers
DX = 0.53                                         # distance between neighbouring vertices
Y_ROW, Y_COL = 0.29, 0.93                          # rows along the bottom, columns along the top
RV = 0.072                                         # vertex radius
RL = 0.048                                         # radius of a step label
BEND, BEND_DIAG = 0.12, 0.17                       # bend of a parallel edge (control point, inches):
                                                   # a vertical pair, a diagonal pair
VFS, LFS, MFS, SFS, TFS = 5.6, 5.2, 8, 6.5, 8      # vertex, step label, matrices, count, title
if THESIS:
    Y_ROW, Y_COL, RL, LFS = 0.29, H - 0.14, 0.058, 6.4


def xy(v, x0):
    return np.array([x0 + (v % N) * DX, Y_ROW if v < N else Y_COL])


def bezier(p, q, side, t):
    """Quadratic curve from p to q bent to `side` (+1 or -1) of the row->col line."""
    a, b = (p, q) if p[1] < q[1] else (q, p)       # canonical: from the row-vertex up
    d = b - a
    nrm = np.array([-d[1], d[0]]) / np.hypot(*d)
    c = (a + b) / 2 + side * (BEND if abs(d[0]) < 1e-9 else BEND_DIAG) * nrm
    t = np.asarray(t)[:, None]
    pts = (1 - t) ** 2 * a + 2 * (1 - t) * t * c + t ** 2 * b
    return pts if p[1] < q[1] else pts[::-1]


def draw_panel(ax, walk, red, blue, x0, title, label_t):
    seen = {}
    for k, (v, u) in enumerate(walk):
        i, j = (v, u - N) if v < N else (u, v - N)
        side = 1 if seen.get((i, j), 0) == 0 else -1   # first edge of a pair on one side, second on the other
        seen[(i, j)] = seen.get((i, j), 0) + 1
        p, q = xy(v, x0), xy(u, x0)
        col = C_RED if v < N else C_BLUE
        ts = np.linspace(0, 1, 200)
        pts = bezier(p, q, side, ts)
        keep = (np.hypot(*(pts - p).T) > RV + 0.004) & (np.hypot(*(pts - q).T) > RV + 0.012)
        ax.add_patch(FancyArrowPatch(path=Path(pts[keep]), arrowstyle="-|>", mutation_scale=4.5,
                                     color=col, lw=0.8, zorder=3,
                                     linestyle=(0, (3, 1.2)) if THESIS and v >= N else "-"))
        t = label_t.get((i, j), 0.5)
        lp = bezier(p, q, side, [t])[0]
        ax.add_patch(Circle(lp, RL, facecolor="white", edgecolor=col, lw=0.6, zorder=5))
        ax.text(*lp, rf"\textsf{{{k + 1}}}", ha="center", va="center", fontsize=LFS, color=col,
                zorder=6)
    for v in range(2 * N):
        row = v < N
        if VSTYLE == "none":            # plain dots, no labels
            ax.add_patch(Circle(xy(v, x0), 0.045, color=C_VERT, zorder=7))
            continue
        hollow = VSTYLE == "hollow" and not row   # column-vertices white with a dark outline
        ax.add_patch(Circle(xy(v, x0), RV, facecolor="white" if hollow else C_VERT,
                            edgecolor=C_VERT, lw=0.9, zorder=7))
        lab = name(v) if VSTYLE == "rc" else str(v % N + 1)
        ax.text(*xy(v, x0), rf"\textsf{{\textbf{{{lab}}}}}", ha="center", va="center",
                fontsize=VFS + (0 if VSTYLE == "rc" else 0.8), color=C_VERT if hollow else "white",
                zorder=8)

    def mat(M, c):
        rows = [" & ".join(str(int(x)) if x else r"\cdot" for x in r) for r in M]
        return (r"\textcolor{" + c + r"}{\left(\begin{array}{@{}c@{\;}c@{\;}c@{}}" + r"\\".join(rows)
                + r"\end{array}\right)}")
    xm = x0 + (N - 1) * DX + 0.17
    ax.text(xm, (Y_ROW + Y_COL) / 2 + 0.05, "$= " + mat(red, "R") + " + " + mat(blue, "B") + "$",
            ha="left", va="center", fontsize=MFS)
    ax.text(xm + 0.62, Y_ROW - 0.08,
            f"{np.count_nonzero(red)} + {np.count_nonzero(blue)} non-zero entries",
            ha="center", va="center", fontsize=SFS)
    ax.text(x0 + 1.33, 0.02, title, ha="center", va="bottom", fontsize=TFS)


fig = plt.figure(figsize=(FULL_W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, FULL_W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")
X_A, X_B = 0.15, FULL_W / 2 + 0.13
# where along a pair (i, j), 0-based, its step labels sit (0 = row-vertex, 1 = column-vertex): the
# three diagonal pairs are labelled away from the middle, where they cross the vertical pairs
LABEL_T = {(0, 1): 0.72, (1, 2): 0.72, (2, 0): 0.24}
draw_panel(ax, W_A, R_A, B_A, X_A, r"(a) $\mathrm{euler}\text{-}\mathrm{split}(D,1)$", LABEL_T)
draw_panel(ax, W_B, R_B, B_B, X_B, r"(b) $\mathrm{sparse}\text{-}\mathrm{euler}\text{-}\mathrm{split}(D,1)$",
           LABEL_T)

for ext in ("pdf", "png"):
    fig.savefig(os.path.join(str(PLOTS), f"euler_walk_example{os.environ.get('BVN_R7_SUFFIX', '')}.{ext}"),
                dpi=300)
plt.close(fig)
print("(a) euler           :", " ".join([name(W_A[0][0])] + [name(u) for _, u in W_A]),
      f"  nnz {np.count_nonzero(R_A)} + {np.count_nonzero(B_A)}")
print("(b) heuristic_ruined:", " ".join([name(W_B[0][0])] + [name(u) for _, u in W_B]),
      f"  nnz {np.count_nonzero(R_B)} + {np.count_nonzero(B_B)}")
print(f"figure {FULL_W:.2f} x {H:.2f} in ({H * 72.27:.0f} pt)")
