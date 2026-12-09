"""WWFA's wrapped diagonals on the demand matrix of Figure 1 (fig_splitting_paper.py).

Each cell is shaded by the step at which WWFA's first configuration reads it: the wrapped
diagonal d = (j - i) mod n is read at step d + 1, so step 1 (diagonal 0) is the lightest and
step n the darkest. The cell's demand is printed on it, a dot for zero.

Output: <PLOTS>/wwfa_diagonals.{pdf,png}
"""
from __future__ import annotations
from _paths import PLOTS, REPO  # repository-relative paths

import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

sys.path.insert(0, str(REPO))
from src.utils.matrix_generator import generate_matrix  # noqa: E402

N = 6
# the matrix of Figure 1, drawn exactly as fig_splitting_paper.py draws it
D = generate_matrix(N, k=N, max_weight=4.0, rng=np.random.default_rng(40)).astype(np.int64)

i, j = np.indices(D.shape)
step = (j - i) % N                       # 0-based: read at step step+1
cmap = ListedColormap(plt.get_cmap("Blues")(np.linspace(0.12, 0.95, N)))

fig, ax = plt.subplots(figsize=(2.6, 2.6))
ax.imshow(step, cmap=cmap, vmin=-0.5, vmax=N - 0.5, aspect="equal")
for r in range(N):
    for c in range(N):
        v = D[r, c]
        dark = step[r, c] >= N // 2
        ax.text(c, r, str(v) if v else "·", ha="center", va="center", fontsize=9,
                color="white" if dark else "black")
ax.set_xticks(range(N)); ax.set_yticks(range(N))
ax.set_xticklabels([f"{c}" for c in range(N)], fontsize=6.5)
ax.set_yticklabels([f"{r}" for r in range(N)], fontsize=6.5)
ax.set_xlabel("output", fontsize=7, labelpad=2); ax.set_ylabel("input", fontsize=7, labelpad=2)
ax.xaxis.set_label_position("top"); ax.xaxis.tick_top()
ax.tick_params(length=0, pad=2)
for k in range(N + 1):
    ax.axhline(k - 0.5, color="white", lw=1.2); ax.axvline(k - 0.5, color="white", lw=1.2)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-0.5, N - 0.5))
cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04, ticks=range(N))
cb.ax.set_yticklabels([f"step {s + 1}" for s in range(N)], fontsize=6.5)
cb.ax.tick_params(length=0)
cb.outline.set_visible(False)
fig.tight_layout(pad=0.2)
os.makedirs(str(PLOTS), exist_ok=True)
for e in ("pdf", "png"):
    fig.savefig(os.path.join(str(PLOTS), f"wwfa_diagonals.{e}"), dpi=250, bbox_inches="tight")
print("saved wwfa_diagonals")
