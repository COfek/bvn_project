"""What the demonstrations share: checking a typed matrix, the sorts the kernels use, the examples."""
from __future__ import annotations

import numpy as np
from numba import njit

MAX_N = 8
MAX_ENTRY = 99

# The paper's Figure 2 (src/plotting/paper/fig_euler_walk_example.py): n = 3, S = 4.
FIGURE2 = [[2, 2, 0], [0, 2, 2], [2, 0, 2]]
# 4 x 4, S = 6, chosen (tests/test_demos.py checks it) so that the heuristic split uses all four
# tiers: consistent, empty, non consistent and opposite.
EULER_4x4 = [[3, 1, 0, 2], [1, 3, 2, 0], [0, 2, 1, 3], [2, 0, 3, 1]]
# 4 x 4, k = 14, for the matching engines, found by a search (tests/test_demos.py checks it): the four
# engines give four different N (WFA 7, WWFA 9, GW Dynamic 6, GW Static 5), GW repairs a row along a
# path, and GW Static drops drained entries.
ENGINES_4x4 = [[9, 1, 4, 0], [1, 7, 3, 3], [4, 3, 3, 4], [0, 3, 4, 7]]
# found by search (2026-12-10): with GW Dynamic, Unsplit has the shortest cycle (N 10, cycle 40) and
# Radix 16 the fewest permutations (N 9, cycle 56), so the best schedule changes at delta = 16
SCHEDULE_4x4 = [[13, 9, 5, 13], [15, 5, 16, 4], [5, 21, 5, 9], [7, 5, 14, 14]]
MAX_EDGES = 256          # the Euler page: at most 256 unit edges, so the walk stays watchable


@njit(cache=False)
def argsort_quick(a):
    """np.argsort as compiled by Numba (its default kind): the order the kernels get, ties included."""
    return np.argsort(a)


@njit(cache=False)
def argsort_merge(a):
    return np.argsort(a, kind="mergesort")


def check_matrix(m, even: bool = False) -> np.ndarray:
    """A typed matrix as int64, or ValueError saying what is wrong with it."""
    if isinstance(m, (list, tuple)) and any(not isinstance(r, (list, tuple)) or len(r) != len(m) for r in m):
        raise ValueError("The matrix must be square: as many numbers in every row as there are rows.")
    try:
        a = np.array(m, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("The matrix must be rows of whole numbers.")
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("The matrix must be square.")
    n = a.shape[0]
    if not 2 <= n <= MAX_N:
        raise ValueError(f"Use 2 to {MAX_N} rows, so the picture stays readable.")
    if np.any(a < 0) or np.any(a != np.round(a)) or np.any(a > MAX_ENTRY):
        raise ValueError(f"Entries must be whole numbers from 0 to {MAX_ENTRY}.")
    a = a.astype(np.int64)
    sums = set(a.sum(axis=1).tolist()) | set(a.sum(axis=0).tolist())
    if len(sums) != 1:
        raise ValueError("Every row and every column must have the same sum (the matrix is k-regular).")
    k = sums.pop()
    if k == 0:
        raise ValueError("The matrix is all zeros.")
    if even and k * n > MAX_EDGES:
        raise ValueError(f"The matrix has {k * n} unit edges; the walk is shown for at most {MAX_EDGES}.")
    if even and k % 2:
        raise ValueError(f"The rows sum to {k}, an odd number: one Euler split needs an even sum.")
    return a
