"""How sparse are Euler splitting's component matrices, with and without the same-direction heuristic?
(SAND contributions, Ofek 2026-11-29: the heuristic's effect, measured on the paper's matrices.)

Matrices: the paper's uniform workload, n = 256, k = 256, max weight 64, matrix i seeded 42 + i.
The first run (2026-11-29) took i = 5..104, the 100 matrices after warm-up that every Euler campaign
uses. Chen (2026-12-09) asked why 100 when the campaigns use 995, so the default is now i = 5..999.
Each matrix is split recursively to depth 1..4, every component split again by the same method:
  plain   split_method="euler"            the alternating colouring of the Euler circuit the code
                                          builds; its walk always takes a vertex's first remaining
                                          neighbour, so it ignores the colouring but is not random
  sparse  split_method="heuristic_ruined" sparse Euler splitting, the four-tier rule of the paper
  random  random_split below              a random walk (Chen 2026-12-09, "random?"): from each
                                          vertex it takes an uncoloured edge uniformly at random;
                                          a walk ends where it started, the next starts at a row
                                          with uncoloured edges; red = row->col, blue = col->row
Recorded per matrix, method and depth: nnz(D) and, over the 2^d component matrices, the largest,
mean and total number of non-zero entries, plus a regularity check of every component.
No timing: this measures sparsity only, so it may run while the machine is in use.

Usage: python -m src.analyses.measure_euler_sparsity [first=5] [last=999] [out=sparsity_2026_12]
                                                     [workers=16]
Output: euler_exp/<out>/sparsity.csv and a printed summary.
"""
import sys
import time
from multiprocessing import Pool

import numba
import numpy as np
import pandas as pd

from src.utils.paths import REPO  # repository-relative paths
from src.algorithms.euler_splitting import euler_split_once, _extract_one_perm
from src.utils.matrix_generator import generate_matrix

METHODS = {"plain": "euler", "sparse": "heuristic_ruined", "random": None}
DEPTHS = (1, 2, 3, 4)


def regular(M):
    return len(set(M.sum(1).tolist()) | set(M.sum(0).tolist())) == 1


@numba.njit(cache=True)
def _random_walks(R, seed):
    """Colour every edge of the even-regular multigraph of R by a random walk; R is consumed."""
    np.random.seed(seed)
    n = R.shape[0]
    red = np.zeros((n, n), dtype=np.int64)
    blue = np.zeros((n, n), dtype=np.int64)
    rs = R.sum(axis=1).copy()
    cs = R.sum(axis=0).copy()
    for start in range(n):
        while rs[start] > 0:
            i = start
            while rs[i] > 0:                       # at a row-vertex: leave red
                t = np.random.randint(rs[i])
                j = 0
                while t >= R[i, j]:
                    t -= R[i, j]
                    j += 1
                R[i, j] -= 1; rs[i] -= 1; cs[j] -= 1; red[i, j] += 1
                t = np.random.randint(cs[j])          # at a column-vertex: leave blue
                i = 0
                while t >= R[i, j]:
                    t -= R[i, j]
                    i += 1
                R[i, j] -= 1; rs[i] -= 1; cs[j] -= 1; blue[i, j] += 1
            assert i == start                      # even degrees: a walk ends where it started
    return red, blue


def random_split(M, seed):
    M = M.astype(np.int64)
    extra = None
    if int(M.sum(1).max()) % 2 == 1:               # as euler_split_once: odd S, one matching to red
        extra, M = _extract_one_perm(M)
    red, blue = _random_walks(M.copy(), seed)
    if extra is not None:
        red = red + extra
    return red, blue


def one_matrix(i):
    D = np.round(generate_matrix(n=256, k=256, max_weight=64.0,
                                 rng=np.random.default_rng(42 + i))).astype(np.int64)
    nnz_d = int(np.count_nonzero(D))
    rows = []
    for name, method in METHODS.items():
        leaves, s = [D], 0
        for d in range(1, max(DEPTHS) + 1):
            nxt = []
            for M in leaves:
                if method is None:
                    s += 1
                    r, b = random_split(M, seed=1_000_003 * i + s)
                else:
                    r, b = euler_split_once(M.astype(float), split_method=method)
                r, b = np.asarray(r).astype(np.int64), np.asarray(b).astype(np.int64)
                assert np.array_equal(r + b, M), (i, name, d)
                nxt += [r, b]
            leaves = nxt
            nnz = [int(np.count_nonzero(M)) for M in leaves]
            rows.append(dict(matrix=i, method=name, depth=d, nnz_D=nnz_d,
                             nnz_max=max(nnz), nnz_mean=float(np.mean(nnz)), nnz_total=sum(nnz),
                             all_regular=all(regular(M) for M in leaves)))
    return rows


def main():
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    last = int(sys.argv[2]) if len(sys.argv) > 2 else 999
    out = REPO / "euler_exp" / (sys.argv[3] if len(sys.argv) > 3 else "sparsity_2026_12")
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    t0, rows = time.time(), []
    with Pool(workers) as pool:
        for k, r in enumerate(pool.imap_unordered(one_matrix, range(first, last + 1)), 1):
            rows += r
            if k % 50 == 0:
                print(f"{k} matrices done ({time.time() - t0:.0f} s)", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).sort_values(["matrix", "method", "depth"])
    df.to_csv(out / "sparsity.csv", index=False)
    df["max_frac"] = df.nnz_max / df.nnz_D
    df["mean_frac"] = df.nnz_mean / df.nnz_D
    df["total_frac"] = df.nnz_total / df.nnz_D
    print(f"\n{df.matrix.nunique()} matrices, mean nnz(D) = {df.nnz_D.mean():.0f}; "
          f"every component regular: {bool(df.all_regular.all())}")
    print("largest component's non-zeros as a share of nnz(D) (mean over matrices), and the total:")
    s = df.groupby(["depth", "method"])[["max_frac", "mean_frac", "total_frac"]].mean().unstack()
    print((100 * s).round(1).to_string())


if __name__ == "__main__":
    main()
