"""How sparse are Euler splitting's component matrices, with and without the same-direction heuristic?
(SAND contributions, Ofek 2026-11-29: the heuristic's effect, measured on the paper's matrices.)

Matrices: the paper's uniform workload, n = 256, k = 256, max weight 64, matrix i seeded 42 + i,
i = 5..104 (the 100 matrices after warm-up that every Euler campaign uses). Each matrix is split
recursively to depth 1..4, every component split again by the same method:
  plain   split_method="euler"            the alternating colouring, no heuristic
  sparse  split_method="heuristic_ruined" sparse Euler splitting, the four-tier rule of the paper
Recorded per matrix, method and depth: nnz(D) and, over the 2^d component matrices, the largest,
mean and total number of non-zero entries, plus a regularity check of every component.
No timing: this measures sparsity only, so it may run while the machine is in use.

Usage: python -m src.analyses.measure_euler_sparsity [first=5] [last=104]
Output: euler_exp/sparsity_2026_11/sparsity.csv and a printed summary.
"""
import sys
import time

import numpy as np
import pandas as pd

from src.utils.paths import REPO  # repository-relative paths
from src.algorithms.euler_splitting import euler_split_once
from src.utils.matrix_generator import generate_matrix

OUT = REPO / "euler_exp" / "sparsity_2026_11"
METHODS = {"plain": "euler", "sparse": "heuristic_ruined"}
DEPTHS = (1, 2, 3, 4)


def regular(M):
    return len(set(M.sum(1).tolist()) | set(M.sum(0).tolist())) == 1


def main():
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    last = int(sys.argv[2]) if len(sys.argv) > 2 else 104
    rows = []
    t0 = time.time()
    for i in range(first, last + 1):
        D = np.round(generate_matrix(n=256, k=256, max_weight=64.0,
                                     rng=np.random.default_rng(42 + i))).astype(np.int64)
        nnz_d = int(np.count_nonzero(D))
        for name, method in METHODS.items():
            leaves = [D]
            for d in range(1, max(DEPTHS) + 1):
                nxt = []
                for M in leaves:
                    r, b = euler_split_once(M.astype(float), split_method=method)
                    r, b = np.asarray(r).astype(np.int64), np.asarray(b).astype(np.int64)
                    assert np.array_equal(r + b, M), (i, name, d)
                    nxt += [r, b]
                leaves = nxt
                nnz = [int(np.count_nonzero(M)) for M in leaves]
                rows.append(dict(matrix=i, method=name, depth=d, nnz_D=nnz_d,
                                 nnz_max=max(nnz), nnz_mean=float(np.mean(nnz)), nnz_total=sum(nnz),
                                 all_regular=all(regular(M) for M in leaves)))
        print(f"matrix {i} done ({time.time() - t0:.0f} s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sparsity.csv", index=False)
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
