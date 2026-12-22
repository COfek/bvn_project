"""Test vectors for gws.c: Euler depth-4 component matrices of a paper demand matrix, decomposed by GW Static.

Run from the repository root:
    .venv\\Scripts\\python -m hls.gws.gen_vectors MATRIX DEPTH COUNT OUT
Matrix i is the campaigns' generate_matrix(256, 256, 64, default_rng(42 + i)); it is split DEPTH
times by sparse Euler splitting (euler_split_once, "heuristic_ruined", the paper's four tiers), and
the first COUNT component matrices are written. Each is decomposed by
  * ref: GW Static exactly as _jit_decompose_sorted_static, but with a stable sort (ties in row-major
    order, as the merge sort of gws.c); this is what gws.c must reproduce;
  * the engine itself (numba's argsort, tie order not fixed), for its K and cycle length only.
Format per component:  n m K / m lines "row col value" / K lines "weight col_0 ... col_{n-1}".
"""
import sys

import numpy as np

from src.algorithms.euler_splitting import euler_split_once
from src.algorithms.sorted_array_matching import _augment_sparse, _build_adj, _jit_decompose_sorted_static
from src.utils.matrix_generator import generate_matrix


def ref_static(M):
    """GW Static with a stable sort; returns (weights, perms) with perms[k][r] = column or -1."""
    M = M.astype(np.float64).copy()
    n = M.shape[0]
    rows, cols = np.nonzero(M > 1e-9)
    vals = M[rows, cols]
    order = np.argsort(-vals, kind="stable")
    s_rows, s_cols = rows[order].astype(np.int64), cols[order].astype(np.int64)
    adj_cols, adj_start, adj_len = _build_adj(rows, cols, n)
    bfs_queue = np.empty(n, dtype=np.int64)
    visited_from = np.empty(n, dtype=np.int64)
    visit_stamp = np.zeros(n, dtype=np.int64)
    stamp = 0
    weights, perms = [], []
    while True:
        r2c = np.full(n, -1, dtype=np.int64)
        c2r = np.full(n, -1, dtype=np.int64)
        keep = M[s_rows, s_cols] > 1e-9
        s_rows, s_cols = s_rows[keep], s_cols[keep]
        found = 0
        for r, c in zip(s_rows, s_cols):
            if r2c[r] == -1 and c2r[c] == -1:
                r2c[r], c2r[c] = c, r
                found += 1
        if found == 0:
            break
        stamp = _augment_sparse(M, n, 1e-9, r2c, c2r, adj_cols, adj_start, adj_len,
                                bfs_queue, visited_from, visit_stamp, stamp)
        matched = [r for r in range(n) if r2c[r] != -1]
        step = min(M[r, r2c[r]] for r in matched)
        if step <= 1e-9:
            break
        for r in matched:
            M[r, r2c[r]] = max(0.0, M[r, r2c[r]] - step)
        weights.append(int(round(step)))
        perms.append([int(x) for x in r2c])
    return weights, perms


def components(i, depth):
    D = generate_matrix(n=256, k=256, max_weight=64, rng=np.random.default_rng(42 + i))
    leaves = [np.round(D).astype(np.int64)]
    for _ in range(depth):
        leaves = [h for lf in leaves for h in euler_split_once(lf, split_method="heuristic_ruined")]
    return D, leaves


def main():
    i, depth, count, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    D, leaves = components(i, depth)
    m0 = int((D > 0).sum())
    with open(out, "w") as f:
        for q, C in enumerate(leaves[:count]):
            n = C.shape[0]
            rows, cols = np.nonzero(C)
            w, p = ref_static(C)
            ew, _ = _jit_decompose_sorted_static(C.astype(np.float64).copy(), 0, 1e-9)
            S = int(C.sum(axis=1)[0])
            print(f"matrix {i} depth {depth} component {q}: S {S}, non-zeros {len(rows)} ({100 * len(rows) / m0:.1f}% of D), "
                  f"ref K {len(w)} C {sum(w)} | engine K {len(ew)} C {int(round(sum(ew)))}")
            f.write(f"{n} {len(rows)} {len(w)}\n")
            for r, c in zip(rows, cols):
                f.write(f"{r} {c} {C[r, c]}\n")
            for wk, pk in zip(w, p):
                f.write(f"{wk} " + " ".join(str(x if x >= 0 else 65535) for x in pk) + "\n")


if __name__ == "__main__":
    main()
