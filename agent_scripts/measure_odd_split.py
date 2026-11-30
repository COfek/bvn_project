"""What does the perfect matching taken out at an odd S cost inside Euler splitting?
(SAND review of 2026-11-29, question 2: "S = 8211 is odd. Which algorithm extracts the perfect matching
at odd levels, what does it cost, and is that cost included in T_split?")

euler_split_once (src/algorithms/euler_splitting.py) handles an odd S by first taking one perfect
matching out with sorted_array_matching (the GW Dynamic matcher), then splitting the even rest with the
same-direction heuristic, and adding the matching back to the red half. Both parts are inside the timed
split of every campaign. This script times the two parts separately, for every split the recursion
makes at depths 1..4, so the matching's share of the split time can be quoted.

Matrices: the paper's uniform workload, n = 256, k = 256, max weight 64, matrix i seeded 42 + i,
i = 0..104; matrices 0..4 are warm-up (JIT compilation) and are dropped from the summary.
Timed: needs an idle machine.

Usage: python agent_scripts/measure_odd_split.py [first=0] [last=104]
Output: euler_exp/odd_split_2026_11/odd_split.csv and a printed summary.
"""
import sys
import time

import numpy as np
import pandas as pd

from _paths import REPO  # repository-relative paths
from src.algorithms.euler_splitting import _euler_split_heuristic_fast, _extract_one_perm
from src.utils.matrix_generator import generate_matrix

OUT = REPO / "euler_exp" / "odd_split_2026_11"
DEPTH = 4
WARMUP = 5


def split_timed(M):
    """euler_split_once(M, 'heuristic_ruined'), with its two parts timed apart."""
    S = int(M.sum(axis=1).max())
    t_match = 0.0
    perm = None
    if S % 2 == 1:
        t = time.perf_counter()
        perm, M = _extract_one_perm(M)
        t_match = time.perf_counter() - t
    t = time.perf_counter()
    red, blue = _euler_split_heuristic_fast(M, ruined_tier=1)
    t_split = time.perf_counter() - t
    if perm is not None:
        red = red + perm
    return np.asarray(red, dtype=np.int64), np.asarray(blue, dtype=np.int64), S, t_match, t_split


def main():
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    last = int(sys.argv[2]) if len(sys.argv) > 2 else 104
    rows = []
    t0 = time.time()
    for i in range(first, last + 1):
        D = np.round(generate_matrix(n=256, k=256, max_weight=64.0,
                                     rng=np.random.default_rng(42 + i))).astype(np.int64)
        leaves = [D]
        for d in range(1, DEPTH + 1):
            nxt = []
            for c, M in enumerate(leaves):
                r, b, S, tm, ts = split_timed(M)
                assert np.array_equal(r + b, M), (i, d, c)
                rows.append(dict(matrix=i, level=d, component=c, S=S, odd=S % 2 == 1,
                                 t_match_ms=1e3 * tm, t_euler_ms=1e3 * ts))
                nxt += [r, b]
            leaves = nxt
        print(f"matrix {i} done ({time.time() - t0:.0f} s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "odd_split.csv", index=False)

    df = df[df.matrix >= WARMUP]
    df["t_ms"] = df.t_match_ms + df.t_euler_ms
    print(f"\n{df.matrix.nunique()} matrices (after {WARMUP} warm-up); S of D: "
          f"{df[df.level == 1].S.min()}..{df[df.level == 1].S.max()}, "
          f"odd for {int(df[df.level == 1].odd.sum())} of them")
    g = df.groupby("level").agg(splits=("t_ms", "size"), odd_share=("odd", "mean"),
                                match_ms=("t_match_ms", "mean"), euler_ms=("t_euler_ms", "mean"))
    odd = df[df.odd].groupby("level")[["t_match_ms", "t_euler_ms"]].mean()
    g["match_ms_when_odd"] = odd.t_match_ms
    g["euler_ms_when_odd"] = odd.t_euler_ms
    g["match_share_of_split_when_odd"] = odd.t_match_ms / (odd.t_match_ms + odd.t_euler_ms)
    print(g.round(3).to_string())
    # the campaigns' T_split sums, over levels, each level's slowest split
    per = df.groupby(["matrix", "level"]).t_ms.max().groupby("matrix").sum()
    per_m = df.groupby(["matrix", "level"]).apply(
        lambda x: x.loc[x.t_ms.idxmax(), "t_match_ms"]).groupby("matrix").sum()
    print(f"\nT_split at depth {DEPTH} (sum over levels of the slowest split): mean {per.mean():.1f} ms, "
          f"of which the odd-S matchings {per_m.mean():.1f} ms ({100 * (per_m / per).mean():.1f}%)")


if __name__ == "__main__":
    main()
