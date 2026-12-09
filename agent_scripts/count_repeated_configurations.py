"""How often a decomposition holds the same configuration more than once (Chen, 2026-12-05/06; changelog O25).

For every matrix of the paper's campaign (n = 256, k = 256, max_weight = 64, seed 42 + index,
as runner.py generates them) and every setup the paper reports, this rebuilds the decomposition
the campaign computed (same engines, same split, step strategy "min") and counts, per setup:

  N            configurations, as the campaign counted them (checked against its CSV)
  N_distinct   distinct configurations, i.e. N after merging repeats (their weights add, C unchanged)
  mult_k       number of distinct configurations that occur exactly k times (k >= 2)
  within_rep   repeats inside one plane's or one component matrix's own decomposition (expected 0)

A configuration is the matching itself (the set of (row, column) pairs), so two partial
matchings of different Radix planes count as the same only if they are equal as sets.

Setups: BvN on the whole matrix (depth 0); Radix, B = 2, 4, 8, 16; Euler splitting
(heuristic_ruined), depths 1-4. Engines: maximum (Hungarian), heavy (GW Dynamic),
heavy_static (GW Static), wfa, wwfa; Euler has no WFA campaign, so wfa is Radix only.

No timing is involved (the engines are deterministic), so matrices run in parallel.

    .venv\\Scripts\\python.exe agent_scripts\\count_repeated_configurations.py --first 5 --count 995 --out run/repeated_configurations_2026_12
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils.paths import REPO  # noqa: E402
from src.utils.matrix_generator import generate_matrix  # noqa: E402
from src.algorithms.bvn import _bvn_plan  # noqa: E402
from src.algorithms.radix_decomposition import extract_digit_planes, _plane_plan  # noqa: E402
from src.algorithms.euler_splitting import euler_split_once  # noqa: E402

N, K, MAXW, SEED = 256, 256, 64.0, 42
BASES = (2, 4, 8, 16)
DEPTHS = (1, 2, 3, 4)
RADIX_ENGINES = ("maximum", "heavy", "heavy_static", "wfa", "wwfa")
EULER_ENGINES = ("maximum", "heavy", "heavy_static", "wwfa")
# BVN_COUNT_NO_WFA=1: the paper's four engines only (2026-12-09 recount with the fast engines;
# an environment variable, since the worker processes re-import this module)
if os.environ.get("BVN_COUNT_NO_WFA") == "1":
    RADIX_ENGINES = EULER_ENGINES
SPLIT = "heuristic_ruined"


def _key(m, n):
    """A matching as a canonical bytes key: the column of each row, -1 where unmatched."""
    cols = np.full(n, -1, dtype=np.int16)
    if isinstance(m, tuple):
        cols[np.asarray(m[0], dtype=np.int64)] = np.asarray(m[1], dtype=np.int64)
    else:
        a = np.asarray(m, dtype=np.int64).reshape(-1, 2)
        cols[a[:, 0]] = a[:, 1]
    return cols.tobytes()


def _keys(weights, matches, n, skip_below=None):
    return [_key(m, n) for w, m in zip(weights, matches)
            if skip_below is None or w > skip_below]


def _summary(groups):
    """groups: one key list per plane / component matrix."""
    allk = [k for g in groups for k in g]
    within = sum(len(g) - len(set(g)) for g in groups)
    c = Counter(allk)
    mult = Counter(v for v in c.values() if v >= 2)
    return len(allk), len(c), within, mult


def one_matrix(index):
    rng = np.random.default_rng(SEED + index)
    D = generate_matrix(n=N, k=K, max_weight=MAXW, rng=rng, float_weights=False, unit_weight=1.0)
    n = D.shape[0]
    rows = []

    def add(method, engine, param, groups):
        tot, dist, within, mult = _summary(groups)
        rows.append(dict(matrix_index=index, method=method, engine=engine, param=param,
                         N=tot, N_distinct=dist, within_rep=within,
                         mult=";".join(f"{k}:{v}" for k, v in sorted(mult.items()))))

    for eng in RADIX_ENGINES:                       # BvN on the whole matrix (depth 0)
        w, m = _bvn_plan(D, eng, None, "min")
        add("bvn", eng, 0, [_keys(w, m, n, skip_below=1e-12)])

    for eng in RADIX_ENGINES:                       # Radix
        for B in BASES:
            groups = []
            for _unit, plane in extract_digit_planes(D, B):
                w, m = _plane_plan(plane, 0, eng)
                groups.append(_keys(w, m, n))
            add("radix", eng, B, groups)

    Dint = np.round(D).astype(np.int64)             # Euler: split once per depth, reuse the levels
    levels = [[Dint]]
    for _ in range(max(DEPTHS)):
        nxt = []
        for leaf in levels[-1]:
            if int(leaf.sum(axis=1).max()) <= 1:
                nxt.append(leaf)
            else:
                nxt.extend(euler_split_once(leaf, split_method=SPLIT))
        levels.append(nxt)
    for eng in EULER_ENGINES:
        for d in DEPTHS:
            groups = []
            for leaf in levels[d]:
                if not np.any(leaf > 0):
                    continue
                w, m = _bvn_plan(leaf.astype(np.float64), eng, None, "min")
                # _leaf_bvn materialises the JIT engines without a skip and Hungarian with 1e-12
                groups.append(_keys(w, m, n, skip_below=1e-12 if eng == "maximum" else None))
            add("euler", eng, d, groups)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=5)
    ap.add_argument("--count", type=int, default=995)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--out", default="run/repeated_configurations_2026_12")
    a = ap.parse_args()
    out = os.path.join(str(REPO), a.out)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "per_matrix.csv")
    done = set()
    if os.path.exists(path):
        with open(path, newline="") as f:
            done = {int(r["matrix_index"]) for r in csv.DictReader(f)}
    todo = [i for i in range(a.first, a.first + a.count) if i not in done]
    fields = ["matrix_index", "method", "engine", "param", "N", "N_distinct", "within_rep", "mult"]
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f, ProcessPoolExecutor(a.workers) as ex:
        wr = csv.DictWriter(f, fieldnames=fields)
        if new:
            wr.writeheader()
        futs = {ex.submit(one_matrix, i): i for i in todo}
        for j, fu in enumerate(as_completed(futs), 1):
            wr.writerows(fu.result())
            f.flush()
            if j % 10 == 0 or j == len(todo):
                print(f"{j}/{len(todo)} matrices", flush=True)


if __name__ == "__main__":
    main()
