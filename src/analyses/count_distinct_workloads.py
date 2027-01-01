"""N with repeated configurations merged, on the traffic-model and MoE n = 256 workloads (2026-12-09).

Chen (note on Proposition 3, 2026-12-09): take the union of the component decompositions as a set,
so a configuration that occurs more than once is used once with its weights added; C is unchanged
and N can only fall. count_repeated_configurations.py does this for the paper's main campaign; this
script does it for the two other workloads whose N the paper reports:

  traffic model   tm_workload_experiment.py: 3 regimes x 10 matrices (after the discarded warm-up),
                  BvN, Radix B = 16, 8, 4, 2, Euler depths 1-4 (Table 3)
  MoE, n = 256    moe256_campaign.py: 12 traces x 3 samples, BvN and Radix B = 16, 8, 4, 2 (Table 4)

for the paper's four engines, rebuilding every decomposition with the same calls as the campaigns
(no timing is used, so matrices run in parallel). A configuration is its set of (row, column)
pairs; partial matchings count as the same only if they are equal sets.

    .venv\\Scripts\\python.exe -m src.analyses.count_distinct_workloads --workers 20
Output: run/distinct_configurations_2026_12/workloads_per_matrix.csv
The thesis's 108 MoE matrices (moe256_clean_campaign.py), MoE only: add --moe-samples 9, which writes
run/moe108_2026_12/moe256/distinct_per_matrix.csv.
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from src.utils.paths import REPO  # noqa: E402
from src.algorithms.bvn import _bvn_plan  # noqa: E402
from src.algorithms.radix_decomposition import extract_digit_planes, _plane_plan  # noqa: E402
from src.algorithms.euler_splitting import euler_split_once  # noqa: E402
from src.analyses import count_repeated_configurations as crc  # noqa: E402  (its _keys and _summary)
from src.workloads import tm_workload_experiment as tm  # noqa: E402
from src.workloads import moe256_campaign as mc  # noqa: E402
from src.utils.moe_trace import load_all  # noqa: E402

ENGINES = [("Hungarian", "maximum"), ("GW Dynamic", "heavy"), ("GW Static", "heavy_static"),
           ("WWFA", "wwfa")]
BASES = (16, 8, 4, 2)
DEPTHS = (1, 2, 3, 4)


def _all_setups(M, ek, euler):
    """(config, N, N_distinct, largest multiplicity) per setup. Built from the engines' plans
    (index lists), as count_repeated_configurations.py does: materialising every configuration
    as an n x n matrix ran out of memory on the MoE matrices (2026-12-09, N up to 21,000)."""
    n = M.shape[0]
    out = []

    def add(cfg, groups):
        tot, dist, _within, mult = crc._summary(groups)
        out.append((cfg, tot, dist, max(mult) if mult else 1))

    w, m = _bvn_plan(M, ek, None, "min")
    add("BvN", [crc._keys(w, m, n, skip_below=1e-12)])
    for b in BASES:
        groups = []
        for _unit, plane in extract_digit_planes(M, b):
            w, m = _plane_plan(plane, 0, ek)
            groups.append(crc._keys(w, m, n))
        add(f"B{b}", groups)
    if euler:
        levels = [[np.round(M).astype(np.int64)]]
        for _ in range(max(DEPTHS)):
            nxt = []
            for leaf in levels[-1]:
                if int(leaf.sum(axis=1).max()) <= 1:
                    nxt.append(leaf)
                else:
                    nxt.extend(euler_split_once(leaf, split_method="heuristic_ruined"))
            levels.append(nxt)
        for d in DEPTHS:
            groups = []
            for leaf in levels[d]:
                if not np.any(leaf > 0):
                    continue
                w, m = _bvn_plan(leaf.astype(np.float64), ek, None, "min")
                groups.append(crc._keys(w, m, n, skip_below=1e-12 if ek == "maximum" else None))
            add(f"Euler d{d}", groups)
    return out


def tm_job(regime_idx, m):
    regime, kind, knob = tm.REGIMES[regime_idx]
    rng = np.random.default_rng(42)
    tm.make_matrix(kind, knob, rng)                 # the discarded warm-up matrix
    for _ in range(m + 1):
        M = tm.make_matrix(kind, knob, rng)
    rows = []
    for name, ek in ENGINES:
        for cfg, N, Nd, mx in _all_setups(M.astype(np.float64), ek, euler=True):
            rows.append(dict(workload="traffic model", regime=regime, matrix=m, engine=name,
                             config=cfg, N=N, N_distinct=Nd, max_mult=mx))
    return rows


def moe_job(i, s):
    t = load_all(mc.mt.TRACES)[i]
    M = mc.matrix_for(i, s, t)
    regime = "MoE mmlu" if "mmlu" in t.dataset else "MoE throughput"
    rows = []
    for name, ek in ENGINES:
        for cfg, N, Nd, mx in _all_setups(M, ek, euler=False):
            rows.append(dict(workload="MoE n=256", regime=regime, matrix=f"{t.label} / {s}",
                             engine=name, config=cfg, N=N, N_distinct=Nd, max_mult=mx))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--moe-samples", type=int, default=0, help="only the MoE matrices, this many per trace")
    a = ap.parse_args()
    out = os.path.join(str(REPO), "run", "distinct_configurations_2026_12", "workloads_per_matrix.csv")
    if a.moe_samples:
        out = os.path.join(str(REPO), "run", "moe108_2026_12", "moe256", "distinct_per_matrix.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    n_traces = len(load_all(mc.mt.TRACES))
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [] if a.moe_samples else \
            [ex.submit(tm_job, r, m) for r in range(len(tm.REGIMES)) for m in range(tm.N_MATRICES)]
        futs += [ex.submit(moe_job, i, s) for i in range(n_traces) for s in range(a.moe_samples or mc.SAMPLES)]
        for j, fu in enumerate(as_completed(futs), 1):
            rows.extend(fu.result())
            print(f"{j}/{len(futs)} matrices", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
