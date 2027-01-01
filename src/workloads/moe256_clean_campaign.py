"""The MoE campaign at n = 256 (moe256_campaign.py) with every timed call on a collected heap, and nine
matrices per trace instead of three (Ofek, 2026-12-27).

Why: moe256_campaign.py does not free the previous result and collect between the timed calls, so some of
its times are stray values, up to 3.4 times the others of their trace, engine and base. The same was found
and fixed for the synthetic workloads (tm100_campaign.py). `gc_ms` records the time the collector still
takes inside a call.

The matrices are moe256_campaign.matrix_for(trace, sample): samples 0-2 are the 36 matrices of the earlier
campaign, so their N, C and S must be equal to it. The run goes sample by sample over the twelve traces,
so the first 36 matrices are those. No reconstruction check is skipped: it runs off the clock.

Usage:   python -m src.workloads.moe256_clean_campaign [samples per trace, default 9]
Output:  <BVN_RUN_ROOT, default run/moe108_2026_12>/moe256/moe256_results.csv (the columns of the earlier
         campaign, and gc_ms) and moe256_summary.csv. Rows are written after every matrix; a relaunch
         goes on after the last finished one. The computer must be free for the whole run.
"""
from __future__ import annotations

import gc
import os
import sys
import time

import numpy as np
import pandas as pd

from src.algorithms.bvn import bvn_decomposition_timed
from src.algorithms.radix_decomposition import decompose_radix
from src.utils.moe_trace import load_all, upsample
from src.utils.paths import REPO
from src.workloads import moe256_campaign as mc
from src.workloads import moe_trace_experiment as mt
from src.workloads import tm100_campaign as tc

OUTDIR = os.path.join(str(REPO), os.environ.get("BVN_RUN_ROOT", "run/moe108_2026_12"), "moe256")
OUT = os.path.join(OUTDIR, "moe256_results.csv")
CONFIGS = ["BvN"] + [f"B{b}" for b in mt.BASES]
EARLIER = os.path.join(str(REPO), "run/fast_engines_2026_12/moe256/moe256_results.csv")


def run_one(D, engine, config):
    """One timed decomposition on a clean heap; the result is checked and freed before returning."""
    A = D.copy()
    gc.collect()
    tc._gc["ms"] = 0.0
    if config == "BvN":
        comps, seconds = bvn_decomposition_timed(A, matching_algorithm=engine)
        units = 1
    else:
        comps, seconds, units = decompose_radix(A, base=int(config[1:]), matching_method=engine)
    gc_ms = tc._gc["ms"]
    recon, full, buf = np.zeros_like(D), 0, np.empty_like(D)
    for c in comps:
        m = np.multiply(c.permutation, c.weight, out=buf) if config == "BvN" else c.matrix     # as moe_trace_experiment.run_all
        recon += m
        full += int(np.count_nonzero(m) == D.shape[0])
    return dict(config=config, N=len(comps), C=float(sum(c.weight for c in comps)), runtime_ms=seconds * 1000,
                split_ms=0.0, unit_ms=seconds * 1000, units=units, full_perms=full,
                recon_err=float(np.abs(recon - D).max()), gc_ms=gc_ms)


def main():
    samples = int(sys.argv[1]) if len(sys.argv) > 1 else 9
    os.makedirs(OUTDIR, exist_ok=True)
    gc.callbacks.append(tc._on_gc)
    traces = load_all(mt.TRACES)
    done = set()
    if os.path.exists(OUT):
        prev = pd.read_csv(OUT)
        done = set(zip(prev.trace_idx, prev["sample"]))
    earlier = pd.read_csv(EARLIER).set_index(["trace_idx", "sample", "engine", "config"])[["N", "C", "S"]]
    warm = upsample(traces[0].matrix, mc.FACTOR, np.random.default_rng(999_999)).astype(np.float64)
    for _, ek in mt.ENGINES:                             # compiles the engines; not recorded
        for c in CONFIGS:
            run_one(warm, ek, c)
    jobs = [(i, s) for s in range(samples) for i in range(len(traces))]
    t_all = time.time()
    for k, (i, s) in enumerate(jobs):
        if (i, s) in done:
            continue
        t, D = traces[i], mc.matrix_for(i, s, traces[i])
        S = mt.lower_bound_S(D)
        rows = []
        for name, ek in mt.ENGINES:
            for c in CONFIGS:
                r = run_one(D, ek, c)
                if r["recon_err"] != 0:
                    raise SystemExit(f"reconstruction error {r['recon_err']} at {t.label} {s} {name} {c}")
                if s < 3 and tuple(earlier.loc[(i, s, name, c)]) != (r["N"], r["C"], S):
                    raise SystemExit(f"N, C or S differs from the earlier campaign at {t.label} {s} {name} {c}")
                rows.append(dict(r, regime="MoE mmlu" if "mmlu" in t.dataset else "MoE throughput",
                                 trace=t.label, trace_idx=i, sample=s, engine=name, S=S, n=D.shape[0],
                                 density=float((D > 0).mean()), col_skew=float(D.sum(0).max() / D.sum(0).min()),
                                 C_over_S=r["C"] / S))
        pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
        print(f"{time.strftime('%H:%M:%S')} [{k + 1}/{len(jobs)}] {t.label} sample {s}, "
              f"{(time.time() - t_all) / 60:.1f} min", flush=True)
    df = pd.read_csv(OUT)
    (df.groupby(["regime", "engine", "config"], sort=False)
       [["S", "N", "C", "C_over_S", "runtime_ms", "units"]].mean().reset_index()
       .to_csv(os.path.join(OUTDIR, "moe256_summary.csv"), index=False))


if __name__ == "__main__":
    main()
