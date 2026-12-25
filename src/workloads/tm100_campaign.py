"""The three-workload campaign (tm_workload_experiment.py) on 100 matrices instead of 10, and GW Static
against WWFA at Radix B = 2 on the 1000 uniform matrices, each timed several times (Ofek, 2026-12-23).

Why: the times of run/fast_engines_2026_12/tm_workload contain stray values, 32 to 89 ms above the
others of their setup. They are full passes of Python's garbage collector inside the timed call:
tm_workload_experiment.py does not collect between the timed calls, as src/runner.py does
(free_between_runs). Here every timed call is preceded by the release of the previous result and a
gc.collect(), and the time the collector still takes inside a call is recorded in `gc_ms`.

Part "b2":  matrix i of the uniform workload (seed 42 + i, as src/runner.py), i = 0 .. 999, Radix B = 2.
            Each matrix is timed REPEATS times with each engine, back to back, and the engine that goes
            first alternates. Matrices 0-4 are warm-up, as in the main campaign.
Part "tm":  the regimes, generator and seed of tm_workload_experiment.py: one warm-up matrix, then 100,
            of which the first 10 are the ones of the earlier campaign (N and C must be equal).

Usage:   python -m src.workloads.tm100_campaign [b2|tm] [number of matrices]
Output:  <BVN_RUN_ROOT, default run/tm100_2026_12>/b2_repeats.csv, tm_workload/tm_results.csv and
         tm_summary.csv (the columns of the earlier campaign, and gc_ms). Rows are written after every
         matrix; a relaunch goes on after the last finished one.
The computer must be free for the whole run.
"""
from __future__ import annotations

import gc
import os
import sys
import time

import numpy as np
import pandas as pd

from src.algorithms.bvn import bvn_decomposition_timed
from src.algorithms.euler_splitting import decompose_euler_framework
from src.algorithms.radix_decomposition import decompose_radix
from src.utils.matrix_generator import generate_matrix
from src.utils.paths import REPO
from src.workloads.tm_workload_experiment import BASES, DEPTHS, ENGINES, REGIMES, make_matrix

ROOT = os.path.join(str(REPO), os.environ.get("BVN_RUN_ROOT", "run/tm100_2026_12"))
REPEATS = 5

_gc = {"start": 0.0, "ms": 0.0}


def _on_gc(phase, _info):
    if phase == "start":
        _gc["start"] = time.perf_counter()
    else:
        _gc["ms"] += (time.perf_counter() - _gc["start"]) * 1000


def timed(engine, config, M):
    """One timed decomposition on a clean heap. The result is freed when this function returns."""
    M = M.copy()
    gc.collect()
    _gc["ms"] = 0.0
    split_s, units = 0.0, 1
    if config == "BvN":
        comps, unit_s = bvn_decomposition_timed(M, matching_algorithm=engine)
    elif config.startswith("B"):
        comps, unit_s, units = decompose_radix(M, base=int(config[1:]), matching_method=engine)
    else:
        comps, split_s, unit_s, units = decompose_euler_framework(
            M, matching_method=engine, depth=int(config.split("d")[1]), split_method="heuristic_ruined")
    gc_ms = _gc["ms"]            # includes passes while the dense components are built, off the clock
    return dict(config=config, N=len(comps), C=float(sum(c.weight for c in comps)),
                runtime_ms=(split_s + unit_s) * 1000, split_ms=split_s * 1000,
                unit_ms=unit_s * 1000, units=units, gc_ms=gc_ms)


def append(rows, path):
    pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def part_b2(n_matrices):
    path = os.path.join(ROOT, "b2_repeats.csv")
    first = int(pd.read_csv(path).matrix.max()) + 1 if os.path.exists(path) else 0
    engines = ("heavy_static", "wwfa")
    warm = generate_matrix(n=256, k=256, max_weight=64, rng=np.random.default_rng(42))
    for e in engines:                                 # compiles the engines; not recorded
        for _ in range(3):
            timed(e, "B2", warm)
    for i in range(first, n_matrices):
        M = generate_matrix(n=256, k=256, max_weight=64, rng=np.random.default_rng(42 + i))
        rows = []
        for r in range(REPEATS):
            for e in (engines if (i + r) % 2 == 0 else engines[::-1]):
                rows.append(dict(matrix=i, repeat=r, engine=e, **timed(e, "B2", M)))
        append(rows, path)
        if (i + 1) % 50 == 0:
            print(f"{time.strftime('%H:%M:%S')} b2 matrix {i + 1}/{n_matrices}", flush=True)


def part_tm(n_matrices):
    out = os.path.join(ROOT, "tm_workload")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "tm_results.csv")
    old = pd.read_csv(path) if os.path.exists(path) else None
    configs = ["BvN"] + [f"B{b}" for b in BASES] + [f"Euler d{d}" for d in DEPTHS]
    engines = [e for e in ENGINES if e[1] != "wfa"]   # the paper compares WWFA, not WFA, here
    for regime, kind, knob in REGIMES:
        rng = np.random.default_rng(42)
        done = -1 if old is None or regime not in set(old.regime) \
            else int(old[old.regime == regime].matrix.max())
        warm = make_matrix(kind, knob, rng)
        if done + 1 < n_matrices:
            for _, e in engines:
                for c in configs:
                    timed(e, c, warm)
        for m in range(n_matrices):
            M = make_matrix(kind, knob, rng)          # always drawn, so a relaunch keeps the sequence
            if m <= done:
                continue
            S, density = int(M.sum(axis=1)[0]), float((M > 0).mean())
            rows = []
            for name, e in engines:
                for c in configs:
                    rec = timed(e, c, M)
                    gc_ms = rec.pop("gc_ms")
                    rec.update(regime=regime, knob=knob, matrix=m, engine=name, S=S, density=density,
                               C_over_S=rec["C"] / S, gc_ms=gc_ms)
                    rows.append(rec)
            append(rows, path)
            print(f"{time.strftime('%H:%M:%S')} tm [{regime}] matrix {m + 1}/{n_matrices}", flush=True)

    df = pd.read_csv(path)
    cols = ["S", "N", "C", "C_over_S", "runtime_ms", "split_ms", "unit_ms", "units", "density"]
    summary = df.groupby(["regime", "engine", "config"], sort=False)[cols].mean().reset_index()
    summary.to_csv(os.path.join(out, "tm_summary.csv"), index=False)


def main():
    part = sys.argv[1]
    os.makedirs(ROOT, exist_ok=True)
    gc.callbacks.append(_on_gc)
    if part == "b2":
        part_b2(int(sys.argv[2]) if len(sys.argv) > 2 else 1000)
    elif part == "tm":
        part_tm(int(sys.argv[2]) if len(sys.argv) > 2 else 100)
    else:
        raise SystemExit(f"unknown part {part!r}: b2 or tm")


if __name__ == "__main__":
    main()
