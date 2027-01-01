"""GW Static and GW Dynamic with and without the Augment repair, in all nine setups: unsplit, Radix B = 2, 4, 8, 16
and Euler depth 1 to 4 (Ofek, 2027-01-01: "what if we ran the greedy engines without the augment? would their N and
C just go crazy? schedule a run for tonight that tests this fully").

Without Augment an engine returns the matching of its sweep as it is, so a configuration may leave rows idle and the
engine is weak. The Euler split itself does not change: when S is odd it still removes a perfect matching.

Matrices: the thesis's 995 (n = 256, k = 256, max weight 64, matrix i seeded 42 + i, i = 5..999). Every component
matrix is timed alone and the slowest one counts, as in the campaigns; the time of the split is measured once per matrix
and is the same for all engines. The collector is off while a matrix is timed. Checks: every decomposition serves
exactly the total demand, and on the first CHECKED matrices it is rebuilt entry by entry.

Usage:   python -m src.workloads.noaug_campaign [LAST, default 999]      timed: the computer must be free
         python -m src.workloads.noaug_campaign summary                  the tables, software and circuits
Output:  run/noaug_2027_01/software.csv (a relaunch goes on after the last finished matrix). The circuits' clocks are
         written by hls/rtl/run_noaug.sh to run/noaug_2027_01/hardware.csv.
"""
import gc
import sys
import time

import numpy as np
import pandas as pd

import src.algorithms.sorted_array_matching as sam
from src.algorithms.euler_splitting import euler_split_once
from src.algorithms.radix_decomposition import extract_digit_planes
from src.utils.matrix_generator import generate_matrix
from src.utils.paths import REPO

OUT = REPO / "run" / "noaug_2027_01"
FIRST, CHECKED = 5, 8
KEY = ["matrix", "setup", "level", "engine", "augment"]


def without_augment(fn):
    """The engine with its repair call removed: same sweep, step and subtraction."""
    import inspect
    import re

    from numba import jit
    src = "\n".join(x for x in inspect.getsource(fn.py_func).splitlines() if not x.startswith("@"))
    src, k = re.subn(r"stamp = _augment_sparse\([^)]*\)", "pass", src)
    assert k == 1
    ns = dict(vars(sam))
    exec(src, ns)
    return jit(nopython=True, nogil=True)(ns[fn.py_func.__name__])


def setups(D):
    """(setup, level, [(unit, component matrix)], seconds of the split) for the nine setups."""
    yield "none", 0, [(1, D)], 0.0
    for b in (2, 4, 8, 16):
        t0 = time.perf_counter()
        planes = extract_digit_planes(D, b)
        yield "B", b, planes, time.perf_counter() - t0
    parts, split = [np.round(D).astype(np.int64)], 0.0
    for d in range(1, 5):
        halves, slowest = [], 0.0
        for P in parts:
            t0 = time.perf_counter()
            halves += euler_split_once(P, split_method="heuristic_ruined")
            slowest = max(slowest, time.perf_counter() - t0)
        parts, split = halves, split + slowest
        yield "euler", d, [(1, P.astype(np.float64)) for P in parts], split


def decompose(engine, parts, rebuild):
    N, C, full, slowest = 0, 0.0, 0, 0.0
    for unit, P in parts:
        t0 = time.perf_counter()
        weights, matches = engine(P.copy(), 0, 1e-9)
        slowest = max(slowest, time.perf_counter() - t0)
        sizes = np.array([len(m) for m in matches])
        assert (np.array(weights) * sizes).sum() == P.sum(), "does not serve the demand"
        if rebuild:
            R = np.zeros_like(P)
            for w, m in zip(weights, matches):
                r, c = zip(*m)
                R[list(r), list(c)] += w
            assert (R == P).all(), "not a decomposition"
        N, C, full = N + len(weights), C + unit * sum(weights), full + int((sizes == len(P)).sum())
    return N, C, full, slowest


def main(last):
    path = OUT / "software.csv"
    OUT.mkdir(parents=True, exist_ok=True)
    start = int(pd.read_csv(path).matrix.max()) + 1 if path.exists() else FIRST
    engines = [(name, aug, f) for name, fn in (("heavy_static", sam._jit_decompose_sorted_static), ("heavy", sam._jit_decompose_sorted_dynamic))
               for aug, f in ((1, fn), (0, without_augment(fn)))]
    gc.disable()
    for i in [0, 1, *range(start, last + 1)]:                        # matrices 0 and 1 compile the code; not recorded
        D = generate_matrix(n=256, k=256, max_weight=64, rng=np.random.default_rng(42 + i))
        rows = []
        for setup, level, parts, split in setups(D):
            for name, aug, f in engines:
                N, C, full, slowest = decompose(f, parts, FIRST <= i < FIRST + CHECKED)
                rows.append(dict(matrix=i, setup=setup, level=level, engine=name, augment=aug, S=D[0].sum(), N=N, C=C, full=full,
                                 split_ms=split * 1e3, engine_ms=slowest * 1e3))
        gc.collect()
        if i >= FIRST:
            pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
            if i % 50 == 0 or i < FIRST + CHECKED:
                print(time.strftime("%H:%M:%S"), "matrix", i, flush=True)


def summary():
    d = pd.read_csv(OUT / "software.csv")
    assert not d.duplicated(KEY).any()
    d["C_over_S"], d["T_ms"], d["full"] = d.C / d.S, d.split_ms + d.engine_ms, d.full / d.N
    cols = ["N", "C_over_S", "full", "T_ms"]
    if (OUT / "hardware.csv").exists():
        h = pd.read_csv(OUT / "hardware.csv").rename(columns={"N": "N_hw", "C": "C_hw"})
        h["T_hw_us"] = h.clocks / 1e3                                 # at the assumed 1 GHz
        d = d.merge(h[["matrix", "setup", "level", "engine", "augment", "N_hw", "C_hw", "T_hw_us"]], on=KEY, how="left")
        d["C_hw_over_S"] = d.C_hw / d.S
        cols += ["N_hw", "C_hw_over_S", "T_hw_us"]
    print(d.matrix.nunique(), "matrices; without / with Augment")
    m = d.groupby(["engine", "setup", "level", "augment"])[cols].mean().unstack("augment")
    m.columns = [f"{c} {'with' if a else 'without'}" for c, a in m.columns]
    m.to_csv(OUT / "summary.csv")
    print(m.round(3).to_string())


if __name__ == "__main__":
    summary() if sys.argv[1:] == ["summary"] else main(int(sys.argv[1]) if len(sys.argv) > 1 else 999)
