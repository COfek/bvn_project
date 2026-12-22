"""Compare the simulator's configurations (hashes in its CSV) with the Python engines on the same matrices.

python -m hls.rtl.check_python SIM.csv MATRICES     (from the repository root; matrix ids as in the campaigns)
WWFA, GW Dynamic and Hungarian are the paper's engines unchanged. GW Static and the Euler split are the paper's code with its one
argsort made stable (ties in row-major order); numba's quicksort leaves the order of equal values open."""
import inspect
import sys

import numpy as np
import pandas as pd

import src.algorithms.euler_splitting as es
import src.algorithms.sorted_array_matching as sam
from src.algorithms.bvn import _bvn_plan
from src.algorithms.radix_decomposition import _plane_plan, extract_digit_planes
from src.algorithms.wwfa import _jit_decompose_wwfa
from src.utils.matrix_generator import generate_matrix


def stable(func, old, module):
    text = inspect.getsource(func)
    assert text.count(old) >= 1
    new = text.replace(old, old[:-1] + ', kind="mergesort")').replace("cache=True", "cache=False")
    ns = dict(vars(module))
    exec(new, ns)
    return ns[func.__name__]


static = stable(sam._jit_decompose_sorted_static, "np.argsort(-vals)", sam)
split = stable(es._euler_split_heuristic_fast_jit, "np.argsort(vals_buf[:m])", es)
ENGINES = {"wwfa": lambda M: _jit_decompose_wwfa(M, 256, 1e-9), "heavy": sam._jit_decompose_sorted_dynamic, "heavy_static": static, "maximum": None}


def add(h, w, match):
    c = [256] * 256
    for r, k in match:
        c[r] = int(k)
    for x in [int(round(w))] + c:
        h = ((h ^ x) * 1099511628211) & (2**64 - 1)
    return h


def split_once(M):
    if M[0].sum() % 2 == 0:
        red, blue = split(M, 256, 1)
        return red, blue
    w, m = static(M.astype(float).copy())        # odd S: GW's first matching goes to red
    P = np.zeros_like(M)
    for r, c in m[0]:
        P[r, c] = 1
    red, blue = split(M - P, 256, 1)
    return red + P, blue


sim = pd.read_csv(sys.argv[1], dtype={"hash": str})
bad = n = 0
for i in range(5, 5 + int(sys.argv[2])):
    D = np.round(generate_matrix(n=256, k=256, max_weight=64, rng=np.random.default_rng(42 + i))).astype(np.int64)
    setups = {("none", 0): [D]}
    for b in (2, 4, 8, 16):
        setups["B", b] = [p for _, p in extract_digit_planes(D, b)]
    lv = [D]
    for d in range(1, 5):
        lv = [h for M in lv for h in split_once(M)]
        setups["euler", d] = lv
    for (s, l), parts in setups.items():
        for name, eng in ENGINES.items():
            row = sim[(sim.matrix == i) & (sim.setup == s) & (sim.level == l) & (sim.engine == name)]
            if row.empty:
                continue
            h, K = 1469598103934665603, 0
            for M in parts:
                if name == "maximum":            # scipy, through the paper's own loops
                    w, m = _plane_plan(M, 0, "maximum") if s == "B" else _bvn_plan(M, "maximum", None, "min")
                    m = [list(zip(*x)) for x in m]
                else:
                    w, m = eng(M.astype(float).copy())
                K += len(w)
                for a, b in zip(w, m):
                    h = add(h, a, b)
            ok = f"{h:016x}" == row.hash.iloc[0]
            n += 1; bad += not ok
            if not ok:
                print("DIFFERS", i, s, l, name, K, int(row.N.iloc[0]))
print(f"{n - bad} of {n} decompositions identical to the Python engines")
