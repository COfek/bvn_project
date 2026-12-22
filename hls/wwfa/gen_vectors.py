"""Test vectors for wwfa_bin.c: binary digit planes and the Python engine's decomposition of each.

Run from the repository root:  .venv\\Scripts\\python -m hls.wwfa.gen_vectors N COUNT OUT [fixed]
With "fixed", the planes are decomposed with a fixed start diagonal 0 (order 1 in wwfa.py, the
order of BhaVaN's pipelined design) instead of the engine's rotating start.
Planes come from the generator of the synthetic workload (src/utils/matrix_generator.py), split
into base-2 digit planes (src/algorithms/radix_decomposition.py), so they are the planes that
Radix splitting in base 2 hands to the WWFA engine. Each plane is decomposed by the engine
"wwfa" (_jit_decompose_wwfa). Output, one case per block, all numbers in decimal:
    N K
    sup[0] ... sup[N-1]                     (bit i of sup[d]: plane[i][(i+d) mod N] == 1)
    K lines: mm[t][0] ... mm[t][N-1]         (rows matched on diagonal d in matching t)
"""
import sys

import numpy as np

from src.algorithms.radix_decomposition import extract_digit_planes
from src.algorithms.wwfa import _jit_decompose_wwfa, _kernel
from src.utils.matrix_generator import generate_matrix


def masks(plane, n):
    sup = [0] * n
    for i in range(n):
        for j in range(n):
            if plane[i, j] > 0:
                sup[(j - i) % n] |= 1 << i
    return sup


def fixed_start(p, n):
    """Sequential WWFA with the start diagonal fixed at 0, unit step (binary plane)."""
    p = p.copy()
    matches = []
    while True:
        rows, cols = _kernel(p, n, 1e-9, 1, 0)
        if rows.shape[0] == 0:
            return matches
        p[rows, cols] = 0.0
        matches.append(list(zip(rows, cols)))


def main():
    n, count, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    fixed = len(sys.argv) > 4 and sys.argv[4] == "fixed"
    rng = np.random.default_rng(20261219)
    cases = 0
    with open(out, "w") as f:
        while cases < count:
            D = generate_matrix(n, n, 15, rng)              # k = n permutations, weights 0..15
            for _, plane in extract_digit_planes(D, 2):
                if cases >= count:
                    break
                p = (plane > 0).astype(np.float64)
                if fixed:
                    matches = fixed_start(p, n)
                else:
                    weights, matches = _jit_decompose_wwfa(p.copy(), n, 1e-9, 0)
                    assert all(abs(w - 1.0) < 1e-12 for w in weights)
                f.write(f"{n} {len(matches)}\n")
                f.write(" ".join(str(x) for x in masks(p, n)) + "\n")
                for m in matches:
                    mm = [0] * n
                    for i, j in m:
                        mm[(int(j) - int(i)) % n] |= 1 << int(i)
                    f.write(" ".join(str(x) for x in mm) + "\n")
                cases += 1
    print(f"{cases} planes of size {n} written to {out}")


if __name__ == "__main__":
    main()
