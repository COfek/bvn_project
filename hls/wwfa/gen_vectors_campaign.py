"""Base-2 digit planes of the paper's demand matrices, decomposed by WWFA with a fixed start (BhaVaN's order).

Run from the repository root:
    .venv\\Scripts\\python -m hls.wwfa.gen_vectors_campaign FIRST COUNT OUT
Matrix i is the one every campaign uses: generate_matrix(256, 256, 64, default_rng(42 + i))
(src/runner.py; n = 256, k = 256, W_max = 64). Matrices 0..4 are the campaigns' warm-up, so FIRST
is normally 5. Every non-empty base-2 plane of each matrix is written, in the format of
gen_vectors.py with the masks in hexadecimal; a summary line per plane goes to stdout.
"""
import sys

import numpy as np

from hls.wwfa.gen_vectors import fixed_start, masks
from src.algorithms.radix_decomposition import extract_digit_planes
from src.utils.matrix_generator import generate_matrix


def main():
    first, count, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    n = 256
    with open(out, "w") as f:
        for i in range(first, first + count):
            D = generate_matrix(n=n, k=256, max_weight=64, rng=np.random.default_rng(42 + i))
            for weight, plane in extract_digit_planes(D, 2):
                p = (plane > 0).astype(np.float64)
                matches = fixed_start(p, n)
                deg = int(max(p.sum(axis=0).max(), p.sum(axis=1).max()))
                print(f"matrix {i} plane 2^{int(round(np.log2(weight)))}: non-zeros {int(p.sum())}, "
                      f"max degree {deg}, K = {len(matches)}")
                f.write(f"{n} {len(matches)}\n")
                f.write(" ".join(f"{x:x}" for x in masks(p, n)) + "\n")
                for m in matches:
                    mm = [0] * n
                    for r, c in m:
                        mm[(int(c) - int(r)) % n] |= 1 << int(r)
                    f.write(" ".join(f"{x:x}" for x in mm) + "\n")


if __name__ == "__main__":
    main()
