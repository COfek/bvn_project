"""Paper demand matrices for the C models: python -m hls.euler.export FIRST COUNT OUT (int32, 256 x 256 each).
Matrix i is the campaigns' generate_matrix(256, 256, 64, default_rng(42 + i))."""
import sys

import numpy as np

from src.utils.matrix_generator import generate_matrix

first, count, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
with open(out, "wb") as f:
    for i in range(first, first + count):
        D = np.round(generate_matrix(n=256, k=256, max_weight=64, rng=np.random.default_rng(42 + i))).astype(np.int32)
        assert (D.sum(0) == D.sum(1)[0]).all() and (D.sum(1) == D.sum(1)[0]).all()
        f.write(D.tobytes())
