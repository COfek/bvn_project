"""The fast engines of 2026-12-08 against the dense engines the campaigns up to 2026-11 timed.

GW Static and WWFA must make exactly the same choices. GW Dynamic orders equal values by (row, col),
so its choices can differ; it must still return perfect matchings with C = S on regular input.
(agent_scripts/fast_engines.py checks GW Dynamic against a dense engine with the same tie rule.)
"""
import numpy as np
import pytest

from src.algorithms.sorted_array_matching import (
    _jit_decompose_sorted_dynamic, _jit_decompose_sorted_dynamic_dense,
    _jit_decompose_sorted_static, _jit_decompose_sorted_static_dense)
from src.algorithms.wwfa import _jit_decompose_wwfa, _jit_decompose_wwfa_dense
from src.utils.matrix_generator import generate_matrix


def _matrices():
    for n, k, seed in ((16, 8, 1), (32, 16, 2), (64, 32, 3)):
        yield np.round(generate_matrix(n=n, k=k, max_weight=64.0,
                                       rng=np.random.default_rng(seed))).astype(np.float64)


def _same(a, b):
    (wa, ma), (wb, mb) = a, b
    return list(wa) == list(wb) and [[tuple(map(int, e)) for e in m] for m in ma] == \
        [[tuple(map(int, e)) for e in m] for m in mb]


@pytest.mark.parametrize("strategy", [0, 1, 2])
def test_gw_static_identical(strategy):
    for D in _matrices():
        assert _same(_jit_decompose_sorted_static(D.copy(), strategy, 1e-9),
                     _jit_decompose_sorted_static_dense(D.copy(), strategy, 1e-9))


@pytest.mark.parametrize("strategy", [0, 1, 2])
def test_wwfa_identical(strategy):
    for D in _matrices():
        n = D.shape[0]
        assert _same(_jit_decompose_wwfa(D.copy(), n, 1e-9, strategy),
                     _jit_decompose_wwfa_dense(D.copy(), n, 1e-9, strategy))


def test_gw_dynamic_strong():
    for D in _matrices():
        n = D.shape[0]
        S = D.sum(axis=1)[0]
        w, m = _jit_decompose_sorted_dynamic(D.copy(), 0, 1e-9)
        assert all(len(p) == n for p in m)
        assert abs(sum(w) - S) < 1e-9
        R = D.copy()
        for wt, p in zip(w, m):
            for r, c in p:
                R[r, c] -= wt
        assert np.allclose(R, 0)
        wd, _ = _jit_decompose_sorted_dynamic_dense(D.copy(), 0, 1e-9)
        assert abs(sum(wd) - S) < 1e-9
