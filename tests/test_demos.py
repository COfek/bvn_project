"""The demonstrations' mirrors (src/demos/) must do exactly what the kernels do."""
import numpy as np
import pytest

from src.algorithms.bvn import _bvn_plan
from src.algorithms.euler_splitting import euler_split_once
from src.demos import common, engine_trace, euler_trace


def regular(n, k_perms, wmax, seed):
    """Sum of k_perms random permutation matrices with weights 1..wmax: small weights give ties."""
    rng = np.random.default_rng(seed)
    M = np.zeros((n, n), dtype=np.int64)
    for _ in range(k_perms):
        M[np.arange(n), rng.permutation(n)] += int(rng.integers(1, wmax + 1))
    return M


CASES = [(n, kp, w, s) for n in (2, 3, 4, 5, 6, 8) for kp, w in ((2, 1), (3, 2), (4, 5), (6, 3))
         for s in range(6)]


@pytest.mark.parametrize("n,kp,w,seed", CASES)
def test_euler_mirrors_equal_the_kernel(n, kp, w, seed):
    M = regular(n, kp, w, seed)
    if M.sum(axis=1)[0] % 2:
        M = M * 2
    if M.max() > common.MAX_ENTRY:
        pytest.skip("entries above the demo's limit")
    for method, tr in (("euler", euler_trace.trace_plain), ("heuristic_ruined", euler_trace.trace_heuristic)):
        red, blue = euler_split_once(M.astype(float), method)
        t = tr(M)
        assert np.array_equal(np.array(t["red"]), red), method
        assert np.array_equal(np.array(t["blue"]), blue), method


@pytest.mark.parametrize("n,kp,w,seed", CASES)
def test_engine_mirrors_equal_the_kernels(n, kp, w, seed):
    M = regular(n, kp, w, seed)
    if M.max() > common.MAX_ENTRY:
        pytest.skip("entries above the demo's limit")
    for engine, tr in engine_trace.TRACERS.items():
        weights, matchings = _bvn_plan(M.astype(np.float64), engine, None, "min")
        t = tr(M)
        assert [round(x, 9) for x in weights] == t["weights"], engine
        assert [sorted((int(r), int(c)) for r, c in mm) for mm in matchings] == \
            [sorted(mm) for mm in t["matchings"]], engine


@pytest.mark.parametrize("ex", [common.FIGURE2, common.EULER_4x4, common.ENGINES_4x4])
def test_examples_against_the_kernels(ex):
    M = np.array(ex)
    for engine, tr in engine_trace.TRACERS.items():
        weights, _ = _bvn_plan(M.astype(np.float64), engine, None, "min")
        assert [round(x, 9) for x in weights] == tr(M)["weights"]


def test_the_engines_example_tells_them_apart():
    ns = {k: len(f(common.ENGINES_4x4)["perms"]) for k, f in engine_trace.TRACERS.items()}
    assert ns == {"wfa": 7, "wwfa": 9, "heavy": 6, "heavy_static": 5}


def test_the_4x4_example_uses_all_four_tiers():
    used = {e["tier"] for e in euler_trace.trace_heuristic(common.EULER_4x4)["events"] if e["kind"] == "take"}
    assert used == set(euler_trace.TIERS)


def test_the_first_step_is_the_sort_and_the_only_one():
    ev = euler_trace.trace_heuristic(common.FIGURE2)["events"]
    assert ev[0]["kind"] == "sort" and sum(e["kind"] == "sort" for e in ev) == 1
    assert ev[0]["stacks"]["empty"][0] == [0, 1]          # row 0: M = 2, 2 (a tie): the kernel's order


@pytest.mark.parametrize("bad,msg", [([[1, 2], [3]], "square"), ([[1, 0], [0, 2]], "same sum"),
                                     ([[1, 2], [2, 1]], "odd"), ([[-1, 1], [1, -1]], "whole numbers"),
                                     ([[0] * 9] * 9, "2 to 8"), ([[40] * 8] * 8, "unit edges"), ([[0, 0], [0, 0]], "all zeros")])
def test_bad_matrices_are_refused(bad, msg):
    with pytest.raises(ValueError, match=msg):
        common.check_matrix(bad, even=True)
