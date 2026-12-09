"""The Radix, Euler-tree, every-method and schedule demonstrations (src/demos/methods.py) against the
code the campaigns run: same N and cycle length, and every decomposition adds back up to the matrix."""
import numpy as np
import pytest

from src.algorithms.euler_splitting import decompose_euler_framework
from src.algorithms.radix_decomposition import decompose_radix
from src.demos import common, methods
from src.utils.matrix_generator import generate_matrix

ENGINES = list(methods.ENGINES)


def _mats():
    out = [np.array(common.ENGINES_4x4), np.array(common.EULER_4x4), np.array(common.FIGURE2)]
    for s in range(6):
        n = 3 + s % 6
        out.append(generate_matrix(n=n, k=12 + 5 * s, max_weight=9 + s, rng=np.random.default_rng(100 + s)).astype(np.int64))
    return out


def _rebuild(perms, n):
    R = np.zeros((n, n))
    for p in perms:
        for r, c in p["matching"]:
            R[r, c] += p["weight"]
    return R


@pytest.mark.parametrize("engine", ENGINES)
def test_radix_matches_decompose_radix(engine):
    for M in _mats():
        for b in methods.BASES:
            out = methods.radix(M, b, engine)
            comps, _, n_planes = decompose_radix(M.astype(float), base=b, matching_method=engine)
            assert out["N"] == len(comps) and len(out["planes"]) == n_planes
            assert out["cycle"] == pytest.approx(sum(c.weight for c in comps))
            assert np.allclose(_rebuild(out["perms"], len(M)), M)
            for pl in out["planes"]:
                assert not pl["perms"] or np.allclose(pl["perms"][-1]["after"], 0)


@pytest.mark.parametrize("engine", ENGINES)
def test_euler_matches_the_framework(engine):
    for M in _mats():
        k = int(M.sum(axis=1)[0])
        for d in range(methods.max_depth(k) + 1):
            out = methods.euler(M, d, engine)
            comps, _, _, n_leaves = decompose_euler_framework(M.astype(float), engine, d, methods.SPLIT)
            assert out["N"] == len(comps) and sum(1 for lf in out["leaves"] if lf["N"]) == n_leaves
            assert np.allclose(_rebuild(out["perms"], len(M)), M)
            assert all(np.array(lv[0]["M"]).shape == M.shape for lv in out["levels"])
            assert sum(np.array(x["M"]) for x in out["levels"][-1]).tolist() == M.tolist()


def test_methods_rows_add_back_up_and_name_every_setup():
    M = np.array(common.ENGINES_4x4)
    out = methods.methods_demo(M.tolist())
    k = int(M.sum(axis=1)[0])
    assert len(out["rows"]) == 4 * (1 + len(methods.BASES) + methods.max_depth(k))
    for r in out["rows"]:
        assert np.allclose(_rebuild(r["perms"], 4), M) and r["N"] == len(r["perms"])
    assert {r["engine"] for r in out["rows"]} == set(methods.ENGINES.values())


def test_demo_routes_refuse_bad_input():
    with pytest.raises(ValueError, match="Base"):
        methods.radix_demo(common.FIGURE2, 3, "wfa")
    with pytest.raises(ValueError, match="depth"):
        methods.euler_demo(common.FIGURE2, 5, "wfa")
    with pytest.raises(ValueError, match="engine"):
        methods.radix_demo(common.FIGURE2, 2, "nope")
    with pytest.raises(ValueError, match="same sum"):
        methods.methods_demo([[1, 0], [1, 1]])
    assert methods.max_depth(14) == 3 and methods.max_depth(1) == 0 and methods.max_depth(4) == 2


def test_schedule_example_has_a_crossing_with_gw_dynamic():
    rows = {r["setup"]: r for r in methods.methods_demo(common.SCHEDULE_4x4, ["heavy"])["rows"]}
    assert (rows["Unsplit"]["N"], rows["Unsplit"]["cycle"]) == (10, 40)
    assert (rows["Radix 16"]["N"], rows["Radix 16"]["cycle"]) == (9, 56)
    assert min(r["cycle"] for r in rows.values()) == 40 and min(r["N"] for r in rows.values()) == 9
