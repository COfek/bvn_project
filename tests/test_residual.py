"""Residual sequences rebuilt from one untimed decomposition (the UI's residual viewer)."""
import numpy as np
import pytest

from src.residual import residual_at, residual_parts, whole

SETUPS = [("baseline", {}), ("radix", {"base": 4}), ("radix", {"base": 2}),
          ("euler", {"depth": 1}), ("euler", {"depth": 2})]


@pytest.mark.parametrize("engine", ["heavy", "heavy_static", "wwfa", "maximum"])
@pytest.mark.parametrize("kind,kw", SETUPS)
def test_residual_reaches_zero(engine, kind, kw):
    D, parts = residual_parts(16, 8, 7, 42, 3, kind, engine, **kw)
    total = np.zeros_like(D, dtype=float)
    for p in parts:
        assert len(p.weights) == len(p.cols) > 0
        for t in range(0, len(p.weights) + 1, max(1, len(p.weights) // 4)):
            assert residual_at(p, t).min() >= -1e-9
        assert np.abs(residual_at(p, len(p.weights))).max() < 1e-9
        total += p.scale * p.matrix
    assert np.allclose(total, D)
    w = whole(D, parts)
    assert np.abs(residual_at(w, len(w.weights))).max() < 1e-9


def test_same_every_time():
    _, a = residual_parts(16, 8, 7, 42, 5, "euler", "heavy_static", depth=2)
    _, b = residual_parts(16, 8, 7, 42, 5, "euler", "heavy_static", depth=2)
    assert len(a) == len(b) and all(np.array_equal(x.cols, y.cols) and np.array_equal(x.weights, y.weights)
                                    for x, y in zip(a, b))


def test_matrix_is_the_campaigns():
    D, _ = residual_parts(16, 8, 7, 42, 0, "baseline", "heavy")
    from src.utils.matrix_generator import generate_matrix
    assert np.array_equal(D, generate_matrix(16, 8, 7, np.random.default_rng(42)))
