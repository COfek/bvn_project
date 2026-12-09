"""The residual matrix of a decomposition, step by step, for the UI's residual viewer.

A decomposition's output is its weights and matchings; the residual after step t is the input minus
the first t weighted permutations, so the whole sequence can be rebuilt exactly afterwards. This
module regenerates matrix `index` of a campaign (the matrix of seed + index, as src/runner.py makes
it) and decomposes it once, outside any timing, with the same functions the campaigns use:
_bvn_plan for unsplit, extract_digit_planes + _plane_plan for Radix, euler_split_once + the leaf
engines for Euler splitting. Each part (the whole matrix, a digit plane, an Euler leaf) is returned
with its own sequence. Nothing here is timed or changes how the campaigns run.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.algorithms.bvn import _bvn_plan
from src.algorithms.euler_splitting import euler_split_once
from src.algorithms.radix_decomposition import _plane_plan, extract_digit_planes
from src.utils.matrix_generator import generate_matrix


@dataclass
class Part:
    name: str
    matrix: np.ndarray        # the part's own entries (a digit plane in digit units)
    scale: float              # what one unit of the part is worth in the input (Radix: B^p)
    weights: np.ndarray       # weight of each permutation, in the part's units
    cols: np.ndarray          # (N, n) int32: cols[t, i] = column of row i in permutation t, -1 if none


def _as_cols(matches, n: int) -> np.ndarray:
    out = np.full((len(matches), n), -1, dtype=np.int32)
    for t, m in enumerate(matches):
        if isinstance(m, tuple) and len(m) == 2 and np.ndim(m[0]) == 1:
            rows, cols = np.asarray(m[0]), np.asarray(m[1])
        else:
            a = np.asarray(m, dtype=np.int64).reshape(-1, 2)
            rows, cols = a[:, 0], a[:, 1]
        out[t, rows] = cols
    return out


def _plan(matrix: np.ndarray, engine: str, plane: bool):
    if plane:
        weights, matches = _plane_plan(matrix, 0, engine)
    else:
        weights, matches = _bvn_plan(np.asarray(matrix, dtype=np.float64), engine, None, "min")
    w = np.asarray(list(weights), dtype=np.float64)
    keep = w > 1e-12                  # what the campaign counts as a permutation (materialise)
    return w[keep], _as_cols([m for m, k in zip(matches, keep) if k], matrix.shape[0])


def residual_parts(n: int, k: int, max_weight: float, seed: int, index: int, kind: str, engine: str, *,
                   base: int | None = None, depth: int | None = None,
                   split_method: str = "heuristic_ruined") -> tuple[np.ndarray, list[Part]]:
    engine = "maximum" if engine == "max" else engine
    D = generate_matrix(n=n, k=k, max_weight=max_weight, rng=np.random.default_rng(seed + index))
    if kind == "baseline":
        w, c = _plan(D, engine, plane=False)
        return D, [Part("whole matrix", D, 1.0, w, c)]
    if kind == "radix":
        parts = []
        for p, (unit, plane) in enumerate(extract_digit_planes(D, int(base))):
            w, c = _plan(plane, engine, plane=True)
            parts.append(Part(f"plane {p} (weight {unit:g})", plane, float(unit), w, c))
        return D, parts
    if kind == "euler":
        leaves = [np.round(D).astype(np.int64)]
        for _ in range(int(depth)):
            nxt = []
            for leaf in leaves:
                nxt += [leaf] if leaf.sum(axis=1).max() <= 1 else list(euler_split_once(leaf, split_method=split_method))
            leaves = nxt
        parts = []
        for i, leaf in enumerate(lf for lf in leaves if np.any(lf > 0)):
            w, c = _plan(leaf, engine, plane=False)
            parts.append(Part(f"leaf {i + 1}", leaf, 1.0, w, c))
        return D, parts
    raise ValueError(f"unknown kind {kind!r}")


def whole(D: np.ndarray, parts: list[Part]) -> Part:
    """All parts one after another, on the input matrix (weights in input units)."""
    return Part("whole matrix", D, 1.0, np.concatenate([p.scale * p.weights for p in parts]),
                np.concatenate([p.cols for p in parts]))


def residual_at(part: Part, t: int) -> np.ndarray:
    R = np.array(part.matrix, dtype=np.float64)
    rows = np.arange(R.shape[0])
    for s in range(t):
        ok = part.cols[s] >= 0
        R[rows[ok], part.cols[s][ok]] -= part.weights[s]
    return R


def write_viewer_data(out_dir, D: np.ndarray, parts: list[Part]) -> None:
    """Binary files the browser plays back: meta.json, then per part float32 matrix (n*n),
    float32 weights (N) and int16 columns (N*n), in that order."""
    import json
    from pathlib import Path
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shown = ([whole(D, parts)] if len(parts) > 1 else []) + parts
    meta = {"n": int(D.shape[0]), "parts": []}
    for i, p in enumerate(shown):
        with open(out / f"part{i}.bin", "wb") as f:
            f.write(np.asarray(p.matrix * p.scale if p.name != "whole matrix" else p.matrix, dtype=np.float32).tobytes())
            f.write(np.asarray(p.weights * (p.scale if p.name != "whole matrix" else 1.0), dtype=np.float32).tobytes())
            f.write(np.asarray(p.cols, dtype=np.int16).tobytes())
        meta["parts"].append({"name": p.name, "N": int(len(p.weights)), "file": f"part{i}.bin",
                              "total": float((p.matrix * p.scale).sum())})
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


if __name__ == "__main__":
    # python -m src.residual n k max_weight seed index kind engine base depth split_method out_dir
    import sys
    a = sys.argv[1:]
    n, k, w, seed, index = int(a[0]), int(a[1]), float(a[2]), int(a[3]), int(a[4])
    kind, engine = a[5], a[6]
    base = int(a[7]) if a[7] != "-" else None
    depth = int(a[8]) if a[8] != "-" else None
    D, parts = residual_parts(n, k, w, seed, index, kind, engine, base=base, depth=depth, split_method=a[9])
    write_viewer_data(a[10], D, parts)
    print(sum(len(p.weights) for p in parts))
