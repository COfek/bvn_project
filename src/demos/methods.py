"""The Radix, Euler-tree, every-method and schedule demonstrations (Gallery, 2026-12-10).

Unlike euler_trace.py and engine_trace.py these call the real code, never a copy: the digit
planes come from radix_decomposition.extract_digit_planes, every split from
euler_splitting.euler_split_once, and every decomposition from the kernels the campaigns run
(radix_decomposition._plane_plan for planes and leaves, bvn._bvn_plan for the unsplit matrix).
Nothing is timed: the pages show N and the cycle length, never a time.
"""
from __future__ import annotations

import numpy as np

from src.algorithms.bvn import _bvn_plan
from src.algorithms.euler_splitting import euler_split_once
from src.algorithms.radix_decomposition import _plane_plan, extract_digit_planes
from src.demos.common import check_matrix
from src.demos.engine_trace import ENGINES

BASES = (2, 4, 8, 16, 32)
SPLIT = "heuristic_ruined"          # the paper's split
MAX_DEPTH = 6


def _engine(engine: str) -> str:
    if engine not in ENGINES:
        raise ValueError(f"Unknown engine {engine!r}.")
    return engine


def _perms(weights, matchings, scale: float = 1.0) -> list[dict]:
    return [{"weight": float(w) * scale, "matching": [[int(r), int(c)] for r, c in m]}
            for w, m in zip(weights, matchings)]


def _replay(M: np.ndarray, perms: list[dict], scale: float = 1.0) -> list[dict]:
    """Adds to every permutation the matrix left after it is removed (in units of `scale`)."""
    R = M.astype(np.float64).copy()
    for p in perms:
        for r, c in p["matching"]:
            R[r, c] = max(0.0, R[r, c] - p["weight"] / scale)
        p["after"] = np.round(R, 9).tolist()
    return perms


def _plane(plane: np.ndarray, engine: str) -> list[dict]:
    w, m = _plane_plan(plane.astype(np.float64), 0, engine)
    return _replay(plane, _perms(w, m))


def _summary(perms: list[dict]) -> dict:
    return {"N": len(perms), "cycle": float(round(sum(p["weight"] for p in perms), 9))}


def unsplit(M: np.ndarray, engine: str) -> list[dict]:
    w, m = _bvn_plan(M.astype(np.float64), engine, None, "min")
    return _perms(w, m)


def radix(M: np.ndarray, base: int, engine: str) -> dict:
    planes = []
    for d, (unit, plane) in enumerate(extract_digit_planes(M, base)):
        perms = _plane(plane, engine)
        planes.append({"unit": float(unit), "plane": plane.astype(np.int64).tolist(), "perms": perms,
                       "plane_sum": int(plane.sum(axis=1).max()), **_summary(perms)})
    perms = [{"weight": p["weight"] * pl["unit"], "matching": p["matching"]} for pl in planes for p in pl["perms"]]
    return {"base": base, "planes": planes, "perms": perms, **_summary(perms)}


def euler(M: np.ndarray, depth: int, engine: str, method: str = SPLIT) -> dict:
    levels = [[{"M": M.tolist(), "S": int(M.sum(axis=1).max()), "parent": -1}]]
    leaves = [M]
    for _ in range(depth):
        nxt, nodes = [], []
        for i, leaf in enumerate(leaves):
            S = int(leaf.sum(axis=1).max())
            kids = (leaf,) if S <= 1 else euler_split_once(leaf, split_method=method)   # as decompose_euler_framework
            for kid in kids:
                kid = np.asarray(kid, dtype=np.int64)
                nxt.append(kid)
                nodes.append({"M": kid.tolist(), "S": int(kid.sum(axis=1).max()), "parent": i, "kept": len(kids) == 1})
        leaves = nxt
        levels.append(nodes)
    out_leaves = []
    for lf in leaves:
        perms = _plane(lf, engine) if np.any(lf > 0) else []
        out_leaves.append({"perms": perms, **_summary(perms)})
    perms = [p for lf in out_leaves for p in lf["perms"]]
    return {"depth": depth, "method": method, "levels": levels, "leaves": out_leaves, "perms": perms, **_summary(perms)}


def max_depth(k: int) -> int:
    d = 0
    while (1 << (d + 1)) <= k and d < MAX_DEPTH:
        d += 1
    return d


# ---- the four routes -------------------------------------------------------------------------

def radix_demo(m, base, engine) -> dict:
    M = check_matrix(m)
    base, engine = int(base), _engine(engine)
    if base not in BASES:
        raise ValueError(f"Base must be one of {BASES}.")
    out = radix(M, base, engine)
    out["M"], out["k"], out["engine"], out["name"] = M.tolist(), int(M.sum(axis=1)[0]), engine, ENGINES[engine]
    out["bases"] = [{"base": b, "planes": len(r["planes"]), "N": r["N"], "cycle": r["cycle"]}
                    for b in BASES for r in [radix(M, b, engine)]]
    out["unsplit"] = _summary(unsplit(M, engine))
    return out


def euler_demo(m, depth, engine, method=SPLIT) -> dict:
    M = check_matrix(m)
    engine, k = _engine(engine), int(M.sum(axis=1)[0])
    depth = int(depth)
    if not 0 <= depth <= max_depth(k):
        raise ValueError(f"With k = {k} the depth can go from 0 to {max_depth(k)}.")
    out = euler(M, depth, engine, method)
    out.update(M=M.tolist(), k=k, engine=engine, name=ENGINES[engine], max_depth=max_depth(k),
               by_depth=[{"depth": d, **{x: euler(M, d, engine, method)[x] for x in ("N", "cycle")}}
                         for d in range(max_depth(k) + 1)])
    return out


def methods_demo(m, engines=None) -> dict:
    """Every engine with every method on one matrix: rows of setup, N, cycle and the permutations."""
    M = check_matrix(m)
    k = int(M.sum(axis=1)[0])
    rows = []
    for e in (engines or list(ENGINES)):
        e = _engine(e)
        rows.append({"kind": "unsplit", "setup": "Unsplit", "engine": ENGINES[e], "perms": unsplit(M, e)})
        for b in BASES:
            rows.append({"kind": "radix", "setup": f"Radix {b}", "engine": ENGINES[e], "perms": radix(M, b, e)["perms"]})
        for d in range(1, max_depth(k) + 1):
            rows.append({"kind": "euler", "setup": f"Euler depth {d}", "engine": ENGINES[e],
                         "perms": euler(M, d, e)["perms"]})
    for r in rows:
        r.update(_summary(r["perms"]))
    return {"M": M.tolist(), "n": int(M.shape[0]), "k": k, "rows": rows}
