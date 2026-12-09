"""The four matching engines, one permutation at a time, every step recorded. Mirrors of the
engines bvn.py runs (min step, tol 1e-9):

  wfa          wfa._jit_decompose_wfa               anti-diagonals k = i + j
  wwfa         wwfa._jit_decompose_wwfa             wrapped diagonals d = (j - i) mod n, the start
                                                    moving on by one for every permutation
  heavy        sorted_array_matching._jit_decompose_sorted_dynamic   GW Dynamic
  heavy_static sorted_array_matching._jit_decompose_sorted_static    GW Static

Each trace returns the weights and matchings, which tests/test_demos.py requires to equal the
kernel's.
"""
from __future__ import annotations

import numpy as np

from src.demos.common import argsort_merge, argsort_quick, check_matrix

TOL = 1e-9
ENGINES = {"wfa": "WFA", "wwfa": "WWFA", "heavy": "GW Dynamic", "heavy_static": "GW Static"}


def _f(x) -> float:
    return float(round(float(x), 9))


def _step(W, matching) -> float:
    return min(W[r, c] for r, c in matching)


def _subtract(W, matching, lam) -> None:
    for r, c in matching:
        v = W[r, c] - lam
        W[r, c] = v if v > 0.0 else 0.0


def trace_wfa(m) -> dict:
    W = check_matrix(m).astype(np.float64)
    n = W.shape[0]
    perms = []
    while True:
        before = W.tolist()
        row_free, col_free = [True] * n, [True] * n
        matching, diags = [], []
        for k in range(2 * n - 1):
            cells = []
            for i in range(max(0, k - n + 1), min(k + 1, n)):
                j = k - i
                if row_free[i] and col_free[j] and W[i, j] > TOL:
                    matching.append((i, j))
                    row_free[i] = col_free[j] = False
                    cells.append([i, j, "taken"])
                else:
                    cells.append([i, j, "zero" if W[i, j] <= TOL else "busy"])
            diags.append({"label": f"k = {k}", "cells": cells})
        if not matching:
            break
        lam = _step(W, matching)
        if lam <= TOL:
            break
        _subtract(W, matching, lam)
        perms.append({"diagonals": diags, "matching": matching, "weight": _f(lam),
                      "before": before, "after": W.tolist()})
    return _out("wfa", n, m, perms)


def trace_wwfa(m) -> dict:
    W = check_matrix(m).astype(np.float64)
    n = W.shape[0]
    perms = []
    t = 0
    while True:
        before = W.tolist()
        row_free, col_free = [True] * n, [True] * n
        matching, diags = [], []
        start = t % n
        for step in range(n):
            d = (start + step) % n
            cells = []
            for i in range(n):                 # rows ascending, as the kernel's live list
                j = (i + d) % n
                if W[i, j] <= TOL:
                    cells.append([i, j, "zero"])
                elif row_free[i] and col_free[j]:
                    matching.append((i, j))
                    row_free[i] = col_free[j] = False
                    cells.append([i, j, "taken"])
                else:
                    cells.append([i, j, "busy"])
            diags.append({"label": f"d = {d}", "cells": cells})
        if not matching:
            break
        lam = _step(W, matching)
        if lam <= TOL:
            break
        _subtract(W, matching, lam)
        perms.append({"diagonals": diags, "start": start, "matching": matching, "weight": _f(lam),
                      "before": before, "after": W.tolist()})
        t += 1
    return _out("wwfa", n, m, perms)


def _repair(W, n, row_to_col, col_to_row, support) -> list[dict]:
    """_augment_sparse: for each unmatched row in order, a BFS over live columns (ascending) to a free
    column, then the path flipped. Returns one record per row it tried."""
    out = []
    for r in range(n):
        if row_to_col[r] != -1:
            continue
        queue, front, visited_from, found = [r], 0, {}, -1
        while front < len(queue) and found == -1:
            cur = queue[front]
            front += 1
            for c in support[cur]:
                if W[cur, c] > TOL and c not in visited_from:
                    visited_from[c] = cur
                    if col_to_row[c] == -1:
                        found = c
                        break
                    queue.append(col_to_row[c])
        path = []
        if found != -1:
            c = found
            while True:
                prev_r = visited_from[c]
                prev_c = row_to_col[prev_r]
                row_to_col[prev_r] = c
                col_to_row[c] = prev_r
                path.append([int(prev_r), int(c)])
                if prev_c == -1:
                    break
                c = prev_c
        out.append({"row": r, "path": path[::-1], "found": found != -1})
    return out


def _gw(m, dynamic: bool) -> dict:
    W = check_matrix(m).astype(np.float64)
    n = W.shape[0]
    rows, cols = np.nonzero(W > TOL)
    vals = np.array([W[r, c] for r, c in zip(rows, cols)], dtype=np.float64)
    built = [[int(r), int(c), _f(v)] for r, c, v in zip(rows, cols, vals)]
    order = (argsort_merge if dynamic else argsort_quick)(-vals)
    lst = [[int(rows[q]), int(cols[q]), float(vals[q])] for q in order]   # (row, col, value in the list)
    support = [[int(c) for r2, c in zip(rows, cols) if r2 == r] for r in range(n)]
    perms = []
    sorted_first = [[r, c, _f(v)] for r, c, v in lst]
    while lst:
        before = W.tolist()
        row_to_col, col_to_row = [-1] * n, [-1] * n
        sweep, keep, found = [], [], 0
        for r, c, v in lst:
            if not dynamic and W[r, c] <= TOL:        # static: a drained entry is dropped as the sweep meets it
                sweep.append([r, c, _f(W[r, c]), "drained"])
                continue
            if not dynamic:
                keep.append([r, c, v])
            if row_to_col[r] == -1 and col_to_row[c] == -1:
                row_to_col[r], col_to_row[c] = c, r
                found += 1
                sweep.append([r, c, _f(W[r, c]) if not dynamic else _f(v), "taken"])
            else:
                sweep.append([r, c, _f(W[r, c]) if not dynamic else _f(v), "busy"])
        if not dynamic:
            lst = keep
            if found == 0:
                break
        repair = _repair(W, n, row_to_col, col_to_row, support)
        matching = [(r, row_to_col[r]) for r in range(n) if row_to_col[r] != -1]
        if not matching:
            break
        lam = _step(W, matching)
        if lam <= TOL:
            break
        _subtract(W, matching, lam)
        rec = {"sweep": sweep, "repair": repair, "matching": matching, "weight": _f(lam),
               "before": before, "after": W.tolist()}
        if dynamic:
            A, B = [], []
            for r, c, v in lst:
                if row_to_col[r] == c:
                    if W[r, c] > TOL:
                        B.append([r, c, float(W[r, c])])
                else:
                    A.append([r, c, v])
            merged, i, j = [], 0, 0
            while i < len(A) and j < len(B):
                a, b = A[i], B[j]
                if a[2] > b[2] or (a[2] == b[2] and a[0] * n + a[1] < b[0] * n + b[1]):
                    merged.append(a); i += 1
                else:
                    merged.append(b); j += 1
            merged += A[i:] + B[j:]
            rec.update(unmatched=[[r, c, _f(v)] for r, c, v in A], lowered=[[r, c, _f(v)] for r, c, v in B],
                       merged=[[r, c, _f(v)] for r, c, v in merged])
            lst = merged
        perms.append(rec)
    out = _out("heavy" if dynamic else "heavy_static", n, m, perms)
    out.update(built=built, sorted=sorted_first)
    return out


def trace_gw_dynamic(m) -> dict:
    return _gw(m, dynamic=True)


def trace_gw_static(m) -> dict:
    return _gw(m, dynamic=False)


def _out(engine, n, m, perms) -> dict:
    return {"engine": engine, "name": ENGINES[engine], "n": n, "M": check_matrix(m).tolist(), "perms": perms,
            "weights": [p["weight"] for p in perms], "matchings": [p["matching"] for p in perms]}


TRACERS = {"wfa": trace_wfa, "wwfa": trace_wwfa, "heavy": trace_gw_dynamic, "heavy_static": trace_gw_static}
