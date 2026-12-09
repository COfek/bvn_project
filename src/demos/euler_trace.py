"""One Euler split, step by step: the plain walk (split_method="euler") and the paper's heuristic
(split_method="heuristic_ruined"). Mirrors of src/algorithms/euler_splitting.py:

  trace_plain      _build_adj + _all_euler_tours (Hierholzer) + _colour_edges
  trace_heuristic  _euler_split_heuristic_fast_jit(M, n, ruined_tier=1), the four tiers

Vertices: rows 0..n-1, columns n..2n-1 (as the kernels). Both return the red and blue halves,
which tests/test_demos.py requires to equal euler_split_once's.
"""
from __future__ import annotations

import numpy as np

from src.demos.common import argsort_quick, check_matrix

TIERS = ("consistent", "empty", "non consistent", "opposite")
DIR_NAME = {0: "free", 1: "red", 2: "blue", 3: "non consistent"}


def _name(v: int, n: int) -> str:
    return f"row {v}" if v < n else f"col {v - n}"


def trace_plain(m) -> dict:
    M = check_matrix(m, even=True)
    n = M.shape[0]
    adj = [dict() for _ in range(2 * n)]
    rows, cols = np.nonzero(M)
    for i, j in zip(rows.tolist(), cols.tolist()):
        k = int(M[i, j])
        adj[i][n + j] = adj[i].get(n + j, 0) + k
        adj[n + j][i] = adj[n + j].get(i, 0) + k
    events = []

    def snap(**kw):
        kw["adj"] = [{str(u): c for u, c in a.items()} for a in adj]
        events.append(kw)

    snap(kind="build", text="The multigraph: an edge per unit of M[i, j]. Each vertex keeps its neighbours "
                            "in the order the matrix is read (row by row); the walk takes the first one left.")
    components = []
    for start in range(2 * n):
        if not adj[start]:
            continue
        stack = [start]
        node_path: list[int] = []
        snap(kind="start", v=start, stack=list(stack), node_path=[],
             text=f"A new circuit starts at {_name(start, n)}.")
        while stack:
            v = stack[-1]
            if adj[v]:
                u = next(iter(adj[v]))
                adj[v][u] -= 1
                if adj[v][u] == 0:
                    del adj[v][u]
                adj[u][v] -= 1
                if adj[u][v] == 0:
                    del adj[u][v]
                stack.append(u)
                snap(kind="take", v=v, u=u, stack=list(stack), node_path=list(node_path),
                     text=f"{_name(v, n)} takes its first edge left, to {_name(u, n)}; {_name(u, n)} goes "
                          f"on the stack.")
            else:
                node_path.append(stack.pop())
                snap(kind="back", v=v, stack=list(stack), node_path=list(node_path),
                     text=f"{_name(v, n)} has no edge left: it leaves the stack for the circuit (node_path).")
        edges = [(node_path[k], node_path[k - 1]) for k in range(len(node_path) - 1, 0, -1)]
        if edges:
            components.append(edges)
    red = np.zeros((n, n), dtype=np.int64)
    blue = np.zeros((n, n), dtype=np.int64)
    for c, edges in enumerate(components):
        colour = 0
        for (u, v) in edges:
            if u < n <= v:
                row, col = u, v - n
            elif v < n <= u:
                row, col = v, u - n
            else:
                continue
            (red if colour == 0 else blue)[row, col] += 1
            events.append({"kind": "colour", "circuit": c, "u": u, "v": v, "row": row, "col": col,
                           "colour": "red" if colour == 0 else "blue",
                           "red": red.tolist(), "blue": blue.tolist(),
                           "text": f"Along the circuit: {_name(u, n)} → {_name(v, n)} is "
                                   f"{'red' if colour == 0 else 'blue'} (the colours alternate)."})
            colour ^= 1
    return {"method": "euler", "n": n, "M": M.tolist(), "events": events,
            "red": red.tolist(), "blue": blue.tolist()}


def trace_heuristic(m, ruined_tier: int = 1) -> dict:
    M = check_matrix(m, even=True)
    n = M.shape[0]
    cnt = M.copy()
    deg = np.concatenate([M.sum(axis=1), M.sum(axis=0)]).astype(np.int64)
    total = int(M.sum())
    dir_arr = np.zeros((n, n), dtype=np.int64)
    red = np.zeros((n, n), dtype=np.int64)
    blue = np.zeros((n, n), dtype=np.int64)
    # the four stacks of every vertex, as lists (the end is the top); entries are the other side's index
    st = {t: [[] for _ in range(2 * n)] for t in TIERS}

    for i in range(n):                       # fill "empty" sorted so that the smallest M pops first
        js = [j for j in range(n) if cnt[i, j] > 0]
        order = argsort_quick(np.array([-M[i, j] for j in js], dtype=np.int64))
        st["empty"][i] = [js[q] for q in order]
    for j in range(n):
        is_ = [i for i in range(n) if cnt[i, j] > 0]
        order = argsort_quick(np.array([-M[i, j] for i in is_], dtype=np.int64))
        st["empty"][n + j] = [is_[q] for q in order]

    events = []
    walk: list[int] = []

    def other(v, x):                         # stack entry x at vertex v -> the vertex id it leads to
        return n + x if v < n else x

    def pair(v, x):
        return (v, x) if v < n else (x, v - n)

    def snap(**kw):
        kw.update(walk=list(walk), cnt=cnt.tolist(), deg=deg.tolist(), dir=dir_arr.tolist(),
                  red=red.tolist(), blue=blue.tolist(),
                  stacks={t: [list(s) for s in st[t]] for t in TIERS})
        events.append(kw)

    snap(kind="sort", text="The one sort: every vertex's empty stack is filled with its neighbours sorted by "
                           "M[i, j], largest at the bottom, so the smallest pops first. Nothing is sorted after this.")
    for start in range(2 * n):
        if deg[start] == 0:
            continue
        walk[:] = [start]
        snap(kind="start", v=start, text=f"The walk starts at {_name(start, n)}.")
        while walk:
            v = walk[-1]
            if deg[v] == 0:
                walk.pop()
                snap(kind="back", v=v, text=f"{_name(v, n)} has no edge left: the walk steps back (top - 1).")
                continue
            want = 1 if v < n else 2         # a row leaves red, a column leaves blue
            dropped, u, tier = [], -1, None
            for t in TIERS:
                s = st[t][v]
                while s:
                    x = s[-1]
                    i, j = pair(v, x)
                    live = cnt[i, j] > 0 and (t in ("non consistent", "opposite")
                                              or dir_arr[i, j] == (want if t == "consistent" else 0))
                    if live:
                        u, tier = other(v, x), t
                        break
                    dropped.append([t, int(x)])
                    s.pop()
                if u != -1:
                    break
            if u == -1:                      # the kernel's safety guard (never taken on a regular matrix)
                deg[v] = 0
                walk.pop()
                continue
            if v < n:
                i, j = v, u - n
                red[i, j] += 1
                colour = "red"
            else:
                i, j = u, v - n
                blue[i, j] += 1
                colour = "blue"
            before = int(dir_arr[i, j])
            pushed = []
            if v < n:
                if before == 0:
                    dir_arr[i, j] = 1
                    st["consistent"][i].append(j); st["opposite"][n + j].append(i)
                    pushed = [["consistent", i, j], ["opposite", n + j, i]]
                elif ruined_tier != 0 and before == 2:
                    dir_arr[i, j] = 3
                    st["non consistent"][n + j].append(i); pushed.append(["non consistent", n + j, i])
                    if ruined_tier == 1:
                        st["non consistent"][i].append(j); pushed.append(["non consistent", i, j])
            else:
                if before == 0:
                    dir_arr[i, j] = 2
                    st["consistent"][n + j].append(i); st["opposite"][i].append(j)
                    pushed = [["consistent", n + j, i], ["opposite", i, j]]
                elif ruined_tier != 0 and before == 1:
                    dir_arr[i, j] = 3
                    st["non consistent"][i].append(j); pushed.append(["non consistent", i, j])
                    if ruined_tier == 1:
                        st["non consistent"][n + j].append(i); pushed.append(["non consistent", n + j, i])
            cnt[i, j] -= 1
            deg[v] -= 1
            deg[u] -= 1
            walk.append(u)
            after = int(dir_arr[i, j])
            lock = ("" if before == after else
                    f"; the pair ({i}, {j}) locks {DIR_NAME[after]}" if before == 0 else
                    f"; the pair ({i}, {j}) is now in both halves (non consistent)")
            drop = f" (throws away {len(dropped)} stale entr{'y' if len(dropped) == 1 else 'ies'})" if dropped else ""
            snap(kind="take", v=v, u=u, tier=tier, dropped=dropped, pushed=pushed, colour=colour,
                 pair=[int(i), int(j)],
                 text=f"{_name(v, n)}: takes {_name(u, n)} from its {tier} stack{drop}; the edge is "
                      f"{colour}{lock}.")
    assert int(red.sum() + blue.sum()) == total
    return {"method": "heuristic_ruined", "n": n, "M": M.tolist(), "events": events,
            "red": red.tolist(), "blue": blue.tolist()}
