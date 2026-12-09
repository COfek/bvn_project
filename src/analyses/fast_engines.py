"""GW Static, GW Dynamic and WWFA without the wasted scans, against the engines the campaigns timed (Ofek,
2026-12-08: "can you do a gw static run with 100 matrices and radix bases 2 4 8 16 ... with the suggested
new more efficient gw implementation", then "show me the fast GW dynamic", then "implement a faster more
efficient wwfa as we suggesated"; follows the profile in run/engine_scan_profile_2026_12/, O29 in the
paper changelog).

Timed engines: src/algorithms/sorted_array_matching._jit_decompose_sorted_static / _dynamic and
src/algorithms/wwfa._jit_decompose_wwfa.

Augment, both engines. The timed engines repair each row the greedy sweep left unmatched with a BFS that
reads all n cells of every row it dequeues. Here a row's live columns come from an adjacency list
(columns ascending, as the dense scan visits them; drained columns are dropped when met), so a dequeued
row costs its degree, not n. Entries only decrease, so a drained entry never returns.

GW Static fast. The timed engine sweeps all m_0 entries of its one sorted list at every extraction,
drained ones included, then re-reads all m_0 values. The fast version drops drained entries as the sweep
passes them (order kept), so it sweeps the live entries only. It makes exactly the same choices as the
timed engine: asserted on every plane of every matrix.

GW Dynamic fast. The timed engine finds the non-zero entries by visiting all n^2 cells, then sorts them
again, at every extraction: O(n^2 + m log m). But an extraction lowers only the n matched entries, all by
the same step, so the unmatched entries stay in order and so do the matched ones. The fast version keeps
the sorted list, splits it into those two sorted lists (dropping entries that reach 0) and merges them:
O(m) per extraction. The n^2 visit and the sort happen once, before the first extraction.
Ties: entries are integers, so equal values are common. The timed engine's np.argsort is not stable, so
its order among equal values is whatever the sort leaves, which a merge cannot reproduce. The fast
version breaks ties by (row, col), so its configurations can differ from the timed engine's, and N and C
are reported for both. To check the merge itself, a reference engine re-sorts from scratch at every
extraction like the timed one but with a stable sort (ties by (row, col)); the fast version must make
exactly the same choices as the reference: asserted on every plane of the first CHECKED matrices.

WWFA fast. The timed engine visits all n^2 cells at every extraction: the n wrapped diagonals
d = (j - i) mod n, from the start diagonal (the number of matchings extracted so far, mod n), each from
row 0 to row n-1. The fast version lists, once, the non-zero cells of each wrapped diagonal in that row
order, sweeps the diagonals in the same rotating order reading only their lists, and drops cells that
reach 0 as it meets them (order kept): O(m + n) per extraction. It accepts the same cells in the same
order, so its configurations are identical to the timed engine's: asserted on every plane of every matrix.

Timing follows the campaigns (src/algorithms/radix_decomposition.decompose_radix): Radix time = digit
extraction + the slowest plane, each plane timed with its float copy; unsplit = one decomposition of D.
All engines run on the same matrix one after the other, so the comparison is paired.

Matrices: the paper's uniform workload, n = 256, k = 256, max weight 64, matrix i seeded 42 + i, as
main.py. Matrices 0-4 are warm-up and dropped, as in the campaigns, so matrices 5..(4+count) are reported.
Timed: needs an idle machine.

Usage: python -m src.analyses.fast_engines [count=100]
Output: run/fast_engines_2026_12/results.csv, summary.txt, run.log.
"""
import sys
import time

import numpy as np
import pandas as pd
from numba import njit

from src.utils.paths import REPO  # repository-relative paths
from src.algorithms.radix_decomposition import extract_digit_planes
from src.algorithms.sorted_array_matching import (_jit_decompose_sorted_dynamic_dense as _jit_decompose_sorted_dynamic,
                                                  _jit_decompose_sorted_static_dense as _jit_decompose_sorted_static)
from src.algorithms.wwfa import _jit_decompose_wwfa_dense as _jit_decompose_wwfa  # the campaigns' engines up to 2026-11
from src.utils.matrix_generator import generate_matrix

OUT = REPO / "run" / "fast_engines_2026_12"
TOL = 1e-9
BASES = (2, 4, 8, 16)
WARMUP = 5
CHECKED = 20          # matrices 0..19: fast GW Dynamic checked against the stable reference


# ------------------------------------------------------------------ shared pieces
@njit(cache=True)
def build_adj(rows, cols, n):
    """Adjacency lists from np.nonzero's row-major output: each row's columns ascending."""
    adj_cols = cols.astype(np.int64)
    adj_start = np.zeros(n, dtype=np.int64)
    adj_len = np.zeros(n, dtype=np.int64)
    for k in range(len(rows)):
        adj_len[rows[k]] += 1
    acc = 0
    for r in range(n):
        adj_start[r] = acc
        acc += adj_len[r]
    return adj_cols, adj_start, adj_len


@njit(cache=True)
def augment(matrix, n, tol, row_to_col, col_to_row, adj_cols, adj_start, adj_len,
            bfs_queue, visited_from, visit_stamp, stamp):
    """The timed engines' BFS repair, reading each dequeued row's live columns only. Returns the stamp."""
    for r in range(n):
        if row_to_col[r] != -1:
            continue
        stamp += 1
        bfs_queue[0] = r
        q_front = 0
        q_back = 1
        found_col = -1
        while q_front < q_back:
            cur = bfs_queue[q_front]
            q_front += 1
            start = adj_start[cur]
            end = start + adj_len[cur]
            wpos = start
            t = start
            stop = False
            while t < end:
                c = adj_cols[t]
                t += 1
                if matrix[cur, c] > tol:
                    adj_cols[wpos] = c
                    wpos += 1
                    if visit_stamp[c] != stamp:
                        visit_stamp[c] = stamp
                        visited_from[c] = cur
                        if col_to_row[c] == -1:
                            found_col = c
                            stop = True
                            break
                        bfs_queue[q_back] = col_to_row[c]
                        q_back += 1
            while t < end:              # keep the unread tail of the row (drained ones go next time)
                adj_cols[wpos] = adj_cols[t]
                wpos += 1
                t += 1
            adj_len[cur] = wpos - start
            if stop:
                break
        if found_col != -1:
            c = found_col
            while True:
                prev_r = visited_from[c]
                prev_c = row_to_col[prev_r]
                row_to_col[prev_r] = c
                col_to_row[c] = prev_r
                if prev_c == -1:
                    break
                c = prev_c
    return stamp


@njit(cache=True)
def step_and_subtract(matrix, n, row_to_col, strategy_int, tol, matched_w, weights, all_matches):
    """The timed engines' step rule and subtraction. Returns the step (<= tol: stop)."""
    m = 0
    for r in range(n):
        c = row_to_col[r]
        if c != -1:
            matched_w[m] = matrix[r, c]
            m += 1
    if m == 0:
        return 0.0
    if strategy_int == 2:
        step = 0.0
        for idx in range(m):
            if matched_w[idx] > step:
                step = matched_w[idx]
    elif strategy_int == 1:
        sorted_w = np.sort(matched_w[:m])
        step = sorted_w[m // 2]
    else:
        step = np.inf
        for idx in range(m):
            if matched_w[idx] < step:
                step = matched_w[idx]
    if step <= tol:
        return step
    formatted_matches = []
    for r in range(n):
        c = row_to_col[r]
        if c != -1:
            matrix[r, c] = max(0.0, matrix[r, c] - step)
            formatted_matches.append((int(r), int(c)))
    weights.append(step)
    all_matches.append(formatted_matches)
    return step


# ------------------------------------------------------------------ GW Static, fast
@njit(cache=True)
def gws_fast(matrix, strategy_int, tol):
    n = matrix.shape[0]
    weights = [0.0][:0]
    all_matches = [[(0, 0)]][:0]
    rows, cols = np.nonzero(matrix > tol)          # one-time extraction and sort, as the timed engine
    if len(rows) == 0:
        return weights, all_matches
    vals = np.empty(len(rows), dtype=matrix.dtype)
    for k in range(len(rows)):
        vals[k] = matrix[rows[k], cols[k]]
    sort_idx = np.argsort(-vals)
    s_rows = rows[sort_idx].astype(np.int64)
    s_cols = cols[sort_idx].astype(np.int64)
    L = len(s_rows)
    adj_cols, adj_start, adj_len = build_adj(rows, cols, n)
    row_to_col = np.empty(n, dtype=np.int64)
    col_to_row = np.empty(n, dtype=np.int64)
    bfs_queue = np.empty(n, dtype=np.int64)
    visited_from = np.empty(n, dtype=np.int64)
    visit_stamp = np.zeros(n, dtype=np.int64)
    stamp = 0
    matched_w = np.empty(n, dtype=np.float64)
    while True:
        for r in range(n):
            row_to_col[r] = -1
            col_to_row[r] = -1
        w = 0
        found = 0
        for i in range(L):                          # sweep the live entries, dropping drained ones
            r = s_rows[i]
            c = s_cols[i]
            if matrix[r, c] > tol:
                s_rows[w] = r
                s_cols[w] = c
                w += 1
                if row_to_col[r] == -1 and col_to_row[c] == -1:
                    row_to_col[r] = c
                    col_to_row[c] = r
                    found += 1
        L = w
        if found == 0:
            break
        stamp = augment(matrix, n, tol, row_to_col, col_to_row, adj_cols, adj_start, adj_len,
                        bfs_queue, visited_from, visit_stamp, stamp)
        if step_and_subtract(matrix, n, row_to_col, strategy_int, tol, matched_w, weights, all_matches) <= tol:
            break
    return weights, all_matches


# ------------------------------------------------------------------ GW Dynamic, stable reference (check only)
@njit(cache=True)
def gwd_stable_reference(matrix, strategy_int, tol):
    """The timed GW Dynamic with one change: a stable sort, so equal values keep (row, col) order."""
    n = matrix.shape[0]
    weights = [0.0][:0]
    all_matches = [[(0, 0)]][:0]
    row_to_col = np.empty(n, dtype=np.int64)
    col_to_row = np.empty(n, dtype=np.int64)
    bfs_queue = np.empty(n, dtype=np.int64)
    visited_col = np.empty(n, dtype=np.int64)
    matched_w = np.empty(n, dtype=np.float64)
    while True:
        rows, cols = np.nonzero(matrix > tol)
        if len(rows) == 0:
            break
        vals = np.empty(len(rows), dtype=matrix.dtype)
        for k in range(len(rows)):
            vals[k] = matrix[rows[k], cols[k]]
        sort_idx = np.argsort(-vals, kind="mergesort")
        s_rows = rows[sort_idx]
        s_cols = cols[sort_idx]
        for r in range(n):
            row_to_col[r] = -1
            col_to_row[r] = -1
        for i in range(len(s_rows)):
            r = s_rows[i]
            c = s_cols[i]
            if row_to_col[r] == -1 and col_to_row[c] == -1:
                row_to_col[r] = c
                col_to_row[c] = r
        for r in range(n):                          # the timed engine's dense BFS
            if row_to_col[r] != -1:
                continue
            for j in range(n):
                visited_col[j] = -1
            bfs_queue[0] = r
            q_front = 0
            q_back = 1
            found_col = -1
            while q_front < q_back:
                cur = bfs_queue[q_front]
                q_front += 1
                stop = False
                for c in range(n):
                    if matrix[cur, c] > tol and visited_col[c] == -1:
                        visited_col[c] = cur
                        if col_to_row[c] == -1:
                            found_col = c
                            stop = True
                            break
                        bfs_queue[q_back] = col_to_row[c]
                        q_back += 1
                if stop:
                    break
            if found_col != -1:
                c = found_col
                while True:
                    prev_r = visited_col[c]
                    prev_c = row_to_col[prev_r]
                    row_to_col[prev_r] = c
                    col_to_row[c] = prev_r
                    if prev_c == -1:
                        break
                    c = prev_c
        if step_and_subtract(matrix, n, row_to_col, strategy_int, tol, matched_w, weights, all_matches) <= tol:
            break
    return weights, all_matches


# ------------------------------------------------------------------ GW Dynamic, fast
@njit(cache=True)
def gwd_fast(matrix, strategy_int, tol):
    n = matrix.shape[0]
    weights = [0.0][:0]
    all_matches = [[(0, 0)]][:0]
    rows, cols = np.nonzero(matrix > tol)          # once: visit n^2 cells, stable sort
    if len(rows) == 0:
        return weights, all_matches
    m0 = len(rows)
    vals = np.empty(m0, dtype=np.float64)
    for k in range(m0):
        vals[k] = matrix[rows[k], cols[k]]
    sort_idx = np.argsort(-vals, kind="mergesort")
    s_rows = rows[sort_idx].astype(np.int64)
    s_cols = cols[sort_idx].astype(np.int64)
    s_vals = vals[sort_idx]
    L = m0
    a_rows = np.empty(m0, dtype=np.int64)           # unmatched entries, in order
    a_cols = np.empty(m0, dtype=np.int64)
    a_vals = np.empty(m0, dtype=np.float64)
    b_rows = np.empty(n, dtype=np.int64)            # matched entries after the step, in order
    b_cols = np.empty(n, dtype=np.int64)
    b_vals = np.empty(n, dtype=np.float64)
    adj_cols, adj_start, adj_len = build_adj(rows, cols, n)
    row_to_col = np.empty(n, dtype=np.int64)
    col_to_row = np.empty(n, dtype=np.int64)
    bfs_queue = np.empty(n, dtype=np.int64)
    visited_from = np.empty(n, dtype=np.int64)
    visit_stamp = np.zeros(n, dtype=np.int64)
    stamp = 0
    matched_w = np.empty(n, dtype=np.float64)
    while L > 0:
        # 1. greedy sweep of the sorted list (every entry in it is live)
        for r in range(n):
            row_to_col[r] = -1
            col_to_row[r] = -1
        for i in range(L):
            r = s_rows[i]
            c = s_cols[i]
            if row_to_col[r] == -1 and col_to_row[c] == -1:
                row_to_col[r] = c
                col_to_row[c] = r
        # 2. repair, 3. step and subtract
        stamp = augment(matrix, n, tol, row_to_col, col_to_row, adj_cols, adj_start, adj_len,
                        bfs_queue, visited_from, visit_stamp, stamp)
        if step_and_subtract(matrix, n, row_to_col, strategy_int, tol, matched_w, weights, all_matches) <= tol:
            break
        # 4. split the list into unmatched (A) and matched (B, lowered, drained ones dropped), both in order
        na = 0
        nb = 0
        for i in range(L):
            r = s_rows[i]
            c = s_cols[i]
            if row_to_col[r] == c:
                v = matrix[r, c]
                if v > tol:
                    b_rows[nb] = r
                    b_cols[nb] = c
                    b_vals[nb] = v
                    nb += 1
            else:
                a_rows[na] = r
                a_cols[na] = c
                a_vals[na] = s_vals[i]
                na += 1
        # 5. merge A and B back into the list: value descending, ties by (row, col)
        i = 0
        j = 0
        k = 0
        while i < na and j < nb:
            if a_vals[i] > b_vals[j] or (a_vals[i] == b_vals[j] and
                                         a_rows[i] * n + a_cols[i] < b_rows[j] * n + b_cols[j]):
                s_rows[k] = a_rows[i]
                s_cols[k] = a_cols[i]
                s_vals[k] = a_vals[i]
                i += 1
            else:
                s_rows[k] = b_rows[j]
                s_cols[k] = b_cols[j]
                s_vals[k] = b_vals[j]
                j += 1
            k += 1
        while i < na:
            s_rows[k] = a_rows[i]
            s_cols[k] = a_cols[i]
            s_vals[k] = a_vals[i]
            i += 1
            k += 1
        while j < nb:
            s_rows[k] = b_rows[j]
            s_cols[k] = b_cols[j]
            s_vals[k] = b_vals[j]
            j += 1
            k += 1
        L = k
    return weights, all_matches


# ------------------------------------------------------------------ WWFA, fast
@njit(cache=True)
def wwfa_fast(matrix, strategy_int, tol):
    """Same output as wwfa._jit_decompose_wwfa, reading each wrapped diagonal's live cells only."""
    n = matrix.shape[0]
    weights = [0.0][:0]
    all_matches = [[(np.int64(0), np.int64(0))]][:0]
    # once: the non-zero cells of each wrapped diagonal d = (j - i) mod n, rows ascending (the sweep's order)
    diag_len = np.zeros(n, dtype=np.int64)
    for i in range(n):
        for j in range(n):
            if matrix[i, j] > tol:
                diag_len[(j - i) % n] += 1
    diag_start = np.zeros(n, dtype=np.int64)
    acc = 0
    for d in range(n):
        diag_start[d] = acc
        acc += diag_len[d]
    diag_rows = np.empty(acc, dtype=np.int64)
    fill = diag_start.copy()
    for d in range(n):
        for i in range(n):
            if matrix[i, (i + d) % n] > tol:
                diag_rows[fill[d]] = i
                fill[d] += 1
    row_free = np.ones(n, dtype=np.int8)
    col_free = np.ones(n, dtype=np.int8)
    rows = np.empty(n, dtype=np.int64)
    cols = np.empty(n, dtype=np.int64)
    t = 0
    while True:
        for r in range(n):
            row_free[r] = 1
            col_free[r] = 1
        m = 0
        start = t % n
        for step in range(n):                       # the diagonals in the same rotating order
            d = (start + step) % n
            s0 = diag_start[d]
            e0 = s0 + diag_len[d]
            w = s0
            for p in range(s0, e0):
                i = diag_rows[p]
                j = (i + d) % n
                if matrix[i, j] > tol:              # live: keep it (order kept), then try it
                    diag_rows[w] = i
                    w += 1
                    if row_free[i] == 1 and col_free[j] == 1:
                        rows[m] = i
                        cols[m] = j
                        m += 1
                        row_free[i] = 0
                        col_free[j] = 0
            diag_len[d] = w - s0
        if m == 0:
            break
        lam = np.inf if strategy_int == 0 else 0.0
        if strategy_int == 1:
            lam = np.sort(matrix_values(matrix, rows, cols, m))[m // 2]
        else:
            for k in range(m):
                v = matrix[rows[k], cols[k]]
                if (strategy_int == 0 and v < lam) or (strategy_int == 2 and v > lam):
                    lam = v
        if lam <= tol:
            break
        matches = [(np.int64(0), np.int64(0))][:0]
        for k in range(m):
            v = matrix[rows[k], cols[k]] - lam
            matrix[rows[k], cols[k]] = v if v > 0.0 else 0.0
            matches.append((rows[k], cols[k]))
        weights.append(lam)
        all_matches.append(matches)
        t += 1
    return weights, all_matches


@njit(cache=True)
def matrix_values(matrix, rows, cols, m):
    out = np.empty(m, dtype=np.float64)
    for k in range(m):
        out[k] = matrix[rows[k], cols[k]]
    return out


def wwfa_timed(matrix, strategy_int, tol):
    """The campaigns' WWFA engine, with the argument order of the other engines here."""
    return _jit_decompose_wwfa(matrix, matrix.shape[0], tol, strategy_int)


# ------------------------------------------------------------------ the run
ENGINES = (("GW Static", "timed", _jit_decompose_sorted_static), ("GW Static", "fast", gws_fast),
           ("GW Dynamic", "timed", _jit_decompose_sorted_dynamic), ("GW Dynamic", "fast", gwd_fast),
           ("WWFA", "timed", wwfa_timed), ("WWFA", "fast", wwfa_fast))


def run_plane(fn, plane):
    """One plane as decompose_radix times it: the float copy and the decomposition."""
    t = time.perf_counter()
    x = plane.astype(np.float64)
    w, mt = fn(x, 0, TOL)
    return time.perf_counter() - t, w, mt


def same(a, b):
    wa, ma = a
    wb, mb = b
    return len(wa) == len(wb) and all(x == y for x, y in zip(wa, wb)) and \
        all(len(p) == len(q) and all(tuple(u) == tuple(v) for u, v in zip(p, q)) for p, q in zip(ma, mb))


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    OUT.mkdir(parents=True, exist_ok=True)
    log = open(OUT / "run.log", "a", encoding="utf-8")

    def say(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    say(f"start: matrices 0..{WARMUP + count - 1}, first {WARMUP} dropped; unsplit and Radix {BASES}; "
        f"fast GW Dynamic checked against the stable reference on matrices 0..{CHECKED - 1}")
    rows = []
    t0 = time.time()
    for i in range(WARMUP + count):
        D = np.round(generate_matrix(n=256, k=256, max_weight=64.0,
                                     rng=np.random.default_rng(42 + i))).astype(np.float64)
        S = float(D.sum(axis=1)[0])
        for setup in ["unsplit"] + [f"radix_{B}" for B in BASES]:
            acc = {(e, v): dict(extract=0.0, slowest=0.0, N=0, C=0.0) for e, v, _ in ENGINES}
            if setup == "unsplit":
                planes = [(1.0, D)]
            else:
                B = int(setup.split("_")[1])
                for e, v, _ in ENGINES:
                    t = time.perf_counter()
                    planes = extract_digit_planes(D, B)
                    acc[(e, v)]["extract"] = time.perf_counter() - t
            for unit, plane in planes:
                res = {}
                for e, v, fn in ENGINES:
                    dt, w, mt = run_plane(fn, plane)
                    res[(e, v)] = (w, mt)
                    a = acc[(e, v)]
                    a["slowest"] = max(a["slowest"], dt)
                    a["N"] += len(w)
                    a["C"] += unit * float(sum(w))
                assert same(res[("GW Static", "timed")], res[("GW Static", "fast")]), \
                    f"matrix {i} {setup}: fast GW Static differs from the timed engine"
                assert same(res[("WWFA", "timed")], res[("WWFA", "fast")]), \
                    f"matrix {i} {setup}: fast WWFA differs from the timed engine"
                if i < CHECKED:
                    _, w, mt = run_plane(gwd_stable_reference, plane)
                    assert same((w, mt), res[("GW Dynamic", "fast")]), \
                        f"matrix {i} {setup}: fast GW Dynamic differs from the stable reference"
            for e, v, _ in ENGINES:
                a = acc[(e, v)]
                rows.append(dict(matrix=i, setup=setup, engine=e, version=v,
                                 time_ms=1000 * (a["extract"] + a["slowest"]),
                                 N=a["N"], C=a["C"], S=S, planes=len(planes)))
        if i % 10 == 0 or i == WARMUP + count - 1:
            say(f"matrix {i} done ({time.time() - t0:.0f} s)")
            pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results.csv", index=False)
    kept = df[df.matrix >= WARMUP]
    mean = kept.groupby(["engine", "setup", "version"])[["time_ms", "N", "C"]].mean().unstack("version")
    order = ["unsplit"] + [f"radix_{B}" for B in BASES]
    lines = [f"T_PD in ms (Radix: digit extraction + slowest plane), N and C, mean over matrices "
             f"{WARMUP}..{WARMUP + count - 1} ({count} matrices). Mean S = {kept.S.mean():.2f}.",
             "GW Static and WWFA fast: configurations identical to the timed engine on every plane of every matrix.",
             f"GW Dynamic fast: ties by (row, col); identical to the stable reference on matrices "
             f"0..{min(CHECKED, WARMUP + count) - 1}.",
             ""]
    for e in ("GW Static", "GW Dynamic", "WWFA"):
        lines.append(f"{e}")
        lines.append(f"  {'setup':9s} {'T timed':>9s} {'T fast':>9s} {'saved':>7s}   {'N timed':>8s} {'N fast':>8s}"
                     f"   {'C timed':>8s} {'C fast':>8s}")
        for s in order:
            r = mean.loc[(e, s)]
            lines.append(f"  {s:9s} {r[('time_ms', 'timed')]:9.1f} {r[('time_ms', 'fast')]:9.1f} "
                         f"{100 * (1 - r[('time_ms', 'fast')] / r[('time_ms', 'timed')]):6.1f}%   "
                         f"{r[('N', 'timed')]:8.1f} {r[('N', 'fast')]:8.1f}   "
                         f"{r[('C', 'timed')]:8.1f} {r[('C', 'fast')]:8.1f}")
        lines.append("")
    lines.append(f"total wall time {time.time() - t0:.0f} s")
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    say("done\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
