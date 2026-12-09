"""Where does an extraction of GW Dynamic and of WWFA spend its time?
(Chen's notes of 2026-12-08 on Table 6, O29 in the paper changelog: both engines visit all n^2 cells of R
at every extraction, GW Dynamic to find the non-zero entries before sorting them, WWFA to sweep the wrapped
diagonals. A sparse version would visit only the m non-zero entries. Before building one, measure what share
of the time the full scans take.)

The engines are re-run here phase by phase, each phase a separate Numba kernel timed from Python, with the
same logic as the timed engines (src/algorithms/sorted_array_matching._jit_decompose_sorted_dynamic and
src/algorithms/wwfa._jit_decompose_wwfa). The number of configurations is checked against the real engine
on every matrix, so the replica extracts the same configurations. Phase times include a little Python call
overhead, so the real engine's total time is recorded next to them.

GW Dynamic phases: scan (visit all n^2 cells, collect the m non-zeros), sort (argsort of the m values),
greedy (the sweep), augment (BFS repair of the rows the sweep left unmatched), step (lambda and subtraction).
WWFA phases: sweep (the wrapped-diagonal kernel, all n^2 cells), step.
Counts: m per extraction, rows left unmatched by the greedy sweep, rows the BFS dequeued.
Euler split (heuristic_ruined, as the campaigns): every split to depth 4 timed in parts, the odd-S matching,
the set-up before the walk (dense arrays, pair counts over all n^2 cells, per-vertex sorts; k_split_prep is
that code without the walk) and the whole split; the walk is the whole split minus the set-up. GW Static's
real time is recorded for comparison, and T_parallel at depth 4 is T_split plus the slowest component.

Matrices: the paper's uniform workload, n = 256, k = 256, max weight 64, matrix i seeded 42 + i. Matrix 0 is
a warm-up (JIT compilation) and is dropped. Each matrix is profiled unsplit and at Euler depth 4
(split_method heuristic_ruined, as the campaigns), on all 16 component matrices.
Timed: needs an idle machine.

Usage: python agent_scripts/profile_engine_scans.py [first=1] [last=10]
Output: run/engine_scan_profile_2026_12/profile.csv and summary.txt.
"""
import sys
import time

import numpy as np
import pandas as pd
from numba import njit

from _paths import REPO  # repository-relative paths
from src.algorithms.euler_splitting import _euler_split_heuristic_fast, _extract_one_perm
from src.algorithms.sorted_array_matching import (_jit_decompose_sorted_dynamic_dense as _jit_decompose_sorted_dynamic,
                                                  _jit_decompose_sorted_static_dense as _jit_decompose_sorted_static)
from src.algorithms.wwfa import _jit_decompose_wwfa_dense as _jit_decompose_wwfa, _kernel as wwfa_kernel
from src.utils.matrix_generator import generate_matrix

OUT = REPO / "run" / "engine_scan_profile_2026_12"
TOL = 1e-9
DEPTH = 4


# ---------------------------------------------------------------- GW Dynamic, phase by phase
@njit(cache=True)
def k_scan(matrix, tol):
    n = matrix.shape[0]
    m = 0
    for i in range(n):
        for j in range(n):
            if matrix[i, j] > tol:
                m += 1
    rows = np.empty(m, dtype=np.int64)
    cols = np.empty(m, dtype=np.int64)
    vals = np.empty(m, dtype=np.float64)
    q = 0
    for i in range(n):
        for j in range(n):
            if matrix[i, j] > tol:
                rows[q] = i
                cols[q] = j
                vals[q] = matrix[i, j]
                q += 1
    return rows, cols, vals


@njit(cache=True)
def k_sort(rows, cols, vals):
    idx = np.argsort(-vals)
    return rows[idx], cols[idx]


@njit(cache=True)
def k_greedy(s_rows, s_cols, n):
    row_to_col = np.full(n, -1, dtype=np.int64)
    col_to_row = np.full(n, -1, dtype=np.int64)
    for q in range(s_rows.shape[0]):
        r = s_rows[q]
        c = s_cols[q]
        if row_to_col[r] == -1 and col_to_row[c] == -1:
            row_to_col[r] = c
            col_to_row[c] = r
    return row_to_col, col_to_row


@njit(cache=True)
def k_augment(row_to_col, col_to_row, matrix, n, tol):
    """The BFS repair of _jit_greedy_augmented_match; returns (unmatched rows, rows dequeued)."""
    bfs_queue = np.empty(n, dtype=np.int64)
    visited_col = np.empty(n, dtype=np.int64)
    unmatched = 0
    dequeued = 0
    for r in range(n):
        if row_to_col[r] != -1:
            continue
        unmatched += 1
        for j in range(n):
            visited_col[j] = -1
        bfs_queue[0] = r
        q_front = 0
        q_back = 1
        found_col = -1
        while q_front < q_back:
            cur = bfs_queue[q_front]
            q_front += 1
            dequeued += 1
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
    return unmatched, dequeued


@njit(cache=True)
def k_step(matrix, row_to_col, tol):
    n = matrix.shape[0]
    step = np.inf
    k = 0
    for r in range(n):
        c = row_to_col[r]
        if c != -1:
            k += 1
            if matrix[r, c] < step:
                step = matrix[r, c]
    if k == 0 or step <= tol:
        return False
    for r in range(n):
        c = row_to_col[r]
        if c != -1:
            v = matrix[r, c] - step
            matrix[r, c] = v if v > 0.0 else 0.0
    return True


def profile_gwd(M):
    R = M.copy()
    n = R.shape[0]
    t = dict(scan=0.0, sort=0.0, greedy=0.0, augment=0.0, step=0.0)
    N = 0
    m_sum = unmatched_sum = dequeued_sum = 0
    pc = time.perf_counter
    while True:
        a = pc(); rows, cols, vals = k_scan(R, TOL); b = pc(); t["scan"] += b - a
        if rows.shape[0] == 0:
            break
        a = pc(); s_rows, s_cols = k_sort(rows, cols, vals); b = pc(); t["sort"] += b - a
        a = pc(); r2c, c2r = k_greedy(s_rows, s_cols, n); b = pc(); t["greedy"] += b - a
        a = pc(); un, dq = k_augment(r2c, c2r, R, n, TOL); b = pc(); t["augment"] += b - a
        a = pc(); ok = k_step(R, r2c, TOL); b = pc(); t["step"] += b - a
        if not ok:
            break
        N += 1
        m_sum += rows.shape[0]
        unmatched_sum += un
        dequeued_sum += dq
    a = pc(); w, _ = _jit_decompose_sorted_dynamic(M.copy(), 0, TOL); real = pc() - a
    assert len(w) == N, ("GW Dynamic replica differs", len(w), N)
    return dict(N=N, real_ms=1e3 * real, **{f"{k}_ms": 1e3 * v for k, v in t.items()},
                mean_m=m_sum / N, unmatched_per_ext=unmatched_sum / N, dequeued_per_ext=dequeued_sum / N)


# ---------------------------------------------------------------- WWFA, phase by phase
@njit(cache=True)
def k_count(matrix, tol):
    n = matrix.shape[0]
    m = 0
    for i in range(n):
        for j in range(n):
            if matrix[i, j] > tol:
                m += 1
    return m


@njit(cache=True)
def k_wwfa_step(matrix, rows, cols):
    m = rows.shape[0]
    lam = np.inf
    for k in range(m):
        v = matrix[rows[k], cols[k]]
        if v < lam:
            lam = v
    for k in range(m):
        v = matrix[rows[k], cols[k]] - lam
        matrix[rows[k], cols[k]] = v if v > 0.0 else 0.0
    return lam


def profile_wwfa(M):
    R = M.copy()
    n = R.shape[0]
    t = dict(sweep=0.0, step=0.0)
    N = 0
    m_sum = 0
    pc = time.perf_counter
    while True:
        m_sum += k_count(R, TOL)  # not timed: only to report m
        a = pc(); rows, cols = wwfa_kernel(R, n, TOL, 2, N % n); b = pc(); t["sweep"] += b - a
        if rows.shape[0] == 0:
            break
        a = pc(); lam = k_wwfa_step(R, rows, cols); b = pc(); t["step"] += b - a
        if lam <= TOL:
            break
        N += 1
    a = pc(); w, _ = _jit_decompose_wwfa(M.copy(), n, TOL, 0); real = pc() - a
    assert len(w) == N, ("WWFA replica differs", len(w), N)
    return dict(N=N, real_ms=1e3 * real, **{f"{k}_ms": 1e3 * v for k, v in t.items()},
                mean_m=m_sum / max(N, 1))


# ---------------------------------------------------------------- Euler split, phase by phase
@njit(cache=True)
def k_split_prep(M):
    """The set-up of _euler_split_heuristic_fast_jit before its walk: the dense arrays, the pair counts
    (a visit of all n^2 cells) and the per-vertex sorts of tier 2. Same code, without the walk."""
    n = M.shape[0]
    cnt = np.zeros((n, n), dtype=np.int64)
    deg = np.zeros(2 * n, dtype=np.int64)
    nnz_per_row = np.zeros(n, dtype=np.int64)
    nnz_per_col = np.zeros(n, dtype=np.int64)
    for i in range(n):
        for j in range(n):
            k = M[i, j]
            if k > 0:
                cnt[i, j] = k
                deg[i] += k
                deg[n + j] += k
                nnz_per_row[i] += 1
                nnz_per_col[j] += 1
    dir_arr = np.zeros((n, n), dtype=np.int8)
    red = np.zeros((n, n), dtype=np.int64)
    blue = np.zeros((n, n), dtype=np.int64)
    cap_r = nnz_per_row.max()
    cap_c = nnz_per_col.max()
    empty_r = np.empty((n, cap_r), dtype=np.int32)
    empty_c = np.empty((n, cap_c), dtype=np.int32)
    vals_buf = np.empty(n, dtype=np.int64)
    idx_buf = np.empty(n, dtype=np.int32)
    acc = 0
    for i in range(n):
        m = 0
        for j in range(n):
            if cnt[i, j] > 0:
                vals_buf[m] = -M[i, j]
                idx_buf[m] = j
                m += 1
        order = np.argsort(vals_buf[:m])
        for q in range(m):
            empty_r[i, q] = idx_buf[order[q]]
        acc += m
    for j in range(n):
        m = 0
        for i in range(n):
            if cnt[i, j] > 0:
                vals_buf[m] = -M[i, j]
                idx_buf[m] = np.int32(i)
                m += 1
        order = np.argsort(vals_buf[:m])
        for q in range(m):
            empty_c[j, q] = idx_buf[order[q]]
        acc += m
    return acc + dir_arr[0, 0] + red[0, 0] + blue[0, 0] + deg[0] + empty_r[0, 0] + empty_c[0, 0]


def split_profiled(M):
    """euler_split_once(M, 'heuristic_ruined'), timed in parts: the odd-S matching, the set-up (counts and
    sorts) and the whole heuristic split; the walk is the whole split minus its set-up."""
    pc = time.perf_counter
    S = int(M.sum(axis=1).max())
    t_match = 0.0
    perm = None
    if S % 2 == 1:
        a = pc(); perm, M = _extract_one_perm(M); t_match = pc() - a
    a = pc(); k_split_prep(M); t_prep = pc() - a
    a = pc(); red, blue = _euler_split_heuristic_fast(M, ruined_tier=1); t_full = pc() - a
    if perm is not None:
        red = red + perm
    return (np.asarray(red, dtype=np.int64), np.asarray(blue, dtype=np.int64),
            dict(S=S, nnz=int((M > 0).sum()), match_ms=1e3 * t_match, prep_ms=1e3 * t_prep,
                 walk_ms=1e3 * max(t_full - t_prep, 0.0), split_ms=1e3 * (t_match + t_full)))


# ---------------------------------------------------------------- driver
def components(D, i, split_rows):
    leaves = [D]
    for level in range(1, DEPTH + 1):
        nxt = []
        for c, M in enumerate(leaves):
            r, b, info = split_profiled(M)
            assert np.array_equal(r + b, M)
            split_rows.append(dict(matrix=i, level=level, component=c, **info))
            nxt += [r, b]
        leaves = nxt
    return leaves


def main():
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    last = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    rows = []
    split_rows = []
    t0 = time.time()
    for i in [0] + list(range(first, last + 1)):   # matrix 0: warm-up, dropped
        D = np.round(generate_matrix(n=256, k=256, max_weight=64.0,
                                     rng=np.random.default_rng(42 + i))).astype(np.int64)
        setups = [("unsplit", 0, D)] + [("euler4", c, M) for c, M in enumerate(components(D, i, split_rows))]
        for setup, comp, M in setups:
            Mf = M.astype(np.float64)
            nnz = int((M > 0).sum())
            for engine, fn in (("GW Dynamic", profile_gwd), ("WWFA", profile_wwfa)):
                r = fn(Mf)
                rows.append(dict(matrix=i, setup=setup, component=comp, engine=engine, nnz=nnz, **r))
            a = time.perf_counter(); w, _ = _jit_decompose_sorted_static(Mf.copy(), 0, TOL)
            rows.append(dict(matrix=i, setup=setup, component=comp, engine="GW Static", nnz=nnz, N=len(w),
                             real_ms=1e3 * (time.perf_counter() - a)))
        print(f"matrix {i} done ({time.time() - t0:.0f} s)", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "profile.csv", index=False)
    df = df[df.matrix != 0]
    sp = pd.DataFrame(split_rows)
    sp.to_csv(OUT / "split_profile.csv", index=False)
    sp = sp[sp.matrix != 0]

    lines = [f"{df.matrix.nunique()} matrices (seeds 42+{first}..42+{last}), n = 256; matrix 0 dropped as warm-up.", ""]
    # Euler split to depth 4: T_split = sum over levels of the slowest split (as the campaigns time it)
    slow = sp.loc[sp.groupby(["matrix", "level"]).split_ms.idxmax()]
    per = slow.groupby("matrix")[["match_ms", "prep_ms", "walk_ms", "split_ms"]].sum()
    lines.append(f"Euler split to depth {DEPTH}: T_split {per.split_ms.mean():.1f} ms, of which odd-S matchings "
                 f"{per.match_ms.mean():.1f} ms, set-up (dense arrays, n^2 pair counts, per-vertex sorts) "
                 f"{per.prep_ms.mean():.1f} ms, walks {per.walk_ms.mean():.1f} ms")
    lev = sp.groupby("level")[["nnz", "match_ms", "prep_ms", "walk_ms"]].mean()
    lev["nnz/n^2"] = lev.nnz / 256**2
    lines.append("   mean per split, by level:\n" + lev.round(3).to_string())
    lines.append("")
    # T_parallel at depth 4 = T_split + slowest component, per engine
    for engine in ("GW Static", "GW Dynamic", "WWFA"):
        e = df[(df.engine == engine) & (df.setup == "euler4")]
        leaf = e.groupby("matrix").real_ms.max()
        unsplit = df[(df.engine == engine) & (df.setup == "unsplit")].set_index("matrix").real_ms
        lines.append(f"{engine}: unsplit {unsplit.mean():.1f} ms; depth 4: T_split {per.split_ms.mean():.1f} ms "
                     f"+ slowest component {leaf.mean():.1f} ms "
                     f"(T_split is {100 * (per.split_ms / (per.split_ms + leaf)).mean():.0f}% of T_parallel)")
    lines.append("")
    for engine, phases in (("GW Dynamic", ["scan", "sort", "greedy", "augment", "step"]), ("WWFA", ["sweep", "step"])):
        e = df[df.engine == engine]
        for setup in ("unsplit", "euler4"):
            s = e[e.setup == setup]
            if setup == "euler4":   # the slowest component of each matrix, as T_parallel counts it
                s = s.loc[s.groupby("matrix").real_ms.idxmax()]
            tot = s[[f"{p}_ms" for p in phases]].sum(axis=1)
            shares = {p: (s[f"{p}_ms"] / tot).mean() for p in phases}
            lines.append(f"{engine}, {setup}{' (slowest component)' if setup == 'euler4' else ''}: "
                         f"N = {s.N.mean():.0f}, real engine {s.real_ms.mean():.1f} ms, phases summed {tot.mean():.1f} ms, "
                         f"mean m / n^2 = {(s.mean_m / 256**2).mean():.3f}")
            lines.append("   share of time: " + ", ".join(f"{p} {100 * v:.1f}%" for p, v in shares.items()))
            if engine == "GW Dynamic":
                lines.append(f"   per extraction: rows unmatched after the sweep {s.unmatched_per_ext.mean():.2f}, "
                             f"rows dequeued by the BFS {s.dequeued_per_ext.mean():.1f}")
        lines.append("")
    text = "\n".join(lines)
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
