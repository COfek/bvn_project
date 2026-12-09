import time
from typing import List, Tuple

import numpy as np
from numba import jit


@jit(nopython=True, nogil=True)
def _jit_greedy_augmented_match(
    sorted_vals: np.ndarray,
    sorted_rows: np.ndarray,
    sorted_cols: np.ndarray,
    matrix: np.ndarray,
    n: int,
    tol: float,
) -> List[Tuple[int, int]]:
    """
    Maximum matching via greedy pass followed by BFS augmenting paths.

    Phase 1 – O(nnz) greedy sweep in descending-weight order.
    Phase 2 – BFS augmenting paths for any row still unmatched after Phase 1.

    By Birkhoff's theorem every doubly-stochastic matrix has a perfect matching,
    so Phase 2 will always find augmenting paths and return a full size-n matching
    as long as the residue matrix is non-zero.

    Returns a list of (row, col) pairs, one per matched row.
    """
    row_to_col = np.full(n, -1, dtype=np.int64)
    col_to_row = np.full(n, -1, dtype=np.int64)

    # ------------------------------------------------------------------
    # Phase 1: greedy sweep through pre-sorted edges
    # ------------------------------------------------------------------
    for i in range(len(sorted_vals)):
        r = int(sorted_rows[i])
        c = int(sorted_cols[i])
        if row_to_col[r] == -1 and col_to_row[c] == -1:
            row_to_col[r] = c
            col_to_row[c] = r

    # ------------------------------------------------------------------
    # Phase 2: BFS augmenting paths for any remaining unmatched rows
    # ------------------------------------------------------------------
    bfs_queue = np.empty(n, dtype=np.int64)
    visited_col = np.empty(n, dtype=np.int64)  # stores the row that visited each col

    for r in range(n):
        if row_to_col[r] != -1:
            continue  # already matched

        # Initialise BFS state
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
                        # Free column found — augmenting path ends here
                        found_col = c
                        stop = True
                        break
                    # Follow matched edge to the row that owns column c
                    bfs_queue[q_back] = col_to_row[c]
                    q_back += 1
            if stop:
                break

        if found_col != -1:
            # Flip the augmenting path from found_col back to the unmatched row r
            c = found_col
            while True:
                prev_r = int(visited_col[c])
                prev_c = int(row_to_col[prev_r])
                row_to_col[prev_r] = c
                col_to_row[c] = prev_r
                if prev_c == -1:
                    break  # reached the originally unmatched row
                c = prev_c

    # Build result list
    matches = []
    for r in range(n):
        if row_to_col[r] != -1:
            matches.append((int(r), int(row_to_col[r])))
    return matches


@jit(nopython=True, nogil=True)
def _jit_greedy_match_loop(
    sorted_vals: np.ndarray,
    sorted_rows: np.ndarray,
    sorted_cols: np.ndarray,
    n: int,
) -> List[Tuple[int, int]]:
    """
    Phase-1-only greedy loop (kept for reference / backward compatibility).
    Produces a *maximal* but not necessarily *maximum* matching.
    """
    row_occupied = np.zeros(n, dtype=np.int8)
    col_occupied = np.zeros(n, dtype=np.int8)
    matches = []
    for i in range(len(sorted_vals)):
        r = sorted_rows[i]
        c = sorted_cols[i]
        if row_occupied[r] == 0 and col_occupied[c] == 0:
            matches.append((int(r), int(c)))
            row_occupied[r] = 1
            col_occupied[c] = 1
            if len(matches) == n:
                break
    return matches


def sorted_array_matching(matrix: np.ndarray) -> List[Tuple[int, int]]:
    """
    Single matching step: sort all non-zero edges descending, then run
    greedy + augmenting paths to obtain a maximum (size-n) matching.
    """
    n = matrix.shape[0]
    rows, cols = np.nonzero(matrix)
    if len(rows) == 0:
        return []

    vals = matrix[rows, cols]
    sort_idx = np.argsort(-vals)
    s_vals = vals[sort_idx]
    s_rows = rows[sort_idx]
    s_cols = cols[sort_idx]

    return _jit_greedy_augmented_match(s_vals, s_rows, s_cols, matrix, n, 1e-9)


def run_full_decomposition(matrix: np.ndarray):
    """Full BvN decomposition using the Sorted Array method."""
    residue = matrix.copy()
    n = residue.shape[0]
    permutations = []
    start_time = time.perf_counter()

    while np.max(residue) > 1e-9:
        match_indices = sorted_array_matching(residue)
        if not match_indices:
            break

        w = min(residue[r, c] for r, c in match_indices)
        perm_mask = np.zeros_like(matrix)
        for r, c in match_indices:
            residue[r, c] -= w
            perm_mask[r, c] = 1.0
        permutations.append((w, perm_mask))

    end_time = time.perf_counter()
    return permutations, (end_time - start_time) * 1000


@jit(nopython=True, nogil=True)
def _jit_decompose_sorted_dynamic_dense(
    matrix: np.ndarray, strategy_int: int = 0, tol: float = 1e-9
) -> Tuple[List[float], List[List[Tuple[int, int]]]]:
    """
    JIT-compiled BvN decomposition with dynamic sorted-array matching.

    At every iteration:
      1. Extract non-zero entries and sort them descending.
      2. Run greedy + BFS augmenting paths to get a full size-n matching.
      3. Peel λ from all matched entries; λ is min/median/max of matched
         weights according to strategy_int (0=min, 1=median, 2=max).

    Re-sorting every iteration keeps match quality high (≈ Hungarian iterations)
    while each matching step is O(n² log n) instead of O(n³).
    """
    n = matrix.shape[0]
    weights = []
    all_matches = []

    while True:
        # 1. Extract and sort non-zero entries
        rows, cols = np.nonzero(matrix > tol)
        if len(rows) == 0:
            break

        vals = np.empty(len(rows), dtype=matrix.dtype)
        for k in range(len(rows)):
            vals[k] = matrix[rows[k], cols[k]]

        sort_idx = np.argsort(-vals)
        s_rows = rows[sort_idx]
        s_cols = cols[sort_idx]
        s_vals = vals[sort_idx]

        # 2. Maximum matching: greedy + augmenting paths
        matches = _jit_greedy_augmented_match(s_vals, s_rows, s_cols, matrix, n, tol)

        if len(matches) == 0:
            break

        # 3. Find step size λ according to strategy
        m = len(matches)
        matched_w = np.empty(m, dtype=np.float64)
        for idx in range(m):
            r, c = matches[idx]
            matched_w[idx] = matrix[r, c]

        if strategy_int == 2:  # max
            step = 0.0
            for idx in range(m):
                if matched_w[idx] > step:
                    step = matched_w[idx]
        elif strategy_int == 1:  # median
            sorted_w = np.sort(matched_w)
            step = sorted_w[m // 2]
        else:  # min (default, strategy_int == 0)
            step = np.inf
            for idx in range(m):
                if matched_w[idx] < step:
                    step = matched_w[idx]

        if step <= tol:
            break

        # 4. Subtract λ from all matched entries (clip at 0 for safety)
        formatted_matches = []
        for r, c in matches:
            matrix[r, c] = max(0.0, matrix[r, c] - step)
            formatted_matches.append((int(r), int(c)))

        weights.append(step)
        all_matches.append(formatted_matches)

    return weights, all_matches


@jit(nopython=True, nogil=True)
def _jit_decompose_sorted_static_dense(
    matrix: np.ndarray, strategy_int: int = 0, tol: float = 1e-9
) -> Tuple[List[float], List[List[Tuple[int, int]]]]:
    """
    JIT-compiled BvN decomposition with static sorted-array matching.

    Non-zero entries are extracted and sorted ONCE at the start; the sort order
    is reused across all iterations (values are updated, order is not refreshed).
    This saves the O(nnz log nnz) sort cost per iteration at the expense of
    potentially stale ordering as the matrix evolves.

    Each iteration still obtains a maximum matching via greedy + augmenting paths.
    strategy_int: 0=min (standard BvN), 1=median, 2=max.
    """
    n = matrix.shape[0]
    weights = []
    all_matches = []

    # --- One-time extraction and sort ---
    rows, cols = np.nonzero(matrix > tol)
    if len(rows) == 0:
        return weights, all_matches

    vals = np.empty(len(rows), dtype=matrix.dtype)
    for k in range(len(rows)):
        vals[k] = matrix[rows[k], cols[k]]

    sort_idx = np.argsort(-vals)
    s_rows = rows[sort_idx]
    s_cols = cols[sort_idx]
    s_vals = vals[sort_idx]  # updated each iteration, but never re-sorted
    num_edges = len(s_vals)

    while True:
        # ----------------------------------------------------------
        # Phase 1: greedy sweep on the (possibly stale) sorted list
        # ----------------------------------------------------------
        row_to_col = np.full(n, -1, dtype=np.int64)
        col_to_row = np.full(n, -1, dtype=np.int64)

        for i in range(num_edges):
            if s_vals[i] > tol:
                r = int(s_rows[i])
                c = int(s_cols[i])
                if row_to_col[r] == -1 and col_to_row[c] == -1:
                    row_to_col[r] = c
                    col_to_row[c] = r

        # Check whether the greedy found anything at all
        total_greedy = 0
        for r in range(n):
            if row_to_col[r] != -1:
                total_greedy += 1
        if total_greedy == 0:
            break

        # ----------------------------------------------------------
        # Phase 2: BFS augmenting paths for unmatched rows
        # ----------------------------------------------------------
        bfs_queue = np.empty(n, dtype=np.int64)
        visited_col = np.empty(n, dtype=np.int64)

        for r in range(n):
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
                    prev_r = int(visited_col[c])
                    prev_c = int(row_to_col[prev_r])
                    row_to_col[prev_r] = c
                    col_to_row[c] = prev_r
                    if prev_c == -1:
                        break
                    c = prev_c

        # ----------------------------------------------------------
        # Find step λ using actual matrix values; strategy determines
        # whether we take min / median / max of matched weights.
        # ----------------------------------------------------------
        matched_w = np.empty(n, dtype=np.float64)
        m = 0
        for r in range(n):
            c = int(row_to_col[r])
            if c != -1:
                matched_w[m] = matrix[r, c]
                m += 1

        if m == 0:
            break

        if strategy_int == 2:  # max
            step = 0.0
            for idx in range(m):
                if matched_w[idx] > step:
                    step = matched_w[idx]
        elif strategy_int == 1:  # median
            sorted_w = np.sort(matched_w[:m])
            step = sorted_w[m // 2]
        else:  # min (default, strategy_int == 0)
            step = np.inf
            for idx in range(m):
                if matched_w[idx] < step:
                    step = matched_w[idx]

        if step <= tol:
            break

        # ----------------------------------------------------------
        # Subtract λ, update matrix and s_vals
        # ----------------------------------------------------------
        formatted_matches = []
        for r in range(n):
            c = int(row_to_col[r])
            if c != -1:
                matrix[r, c] = max(0.0, matrix[r, c] - step)
                formatted_matches.append((int(r), c))

        # Refresh s_vals from matrix so stale entries decay to zero
        for i in range(num_edges):
            s_vals[i] = matrix[s_rows[i], s_cols[i]]

        weights.append(step)
        all_matches.append(formatted_matches)

    return weights, all_matches


# ------------------------------------------------------------------
# No-augment variants (greedy Phase 1 only — partial / weak matchings)
# ------------------------------------------------------------------

def sorted_array_matching_noaug(matrix: np.ndarray) -> List[Tuple[int, int]]:
    """
    Single matching step: sort all non-zero edges descending, then run
    greedy-only (no augmenting paths). Returns a *maximal* but not
    necessarily *perfect* matching — similar in character to WFA.
    """
    n = matrix.shape[0]
    rows, cols = np.nonzero(matrix)
    if len(rows) == 0:
        return []

    vals = matrix[rows, cols]
    sort_idx = np.argsort(-vals)
    s_vals = vals[sort_idx]
    s_rows = rows[sort_idx]
    s_cols = cols[sort_idx]

    return _jit_greedy_match_loop(s_vals, s_rows, s_cols, n)


@jit(nopython=True, nogil=True)
def _jit_decompose_sorted_dynamic_noaug(
    matrix: np.ndarray, tol: float = 1e-9
) -> Tuple[List[float], List[List[Tuple[int, int]]]]:
    """
    JIT-compiled BvN decomposition with dynamic sorted-array matching,
    **without** augmenting paths.  Each iteration re-sorts non-zero edges
    and runs a greedy-only sweep (Phase 1), producing partial matchings.
    Cycle length will exceed S (weak decomposition).
    """
    n = matrix.shape[0]
    weights = []
    all_matches = []

    while True:
        rows, cols = np.nonzero(matrix > tol)
        if len(rows) == 0:
            break

        vals = np.empty(len(rows), dtype=matrix.dtype)
        for k in range(len(rows)):
            vals[k] = matrix[rows[k], cols[k]]

        sort_idx = np.argsort(-vals)
        s_rows = rows[sort_idx]
        s_cols = cols[sort_idx]
        s_vals = vals[sort_idx]

        # Phase 1 only — greedy, no BFS augmentation
        matches = _jit_greedy_match_loop(s_vals, s_rows, s_cols, n)

        if len(matches) == 0:
            break

        min_w = np.inf
        for r, c in matches:
            val = matrix[r, c]
            if val < min_w:
                min_w = val

        if min_w <= tol:
            break

        formatted_matches = []
        for r, c in matches:
            matrix[r, c] = max(0.0, matrix[r, c] - min_w)
            formatted_matches.append((int(r), int(c)))

        weights.append(min_w)
        all_matches.append(formatted_matches)

    return weights, all_matches


@jit(nopython=True, nogil=True)
def _jit_decompose_sorted_static_noaug(
    matrix: np.ndarray, tol: float = 1e-9
) -> Tuple[List[float], List[List[Tuple[int, int]]]]:
    """
    JIT-compiled BvN decomposition with static sorted-array matching,
    **without** augmenting paths.  Non-zero edges are sorted once; each
    iteration runs a greedy-only sweep over the (refreshed-value, fixed-order)
    edge list.  Produces partial matchings — weak decomposition.
    """
    n = matrix.shape[0]
    weights = []
    all_matches = []

    rows, cols = np.nonzero(matrix > tol)
    if len(rows) == 0:
        return weights, all_matches

    vals = np.empty(len(rows), dtype=matrix.dtype)
    for k in range(len(rows)):
        vals[k] = matrix[rows[k], cols[k]]

    sort_idx = np.argsort(-vals)
    s_rows = rows[sort_idx]
    s_cols = cols[sort_idx]
    s_vals = vals[sort_idx]
    num_edges = len(s_vals)

    while True:
        # Phase 1 only: greedy sweep on the (possibly stale) sorted list
        row_to_col = np.full(n, -1, dtype=np.int64)
        col_to_row = np.full(n, -1, dtype=np.int64)

        for i in range(num_edges):
            if s_vals[i] > tol:
                r = int(s_rows[i])
                c = int(s_cols[i])
                if row_to_col[r] == -1 and col_to_row[c] == -1:
                    row_to_col[r] = c
                    col_to_row[c] = r

        total_greedy = 0
        for r in range(n):
            if row_to_col[r] != -1:
                total_greedy += 1
        if total_greedy == 0:
            break

        min_w = np.inf
        for r in range(n):
            c = int(row_to_col[r])
            if c != -1:
                val = matrix[r, c]
                if val < min_w:
                    min_w = val

        if min_w <= tol:
            break

        formatted_matches = []
        for r in range(n):
            c = int(row_to_col[r])
            if c != -1:
                matrix[r, c] = max(0.0, matrix[r, c] - min_w)
                formatted_matches.append((int(r), c))

        for i in range(num_edges):
            s_vals[i] = matrix[s_rows[i], s_cols[i]]

        weights.append(min_w)
        all_matches.append(formatted_matches)

    return weights, all_matches


# ------------------------------------------------------------------
# Fast engines (2026-12-08). The engines above, renamed *_dense, are the ones the campaigns up to
# 2026-11 timed. These make the same choices with less work (agent_scripts/fast_engines.py checks it):
#   * Augment reads each dequeued row's non-zero columns from an adjacency list (columns ascending,
#     as the dense scan visits them; columns that reach 0 are dropped when met), not all n cells.
#   * GW Static drops entries that reach 0 from its sorted list as the sweep passes them (order kept),
#     so a sweep walks the non-zero entries, not all m_0 entries of D. Same configurations.
#   * GW Dynamic keeps its sorted list: an extraction lowers only the n matched entries, all by the
#     same step, so the unmatched and the matched entries each stay in order, and one merge restores
#     the list, O(m) instead of an n^2 visit and a sort. Equal values are ordered by (row, col) (the
#     dense engine's unstable sort left them in no fixed order), so its configurations can differ
#     slightly from the dense engine's; with the same tie rule they are identical.
# ------------------------------------------------------------------


@jit(nopython=True, nogil=True, cache=True)
def _build_adj(rows, cols, n):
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

@jit(nopython=True, nogil=True, cache=True)
def _augment_sparse(matrix, n, tol, row_to_col, col_to_row, adj_cols, adj_start, adj_len,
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

@jit(nopython=True, nogil=True, cache=True)
def _step_and_subtract(matrix, n, row_to_col, strategy_int, tol, matched_w, weights, all_matches):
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

@jit(nopython=True, nogil=True, cache=True)
def _jit_decompose_sorted_static(matrix, strategy_int=0, tol=1e-9):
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
    adj_cols, adj_start, adj_len = _build_adj(rows, cols, n)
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
        stamp = _augment_sparse(matrix, n, tol, row_to_col, col_to_row, adj_cols, adj_start, adj_len,
                        bfs_queue, visited_from, visit_stamp, stamp)
        if _step_and_subtract(matrix, n, row_to_col, strategy_int, tol, matched_w, weights, all_matches) <= tol:
            break
    return weights, all_matches

@jit(nopython=True, nogil=True, cache=True)
def _jit_decompose_sorted_dynamic(matrix, strategy_int=0, tol=1e-9):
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
    adj_cols, adj_start, adj_len = _build_adj(rows, cols, n)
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
        stamp = _augment_sparse(matrix, n, tol, row_to_col, col_to_row, adj_cols, adj_start, adj_len,
                        bfs_queue, visited_from, visit_stamp, stamp)
        if _step_and_subtract(matrix, n, row_to_col, strategy_int, tol, matched_w, weights, all_matches) <= tol:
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
