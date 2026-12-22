#include "gws.h"
#ifdef COUNT
unsigned long long cnt_sort, cnt_sweep, cnt_aug, cnt_rows, cnt_flip;
#define CNT(x) (x)++
#else
#define CNT(x)
#endif

int gws(int m, idx_t er[MMAX], idx_t ec[MMAX], val_t ev[MMAX], val_t weight[KMAX], idx_t perm[KMAX][NP])
{
    static idx_t s_id[MMAX], tmp[MMAX];          /* sorted list of entry ids */
    static idx_t a_id[MMAX];                     /* row adjacency lists (entry ids) */
    static idx_t a_start[NP], a_len[NP];
    static idx_t r2e[NP], c2r[NP];               /* matching: entry of each row, row of each column */
    static idx_t queue[NP], vfrom[NP], veid[NP];
    static uint32_t vstamp[NP];

    /* 1. stable merge sort of the entry ids by value, largest first (bottom-up) */
    for (int e = 0; e < m; e++)
        s_id[e] = (idx_t)e;
    for (int width = 1; width < m; width *= 2) {
        for (int lo = 0; lo < m; lo += 2 * width) {
            int mid = lo + width < m ? lo + width : m;
            int hi = lo + 2 * width < m ? lo + 2 * width : m;
            int i = lo, j = mid, k = lo;
            while (i < mid && j < hi) {
                CNT(cnt_sort);
                if (ev[s_id[j]] > ev[s_id[i]]) tmp[k++] = s_id[j++];
                else tmp[k++] = s_id[i++];
            }
            while (i < mid) tmp[k++] = s_id[i++];
            while (j < hi) tmp[k++] = s_id[j++];
        }
        for (int e = 0; e < m; e++)
            s_id[e] = tmp[e];
    }
    /* row adjacency lists: the entries are row-major, so row r owns a contiguous run */
    for (int r = 0; r < NP; r++)
        a_len[r] = 0;
    for (int e = 0; e < m; e++) {
        a_id[e] = (idx_t)e;
        a_len[er[e]]++;
    }
    int acc = 0;
    for (int r = 0; r < NP; r++) {
        a_start[r] = (idx_t)acc;
        acc += a_len[r];
        vstamp[r] = 0;
    }
    uint32_t stamp = 0;
    int L = m, K = 0;

    for (;;) {
        for (int r = 0; r < NP; r++) {
            r2e[r] = NONE;
            c2r[r] = NONE;
        }
        /* 2a. greedy sweep of the live entries, dropping drained ones (order kept) */
        int w = 0, found = 0;
        for (int i = 0; i < L; i++) {
            idx_t e = s_id[i];
            CNT(cnt_sweep);
            if (ev[e] > 0) {
                s_id[w++] = e;
                idx_t r = er[e], c = ec[e];
                if (r2e[r] == NONE && c2r[c] == NONE) {
                    r2e[r] = e;
                    c2r[c] = r;
                    found++;
                }
            }
        }
        L = w;
        if (found == 0)
            break;
        /* 2b. a BFS augmenting path for every unmatched row */
        for (int r = 0; r < NP; r++) {
            if (r2e[r] != NONE)
                continue;
            stamp++;
            CNT(cnt_rows);
            queue[0] = (idx_t)r;
            int qf = 0, qb = 1;
            int fc = -1;
            while (qf < qb) {
                idx_t cur = queue[qf++];
                int start = a_start[cur], end = start + a_len[cur];
                int wp = start, t = start, stop = 0;
                while (t < end) {
                    idx_t e = a_id[t++];
                    CNT(cnt_aug);
                    if (ev[e] > 0) {
                        a_id[wp++] = e;
                        idx_t c = ec[e];
                        if (vstamp[c] != stamp) {
                            vstamp[c] = stamp;
                            vfrom[c] = cur;
                            veid[c] = e;
                            if (c2r[c] == NONE) {
                                fc = c;
                                stop = 1;
                                break;
                            }
                            queue[qb++] = c2r[c];
                        }
                    }
                }
                while (t < end)                   /* keep the unread tail of the row */
                    a_id[wp++] = a_id[t++];
                a_len[cur] = (idx_t)(wp - start);
                if (stop)
                    break;
            }
            if (fc >= 0) {                        /* flip the path back to row r */
                int c = fc;
                for (;;) {
                    idx_t pr = vfrom[c];
                    CNT(cnt_flip);
                    idx_t pe = r2e[pr];
                    r2e[pr] = veid[c];
                    c2r[c] = pr;
                    if (pe == NONE)
                        break;
                    c = ec[pe];
                }
            }
        }
        /* 2c. weight = smallest matched value; subtract it from every matched entry */
        val_t step = 0;
        int any = 0;
        for (int r = 0; r < NP; r++) {
            idx_t e = r2e[r];
            if (e != NONE && (!any || ev[e] < step)) {
                step = ev[e];
                any = 1;
            }
        }
        if (!any || step == 0)
            break;
        for (int r = 0; r < NP; r++) {
            idx_t e = r2e[r];
            if (e != NONE) {
                ev[e] -= step;
                perm[K][r] = ec[e];
            } else {
                perm[K][r] = NONE;
            }
        }
        weight[K] = step;
        K++;
    }
    return K;
}
