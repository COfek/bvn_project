/* Check of gws.c against the Python reference (vectors from gen_vectors.py); also the Bambu testbench.
 * Arguments: vector file, number of components. */
#include <stdio.h>
#include <stdlib.h>
#include "gws.h"
#ifdef COUNT
extern unsigned long long cnt_sort, cnt_sweep, cnt_aug, cnt_rows, cnt_flip;
#endif

static idx_t er[MMAX], ec[MMAX];
static val_t ev[MMAX], weight[KMAX], want_w[KMAX];
static idx_t perm[KMAX][NP], want_p[KMAX][NP];

int main(int argc, char **argv)
{
    if (argc < 3) return 2;
    FILE *f = fopen(argv[1], "r");
    if (!f) { perror(argv[1]); return 2; }
    int cases = atoi(argv[2]), n, m, k, bad = 0;
    for (int q = 0; q < cases && fscanf(f, "%d %d %d", &n, &m, &k) == 3; q++) {
        if (n != NP || m > MMAX || k > KMAX) { fprintf(stderr, "sizes\n"); return 2; }
        for (int e = 0; e < m; e++) {
            int r, c, v;
            if (fscanf(f, "%d %d %d", &r, &c, &v) != 3) return 2;
            er[e] = (idx_t)r; ec[e] = (idx_t)c; ev[e] = (val_t)v;
        }
        for (int t = 0; t < k; t++) {
            int x;
            if (fscanf(f, "%d", &x) != 1) return 2;
            want_w[t] = (val_t)x;
            for (int r = 0; r < NP; r++) { if (fscanf(f, "%d", &x) != 1) return 2; want_p[t][r] = (idx_t)x; }
        }
        int K = gws(m, er, ec, ev, weight, perm);
        int ok = K == k, C = 0;
        for (int t = 0; t < K && t < KMAX; t++) C += weight[t];
        for (int t = 0; ok && t < k; t++) {
            if (weight[t] != want_w[t]) ok = 0;
            for (int r = 0; r < NP; r++) if (perm[t][r] != want_p[t][r]) ok = 0;
        }
        for (int e = 0; e < m; e++) if (ev[e]) ok = 0;    /* matrix fully served */
        printf("component %d: m=%d K=%d C=%d %s\n", q, m, K, C, ok ? "ok" : "DIFFERS");
#ifdef COUNT
        printf("  merge steps %llu, sweep reads %llu, augment rows %llu, augment reads %llu, path flips %llu\n",
               cnt_sort, cnt_sweep, cnt_rows, cnt_aug, cnt_flip);
        cnt_sort = cnt_sweep = cnt_aug = cnt_rows = cnt_flip = 0;
#endif
        bad += !ok;
    }
    return bad != 0;
}
