/* Bambu co-simulation testbench: runs the first CASES planes of the vector file through the
 * synthesized circuit and checks every output against the Python engine's decomposition. */
#include <stdio.h>
#include <stdlib.h>
#include "wwfa_bin.h"
/* arguments: vector file, number of cases */
int main(int argc, char **argv)
{
    if (argc < 3) return 2;
    int CASES = atoi(argv[2]);
    FILE *f = fopen(argv[1], "r");
    if (!f) { perror(argv[1]); return 2; }
    static mask_t sup[NP], mm[MAXK][NP], want[MAXK][NP];
    int n, k, bad = 0;
    for (int c = 0; c < CASES && fscanf(f, "%d %d", &n, &k) == 2; c++) {
        unsigned long long x;
        for (int d = 0; d < NP; d++) { if (fscanf(f, "%llu", &x) != 1) return 2; sup[d] = (mask_t)x; }
        for (int t = 0; t < k; t++)
            for (int d = 0; d < NP; d++) { if (fscanf(f, "%llu", &x) != 1) return 2; want[t][d] = (mask_t)x; }
        int K = wwfa_bin(sup, mm);
        int ok = K == k;
        for (int t = 0; ok && t < k; t++)
            for (int d = 0; d < NP; d++) if (mm[t][d] != want[t][d]) ok = 0;
        printf("case %d: K=%d %s\n", c, K, ok ? "ok" : "DIFFERS");
        bad += !ok;
    }
    return bad != 0;
}
