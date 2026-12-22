/* Software check of wwfa_bin.c against the Python engine's output (vectors from gen_vectors.py).
 * Build: gcc -O2 -DNP=16 check.c wwfa_bin.c -o check16 ; run: ./check16 vectors_16.txt */
#include <stdio.h>
#include <stdlib.h>
#include "wwfa_bin.h"

int main(int argc, char **argv)
{
    FILE *f = fopen(argv[1], "r");
    if (!f) { perror(argv[1]); return 2; }
    int n, k, cases = 0, bad = 0;
    static mask_t sup[NP], mm[MAXK][NP];
    while (fscanf(f, "%d %d", &n, &k) == 2) {
        if (n != NP) { fprintf(stderr, "vector NP=%d, build NP=%d\n", n, NP); return 2; }
        unsigned long long x;
        for (int d = 0; d < NP; d++) { fscanf(f, "%llu", &x); sup[d] = (mask_t)x; }
        int K = wwfa_bin(sup, mm);
        int ok = (K == k);
        for (int t = 0; t < k; t++)
            for (int d = 0; d < NP; d++) {
                fscanf(f, "%llu", &x);
                if (t < K && mm[t][d] != (mask_t)x) ok = 0;
            }
        for (int d = 0; d < NP; d++) if (sup[d]) ok = 0;   /* plane fully served */
        if (!ok) { bad++; if (bad < 5) fprintf(stderr, "case %d differs (K %d vs %d)\n", cases, K, k); }
        cases++;
    }
    printf("NP=%d: %d cases, %d differ\n", NP, cases, bad);
    return bad != 0;
}
