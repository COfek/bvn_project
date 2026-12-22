/* Same engine as wwfa_bin.c, laid out for hardware: the plane is held in a register file
 * r[s] = support of the s-th diagonal of the current sweep, which is rotated by one position
 * after every matching (the start diagonal advances by one), so the sweep's loop over s can be
 * fully unrolled with constant indices. Only the output goes to memory. Same output as wwfa_bin.c. */
#include "wwfa_bin.h"

#if NP == 32 || NP == 64
#define FULL ((mask_t)~(mask_t)0)
#else
#define FULL ((mask_t)(((mask_t)1 << NP) - 1))
#endif

static inline mask_t rotr(mask_t x, unsigned d)
{
    return d == 0 ? x : (mask_t)(((x >> d) | (x << (NP - d))) & FULL);
}
static inline mask_t rotl(mask_t x, unsigned d)
{
    return d == 0 ? x : (mask_t)(((x << d) | (x >> (NP - d))) & FULL);
}

int wwfa_bin(mask_t sup[NP], mask_t mm[MAXK][NP])
{
    mask_t r[NP], m[NP];
    for (int d = 0; d < NP; d++)
        r[d] = sup[d];                         /* load: start diagonal 0 */
    int t = 0;
    unsigned start = 0;
    for (;;) {
        mask_t row_free = FULL, col_free = FULL, any = 0;
#pragma clang loop unroll(full)
        for (int s = 0; s < NP; s++) {
            unsigned d = start + s;
            if (d >= NP) d -= NP;
            mask_t x = r[s] & row_free & rotr(col_free, d);
            row_free &= ~x;
            col_free &= ~rotl(x, d);
            r[s] &= ~x;
            m[s] = x;
            any |= x;
        }
        if (any == 0)
            break;
        for (int s = 0; s < NP; s++) {         /* output the matching */
            unsigned d = start + s;
            if (d >= NP) d -= NP;
            mm[t][d] = m[s];
        }
        mask_t r0 = r[0];                      /* next sweep starts one diagonal later */
#pragma clang loop unroll(full)
        for (int s = 0; s < NP - 1; s++)
            r[s] = r[s + 1];
        r[NP - 1] = r0;
        t++;
        start = (start == NP - 1) ? 0 : start + 1;
    }
    for (int s = 0; s < NP; s++) {             /* write the (now empty) plane back, as wwfa_bin.c leaves it */
        unsigned d = start + s;
        if (d >= NP) d -= NP;
        sup[d] = r[s];
    }
    return t;
}
