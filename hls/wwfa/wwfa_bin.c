#include "wwfa_bin.h"

#if NP == 32 || NP == 64
#define FULL ((mask_t)~(mask_t)0)
#else
#define FULL ((mask_t)(((mask_t)1 << NP) - 1))
#endif

/* bit i of the result = bit (i + d) mod NP of x */
static inline mask_t rotr(mask_t x, unsigned d)
{
    return d == 0 ? x : (mask_t)(((x >> d) | (x << (NP - d))) & FULL);
}
/* bit j of the result = bit (j - d) mod NP of x */
static inline mask_t rotl(mask_t x, unsigned d)
{
    return d == 0 ? x : (mask_t)(((x << d) | (x >> (NP - d))) & FULL);
}

int wwfa_bin(mask_t sup[NP], mask_t mm[MAXK][NP])
{
    int t = 0;
    unsigned start = 0;                       /* = t mod NP */
    for (;;) {
        mask_t row_free = FULL, col_free = FULL, any = 0;
        unsigned d = start;
        for (int s = 0; s < NP; s++) {         /* the wrapped diagonals, from the start one */
            mask_t m = sup[d] & row_free & rotr(col_free, d);
            row_free &= ~m;
            col_free &= ~rotl(m, d);
            sup[d] &= ~m;                     /* subtract the weight 1 from every matched cell */
            mm[t][d] = m;
            any |= m;
            d = (d == NP - 1) ? 0 : d + 1;
        }
        if (any == 0)
            break;
        t++;
        start = (start == NP - 1) ? 0 : start + 1;
    }
    return t;
}
