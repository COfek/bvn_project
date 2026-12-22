/* WWFA engine on one binary digit plane, written for high-level synthesis (Bambu).
 *
 * Same decomposition as the Python engine "wwfa" (src/algorithms/wwfa.py,
 * _jit_decompose_wwfa) on a 0/1 matrix: wrapped diagonals d = (j - i) mod NP, the start
 * diagonal advancing by one per matching, every matched cell's entry reduced by the
 * smallest matched entry (always 1 on a binary plane, so the cell is cleared).
 *
 * The plane is held as NP bit masks, one per wrapped diagonal: bit i of sup[d] is set iff
 * plane[i][(i + d) mod NP] == 1. The cells of one diagonal share no row and no column, so a
 * whole diagonal is decided at once with bitwise operations, as in BhaVaN (Renganathan,
 * Ch. 4.3.2): one diagonal per loop iteration, NP iterations per matching.
 *
 * Output: for matching t, mm[t][d] is the mask of rows matched on diagonal d
 * (row i goes to column (i + d) mod NP). Returns the number of matchings K.
 */
#ifndef WWFA_BIN_H
#define WWFA_BIN_H
#include <stdint.h>

#ifndef NP
#define NP 16
#endif
#define MAXK (2 * NP)            /* maximal matchings on a binary plane of degree <= NP: at most 2N - 1 */

#if NP <= 32
typedef uint32_t mask_t;
#elif NP <= 64
typedef uint64_t mask_t;
#else
#error "NP > 64 needs a wider mask type"
#endif

int wwfa_bin(mask_t sup[NP], mask_t mm[MAXK][NP]);
#endif
