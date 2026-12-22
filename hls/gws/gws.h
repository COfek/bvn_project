/* GW Static engine (src/algorithms/sorted_array_matching.py, _jit_decompose_sorted_static, the
 * engine "heavy_static"), written for high-level synthesis (Bambu).
 *
 * Input: the m non-zero entries of an n x n integer matrix in row-major order (as np.nonzero
 * lists them): row er[e], column ec[e], value ev[e]. The circuit keeps one value per entry instead
 * of the dense matrix; every lookup matrix[r, c] of the Python engine becomes ev[e] for the entry e
 * it reaches (the sorted list, the row adjacency lists and the matching all hold entry ids).
 *
 * Steps, as in the Python engine:
 *   1. sort the entries once by value, largest first (stable merge sort: ties keep row-major order;
 *      Python uses np.argsort's quicksort, whose tie order is not fixed);
 *   2. repeat: greedy sweep of the sorted list (dropping entries that reached 0), then a BFS
 *      augmenting path for every row the sweep left unmatched (row adjacency lists, columns
 *      ascending, dropping entries that reached 0), then the smallest matched value is the weight
 *      and is subtracted from every matched entry; stop when the sweep matches nothing.
 * Output: K matchings; weight[k] and perm[k][r] = column of row r (NONE if unmatched).
 */
#ifndef GWS_H
#define GWS_H
#include <stdint.h>
#ifndef NP
#define NP 256
#endif
#ifndef MMAX
#define MMAX 8192
#endif
#ifndef KMAX
#define KMAX 1024
#endif
#define NONE 0xFFFF
typedef uint16_t idx_t;   /* rows, columns, entry ids */
typedef uint16_t val_t;   /* entry values */

int gws(int m, idx_t er[MMAX], idx_t ec[MMAX], val_t ev[MMAX], val_t weight[KMAX], idx_t perm[KMAX][NP]);
#endif
