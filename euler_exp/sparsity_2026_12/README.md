# Euler splitting sparsity on all 995 matrices (2026-12-09)

Chen's note on page 11 of the shortened SAND copy (via Ofek, 2026-12-09): the 7.9% / 91.7% of
Section 4.1.2 were averaged over 100 matrices (`euler_exp/sparsity_2026_11/`), while the
campaigns use 995, so why 100? And "random?" next to "a walk that ignores the heuristic".

Rerun of `src/analyses/measure_euler_sparsity.py` on matrices 5..999 (the 995 of the main
campaign: uniform workload, n = 256, k = 256, max weight 64, matrix i seeded 42 + i), 16 workers,
no timing. A third method was added, `random`: a random walk that leaves each vertex by an
uncolored edge chosen uniformly at random. The `plain` walk (`split_method="euler"`) always takes a
vertex's first remaining neighbour, so it ignores the coloring but is not random. On matrices 5..14
the plain and sparse rows reproduce the November file exactly.

    python -m src.analyses.measure_euler_sparsity 5 999 sparsity_2026_12 16

Largest component's non-zero entries as a share of nnz(D), mean over the 995 matrices
(every component regular at every depth):

| depth | plain | random | sparse |
|------:|------:|-------:|-------:|
| 1 | 99.4% | 99.1% | 50.8% |
| 2 | 98.4% | 97.3% | 26.3% |
| 3 | 96.2% | 93.4% | 14.0% |
| 4 | 91.8% | 85.2% | 7.9% |

Files: `sparsity.csv` (per matrix, method and depth), `run.log` (the printed summary).
