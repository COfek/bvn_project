# Repeated configurations (changelog O25, Chen's question of 2026-12-05/06)

How often a decomposition holds the same configuration more than once, and how much merging the
repeats (weights added, cycle length C unchanged) would lower the permutation count N.

- Script: `agent_scripts/count_repeated_configurations.py` (run 2026-12-07, 20 worker processes,
  no timing involved).
- Matrices: the paper's campaign, n = 256, k = 256, max_weight = 64, matrix i seeded 42 + i,
  i = 5..999 (995 matrices; the first 5 are the campaign's warm-up).
- Setups: BvN on the whole matrix; Radix, B = 2, 4, 8, 16, on Hungarian, GW Dynamic (heavy),
  GW Static (heavy_static), WFA and WWFA; Euler splitting (heuristic_ruined), depths 1-4, on
  Hungarian, GW Dynamic, GW Static and WWFA (there is no WFA Euler campaign). Step rule "min".
- Check: on matrices 0 and 1, all 82 values of N that the campaign CSVs hold were reproduced exactly
  (Radix: rerun_2026_11 / rerun_2026_11c; Euler and its baselines: euler_1000_2026_11).
- A configuration is its set of (row, column) pairs; Radix planes are not regular, so their
  configurations may be partial matchings, and two count as the same only if they are equal sets.

Files: `per_matrix.csv` (one row per matrix and setup: N, N_distinct, within_rep, and `mult`,
"k:v" = v distinct configurations occur exactly k times), `summary.csv` (per setup over the 995).

## Results

- **Inside one decomposition** (one plane, one component matrix, or BvN on the whole matrix): no
  repeat in any of the 40,795 decompositions, as the argument in O25 says.
- **Euler splitting:** no repeat across component matrices, except WWFA at depth 4: 3 repeats
  in all 995 matrices.
- **Radix:** repeats across planes are rare. The most is WFA at B = 2: 296 of 995 matrices
  have one, 0.51 per matrix on average out of N = 806.3 (0.064% of N; at most 9 in one matrix).
  WFA's share falls as B grows (0.033%, 0.014%, 0.004% of N at B = 4, 8, 16). Every other Radix
  setup stays at or below 0.013% of N (WWFA, B = 2), and none of them repeats at B = 16.
- **Multiplicity:** no configuration occurs more than 3 times. Triples occur only for WFA,
  B = 2 (23) and B = 4 (13), and WWFA, B = 2 (1).

So merging repeats would change no mean N in the paper by more than 0.52 configurations (WFA,
B = 2: 806.28 to 805.76).
