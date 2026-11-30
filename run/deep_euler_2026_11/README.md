# Euler splitting beyond depth 4, and the odd-S matching (2026-11-29)

Asked by the SAND review of 2026-11-29 (`paper_overleaf/.claude/reviews/sand_2026-11-29.md`), questions
1, 2 and 8. Not in the paper. Machine idle throughout (Ofek, 2026-11-29; CPU load 0-5% at every step,
`campaign.log`).

Setup: the paper's uniform workload, n = 256, k = 256, max weight 64, seed 42, 105 matrices of which
the first 5 are warm-up, split `heuristic_ruined`. Launcher `agent_scripts/run_deep_euler.ps1`;
depth-4 reference `ref_d4_<engine>/`, run straight after on the same matrices. Means over matrices
5..104 (S = 8174 on average, 7584..8907), from each folder's `euler_comparison_summary.txt`.
T = split + slowest component (the campaigns' T_parallel). At depth 14 every component has S <= 1, so
it is one permutation and the engine does nothing: full-depth Euler splitting, the Euler-partition
edge colouring.

| Engine | depth | split ms | slowest comp. ms | T ms | C | N |
|---|---|---|---|---|---|---|
| Hungarian | 4 (ref) | 31.3 | 42.7 | 74.0 | 8174 | 843 |
| | 5 | 34.8 | 28.6 | 63.4 | 8174 | 1157 |
| | 6 | 36.0 | 23.4 | 59.4 | 8174 | 1763 |
| | 7 | 37.4 | 24.1 | 61.5 | 8174 | 2903 |
| | 8 | 38.6 | 33.5 | 72.1 | 8174 | 4828 |
| | 10 | 41.1 | 19.3 | 60.4 | 8174 | 8153 |
| | 12 | 47.2 | 6.0 | 53.2 | 8174 | 8174 |
| | 14 | 51.0 | 3.5 | 54.5 | 8174 | 8174 |
| GW Dynamic | 4 (ref) | 31.2 | 28.7 | 59.9 | 8174 | 3256 |
| | 5 | 34.5 | 20.5 | 55.1 | 8174 | 4386 |
| | 6 | 36.3 | 13.1 | 49.4 | 8174 | 5856 |
| | 7 | 38.1 | 7.8 | 45.9 | 8174 | 7236 |
| | 8 | 41.2 | 4.2 | 45.4 | 8174 | 7923 |
| | 10 | 43.5 | 1.1 | 44.6 | 8174 | 8174 |
| | 12 | 49.0 | 0.5 | 49.5 | 8174 | 8174 |
| | 14 | 55.8 | 0.4 | 56.2 | 8174 | 8174 |
| GW Static | 5 | 38.6 | 9.9 | 48.4 | 8174 | 7586 |
| | 8 | 42.0 | 1.9 | 43.8 | 8174 | 8072 |
| WWFA | 5 | 38.2 | 54.6 | 92.8 | 10764 | 10296 |
| | 8 | 43.2 | 9.6 | 52.8 | 12591 | 12406 |

(GW Static and WWFA depths 6 and 7 are in their summaries.) Unsplit, same campaign: Hungarian N = 477,
GW Dynamic N = 1122; their unsplit times vary by up to 20% between the runs of this day (GW Dynamic
1548 and 1297 ms), so compare depths, not against the unsplit baseline.

Findings:
- Full depth (14) gives C = S and N = S: one configuration per unit of demand, 17 times Hungarian's
  unsplit N. Every matrix reaches N = S already at depth 10-12.
- Time stops falling after depth 6-8: the split keeps growing (31 -> 51-56 ms from depth 4 to 14),
  while the slowest component falls to almost nothing. Hungarian's best is 53 ms (depth 12), GW
  Dynamic's 45 ms (depth 8-10). Hungarian's component times are not monotone (depth 8 slower than 7);
  not investigated.
- What depth 4 leaves on the table, by arithmetic on the table (C is equal, so only T and N matter):
  Hungarian depth 6 against depth 4 saves 14.6 ms for 920 more configurations, so it has the lower DCT
  whenever T_config < 15.9 us; depth 12 saves 20.8 ms for 7331 more, worth it below 2.8 us. GW Dynamic
  depth 8 against depth 4 saves 14.5 ms for 4667 more, below 3.1 us. The winner map's sweep starts at
  T_config = 1 us, so at its low end deeper setups would win: the reviewer's point 8 is real there.

Odd S (question 2; `agent_scripts/measure_odd_split.py`, `euler_exp/odd_split_2026_11/`, same 100
matrices, run 20:57 straight after): `euler_split_once` takes one perfect matching out with
`sorted_array_matching` (the GW Dynamic matcher) when S is odd, inside the timed split. S is odd for 65
of the 100 matrices and for about half of the components below. When it is odd, the matching costs
1.46 ms against 15.2 ms for the Euler walk at level 1 (9% of that split), rising to 19% at level 4.
At depth 4 it is 2.9 ms of T_split's 32.3 ms (8.9%), on average over all matrices.
