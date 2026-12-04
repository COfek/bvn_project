# GW Static with Euler splitting at every depth, 0 to 14 (2026-12-04)

Asked by Ofek on 2026-12-03: "run with only gw static until depth 14 and make the tcompute to
permutations and the DCT of one parameter only the configurations because we dont care for cycle
and draw the whole map of the DCT". Not in the paper. An example for Chen.

Setup: the paper's uniform workload, n = 256, k = 256, max weight 64, seed 42, 105 matrices of which
the first 5 are warm-up, split `heuristic_ruined`, leaf engine `heavy_static`, earlier results freed
before every timed call (`free_between_runs`). Launcher `agent_scripts/run_gw_static_full_depth.ps1`.
Same matrices and setup as `run/deep_euler_2026_11`.

Folders:
- `heavy_static/20261204_034758/`: the run used here, 03:47 to 05:29, machine idle (CPU load 0-1%,
  `campaign.log`). Commit 2922add, no changes in `src/` or `main.py` (`environment.json`).
- `heavy_static/20261204_031444/`: a first start, stopped at 30 of 105 matrices because other work
  ran on the computer during its timing (`ABORTED.txt`). Not used.

Figure: `agent_scripts/fig_gw_static_full_depth.py` (with `BVN_VENUE=sand`) ->
`paper/figure_options/gw_static_full_depth/gw_static_full_depth.{pdf,png}`.

## Results (means over matrices 5..104)

T = T_parallel = split + slowest component; depth 0 is the unsplit decomposition. C = S = 8174.4 on
average at every depth, equal on every matrix (GW Static is strong), so C * T_unit is the same for
every depth and only T + N * T_config separates them.

| depth | split ms | T ms (sd) | N |
|---|---|---|---|
| 0 | - | 453.30 (19.87) | 7614.2 |
| 1 | 17.25 | 186.61 (13.57) | 7527.9 |
| 2 | 26.12 | 91.50 (6.62) | 7424.9 |
| 3 | 30.71 | 59.16 (3.80) | 7441.5 |
| 4 | 33.12 | 48.78 (2.78) | 7516.5 |
| 5 | 35.86 | 45.51 (3.50) | 7586.1 |
| 6 | 37.58 | 43.75 (3.31) | 7709.7 |
| 7 | 38.55 | 41.91 (3.18) | 7892.2 |
| 8 | 40.13 | 41.94 (3.66) | 8072.1 |
| 9 | 41.56 | 42.61 (3.31) | 8166.0 |
| 10 | 42.71 | 43.33 (3.13) | 8174.2 |
| 11 | 46.51 | 47.02 (4.00) | 8174.4 |
| 12 | 51.03 | 51.46 (5.12) | 8174.4 |
| 13 | 53.04 | 53.47 (5.15) | 8174.4 |
| 14 | 54.33 | 54.79 (5.42) | 8174.4 |

Winning depth of T + N * T_config, T_config from 1 ns to 1 ms:

| T_config | best depth |
|---|---|
| 1 ns - 10.0 us | 7 |
| 10.1 - 14.3 us | 6 |
| 14.3 - 46.8 us | 5 |
| 47.0 - 138 us | 4 |
| 139 us - 1 ms | 3 |

## Findings

- T_parallel falls from 453 ms unsplit to its minimum, 41.9 ms, at depth 7 (depth 8 the same within
  0.03 ms), then rises again to 54.8 ms at depth 14: the split keeps growing with depth (17 -> 54 ms)
  while the slowest component falls below 1 ms from depth 10 on.
- N is smallest at depth 2 (7425), below the unsplit decomposition (7614). Up to depth 4, Euler
  splitting with GW Static uses fewer configurations than unsplit GW Static. From depth 10 on N = S:
  one configuration per unit of demand.
- Depths 0, 1 and 8 to 14 never win: each has both a longer T and more configurations than some other
  depth (0 and 1 than depth 2, 8 to 14 than depth 7). The best depth falls from 7 to 3 as T_config
  grows from 1 ns to 1 ms.
- Depth 4, the deepest in the paper's maps, is at most 16.4% above the best depth on this range (at
  T_config near 1 ns, against depth 7).
- Against `run/deep_euler_2026_11` (GW Static, depths 5 and 8, same matrices): N identical (7586,
  8072); T 45.5 and 41.9 ms here against 48.4 and 43.8 ms there, 4-6% lower, within the 6%
  between-run spread of the campaigns.

## Caveats

- Wall time per matrix grew during the run, from about 34 s (matrices 0-4) to about 79 s (100-104),
  CPU idle throughout. The timed parts are about 1.3 s of each matrix, so the growth is in untimed
  work (the statistics and checks of the runner); not investigated.
- The timed values drift a little in the same direction. Mean over the four quarters of the 100
  matrices, first to last: unsplit 448 -> 460 ms (+3%), depth-1 split 17.0 -> 17.6 ms (+4%), depth-4
  split 31.7 -> 34.6 ms (+9%), depth-8 split 38.5 -> 42.7 ms (+11%), depth-14 split 49.4 -> 58.2 ms
  (+18%); the slowest component at depths 4 and 8 does not drift. N does not depend on timing.
- How firm the switch points are, recomputed on parts of the run (each part also has other matrices):
  first quarter (25 matrices) 7 -> 5 at 11.2 us, 5 -> 4 at 58.1 us, 4 -> 3 at 141.9 us (depth 6 never
  wins); last quarter 9 -> 7 at 1.7 us, 7 -> 6 at 8.4 us, 6 -> 5 at 10.7 us, 5 -> 4 at 39.8 us,
  4 -> 3 at 138.0 us. Firm: the best depth falls from about 7 to 3 across the range, and the 4 -> 3
  switch sits near 140 us. Not firm: depth 6's narrow window, and which of depths 7 to 9 wins below
  about 10 us (their T differ by less than 1 ms, under the standard deviation of about 3 ms).
