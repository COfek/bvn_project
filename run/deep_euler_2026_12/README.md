# Euler splitting from depth 0 to full depth, current engines (2026-12-10/11)

Backs Appendix E of the shortened SAND copy ("Euler Splitting Beyond Depth 4", Figure 7) and the
sentence of §5.4 "A deeper split computes at most 28% faster, but with more configurations", and the
"75 ms at depth 4 to 58 ms at depth 6" of Appendix C. Replaces `run/deep_euler_2026_11` (older GW engines,
depths 5-14 only).

Asked by Ofek on 2026-12-10 ("maybe we should just move this to an appendix put the image of the deeper
split there and explain there that time stops falling after a certain depth"; "the computer is free so you
can do it right now").

Setup: the paper's weighted-sum workload, n = k = 256, max weight 64, seed 42, 105 matrices of which the
first 5 are warm-up, so the 100 kept are the first 100 of the paper's 995 (S averages 8174 over them);
split heuristic_ruined (sparse Euler splitting); every engine at depths 1-8, 10, 12, 14, and the unsplit
baseline (depth 0) that main.py always runs. Launcher `experiments/run_deep_euler_2026_12.ps1`, commit
180d584 with no changes in src/ or main.py (`environment.json`). Ran on the desktop (AMD Ryzen 9 9900X3D,
24 logical cores), 23:42 to 04:57, nothing else running (a first start at 23:35 was stopped after 2
minutes because a figure was drawn during its timing, and deleted). CPU load 11% at the moment WWFA
finished (02:40, `campaign.log`); its numbers follow the other engines' pattern.

Figure and numbers: `src/plotting/paper/fig_deep_euler.py` (BVN_VENUE=sand) -> PLOTS/deep_euler.pdf and
`summary.txt` here (T_parallel = split + slowest component, C, N per engine and depth).

Results (means over the 100 matrices):
- T_parallel falls 4 to 12 times from depth 0 to depth 4, then levels off: beyond depth 4 the split is
  longer than the slowest component for every engine. Best depth beyond 4 against depth 4: GW Dynamic
  38.2 vs 38.9 ms (2%), GW Static 40.4 vs 43.0 (6%), WWFA 42.0 vs 45.5 (8%), all at depth 5 or 6;
  Hungarian 53.4 vs 74.6 (28%), at depth 12, where N = S already.
- Split: 16-17 ms at depth 1, 32-36 ms at depth 4, 51-56 ms at depth 14.
- Hungarian, GW Dynamic, GW Static: C = S at every depth; N grows beyond depth 4 until N = S (8174) at full
  depth (Hungarian 843 at depth 4, 1763 at depth 6; GW Dynamic 3265, 5840).
- WWFA: cycle 9914 at depth 4, 12654 at depth 10, S at depth 14 (every component one permutation).
- Hungarian has a bump at depth 8 (67.7 ms against 58 at depths 6 and 7); the 11-29 run had it too.

## Split time per level (added 2026-12-13, for Chen's note on Appendix E)

Mean split time (ms) over the 100 kept matrices (rows 5 onward), from the `euler_heuristic_ruined_depth{d}_split`
columns. A level adds its slowest split (the splits of one level are modelled as parallel); the increments below are
the differences between consecutive depths.

| engine | d1 | +level 2 | +level 3 | +level 4 | d4 | d14 | mean per level, 5 to 14 |
|---|---|---|---|---|---|---|---|
| Hungarian    | 16.2 | 8.4 | 4.5 | 2.6 | 31.8 | 54.1 | 2.2 |
| GW Dynamic   | 16.4 | 9.0 | 4.3 | 2.6 | 32.4 | 51.4 | 1.9 |
| GW Static    | 16.8 | 9.6 | 5.4 | 2.8 | 34.5 | 52.5 | 1.8 |
| WWFA         | 17.3 | 9.4 | 6.0 | 3.1 | 35.7 | 55.8 | 2.0 |

(The CSV folders are named by matching method: `maximum` = Hungarian, `heavy` = GW Dynamic, `heavy_static` =
GW Static.) The walk shrinks with the row sum, so the first levels roughly halve; beyond depth 4 a level still costs
about 2 ms, the parts of a split that do not shrink (the d n^2 log n term of the paper's bound) and the perfect
matching removed when a row sum is odd. Quoted in Appendix E of the shortened SAND copy.
