# N as a set: repeated configurations merged (2026-12-09)

Chen's note on Proposition 3 of the shortened SAND copy (2026-12-09, via Ofek): take the union of the
component decompositions as a set, so a configuration that occurs more than once is used once with
its weights added. C does not change; N can only fall. Ofek asked for the new N of every run.

This repeats the O25 count (`run/repeated_configurations_2026_12/`, old engines) with the fast
engines of 2026-12-08, for the paper's four engines, and adds the two other workloads.

| Workload | Script | Matrices | Setups |
|---|---|---|---|
| main campaign (Tables 1, 2, 5) | `agent_scripts/count_repeated_configurations.py` with `BVN_COUNT_NO_WFA=1` | 995 (5..999) | BvN, Radix B = 2..16, Euler d = 1..4 |
| traffic model (Table 3, Figure 6) | `agent_scripts/count_distinct_workloads.py` | 3 regimes x 10 | BvN, Radix, Euler |
| MoE n = 256 (Table 4, Figure 7) | `agent_scripts/count_distinct_workloads.py` | 36 | BvN, Radix |

No timing is involved. Every decomposition is rebuilt from the engines' plans (index lists); the
count reproduces the campaigns' N on every row (main campaign: the per-setup means of
run/fast_engines_2026_12 and, for Hungarian, the November runs; traffic model and MoE: all 1,800
rows of tm_results.csv and moe256_results.csv exactly). A first try of the workload count built every
configuration as an n x n matrix and ran the machine out of memory; it was stopped and rewritten.

Files: `per_matrix.csv` (main campaign), `workloads_per_matrix.csv` (the two workloads),
`summary.csv` (mean N and N_distinct per workload, regime, engine and setup), `run.log`,
`workloads_run.log`.

## Results

- No decomposition of one matrix (BvN on D, one digit plane, one Euler component) ever repeats a
  configuration. Repeats occur only across planes or components, and never more than twice.
- Unsplit and Radix B = 16: no repeat anywhere (except one MoE matrix, Hungarian B = 16, one pair).
- Euler: one setup, WWFA depth 4, 3 repeats in 995 matrices.
- Radix B = 2, 4, 8: rare. Main campaign: mean N falls by at most 0.08 (0.013% of N, WWFA B = 2).
  The largest relative drop of any setup is 0.30% (traffic model, sparse regime, GW Dynamic B = 2,
  199.1 to 198.5), a regime the paper does not show.

## What changes in the paper's printed N (integers)

- Table 1, GW Static, B = 8: 1,359 becomes 1,358 (mean 1358.504 to 1358.492).
- Table 4: GW Static, throughput, B = 2: 1,287 becomes 1,286 (1286.611 to 1286.500); GW Dynamic,
  MMLU, B = 8: 1,345 becomes 1,344 (1344.556 to 1344.500). Both new means end in exactly .5 over
  18 matrices; Python's format rounds half to even, giving 1,286 and 1,344.
- Tables 2, 3, 5 and every N quoted in the text: unchanged.
