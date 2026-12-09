# The campaigns with the fast engines (2026-12-08/09)

GW Static, GW Dynamic and WWFA rewritten so that no extraction visits more than the non-zero entries
(`src/algorithms/sorted_array_matching.py`, `src/algorithms/wwfa.py`; the old engines kept as `*_dense`).
Asked by Ofek on 2026-12-08 after Chen's note O29 on Table 6. GW Static and WWFA make exactly the same choices
as before; GW Dynamic orders equal values by (row, col), so its N moves by a few percent. Checks:
`tests/test_fast_engines.py`, `agent_scripts/fast_engines.py`.

Launcher `experiments/run_fast_engines_2026_12.ps1`, 2026-12-08 23:42 to 2026-12-09 05:37 (5.9 h), idle machine,
all 25 steps exit 0, no restart. One sweep (the November campaigns are the mean of three), n = 256, k = 256,
max weight 64, matrix i seeded 42 + i, matrices 0-4 warm-up:

- `sweep1/radix/<engine>/`: Radix B = 2, 4, 8, 16, 1000 matrices
- `sweep1/baseline/<engine>/`: unsplit, 1000 matrices
- `sweep1/euler/<engine>/block_<a>/` and `merged/`: Euler depths 1-4, heuristic_ruined, 1000 matrices in blocks
  of 200 (block a: seed 42 + a, keeps a+5 .. a+204), merged by `src.workloads.merge_euler_blocks`
- `tm_workload/`, `moe_workload/`, `radix_scale/`: the workloads (every engine, Hungarian included)

Engines: heavy (GW Dynamic), heavy_static (GW Static), wwfa. Hungarian is unchanged; its results stay those of
the November campaigns. The paper scripts read this run with `BVN_CAMPAIGN=2026_12` (`src/utils/campaign_data.py`).

`comparison.txt` / `comparison.csv` (`agent_scripts/summarize_fast_engines.py`): mean T_parallel, N and C over
matrices 5..999, this run against November, for every setup.
