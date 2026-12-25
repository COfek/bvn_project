# Three workloads on 100 matrices, and GW Static against WWFA at B = 2 (2026-12-23)

Launcher `experiments/run_tm100_2026_12.ps1`, script `src/workloads/tm100_campaign.py`, 10:29 to 12:28, idle
machine, both parts exit 0. Ofek, 2026-12-23, after the review of 2026-12-22.

Why: `run/fast_engines_2026_12/tm_workload` (10 matrices) has 22 stray times among 1350, 21 to 89 ms above their
setup's median: full passes of Python's garbage collector inside the timed call. `tm_workload_experiment.py`
does not collect between timed calls; `src/runner.py` (the main campaign) does. Here every timed call starts on
a collected heap. No time in `tm_results.csv` exceeds 1.6 times its setup's median.

- `tm_workload/`: 100 matrices per workload; the first 10 are the earlier campaign's, with equal N and C on all
  1080 shared rows. WFA not run. `gc_ms` includes passes outside the clock, while the components are built.
- `b2_repeats.csv`: the 1000 matrices of the main campaign (0-4 warm-up), 5 repeats per engine, the first engine
  alternating. N and C equal to the main campaign on all 995. Mean of the per-matrix medians: GW Static 6.298 ms,
  WWFA 6.346 ms; difference 0.048 ms (95% interval +-0.016), GW Static faster on 57.1% of the matrices.

Used by the thesis, Section 6.1 (since 2026-12-25). The SAND 2027 paper keeps the 10-matrix campaign.

GW Static against WWFA at B = 2 is a tie: in `tm_workload/` WWFA is ahead on the weighted-sum matrices, by
0.104 ms (+-0.061, 100 matrices), the opposite sign of `b2_repeats.csv`. On TM dense GW Static is ahead by 0.462 ms (+-0.188).
