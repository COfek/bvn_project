# MoE traffic at n = 256 on 108 matrices, every timed call on a collected heap (2026-12-27)

Launcher `experiments/run_moe108_2026_12.ps1`, script `src/workloads/moe256_clean_campaign.py`, 07:26 to 08:15,
idle machine, exit 0. Nine matrices from each of the 12 traces; samples 0-2 are the 36 matrices of
`run/fast_engines_2026_12/moe256`, with equal N, C and S on all 720 shared rows.

Why: the earlier campaign does not collect between timed calls and has stray times, up to 3.45 times the median
of their trace, engine and base. Here the largest is 1.59 times (WWFA, B = 16, trace 8, sample 0: 267 ms
against 168 ms in the earlier campaign), one of 2160 above 1.5.

- `moe256/moe256_results.csv`, `moe256_summary.csv`: the campaign. `gc_ms` includes passes outside the clock.
- `moe256/moe256_repair.csv`, `repair.log`: the slowest plane with and without the repair
  (`MOE256_SAMPLES=9 BVN_RUN_ROOT=run/moe108_2026_12 python -m src.analyses.moe256_planes`), idle machine.
- `moe256/distinct_per_matrix.csv`: N as a set (`python -m src.analyses.count_distinct_workloads --moe-samples 9`).
- `text_numbers.txt`: the numbers of the thesis's Section 6.2 (`python -m src.analyses.moe108_text_numbers`), and
  `text_numbers_earlier_36.txt`, the same for the earlier campaign.

For the thesis, Section 6.2. The SAND 2027 paper keeps the 36-matrix campaign.
