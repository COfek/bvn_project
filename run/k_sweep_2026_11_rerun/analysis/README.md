# K17: does the picture hold at other k? (analysed 2026-11-29)

Chen, 2026-11-23 meeting: "we can check with higher and lower k". The paper uses k = 256 permutations
per matrix. This repeats the main campaign at k = 64, 128, 512, 1024, everything else unchanged
(n = 256, max_weight 64, seed 42, four engines, Radix B = 2/4/8/16, Euler heuristic_ruined depths 1-4).

- Script: `agent_scripts/analyze_k_sweep.py` (writes both files below; rerun it, never hand-edit)
- `k17_summary.csv`: one row per (k, engine, configuration): N, C, T (ms), C/S, N/k, N over unsplit,
  speed-up over unsplit
- `k17_overview.png`: rows N/k, C/S, T_compute, speed-up; one column per engine

## Data

Every k: matrices 5..104 (100 matrices; 0-4 are warm-up), one sweep. Same seeds, so the matrices
at a given k are identical across engines.

| k | source | note |
|---|---|---|
| 64, 128 | `run/k_sweep_2026_11_rerun` (2026-11-29 01:37-02:35) | every step started at <= 6% CPU |
| 256 | sweep 1 of the November main campaign (`rerun_2026_11c`, `rerun_2026_11`, `euler_1000_2026_11`) | other day: times carry the usual ~6% between-run spread |
| 512, 1024 | `run/k_sweep_2026_11` (2026-11-27) | clean (one step at 13%) |

The original k = 64/128 times in `run/k_sweep_2026_11` are not used: the machine was busy (10-42% CPU)
and they came out 0-23% slower than the rerun (mostly 10-20%). Their N and C are identical to the rerun.

S (the unsplit Hungarian cycle) = 2034, 4091, 8174, 16374, 32763 for k = 64..1024.
Euler's T = slowest leaf + split, as in the paper's tables.

## What it shows

The ranking reported at k = 256 holds at every k from 64 to 1024:

- Euler stays exact (C/S = 1) on Hungarian and both GW engines; Radix pays 7-47% in C.
- On GW Static and WWFA, Radix cuts N 3-20x at every k.
- Radix B = 2 is the fastest method at every k on every engine.

What moves with k:

- Radix B = 2, 4, 8 get cheaper in C as k grows (B = 2: C/S 1.47 at k = 64 -> 1.26 at k = 1024).
- Radix B = 16 goes the other way: C/S 1.07 -> 1.15; at k = 1024 B = 8 (1.07) beats it.
- Radix speed-ups grow with k on GW Static (B = 2: 15x -> 95x) and WWFA (37x -> 125x).
- Euler speed-up on Hungarian peaks at k = 256-512 then falls (depth 4: 4.8, 6.9, 9.1, 9.2, 7.3);
  on WWFA it is flat in k (depth 4: 6.2-7.0x).
- WWFA's unsplit C/S shrinks toward 1: 1.076, 1.049, 1.034, 1.023, 1.016.
- At k = 1024 the matrix is nearly full: unsplit Hungarian needs about 850 configurations for
  1024 permutations (N/k = 0.83; 2.50 at k = 64).

Not in the paper yet.
