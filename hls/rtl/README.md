# Decomposition circuits: WWFA, GW Static, GW Dynamic, Hungarian, Euler split (2026-12-21)

In the thesis since 2026-12-25 (Section 5.9; not in the SAND paper): `python -m src.tables.make_hw_table_thesis` writes its table and prints every
number of the text, `src/plotting/paper/winner_map_tcalc_sensitivity.py` with `BVN_HW=1` draws its map (both run by `src.reproduce`). SystemVerilog circuits for n = 256, simulated clock by clock with Verilator on the paper's 995
matrices (`generate_matrix(256, 256, 64, default_rng(42 + i))`, i = 5..999) in 36 setups: each engine unsplit, with Radix
B = 2, 4, 8, 16, and with Euler depth 1 to 4.

- `wwfa.sv` one wrapped diagonal per clock; `wwfa_bin.sv` binary planes, a new matching every 2 clocks, up to 128 in flight.
- `gw.sv` GW Static / GW Dynamic: rows propose down their sorted lists in parallel, columns keep the proposal that comes
  first in the global order. The order is strict, so the result is the sequential greedy matching. BFS repair with bit masks.
- `hung.sv` Hungarian: scipy's shortest augmenting paths with its tie rules, from scratch for every matching; one search
  iteration treats all 256 columns at once and takes 6 clocks. `count_hung.cpp` counts iterations, also for a warm start
  (duals kept between matchings), which saves little after Euler and changes the permutations, so the circuit does not use it.
- `euler.sv` the four-tier walk: one step per clock, two after an easy step; repeated laps taken in one batch.
- `ref.h` sequential software versions; `sim.cpp` compares every configuration and every split with them and stops on a
  difference. `check_python.py` compares with the Python engines (54 of 54 identical on matrices 5 and 6, and 9 of 9 for Hungarian on matrix 5; GW Static and the
  Euler split with a stable sort, since numba's quicksort leaves the order of equal values open).
- `build.sh`, `test.sh`, `run_100.sh`, `run_995.sh` (WSL, 25 minutes on 20 cores); data: `python -m hls.euler.export 5 995 hls/data/d995.bin`
  (and `5 100 hls/data/d100.bin`), not kept in git.
- `hw_100.csv`, `hw_100_hungarian.csv` (matrices 5..104), `hw_995_new.csv` (the rest, and three of the first again) clocks per matrix and setup (Hungarian's columns c_sort, c_greedy, c_repair, c_step,
  c_wait hold iterations, search, path flips, step, dual update); `python -m hls.rtl.dct_map` writes `hw_table.csv` and `hw_dct_map.png`.

What the clocks include: loading the matrix (256 clocks per unit), sorting, matchings, repair, subtraction. Euler: the slowest
split of every level plus the slowest component; odd S also pays one GW matching. Radix: the slowest digit plane.

What is assumed, not measured:
- the 1 GHz clock. Nothing was synthesized, so clock rate, area and power are unknown. The GW circuit (256 columns, each
  comparing up to 256 proposals) and the Euler circuit (choices, counters and positions of 512 vertices in registers) are large;
- pipeline depths, given as parameters: arbitration 3 clocks, list restart 2, minimum tree 3, lap batch 6, choice refresh 2,
  stuck search 5, Hungarian iteration 6 and dual update 2. The code is a clock-accurate model of these designs, not RTL tuned for synthesis;
- one unit per digit plane or component (up to 16 engine units, and 8 Euler units at depth 4).

Two counts on 20 matrices (ids 5, 55, ..., 955), quoted in the thesis: `euler_walk_20.csv` (`VERB=1 ./sim d995.bin INDEX 1 1 w e OUT.csv`, the
clocks of the first split) and `hung_warm_start_20.csv` (`./count_hung d995.bin INDEX 1 1`: search steps from scratch, with the previous
matching's duals, and with a greedy start as well).
