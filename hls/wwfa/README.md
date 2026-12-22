# WWFA in hardware: Bambu HLS + Verilator co-simulation (side analysis, 2026-12-19)

Not part of the paper. Emulates the engine "wwfa" (src/algorithms/wwfa.py, rotating start) on
binary digit planes, i.e. the engine as Radix splitting in base 2 uses it.

Files: `wwfa_bin.c` (direct port, plane in memory), `wwfa_bin_reg.c` (plane in a rotating
register file, sweep unrolled), `gen_vectors.py` (planes from src/utils/matrix_generator.py,
k = n permutations with weights 0..15, base-2 planes, decomposed by the Python engine),
`check.c` + `run_check.sh` (gcc check), `tb.c` + `run_sim.sh` + `run_all.sh` (Bambu 2026.11,
--compiler=I386_CLANG16 -O3, Verilator 5.032, Bambu's default FPGA library).

Setup in WSL Ubuntu 26.04: Bambu AppImage from release.bambuhls.eu extracted to
~/hls/squashfs-root; apt packages build-essential verilator iverilog gcc-multilib g++-multilib
(Bambu's front end is 32-bit only).

Correctness: both C versions give exactly the Python decomposition on 200 planes each for
N = 16, 32, 64 (gcc); the simulated circuits on the first 10 planes of each N (all ok).

Co-simulation, first 10 planes per N (cycles per plane, average):

| N | sum of K (10 planes) | direct port | register file | clock |
|---|---|---|---|---|
| 16 | 71 | 1176 | 433 | 4 ns |
| 32 | 132 | 2330 | 1007 | 4 ns |
| 64 | 229 | 9251 | 6077 (at 5 ns: 4 ns failed, BRAM too slow) | 4 ns / 5 ns |

Reference points: one diagonal per cycle for this engine = N cycles per sweep, sweeps = K + 1
per plane (130, 454, 1530 cycles per plane for the rows above); BhaVaN's pipelined fixed-start
design: 2N - 1 cycles per plane (31, 63, 127).

## Pipelined fixed-start WWFA (BhaVaN's design), 2026-12-19

`gen_pipe.py N OUTDIR [bhavan]` writes the circuit as C, stage by stage (one stage per wrapped
diagonal, one outer-loop iteration = one pipeline clock, a new wavefront entering diagonal 0 every
clock, each stage writing to its own output array; Bambu `--generate-interface=INFER` gives each
array its own port). Two variants: early stop (ends in the clock of the last grant) and `bhavan`
(exactly N wavefronts, exactly 2N - 1 clocks, as in Renganathan Ch. 4.5.1; valid only when a plane
needs at most N matchings, true for all 600 test planes: max K = 13, 20, 34).

Correctness: both variants give exactly the Python fixed-start decomposition (order 1, `fixed_*.txt`
vectors) on 200 planes per N (gcc), and the simulated circuits on the first 10 per N.

Co-simulation (`run_all_pipe.sh`, first 10 planes per N; cycles include loading the N diagonal masks
and storing them back, about N + 3 cycles):

| N | variant | clock | pipeline clocks | FPGA cycles per pipeline clock | cycles per plane | time per plane |
|---|---|---|---|---|---|---|
| 16 | early stop | 4 ns | 20.9 | 3 | 83 | 0.33 us |
| 16 | BhaVaN | 4 ns | 31 | 2 | 83 | 0.33 us |
| 32 | early stop | 4 ns | 43.8 | 4 | 214 | 0.86 us |
| 32 | BhaVaN | 4 ns | 63 | 2 | 165 | 0.66 us |
| 64 | early stop | 4 ns | 85.1 | 9 | 840 | 3.36 us |
| 64 | BhaVaN | 4 ns | 127 | 2 | 329 | 1.32 us |
| 16 | early stop | 10 ns | 20.9 | 1 | 39 | 0.39 us |
| 16 | BhaVaN | 10 ns | 31 | 1 | 50 | 0.50 us |
| 32 | early stop | 10 ns | 43.8 | 2 | 122 | 1.22 us |
| 32 | BhaVaN | 10 ns | 63 | 1 | 98 | 0.98 us |
| 64 | early stop | 10 ns | 85.1 | 3 | 324 | 3.24 us |
| 64 | BhaVaN | 10 ns | 127 | 1 | 196 | 1.96 us |

Clock rates and areas are Bambu's own estimates for its default FPGA library (no place and route).
At 10 ns the BhaVaN variant runs one pipeline clock per FPGA cycle, so its decomposition takes
exactly 2N - 1 cycles, reproducing the cycle count of Renganathan Ch. 4.3.2 / 4.5.1. The early stop
saves pipeline clocks but its global "plane empty" test (an OR over all N diagonals) lengthens the
clock, so it loses from N = 32 on.
