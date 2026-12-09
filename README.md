# BvN-Arbiter: High-Performance Matrix Decomposition Suite

A modular Python framework for decomposing K-regular / doubly-stochastic traffic matrices into weighted permutation matrices for crossbar switch scheduling. The suite benchmarks several bipartite matching engines and **three** decomposition frameworks — classical BvN, Radix / digit-plane, and **Euler splitting** — against a **three-way tradeoff** between **Permutation Count**, **Cycle Length**, and **Algorithmic Runtime**.

---

## Table of Contents
* [Setup](#setup)
* [Quick Start](#quick-start)
* [Using the UI](#using-the-ui)
* [Reproducing the paper](#reproducing-the-paper)
* [Overview](#overview)
* [The Tradeoff Model](#the-tradeoff-model)
* [Directory Structure](#directory-structure)
* [Decomposition Strategies](#decomposition-strategies)
* [Matching Engines](#matching-engines)
* [CLI Configuration](#cli-configuration)
* [Outputs & Plots](#outputs--plots)
* [Tests](#tests)
* [Mathematical Context](#mathematical-context)

---

## Setup

Requires **Python 3.11+** (the paper's timings were measured with Python 3.13, NumPy 2.3.5,
SciPy 1.17.0 and Numba 0.63.1). From a fresh clone:

```bash
# 1. Clone and enter the project
git clone <repo-url> bvn_project
cd bvn_project

# 2. Create and activate a virtual environment
python -m venv .venv

#    Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
#    macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Verify the install (runs the fast test subset)
pytest -q -k "not visual"
```

> **First-run note:** the matching kernels are JIT-compiled with Numba on first
> use, so the first matrix of any run is slow. Every experiment already discards
> the first 5 samples to exclude this warm-up.

If you don't use the venv wrapper, substitute your interpreter for `python`
(e.g. `./.venv/Scripts/python.exe` on Windows, `./.venv/bin/python` on Unix).

---

## Quick Start

```bash
# Compare all four matching engines (BvN + Radix) on dense traffic
python main.py -n 256 -k 256 --max-weight 64 -e all -s 100

# Euler splitting framework: BvN baseline vs Euler leaves, depths 1-3
python main.py -n 256 -k 256 --max-weight 64 -e euler_bvn --euler-depths 1 2 3 -s 100

# Euler vs Radix at matched parallelism, Hungarian leaves
python main.py -n 256 -k 256 --max-weight 64 -e euler_bvn \
    --euler-leaf-engine maximum --euler-depths 1 2 3 4 --radix-bases 2 4 8 16 -s 100
```

Each run writes a timestamped folder under `--output` (default `run/`) with the
config, log, `results_stats.csv`, and plots. See [Outputs & Plots](#outputs--plots).

## Using the UI

BvN Lab is a local web app for everything above without remembering a flag:

```bash
pip install -r requirements-ui.txt      # nicegui, psutil (not needed to reproduce the paper)
python -m src.ui                        # opens http://127.0.0.1:8080
```

| Tab | What it does |
| :--- | :--- |
| Runs | The campaigns in progress: the setup running now (splitting · engine), progress of the step and of the campaign, its log, CPU, other programs and memory over the last 10 minutes, and a warning when other programs may disturb a timed run. Below, every campaign folder under `run/`, with its figures and a Resume button for an interrupted one. |
| New campaign | Start from one of the paper's campaigns (`experiments/presets/`) or from empty; engines and splittings by their paper names; the exact `main.py` commands it will run. |
| Residual viewer | Regenerates one matrix of a campaign, decomposes it once outside any timing, and plays the residual back as a heat map, permutation by permutation. |
| Paper figures | Redraws the paper's tables and figures (`src.reproduce`'s scripts) from a chosen campaign, into `figures_ui/`. |
| Gallery | Further visualizations, such as interactive WWFA demos. Add one with a file in `gallery/` and an entry in `gallery/gallery.toml`. |

The **?** button lists every option of `main.py`, read from its parser.

A campaign runs as its own background process (`python -m src.campaign <spec.json>`), so closing the UI
or the browser never stops it; opening the UI again shows it where it is. Finished steps are listed in
`run/<campaign>/steps_done.txt` and skipped when a campaign is started again. With the idle check on,
a step starts only when other programs use under 3% of the CPU, and a step during which they used more
than 3% on average, or 15% once, is renamed `*_disturbed_<time>` and run again, as in
`experiments/run_euler_1000.ps1`.

---

## Reproducing the paper

The paper, "Scheduling Reconfigurable Circuit Switches is a Three-Way Trade-off", quotes results
from the campaigns below. Their results are committed in `run/`, so every table and figure can be
redrawn without running anything, with one command (step 3). Running a campaign again (step 2)
takes hours.

The code that produces the paper's results is part of the project: the campaign launchers are in
`experiments/`, the workloads in `src/workloads/`, the tables in `src/tables/`, the figures in
`src/plotting/paper/`, and the analyses behind single numbers of the paper in `src/analyses/`.
`agent_scripts/` holds only side analyses and history (see its `README.md`).

### 1. Names in the code and in the paper

| Paper | Code |
| :--- | :--- |
| Hungarian | engine `max` (`--engine`), `maximum` (`--euler-leaf-engine`) |
| GW Dynamic | engine `heavy` |
| GW Static | engine `heavy_static` |
| WFA | engine `wfa` |
| WWFA (wrapped wave front arbiter) | engine `wwfa` |
| Unsplit decomposition (the BvN baseline) | the `<engine>_bvn` compound modes, `--radix-bases` with no bases |
| Radix splitting, base $B$ | `--radix-bases B` |
| Euler splitting, depth $d$ | `--engine euler_bvn --euler-depths d` |
| Sparse Euler splitting (the same-direction heuristic, four tiers) | `--euler-split-method heuristic_ruined` |
| Plain Euler splitting (alternating coloring) | `--euler-split-method euler` |
| $T_{\mathrm{parallel}}$, $C$, $N$ | columns of `results_stats.csv` (runtime, cycle length, permutation count) |

Note: `--engine` takes `max` for Hungarian, `--euler-leaf-engine` takes `maximum`; the wrong one
exits with code 2.

### 2. The campaigns

Every campaign uses the same generated demand: `n = 256` ports, each matrix the sum of `k = 256`
random permutations with integer weights up to 64, `--random-seed 42`. Matrix `i` is generated
with seed `42 + i`, so every campaign sees the same matrices. Of 1000 matrices the first 5 are
discarded (Numba warm-up), leaving 995.

**Since 2026-12-09 the paper quotes the campaign of the fast engines**, `run/fast_engines_2026_12/`
(launcher `experiments/run_fast_engines_2026_12.ps1`, see its `README.md`): GW Dynamic, GW Static and
WWFA rewritten to visit only the non-zero entries, one sweep of every engine, Radix, unsplit and
Euler on all 1000 matrices, and the workloads (traffic model, MoE n = 8 and n = 256, Radix scale).
Hungarian, whose engine did not change, is taken from the first sweep of the November rerun. The
scripts read it with `BVN_CAMPAIGN=2026_12` and `BVN_RUN_ROOT=run/fast_engines_2026_12`, which
`python -m src.reproduce` sets.

The November 2026 rerun below, three sweeps (`sweep1`-`sweep3`) whose times were averaged, is the
earlier version of the same campaigns, kept because Hungarian's results come from it:

| Data | Folder in `run/` | Launcher (`experiments/`) |
| :--- | :--- | :--- |
| Radix and unsplit, GW Dynamic, GW Static, WFA | `rerun_2026_11/` (sweeps 1-2), `rerun_2026_11b/` (sweep 3) | `run_full_rerun_2026_11.ps1`, `run_rerun_2026_11b.ps1` |
| Radix and unsplit, Hungarian | `rerun_2026_11c/` (sweeps 1-3) | `run_rerun_2026_11c.ps1` |
| Radix and unsplit, WWFA | `rerun_2026_11c/` (sweep 1), `wwfa_2026_11/` (sweeps 2-3) | `run_rerun_2026_11c.ps1`, `run_wwfa_campaign.ps1` |
| Euler, every engine, all 1000 matrices | `euler_1000_2026_11/sweep*/euler/<engine>/merged/` | `run_euler_1000.ps1`, then `python -m src.workloads.merge_euler_blocks` |
| Synthetic TM, MoE (n = 8) and Radix-scale workloads | `rerun_2026_11e/{tm_workload,moe_workload,radix_scale}/` | `run_workloads_2026_11d.ps1 -Root run/rerun_2026_11e` |
| MoE traffic at n = 256 | `rerun_2026_11e/moe256/` | `python -m src.workloads.moe256_campaign` (see its docstring) |

Each launcher runs `main.py` once per step (and the workload modules of `src/workloads/`) and records
the machine in `environment.json`. The three kinds of `main.py` step are, for one sweep and one engine:

```bash
# Radix, bases 16, 8, 4, 2 (engine: max, heavy, heavy_static, wfa or wwfa)
python main.py -n 256 -k 256 --max-weight 64 -s 1000 --engine heavy --random-seed 42 \
    --no-plot --radix-bases 2 4 8 16 -o run/<campaign>/sweep1/radix/heavy
# Unsplit baseline
python main.py -n 256 -k 256 --max-weight 64 -s 1000 --engine heavy_bvn --random-seed 42 \
    --no-plot --radix-bases -o run/<campaign>/sweep1/baseline/heavy
# Sparse Euler splitting, depths 1-4 (leaf engine: maximum, heavy, heavy_static, wfa or wwfa)
python main.py -n 256 -k 256 --max-weight 64 -s 1000 --engine euler_bvn --euler-leaf-engine heavy \
    --euler-depths 1 2 3 4 --euler-split-method heuristic_ruined --random-seed 42 \
    --no-plot -o run/<campaign>/sweep1/euler/heavy
```

The launchers are PowerShell (Windows). On another system, run these commands directly. A Radix
step of 1000 matrices takes about an hour per engine; `run_euler_1000.ps1` split the Euler
campaign into blocks of 50 matrices run over several nights (see its header).

**Timings.** The paper's times were measured on one desktop (24 logical cores, Windows 11,
Python 3.13, NumPy 2.3.5, SciPy 1.17.0, Numba 0.63.1) with nothing else running. Times from
another machine are not comparable with them, and even on the same machine whole campaigns
differ by up to about 6% from one run to the next; N and C do not depend on the machine.

### 3. The tables and figures

```bash
python -m src.reproduce                  # every table and figure, main paper and SAND 2027
python -m src.reproduce --venue sand     # only the SAND 2027 version
python -m src.plotting.paper.fig_paper_tradeoffs   # one figure (BVN_VENUE=sand for SAND)
```

The outputs go to a folder named `paper` next to this repository (set `BVN_PAPER_DIR` to write
elsewhere): tables to `tables/`, figures to `plots_pdf/` (main paper) or `plots_pdf_sand/` (SAND
2027). `python -m src.reproduce` reads the data the paper quotes (`BVN_CAMPAIGN=2026_12`,
`BVN_RUN_ROOT=run/fast_engines_2026_12`); on 2026-12-10 every table it draws was identical to the
paper's. A module run on its own reads `BVN_CAMPAIGN=2026_11` and `run/rerun_2026_11e` unless these
are set, so set them first to get the paper's numbers. `BVN_CAMPAIGN=variance_2026` reads the August
2026 campaign.

| Output | Module |
| :| Analysis (`python -m src.analyses.<name>`) | Behind |
| :--- | :--- |
| `count_repeated_configurations` | N as a set of distinct configurations in the main tables (`run/repeated_configurations_2026_12/`, `run/distinct_configurations_2026_12/`) |
| `count_distinct_workloads` | the same for the traffic model and MoE n = 256 (`run/distinct_configurations_2026_12/workloads_per_matrix.csv`, read by `make_moe256_table`) |
| `fast_engines` | the check that the fast GW Static and WWFA make the same choices as the engines timed before (also `tests/test_fast_engines.py`) |
| `binary_plane_bound` | Radix at B = 2 reaches the fewest configurations a binary plane allows |
| `spread_across_matrices` | the spread across matrices shaded in the Radix and Euler figures |
| `measure_euler_sparsity` | how sparse Euler splitting's components are, with and without the same-direction heuristic |
| `moe256_planes`, `moe_digit_extraction`, `n8_control`, `tm_radix_planes` | the explanations of the MoE and traffic-model results |

---

## Overview
In high-speed networking, a crossbar switch must schedule traffic from $N$ inputs to $N$ outputs. This scheduling is modeled as a Birkhoff–von Neumann (BvN) decomposition of a traffic matrix into a weighted sum of permutation matrices. This suite evaluates how different matching engines and decomposition strategies impact scheduling efficiency, focusing on the balance between computational overhead and schedule quality.

Each input matrix is generated as a sum of $k$ random permutations, each scaled by a random weight in $[0, W]$ (integer or float). The framework then runs a **baseline BvN decomposition** and/or a **Radix (digit-plane) decomposition** on each matrix and records runtime, cycle length, and permutation count for every configuration.

---

## The Tradeoff Model
The suite evaluates engines based on three competing parameters:
1. **Permutation Count** — total unique configurations required (minimizes reconfiguration overhead).
2. **Cycle Length** — total weight / duration of the schedule (maximizes throughput).
3. **Runtime** — time to compute the decomposition (critical for real-time scheduling). For Radix, runtime is the digit extraction plus the **maximum** plane runtime, simulating ideal hardware parallelism across digit planes; for Euler it is the split phase (each level charged its slowest split) plus the slowest leaf.

**What the clock covers.** Every timed call (BvN baseline, each Radix plane, each Euler split and
leaf) runs alone, one after another, with every earlier result freed. The time covers finding the
matchings and their weights; turning each matching into a dense $n 	imes n$ matrix happens after the
clock stops. Campaigns run before 2026-11-04 included that step and timed the Euler split as a
threaded wall clock (see `docs/code_review_2026-11-04.md`).

---

## Directory Structure
```text
bvn_project/
├── main.py                              # Entry point: one experiment
├── src/
│   ├── cli.py                           # argparse CLI
│   ├── config.py                        # ExperimentConfig dataclass
│   ├── runner.py                        # Per-matrix worker + experiment driver
│   ├── reproduce.py                     # Redraws every table and figure of the paper
│   ├── algorithms/
│   │   ├── bvn.py                       # Classical BvN decomposition
│   │   ├── radix_decomposition.py       # Radix / digit-plane decomposition
│   │   ├── euler_splitting.py           # Euler splitting framework (JIT)
│   │   ├── wfa.py                       # Wavefront Arbiter (JIT)
│   │   ├── wwfa.py                      # Wrapped Wavefront Arbiter (JIT)
│   │   └── sorted_array_matching.py     # Greedy sorted-edge matching (JIT)
│   ├── plotting/
│   │   ├── run_plots.py                 # The plots main.py draws after each run
│   │   ├── venue.py                     # Main paper or SAND 2027 layout (BVN_VENUE)
│   │   ├── winner_colors.py             # One color per setup for the winner maps
│   │   └── paper/                       # The paper's figures, one module each
│   ├── tables/                          # The paper's tables
│   ├── workloads/                       # TM, MoE and Radix-scale campaigns; Euler block merge
│   ├── analyses/                        # Analyses behind single numbers of the paper
│   └── utils/
│       ├── matrix_generator.py          # K-regular matrix generation
│       ├── paths.py                     # Repository-relative paths (BVN_PAPER_DIR)
│       ├── campaign_data.py             # Reads and averages the sweeps of a campaign
│       ├── radix_extraction.py          # Radix digit-extraction times
│       ├── io_utils.py                  # CSV read/write helpers
│       ├── analysis.py                  # Post-run Euler comparison summary
│       ├── run_utils.py                 # Run-folder + config persistence
│       ├── logging_utils.py             # Rich logging + timed sections
│       ├── stats.py                     # DecompositionStats dataclass
│       ├── griner_avin_tm.py            # Griner-Avin traffic-matrix workloads
│       └── moe_trace.py                 # Mixture-of-Experts trace workloads
├── experiments/                         # The campaign launchers behind the paper (PowerShell)
├── tests/                               # pytest correctness tests
├── agent_scripts/                       # Side analyses and history, not needed for the paper
├── run/                                 # Per-run outputs; the paper's campaigns in named folders
├── euler_exp/                           # Earlier Euler-splitting campaigns and experiments
├── docs/                                # Code review, accumulated project notes
├── requirements.txt
└── README.md
```

---

## Decomposition Strategies

The runner can produce several decompositions per matrix and compare them side-by-side.

| Strategy | Description |
| :--- | :--- |
| **Classical BvN** | Iteratively peel a permutation out of the matrix, subtract its minimum weight $\lambda$, and repeat until the matrix is zero. Implemented in `src/algorithms/bvn.py`. |
| **Radix (Digit-Plane)** | Split the matrix into digit planes in some integer base $b$ (e.g. $b \in \{2, 4, 8, 16, 32\}$), decompose each plane independently with a chosen matching engine, and combine. Reported runtime is the **max** plane runtime, simulating ideal hardware parallelism. Implemented in `src/algorithms/radix_decomposition.py`. |
| **Euler Splitting** | Recursively split the $S$-regular matrix into two $(S/2)$-regular halves via an Euler-tour 2-colouring of its bipartite multigraph; depth $d$ yields $2^d$ doubly-stochastic leaves, each decomposed independently. Unlike Radix, every leaf stays doubly stochastic, so the cycle length stays at the optimum $C = S$. Reported runtime is the **max** leaf runtime; the split phase is timed separately. Implemented in `src/algorithms/euler_splitting.py`. |

The compound engine modes (`wfa_bvn`, `heavy_bvn`, `heavy_static_bvn`, `maximum_bvn`) run BvN and Radix on the same matrix using the same matching algorithm, enabling apples-to-apples comparison. The `euler_bvn` mode additionally runs the Euler splitting framework (see [CLI Configuration](#cli-configuration)).

---

## Matching Engines

The `wfa`, `heavy` and `heavy_static` engines are compiled with Numba (`nopython=True, nogil=True`); `maximum` calls SciPy's compiled assignment routine, so a comparison of times between engines compares implementations as well as algorithms.

| Engine (`-e`) | Strategy | Complexity | Notes |
| :--- | :--- | :--- | :--- |
| `wfa` | Wavefront diagonal sweep | $O(N^2)$ per match | Hardware-style maximal matching, lowest latency. |
| `max` | Hungarian (`scipy.optimize.linear_sum_assignment`) | $O(N^3)$ | True maximum-weight matching, minimizes permutation count. |
| `heavy` | Greedy sorted-edge matching, **resorted every iteration** | $O(L \log L)$ per iter | Targets cycle length / throughput. |
| `heavy_static` | Greedy sorted-edge matching, **sorted once at startup** | $O(L \log L)$ once | Faster variant of `heavy`; trades some optimality for speed. |
| `wwfa` | Wrapped wavefront arbiter, rotating start | $O(N^2)$ per match | The engine of the earlier bit-plane designs. |

There are also two `maximum` variants used for diagnostics: `minimum` (minimum-weight Hungarian) and the `*_noaug` greedy engines (greedy **without** BFS augmenting paths, producing weak / partial matchings with cycle length > S).

### Compound modes
| Engine flag | What it runs |
| :--- | :--- |
| `wfa_bvn` | BvN with `wfa` + Radix with `wfa` |
| `heavy_bvn` | BvN with `heavy` + Radix with `heavy` |
| `heavy_static_bvn` | BvN with `heavy_static` + Radix with `heavy_static` |
| `maximum_bvn` | BvN with `maximum` + Radix with `maximum` |
| `minimum_bvn` | BvN + Radix with minimum-weight Hungarian |
| `heavy_noaug_bvn`, `heavy_static_noaug_bvn` | Greedy without augmenting paths (weak decomposition, diagnostic) |
| `euler_bvn` | BvN baseline + **Euler splitting** (+ optional Radix); leaf engine set by `--euler-leaf-engine` |
| `all` | BvN with `maximum` + Radix with all four engines |

---

## CLI Configuration

```bash
python main.py --size 256 --k 256 --engine all --samples 100
```

### CLI Arguments

| Flag | Shorthand | Type | Description | Default |
| :--- | :--- | :--- | :--- | :--- |
| `--size` | `-n` | `int` | Dimension $N$ of the $N \times N$ traffic matrix. | `128` |
| `--k` | `-k` | `int` | Number of permutations summed to build the matrix. | `10` |
| `--engine` | `-e` | `str` | Matching engine or compound mode. See tables above. | `all` |
| `--samples` | `-s` | `int` | Number of random matrices to test. | `10` |
| `--output` | `-o` | `str` | Root directory for run folders. | `run` |
| `--no-plot` | — | flag | Disable automatic plot generation. | off |
| `--max-weight` | — | `float` | Max weight $W$ when sampling permutation weights from $[0, W]$. | `15.0` |
| `--unit-weight` | — | `float` | Scale factor applied to the matrix after generation (use powers of the radix base to shift digit-plane significance). | `1.0` |
| `--float-weights` | — | flag | Sample real-valued weights instead of integers. | off |
| `--radix-bases` | — | `int*` | List of radix bases to test. Not given → `[2 4 8 16 32]` for radix engines, **none** for `euler_bvn` (pass explicitly to add Radix to an Euler run). | (per engine) |
| `--step-strategy` | — | `str` | Step size of each peel: `min` / `max` / `median`, for the baseline, Radix planes and Euler leaves; `all` runs Radix with each of the three. | `min` |
| `--random-seed` | — | `int` | Base seed (each sample uses `seed + index`). | `42` |
| `--max-workers` | — | `int` | Process workers when matrices run in parallel; no effect on the timings (planes, splits and leaves are always timed alone). | `None` |
| `--free-between-runs` / `--no-free-between-runs` | — | flag | Free every earlier result before each timed call. The second form reproduces campaigns run before 2026-11-02. | on |
| `--plot-from-csv` | — | `str` | Path to an existing `results_stats.csv`; regenerates plots only and exits. | `None` |

#### Euler-splitting flags (used with `-e euler_bvn`)

| Flag | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `--euler-depths` | `int*` | Split depths to test (depth $d$ → $2^d$ leaves; depth 0 = plain BvN). | `[1]` |
| `--euler-colors` | `int*` | Number of leaves instead of depths (powers of 2; overrides `--euler-depths`). | — |
| `--euler-split-method` | `str` | `heuristic_ruined` (same-direction, four tiers: the paper's sparse Euler splitting), `heuristic` (three tiers), `heuristic_ruined_last` (four-tier variant), `heuristic_scan` (reference implementation), `euler` (plain 2-colouring), `euler_grouped` (O(nnz) bulk), `greedy`. | `heuristic_ruined` |
| `--euler-leaf-engine` | `str` | Matching engine for the leaves **and** the BvN baseline/Radix planes in this run: `heavy`, `heavy_static`, `wfa`, `maximum`, `minimum`. | `heavy_static` |

### Execution Examples

```bash
# Compare all engines on a 256x256 dense matrix, 100 samples
python main.py -n 256 -k 256 --max-weight 64 -e all -s 100

# WFA + BvN comparison with multiple radix bases
python main.py -n 256 --max-weight 64 -e wfa_bvn -s 1000 --radix-bases 2 4 8 16

# Euler splitting only (no Radix): BvN baseline vs depths 1-3, GW Static leaves
python main.py -n 256 -k 256 --max-weight 64 -e euler_bvn --euler-depths 1 2 3 -s 100

# Euler vs Radix at matched parallelism, Hungarian on every unit
python main.py -n 256 -k 256 --max-weight 64 -e euler_bvn \
    --euler-leaf-engine maximum --euler-depths 1 2 3 4 --radix-bases 2 4 8 16 -s 100

# Sparse-traffic scenario (k=16)
python main.py -n 256 -k 16 --max-weight 64 -e euler_bvn --euler-depths 1 2 3 -s 100

# Regenerate plots from an existing run
python main.py --plot-from-csv run/20260227_113213/results_stats.csv
```

For `euler_bvn` runs, a human-readable `euler_comparison_summary.txt` is also written to the run folder (extraction-time-vs-baseline ratios and the Euler-vs-Radix table).

---

## Outputs & Plots

Each invocation creates a timestamped folder under the `--output` directory containing the run's config, log, CSV, and plots.

### Output Structure
```text
run/
└── 20260227_113213/
    ├── config.json              # Snapshot of ExperimentConfig
    ├── log.txt                  # Per-run log
    ├── results_stats.csv        # One row per matrix; runtime/cycle/perms for BvN + every engine_base combo
    └── plots/
        ├── cycle_length_all_methods.png
        ├── cycle_length_pdf_cdf.png
        ├── permutation_count_all_methods.png
        ├── permutation_pdf_cdf.png
        ├── runtime_comparison.png
        ├── runtime_pdf_cdf_subplots.png
        ├── runtime_vs_cycle_<engine>.png
        └── runtime_vs_permutations_<engine>.png
```

### Plot Categories

**Core performance metrics** — cycle length, permutation count, and runtime tracked across the matrix index, with the first 5 samples dropped to avoid Numba JIT warm-up spikes.

**Statistical distributions** — PDF/CDF subplots for runtime, cycle length, and permutation count to reveal stability across traffic patterns.

**Pareto / tradeoff plots** — `runtime_vs_cycle_*` and `runtime_vs_permutations_*` highlight the engine's position in the three-way tradeoff space.

---

## Tests

Run the correctness suite with:

```bash
pytest -q -k "not visual"     # fast: skips the heatmap/graph rendering tests
pytest                         # full suite incl. visual output to tests/visual_output/
```

The tests live in `tests/` and verify:
- Generated matrices are K-regular (equal row & column sums).
- BvN, Radix, and Euler-splitting decompositions exactly reconstruct the original matrix.
- Euler splits are lossless and produce doubly-stochastic $(S/2)$-regular halves.
- Cycle-length invariants hold ($C = S$ for strong engines, $C \ge S$ for WFA).
- Permutation count and cycle length metrics are computed correctly.

A GitHub Actions workflow (`.github/workflows/python-tests.yml`) runs the fast suite on every push.
A run in which any matrix fails exits with code 1 and writes the finished matrices to
`results_stats_INCOMPLETE.csv` instead of `results_stats.csv`.

---

## Mathematical Context

A doubly-stochastic / K-regular non-negative matrix $M$ admits a Birkhoff–von Neumann decomposition:

$$M = \sum_{i=1}^{r} \lambda_i P_i, \qquad \lambda_i > 0, \quad \sum_i \lambda_i = K$$

where each $P_i$ is a permutation matrix. Different matching engines produce different sequences of $P_i$ and different weights $\lambda_i$, leading to the three-way tradeoff this suite measures.

The **Radix** strategy generalizes the classical bitplane approach: the integer matrix is decomposed digit-by-digit in base $b$, each digit plane is independently decomposed via the chosen matching engine, and the planes are summed back. Float matrices are quantized to a fixed precision (16 bits) before digit extraction.
