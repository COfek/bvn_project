"""Redraw every table and figure of the paper from the campaign results in run/.

    python -m src.reproduce                # both versions: the main paper and SAND 2027
    python -m src.reproduce --venue sand   # only the SAND 2027 version (plots_pdf_sand/)

Each table and figure module runs in its own process, because the venue (BVN_VENUE) is read
when a module is imported. The outputs go to the folder src/utils/paths.py names (a folder
`paper` next to this repository, or BVN_PAPER_DIR). Nothing is measured: the modules only read
the committed results, so this takes a few minutes.

The data is the one the paper quotes since 2026-12-09: the campaign of the fast engines
(BVN_CAMPAIGN=2026_12, one sweep of every engine) and its workloads (BVN_RUN_ROOT=
run/fast_engines_2026_12: traffic model, MoE n = 8 and n = 256, Radix scale). Checked on 2026-12-10:
every table the paper includes comes out identical to the paper's copy. Set either variable to
read another campaign (for example BVN_CAMPAIGN=2026_11 BVN_RUN_ROOT=run/rerun_2026_11e for the
November rerun). Section 6.1 of the thesis reads the traffic model from run/tm100_2026_12 (100 matrices
instead of 10); its table and figure are separate files, drawn with the SAND version. So are those of
Section 5.9, which read the clocks of the simulated circuits from hls/rtl/hw_table.csv.

Some figures of the SAND version have layout variants (shorter panels, side by side), drawn with
further variables described at the top of each module; this command draws the default layout.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PAPER_DATA = {"BVN_CAMPAIGN": "2026_12", "BVN_RUN_ROOT": "run/fast_engines_2026_12"}

MODULES = [
    "src.tables.make_paper_tables",
    "src.tables.tm_paper_figures",
    "src.tables.make_moe256_table",
    "src.plotting.paper.fig_splitting_paper",
    "src.plotting.paper.fig_euler_bipartite_weighted",
    "src.plotting.paper.fig_euler_walk_example",
    "src.plotting.paper.fig_paper_tradeoffs",
    "src.plotting.paper.fig_tm_tradeoffs",
    "src.plotting.paper.fig_moe_tradeoffs",
    "src.plotting.paper.winner_map_tcalc_sensitivity",
    "src.plotting.paper.dct_parameter_space",
    "src.plotting.paper.fig_dct_gain",
    "src.plotting.paper.fig_deep_euler",
    "src.plotting.paper.fig_k_sweep",          # no longer in the thesis (Section 6.3 was removed)
]

# the thesis's own table and figure (drawn with the SAND venue, whose folder and font the thesis uses)
THESIS_DATA = {"BVN_CAMPAIGN": "2026_12", "BVN_RUN_ROOT": "run/tm100_2026_12"}
THESIS_MODULES = ["src.tables.make_tm_comparison_thesis", "src.plotting.paper.fig_tm_costs"]
# thesis Section 5.9, the simulated circuits: its table, and the winner map with their times
HW_MAP = {**PAPER_DATA, "BVN_HW": "1", "BVN_SIDE": "1", "BVN_ENGINE_STYLE": "1", "BVN_TCFG_LO_EXP": "-6"}
HW_MODULES = ["src.tables.make_hw_table_thesis", "src.plotting.paper.winner_map_tcalc_sensitivity"]
# the thesis's own versions of figures and tables it shares with the papers (files *_thesis.*, 2026-12-26):
# (module, settings); BVN_THESIS=1 moves crowded labels and names the engines on the winner maps
_T = {**PAPER_DATA, "BVN_THESIS": "1", "BVN_OUT_SUFFIX": "_thesis"}
_MAP = {**_T, "BVN_SIDE": "1", "BVN_ENGINE_STYLE": "1", "BVN_TCFG_LO_EXP": "-6"}
THESIS_VARIANTS = [
    ("src.tables.make_thesis_tables", PAPER_DATA),
    ("src.plotting.paper.fig_paper_tradeoffs",
     {**_T, "BVN_LINEAR": "1", "BVN_LOG_Y": "1", "BVN_SHARED_B2": "1", "BVN_FULL_DEPTH_LABELS": "1", "BVN_PANEL_H": "1.55"}),
    ("src.plotting.paper.winner_map_tcalc_sensitivity", {**_MAP, "BVN_PANELS": "256"}),
    ("src.plotting.paper.winner_map_tcalc_sensitivity", {**_MAP, "BVN_HW": "1"}),
    ("src.plotting.paper.fig_dct_gain", _T),
    ("src.plotting.paper.fig_deep_euler", _T),
    ("src.plotting.paper.fig_moe_costs", {**PAPER_DATA, "BVN_RUN_ROOT": "run/moe108_2026_12"}),   # Section 6.2, one panel per cost
    ("src.plotting.paper.fig_euler_walk_example", {**_T, "BVN_R7_H": "1.25", "BVN_R7_SUFFIX": "_thesis"}),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--venue", choices=("main", "sand", "both"), default="both")
    args = ap.parse_args()
    venues = ("main", "sand") if args.venue == "both" else (args.venue,)
    failed = []
    for venue in venues:
        env = {**PAPER_DATA, **os.environ, "BVN_VENUE": venue}   # the paper's data unless set
        jobs = [(mod, env) for mod in MODULES]
        if venue == "sand":
            jobs += [(mod, {**os.environ, **THESIS_DATA, "BVN_VENUE": venue}) for mod in THESIS_MODULES]
            jobs += [(mod, {**os.environ, **HW_MAP, "BVN_VENUE": venue}) for mod in HW_MODULES]
            jobs += [(mod, {**os.environ, **extra, "BVN_VENUE": venue}) for mod, extra in THESIS_VARIANTS]
        for mod, env in jobs:
            r = subprocess.run([sys.executable, "-m", mod], cwd=REPO, env=env,
                               capture_output=True, text=True)
            print(f"[{venue}] {mod}: {'ok' if r.returncode == 0 else 'FAILED'}")
            if r.returncode != 0:
                failed.append((venue, mod))
                print(r.stderr[-2000:])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
