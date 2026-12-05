"""Redraw every table and figure of the paper from the campaign results in run/.

    python -m src.reproduce                # both versions: the main paper and SAND 2027
    python -m src.reproduce --venue sand   # only the SAND 2027 version (plots_pdf_sand/)

Each table and figure module runs in its own process, because the venue (BVN_VENUE) is read
when a module is imported. The outputs go to the folder src/utils/paths.py names (a folder
`paper` next to this repository, or BVN_PAPER_DIR). Nothing is measured: the modules only read
the committed results, so this takes a few minutes.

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
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--venue", choices=("main", "sand", "both"), default="both")
    args = ap.parse_args()
    venues = ("main", "sand") if args.venue == "both" else (args.venue,)
    failed = []
    for venue in venues:
        env = dict(os.environ, BVN_VENUE=venue)
        for mod in MODULES:
            r = subprocess.run([sys.executable, "-m", mod], cwd=REPO, env=env,
                               capture_output=True, text=True)
            print(f"[{venue}] {mod}: {'ok' if r.returncode == 0 else 'FAILED'}")
            if r.returncode != 0:
                failed.append((venue, mod))
                print(r.stderr[-2000:])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
