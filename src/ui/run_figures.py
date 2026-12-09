"""Runs → Figures: the paper's figures drawn from one run's results.

The paper's trade-off figures (src/plotting/paper/fig_paper_tradeoffs.py) are drawn with
BVN_CAMPAIGN=custom and BVN_CAMPAIGN_DIR=run/<name>, into figures_ui/runs/<name>/, never into the
paper's folder. An engine, base or depth the run does not have is left out. A run is redrawn only
when its results or the figure's scripts changed since the last drawing.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODULES = ["src.plotting.paper.fig_paper_tradeoffs"]
SOURCES = [REPO / "src" / "plotting" / "paper" / "fig_paper_tradeoffs.py",
           REPO / "src" / "utils" / "campaign_data.py"]
GROUPS = [("scaled_tradeoff", "Radix: time, cycle length and N (the paper's Radix figure)"),
          ("euler_tradeoff", "Euler splitting: time, cycle length and N (the paper's Euler figure)"),
          ("", "Legends and other panels")]
STAMP = "drawn_from.json"


def out_dir(run_dir: Path) -> Path:
    return REPO / "figures_ui" / "runs" / Path(run_dir).name


def plots_dir(run_dir: Path) -> Path:
    return out_dir(run_dir) / "plots_pdf"          # BVN_VENUE=main writes PAPER/plots_pdf


def _fingerprint(run_dir: Path) -> dict:
    csvs = list(Path(run_dir).glob("sweep*/**/results_stats.csv"))
    return {"results": len(csvs),
            "newest_result": max((c.stat().st_mtime for c in csvs), default=0.0),
            "scripts": max(s.stat().st_mtime for s in SOURCES)}


def has_campaign_layout(run_dir: Path) -> bool:
    """Results as the paper's campaigns keep them: run/<name>/sweep<k>/<radix|baseline|euler>/<engine>/."""
    return any(Path(run_dir).glob("sweep*/*/*/**/results_stats.csv"))


def up_to_date(run_dir: Path) -> bool:
    stamp = out_dir(run_dir) / STAMP
    try:
        return json.loads(stamp.read_text(encoding="utf-8")) == _fingerprint(run_dir) and \
            any(plots_dir(run_dir).glob("*.pdf"))
    except (OSError, ValueError):
        return False


def draw(run_dir: Path) -> tuple[bool, str]:
    """Draw the figures; returns (ok, what the scripts printed, the error last)."""
    run_dir = Path(run_dir)
    out = out_dir(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, BVN_CAMPAIGN="custom", BVN_CAMPAIGN_DIR=run_dir.relative_to(REPO).as_posix(),
               BVN_PAPER_DIR=str(out), BVN_VENUE="main", MPLBACKEND="Agg")
    text, ok = [], True
    for mod in MODULES:
        r = subprocess.run([sys.executable, "-m", mod], cwd=REPO, env=env, capture_output=True, text=True)
        text.append(r.stdout)
        if r.returncode != 0:
            ok = False
            text.append(r.stderr[-1500:])
    if ok:
        (out / STAMP).write_text(json.dumps(_fingerprint(run_dir)), encoding="utf-8")
    return ok, "\n".join(t for t in text if t)


def group(f: Path) -> str:
    for prefix, title in GROUPS:
        if f.name.startswith(prefix):
            return title
    return GROUPS[-1][1]
