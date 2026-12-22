"""BVN_CAMPAIGN=custom: the paper's data loader and trade-off figure on one run folder (BvN Lab,
Runs -> Figures). The paper's own data sets are checked byte for byte separately (see the ledger)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
ROWS = 12          # 5 warm-up rows are dropped


def _csv(path: Path, cols: dict) -> None:
    (path / "20260101_000000").mkdir(parents=True)
    rng = np.random.default_rng(len(str(path)))
    pd.DataFrame({c: v * (1 + 0.01 * rng.random(ROWS)) if "time" in c else np.full(ROWS, v)
                  for c, v in cols.items()}) \
        .to_csv(path / "20260101_000000" / "results_stats.csv", index=False)


def _run(tmp_path: Path) -> Path:
    """A small campaign: GW Dynamic only, Radix base 4 only, Euler depth 1 only, two sweeps."""
    root = tmp_path / "run" / "mini"
    for s in (1, 2):
        _csv(root / f"sweep{s}" / "radix" / "heavy",
             {"bvn_perms": np.nan, "bvn_cycle": np.nan, "bvn_runtime": np.nan,
              "heavy_4_perms": 90.0, "heavy_4_cycle": 2100.0, "heavy_4_time": 0.004})
        _csv(root / f"sweep{s}" / "baseline" / "heavy",
             {"bvn_perms": 300.0, "bvn_cycle": 2048.0, "bvn_runtime": 0.02})
        _csv(root / f"sweep{s}" / "euler" / "heavy",
             {"bvn_perms": 300.0, "bvn_cycle": 2048.0, "bvn_runtime": 0.02,
              "euler_heuristic_ruined_depth1_perms": 310.0, "euler_heuristic_ruined_depth1_cycle": 2048.0,
              "euler_heuristic_ruined_depth1_time": 0.01, "euler_heuristic_ruined_depth1_split": 0.001})
    (root / "sweep3_contaminated" / "radix" / "heavy").mkdir(parents=True)   # never read
    return root


def _env(root: Path, tmp_path: Path) -> dict:
    return dict(os.environ, BVN_CAMPAIGN="custom", BVN_CAMPAIGN_DIR=str(root),
                BVN_PAPER_DIR=str(tmp_path / "paper"), BVN_VENUE="main", MPLBACKEND="Agg")


def test_custom_reads_one_folder_and_its_sweeps(tmp_path):
    root = _run(tmp_path)
    code = ("from src.utils import campaign_data as c\n"
            "d = c.radix_frame('heavy'); e = c.euler_frame('heavy')\n"
            "print(c.CAMPAIGN, c.sweeps_present('radix', 'heavy'), len(d), round(d.bvn_cycle.mean()),"
            " len(e), c.EULER_WINDOW)\n"
            "try:\n    c.radix_frame('max')\nexcept FileNotFoundError:\n    print('no max')\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=_env(root, tmp_path),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["custom", "(1,", "2)", "7", "2048", "7", "7", "no", "max"]


@pytest.mark.skipif(shutil.which("latex") is None, reason="the paper's figures are drawn with LaTeX")
def test_tradeoff_figures_leave_out_what_the_run_lacks(tmp_path):
    root = _run(tmp_path)
    r = subprocess.run([sys.executable, "-m", "src.plotting.paper.fig_paper_tradeoffs"], cwd=REPO,
                       env=_env(root, tmp_path), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    out = tmp_path / "paper" / "plots_pdf"
    assert (out / "scaled_tradeoff_a.pdf").exists() and (out / "euler_tradeoff_a.pdf").exists()
    missing = [ln for ln in r.stdout.splitlines() if ln.startswith("not in this run:")]
    assert any("Hungarian" in ln for ln in missing)
    assert any("Radix 16" in ln and "GW Dynamic" in ln for ln in missing)
    assert any("Euler depth 2" in ln for ln in missing)
