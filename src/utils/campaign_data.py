"""Sweep-averaged access to the paper's campaigns, for the figure and table scripts.

By default it reads the November 2026 rerun that the paper quotes (BVN_CAMPAIGN=2026_11, see
campaign_dir below); BVN_CAMPAIGN=variance_2026 reads the August campaign. The rest of this
docstring is the module's history.

run/variance_2026 holds three full repetitions of the campaign, measured on an
idle machine on 2026-08-30 and 2026-08-31. Chapter 6's tables already read it
through make_paper_tables.py; the Chapter 7 figure scripts read the older
run/rerun_2026 and euler_exp campaigns, whose timings are 5 to 14 percent
higher, so the two chapters disagreed. This module gives the figure scripts the
same data the tables use.

Two things it handles that a plain glob does not:

  * sweep3_contaminated must not be included. It is the original sweep 3,
    measured while the machine was in use, kept as evidence.
  * the runner computes the BvN baseline only for engines in a gate list, so
    plain heavy/heavy_static/wfa runs have an empty bvn column. Their baselines
    come from a separate _bvn run under sweep*/baseline/. This module merges
    them back in, so callers see one frame with every column populated.

Timings are the mean over the three sweeps. Cycle length and permutation count
are deterministic given the seed and identical across sweeps; the caller gets
the same value either way.

    from src.utils.campaign_data import radix_frame, euler_frame
    dr = radix_frame("max")        # BvN + Radix columns, Hungarian
    de = euler_frame("maximum")    # Euler depths 1-4, Hungarian leaves
"""
from __future__ import annotations
from src.utils.paths import REPO  # repository-relative paths

import glob
import os

import pandas as pd

import sys
from src.utils.radix_extraction import add_to_radix_times  # noqa: E402

ROOT = str(REPO)
SWEEPS = (1, 2, 3)   # named, never globbed: sweep3_contaminated must stay out
WARMUP = 5


# Which campaign the scripts read. "2026_11" (the default since 2026-12-06) is the November rerun
# that the paper quotes, assembled from the runs below; "variance_2026" is the August campaign.
CAMPAIGN = os.environ.get("BVN_CAMPAIGN", "2026_11")
# "custom": one run folder of any campaign, BVN_CAMPAIGN_DIR=run/<name> (relative to the repository or
# absolute), laid out as the campaigns are, <dir>/sweep<k>/<radix|baseline|euler>/<engine>/. Every
# sweep it holds is averaged. Used by BvN Lab (Runs -> Figures) to draw the paper's figures from a
# run; an engine, base or depth the run lacks is left out of the figure. The paper uses 2026_12.
CUSTOM_DIR = os.environ.get("BVN_CAMPAIGN_DIR", "")
# "2026_12": one sweep of every engine (Ofek 2026-12-09: the paper reports a single run): GW Static,
# GW Dynamic and WWFA from the run with the fast engines of 2026-12-08 (run/fast_engines_2026_12);
# Hungarian, whose engine did not change, from the first sweep of the November campaigns.
FAST_ENGINES = ("heavy", "heavy_static", "wwfa")


def sweeps_for(engine: str) -> tuple:
    return (1,) if CAMPAIGN == "2026_12" else SWEEPS


def sweeps_present(kind: str, engine: str) -> tuple:
    """BVN_CAMPAIGN=custom: the sweeps of the run folder that hold results for this step."""
    import re
    found = []
    for p in glob.glob(os.path.join(ROOT, CUSTOM_DIR, "sweep*")):
        m = re.fullmatch(r"sweep(\d+)", os.path.basename(p))   # never sweep3_contaminated
        if m and glob.glob(os.path.join(p, kind, engine, "*", "results_stats.csv")):
            found.append(int(m.group(1)))
    if not found:
        raise FileNotFoundError(f"no results for {CUSTOM_DIR}/sweep*/{kind}/{engine}")
    return tuple(sorted(found))


def campaign_dir(sweep: int, kind: str, engine: str) -> str:
    """The run/ folder holding one sweep of one step, relative to the repository.

    For 2026_11:
      Radix Hungarian (and its baseline)  rerun_2026_11c, sweeps 1-3 (bvn.py's rule)
      Euler, every engine                 euler_1000_2026_11, sweeps 1-3, <engine>/merged/ (1000
                                          matrices; until 2026-11-24 rerun_2026_11b, 100)
      WWFA, Radix and baseline            sweep 1 rerun_2026_11c, sweeps 2-3 wwfa_2026_11
      Radix and baseline, GW and WFA      sweeps 1-2 rerun_2026_11, sweep 3 rerun_2026_11b
    """
    if CAMPAIGN == "custom":
        root = CUSTOM_DIR
    elif CAMPAIGN == "variance_2026":
        root = "run/variance_2026"
    elif CAMPAIGN == "2026_12" and engine in FAST_ENGINES:
        # the fast engines of 2026-12-08 (experiments/run_fast_engines_2026_12.ps1), one sweep
        root = "run/fast_engines_2026_12"
    elif CAMPAIGN in ("2026_11", "2026_12"):
        if kind == "euler":
            # all 1000 matrices, run block-wise (run_euler_1000.ps1, finished 2026-11-24) and
            # merged by merge_euler_blocks.py into <engine>/merged/; replaces rerun_2026_11b
            # (Euler, 100 matrices) and the Euler part of the WWFA runs
            root = "run/euler_1000_2026_11"
        elif engine == "wwfa":
            root = "run/rerun_2026_11c" if sweep == 1 else "run/wwfa_2026_11"
        elif kind == "radix" and engine == "max":
            root = "run/rerun_2026_11c"
        elif kind == "euler":
            root = "run/rerun_2026_11b"
        else:
            root = "run/rerun_2026_11" if sweep in (1, 2) else "run/rerun_2026_11b"
    else:
        raise ValueError(f"unknown BVN_CAMPAIGN {CAMPAIGN!r}")
    return f"{root}/sweep{sweep}/{kind}/{engine}"


def campaign_csv(sweep: int, kind: str, engine: str) -> str:
    hits = sorted(glob.glob(os.path.join(
        ROOT, campaign_dir(sweep, kind, engine), "*", "results_stats.csv")))
    if not hits:
        raise FileNotFoundError(f"no results for {campaign_dir(sweep, kind, engine)}")
    return hits[-1]


# the campaigns before 2026-10-04 did not time the digit extraction
CHARGE_EXTRACTION = CAMPAIGN == "variance_2026"


def _one(sweep: int, kind: str, engine: str) -> pd.DataFrame:
    d = pd.read_csv(campaign_csv(sweep, kind, engine))
    if kind == "radix" and CHARGE_EXTRACTION:
        # the campaign timed the slowest plane only; charge the digit extraction
        d = add_to_radix_times(d, "variance")
    return d.iloc[WARMUP:].reset_index(drop=True)


def _mean_over_sweeps(kind: str, engine: str) -> pd.DataFrame:
    """Element-wise mean across the three sweeps, row by row and column by column."""
    sweeps = sweeps_present(kind, engine) if CAMPAIGN == "custom" else sweeps_for(engine)
    frames = [_one(s, kind, engine) for s in sweeps]
    n = min(len(f) for f in frames)
    frames = [f.iloc[:n] for f in frames]
    out = frames[0].copy()
    for col in out.columns:
        if pd.api.types.is_numeric_dtype(out[col]):
            out[col] = sum(f[col] for f in frames) / len(frames)
    return out


def radix_frame(engine: str, rows: int | None = None) -> pd.DataFrame:
    """BvN baseline and Radix columns for one engine, averaged over the sweeps.

    engine is the --engine value: max, heavy, heavy_static, wfa.
    rows, if given, keeps only the first `rows` matrices. Pass EULER_WINDOW to
    put Radix and BvN on exactly the matrices the Euler campaign covers, so that
    a comparison across frameworks is not also a comparison across draws: over
    all 995 matrices the baseline is S = 8211, over the first 100 it is 8174.
    """
    if CAMPAIGN == "custom":                 # a run may hold the baseline only, or Radix only
        try:
            d = _mean_over_sweeps("radix", engine)
        except FileNotFoundError:
            d = _mean_over_sweeps("baseline", engine)
    else:
        d = _mean_over_sweeps("radix", engine)
    if d["bvn_cycle"].isna().all():
        # this engine's baseline lives in the separate _bvn run
        try:
            b = _mean_over_sweeps("baseline", engine)
        except FileNotFoundError:
            if CAMPAIGN != "custom":
                raise
            return d.iloc[:rows].reset_index(drop=True) if rows else d
        n = min(len(d), len(b))
        d = d.iloc[:n].copy()
        for col in ("bvn_perms", "bvn_cycle", "bvn_runtime"):
            d[col] = b[col].iloc[:n].values
    return d.iloc[:rows].reset_index(drop=True) if rows else d


def euler_frame(leaf_engine: str) -> pd.DataFrame:
    """Euler depths 1-4 for one leaf engine, averaged over the sweeps.

    leaf_engine is the --euler-leaf-engine value: maximum, heavy,
    heavy_static, wfa. Note maximum, not max.
    """
    return _mean_over_sweeps("euler", leaf_engine)


# the number of matrices the Euler campaign covers, after the warm-up
def _euler_window():
    if CAMPAIGN != "custom":
        return len(_mean_over_sweeps("euler", "maximum"))
    for engine in ("maximum", "heavy", "heavy_static", "wwfa", "wfa"):   # a run may lack Hungarian
        try:
            return len(_mean_over_sweeps("euler", engine))
        except FileNotFoundError:
            pass
    return None


EULER_WINDOW = _euler_window()


if __name__ == "__main__":
    engines = [("max", "maximum"), ("wfa", "wfa"),
               ("heavy", "heavy"), ("heavy_static", "heavy_static")]
    if CAMPAIGN != "variance_2026":
        engines.append(("wwfa", "wwfa"))
    for e, p in engines:
        dr, de = radix_frame(e), euler_frame(p)
        print(f"{e:13s} rows {len(dr):4d}  BvN {dr.bvn_runtime.mean()*1000:7.1f} ms "
              f"N {dr.bvn_perms.mean():8.1f}  C {dr.bvn_cycle.mean():9.2f}   "
              f"euler rows {len(de):4d}  S {de.bvn_cycle.mean():9.2f}")
