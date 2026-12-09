"""Does the residual viewer show the campaign's own decompositions? (design 8.1)

    python -m src.ui.determinism_check [matrices ...]     (default: 5 6 7)

For a few matrices of run/fast_engines_2026_12 it decomposes each again with src/residual.py, for
every engine and setup of that campaign, and compares the number of permutations N with the N the
campaign recorded. The viewer is exact only if every row prints "same". Nothing is timed; it takes
about a minute, so run it when no timed campaign is running.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.residual import residual_parts

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "run" / "fast_engines_2026_12" / "sweep1"


def _csv(kind: str, engine: str) -> pd.DataFrame:
    sub = ROOT / kind / engine
    f = sub / "merged" / "results_stats.csv" if kind == "euler" else next(sub.glob("*/results_stats.csv"))
    return pd.read_csv(f).set_index("matrix_index")


def main(indices: list[int], engines=("heavy", "heavy_static", "wwfa")) -> int:
    bad = 0
    for engine in engines:
        radix, base, euler = _csv("radix", engine), _csv("baseline", engine), _csv("euler", engine)
        for i in indices:
            checks = [("baseline", {}, base.at[i, "bvn_perms"])]
            checks += [("radix", {"base": b}, radix.at[i, f"{engine}_{b}_perms"]) for b in (2, 4, 8, 16)]
            checks += [("euler", {"depth": d}, euler.at[i, f"euler_heuristic_ruined_depth{d}_perms"])
                       for d in (1, 2, 3, 4)]
            for kind, kw, recorded in checks:
                _, parts = residual_parts(256, 256, 64, 42, i, kind, engine, **kw)
                got = sum(len(p.weights) for p in parts)
                same = got == int(recorded)
                bad += not same
                print(f"{engine:13s} matrix {i:4d} {kind:8s} {kw!s:14s} N={got:6d} campaign={int(recorded):6d} "
                      f"{'same' if same else 'DIFFERENT'}", flush=True)
    print("all same" if bad == 0 else f"{bad} different")
    return 1 if bad else 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--engine":           # one engine in this process
        sys.exit(main([int(a) for a in args[2:]] or [5, 6, 7], (args[1],)))
    # Each engine in its own process, as the campaigns run them. (On 2026-12-09 a damaged Numba cache in a
    # fresh worktree made the second engine of a process crash; clearing src/**/__pycache__/*.nbi,*.nbc fixed it.)
    codes = [subprocess.run([sys.executable, "-m", "src.ui.determinism_check", "--engine", e, *args]).returncode
             for e in ("heavy", "heavy_static", "wwfa")]
    print("ALL ENGINES SAME" if not any(codes) else f"exit codes {codes}")
    sys.exit(1 if any(codes) else 0)
