"""The numbers behind a run: for every setup, the mean time, cycle length and N, read from its
results_stats.csv files. Used by Runs -> Numbers and Runs -> Compare runs.

Averaged as the paper's scripts do (src/utils/campaign_data.py): the first WARMUP matrices are left
out, the sweeps are cut to the rows they all have, and the means of the sweeps are averaged. The
spread is (largest - smallest) / mean of the sweeps' mean times. A campaign run is read from
sweep<k>/<radix|baseline|euler>/<engine>/<time>/ (the newest time folder, as the paper's scripts);
folders renamed _incomplete_ or _disturbed_ by the launcher are never read. A run made straight
with main.py (run/<name>/<time>/results_stats.csv) counts each CSV as one sweep.
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from src.ui.names import setup_title

REPO = Path(__file__).resolve().parents[2]
WARMUP = 5                                   # as src/utils/campaign_data.py
KINDS = ("baseline", "radix", "euler")
SKIP = ("_incomplete_", "_disturbed_")
_RADIX = re.compile(r"^(?!euler_)(.+)_(\d+)_time$")
_EULER = re.compile(r"^euler_(.+)_depth(\d+)_time$")
COLUMNS = ["setup", "sweeps", "matrices", "time_ms", "time_spread_pct", "cycle", "perms",
           "kind", "engine", "param", "method", "sources"]


def _csvs(run_dir: Path) -> list[tuple[str, str | None, str | None, Path]]:
    """(sweep id, kind folder, engine folder (both None outside the campaign layout), csv) for every CSV this run's numbers are read from."""
    out = []
    layout = False
    for sw in sorted(run_dir.glob("sweep*")):
        if not re.fullmatch(r"sweep\d+", sw.name):           # never sweep3_contaminated
            continue
        for kind in KINDS:
            for eng in sorted(p for p in (sw / kind).glob("*") if p.is_dir()):
                hits = sorted(c for c in eng.glob("*/results_stats.csv")
                              if not any(s in c.parent.name for s in SKIP))
                if hits:
                    out.append((sw.name, kind, eng.name, hits[-1]))
                    layout = True
    if layout:
        return out
    for c in sorted(run_dir.glob("**/results_stats.csv")):
        if not any(s in part for part in c.relative_to(run_dir).parts for s in SKIP):
            out.append((c.relative_to(run_dir).parent.as_posix(), None, None, c))
    return out


def _config_engine(csv_path: Path, leaf: bool) -> str:
    try:
        cfg = json.loads((csv_path.parent / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "?"
    if leaf:
        return cfg.get("euler_leaf_engine", "?")
    e = cfg.get("engine", "?")
    if e == "euler_bvn":
        return cfg.get("euler_leaf_engine", "?")
    if e in ("all", "max", "shuffled"):
        return "maximum"
    return e[:-4] if e.endswith("_bvn") else e


def _series(d: pd.DataFrame, csv_path: Path, engine_dir: str | None):
    """(key, time, cycle, perms) for every setup this CSV holds."""
    if "bvn_runtime" in d and pd.to_numeric(d["bvn_runtime"], errors="coerce").notna().any():
        eng = engine_dir or _config_engine(csv_path, leaf=False)
        yield ("baseline", eng, None, None), d["bvn_runtime"], d["bvn_cycle"], d["bvn_perms"]
    for col in d.columns:
        m = _EULER.match(col)
        if m:
            method, depth = m.group(1), int(m.group(2))
            eng = engine_dir or _config_engine(csv_path, leaf=True)
            p = col[:-len("_time")]
            yield ("euler", eng, depth, method), d[col], d[p + "_cycle"], d[p + "_perms"]
            continue
        m = _RADIX.match(col)
        if m and not col.startswith("bvn_"):
            p = col[:-len("_time")]
            if p + "_cycle" in d and p + "_perms" in d:
                yield ("radix", m.group(1), int(m.group(2)), None), d[col], d[p + "_cycle"], d[p + "_perms"]


def title(kind: str, engine: str, param, method) -> str:
    if kind == "euler":
        t = setup_title("euler", engine, depth=param)
        if method and method != "heuristic_ruined":
            t = t.replace(f"depth {param}", f"depth {param} ({method})", 1)
        return t
    return setup_title(kind, engine, base=param if kind == "radix" else None)


def setups(run_dir) -> list[dict]:
    run_dir = Path(run_dir)
    per: dict[tuple, list] = defaultdict(list)       # key -> [(sweep, time, cycle, perms, csv)]
    for sweep, kind_dir, eng, c in _csvs(run_dir):
        try:
            d = pd.read_csv(c)
        except (OSError, ValueError, pd.errors.EmptyDataError):
            continue
        for key, t, cy, pe in _series(d, c, eng):
            per[key].append((sweep, pd.to_numeric(t, errors="coerce"), pd.to_numeric(cy, errors="coerce"),
                             pd.to_numeric(pe, errors="coerce"), c, kind_dir))
    out = []
    for key, sw in per.items():
        if key[0] == "baseline" and any(s[5] == "baseline" for s in sw):
            # the Euler step times the unsplit run as well (euler_bvn): the baseline step's numbers win
            sw = [s for s in sw if s[5] == "baseline"]
        n = min(len(s[1]) for s in sw)
        lo = WARMUP if n > WARMUP else 0
        means = [(float(t.iloc[lo:n].mean()), float(cy.iloc[lo:n].mean()), float(pe.iloc[lo:n].mean()))
                 for _, t, cy, pe, *_ in sw]
        times = [m[0] * 1000 for m in means]
        mt = sum(times) / len(times)
        kind, engine, param, method = key
        out.append({
            "setup": title(kind, engine, param, method), "sweeps": len(sw), "matrices": n - lo,
            "warmup_left_out": lo > 0,
            "time_ms": mt,
            "time_spread_pct": (max(times) - min(times)) / mt * 100 if len(sw) > 1 and mt else None,
            "cycle": sum(m[1] for m in means) / len(means), "perms": sum(m[2] for m in means) / len(means),
            "kind": kind, "engine": engine, "param": param, "method": method,
            "sources": [_rel(s[4]) for s in sw]})
    order = {k: i for i, k in enumerate(KINDS)}
    out.sort(key=lambda r: (order[r["kind"]], r["engine"], r["method"] or "", r["param"] or 0))
    return out


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return p.as_posix()


def export_csv(rows: list[dict], path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow([" ; ".join(r[c]) if c == "sources" else ("" if r[c] is None else r[c]) for c in COLUMNS])
    return path


def too_short_for_figures(run_dir) -> bool:
    """True if a setup of this run has WARMUP matrices or fewer: the paper's figure scripts leave the
    first WARMUP out (src/utils/campaign_data.py), so they would draw it empty."""
    return any(not r["warmup_left_out"] for r in setups(run_dir))
