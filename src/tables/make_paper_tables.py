"""Generate the three Chapter 6 tables from the variance campaign.

These three tables previously had no generator anywhere in the repository. They
had been assembled by hand from four different campaign directories, one of
which AGENT_GUIDE.md marks "Superseded -- do not cite", so a single table could
carry its timings from one campaign and its cycles from another.

    tab_results_summary.tex    Radix across engines
    tab_euler_all_engines.tex  Euler across engines
    tab_euler_vs_radix.tex     Euler against Radix, on identical matrices

Source: run/variance_2026/sweep{1,2,3}/, three full repetitions of the campaign
run on 2026-08-30 and 2026-08-31 on an idle machine. Every reported time is the
mean over the three sweeps, so a single unlucky run cannot set a number, and the
script reports the spread between sweeps so the paper can state a reproducibility
figure. Cycle length and permutation count are deterministic given the seed and
are identical across all three; the script asserts that rather than assuming it.

The comparison table needed care. Euler campaigns run 105 matrices and the Radix
campaign 1000, and the generator seeds matrix i as random_seed + i, so the Euler
matrices are the Radix campaign's first 105. Restricting the Radix side to that
window makes the comparison exact: identical matrices, identical S.

Two traps this script avoids, both of which have bitten:
  * sweep3_contaminated must not be globbed in. It is the original sweep 3,
    measured while the machine was in use, kept as evidence.
  * the runner computes the BvN baseline only for engines in a gate list, so
    plain heavy/heavy_static/wfa runs have an empty bvn column and their
    baselines live under sweep*/baseline/ from a separate _bvn run.

Usage:  .venv/Scripts/python.exe -m src.tables.make_paper_tables
"""
from __future__ import annotations
from src.utils.paths import PAPER, REPO, TABLES  # repository-relative paths

import glob
import os
import sys
from datetime import datetime

import pandas as pd

from src.utils.radix_extraction import add_to_radix_times, extraction_ms  # noqa: E402
from src.utils.campaign_data import CAMPAIGN, CHARGE_EXTRACTION, campaign_csv, sweeps_for  # noqa: E402

ROOT = str(REPO)
OUT = str(TABLES)

WARMUP = 5          # matrices discarded to exclude JIT compilation, as 6.1 states
SWEEPS = (1, 2, 3)  # named, never globbed: sweep3_contaminated must stay out

# engine key in the CSV column names -> name used in the paper
ENGINES = [("max", "maximum", "Hungarian"),
           ("wfa", "wfa", "WFA"),
           ("heavy", "heavy", "GW Dynamic"),
           ("heavy_static", "heavy_static", "GW Static")]
if CAMPAIGN != "variance_2026":   # the November rerun: WWFA is the weak engine, in place of WFA
    ENGINES = [("wwfa", "wwfa", "WWFA") if e[0] == "wfa" else e for e in ENGINES]

BASES = [16, 8, 4, 2]
DEPTHS = [1, 2, 3, 4]

spreads: list[float] = []   # every between-sweep spread seen, for the summary


# N counts distinct configurations: Proposition 3 takes the union of the component decompositions
# as a set, a repeated configuration merged with its weights added (Chen, 2026-12-09). The campaign
# CSVs hold the multiset count; run/distinct_configurations_2026_12/per_matrix.csv (written by
# agent_scripts/count_repeated_configurations.py) holds both counts for the same 995 matrices.
SET_N = pd.read_csv(os.path.join(ROOT, "run", "distinct_configurations_2026_12", "per_matrix.csv")
                    ).groupby(["method", "engine", "param"])[["N", "N_distinct"]].mean()


def as_set(n_multi: float, method: str, engine: str, param: int) -> float:
    """The mean N of a setup with repeated configurations merged, checked against the campaign."""
    r = SET_N.loc[(method, engine, param)]
    assert abs(r.N - n_multi) < 1e-6, (
        f"{method}/{engine}/{param}: the set count was made on other matrices "
        f"(multiset N {r.N} there, {n_multi} in the campaign)")
    return r.N_distinct


def newest(pattern: str) -> str:
    hits = sorted(glob.glob(os.path.join(ROOT, pattern)))
    if not hits:
        sys.exit(f"no campaign matches {pattern}")
    return hits[-1]


def frame(sweep: int, kind: str, engine: str, rows: int | None = None) -> pd.DataFrame:
    """One sweep's results for one engine. kind is radix, euler or baseline."""
    d = pd.read_csv(campaign_csv(sweep, kind, engine))
    if kind == "radix" and CHARGE_EXTRACTION:
        # the campaign timed the slowest plane only; charge the digit extraction
        d = add_to_radix_times(d, "variance")
    d = d.iloc[WARMUP:]
    return d.iloc[:rows] if rows else d


def across(kind: str, engine: str, column: str, rows: int | None = None) -> float:
    """Mean of a column over the three sweeps, recording the spread between them."""
    per = [frame(s, kind, engine, rows)[column].mean() for s in sweeps_for(engine)]
    if per[0] and max(per) > 0:
        spreads.append((max(per) - min(per)) / (sum(per) / len(per)) * 100)
    return sum(per) / len(per)


def across_sum(kind: str, engine: str, columns: list[str]) -> float:
    """Mean over the three sweeps of the sum of several columns (e.g. T_parallel = split +
    slowest component), recording the spread of that sum between the sweeps."""
    per = [sum(frame(s, kind, engine)[c].mean() for c in columns) for s in sweeps_for(engine)]
    if per[0] and max(per) > 0:
        spreads.append((max(per) - min(per)) / (sum(per) / len(per)) * 100)
    return sum(per) / len(per)


def fixed(kind: str, engine: str, column: str, rows: int | None = None) -> float:
    """A deterministic quantity: identical across sweeps, and checked to be."""
    per = [frame(s, kind, engine, rows)[column].mean() for s in sweeps_for(engine)]
    assert max(per) - min(per) < 1e-6, (
        f"{kind}/{engine}/{column} differs between sweeps: {per}. "
        "Cycle and permutation counts are deterministic given the seed; if they "
        "differ, the sweeps are not the same experiment.")
    return per[0]


def baseline_source(dir_key: str) -> str:
    """Hungarian gets its baseline from the radix run; the others need the _bvn run."""
    return "radix" if dir_key == "max" else "baseline"


def stamp(path: str) -> str:
    return os.path.basename(os.path.dirname(path))


# BVN_CAMPAIGN=2026_12: one run of every engine (Ofek 2026-12-09)
TIMES = ("% Times: one run of every engine (Hungarian, whose engine did not change, its first November run);"
         if CAMPAIGN == "2026_12" else
         f"% Times are the mean over {len(SWEEPS)} full repetitions of the campaign;")


def where(kind: str, engine: str) -> str:
    """The folder a table row reads, relative to the repository, its sweeps written sweep{1,2,3}."""
    s = sweeps_for(engine)
    path = os.path.relpath(os.path.dirname(os.path.dirname(campaign_csv(s[0], kind, engine))), ROOT)
    path = path.replace(os.sep, "/")
    if len(s) > 1:
        path = path.replace(f"sweep{s[0]}/", "sweep{" + ",".join(map(str, s)) + "}/")
    return path + "/"


def header(title: str, sources: list[tuple[str, str]], n: int) -> str:
    lines = [f"% {title}",
             f"% Generated by src/tables/make_paper_tables.py on "
             f"{datetime.now().strftime('%Y-%m-%d %H:%M')}.",
             f"% Do not edit by hand: rerun the script instead.",
             TIMES,
             f"% cycle and permutation counts are identical across all of them.",
             f"% Sample: {n} matrices per sweep after discarding the first {WARMUP}.",
             "% Sources:"]
    lines += [f"%   {label:<12s} {path}" for label, path in sources]
    return "\n".join(lines) + "\n"


def bold_min(values, fmt):
    lo = min(values)
    return [(r"\textbf{" + fmt(v) + "}") if v == lo else fmt(v) for v in values]


def f1(v):
    return f"{v:.1f}"


def f0(v):
    return f"{v:.0f}"


# --------------------------------------------------------------------------
# Radix across engines
# --------------------------------------------------------------------------
def table_radix() -> str:
    sources, rows, n = [], [], None
    for dir_key, col_key, name in ENGINES:
        bsrc = baseline_source(dir_key)
        sources.append((name, where("radix", dir_key)
                              + ("" if bsrc == "radix" else " + " + where("baseline", dir_key))))
        n = len(frame(1, "radix", dir_key))
        times = [across(bsrc, dir_key, "bvn_runtime") * 1000] + \
                [across("radix", dir_key, f"{col_key}_{b}_time") * 1000 for b in BASES]
        cycles = [fixed(bsrc, dir_key, "bvn_cycle")] + \
                 [fixed("radix", dir_key, f"{col_key}_{b}_cycle") for b in BASES]
        perms = [as_set(fixed(bsrc, dir_key, "bvn_perms"), "bvn", col_key, 0)] + \
                [as_set(fixed("radix", dir_key, f"{col_key}_{b}_perms"), "radix", col_key, b)
                 for b in BASES]
        labels = ["Unsplit"] + [f"Radix $B={b}$" for b in BASES]
        rows.append((name, labels, bold_min(times, f1),
                     bold_min(cycles, f0), bold_min(perms, f0)))

    out = [header("Radix across engines, dense generated workload", sources, n),
           r"\begin{tabular}{llrrr}", r"\toprule",
           r"\textbf{Engine} & \textbf{Splitting} & \textbf{$\TPc$ (ms)} & "
           r"$C$ & $N$ \\",
           r"\midrule"]
    for i, (name, labels, tc, tl, tp) in enumerate(rows):
        out.append(r"\multirow{5}{*}{" + name + "}")
        for lab, a, b, c in zip(labels, tc, tl, tp):
            out.append(f"  & {lab:<14s} & {a:<16s} & {b:<16s} & {c:<16s} \\\\")
        out.append(r"\midrule" if i < len(rows) - 1 else r"\bottomrule")
    out.append(r"\end{tabular}")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------
# Euler across engines
# --------------------------------------------------------------------------
def table_euler() -> str:
    sources, rows, n = [], [], None
    for dir_key, col_key, name in ENGINES:
        # The BvN baseline row is Table 2's (the Radix campaign's baseline run): since the Euler
        # campaign covers the same 995 matrices (2026-11-24), one baseline is printed for both
        # tables. Its time is not added to the spread again (table_radix() already recorded it).
        bsrc = baseline_source(dir_key)
        sources.append((name, where("euler", col_key) + "; baseline as Table 2"))
        n = len(frame(1, "euler", col_key))
        assert n == len(frame(1, "radix", dir_key)), "Euler and Radix must cover the same matrices"
        base_t = sum(frame(s, bsrc, dir_key)["bvn_runtime"].mean() for s in sweeps_for(dir_key)) / len(sweeps_for(dir_key))
        times = [base_t * 1000] + \
                [across_sum("euler", col_key, [f"euler_heuristic_ruined_depth{k}_time",
                                               f"euler_heuristic_ruined_depth{k}_split"]) * 1000
                 for k in DEPTHS]   # T_parallel: the split plus the slowest component (K13)
        cycles = [fixed(bsrc, dir_key, "bvn_cycle")] + \
                 [fixed("euler", col_key, f"euler_heuristic_ruined_depth{k}_cycle") for k in DEPTHS]
        perms = [as_set(fixed(bsrc, dir_key, "bvn_perms"), "bvn", col_key, 0)] + \
                [as_set(fixed("euler", col_key, f"euler_heuristic_ruined_depth{k}_perms"),
                        "euler", col_key, k) for k in DEPTHS]
        labels = ["Unsplit"] + [f"depth {k}" for k in DEPTHS]
        rows.append((name, labels, bold_min(times, f1),
                     bold_min(cycles, f0), bold_min(perms, f0)))

    out = [header("Euler splitting across engines, dense generated workload", sources, n),
           r"\begin{tabular}{llrrr}", r"\toprule",
           r"\textbf{Engine} & \textbf{Splitting} & \textbf{$\TPc$ (ms)} & "
           r"$C$ & $N$ \\", r"\midrule"]
    for i, (name, labels, tc, tl, tp) in enumerate(rows):
        out.append(r"\multirow{5}{*}{" + name + "}")
        for lab, a, b, c in zip(labels, tc, tl, tp):
            out.append(f"  & {lab:<13s} & {a:<16s} & {b:<16s} & {c:<16s} \\\\")
        out.append(r"\midrule" if i < len(rows) - 1 else r"\bottomrule")
    out.append(r"\end{tabular}")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------
# Radix scaled against unscaled (the scale sweep)
# --------------------------------------------------------------------------
SCALE_RUN = os.environ.get("BVN_RUN_ROOT", "run/rerun_2026_11e")   # the scale sweep lives with the workloads


def table_scale() -> str:
    """Radix(B, c) against Radix(B, 1) on the scale sweep's own matrices.

    The tight scale depends on the matrix's largest entry, so each matrix has its own: per
    matrix we keep the scale with the shortest cycle among c = 1 and the two tight scales (for
    the natural plane count and one plane more), then average over the matrices. Fig. 3 draws
    the same selection (fig_paper_tradeoffs.py).
    """
    from src.utils.radix_extraction import correct_scale_results
    path = os.path.join(ROOT, SCALE_RUN, "radix_scale", "scale_results.csv")
    res = pd.read_csv(path)
    if SCALE_RUN == "run":          # only the old campaign lacks the digit-extraction time
        res = correct_scale_results(res)
    res = res[res.regime == "Uniform"]
    n = res.matrix.nunique()
    names = [name for _d, _c, name in ENGINES]
    out = [header("Radix scaled against unscaled, dense generated workload",
                  [("all engines", os.path.relpath(path, ROOT).replace(os.sep, "/"))], n)
           .replace(TIMES + "\n"
                    "% cycle and permutation counts are identical across all of them.\n", "")
           .replace(f" per sweep after discarding the first {WARMUP}", ", one run of the scale sweep"),
           r"\begin{tabular}{ll rr rr rr}", r"\toprule",
           r"& & \multicolumn{2}{c}{$\Tc$ (ms)} & \multicolumn{2}{c}{$C/S$} "
           r"& \multicolumn{2}{c}{$N$} \\",
           r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
           r"\textbf{Engine} & \textbf{Base} & $c=1$ & scaled & $c=1$ & scaled & $c=1$ & scaled \\",
           r"\midrule"]
    for i, name in enumerate(names):
        e = res[res.engine == name]
        best = e.loc[e.groupby(["base", "matrix"]).C_over_S.idxmin()].groupby("base").mean(numeric_only=True)
        unsc = e[e.scale == 1].groupby("base").mean(numeric_only=True)
        out.append(r"\multirow{4}{*}{" + name + "}")
        for b in BASES:
            u, s = unsc.loc[b], best.loc[b]
            out.append(f"  & $B={b}$ & {u.runtime_ms:.1f} & {s.runtime_ms:.1f} & "
                       f"{u.C_over_S:.3f} & {s.C_over_S:.3f} & {u.N:.0f} & {s.N:.0f} \\\\")
        out.append(r"\midrule" if i < len(names) - 1 else r"\bottomrule")
    out.append(r"\end{tabular}")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------
# Euler against Radix, on the SAME matrices
# --------------------------------------------------------------------------
def extraction_mean_ms(base: int, rows: int) -> float:
    """Mean digit-extraction time over the matrices a table covers (after warm-up)."""
    ext = extraction_ms("variance")
    idx = range(WARMUP, WARMUP + rows)
    return sum(ext[(i, base)] for i in idx) / len(idx)


# The hardware point of Table 4's DCT column (Chen K14): on Figure 5's line T_unit = 10 T_config,
# in the middle of the map's main region. DCT = T_parallel + N T_config + C T_unit, in ms.
EVR_TCFG_MS, EVR_TUNIT_MS = 0.010, 0.100


def table_evr() -> str:
    n = len(frame(1, "euler", "maximum"))

    S_e = fixed("euler", "maximum", "bvn_cycle")
    S_r = fixed("radix", "max", "bvn_cycle", rows=n)
    assert abs(S_e - S_r) < 1e-6, (
        f"the two sides are not the same draw: S={S_e} vs {S_r}. "
        "The comparison in this table is only meaningful on identical matrices.")

    planes = {b: int(frame(1, "radix", "max", n)[f"maximum_{b}_planes"].mode().iloc[0])
              for b in BASES}
    pairs = [(1, [16, 8]), (2, [4]), (3, [2]), (4, [])]

    out = [header("Euler leaves against Radix digit planes, Hungarian engine, "
                  "identical matrices",
                  [("Euler", where("euler", "maximum")),
                   ("Radix", where("radix", "max") + f" (first {n} matrices, "
                             f"the window the Euler campaign covers)")], n),
           r"\begin{tabular}{lrrrrrrr}", r"\toprule",
           r"\textbf{Splitting} & $K$ & \textbf{$\max_k \Tc$ (ms)} & "
           r"\textbf{$T_{\mathrm{split}}$ (ms)} & \textbf{$\TPc$ (ms)} & $C/S$ & $N$ & "
           r"\textbf{DCT (ms)} \\",
           r"\midrule"]

    for j, (depth, bases) in enumerate(pairs):
        pre = f"euler_heuristic_ruined_depth{depth}"
        e_unit = across("euler", "maximum", f"{pre}_time") * 1000
        e_split = across("euler", "maximum", f"{pre}_split") * 1000
        block = [(f"Euler depth {depth}", 2 ** depth, e_unit, e_split,
                  e_unit + e_split, fixed("euler", "maximum", f"{pre}_cycle") / S_e,
                  as_set(fixed("euler", "maximum", f"{pre}_perms"), "euler", "maximum", depth))]
        for b in bases:
            # the total now includes the digit extraction; report it in the split
            # column, as Euler's split is, and the slowest plane as the unit time
            total = across("radix", "max", f"maximum_{b}_time", rows=n) * 1000
            ext = extraction_mean_ms(b, n)
            block.append((f"Radix $B={b}$", planes[b], total - ext, ext, total,
                          fixed("radix", "max", f"maximum_{b}_cycle", rows=n) / S_r,
                          as_set(fixed("radix", "max", f"maximum_{b}_perms", rows=n),
                                 "radix", "maximum", b)))

        totals = bold_min([r[4] for r in block], f1)
        ratios = bold_min([r[5] for r in block], lambda v: f"{v:.3f}")
        perms = bold_min([r[6] for r in block], f0)
        # DCT at the hardware point above, from the mean C (= C/S times S) and the mean N
        S_blk = [S_e] + [S_r] * len(bases)
        dcts = [r[4] + r[6] * EVR_TCFG_MS + r[5] * s * EVR_TUNIT_MS for r, s in zip(block, S_blk)]
        for r, v in zip(block, dcts):
            print(f"  Table 4 DCT  {r[0]:<16s} {v:8.1f} ms")
        if bases:   # how much higher the best Radix base's DCT is than Euler's (quoted in 6.4)
            print(f"  Table 4 DCT  best Radix above Euler by {(min(dcts[1:]) / dcts[0] - 1) * 100:.1f}%")
        dcts = bold_min(dcts, f0)
        for (lab, units, unit, split, _t, _c, _p), tot, rat, per, dc in zip(
                block, totals, ratios, perms, dcts):
            sp = r"$\sim$0" if split is None else f"{split:.1f}"
            out.append(f"{lab:<20s} & {units:<3d} & {unit:5.1f} & {sp:<7s} & "
                       f"{tot:<15s} & {rat:<15s} & {per:<14s} & {dc} \\\\")
        if depth == 4:
            out.append(r"Radix (none)         & -- & --   & --     & -- "
                       r"           & --            & --             & -- \\")
        out.append(r"\midrule" if j < len(pairs) - 1 else r"\bottomrule")

    out.append(r"\end{tabular}")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    for fname, build in (("tab_results_summary.tex", table_radix),
                         ("tab_radix_scale.tex", table_scale),
                         ("tab_euler_all_engines.tex", table_euler),
                         ("tab_euler_vs_radix.tex", table_evr)):
        text = build()
        with open(os.path.join(OUT, fname), "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"wrote {fname}  ({len(text.splitlines())} lines)")

    if spreads:
        spreads.sort()
        mid = spreads[len(spreads) // 2]
        print(f"\nbetween-sweep spread over {len(spreads)} timed cells: "
              f"median {mid:.1f}%, worst {spreads[-1]:.1f}%")
