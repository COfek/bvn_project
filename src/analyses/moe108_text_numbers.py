"""Every number of the thesis's Section 6.2 (MoE traffic at n = 256), from one campaign folder.

Reads <BVN_RUN_ROOT, default run/moe108_2026_12>/moe256/moe256_results.csv and moe256_repair.csv, and
regenerates the same matrices for their largest entry and for the Radix cycle bound of every base.
No timing. For the earlier 36 matrices: BVN_RUN_ROOT=run/fast_engines_2026_12.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from src.algorithms.radix_decomposition import extract_digit_planes
from src.utils.moe_trace import load_all
from src.utils.paths import REPO
from src.workloads import moe256_campaign as mc

RUN = REPO / os.environ.get("BVN_RUN_ROOT", "run/moe108_2026_12") / "moe256"
d = pd.read_csv(RUN / "moe256_results.csv")
one = d.drop_duplicates(["trace_idx", "sample"])
print(f"{len(one)} matrices, per family", one.groupby("regime").size().to_dict())
print("column skew", one.col_skew.min().round(3), "to", one.col_skew.max().round(3))

traces, rows = load_all(mc.mt.TRACES), []
for r in one.itertuples():
    D = mc.matrix_for(r.trace_idx, r.sample, traces[r.trace_idx]).astype(np.int64)
    S = max(D.sum(0).max(), D.sum(1).max())
    assert S == r.S
    rows.append(dict(family=r.regime, S=S, largest=D.max(), entry=D.mean(), nonzero=(D > 0).mean(),
                     **{f"bound/S B={B}": sum(k * max(p.sum(0).max(), p.sum(1).max())
                                              for k, p in extract_digit_planes(D, B)) / S for B in (16, 8, 4, 2)}))
f = pd.DataFrame(rows).groupby("family")
print(f.mean().T.round(4).to_string(), "\nlargest entry", f.largest.max().to_dict())
bound = f.mean()

m = d.groupby(["regime", "engine", "config"])[["runtime_ms", "N", "C", "C_over_S"]].mean()
t = m.runtime_ms.unstack("config")
print("\nT_parallel, unsplit over B = 2:\n", (t["BvN"] / t["B2"]).round(1).to_string())
c = m.C_over_S.unstack("config")
print("\nC/S over the bound:")
print(pd.DataFrame({B: c[f"B{B}"] / c.index.get_level_values(0).map(bound[f"bound/S B={B}"]) for B in (16, 8, 4, 2)}).round(3).to_string())
print("\nC/S range over the engines:\n", c.groupby(level=0).agg(["min", "max"]).T.round(3).to_string())

u = d[d.config == "BvN"]
eq = u[u.C == u.S]
print(f"\nunsplit C = S exactly: {len(eq.drop_duplicates(['trace_idx', 'sample']))} matrices, {len(eq)} decompositions, "
      f"median share of full permutations {(eq.full_perms / eq.N).median():.3f}")
strong = u[u.engine != "WWFA"]
print(f"strong engines, unsplit C/S: {strong.C_over_S.min():.4f} to {strong.C_over_S.max():.4f}; means\n",
      u.groupby(["regime", "engine"]).C_over_S.mean().round(4).to_string())

print("\nDCT at T_config = 10 us, over T_unit:")
tu = np.logspace(-6, 1, 7001)                                      # ms per unit
for fam in m.index.levels[0]:
    y = m.loc[fam].reset_index()
    cost = np.array([a + n * 1e-2 + cc * tu for a, n, cc in zip(y.runtime_ms, y.N, y.C)])
    w, names = cost.argmin(0), (y.engine + " " + y.config).values
    print("  ", fam, [(f"{tu[i] * 1e3:.3g} us", names[w[i]]) for i in range(len(tu)) if i == 0 or w[i] != w[i - 1]])
    for e in y.engine.unique():
        un = cost[((y.engine == e) & (y.config == "BvN")).values][0]
        sp = cost[((y.engine == e) & (y.config != "BvN")).values].min(0)
        print(f"      {e}: some Radix base ahead of unsplit up to T_unit = {tu[sp < un].max() * 1e3:.0f} us")
rep = RUN / "moe256_repair.csv"
if rep.exists():
    print("\n", pd.read_csv(rep).groupby(["family", "B", "engine"]).mean(numeric_only=True).drop(columns="matrix").round(3).to_string())
