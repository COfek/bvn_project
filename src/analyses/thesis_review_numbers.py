"""Numbers that the thesis review of 2026-12-26 added to Chapter 6, all from committed results; nothing is timed.

    python -m src.analyses.thesis_review_numbers

1. Traffic model (run/tm100_2026_12): C/S of every setup on TM dense, TM sparse and the weighted sum; the
   shares of the map of Figure 5.4 that each setup wins with the times of that campaign.
2. The same kind of matrix timed in two campaigns: tm100 against the main campaign (Tables 5.1 and 5.2).
3. MoE at n = 256: S, entries, the bound of Proposition 4.2 for every base, and the setup with the
   smallest DCT as T_unit grows, at T_config = 10 us.
"""
import re

import numpy as np
import pandas as pd

from src.algorithms.radix_decomposition import extract_digit_planes
from src.utils.moe_trace import load_all
from src.utils.paths import REPO, TABLES
from src.workloads import moe256_campaign as mc


def shares(t_ms, N, C, names):
    T, R = np.meshgrid(np.logspace(-6, 0, 440), np.logspace(np.log10(5), 3, 220))   # T_config in ms
    w = np.argmin([t + T * (n + c * R) for t, n, c in zip(t_ms, N, C)], axis=0)
    return {names[i]: round(100 * float((w == i).mean()), 1) for i in np.unique(w)}


tm = pd.read_csv(REPO / "run/tm100_2026_12/tm_workload/tm_results.csv")
g = tm.groupby(["regime", "engine", "config"])[["runtime_ms", "N", "C", "C_over_S"]].mean()
print("1. traffic model, C/S")
print(g.C_over_S.unstack("config").round(4).to_string())
for reg in tm.regime.unique():
    x = g.loc[reg]
    print("   wins on the map,", reg, shares(x.runtime_ms, x.N, x.C, [" ".join(i) for i in x.index]))

print("2. tm100 weighted sum against the main campaign, T_parallel")
main = {}
for f, pat in (("tab_results_summary", r"Radix \$B=(\d+)\$"), ("tab_euler_all_engines", r"depth (\d)")):
    eng = None
    for ln in (TABLES / f"{f}.tex").read_text(encoding="utf8").splitlines():
        if m := re.search(r"\{\*\}\{(.+?)\}", ln):
            eng = m.group(1)
        cells = ln.split("&")
        if len(cells) == 5 and eng:
            t = float(re.sub(r"[^\d.]", "", cells[2]))
            if "Unsplit" in ln:
                main[eng, "BvN"] = t
            elif m := re.search(pat, ln):
                main[eng, ("B" if "Radix" in ln else "Euler d") + m.group(1)] = t
base = [r for r in tm.regime.unique() if not r.startswith("TM")][0]
gap = {k: 100 * (g.runtime_ms[(base, *k)] / v - 1) for k, v in main.items() if (base, *k) in g.index}
for k, v in sorted(gap.items(), key=lambda kv: kv[1]):
    print(f"   {k[0]:11s}{k[1]:9s}{v:+6.1f}%")

print("3. MoE at n = 256")
rows = []
for i, t in enumerate(load_all(mc.mt.TRACES)):
    for s in range(3):
        M = mc.matrix_for(i, s, t).astype(np.int64)
        S = max(M.sum(0).max(), M.sum(1).max())
        rows.append(dict(family="MMLU" if "mmlu" in t.dataset else "throughput", S=S, largest=M.max(),
                         entry=M.mean(), nonzero=(M > 0).mean(),
                         **{f"bound B={B}": sum(k * max(p.sum(0).max(), p.sum(1).max())
                                                for k, p in extract_digit_planes(M, B)) / S for B in (16, 8, 4, 2)}))
print(pd.DataFrame(rows).groupby("family").agg(["mean", "max"]).T.round(3).to_string())
m = pd.read_csv(REPO / "run/fast_engines_2026_12/moe256/moe256_summary.csv")
for f in m.regime.unique():
    y = m[m.regime == f]
    names, tu = (y.engine + " " + y.config).values, np.logspace(-6, 1, 7001)
    w = np.argmin([a + n * 1e-2 + c * tu for a, n, c in zip(y.runtime_ms, y.N, y.C)], axis=0)
    print("  ", f, "smallest DCT from T_unit [us]:",
          [(round(float(tu[i]) * 1e3, 3), names[w[i]]) for i in range(len(tu)) if i == 0 or w[i] != w[i - 1]])

print("4. weighted-sum workload, B = 2: the largest row or column sums of the planes, added over the planes")
from src.utils.matrix_generator import generate_matrix  # noqa: E402

both = []
for i in range(5, 1000):
    M = generate_matrix(256, 256, 64, np.random.default_rng(42 + i)).astype(np.int64)
    P = [p for _, p in extract_digit_planes(M, 2)]
    both.append((M.sum(1).max(), (M > 0).mean(), sum(max(p.sum(0).max(), p.sum(1).max()) for p in P)))
print("   means over 995 matrices: S %.1f, share of non-zero entries %.4f, sum over the planes %.1f" % tuple(np.mean(both, 0)))

print("5. Section 6.2: the cycle bound of Proposition 4.2 over S, by base, first 20 matrices (MoE: moe108_text_numbers.py)")
from src.workloads.tm_workload_experiment import REGIMES, make_matrix  # noqa: E402

for label, kind, knob in REGIMES:
    rng = np.random.default_rng(42)
    make_matrix(kind, knob, rng)                                       # the campaign's warm-up matrix
    b = []
    for _ in range(20):
        D = make_matrix(kind, knob, rng).astype(np.int64)
        b.append([sum(w * max(p.sum(0).max(), p.sum(1).max()) for w, p in extract_digit_planes(D, B)) / D[0].sum()
                  for B in (16, 8, 4, 2)])
    lowest, shortest = (16, 8, 4, 2)[np.mean(b, 0).argmin()], {e: g.groupby("config").apply(lambda h: (h.C / h.S).mean())[["B16", "B8", "B4", "B2"]].idxmin()
                                                               for e, g in tm[tm.regime == label].groupby("engine")}
    print("  ", label, np.mean(b, 0).round(3), "lowest bound: base", lowest, "| shortest cycle:", shortest)
    assert set(shortest.values()) == {f"B{lowest}"}
