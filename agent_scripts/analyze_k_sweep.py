"""K17 (Chen, 2026-11-23: "check with higher and lower k"): summary and overview figure.

Reads, for k = 64, 128, 256, 512, 1024 (n = 256, max_weight 64, seed 42), matrices 5..104 of:
  k = 64, 128    run/k_sweep_2026_11_rerun   (clean rerun, 2026-11-29; the 11-27 times were
                                              10-23% slow because the machine was busy)
  k = 256        sweep 1 of the November main campaign (the paper's k):
                 Radix/baseline rerun_2026_11c (Hungarian, WWFA) or rerun_2026_11 (GW engines),
                 Euler euler_1000_2026_11/<engine>/merged
  k = 512, 1024  run/k_sweep_2026_11         (2026-11-27, clean)
Hungarian's unsplit baseline is the bvn_* columns of its Radix CSV; the other engines' come from
baseline/<engine>. Euler's T is the slowest leaf plus the split (T_parallel, as in the paper).
S = the unsplit Hungarian cycle (exact decomposition).

Writes run/k_sweep_2026_11_rerun/analysis/k17_summary.csv and k17_overview.png.
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from _paths import REPO  # noqa: E402

OUT = REPO / "run" / "k_sweep_2026_11_rerun" / "analysis"
KS = (64, 128, 256, 512, 1024)
ENG = [("max", "maximum", "Hungarian"), ("heavy", "heavy", "GW Dynamic"),
       ("heavy_static", "heavy_static", "GW Static"), ("wwfa", "wwfa", "WWFA")]


def csv(d):
    hits = sorted(glob.glob(str(REPO / d / "*" / "results_stats.csv"))) or \
        sorted(glob.glob(str(REPO / d / "results_stats.csv")))
    if not hits:
        raise FileNotFoundError(d)
    df = pd.read_csv(hits[-1])
    return df[(df.matrix_index >= 5) & (df.matrix_index <= 104)]


def folder(k, kind, e_radix, e_euler):
    e = e_euler if kind == "euler" else e_radix
    if k in (64, 128):
        return f"run/k_sweep_2026_11_rerun/k{k}/{kind}/{e}"
    if k in (512, 1024):
        return f"run/k_sweep_2026_11/k{k}/{kind}/{e}"
    if kind == "euler":
        return f"run/euler_1000_2026_11/sweep1/euler/{e}/merged"
    if e in ("wwfa", "max"):
        return f"run/rerun_2026_11c/sweep1/{kind}/{e}"
    return f"run/rerun_2026_11/sweep1/{kind}/{e}"


def summary():
    rows = []
    for k in KS:
        for e_r, e_e, name in ENG:
            r = csv(folder(k, "radix", e_r, e_e))
            b = r if e_r == "max" else csv(folder(k, "baseline", e_r, e_e))
            eu = csv(folder(k, "euler", e_r, e_e))
            rows.append(dict(k=k, eng=name, cfg="unsplit", N=b.bvn_perms.mean(),
                             C=b.bvn_cycle.mean(), T=b.bvn_runtime.mean() * 1000, n=len(b)))
            for base in (2, 4, 8, 16):
                p = f"{e_e}_{base}"
                rows.append(dict(k=k, eng=name, cfg=f"B={base}", N=r[p + "_perms"].mean(),
                                 C=r[p + "_cycle"].mean(), T=r[p + "_time"].mean() * 1000,
                                 n=len(r)))
            for dep in (1, 2, 3, 4):
                p = f"euler_heuristic_ruined_depth{dep}"
                rows.append(dict(k=k, eng=name, cfg=f"E{dep}", N=eu[p + "_perms"].mean(),
                                 C=eu[p + "_cycle"].mean(),
                                 T=(eu[p + "_time"] + eu[p + "_split"].fillna(0)).mean() * 1000,
                                 n=len(eu)))
    d = pd.DataFrame(rows)
    S = d[(d.cfg == "unsplit") & (d.eng == "Hungarian")].set_index("k")["C"]
    d["S"] = d["k"].map(S)
    d["C_over_S"] = d["C"] / d["S"]
    d["N_over_k"] = d["N"] / d["k"]
    u = d[d.cfg == "unsplit"].set_index(["k", "eng"])
    d["N_over_unsplit"] = [r.N / u.loc[(r.k, r.eng), "N"] for r in d.itertuples()]
    d["speedup_vs_unsplit"] = [u.loc[(r.k, r.eng), "T"] / r.T for r in d.itertuples()]
    return d


def figure(d, path):
    engs = [e for _, _, e in ENG]
    sty = {"unsplit": ("black", "-", "o", "unsplit")}
    for i, b in enumerate((2, 4, 8, 16)):
        sty[f"B={b}"] = (plt.cm.Blues(0.4 + 0.18 * i), "-", "s", f"Radix B={b}")
    for i, e in enumerate((1, 2, 3, 4)):
        sty[f"E{e}"] = (plt.cm.Oranges(0.4 + 0.18 * i), "--", "^", f"Euler depth {e}")
    metrics = [("N_over_k", "N / k (configurations per permutation)", True),
               ("C_over_S", "C / S", False),
               ("T", "T_compute (ms)", True),
               ("speedup_vs_unsplit", "speed-up vs unsplit (same engine)", True)]
    fig, ax = plt.subplots(len(metrics), 4, figsize=(16, 14.4), sharex=True)
    for r, (m, yl, logy) in enumerate(metrics):
        for c, e in enumerate(engs):
            a = ax[r][c]
            for cfg, (col, ls, mk, lab) in sty.items():
                if m == "speedup_vs_unsplit" and cfg == "unsplit":
                    continue
                s = d[(d.eng == e) & (d.cfg == cfg)].sort_values("k")
                a.plot(s.k, s[m], color=col, ls=ls, marker=mk, ms=4, label=lab)
            a.set_xscale("log", base=2)
            a.set_xticks(list(KS), [str(k) for k in KS])
            if logy:
                a.set_yscale("log")
            a.grid(alpha=.3)
            if r == 0:
                a.set_title(e)
            if c == 0:
                a.set_ylabel(yl)
            if r == len(metrics) - 1:
                a.set_xlabel("k (permutations per matrix)")
    ax[0][0].legend(fontsize=8)
    fig.suptitle("K17: n = 256, 100 matrices per k; k=64,128 rerun 11-29, "
                 "k=256 main campaign sweep 1, k=512,1024 run 11-27")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    d = summary()
    d.to_csv(OUT / "k17_summary.csv", index=False)
    figure(d, OUT / "k17_overview.png")
    print(OUT)
