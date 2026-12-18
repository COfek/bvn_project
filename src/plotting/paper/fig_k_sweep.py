"""The k-sweep (K17) for the thesis: does the trade-off measured at k = 256 hold for denser and sparser
demand? Chen, 2026-11-23: "we can check with higher and lower k"; Ofek, 2026-12-18: into the thesis.

Only the Hungarian engine is drawn. It is the one engine whose implementation did not change between
the k-sweep campaigns (November 2026) and the thesis's main campaign (BVN_CAMPAIGN=2026_12, where the
three scanning engines were replaced by faster implementations), so its times can stand next to the
main results. The other engines' k-sweep times were measured with the old implementations.

Data, matrices 5..104 (100 matrices; 0..4 are warm-up) of the weighted-sum workload, n = 256,
W_max = 64, seed 42, so the matrices at k = 256 are the first 100 of the main campaign's 995:
  k = 64, 128    run/k_sweep_2026_11_rerun/k<k>/{radix/max, euler/maximum}
  k = 256        run/rerun_2026_11c/sweep1/radix/max, run/euler_1000_2026_11/sweep1/euler/maximum/merged
  k = 512, 1024  run/k_sweep_2026_11/k<k>/{radix/max, euler/maximum}
The unsplit decomposition is the bvn_* columns of the Radix CSV. Euler's time is the split plus the
slowest component matrix (T_parallel), Radix's the recorded time, which includes the digit extraction.

(a) the cycle ratio C/S against k, per Radix base (Euler keeps C = S and is drawn as one line);
(b) the speed-up of T_parallel over the unsplit decomposition, per Radix base and Euler depth.

Run (PowerShell): $env:BVN_VENUE='sand'; .venv\\Scripts\\python.exe -m src.plotting.paper.fig_k_sweep
Output: PLOTS/k_sweep.pdf|png, and every number it draws in run/k_sweep_2026_11_rerun/analysis/thesis_k_sweep.txt
"""
import glob

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.paths import REPO, PLOTS
from src.plotting.winner_colors import PAPER_RC
from src.plotting.venue import FULL_W

KS = (64, 128, 256, 512, 1024)
BASES = (2, 4, 8, 16)
DEPTHS = (1, 2, 3, 4)
OUT_TXT = REPO / "run" / "k_sweep_2026_11_rerun" / "analysis" / "thesis_k_sweep.txt"


def folder(k, kind):
    sub = "radix/max" if kind == "radix" else "euler/maximum"
    if k in (64, 128):
        return REPO / "run" / "k_sweep_2026_11_rerun" / f"k{k}" / sub
    if k in (512, 1024):
        return REPO / "run" / "k_sweep_2026_11" / f"k{k}" / sub
    if kind == "radix":
        return REPO / "run" / "rerun_2026_11c" / "sweep1" / "radix" / "max"
    return REPO / "run" / "euler_1000_2026_11" / "sweep1" / "euler" / "maximum" / "merged"


def load(k, kind):
    d = folder(k, kind)
    hits = sorted(glob.glob(str(d / "*" / "results_stats.csv"))) or sorted(glob.glob(str(d / "results_stats.csv")))
    df = pd.read_csv(hits[-1])
    return df[(df.matrix_index >= 5) & (df.matrix_index <= 104)]


rows = []
for k in KS:
    r, e = load(k, "radix"), load(k, "euler")
    S = r.bvn_cycle.mean()
    T0 = r.bvn_runtime.mean() * 1e3
    rows.append(dict(k=k, setup="unsplit", n=len(r), S=S, N=r.bvn_perms.mean(), C=S, T_ms=T0))
    for b in BASES:
        p = f"maximum_{b}_"
        rows.append(dict(k=k, setup=f"B={b}", n=len(r), S=S, N=r[p + "perms"].mean(),
                         C=r[p + "cycle"].mean(), T_ms=r[p + "time"].mean() * 1e3))
    for dep in DEPTHS:
        p = f"euler_heuristic_ruined_depth{dep}_"
        rows.append(dict(k=k, setup=f"d={dep}", n=len(e), S=S, N=e[p + "perms"].mean(),
                         C=e[p + "cycle"].mean(), T_ms=(e[p + "time"] + e[p + "split"]).mean() * 1e3))
d = pd.DataFrame(rows)
d["C_over_S"] = d.C / d.S
d["N_over_k"] = d.N / d.k
d["speedup"] = [d[(d.k == x.k) & (d.setup == "unsplit")].T_ms.iloc[0] / x.T_ms for x in d.itertuples()]
OUT_TXT.write_text("Hungarian engine, matrices 5..104 of each k\n"
                   + d.to_string(index=False, float_format=lambda v: f"{v:.3f}") + "\n", encoding="utf-8")
print(OUT_TXT.read_text(encoding="utf-8"))

plt.rcParams.update(PAPER_RC)
L_IN, R_IN, GAPX_IN, MAP_H, TOP_IN, BOT_IN = 0.50, 0.08, 0.55, 1.45, 0.06, 0.95
W = (FULL_W - L_IN - R_IN - GAPX_IN) / 2
H_IN = TOP_IN + MAP_H + BOT_IN
fig = plt.figure(figsize=(FULL_W, H_IN))
ax = [fig.add_axes([(L_IN + j * (W + GAPX_IN)) / FULL_W, BOT_IN / H_IN, W / FULL_W, MAP_H / H_IN])
      for j in range(2)]
blues = {b: plt.cm.Blues(0.45 + 0.17 * i) for i, b in enumerate(BASES)}
oranges = {dep: plt.cm.Oranges(0.45 + 0.17 * i) for i, dep in enumerate(DEPTHS)}
for b in BASES:
    s = d[d.setup == f"B={b}"]
    ax[0].plot(s.k, s.C_over_S, "-s", color=blues[b], ms=3.2, lw=1, label=f"Radix $B={b}$")
    ax[1].plot(s.k, s.speedup, "-s", color=blues[b], ms=3.2, lw=1)
s = d[d.setup == "d=4"]
ax[0].plot(s.k, s.C_over_S, "--^", color=oranges[4], ms=3.2, lw=1, label="Euler, every depth")
for dep in DEPTHS:
    s = d[d.setup == f"d={dep}"]
    ax[1].plot(s.k, s.speedup, "--^", color=oranges[dep], ms=3.2, lw=1, label=f"Euler $d={dep}$")
ax[1].axhline(1, color="k", ls=":", lw=0.8)
ax[0].set_ylabel(r"cycle ratio $C/S$", labelpad=1)
ax[1].set_ylabel(r"speed-up over unsplit", labelpad=1)
ax[1].set_yscale("log")
for j, a in enumerate(ax):
    a.set_xscale("log", base=2)
    a.set_xticks(list(KS), [str(k) for k in KS])
    a.minorticks_off() if j == 0 else None
    a.set_xlabel(r"permutations per matrix $k$", labelpad=1)
    a.tick_params(pad=1.5)
    a.annotate(f"({'ab'[j]})", (0.5, 0), xycoords="axes fraction", xytext=(0, -23),
               textcoords="offset points", ha="center", va="top")
ax[1].set_xticks(list(KS), [str(k) for k in KS])
h0, l0 = ax[0].get_legend_handles_labels()
h1, l1 = ax[1].get_legend_handles_labels()
fig.legend(h0[:4] + h1, l0[:4] + l1, loc="lower center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=1.0, fontsize=8)
fig.savefig(PLOTS / "k_sweep.pdf")
fig.savefig(PLOTS / "k_sweep.png", dpi=140)
