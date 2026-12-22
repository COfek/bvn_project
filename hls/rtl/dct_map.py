"""DCT with the computation in hardware: table and winner maps. python -m hls.rtl.dct_map   (from the repository root)

Hardware: clocks of the simulated circuits (hw_100.csv, hw_100_hungarian.csv, hw_995_new.csv: matrices 5..999) at an ASSUMED clock of 1 GHz. Software: the paper's
campaign (2026_12) on the same 995 matrices. Same engines on both sides: WWFA, GW Static, GW Dynamic, Hungarian. DCT = T_compute + N T_config + C T_unit, on the grid of the paper's winner map (T_config 1 ns to 1 ms, r 5 to 1000). Writes hw_table.csv and hw_dct_map.png."""
import os
os.environ.setdefault("BVN_CAMPAIGN", "2026_12"); os.environ.setdefault("BVN_RUN_ROOT", "run/fast_engines_2026_12")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

from src.utils.campaign_data import EULER_WINDOW, euler_frame, radix_frame

HERE = os.path.dirname(os.path.abspath(__file__))
hw = pd.concat([pd.read_csv(os.path.join(HERE, f)) for f in ("hw_100.csv", "hw_100_hungarian.csv")])
new = pd.read_csv(os.path.join(HERE, "hw_995_new.csv"))       # matrices 105..999, and 5, 55, 104 again as a check
key, val = ["matrix", "setup", "level", "engine"], ["N", "C", "split_clocks", "engine_clocks", "clocks", "hash"]
twice = hw.merge(new, on=key, suffixes=("", "_2"))
assert len(twice) == 3 * 36 and all((twice[v] == twice[v + "_2"]).all() for v in val)
hw = pd.concat([hw, new]).drop_duplicates(key)
assert len(hw) == 995 * 36 and set(hw.matrix) == set(range(5, 1000)) and (hw.C >= 0).all()
ENG = {"wwfa": "WWFA", "heavy_static": "GW Static", "heavy": "GW Dynamic", "maximum": "Hungarian"}
def first(df):                            # the campaign's window, matrices 5..999, in order
    df = df.sort_values("matrix_index"); assert df.matrix_index.tolist() == list(range(5, 1000)); return df
rows = []
for e, name in ENG.items():
    dr, de = first(radix_frame("max" if e == "maximum" else e, rows=EULER_WINDOW)), first(euler_frame(e))
    for (s, l), g in hw[hw.engine == e].groupby(["setup", "level"], sort=False):
        g = g.sort_values("matrix")
        if s == "none":
            n, c, t, lab = de["bvn_perms"], de["bvn_cycle"], de["bvn_runtime"], "unsplit"
        elif s == "B":
            n, c, t, lab = dr[f"{e}_{l}_perms"], dr[f"{e}_{l}_cycle"], dr[f"{e}_{l}_time"], f"Radix B={l}"
        else:
            k = f"euler_heuristic_ruined_depth{l}"
            n, c, t, lab = de[k + "_perms"], de[k + "_cycle"], de[k + "_time"] + de[k + "_split"], f"Euler depth {l}"
        rows.append(dict(engine=name, setup=lab, N_hw=g.N.mean(), N_sw=n.mean(), C_hw=g.C.mean(), C_sw=c.mean(), same_C=(g.C.values == c.values).mean(), same_N=(g.N.values == n.values).mean(),
                         split_us=g.split_clocks.mean() / 1e3, hw_us=g.clocks.mean() / 1e3, sw_ms=t.mean() * 1e3))
T = pd.DataFrame(rows); T["speedup"] = T.sw_ms * 1e3 / T.hw_us
T.to_csv(os.path.join(HERE, "hw_table.csv"), index=False)
if __name__ == "__main__":
    print(T.round(2).to_string(index=False))
    lab = [f"{a}, {b}" for a, b in zip(T.engine, T.setup)]
    r = np.logspace(np.log10(5), 3, 400)
    cases = [("(a) Software, measured", T.N_sw, T.C_sw, T.sw_ms / 1e3), ("(b) Hardware, simulated circuits at 1 GHz", T.N_hw, T.C_hw, T.hw_us / 1e6),
             ("hardware at 250 MHz", T.N_hw, T.C_hw, T.hw_us / 1e6 * 4), ("no computation time", T.N_hw, T.C_hw, T.hw_us * 0)]
    def winners(n, c, t, lo):
        X, Y = np.meshgrid(np.logspace(lo, -3, 600), r)
        return X, Y, np.argmin([t[i] + X * (n[i] + c[i] * Y) for i in range(len(T))], axis=0)
    for ttl, n, c, t in cases:
        for lo, g in ((-9, "paper grid, from 1 ns"), (-6, "from 1 us only")):
            w = winners(n, c, t, lo)[2]
            print(ttl, "|", g, {lab[x]: f"{(w == x).mean():.1%}" for x in np.unique(w)})
    # what each family can still reach: DCT of the best setup of a family over the best of all, at T_unit = 5 T_config
    fam = {"Hungarian unsplit": (T.engine == "Hungarian") & (T.setup == "unsplit"), "Hungarian + Euler": (T.engine == "Hungarian") & T.setup.str.startswith("Euler"),
           "GW Dynamic unsplit": (T.engine == "GW Dynamic") & (T.setup == "unsplit"), "GW Dynamic + Euler": (T.engine == "GW Dynamic") & T.setup.str.startswith("Euler"), "Radix, any": T.setup.str.startswith("Radix")}
    for x in (1e-6, 1e-5, 1e-4, 1e-3):
        d = T.hw_us / 1e6 + x * (T.N_hw + 5 * T.C_hw)
        print(f"hardware, T_config {x * 1e6:g} us, r 5: best {lab[d.idxmin()]} {d.min() * 1e3:.2f} ms;", {k: f"+{(d[m].min() / d.min() - 1) * 100:.2f}%" for k, m in fam.items()})
    res = [winners(n, c, t, -9) for _, n, c, t in cases[:2]]
    used = sorted({x for q in res for x in np.unique(q[2])}, key=lambda x: -sum((q[2] == x).sum() for q in res))
    pal = {"Hungarian, unsplit": "#1f5fa8", "GW Dynamic, unsplit": "#9ecae1", "Hungarian, Euler depth 1": "#dfc7e8", "Hungarian, Euler depth 2": "#b58bc9",
           "Hungarian, Euler depth 3": "#8a4fa8", "Hungarian, Euler depth 4": "#54207a",  "WWFA, Radix B=2": "#e07b1a", "GW Static, Radix B=2": "#f3c98b", "WWFA, Radix B=4": "#a8480c", "GW Dynamic, Euler depth 1": "#cfe8cf",
           "GW Dynamic, Euler depth 2": "#93cc93", "GW Dynamic, Euler depth 3": "#4ba34b", "GW Dynamic, Euler depth 4": "#1c6b2a"}
    spare = iter(["#dd1c77", "#7f7f7f", "#17becf", "#bcbd22"])
    col = {x: pal.get(lab[x]) or next(spare) for x in used}
    used.sort(key=lambda x: (["unsplit", "Radix", "Euler"].index(T.setup[x].split()[0]), lab[x]))
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.4), sharey=True)
    for ax, (X, Y, w), (ttl, *_) in zip(axs, res, cases):
        ax.pcolormesh(X, Y, np.vectorize({x: k for k, x in enumerate(used)}.get)(w), cmap=ListedColormap([col[x] for x in used]),
                      norm=BoundaryNorm(np.arange(-0.5, len(used)), len(used)), shading="auto", rasterized=True)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(ttl, fontsize=11)
        ax.set_xticks([1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3], ["1 ns", "10 ns", "100 ns", "1 µs", "10 µs", "100 µs", "1 ms"]); ax.set_xlabel(r"$T_{\mathrm{config}}$")
    axs[0].set_ylabel(r"$r = T_{\mathrm{unit}}/T_{\mathrm{config}}$")
    fig.legend([Patch(facecolor=col[x], edgecolor="0.4", lw=0.4) for x in used], [lab[x] for x in used], loc="lower center", ncol=3, fontsize=9, frameon=False, title="Setup with the lowest DCT", title_fontsize=9)
    fig.tight_layout(rect=(0, 0.06 + 0.045 * -(-len(used) // 3), 1, 1)); fig.savefig(os.path.join(HERE, "hw_dct_map.png"), dpi=160)
