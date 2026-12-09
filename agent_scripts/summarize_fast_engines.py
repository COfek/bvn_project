"""The fast-engine run (run/fast_engines_2026_12, one sweep) against the November campaigns (mean of three
sweeps), for GW Dynamic, GW Static and WWFA: mean T_parallel, N and C over the paper's 995 matrices (5..999),
unsplit, Radix B = 16, 8, 4, 2 and Euler depths 1-4. Hungarian's November values are listed for reference.

Usage: python agent_scripts/summarize_fast_engines.py
Output: run/fast_engines_2026_12/comparison.csv and comparison.txt
"""
import importlib
import os

import pandas as pd

from _paths import REPO  # repository-relative paths

OUT = REPO / "run" / "fast_engines_2026_12"
ENGINES = [("Hungarian", "max", "maximum"), ("GW Dynamic", "heavy", "heavy"),
           ("GW Static", "heavy_static", "heavy_static"), ("WWFA", "wwfa", "wwfa")]


def frames(campaign):
    os.environ["BVN_CAMPAIGN"] = campaign
    import src.utils.campaign_data as cd
    cd = importlib.reload(cd)
    out = {}
    for name, rad, eul in ENGINES:
        out[name] = (cd.radix_frame(rad), cd.euler_frame(eul), rad)
    return out


def rows(fr, version):
    res = []
    for name, (dr, de, rad) in fr.items():
        rad = "maximum" if rad == "max" else rad   # the Radix columns of --engine max are named maximum_*
        res.append(dict(engine=name, setup="unsplit", version=version, T_ms=1000 * dr.bvn_runtime.mean(),
                        N=dr.bvn_perms.mean(), C=dr.bvn_cycle.mean()))
        for B in (16, 8, 4, 2):
            res.append(dict(engine=name, setup=f"Radix B={B}", version=version,
                            T_ms=1000 * dr[f"{rad}_{B}_time"].mean(), N=dr[f"{rad}_{B}_perms"].mean(),
                            C=dr[f"{rad}_{B}_cycle"].mean()))
        for d in (1, 2, 3, 4):
            p = f"euler_heuristic_ruined_depth{d}_"
            # T_parallel under Euler is the split plus the slowest component matrix (as make_paper_tables.py)
            res.append(dict(engine=name, setup=f"Euler d={d}", version=version,
                            T_ms=1000 * (de[p + "time"] + de[p + "split"]).mean(),
                            N=de[p + "perms"].mean(), C=de[p + "cycle"].mean()))
    return res


def main():
    df = pd.DataFrame(rows(frames("2026_11"), "november") + rows(frames("2026_12"), "fast"))
    df.to_csv(OUT / "comparison.csv", index=False)
    w = df.pivot_table(index=["engine", "setup"], columns="version", values=["T_ms", "N", "C"], sort=False)
    lines = ["Mean over matrices 5..999 (995). November: mean of three sweeps, old engines. Fast: one sweep,",
             "fast engines (Hungarian unchanged, so only its November values). T = T_parallel in ms.", "",
             f"{'engine':11s} {'setup':11s} {'T nov':>8s} {'T fast':>8s} {'x':>5s}   {'N nov':>7s} {'N fast':>7s}"
             f"   {'C nov':>8s} {'C fast':>8s}"]
    for (e, s), r in w.iterrows():
        tf = r[("T_ms", "fast")] if ("T_ms", "fast") in r and pd.notna(r[("T_ms", "fast")]) else float("nan")
        lines.append(f"{e:11s} {s:11s} {r[('T_ms', 'november')]:8.1f} {tf:8.1f} "
                     f"{r[('T_ms', 'november')] / tf:5.1f}   {r[('N', 'november')]:7.1f} {r[('N', 'fast')]:7.1f}"
                     f"   {r[('C', 'november')]:8.1f} {r[('C', 'fast')]:8.1f}")
    txt = "\n".join(lines)
    (OUT / "comparison.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
