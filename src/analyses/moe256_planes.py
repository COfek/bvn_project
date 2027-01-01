"""The digit planes of the n = 256 MoE matrices, and GW Static's repair on them (Chen K18).

Regenerates the 36 matrices of moe256_campaign.py (same seeds) and prints, per trace family and
for B = 16 and B = 8, per digit plane k (weight B^k): the mean range of the row sums, the largest
row or column sum S*, and the term B^k S* of the Radix cycle bound (Proposition prop:radixbound),
then the bound itself over S. This explains which base keeps the cycle short on which family.

Then, for GW Static and GW Dynamic (the timed engines of src/algorithms/sorted_array_matching.py),
it times the slowest plane with and without the Augment repair (the no-repair versions are the
same engines with the _augment_sparse call removed), to show where the B = 8 time goes: on an
irregular plane many extractions have no perfect matching, and the repair searches in vain. Also
the share of the slowest plane's extractions without a perfect matching. Timed on an otherwise
idle machine, one run per plane after a warm-up. Writes moe256_repair.csv (one row per matrix,
base and engine) into BVN_RUN_ROOT/moe256/.
The thesis: MOE256_SAMPLES=9 BVN_RUN_ROOT=run/moe108_2026_12, the 108 matrices of moe256_clean_campaign.py.
The SAND paper: BVN_CAMPAIGN=2026_12 BVN_RUN_ROOT=run/fast_engines_2026_12 (before 2026-12-09 it timed the
old dense GW Static, heavy_static against heavy_static_noaug, on run/rerun_2026_11e).
"""
from __future__ import annotations
from src.utils.paths import REPO
import gc
import inspect
import os
import re
import sys
import time
import numpy as np
import pandas as pd
from numba import jit
sys.path.insert(0, str(REPO))
import src.algorithms.sorted_array_matching as sam
from src.workloads import moe256_campaign as mc
from src.utils.moe_trace import load_all
from src.algorithms.radix_decomposition import extract_digit_planes

RUN = os.environ.get("BVN_RUN_ROOT", "run/fast_engines_2026_12")

SAMPLES = int(os.environ.get("MOE256_SAMPLES", mc.SAMPLES))     # 9 for run/moe108_2026_12 (the thesis)
traces = load_all(mc.mt.TRACES)
mats = []
for i, t in enumerate(traces):
    fam = "MoE mmlu" if "mmlu" in t.dataset else "MoE throughput"
    for s in range(SAMPLES):
        mats.append((fam, mc.matrix_for(i, s, t)))

rows = []
for fam, M in mats:
    S = max(M.sum(0).max(), M.sum(1).max())
    for B in (16, 8):
        bound = 0.0
        for k, (w, P) in enumerate(extract_digit_planes(M, B)):
            r, c = P.sum(1), P.sum(0)
            sst = max(r.max(), c.max())
            bound += w * sst
            rows.append(dict(family=fam, B=B, plane=int(w), row_lo=r.min(), row_hi=r.max(),
                             S_star=sst, term=w * sst, S=S, entry_mean=M.mean(),
                             entry_max=M.max()))
        rows.append(dict(family=fam, B=B, plane=-1, term=bound, S=S))
df = pd.DataFrame(rows)
for fam in ("MoE throughput", "MoE mmlu"):
    d = df[df.family == fam]
    one = d[(d.B == 16) & (d.plane == -1)]            # one row per matrix
    p0 = d[(d.B == 16) & (d.plane == 1)]
    print(f"=== {fam}: {len(one)} matrices, mean S {one.S.mean():.0f}, mean entry "
          f"{p0.entry_mean.mean():.1f}, largest entry {p0.entry_max.max():.0f}")
    for B in (16, 8):
        g = d[(d.B == B) & (d.plane > 0)].groupby("plane")
        e = g[["row_lo", "row_hi", "S_star", "term"]].mean()
        e["n"] = g.size()
        print(f"  B = {B}")
        for w, r in e.iterrows():
            print(f"    plane x{w:<3d} row sums {r.row_lo:7.1f} - {r.row_hi:7.1f}   S* {r.S_star:7.1f}"
                  f"   B^k S* {r.term:8.0f}   (present in {int(r.n)} matrices)")
        b = d[(d.B == B) & (d.plane == -1)]
        print(f"    bound sum_k B^k S* / S = {(b.term / b.S).mean():.3f}")

# GW Static's and GW Dynamic's slowest plane, with and without the Augment repair
def _noaug(fn):
    """The timed engine with its repair call removed (same sweep, step rule and subtraction)."""
    src = inspect.getsource(fn.py_func)
    src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("@"))
    src = re.sub(r"stamp = _augment_sparse\([^)]*\)", "stamp = stamp", src, flags=re.S)
    assert "_augment_sparse" not in src
    ns = dict(vars(sam))
    exec(src, ns)
    return jit(nopython=True, nogil=True)(ns[fn.py_func.__name__])


ENG = {"GW Static": (sam._jit_decompose_sorted_static, _noaug(sam._jit_decompose_sorted_static)),
       "GW Dynamic": (sam._jit_decompose_sorted_dynamic, _noaug(sam._jit_decompose_sorted_dynamic))}
P0 = extract_digit_planes(mats[0][1], 16)[0][1].astype(np.float64)
for f_aug, f_no in ENG.values():                       # JIT warm-up
    f_aug(P0.copy(), 0, 1e-9)
    f_no(P0.copy(), 0, 1e-9)
out = []
for m, (fam, M) in enumerate(mats):
    for B in (16, 8):
        planes = [P.astype(np.float64) for _, P in extract_digit_planes(M, B)]
        for name, (f_aug, f_no) in ENG.items():
            rec = dict(family=fam, matrix=m, B=B, engine=name)
            for tag, f in (("with", f_aug), ("without", f_no)):
                worst, share = 0.0, np.nan
                for P in planes:
                    gc.collect()                       # no collector pass inside the timed call
                    t0 = time.perf_counter()
                    _, ms = f(P.copy(), 0, 1e-9)
                    dt = time.perf_counter() - t0
                    if dt > worst:
                        worst = dt
                        if tag == "with":      # after the repair a matching below n means none is perfect
                            share = np.mean([len(x) < P.shape[0] for x in ms])
                rec[f"slowest_{tag}_repair_ms"] = 1000 * worst
                if tag == "with":
                    rec["share_not_perfect"] = share
            out.append(rec)
o = pd.DataFrame(out)
o.to_csv(os.path.join(str(REPO), RUN, "moe256", "moe256_repair.csv"), index=False)
print("\nSlowest plane [ms] with and without Augment, and the share of its extractions without a "
      "perfect matching (mean over the matrices of the family):")
print(o.groupby(["family", "B", "engine"])[["slowest_with_repair_ms", "slowest_without_repair_ms",
                                            "share_not_perfect"]].mean().round(3).to_string())
