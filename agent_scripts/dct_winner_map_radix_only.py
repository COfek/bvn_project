"""Figure 5's DCT winner map without the Euler setups: unsplit and Radix only (Chen K7).

A sanity check for Chen, not a paper figure (Ofek, 2026-11-26). It runs dct_parameter_space.py
unchanged except that no Euler depth competes, and copies the single-column winner map to
Thesis/for_chen/dct_winner_map_radix_only.{pdf,png}. GW Static unsplit and GW Static B16 have
nearly the same grey in winner_colors, so B16 is drawn in another colour here.
Run with BVN_CAMPAIGN=2026_11 BVN_RUN_ROOT=run/rerun_2026_11e, as for Figure 5.
"""
import os, shutil, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "for_chen"
tmp = Path(tempfile.mkdtemp())
(tmp / "plots_pdf").mkdir()
os.environ["BVN_PAPER_DIR"] = str(tmp)   # keep the paper's own figures untouched
sys.path.insert(0, str(HERE))

import winner_colors   # noqa: E402
_orig = winner_colors.color_of
winner_colors.color_of = lambda lab: "#2a9d8f" if lab == "GW Static B16" else _orig(lab)

p = HERE / "dct_parameter_space.py"
src = p.read_text(encoding="utf-8")
assert src.count("EULER_DEPTHS = [1, 2, 3, 4]") == 1
src = src.replace("EULER_DEPTHS = [1, 2, 3, 4]", "EULER_DEPTHS = []")
# A legend to the right of the map, naming each colour with its share, in place of the labels
# inside the regions, which overlapped (Ofek 2026-11-30: "write a legend to the side").
LEG = '''    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    _sh = {w: (winr == w).mean() * 100 for w in winners_r}
    _h = [Patch(facecolor=color_of(labels[w]), edgecolor="0.4", lw=0.4,
                label=f"{paper_name(labels[w])}: {_sh[w]:.1f}\\\\%")
          for w in sorted(winners_r, key=lambda w: -_sh[w])]
    _h.append(Line2D([], [], color="k", ls="--", lw=1.0, label=r"$T_{\\mathrm{unit}} = 10\\,T_{\\mathrm{config}}$"))
    axW.legend(handles=_h, loc="center left", bbox_to_anchor=(1.03, 0.5), frameon=False,
               title="Setup with the shortest DCT", title_fontsize=8, fontsize=8, handlelength=1.4)
'''
for old, new in [
        ("H_IN = TOP_IN + MAP_H + BOT_IN\n", "H_IN = TOP_IN + MAP_H + BOT_IN\n    W_IN += 1.75; R_IN += 1.75\n"),
        ("fontsize=7, min_share=0.015", "fontsize=7, min_share=2.0"),
        ("    # no legend: every region carries its setup's name, and the caption says what the dashed line is\n",
         LEG)]:
    assert src.count(old) == 1, old
    src = src.replace(old, new)
# BVN_LINEAR=1: the same map on linear axes (Ofek 2026-11-30), saved as ..._linear
LINEAR = os.environ.get("BVN_LINEAR") == "1"
if LINEAR:
    old = '    axW.set_xscale("log"); axW.set_yscale("log")\n'
    assert src.count(old) == 1
    src = src.replace(old, "")
try:
    exec(compile(src, str(p), "exec"), {"__file__": str(p), "__name__": "__main__"})
except Exception as e:   # the later figures of that script assume Euler; the map is saved first
    print("stopped after the winner map:", type(e).__name__, e)
OUT.mkdir(exist_ok=True)
for ext in ("pdf", "png"):
    shutil.copyfile(tmp / "plots_pdf" / f"dct_winner_map.{ext}",
                    OUT / f"dct_winner_map_radix_only{'_linear' if LINEAR else ''}.{ext}")
print("saved", OUT / f"dct_winner_map_radix_only{'_linear' if LINEAR else ''}.pdf")
