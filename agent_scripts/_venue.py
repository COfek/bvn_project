"""Which venue the paper's figures are drawn for, chosen by the environment variable BVN_VENUE.

main  (default)  the main paper, acmart sigconf: one column is 3.33 in, text in Linux Libertine.
                 Figures go to PAPER/plots_pdf.
sand             the SAND 2027 version, LIPIcs: one column, text width 5.51 in (398.34 pt),
                 text in Latin Modern. Figures go to PAPER/plots_pdf_sand, so the main paper's
                 figures are never overwritten.

PANEL_W  width of one panel: a whole column in acmart; half the text width in LIPIcs, where the
         panels of a figure stand side by side (0.49 \\textwidth, as sand2027_regular.tex sets them).
FULL_W   width of a figure that is not split into panels: the column in acmart; the whole text
         width in LIPIcs (Ofek, 2026-11-29: single figures full width).
FONT_PREAMBLE  the LaTeX preamble that sets figure text in the venue's own font.
SIDE_BY_SIDE   True when the panels of a figure stand side by side, so they must share a height.

Run a figure script for SAND with, in PowerShell: $env:BVN_VENUE = 'sand'; python <script>.
"""
import os

VENUE = os.environ.get("BVN_VENUE", "main").strip().lower()
if VENUE not in ("main", "sand"):
    raise ValueError(f"BVN_VENUE must be 'main' or 'sand', not {VENUE!r}")
SAND = VENUE == "sand"

LIPICS_TEXT_W = 398.33858 / 72.27          # \textwidth of lipics-v2021, in inches
PANEL_W = 0.49 * LIPICS_TEXT_W if SAND else 3.33
FULL_W = LIPICS_TEXT_W if SAND else 3.33
SIDE_BY_SIDE = SAND
PLOTS_DIR = "plots_pdf_sand" if SAND else "plots_pdf"

# Panels in LIPIcs are 2.70 in wide, not 3.33: text one point smaller, the engine legend in two
# rows (four entries do not fit one row), and the N axes without their in-between ticks.
PANEL_FS = 8 if SAND else 9
LEG_NCOL = 2 if SAND else 4
LEG_H = 0.42 if SAND else 0.30             # inches above panel (a) for the legend


def thin_ticks(ticks):
    """SAND: drop 700 and 1500 from an N-axis tick list, where they run into their neighbours."""
    return [t for t in ticks if not (SAND and t in (700, 1500))]


FONT_PREAMBLE = (r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}" if SAND else
                 r"\usepackage[T1]{fontenc}\usepackage{libertine}\usepackage[libertine]{newtxmath}")
