"""Repository-relative paths for every script of the project. No script may hard-code a machine path.

REPO   the root of this repository (two folders above this file), wherever it is cloned.
PAPER  the paper's working folder, where generated tables and figures are written. By default
       a folder named `paper` next to this repository (the layout on the author's machine);
       set the environment variable BVN_PAPER_DIR to use another folder, for example a clone
       of the paper repository: `set BVN_PAPER_DIR=..\\Ofek-Cohen-BvN-Thesis`.
TABLES PAPER/tables, the generated LaTeX tables that the papers include.
PLOTS  PAPER/plots_pdf, the figures the paper includes; PAPER/plots_pdf_sand when the environment
       variable BVN_VENUE is 'sand' (the SAND 2027 version, see src/plotting/venue.py).
"""
import os
import sys
from pathlib import Path

from src.plotting.venue import PLOTS_DIR

REPO = Path(__file__).resolve().parents[2]
PAPER = Path(os.environ.get("BVN_PAPER_DIR", REPO.parent / "paper")).resolve()
PLOTS = PAPER / PLOTS_DIR
TABLES = PAPER / "tables"     # generated LaTeX tables (Ofek 2026-12-01: the paper root holds only the papers)
TABLES.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)

# Scripts import the framework as `src....`; make that work from any working directory.
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
