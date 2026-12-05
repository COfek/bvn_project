"""Moved to src/utils/paths.py on 2026-12-06 (the paper's scripts now live in the project structure).
Kept so that the scripts in agent_scripts/ keep working; new code imports src.utils.paths."""
import sys
from pathlib import Path
_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from src.utils.paths import *  # noqa: E402,F401,F403
from src.utils.paths import PAPER, PLOTS, REPO, TABLES  # noqa: E402,F401
