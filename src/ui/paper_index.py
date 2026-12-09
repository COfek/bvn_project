"""Which generated file is which figure or table of the paper, read from the paper's own .tex files.

Paper figures tab (2026-12-10): the scripts write more files than the paper includes, and their file
names do not say which figure they are (scaled_tradeoff_* is Figure 3, a historical name). The paper
is read in order: every figure or table environment adds one to its counter, as LaTeX numbers them,
and the files it includes (\\includegraphics, \\input{tables/...}) belong to that number. Without the
paper folder the tab falls back to listing every file.
"""
from __future__ import annotations

import re
from pathlib import Path

from src.utils.paths import PAPER, REPO

DOCS = {"main": [("Main paper", "main_paper.tex")],
        "sand": [("SAND regular", "sand2027_regular.tex"), ("SAND short", "sand2027_short.tex")]}
_ENV = re.compile(r"\\begin\{(figure|table)\*?\}|\\end\{(figure|table)\*?\}"
                  r"|\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}|\\input\{(tables/[^}]+)\}")


def _strip_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in tex.splitlines())


def paper_dir() -> Path | None:
    """PAPER, or, in a git worktree (.claude/worktrees/<name>), the paper/ folder next to the main checkout."""
    for d in [PAPER, *(q.parent / "paper" for q in REPO.parents)]:
        if (d / "main_paper.tex").is_file():
            return d
    return None


def items(venue: str, paper: Path | None = None) -> list[dict]:
    """[{doc, kind: 'Figure'|'Table', num, stems: [file stems]}] in the paper's order, or [] if no paper."""
    paper = paper or paper_dir()
    if paper is None:
        return []
    out = []
    for doc, name in DOCS.get(venue, []):
        p = paper / name
        if not p.is_file():
            continue
        counts, cur = {"figure": 0, "table": 0}, None
        for m in _ENV.finditer(_strip_comments(p.read_text(encoding="utf-8", errors="replace"))):
            if m.group(1):
                counts[m.group(1)] += 1
                cur = {"doc": doc, "kind": m.group(1).capitalize(), "num": counts[m.group(1)], "stems": []}
                out.append(cur)
            elif m.group(2):
                cur = None
            elif cur is not None:
                stem = Path(m.group(3) or m.group(4)).stem
                if stem not in cur["stems"]:
                    cur["stems"].append(stem)
    return [x for x in out if x["stems"]]
