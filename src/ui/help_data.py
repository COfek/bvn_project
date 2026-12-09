"""The Help table: every option of main.py, read from the parser itself so it cannot drift."""
from __future__ import annotations

import argparse

from src.cli import build_parser
from src.ui.names import FLAG_PAPER_NAMES, VALUE_PAPER


def _values(action: argparse.Action) -> str:
    if action.choices:
        return ", ".join(f"{c} ({VALUE_PAPER[c]})" if c in VALUE_PAPER else str(c)
                         for c in action.choices)
    if action.nargs == 0:
        return "on / off"
    kind = getattr(action.type, "__name__", "text")
    return f"{kind} list" if action.nargs in ("*", "+") else kind


def flag_rows() -> list[dict]:
    rows = []
    for a in build_parser()._actions:
        if a.dest == "help":
            continue
        longs = [o for o in a.option_strings if o.startswith("--")]
        shorts = [o for o in a.option_strings if not o.startswith("--")]
        rows.append({
            "flag": longs[0] if longs else a.option_strings[0],
            "short": shorts[0] if shorts else "",
            "paper": FLAG_PAPER_NAMES.get(a.dest, ""),
            "default": "" if a.default in (None, argparse.SUPPRESS) else
                       " ".join(map(str, a.default)) if isinstance(a.default, list) else str(a.default),
            "values": _values(a),
            "help": (a.help or "").replace("%%", "%"),
        })
    return rows
