"""The paper's names for what the code calls by its own names, in one place.

The code names come from the command line (src/cli.py) and the result folders; the UI shows the
paper's names and keeps the code name next to it in small type.
"""
from __future__ import annotations

# Matching engines. Hungarian has two code names: `max` for --engine, `maximum` for
# --euler-leaf-engine and inside the code.
ENGINE_PAPER = {
    "max": "Hungarian",
    "maximum": "Hungarian",
    "minimum": "Hungarian (min weight)",
    "heavy": "GW Dynamic",
    "heavy_static": "GW Static",
    "wfa": "WFA",
    "wwfa": "WWFA",
    "heavy_noaug": "GW Dynamic without augmenting paths",
    "heavy_static_noaug": "GW Static without augmenting paths",
}

# The engines a campaign is built from, in the order the UI shows them, with the code name each
# flag takes: (key, --engine for Radix, --engine for unsplit, --euler-leaf-engine).
CAMPAIGN_ENGINES = [
    ("maximum", "max", "maximum_bvn", "maximum"),
    ("heavy", "heavy", "heavy_bvn", "heavy"),
    ("heavy_static", "heavy_static", "heavy_static_bvn", "heavy_static"),
    ("wfa", "wfa", "wfa_bvn", "wfa"),
    ("wwfa", "wwfa", "wwfa_bvn", "wwfa"),
]

# --engine values that are compound modes rather than a single engine.
MODE_PAPER = {
    "all": "Radix with every engine",
    "euler_bvn": "Euler splitting (with unsplit and, if asked, Radix)",
}
for _e in ("wfa", "wwfa", "heavy", "heavy_static", "maximum", "minimum", "heavy_noaug",
           "heavy_static_noaug"):
    MODE_PAPER[f"{_e}_bvn"] = f"Unsplit · {ENGINE_PAPER[_e]}"

SPLIT_PAPER = {
    "heuristic_ruined": "sparse Euler splitting (four tiers, used in every experiment)",
    "heuristic_ruined_last": "sparse Euler splitting, tier variant b_last",
    "heuristic": "same-direction Euler splitting (no tiers)",
    "heuristic_scan": "same-direction Euler splitting with Scan",
    "euler": "alternating Euler splitting (colour = traversal direction)",
    "euler_grouped": "alternating Euler splitting, parallel edges grouped",
    "greedy": "greedy split",
}

STEP_PAPER = {"min": "smallest entry (classic BvN)", "median": "median entry", "max": "largest entry",
              "all": "all three (Radix only)"}

# Every option of src/cli.py, by its dest, in the paper's words. tests/test_ui_names.py fails when
# a new option has no entry here.
FLAG_PAPER_NAMES = {
    "n": "n, the number of ports",
    "k": "k, the number of permutations summed per matrix",
    "engine": "matching engine and splitting",
    "samples": "number of matrices",
    "output": "folder for the results",
    "no_plot": "skip the per-run figures",
    "max_weight": "largest weight of a permutation (64 in the paper)",
    "unit_weight": "scale applied to the matrix",
    "float_weights": "real-valued weights instead of integers",
    "radix_bases": "Radix bases B",
    "euler_depths": "Euler depths d (2^d leaves)",
    "euler_colors": "Euler leaves, as a number of colours",
    "euler_split_method": "Euler split method",
    "euler_leaf_engine": "engine on the Euler leaves (also unsplit and Radix with euler_bvn)",
    "free_between_runs": "free earlier results before each timed call",
    "random_seed": "seed: matrix i is generated from seed + i",
    "max_workers": "worker processes (no effect on the timings)",
    "plot_from_csv": "draw the per-run figures of an existing results CSV",
    "step_strategy": "step size of each peel",
}

VALUE_PAPER = {**ENGINE_PAPER, **MODE_PAPER, **SPLIT_PAPER}


def engine_name(code: str) -> str:
    return ENGINE_PAPER.get(code, code)


def setup_title(kind: str, engine: str, *, base: int | None = None, depth: int | None = None) -> str:
    """The UI's name for a setup: splitting first, then the engine."""
    if kind == "radix":
        split = f"Radix {base}" if base else "Radix"
    elif kind == "baseline":
        split = "Unsplit"
    elif kind == "euler":
        split = f"Euler depth {depth}" if depth is not None else "Euler splitting"
    else:
        split = kind
    return f"{split} · {engine_name(engine)}"


# What main.py runs for each --engine (src/runner.py): the unsplit baseline's engine, the Radix engines.
_UNSPLIT_FOR = {"all": "maximum", "maximum": "maximum", "shuffled": "maximum"}
_RADIX_FOR = {"all": ["wfa", "maximum", "heavy", "heavy_static"]}


def config_setups(cfg: dict) -> list[str]:
    """The setups one main.py run made, from its config.json, named as in the UI (for runs
    started without the campaign launcher, whose folders do not say)."""
    engine = cfg.get("engine", "")
    leaf = cfg.get("euler_leaf_engine", "heavy_static")
    out: list[str] = []
    if engine == "euler_bvn":
        unsplit, radix = leaf, [leaf]
    elif engine.endswith("_bvn"):
        unsplit = radix_one = engine[:-4]
        radix = [radix_one]
    else:
        unsplit = _UNSPLIT_FOR.get(engine)
        radix = _RADIX_FOR.get(engine, [engine] if engine else [])
    if unsplit:
        out.append(setup_title("baseline", unsplit))
    for e in radix:
        for b in cfg.get("radix_bases") or []:
            out.append(setup_title("radix", e, base=b))
    if engine == "euler_bvn":
        for d in cfg.get("euler_depths") or [1]:
            out.append(setup_title("euler", leaf, depth=d))
    return out
