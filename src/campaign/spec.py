"""What a campaign runs: an ordered list of steps, each one command.

The model is the one experiments/run_fast_engines_2026_12.ps1 uses: a step has a label, a command
(`main.py ...` or `-m module ...`, run with the repository's interpreter), a log file and, for a
measurement, the folder its results go to. A finished step is never run again, so a campaign can be
stopped and resumed. build_spec() lays out the folders and the commands exactly as the .ps1
launchers did (run/<campaign>/sweep<s>/{radix,baseline,euler}/<engine>).

    python -m src.campaign.spec --write-presets     # rewrite experiments/presets/*.json
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.ui.names import CAMPAIGN_ENGINES, setup_title

PRESET_DIR = Path(__file__).resolve().parents[2] / "experiments" / "presets"
_FLAGS = {key: (radix, unsplit, leaf) for key, radix, unsplit, leaf in CAMPAIGN_ENGINES}


@dataclass
class Step:
    label: str
    argv: list[str]
    log: str
    out: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    timed: bool = True
    meta: dict = field(default_factory=dict)     # kind, engine, bases, depths: for the UI's titles


@dataclass
class CampaignSpec:
    name: str
    root: str
    steps: list[Step]
    idle_check: bool = False
    window: tuple[str, str] | None = None
    retries: int = 1
    description: str = ""

    def to_json(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")

    @classmethod
    def from_json(cls, path) -> "CampaignSpec":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        d["steps"] = [Step(**s) for s in d["steps"]]
        if d.get("window") is not None:
            d["window"] = tuple(d["window"])
        return cls(**d)


def _log(root: str, label: str) -> str:
    return f"{root}/logs/{label.replace(' ', '_')}.log"


def build_spec(name: str, root: str, *, engines: list[str], radix_bases: list[int], baseline: bool,
               euler_depths: list[int], split_method: str = "heuristic_ruined", n: int = 256,
               k: int = 256, max_weight: int = 64, samples: int = 1000, seed: int = 42,
               sweeps=(1,), euler_block: int | None = None, warmup: int = 5,
               idle_check: bool = False, window: tuple[str, str] | None = None,
               workloads: bool = False, description: str = "") -> CampaignSpec:
    common = ["-n", str(n), "-k", str(k), "--max-weight", str(max_weight)]
    steps: list[Step] = []
    for s in sweeps:
        pre = f"sweep{s} " if len(sweeps) > 1 else ""
        base_dir = f"{root}/sweep{s}"
        if radix_bases:
            for e in engines:
                label, out = f"{pre}radix {e}", f"{base_dir}/radix/{e}"
                steps.append(Step(label, ["main.py", *common, "-s", str(samples), "--engine", _FLAGS[e][0],
                                          "--random-seed", str(seed), "--no-plot", "--radix-bases",
                                          *map(str, radix_bases), "-o", out], _log(root, label), out,
                                  meta={"kind": "radix", "engine": e, "bases": list(radix_bases)}))
        if baseline:
            for e in engines:
                label, out = f"{pre}baseline {e}", f"{base_dir}/baseline/{e}"
                steps.append(Step(label, ["main.py", *common, "-s", str(samples), "--engine", _FLAGS[e][1],
                                          "--random-seed", str(seed), "--no-plot", "--radix-bases",
                                          "-o", out], _log(root, label), out,
                                  meta={"kind": "baseline", "engine": e}))
        if euler_depths:
            for e in engines:
                starts = range(0, samples - warmup, euler_block) if euler_block else [None]
                for a in starts:
                    if a is None:
                        label, out, cnt, sd = f"{pre}euler {e}", f"{base_dir}/euler/{e}", samples, seed
                        log = _log(root, label)
                    else:
                        label, out = f"{pre}euler {e} block {a}", f"{base_dir}/euler/{e}/block_{a}"
                        cnt, sd, log = min(euler_block + warmup, samples - a), seed + a, f"{out}.log"
                    steps.append(Step(label, ["main.py", *common, "-s", str(cnt), "--engine", "euler_bvn",
                                              "--euler-leaf-engine", _FLAGS[e][2], "--euler-depths",
                                              *map(str, euler_depths), "--euler-split-method", split_method,
                                              "--random-seed", str(sd), "--no-plot", "-o", out], log, out,
                                      meta={"kind": "euler", "engine": e, "depths": list(euler_depths),
                                            "block": a}))
    if workloads:
        steps += workload_steps(root)
    if euler_depths and euler_block:
        steps.append(Step("euler merge", ["-m", "src.workloads.merge_euler_blocks", root, str(samples),
                                          str(warmup)], _log(root, "euler merge"), timed=False,
                          meta={"kind": "merge"}))
    return CampaignSpec(name, root, steps, idle_check, window, description=description)


def workload_steps(root: str) -> list[Step]:
    return [Step(f"workload {w}", ["-m", f"src.workloads.{mod}"], _log(root, f"workload {w}"),
                 env={"BVN_RUN_ROOT": root}, meta={"kind": "workload", "workload": w})
            for w, mod in (("tm", "tm_workload_experiment"), ("moe", "moe_trace_experiment"),
                           ("radix_scale", "radix_scale_campaign"))]


def step_title(step: Step) -> str:
    """The UI's name for what a step runs: splitting, then the engine."""
    m = step.meta
    kind = m.get("kind")
    if kind == "radix":
        return setup_title("radix", m["engine"], base=", ".join(map(str, m["bases"])))
    if kind == "baseline":
        return setup_title("baseline", m["engine"])
    if kind == "euler":
        d = m["depths"]
        t = setup_title("euler", m["engine"], depth=d[0] if len(d) == 1 else None)
        if len(d) > 1:
            t = t.replace("Euler splitting", f"Euler depths {min(d)}–{max(d)}")
        return t
    if kind == "workload":
        return f"Workload · {m['workload']}"
    if kind == "merge":
        return "Merging the Euler blocks"
    return step.label


def steps_summary(spec: CampaignSpec) -> list[str]:
    """Each distinct setup of a campaign once, in order (blocks and sweeps folded)."""
    seen: list[str] = []
    for s in spec.steps:
        t = step_title(s)
        if t not in seen:
            seen.append(t)
    return seen


def preset_names() -> list[str]:
    return sorted(p.stem for p in PRESET_DIR.glob("*.json"))


def load_preset(name: str) -> CampaignSpec:
    return CampaignSpec.from_json(PRESET_DIR / f"{name}.json")


def paper_presets() -> dict[str, CampaignSpec]:
    """The presets, written from the launchers in experiments/ (whose .ps1 files stay the record)."""
    fast = build_spec(
        "fast_engines_2026_12", "run/fast_engines_2026_12", engines=["heavy", "heavy_static", "wwfa"],
        radix_bases=[2, 4, 8, 16], baseline=True, euler_depths=[1, 2, 3, 4], samples=1000,
        euler_block=200, workloads=True,
        description="The campaigns with the fast engines of 2026-12-08, one sweep "
                    "(experiments/run_fast_engines_2026_12.ps1). The computer must be free for the whole run.")
    # the .ps1 runs Radix, unsplit, the workloads, then Euler: keep that order
    order = [s for s in fast.steps if s.meta["kind"] in ("radix", "baseline")] + \
            [s for s in fast.steps if s.meta["kind"] == "workload"] + \
            [s for s in fast.steps if s.meta["kind"] in ("euler", "merge")]
    fast.steps = order
    e1000 = build_spec(
        "euler_1000_2026_11", "run/euler_1000_2026_11",
        engines=["maximum", "heavy", "heavy_static", "wwfa"], radix_bases=[], baseline=False,
        euler_depths=[1, 2, 3, 4], samples=1000, sweeps=(1, 2, 3), euler_block=50, idle_check=True,
        window=("03:00", "08:45"),
        description="Euler splitting on all 1000 matrices, three sweeps, blocks of 50 run only while the "
                    "computer is free (experiments/run_euler_1000.ps1).")
    smoke = build_spec(
        "smoke", "run/_smoke_ui", engines=["heavy", "wwfa"], radix_bases=[4], baseline=True,
        euler_depths=[1, 2], n=16, k=8, max_weight=7, samples=7,
        description="A tiny campaign (n = 16) that finishes in seconds, to try the UI.")
    return {s.name: s for s in (fast, e1000, smoke)}


if __name__ == "__main__":
    if "--write-presets" in sys.argv:
        for name, spec in paper_presets().items():
            spec.to_json(PRESET_DIR / f"{name}.json")
            print(f"wrote {PRESET_DIR / name}.json ({len(spec.steps)} steps)")
