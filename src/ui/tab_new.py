"""New campaign tab: start from a preset or from empty, see every command, start it in the background."""
from __future__ import annotations

import re
from pathlib import Path

from nicegui import ui

from src.campaign import launcher, queue, status
from src.campaign.spec import CampaignSpec, build_spec, load_preset, preset_names, step_title
from src.ui.run_numbers import WARMUP
from src.ui.names import CAMPAIGN_ENGINES, SPLIT_PAPER, engine_name

REPO = Path(__file__).resolve().parents[2]
DEFAULTS = dict(name="my_campaign", engines=["heavy"], radix_bases=[16], baseline=True, euler_depths=[],
                split_method="heuristic_ruined", n=256, k=256, max_weight=64, samples=100, seed=42, sweeps=1,
                euler_block=0, workloads=False, idle_check=False, window_from="", window_until="")


def _form_from_spec(spec: CampaignSpec) -> dict:
    f = dict(DEFAULTS, name=spec.name, idle_check=spec.idle_check)
    if spec.window:
        f["window_from"], f["window_until"] = spec.window
    kinds = {s.meta.get("kind") for s in spec.steps}
    f["engines"] = list(dict.fromkeys(s.meta["engine"] for s in spec.steps if "engine" in s.meta))
    f["baseline"] = "baseline" in kinds
    f["workloads"] = "workload" in kinds
    radix = next((s for s in spec.steps if s.meta.get("kind") == "radix"), None)
    f["radix_bases"] = radix.meta["bases"] if radix else []
    eul = next((s for s in spec.steps if s.meta.get("kind") == "euler"), None)
    f["euler_depths"] = eul.meta["depths"] if eul else []
    f["euler_block"] = _block_size(spec) if eul and eul.meta.get("block") is not None else 0
    first = spec.steps[0].argv if spec.steps and spec.steps[0].argv[0] == "main.py" else None
    if first:
        val = lambda flag: first[first.index(flag) + 1]
        f.update(n=int(val("-n")), k=int(val("-k")), max_weight=int(float(val("--max-weight"))),
                 samples=int(val("-s")), seed=int(val("--random-seed")))
        if eul:
            f["split_method"] = eul.argv[eul.argv.index("--euler-split-method") + 1]
    f["sweeps"] = len({re.match(r"sweep(\d+)", s.label).group(1) for s in spec.steps
                       if re.match(r"sweep(\d+)", s.label)}) or 1
    if eul and eul.meta.get("block") is not None:          # blocks: the last one ends at the matrix count
        f["samples"] = max(s.meta["block"] + int(s.argv[s.argv.index("-s") + 1])
                           for s in spec.steps if s.meta.get("kind") == "euler")
        f["seed"] = int(eul.argv[eul.argv.index("--random-seed") + 1]) - eul.meta["block"]
    return f


def _block_size(spec: CampaignSpec) -> int:
    blocks = sorted({s.meta["block"] for s in spec.steps if s.meta.get("kind") == "euler"})
    return blocks[1] - blocks[0] if len(blocks) > 1 else 0


def build() -> None:
    form = dict(DEFAULTS, name=status.free_name(REPO / "run", DEFAULTS["name"]))
    state = {"preset": None}

    def spec_now() -> CampaignSpec:
        if state["preset"] is not None:
            return state["preset"]
        window = (form["window_from"], form["window_until"]) if form["window_from"] and form["window_until"] else None
        return build_spec(form["name"], f"run/{form['name']}", engines=form["engines"],
                          radix_bases=sorted(form["radix_bases"]), baseline=form["baseline"],
                          euler_depths=sorted(form["euler_depths"]), split_method=form["split_method"],
                          n=int(form["n"]), k=int(form["k"]), max_weight=int(form["max_weight"]),
                          samples=int(form["samples"]), seed=int(form["seed"]),
                          sweeps=tuple(range(1, int(form["sweeps"]) + 1)),
                          euler_block=int(form["euler_block"]) or None, idle_check=form["idle_check"],
                          window=window, workloads=form["workloads"])

    with ui.row().classes("w-full no-wrap gap-4 items-start"):
        with ui.card().classes("w-7/12 bvn-card"):
            with ui.row().classes("w-full items-end gap-4"):
                preset = ui.select({"": "Empty", **{p: p for p in preset_names()}}, value="",
                                   label="Start from").classes("w-72")
                name = ui.input("Campaign name (its folder under run/)").bind_value(form, "name").classes("w-64")
            preset_note = ui.label().classes("text-xs text-amber-4")
            ui.label("Matching engines").classes("text-xs text-grey-5 mt-3")
            engines = ui.select({k: f"{engine_name(k)}  ({radix})" for k, radix, *_ in CAMPAIGN_ENGINES},
                                multiple=True).bind_value(form, "engines").props("use-chips").classes("w-full")
            ui.label("Splitting").classes("text-xs text-grey-5 mt-3")
            with ui.row().classes("items-center gap-4"):
                ui.checkbox("Unsplit").bind_value(form, "baseline")
                ui.select({b: f"Radix {b}" for b in (2, 4, 8, 16, 32)}, multiple=True, label="Radix bases") \
                    .bind_value(form, "radix_bases").props("use-chips").classes("w-72")
                ui.select({d: f"Euler depth {d}" for d in range(1, 15)}, multiple=True, label="Euler depths") \
                    .bind_value(form, "euler_depths").props("use-chips").classes("w-72")
            ui.select({k: f"{v}  ({k})" for k, v in SPLIT_PAPER.items()}, label="Euler split method") \
                .bind_value(form, "split_method").classes("w-full")
            with ui.grid(columns=4).classes("w-full gap-3 mt-2"):
                ui.number("n (ports)", min=2, format="%d").bind_value(form, "n")
                ui.number("k (permutations per matrix)", min=1, format="%d").bind_value(form, "k")
                ui.number("max weight", min=1, format="%d").bind_value(form, "max_weight")
                ui.number("matrices", min=1, format="%d").bind_value(form, "samples")
                ui.number("seed", format="%d").bind_value(form, "seed")
                ui.number("sweeps", min=1, max=9, format="%d").bind_value(form, "sweeps")
                ui.number("Euler block (0 = one call)", min=0, format="%d").bind_value(form, "euler_block")
                ui.checkbox("workloads (TM, MoE, Radix scale)").bind_value(form, "workloads")
            ui.label("Timing").classes("text-xs text-grey-5 mt-3")
            with ui.row().classes("items-center gap-4"):
                ui.checkbox("Idle check: start a step only when other programs use < 3% CPU; "
                            "rerun a disturbed step").bind_value(form, "idle_check")
                ui.input("window from (HH:MM)").bind_value(form, "window_from").classes("w-36")
                ui.input("until").bind_value(form, "window_until").classes("w-28")

        with ui.card().classes("w-5/12 bvn-card"):
            ui.label("What will run").classes("text-lg font-semibold")
            ui.label("The exact commands, so the campaign can be repeated without the UI. A stopped or "
                     "paused campaign continues with Resume in Runs, skipping the steps already done."
                     ).classes("text-xs text-grey-5")
            summary = ui.label().classes("text-sm mt-2")
            short = ui.label().classes("text-sm text-orange-4")
            cmds = ui.html("", sanitize=False).classes("bvn-cmd w-full")
            with ui.row().classes("mt-3 gap-2"):
                ui.button("Start in background", on_click=lambda: start()).props("color=indigo-5 no-caps")
                ui.button("Add to queue", on_click=lambda: start(queue_it=True)).props("outline no-caps") \
                    .tooltip("Runs after the campaigns already in the queue (Runs → Queue)")

    def refresh_preview():
        try:
            spec = spec_now()
        except Exception as e:                      # an incomplete form
            summary.text, cmds.content = f"Not ready: {e}", ""
            return
        titles = list(dict.fromkeys(step_title(s) for s in spec.steps))
        argv = spec.steps[0].argv if spec.steps else []
        samples = int(argv[argv.index("-s") + 1]) if "-s" in argv else None
        short.text = (f"With {samples} matrices the paper's figures will be empty: their scripts leave the "
                      f"first {WARMUP} out as warm-up. The Numbers table still averages all of them."
                      if samples is not None and samples <= WARMUP else "")
        summary.text = f"{len(spec.steps)} steps into run/{Path(spec.root).name}/: " + ", ".join(titles[:8]) + \
            (f" (+{len(titles) - 8} more)" if len(titles) > 8 else "")
        lines = [" ".join(["python", *s.argv]) for s in spec.steps[:40]]
        more = f"<br>… and {len(spec.steps) - 40} more steps" if len(spec.steps) > 40 else ""
        cmds.content = "<br>".join(l.replace("<", "&lt;") for l in lines) + more

    def on_preset(e):
        if not e.value:
            state["preset"] = None
            preset_note.text = ""
        else:
            spec = load_preset(e.value)
            form.update(_form_from_spec(spec))
            state["preset"] = spec
            preset_note.text = (f"{spec.description} Runs the preset exactly as saved; change any field to "
                                f"build your own campaign from it.")
        refresh_preview()

    def on_edit():
        if state["preset"] is not None and _form_from_spec(state["preset"]) != form:
            state["preset"] = None
            preset.value = ""
        refresh_preview()

    preset.on_value_change(on_preset)
    ui.timer(1.0, on_edit)

    async def start(queue_it: bool = False):
        if state["preset"] is None and not re.fullmatch(r"[A-Za-z0-9_.-]+", str(form["name"])):
            ui.notify("Use letters, digits, '_', '-' and '.' only in the campaign name: it becomes a folder.",
                      type="warning")
            return
        spec = spec_now()
        root = REPO / spec.root
        if not spec.steps:
            ui.notify("Nothing to run: choose engines and a splitting.", type="warning")
            return
        st = status.read_status(root)
        if st and status.is_alive(st):
            ui.notify("This campaign is already running.", type="warning")
            return
        if queue_it and any(i["root"] == spec.root and i["state"] in ("pending", "running") for i in queue.items()):
            ui.notify("This campaign is already in the queue.", type="warning")
            return
        if status.folder_in_use(root):
            ui.notify(f"{spec.root} already holds an earlier campaign with this name. Choose another name "
                      "(or delete that folder first). To continue a stopped or paused campaign, use Resume in Runs.",
                      type="warning", multi_line=True, timeout=10000)
            return
        spec_path = root / "campaign_spec.json"
        spec.to_json(spec_path)
        if queue_it:
            queue.add(spec_path)
            ui.notify(f"Added to the queue. Start the queue in Runs → Queue.", type="positive")
            return
        pid = launcher.start_detached(spec_path)
        ui.notify(f"Started in the background (process {pid}). Follow it in Runs; closing the UI does not stop it.",
                  type="positive")

    refresh_preview()
