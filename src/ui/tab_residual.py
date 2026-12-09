"""Residual viewer tab: decompose one matrix again, outside any timing, and play its residual back."""
from __future__ import annotations

import subprocess
import sys
import uuid
from pathlib import Path

from nicegui import run, ui

from src.ui.names import CAMPAIGN_ENGINES, SPLIT_PAPER, engine_name

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "figures_ui" / "residual"


def build(state) -> None:
    f = dict(n=256, k=256, max_weight=64, seed=42, index=5, kind="radix", engine="heavy", base=16, depth=2,
             split="heuristic_ruined")
    with ui.card().classes("w-full bvn-card"):
        ui.label("Pick a matrix and a setup. The matrix is regenerated exactly as the campaigns make it "
                 "(matrix i = seed + i), decomposed once outside any timing, and played back permutation by "
                 "permutation. Checked on 2026-12-09: for GW Dynamic, GW Static and WWFA the number of "
                 "permutations equals the one run/fast_engines_2026_12 recorded, for every setup.") \
            .classes("text-xs text-grey-5")
        with ui.row().classes("w-full items-end gap-3"):
            ui.number("n", format="%d").bind_value(f, "n").classes("w-20")
            ui.number("k", format="%d").bind_value(f, "k").classes("w-20")
            ui.number("max weight", format="%d").bind_value(f, "max_weight").classes("w-24")
            ui.number("seed", format="%d").bind_value(f, "seed").classes("w-20")
            ui.number("matrix", min=0, format="%d").bind_value(f, "index").classes("w-24")
            ui.select({"baseline": "Unsplit", "radix": "Radix", "euler": "Euler splitting"}, label="splitting") \
                .bind_value(f, "kind").classes("w-40")
            ui.select({b: str(b) for b in (2, 4, 8, 16, 32)}, label="base B").bind_value(f, "base") \
                .bind_visibility_from(f, "kind", value="radix").classes("w-24")
            ui.select({d: str(d) for d in range(1, 9)}, label="depth d").bind_value(f, "depth") \
                .bind_visibility_from(f, "kind", value="euler").classes("w-24")
            ui.select({k: engine_name(k) for k, *_ in CAMPAIGN_ENGINES}, label="engine") \
                .bind_value(f, "engine").classes("w-40")
            ui.select({k: v.split(" (")[0] for k, v in SPLIT_PAPER.items()}, label="split method") \
                .bind_value(f, "split").bind_visibility_from(f, "kind", value="euler").classes("w-56")
            go = ui.button("Decompose", on_click=lambda: decompose()).props("color=indigo-5 no-caps")
        msg = ui.label().classes("text-sm")
        viewer = ui.html('<div class="text-grey-6">The heat map appears here.</div>', sanitize=False) \
            .classes("w-full mt-2")

    async def decompose():
        if state.get("timed_alive"):
            with ui.dialog() as d, ui.card():
                ui.label("A timed campaign is running. Decomposing takes a CPU core from it for a few seconds "
                         "and may disturb its timings.")
                with ui.row():
                    ui.button("Decompose anyway", on_click=lambda: d.submit(True)).props("color=negative no-caps")
                    ui.button("Cancel", on_click=lambda: d.submit(False)).props("flat no-caps")
            if not await d:
                return
        key = uuid.uuid4().hex[:10]
        out = DATA / key
        args = [str(int(f["n"])), str(int(f["k"])), str(f["max_weight"]), str(int(f["seed"])), str(int(f["index"])),
                f["kind"], f["engine"], str(f["base"]) if f["kind"] == "radix" else "-",
                str(f["depth"]) if f["kind"] == "euler" else "-", f["split"], str(out)]
        go.disable()
        msg.text = "Decomposing in a separate process…"
        # a fresh process per decomposition: a crash in compiled code can never take the UI down
        r = await run.io_bound(subprocess.run, [sys.executable, "-m", "src.residual", *args], cwd=REPO,
                               capture_output=True, text=True)
        go.enable()
        if r.returncode != 0:
            msg.text = f"Failed: {(r.stderr or r.stdout)[-400:]}"
            return
        msg.text = (f"Matrix {int(f['index'])} (seed {int(f['seed']) + int(f['index'])}): N = {r.stdout.strip()} "
                    f"permutations. Dark = 0; white dots = the permutation just removed.")
        vid = f"heat_{key}"
        viewer.content = f'<div id="{vid}"></div>'
        ui.run_javascript(f"setTimeout(() => bvnHeat.mount('{vid}', '/residual_data/{key}'), 50)")
