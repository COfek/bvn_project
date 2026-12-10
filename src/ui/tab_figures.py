"""Paper figures tab and Gallery tab."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from nicegui import run, ui

from src.reproduce import MODULES
from src.ui import paper_index
from src.ui.gallery import load_gallery

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "figures_ui"
CAMPAIGNS = {
    "2026_12": "2026_12: one sweep of every engine, fast engines of 2026-12-08",
    "2026_11": "2026_11: the November 2026 rerun, three sweeps",
    "variance_2026": "variance_2026: the August 2026 campaign",
}
LABELS = {m: m.rsplit(".", 1)[1] for m in MODULES}


# The workload figures and tables (TM, MoE, the scale sweep) read BVN_RUN_ROOT, not BVN_CAMPAIGN: each
# campaign's workloads live in its own folder (experiments/run_fast_engines_2026_12.ps1 and the
# "Run with" lines of the scripts). Without it they fell back to November's run whatever was chosen.
RUN_ROOT = {"2026_12": "run/fast_engines_2026_12", "2026_11": "run/rerun_2026_11e", "variance_2026": "run"}


def build_figures(state) -> None:
    f = {"campaign": "2026_12", "venue": "main", "module": "all", "other": False}
    later = {"show": lambda: None}             # bind_value fires on_change before show() exists
    with ui.card().classes("w-full bvn-card"):
        ui.label("Redraws the paper's tables and figures with the same scripts as python -m src.reproduce, "
                 "into figures_ui/ in this repository (never into the paper's own folder). They are shown "
                 "in the paper's order and numbering, read from the paper's .tex files.") \
            .classes("text-xs text-grey-5")
        with ui.row().classes("w-full items-end gap-3"):
            ui.select(CAMPAIGNS, label="data from", on_change=lambda: later['show']()).bind_value(f, "campaign").classes("w-96")
            ui.select({"main": "Main paper", "sand": "SAND 2027"}, label="version",
                      on_change=lambda: later['show']()).bind_value(f, "venue").classes("w-40")
            ui.select({"all": "all of them", **LABELS}, label="table or figure").bind_value(f, "module").classes("w-80")
            go = ui.button("Redraw", on_click=lambda: redraw()).props("color=indigo-5 no-caps")
            ui.switch("also the files the paper does not include", on_change=lambda: later['show']()) \
                .bind_value(f, "other").classes("text-xs")
        msg = ui.label().classes("text-sm")
        grid = ui.column().classes("w-full")

    def out_dir() -> Path:
        return OUT / f["campaign"]

    def files() -> dict:
        d = out_dir()
        plots = d / ("plots_pdf_sand" if f["venue"] == "sand" else "plots_pdf")
        by = {}
        for p in [*plots.glob("*.pdf"), *plots.glob("*.png"), *(d / "tables").glob("*.tex")]:
            by.setdefault(p.stem, {})[p.suffix] = p
        return by

    def picture(stem: str, fs: dict, width: str) -> None:
        x = fs.get(stem)
        if not x:
            ui.label(f"{stem}: not drawn yet").classes("text-xs text-grey-6")
            return
        main = x.get(".pdf") or x.get(".png") or x.get(".tex")
        rel = main.relative_to(REPO).as_posix()
        url = f"/{rel}" if main.suffix != ".tex" else None
        if ".tex" in x:
            ui.link(f"{stem}.tex", f"/{x['.tex'].relative_to(REPO).as_posix()}", new_tab=True).classes("text-xs")
            ui.code(x[".tex"].read_text(encoding="utf-8", errors="replace")[:6000], language="latex") \
                .classes("w-full text-xs").style("max-height:260px;overflow:auto")
            return
        img = (f"/{x['.png'].relative_to(REPO).as_posix()}" if ".png" in x else f"/thumb/{rel}?w=900")
        with ui.link(target=url, new_tab=True).classes("block w-full"):
            ui.image(img).classes(width).props("fit=contain").style("background:white;border-radius:4px")
        ui.label(f"{stem}{main.suffix}").classes("text-xs text-grey-5")

    def show():
        grid.clear()
        fs = files()
        index = paper_index.items(f["venue"])
        used = {s for it in index for s in it["stems"]}
        with grid:
            if not fs:
                ui.label("Nothing drawn yet for this campaign and version: press Redraw.").classes("text-grey-6")
            if not index:
                ui.label("The paper's .tex files were not found (folder paper/ next to this repository, or "
                         "BVN_PAPER_DIR), so every file is listed without its number.").classes("text-xs text-grey-6")
            with ui.row().classes("w-full gap-3 items-start"):
                for it in index:
                    wide = len(it["stems"]) > 2
                    with ui.card().classes(f"bvn-card p-2 {'w-full' if wide else 'w-[30rem]'}"):
                        ui.label(f"{it['doc']} · {it['kind']} {it['num']}").classes("text-sm font-semibold")
                        with ui.row().classes("w-full gap-2 no-wrap"):
                            for i, stem in enumerate(it["stems"]):
                                with ui.column().classes("gap-0 items-start").style(f"flex:1;min-width:0"):
                                    if len(it["stems"]) > 1:
                                        ui.label(f"({chr(97 + i)})").classes("text-xs text-grey-5")
                                    picture(stem, fs, "w-full")
                rest = sorted(s for s in fs if s not in used)
                if (f["other"] or not index) and rest:
                    ui.label("Not in the paper: further files the same scripts write").classes("w-full text-sm text-grey-5 mt-2")
                    for stem in rest:
                        with ui.card().classes("bvn-card p-2 w-60"):
                            picture(stem, fs, "w-full")

    async def redraw():
        if state.get("timed_alive"):
            ui.notify("A timed campaign is running: drawing would use its CPU. Try again when it is done.",
                      type="warning")
            return
        mods = MODULES if f["module"] == "all" else [f["module"]]
        env = dict(os.environ, BVN_CAMPAIGN=f["campaign"], BVN_VENUE=f["venue"], BVN_PAPER_DIR=str(out_dir()),
                   BVN_RUN_ROOT=RUN_ROOT[f["campaign"]])
        go.disable()
        failed = []
        for i, m in enumerate(mods, 1):
            msg.text = f"Drawing {LABELS[m]} ({i}/{len(mods)})…"
            r = await run.io_bound(subprocess.run, [sys.executable, "-m", m], cwd=REPO, env=env,
                                   capture_output=True, text=True)
            if r.returncode != 0:
                last = (r.stderr or "").strip().splitlines()[-1:] or ["?"]
                failed.append(f"{LABELS[m]}: {last[0]}")
        go.enable()
        msg.text = "Done." if not failed else "Done, with failures: " + "; ".join(failed)
        show()

    later["show"] = show
    show()


def build_gallery() -> None:
    items = load_gallery()
    ui.label("Visualizations beyond the paper's figures. Items are added in code: a file in gallery/ and one "
             "entry in gallery/gallery.toml.").classes("text-xs text-grey-5")
    with ui.row().classes("w-full gap-4"):
        for it in items:
            with ui.card().classes("bvn-card w-80"):
                ui.label(it["title"]).classes("text-base font-semibold")
                ui.label(it["description"]).classes("text-xs text-grey-5")
                with ui.row().classes("gap-2"):
                    ui.badge(it["kind"].upper()).props("outline color=grey-5")
                    ui.badge(it["campaign"] or "not tied to a run").props("outline color=grey-5")
                if it["missing"]:
                    ui.label(f"missing file: {it['file'].name}").classes("text-red-4 text-xs")
                else:
                    ui.button("Open", on_click=lambda it=it: open_item(it)).props("outline no-caps dense")


def open_item(it: dict) -> None:
    url = f"/gallery/{it['file'].name}"
    with ui.dialog().props("maximized") as d, ui.card().classes("w-full h-full bvn-card"):
        with ui.row().classes("w-full justify-between"):
            ui.label(it["title"]).classes("text-lg font-semibold")
            with ui.row().classes("gap-2"):
                ui.button("Open in a new tab", on_click=lambda: ui.navigate.to(url, new_tab=True)).props("flat no-caps")
                ui.button("Close", on_click=d.close).props("flat no-caps")
        if it["kind"] == "png":
            ui.image(url).classes("max-w-full")
        else:
            # our own files, served by the app: no sandbox (with one the frame stayed blank)
            ui.html(f'<iframe src="{url}" style="width:100%;height:82vh;border:0;border-radius:8px;'
                    f'background:#0f1117"></iframe>', sanitize=False).classes("w-full")
    d.open()
