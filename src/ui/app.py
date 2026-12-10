"""BvN Lab: the UI of this repository.

    python -m src.ui                  opens http://127.0.0.1:8080 in the browser
    python -m src.ui --port 8090 --no-show
    python -m src.ui --native         in its own window (needs pywebview)

Needs the packages of requirements-ui.txt. The UI only starts campaigns and reads their files:
a campaign runs as its own background process (src/campaign), so closing the UI never stops it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from fastapi import Request
from nicegui import app, ui

from src.campaign import resources
from src.ui import thumbs, tab_figures, tab_new, tab_residual, tab_runs
from src.ui.help_data import flag_rows

REPO = Path(__file__).resolve().parents[2]
for sub in ("figures_ui/residual",):
    (REPO / sub).mkdir(parents=True, exist_ok=True)
app.add_static_files("/static", Path(__file__).parent / "static", max_cache_age=0)
app.add_static_files("/residual_data", REPO / "figures_ui" / "residual", max_cache_age=0)
app.add_static_files("/figures_ui", REPO / "figures_ui", max_cache_age=0)
app.add_static_files("/gallery", REPO / "gallery", max_cache_age=0)
app.add_static_files("/run_files", REPO / "run", max_cache_age=0)


@app.get("/thumb/{rel:path}")
def thumb(rel: str, w: int = 260):
    """A figure under run/ or figures_ui/ (path from the repository) as a PNG thumbnail."""
    from fastapi import HTTPException
    from fastapi.responses import FileResponse
    try:
        path = thumbs.inside(REPO, rel)
    except ValueError:
        raise HTTPException(404)
    if Path(rel).parts[:1] not in [(r,) for r in thumbs.ROOTS]:
        raise HTTPException(404)
    if not path.is_file() or path.suffix.lower() not in thumbs.SUFFIXES:
        raise HTTPException(404)
    return FileResponse(thumbs.render(path, max(64, min(int(w), 2000))), media_type="image/png")

async def _demo(request, run_trace):
    from fastapi.responses import JSONResponse
    try:
        body = await request.json()
        return JSONResponse(run_trace(body))
    except KeyError as e:
        return JSONResponse({"error": f"The request has no {e.args[0]!r} field."}, status_code=400)
    except (ValueError, TypeError) as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@app.post("/api/demo/euler")
async def demo_euler(request: Request):
    """Gallery -> Euler walk: {"matrix": [[...]], "method": "heuristic_ruined" | "euler"} -> the trace."""
    from src.demos import euler_trace
    return await _demo(request, lambda b: (euler_trace.trace_plain if b.get("method") == "euler"
                                            else euler_trace.trace_heuristic)(b["matrix"]))


@app.post("/api/demo/engine")
async def demo_engine(request: Request):
    """Gallery -> Matching engines: {"matrix": [[...]], "engine": "wfa" | "wwfa" | "heavy" | "heavy_static"}."""
    from src.demos import engine_trace
    return await _demo(request, lambda b: engine_trace.TRACERS[b["engine"]](b["matrix"]))


@app.post("/api/demo/radix")
async def demo_radix(request: Request):
    """Gallery -> Radix: {"matrix", "base", "engine"} -> digit planes, their permutations, N per base."""
    from src.demos import methods
    return await _demo(request, lambda b: methods.radix_demo(b["matrix"], b["base"], b["engine"]))


@app.post("/api/demo/euler_tree")
async def demo_euler_tree(request: Request):
    """Gallery -> Euler tree: {"matrix", "depth", "engine"} -> every level of splits, the leaves' permutations."""
    from src.demos import methods
    return await _demo(request, lambda b: methods.euler_demo(b["matrix"], b["depth"], b["engine"]))


@app.post("/api/demo/methods")
async def demo_methods(request: Request):
    """Gallery -> Every method / Schedule: {"matrix"} -> N, cycle and permutations of every setup."""
    from src.demos import methods
    return await _demo(request, lambda b: methods.methods_demo(b["matrix"], b.get("engines")))


@app.get("/api/demo/examples")
def demo_examples():
    from src.demos import common
    return {"figure2": common.FIGURE2, "euler4": common.EULER_4x4, "engines4": common.ENGINES_4x4, "schedule4": common.SCHEDULE_4x4}


CSS = """
<style>
body { background:#0f1117; }
.bvn-card { background:#171a23 !important; border:1px solid #2a2f40; border-radius:12px; box-shadow:none; }
.bvn-log { font-family:'Cascadia Code',Consolas,monospace; font-size:12px; background:#0b0d12; border-radius:8px;
           padding:10px; color:#b9c0d4; min-height:150px; max-height:240px; overflow:auto; white-space:nowrap; }
.bvn-cmd { font-family:Consolas,monospace; font-size:11.5px; background:#0b0d12; border-radius:8px; padding:10px;
           color:#9fe0b8; max-height:420px; overflow:auto; white-space:pre; }
.bvn-banner { background:rgba(245,176,65,.12); border:1px solid rgba(245,176,65,.5); color:#f8d48a;
              border-radius:10px; padding:10px 14px; margin-bottom:12px; }
.bvn-table th, .bvn-table td { text-align:left; padding:6px 10px; border-bottom:1px solid #2a2f40; vertical-align:top; }
.bvn-guide h2 { font-size:1.25rem; font-weight:600; margin:1.4rem 0 .5rem; color:#e6e8ef; }
.bvn-guide p, .bvn-guide li { color:#c3c7d4; line-height:1.55; }
.bvn-guide ul, .bvn-guide ol { padding-left:1.4rem; margin:.4rem 0; }
.bvn-guide ul { list-style:disc; } .bvn-guide ol { list-style:decimal; }
.bvn-guide code { background:#232838; padding:1px 5px; border-radius:4px; font-size:.85em; }
.bvn-guide pre { background:#12151d; border:1px solid #2a2f40; padding:10px 12px; border-radius:6px; }
.bvn-guide pre code { background:none; padding:0; }
.bvn-thumb { transition: outline .1s; } .bvn-thumb:hover { outline:2px solid #7986cb; }
.bvn-pill { background:#1e2230; border:1px solid #2a2f40; border-radius:20px; padding:4px 12px; font-size:12px;
            color:#8a90a6; white-space:nowrap; }
.bvn-pill b { color:#e6e8ef; margin-left:3px; }
.q-tab { text-transform:none !important; }
</style>
<script src="/static/heatmap.js"></script>
"""

EXTRA_HELP = [
    {"flag": "python -m src.ui", "short": "", "paper": "open this app", "default": "port 8080",
     "values": "--port N, --no-show (no browser), --native (own window, needs pywebview)",
     "help": "Starts BvN Lab at http://127.0.0.1:<port>."},
    {"flag": "python -m src.residual n k w seed index kind engine base depth split out_dir", "short": "",
     "paper": "residual viewer data", "default": "", "values": "kind: unsplit, radix, euler; base / depth: a number or -",
     "help": "Regenerates matrix <index> of a campaign, decomposes it once (no timing) and writes the "
             "residual after every permutation to out_dir. Prints N."},
    {"flag": "python -m src.campaign <spec.json>", "short": "", "paper": "run a campaign",
     "default": "", "values": "--start (detached), --resume (clear a pause)",
     "help": "Runs a campaign spec step by step; finished steps (steps_done.txt) are skipped. "
             "The UI writes the spec to run/<campaign>/campaign_spec.json."},
    {"flag": "python -m src.campaign --queue", "short": "", "paper": "run the campaign queue", "default": "",
     "values": "", "help": "Runs the campaigns queued in BvN Lab (.bvn_lab/queue.json) one after another; "
                           "Runs -> Queue -> Start queue does the same in the background."},
    {"flag": "python -m src.reproduce", "short": "", "paper": "redraw the paper", "default": "both",
     "values": "--venue main | sand | both", "help": "Redraws every table and figure of the paper."},
    {"flag": "BVN_CAMPAIGN", "short": "", "paper": "which campaign the paper scripts read", "default": "2026_11",
     "values": "2026_12, 2026_11, variance_2026", "help": "Environment variable read by src/utils/campaign_data.py."},
    {"flag": "BVN_VENUE", "short": "", "paper": "paper version", "default": "main", "values": "main, sand",
     "help": "Environment variable: SAND 2027 figures go to plots_pdf_sand/."},
    {"flag": "BVN_PAPER_DIR", "short": "", "paper": "where tables and figures are written", "default": "../paper",
     "values": "a folder", "help": "Environment variable read by src/utils/paths.py."},
]


GUIDE = Path(__file__).with_name("guide.md")


def _flag_table(rows: list[dict], search) -> None:
    cols = [{"name": c, "label": l, "field": c, "align": "left"} for c, l in
            (("flag", "Flag"), ("short", ""), ("paper", "In the paper"), ("values", "Values"),
             ("default", "Default"), ("help", "What it does"))]
    t = ui.table(rows=rows, columns=cols, row_key="flag").classes("w-full").props("dense wrap-cells flat dark")
    t.props("pagination-rows-per-page=0 hide-pagination")
    search.bind_value_to(t, "filter")


def help_dialog() -> ui.dialog:
    with ui.dialog().props("maximized") as d, ui.card().classes("w-full bvn-card"):
        with ui.row().classes("w-full items-center justify-between"):
            with ui.tabs().props("dense no-caps active-color=white indicator-color=indigo-4")                     .classes("text-grey-5") as tabs:
                t_guide = ui.tab("Using the app")
                t_flags = ui.tab("Commands and flags")
            ui.button("Close", on_click=d.close).props("flat no-caps")
        with ui.tab_panels(tabs, value=t_guide).classes("w-full").style("background:transparent"):
            with ui.tab_panel(t_guide).classes("max-w-4xl"):
                ui.markdown(GUIDE.read_text(encoding="utf-8")).classes("bvn-guide")
            with ui.tab_panel(t_flags):
                search = ui.input(placeholder="Search, e.g. depth or Hungarian").classes("w-96")
                ui.label("main.py").classes("text-lg font-semibold mt-4")
                ui.label("Read from main.py's own parser (src/cli.py), so the list is always complete. Code names "
                         "are what you type; the paper's names are next to them.").classes("text-xs text-grey-5")
                _flag_table(flag_rows(), search)
                ui.label("Other commands and settings").classes("text-lg font-semibold mt-6")
                _flag_table(EXTRA_HELP, search)
    return d


def root() -> None:
    ui.dark_mode(True)
    ui.add_head_html(CSS)
    state: dict = {"timed_alive": False, "alive": []}
    sampler = resources.OthersSampler(None)
    sampler.sample()
    helpd = help_dialog()

    with ui.header().classes("items-center gap-6 px-6 py-2").style("background:#171a23;border-bottom:1px solid #2a2f40"):
        ui.label("BvN Lab").classes("text-base font-bold tracking-wide")
        with ui.tabs().props("dense no-caps active-color=white indicator-color=indigo-4").classes("text-grey-5") as tabs:
            t_runs = ui.tab("Runs")
            t_new = ui.tab("New campaign")
            t_res = ui.tab("Residual viewer")
            t_fig = ui.tab("Paper figures")
            t_gal = ui.tab("Gallery")
        ui.space()
        pill = ui.html("", sanitize=False).classes("bvn-pill")
        ui.button("?", on_click=helpd.open).props("round dense outline").tooltip("Help: using the app, commands and flags")

    def update_pill():
        row = sampler.sample()
        others = "–"
        for f, st in state.get("alive", []):
            rs = resources.read_resources(f, 60)
            if rs:
                others = f"{rs[-1]['cpu_others']:.1f}%"
        dot = "#f5b041" if others != "–" and float(others[:-1]) > resources.MEAN_MAX else "#3ecf8e"
        pill.content = (f"CPU<b>{row['cpu_total']:.0f}%</b> &nbsp;·&nbsp; RAM<b>{row['mem_used_gb']:.0f}/"
                        f"{row['mem_total_gb']:.0f} GB</b> &nbsp;·&nbsp; <span style='color:{dot}'>●</span> "
                        f"Others<b>{others}</b>")
        pill_timer.interval = 5.0 if state.get("timed_alive") else 2.0

    pill_timer = ui.timer(2.0, update_pill)

    with ui.tab_panels(tabs, value=t_runs).classes("w-full").style("background:transparent"):
        with ui.tab_panel(t_runs):
            tab_runs.build(state)
        with ui.tab_panel(t_new):
            tab_new.build()
        with ui.tab_panel(t_res):
            tab_residual.build(state)
        with ui.tab_panel(t_fig):
            tab_figures.build_figures(state)
        with ui.tab_panel(t_gal):
            tab_figures.build_gallery()


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m src.ui", description="BvN Lab, the UI of this repository.")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--no-show", action="store_true", help="do not open a browser")
    ap.add_argument("--native", action="store_true", help="open in its own window (needs pywebview)")
    a = ap.parse_args()
    ui.run(root, host="127.0.0.1", port=a.port, title="BvN Lab", dark=True, show=not a.no_show,
           native=a.native, reload=False)
