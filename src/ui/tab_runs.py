"""Runs tab: the campaigns in progress (read from their status files), and every earlier campaign."""
from __future__ import annotations

import json

import time
from pathlib import Path

from nicegui import run, ui

from src.campaign import launcher, queue, resources, status
from src.campaign.spec import CampaignSpec, steps_summary
from src.ui import file_browser, numbers_ui, run_figures, run_numbers, thumbs
from src.ui.names import config_setups, setup_title

REPO = Path(__file__).resolve().parents[2]
RUN = REPO / "run"
KINDS = ("radix", "baseline", "euler")


def _fmt_dur(s: float) -> str:
    s = int(s)
    return f"{s // 3600}h {s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m {s % 60:02d}s"


def _eta(st: dict) -> str:
    d = [x["seconds"] for x in st.get("durations", [])]
    left = st.get("steps_total", 0) - st.get("steps_done", 0)
    if not d or left <= 0:
        return "–"
    return time.strftime("%a %H:%M", time.localtime(time.time() + left * sum(d) / len(d)))


def _chart(title: str, color: str, ymax: float, limit: float | None = None):
    series = {"type": "line", "showSymbol": False, "data": [], "lineStyle": {"color": color, "width": 2},
              "areaStyle": {"color": color, "opacity": 0.08}}
    if limit is not None:
        series["markLine"] = {"symbol": "none", "silent": True, "data": [{"yAxis": limit}],
                              "lineStyle": {"color": "#ef5b5b", "type": "dashed"},
                              "label": {"formatter": f"{limit:g}%", "color": "#ef5b5b"}}
    return ui.echart({
        "animation": False, "grid": {"left": 36, "right": 8, "top": 8, "bottom": 18},
        "xAxis": {"type": "time", "axisLabel": {"color": "#8a90a6", "fontSize": 9}, "splitLine": {"show": False}},
        "yAxis": {"type": "value", "min": 0, "max": ymax, "axisLabel": {"color": "#8a90a6", "fontSize": 9},
                  "splitLine": {"lineStyle": {"color": "#232838"}}},
        "series": [series]}).classes("w-full h-24")


class RunCard:
    """One campaign in progress; built once, updated in place by the tab's timer."""

    def __init__(self, folder: Path, st: dict):
        self.folder = folder
        with ui.card().classes("w-full bvn-card"):
            with ui.row().classes("w-full items-start justify-between no-wrap"):
                with ui.column().classes("gap-0"):
                    self.title = ui.label().classes("text-lg font-semibold")
                    self.sub = ui.label().classes("text-xs text-grey-5")
                with ui.row().classes("gap-2"):
                    ui.button("Pause after step", on_click=lambda: (launcher.pause(folder),
                              ui.notify("It stops after the current step."))).props("outline dense no-caps")
                    ui.button("Stop", on_click=self.confirm_stop).props("outline dense no-caps color=negative")
            self.note = ui.label().classes("text-amber-4 text-sm")
            with ui.row().classes("w-full no-wrap gap-6"):
                with ui.column().classes("w-7/12 gap-1"):
                    self.step_lbl = ui.label().classes("text-xs text-grey-5 mt-2")
                    self.step_bar = ui.linear_progress(show_value=False).props("rounded size=10px color=indigo-4")
                    self.step_txt = ui.label().classes("text-xs")
                    ui.label("Whole campaign").classes("text-xs text-grey-5 mt-2")
                    self.camp_bar = ui.linear_progress(show_value=False).props("rounded size=10px color=deep-purple-4")
                    self.camp_txt = ui.label().classes("text-xs")
                    ui.label("Log").classes("text-sm font-semibold mt-3")
                    self.log = ui.html("", sanitize=False).classes("bvn-log w-full")
                with ui.column().classes("w-5/12 gap-0"):
                    ui.label("Last 10 minutes").classes("text-xs text-grey-5")
                    self.l_cpu = ui.label().classes("text-xs mt-1")
                    self.c_cpu = _chart("CPU", "#6c8cff", 100)
                    self.l_oth = ui.label().classes("text-xs mt-1")
                    self.c_oth = _chart("Others", "#f5b041", 20, limit=resources.MEAN_MAX)
                    self.l_mem = ui.label().classes("text-xs mt-1")
                    self.c_mem = _chart("Memory", "#3ecf8e", 64)
        self.update(st)

    async def confirm_stop(self):
        with ui.dialog() as d, ui.card():
            ui.label("Stop this campaign? The running step is cut short; its folder is kept and the step "
                     "runs again when the campaign is resumed.")
            with ui.row():
                ui.button("Stop it", on_click=lambda: d.submit(True)).props("color=negative no-caps")
                ui.button("Keep running", on_click=lambda: d.submit(False)).props("flat no-caps")
        if await d:
            await run.io_bound(launcher.stop, self.folder)
            ui.notify("Stopped.")

    def update(self, st: dict):
        self.title.text = st.get("current_title") or {"waiting": "Waiting to start a step",
                                                      "running": "Between steps"}.get(st.get("state"), st.get("state", ""))
        timed = " · timed (idle check)" if st.get("idle_check") else ""
        self.sub.text = (f"campaign {st.get('name')} · step {min(st.get('steps_done', 0) + 1, st.get('steps_total', 0))}"
                         f" of {st.get('steps_total')} · {st.get('current_label') or ''}{timed}")
        self.note.text = st.get("note") or ""
        mlog = status.run_log(st.get("current_out")) or (Path(st["current_log"]) if st.get("current_log") else None)
        prog = status.step_progress(mlog) if mlog else None
        self.step_lbl.text = "This step: matrices"
        if prog:
            self.step_bar.value = prog[0] / max(prog[1], 1)
            self.step_txt.text = f"{prog[0]} / {prog[1]} matrices (main.py reports every 5%)"
        else:
            self.step_bar.value = 0
            self.step_txt.text = "starting" if st.get("current_label") else "–"
        done, total = st.get("steps_done", 0), max(st.get("steps_total", 1), 1)
        self.camp_bar.value = done / total
        started = time.strftime("%a %H:%M", time.localtime(st.get("started", time.time())))
        self.camp_txt.text = f"{done} / {total} steps · started {started} · ETA {_eta(st)}"
        lines = status.tail(mlog, 14) if mlog else []
        lines = lines or status.tail(self.folder / "campaign.log", 14)
        self.log.content = "<br>".join(l.replace("&", "&amp;").replace("<", "&lt;") for l in lines) or "…"
        rows = resources.read_resources(self.folder, 600)
        if rows:
            last = rows[-1]
            for chart, key in ((self.c_cpu, "cpu_total"), (self.c_oth, "cpu_others"), (self.c_mem, "mem_used_gb")):
                chart.options["series"][0]["data"] = [[r["t"] * 1000, round(r[key], 2)] for r in rows]
            self.c_mem.options["yAxis"]["max"] = round(last["mem_total_gb"])
            for c in (self.c_cpu, self.c_oth, self.c_mem):
                c.update()
            self.l_cpu.text = f"CPU total · {last['cpu_total']:.0f}%"
            self.l_oth.text = f"Other programs · {last['cpu_others']:.1f}%  (the warning watches this)"
            self.l_mem.text = f"Memory · {last['mem_used_gb']:.1f} / {last['mem_total_gb']:.0f} GB"


def step_others(folder: Path, st: dict) -> list[float]:
    t0 = st.get("step_started") or 0
    return [r["cpu_others"] for r in resources.read_resources(folder, 24 * 3600) if r["t"] > t0 + 1]


def earlier_runs() -> list[dict]:
    """Every campaign folder under run/ with results, newest first."""
    out = []
    for d in sorted((p for p in RUN.iterdir() if p.is_dir()), key=lambda p: -p.stat().st_mtime):
        csvs = list(d.glob("**/results_stats.csv"))
        st = status.read_status(d)
        if not csvs and st is None:
            continue
        setups = []
        spec_file = Path(st["spec"]) if st and st.get("spec") else None
        if spec_file and spec_file.exists():
            try:
                setups = steps_summary(CampaignSpec.from_json(spec_file))
            except Exception:
                setups = []
        if not setups:
            seen = []
            for c in csvs:
                parts = c.relative_to(d).parts
                for i, p in enumerate(parts[:-1]):
                    if p in KINDS and i + 1 < len(parts) - 1:
                        t = setup_title(p, parts[i + 1])
                        if t not in seen:
                            seen.append(t)
                        break
            if not seen:            # a run started straight from main.py: run/<name>/<time>/config.json
                for cfg_file in sorted(d.glob("**/config.json")):
                    try:
                        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    for t in config_setups(cfg):
                        if t not in seen:
                            seen.append(t)
            setups = seen
        if st is not None:
            state = st.get("state", "?")
            if state in ("running", "waiting") and not status.is_alive(st):
                state = "interrupted"
            elif state in ("running", "waiting"):
                state = "running"
        else:
            state = "done (older launcher)"
        out.append({"folder": d, "name": d.name, "state": state, "results": len(csvs),
                    "setups": setups, "finished": time.strftime("%Y-%m-%d", time.localtime(d.stat().st_mtime)),
                    "spec": st.get("spec") if st else None})
    return out


async def figures_dialog(folder: Path, state: dict):
    """The paper's figures drawn from this run (src/ui/run_figures.py), in the file browser."""
    title = f"Paper figures from {folder.name}"
    if not run_figures.has_campaign_layout(folder):
        file_browser.browse(title, [], "This run was not made as a campaign: its results are not in "
                            "run/<name>/sweep<k>/<radix|baseline|euler>/<engine>/, the layout the paper's "
                            "figure scripts read. Runs started from New campaign always are.")
        return
    log = run_figures.out_dir(folder) / "last_draw.txt"
    if not run_figures.up_to_date(folder):
        if state.get("timed_alive"):
            ui.notify("A timed campaign is running: drawing would use its CPU. Try again when it is done.",
                      type="warning")
            return
        note = ui.notification(f"Drawing the paper's figures from {folder.name}…", spinner=True, timeout=None)
        ok, printed = await run.io_bound(run_figures.draw, folder)
        note.dismiss()
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(printed, encoding="utf-8")
        if not ok:
            with ui.dialog() as d, ui.card().classes("bvn-card"):
                ui.label("The figure script failed on this run:").classes("font-semibold")
                ui.code(printed[-1500:]).classes("w-full")
                ui.button("Close", on_click=d.close).props("flat no-caps")
            d.open()
            return
    rows = thumbs.listing(sorted(run_figures.plots_dir(folder).glob("*")), run_figures.group)
    if await run.io_bound(run_numbers.too_short_for_figures, folder):
        ui.notify(f"This run has {run_numbers.WARMUP} matrices or fewer. The paper's figure scripts leave the "
                  f"first {run_numbers.WARMUP} out as warm-up, so these figures are empty. Run at least "
                  f"{run_numbers.WARMUP + 1}.", type="warning", multi_line=True, timeout=12000)
    file_browser.browse(title, rows, "The script drew nothing: this run has no Radix or Euler results "
                        "the paper's figures use.")


def build(state) -> None:
    """state: shared dict with 'timed_alive' (read by the header for its refresh rate)."""
    banner = ui.html("", sanitize=False).classes("w-full")
    cards_box = ui.column().classes("w-full gap-4")
    empty = ui.label("No campaign is running. Start one in 'New campaign'.").classes("text-grey-5")
    cards: dict[str, RunCard] = {}
    last_top = {"t": 0.0, "text": ""}
    qsig = {"v": None}

    def q_act(fn, *a):
        fn(*a)
        queue_card.refresh()

    def q_start():
        if queue.runner_alive():
            ui.notify("The queue is already running.")
            return
        queue.start_detached()
        ui.notify("Queue started: its campaigns run one after another in the background.", type="positive")

    @ui.refreshable
    def queue_card():
        q = queue.read()
        its = q["items"]
        if not its:
            return
        alive = queue.runner_alive(q)
        with ui.card().classes("w-full bvn-card mt-4"):
            with ui.row().classes("w-full items-center justify-between"):
                with ui.column().classes("gap-0"):
                    ui.label("Queue").classes("text-lg font-semibold")
                    run_state = {"running": "running", "stopping": "stops after the current campaign"} \
                        .get(q["runner"].get("state"), "idle") if alive else "not running"
                    ui.label(f"Campaigns run one after another, in this order; each keeps its own idle check. "
                             f"Queue: {run_state}.").classes("text-xs text-grey-5")
                with ui.row().classes("gap-2"):
                    if not alive and any(i["state"] == "pending" for i in its):
                        ui.button("Start queue", on_click=q_start).props("color=indigo-5 no-caps dense")
                    if alive and q["runner"].get("state") == "running":
                        ui.button("Stop after the current campaign",
                                  on_click=lambda: q_act(queue.stop_after_current)).props("outline no-caps dense")
                    if any(i["state"] not in ("pending", "running") for i in its):
                        ui.button("Clear finished", on_click=lambda: q_act(queue.clear_finished)) \
                            .props("flat no-caps dense")
            with ui.element("table").classes("bvn-table w-full"):
                pend = [i["id"] for i in its if i["state"] == "pending"]
                for n, it in enumerate(its, 1):
                    with ui.element("tr"):
                        with ui.element("td"):
                            ui.label(str(n)).classes("text-grey-5 text-sm")
                        with ui.element("td"):
                            ui.label(it["name"]).classes("font-semibold text-sm")
                        with ui.element("td"):
                            ui.label(f"{it['steps']} steps" + (" · timed (idle check)" if it.get("timed") else "")) \
                                .classes("text-sm text-grey-5")
                        with ui.element("td"):
                            color = {"done": "text-green-5", "failed": "text-red-4", "running": "text-indigo-3",
                                     "paused": "text-amber-4", "stopped": "text-amber-4"}.get(it["state"], "text-grey-4")
                            ui.label(it["state"]).classes(f"{color} text-sm")
                        with ui.element("td"):
                            if it["state"] == "pending":
                                with ui.row().classes("gap-1 no-wrap"):
                                    k = pend.index(it["id"])
                                    ui.button("↑", on_click=lambda i=it["id"]: q_act(queue.move, i, -1)) \
                                        .props("flat dense size=sm").set_enabled(k > 0)
                                    ui.button("↓", on_click=lambda i=it["id"]: q_act(queue.move, i, 1)) \
                                        .props("flat dense size=sm").set_enabled(k < len(pend) - 1)
                                    ui.button("Remove", on_click=lambda i=it["id"]: q_act(queue.remove, i)) \
                                        .props("flat dense no-caps size=sm color=negative")

    queue_card()

    with ui.row().classes("items-center gap-3 mt-6"):
        ui.label("Earlier runs").classes("text-lg font-semibold")
        ui.button("Compare runs", on_click=lambda: numbers_ui.compare_dialog(earlier_runs()))             .props("outline dense no-caps size=sm")
    ui.label("Every campaign folder under run/ with results. Setups are named splitting · engine; "
             "the folder names stay as they are.").classes("text-xs text-grey-5")

    @ui.refreshable
    def earlier():
        rows = earlier_runs()
        with ui.element("table").classes("bvn-table w-full"):
            with ui.element("tr"):
                for h in ("Setups", "Campaign", "Status", "Result files", "Last change", ""):
                    ui.html(f"<b>{h}</b>", sanitize=False, tag="th")
            for r in rows:
                with ui.element("tr"):
                    with ui.element("td"):
                        s = r["setups"]
                        ui.label(", ".join(s[:4]) + (f" (+{len(s) - 4} more)" if len(s) > 4 else "") or "–") \
                            .classes("font-semibold text-sm")
                    with ui.element("td"):
                        ui.label(r["name"]).classes("text-grey-5 text-sm")
                    with ui.element("td"):
                        color = {"done": "text-green-5", "failed": "text-red-4", "interrupted": "text-amber-4",
                                 "running": "text-indigo-3"}.get(r["state"], "text-grey-4")
                        ui.label(r["state"]).classes(f"{color} text-sm")
                    with ui.element("td"):
                        ui.label(str(r["results"])).classes("text-sm")
                    with ui.element("td"):
                        ui.label(r["finished"]).classes("text-sm")
                    with ui.element("td"):
                        with ui.row().classes("gap-1 no-wrap"):
                            ui.button("Figures", on_click=lambda f=r["folder"]: figures_dialog(f, state)) \
                                .props("dense outline no-caps size=sm")
                            ui.button("Numbers", on_click=lambda f=r["folder"]: numbers_ui.numbers_dialog(f))                                 .props("dense outline no-caps size=sm")
                            if r["state"] in ("interrupted", "paused", "stopped", "failed") and r["spec"]:
                                ui.button("Resume", on_click=lambda sp=r["spec"]: (
                                    launcher.start_detached(sp, resume=True), ui.notify("Resumed in the background."))) \
                                    .props("dense color=indigo-5 no-caps size=sm")

    earlier()
    ui.button("Refresh list", on_click=earlier.refresh).props("flat no-caps size=sm")

    def tick():
        q = queue.read()
        sig = repr((q, queue.runner_alive(q)))
        if sig != qsig["v"]:
            qsig["v"] = sig
            queue_card.refresh()
        alive = [(f, st) for f, st in status.find_campaigns(RUN) if status.is_alive(st)]
        state["timed_alive"] = any(st.get("idle_check") for _, st in alive)
        state["alive"] = alive
        keys = {str(f) for f, _ in alive}
        for gone in set(cards) - keys:                       # a campaign this page watched has stopped
            st = status.read_status(Path(gone)) or {}
            end = st.get("state", "ended")
            ui.notify(f"Campaign {st.get('name', Path(gone).name)}: {end} ({st.get('steps_done', '?')} of "
                      f"{st.get('steps_total', '?')} steps)", type={"done": "positive", "failed": "negative"}
                      .get(end, "warning"), timeout=0, close_button="OK")
        if set(cards) != keys:
            cards_box.clear()
            cards.clear()
            with cards_box:
                for f, st in alive:
                    cards[str(f)] = RunCard(f, st)
            earlier.refresh()
        else:
            for f, st in alive:
                cards[str(f)].update(st)
        empty.visible = not alive
        warn = []
        for f, st in alive:
            if not st.get("idle_check") or st.get("state") != "running":
                continue
            o = step_others(f, st)
            if o and resources.disturbed(o):
                if time.time() - last_top["t"] > 15:
                    top = resources.OthersSampler(st["pid"]).top_others(3)
                    last_top.update(t=time.time(), text=", ".join(f"<b>{n}</b> {p:.1f}%" for n, p in top))
                warn.append(f"⚠ {st.get('name')}: other programs used {sum(o) / len(o):.1f}% of the CPU on average "
                            f"(peak {max(o):.1f}%) during this step: limits {resources.MEAN_MAX:g}% / "
                            f"{resources.PEAK_MAX:g}%. The step will be marked disturbed and run again. "
                            f"Top now: {last_top['text']}")
        banner.content = "".join(f'<div class="bvn-banner">{w}</div>' for w in warn)

    tick()
    ui.timer(3.0, tick)
