"""Runs -> Numbers (one run's table) and Runs -> Compare runs (several runs on one trade-off chart)."""
from __future__ import annotations

from pathlib import Path

from nicegui import run, ui

from src.ui import run_numbers

REPO = Path(__file__).resolve().parents[2]
AXES = {"time_ms": "Time per matrix (ms)", "cycle": "Cycle length", "perms": "N (permutations)"}
KIND_LABEL = {"baseline": "Unsplit", "radix": "Radix", "euler": "Euler splitting"}
COLORS = ["#7c9cff", "#f5b041", "#3ecf8e", "#ef5b5b", "#c792ea", "#4dd0e1", "#ffd54f", "#a1887f"]


def _fmt(v, digits=1):
    return "" if v is None else f"{v:,.{digits}f}"


async def numbers_dialog(folder: Path) -> None:
    rows = await run.io_bound(run_numbers.setups, folder)
    with ui.context.client.content, ui.dialog().props("maximized") as d, ui.card().classes("w-full bvn-card"):
        with ui.row().classes("w-full items-center justify-between"):
            with ui.column().classes("gap-0"):
                ui.label(f"Numbers of {folder.name}").classes("text-lg font-semibold")
                ui.label(f"Means over the matrices after the first {run_numbers.WARMUP} (warm-up; over all of "
                         f"them when a run has {run_numbers.WARMUP} or fewer), then over the "
                         "sweeps, as the paper's scripts. Spread: (largest - smallest) / mean of the sweeps' mean "
                         "times. Every value comes from the CSVs in the last column.").classes("text-xs text-grey-5")
            with ui.row().classes("gap-2"):
                def export():
                    p = run_numbers.export_csv(rows, REPO / "figures_ui" / "runs" / folder.name / "numbers.csv")
                    ui.download(p, filename=f"{folder.name}_numbers.csv")
                ui.button("Export CSV", on_click=export).props("outline no-caps").set_enabled(bool(rows))
                ui.button("Close", on_click=d.close).props("flat no-caps")
        if not rows:
            ui.label("No results_stats.csv with numbers in this run.").classes("text-grey-5")
        else:
            cols = [{"name": "setup", "label": "Setup", "field": "setup", "align": "left", "sortable": True},
                    {"name": "sweeps", "label": "Sweeps", "field": "sweeps", "sortable": True},
                    {"name": "matrices", "label": "Matrices", "field": "matrices", "sortable": True},
                    {"name": "time_ms", "label": "Time (ms)", "field": "time_ms", "sortable": True},
                    {"name": "spread", "label": "Spread", "field": "spread", "sortable": True},
                    {"name": "cycle", "label": "Cycle length", "field": "cycle", "sortable": True},
                    {"name": "perms", "label": "N", "field": "perms", "sortable": True},
                    {"name": "sources", "label": "From", "field": "sources", "align": "left"}]
            data = [{"setup": r["setup"], "sweeps": r["sweeps"], "matrices": r["matrices"],
                     "time_ms": round(r["time_ms"], 3), "cycle": round(r["cycle"], 1), "perms": round(r["perms"], 1),
                     "spread": "" if r["time_spread_pct"] is None else f"{r['time_spread_pct']:.1f}%",
                     "sources": "\n".join(r["sources"])} for r in rows]
            search = ui.input(placeholder="Search a setup, e.g. Radix 16 or GW Static").classes("w-96")
            t = ui.table(rows=data, columns=cols, row_key="setup").classes("w-full") \
                .props("dense flat dark wrap-cells pagination-rows-per-page=0 hide-pagination")
            t.add_slot("body-cell-sources", '<q-td :props="props"><div style="white-space:pre;font-size:11px;'
                                            'color:#8a90a6">{{ props.value }}</div></q-td>')
            search.bind_value_to(t, "filter")
    d.on("hide", d.delete)
    d.open()


def chart_options(series_rows: dict[str, list[dict]], x: str, y: str, log_x: bool, log_y: bool) -> dict:
    """ECharts options: one scatter series per run, each point labelled with its setup."""
    series = []
    for i, (name, rows) in enumerate(series_rows.items()):
        series.append({
            "name": name, "type": "scatter", "symbolSize": 9,
            "itemStyle": {"color": COLORS[i % len(COLORS)]},
            "data": [[r[x], r[y], r["setup"]] for r in rows if r[x] is not None and r[y] is not None],
            "label": {"show": True, "position": "right", "fontSize": 10, "color": "#b9c0d4",
                      "formatter": "{@[2]}"},
            "labelLayout": {"hideOverlap": True}})
    axis = lambda key, log: {"type": "log" if log else "value", "name": AXES[key], "nameLocation": "middle",
                             "nameGap": 30, "scale": True, "axisLabel": {"color": "#8a90a6"},
                             "nameTextStyle": {"color": "#b9c0d4"},
                             "splitLine": {"lineStyle": {"color": "#232838"}}}
    return {"animation": False, "backgroundColor": "transparent",
            "legend": {"textStyle": {"color": "#c3c7d4"}, "top": 0},
            "tooltip": {"trigger": "item", ":formatter":
                        "p => `${p.seriesName}<br><b>${p.value[2]}</b><br>${p.value[0].toFixed(2)}, "
                        "${p.value[1].toFixed(1)}`"},
            "grid": {"left": 70, "right": 40, "top": 40, "bottom": 50},
            "xAxis": axis(x, log_x), "yAxis": axis(y, log_y), "series": series}


async def compare_dialog(runs: list[dict]) -> None:
    names = {str(r["folder"]): r["name"] for r in runs}
    f = {"runs": [], "x": "time_ms", "y": "cycle", "log_x": True, "log_y": False,
         "kinds": ["baseline", "radix", "euler"], "search": ""}
    cache: dict[str, list[dict]] = {}
    with ui.context.client.content, ui.dialog().props("maximized") as d, ui.card().classes("w-full bvn-card"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("Compare runs").classes("text-lg font-semibold")
            ui.button("Close", on_click=d.close).props("flat no-caps")
        ui.label("Each run's setups on one chart, the same numbers as Numbers (means after the warm-up, "
                 "over the sweeps). Hover a point for its values.").classes("text-xs text-grey-5")
        with ui.row().classes("w-full items-end gap-3"):
            ui.select(names, multiple=True, label="Runs").bind_value(f, "runs").props("use-chips").classes("w-[36rem]")
            ui.select(AXES, label="x").bind_value(f, "x").classes("w-48")
            ui.select(AXES, label="y").bind_value(f, "y").classes("w-48")
            ui.checkbox("log x").bind_value(f, "log_x")
            ui.checkbox("log y").bind_value(f, "log_y")
        with ui.row().classes("items-end gap-3"):
            ui.select(KIND_LABEL, multiple=True, label="Splittings").bind_value(f, "kinds") \
                .props("use-chips").classes("w-96")
            ui.input("Only setups containing (e.g. GW Static, Radix 16)").bind_value(f, "search").classes("w-80")
        msg = ui.label().classes("text-xs text-grey-5")
        chart = ui.echart(chart_options({}, "time_ms", "cycle", True, False)).classes("w-full").style("height:68vh")

    async def redraw():
        for key in f["runs"]:
            if key not in cache:
                cache[key] = await run.io_bound(run_numbers.setups, Path(key))
        want = f["search"].lower().strip()
        data = {names[k]: [r for r in cache[k] if r["kind"] in f["kinds"] and want in r["setup"].lower()]
                for k in f["runs"]}
        opts = chart_options(data, f["x"], f["y"], f["log_x"], f["log_y"])
        chart.options.clear()
        chart.options.update(opts)
        chart.update()
        n = sum(len(v) for v in data.values())
        msg.text = "Choose one or more runs." if not f["runs"] else f"{n} points from {len(data)} runs."

    last = {"v": None}

    async def tick():
        v = repr(f)
        if v != last["v"]:
            last["v"] = v
            await redraw()

    with d:
        ui.timer(0.5, tick)
    d.on("hide", d.delete)
    d.open()
