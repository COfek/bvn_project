"""Runs → Figures: a campaign's figures as in a Windows folder, as a list or as thumbnails."""
from __future__ import annotations

from nicegui import app, ui

from src.ui import thumbs

VIEWS = {"list": "☰  List", "grid": "▦  Thumbnails"}
SIZES = {"S": 180, "M": 260, "L": 380}


def _thumb(rel: str, width: int) -> str:
    return f"/thumb/{rel}?w={width}"


def preview(rows: list[dict], index: int) -> None:
    """A figure large, inside the app, with previous / next through the rows shown."""
    pos = {"i": index}
    with ui.dialog().props("maximized") as d, ui.card().classes("w-full h-full bvn-card items-center"):
        with ui.row().classes("w-full items-center justify-between"):
            title = ui.label().classes("text-base font-semibold")
            with ui.row().classes("gap-2"):
                ui.button("◀ Previous", on_click=lambda: step(-1)).props("flat no-caps")
                ui.button("Next ▶", on_click=lambda: step(1)).props("flat no-caps")
                ui.button("Open the file in a new tab", on_click=lambda: ui.navigate.to(
                    thumbs.file_url(rows[pos['i']]['rel']), new_tab=True)).props("flat no-caps")
                ui.button("Close", on_click=d.close).props("flat no-caps")
        sub = ui.label().classes("text-xs text-grey-5 self-start")
        img = ui.image().classes("w-full").style("max-width:1200px;background:white;border-radius:6px")

    def show():
        r = rows[pos["i"]]
        title.text = f"{r['name']}   ({pos['i'] + 1} of {len(rows)})"
        sub.text = f"{r['setup']} · {r['folder']} · {r['modified']}"
        img.set_source(_thumb(r["rel"], 1400))

    def step(k: int):
        pos["i"] = (pos["i"] + k) % len(rows)
        show()

    show()
    d.open()


def browse(title: str, rows_all: list[dict], empty: str, toolbar=None) -> None:
    """A window over `rows_all` (thumbs.listing rows): List or Thumbnails, search, preview.
    toolbar(dialog), if given, adds buttons to the top bar."""
    store = app.storage.general
    state = {"view": store.get("fig_view", "grid"), "size": store.get("fig_size", "M"), "q": ""}

    with ui.dialog().props("maximized") as d, ui.card().classes("w-full bvn-card"):
        with ui.row().classes("w-full items-center gap-4"):
            ui.label(title).classes("text-lg font-semibold")
            ui.label(f"{len(rows_all)} files").classes("text-xs text-grey-5")
            ui.space()
            ui.input(placeholder="Search name or setup",
                     on_change=lambda e: (state.update(q=(e.value or "").lower()), body.refresh())) \
                .props("dense clearable").classes("w-64")
            ui.toggle(VIEWS, value=state["view"],
                      on_change=lambda e: (state.update(view=e.value), store.update(fig_view=e.value),
                                           body.refresh())).props("dense no-caps")
            size = ui.toggle(list(SIZES), value=state["size"],
                             on_change=lambda e: (state.update(size=e.value), store.update(fig_size=e.value),
                                                  body.refresh())).props("dense").tooltip("Thumbnail size")
            if toolbar:
                toolbar(d)
            ui.button("Close", on_click=d.close).props("flat no-caps")

        @ui.refreshable
        def body():
            size.set_visibility(state["view"] == "grid")
            q = state["q"]
            rows = [r for r in rows_all if not q or q in r["name"].lower() or q in r["setup"].lower()]
            if not rows_all:
                ui.label(empty).classes("text-grey-5")
                return
            if not rows:
                ui.label("Nothing matches the search.").classes("text-grey-5")
                return
            if state["view"] == "list":
                cols = [{"name": "name", "label": "Name", "field": "name", "align": "left", "sortable": True},
                        {"name": "setup", "label": "Setup", "field": "setup", "align": "left", "sortable": True},
                        {"name": "type", "label": "Type", "field": "type", "align": "left", "sortable": True},
                        {"name": "size_kb", "label": "Size (KB)", "field": "size_kb", "sortable": True},
                        {"name": "modified", "label": "Modified", "field": "modified", "align": "left",
                         "sortable": True},
                        {"name": "folder", "label": "Folder", "field": "folder", "align": "left"}]
                keyed = [{**r, "_i": i} for i, r in enumerate(rows)]
                t = ui.table(rows=keyed, columns=cols, row_key="rel").classes("w-full cursor-pointer") \
                    .props("dense flat dark wrap-cells pagination-rows-per-page=0 hide-pagination")
                t.on("rowClick", lambda e: preview(rows, e.args[1]["_i"]))
                return
            w = SIZES[state["size"]]
            groups: dict[str, list[int]] = {}
            for i, r in enumerate(rows):
                groups.setdefault(r["setup"], []).append(i)
            for head, idx in groups.items():
                ui.label(head).classes("text-sm font-semibold text-grey-4 mt-4")
                with ui.row().classes("gap-3"):
                    for i in idx:
                        r = rows[i]
                        with ui.card().tight().classes("cursor-pointer bvn-thumb").style(f"width:{w}px") \
                                .on("click", lambda _=None, i=i: preview(rows, i)):
                            ui.html(f'<img src="{_thumb(r["rel"], w * 2)}" loading="lazy" '
                                    f'style="width:{w}px;display:block;background:white">', sanitize=False)
                            ui.label(r["name"]).classes("text-xs px-2 py-1 break-all")

        with ui.scroll_area().classes("w-full").style("height:calc(100vh - 110px)"):
            body()
    d.open()
