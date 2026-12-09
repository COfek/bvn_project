"""The gallery's items, read from gallery/gallery.toml (items are added there, in code)."""
from __future__ import annotations

import tomllib
from pathlib import Path

GALLERY = Path(__file__).resolve().parents[2] / "gallery"
KINDS = {"html", "png", "pdf"}


def load_gallery(path=GALLERY / "gallery.toml") -> list[dict]:
    path = Path(path)
    items = []
    for it in tomllib.loads(path.read_text(encoding="utf-8")).get("item", []):
        f = path.parent / it["file"]
        items.append({"title": it["title"], "description": it.get("description", ""), "file": f,
                      "kind": it["kind"], "campaign": it.get("campaign"), "script": it.get("script"),
                      "missing": not f.exists()})
    return items
