"""Thumbnails and listings for the figure browser (Runs → Figures).

main.py's figures are PDFs, which a browser cannot show as a small picture: `render` draws a PDF's
first page to a PNG with pypdfium2 and keeps it in figures_ui/thumbs/, keyed by the file, its size,
its modification time and the width, so a redrawn figure gets a new thumbnail.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path


CACHE = Path(__file__).resolve().parents[2] / "figures_ui" / "thumbs"
SUFFIXES = (".pdf", ".png")
_PDFIUM = threading.Lock()      # PDFium is not thread-safe; the web server renders from a thread pool


def inside(root: Path, rel: str) -> Path:
    """root / rel, refusing anything that resolves outside root."""
    root = Path(root).resolve()
    p = (root / rel).resolve()
    if p != root and root not in p.parents:
        raise ValueError(f"outside {root}: {rel}")
    return p


def render(path: Path, width: int, cache: Path = CACHE) -> Path:
    """A PNG of the first page of `path` (PDF or PNG), `width` pixels wide, cached."""
    path = Path(path)
    st = path.stat()
    key = hashlib.sha1(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{width}".encode()).hexdigest()
    out = Path(cache) / f"{key}.png"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    try:
        if path.suffix.lower() == ".pdf":
            import pypdfium2 as pdfium
            with _PDFIUM:
                doc = pdfium.PdfDocument(str(path))
                try:
                    page = doc[0]
                    image = page.render(scale=width / page.get_width()).to_pil()
                finally:
                    doc.close()
        else:
            image = Image.open(path)
    except Exception:                     # unreadable (or still being written): a grey card, not cached
        return _placeholder(width, Path(cache))
    if image.size[0] != width:
        image = image.resize((width, max(1, round(image.size[1] * width / image.size[0]))))
    tmp = out.with_name(f"{out.stem}.{threading.get_ident()}.tmp")
    image.convert("RGB").save(tmp, format="PNG")
    tmp.replace(out)
    return out


def _placeholder(width: int, cache: Path) -> Path:
    from PIL import Image
    out = cache / f"unreadable_{width}.png"
    if not out.exists():
        cache.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (width, round(width * 0.75)), (60, 64, 78)).save(out, format="PNG")
    return out


REPO = Path(__file__).resolve().parents[2]
ROOTS = ("run", "figures_ui")          # the folders the browser may show files from


def file_url(rel: str) -> str:
    """The URL the app serves a file at, from its path relative to the repository."""
    return "/run_files/" + rel[4:] if rel.startswith("run/") else "/" + rel


def listing(files, group, repo: Path = REPO) -> list[dict]:
    """One row per file (PDF preferred over a PNG of the same name), ordered by group then name.
    group(path) -> the heading the file is shown under."""
    files = [Path(f) for f in files if Path(f).suffix.lower() in SUFFIXES and Path(f).is_file()]
    pdf_stems = {(f.parent, f.stem) for f in files if f.suffix.lower() == ".pdf"}
    rows = []
    for f in files:
        if f.suffix.lower() == ".png" and (f.parent, f.stem) in pdf_stems:
            continue
        st = f.stat()
        rows.append({
            "name": f.name,
            "setup": group(f),
            "folder": f.parent.relative_to(repo).as_posix(),
            "rel": f.relative_to(repo).as_posix(),
            "type": f.suffix[1:].upper(),
            "size_kb": max(1, round(st.st_size / 1024)),
            "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime)),
        })
    rows.sort(key=lambda r: (r["setup"], r["name"]))
    return rows
