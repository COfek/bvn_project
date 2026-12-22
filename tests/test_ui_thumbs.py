"""The figure browser's thumbnails: a PDF's first page as a PNG, cached, and never outside run/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from src.ui import thumbs


def _pdf(path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot([0, 1], [0, 1])
    fig.savefig(path)
    plt.close(fig)
    return path


def test_thumbnail_is_a_png_of_the_width_asked(tmp_path):
    pdf = _pdf(tmp_path / "a.pdf")
    png = thumbs.render(pdf, 240, cache=tmp_path / "cache")
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    from PIL import Image
    assert Image.open(png).size[0] == 240
    assert thumbs.render(pdf, 240, cache=tmp_path / "cache") == png      # cached


def test_inside_refuses_paths_out_of_the_root(tmp_path):
    (tmp_path / "x").mkdir()
    assert thumbs.inside(tmp_path, "x") == (tmp_path / "x").resolve()
    absolute = Path(tmp_path.anchor, "Windows").as_posix()      # C:/Windows, or /Windows on Linux
    for bad in ("../x", "x/../../y", absolute):
        with pytest.raises(ValueError):
            thumbs.inside(tmp_path, bad)


def test_listing_prefers_the_pdf_and_groups(tmp_path):
    (tmp_path / "figures_ui" / "x").mkdir(parents=True)
    d = tmp_path / "figures_ui" / "x"
    _pdf(d / "euler_tradeoff_a.pdf"); _pdf(d / "scaled_tradeoff_a.pdf")
    (d / "scaled_tradeoff_a.png").write_bytes(b"png")
    rows = thumbs.listing(sorted(d.iterdir()), lambda f: f.name.split("_")[0], repo=tmp_path)
    assert [(r["setup"], r["name"]) for r in rows] == [("euler", "euler_tradeoff_a.pdf"),
                                                      ("scaled", "scaled_tradeoff_a.pdf")]
    assert rows[0]["rel"] == "figures_ui/x/euler_tradeoff_a.pdf"
    assert thumbs.file_url(rows[0]["rel"]) == "/figures_ui/x/euler_tradeoff_a.pdf"
    assert thumbs.file_url("run/a/b.pdf") == "/run_files/a/b.pdf"


def test_many_at_once_and_a_broken_file(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    pdfs = [_pdf(tmp_path / f"p{i}.pdf") for i in range(12)]
    with ThreadPoolExecutor(8) as ex:
        outs = list(ex.map(lambda p: thumbs.render(p, 200, cache=tmp_path / "c"), pdfs))
    assert all(o.name.startswith("unreadable") is False for o in outs)
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    assert thumbs.render(bad, 200, cache=tmp_path / "c").name.startswith("unreadable")
