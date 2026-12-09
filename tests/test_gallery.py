from src.ui.gallery import KINDS, load_gallery


def test_manifest_items_exist():
    items = load_gallery()
    assert len(items) >= 2
    for it in items:
        assert it["kind"] in KINDS and not it["missing"] and it["title"]


def test_missing_file_is_flagged(tmp_path):
    (tmp_path / "g.toml").write_text('[[item]]\ntitle="x"\nfile="nope.png"\nkind="png"\n', encoding="utf-8")
    assert load_gallery(tmp_path / "g.toml")[0]["missing"]
