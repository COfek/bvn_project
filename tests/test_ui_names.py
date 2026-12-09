"""Names shown in the UI and the Help table built from the CLI parser."""
import sys

from src import cli
from src.ui import help_data, names


def test_parse_args_unchanged(monkeypatch):
    argv = ["main.py", "-n", "256", "-k", "256", "--max-weight", "64", "-s", "7",
            "--engine", "euler_bvn", "--euler-leaf-engine", "wwfa", "--euler-depths", "1", "2",
            "--random-seed", "47", "--no-plot", "-o", "run/x"]
    monkeypatch.setattr(sys, "argv", argv)
    a = cli.parse_args()
    assert (a.n, a.k, a.max_weight, a.samples, a.engine, a.euler_leaf_engine) == \
        (256, 256, 64.0, 7, "euler_bvn", "wwfa")
    assert a.euler_depths == [1, 2] and a.random_seed == 47 and a.no_plot and a.output == "run/x"
    assert a.radix_bases is None and a.free_between_runs is True and a.step_strategy == "min"


def test_every_flag_has_a_paper_name():
    dests = {a.dest for a in cli.build_parser()._actions if a.dest != "help"}
    missing = dests - set(names.FLAG_PAPER_NAMES)
    assert not missing, f"add these to names.FLAG_PAPER_NAMES: {sorted(missing)}"


def test_setup_titles():
    assert names.setup_title("radix", "heavy_static", base=16) == "Radix 16 · GW Static"
    assert names.setup_title("baseline", "wwfa") == "Unsplit · WWFA"
    assert names.setup_title("euler", "heavy", depth=3) == "Euler depth 3 · GW Dynamic"
    assert names.setup_title("euler", "maximum", depth=None) == "Euler splitting · Hungarian"
    assert names.engine_name("max") == names.engine_name("maximum") == "Hungarian"


def test_flag_rows():
    rows = {r["flag"]: r for r in help_data.flag_rows()}
    leaf = rows["--euler-leaf-engine"]
    assert "maximum (Hungarian)" in leaf["values"]
    assert rows["--size"]["short"] == "-n" and rows["--size"]["default"] == "128"
    assert all(r["paper"] for r in rows.values())


def test_help_guide_exists_and_names_every_tab():
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "src" / "ui" / "guide.md").read_text(encoding="utf-8")
    for tab in ("## Runs", "## New campaign", "## Residual viewer", "## Paper figures", "## Gallery"):
        assert tab in text


def test_config_setups_follow_the_runner():
    from src.ui.names import config_setups
    assert config_setups({"engine": "maximum_bvn", "radix_bases": []}) == ["Unsplit · Hungarian"]
    assert config_setups({"engine": "heavy_bvn", "radix_bases": [2, 4]}) == [
        "Unsplit · GW Dynamic", "Radix 2 · GW Dynamic", "Radix 4 · GW Dynamic"]
    assert config_setups({"engine": "euler_bvn", "radix_bases": [], "euler_depths": [1, 2],
                          "euler_leaf_engine": "wwfa"}) == [
        "Unsplit · WWFA", "Euler depth 1 · WWFA", "Euler depth 2 · WWFA"]
    assert config_setups({"engine": "all", "radix_bases": [16]}) == [
        "Unsplit · Hungarian", "Radix 16 · WFA", "Radix 16 · Hungarian", "Radix 16 · GW Dynamic",
        "Radix 16 · GW Static"]
    assert config_setups({"engine": "heavy", "radix_bases": [8]}) == ["Radix 8 · GW Dynamic"]
