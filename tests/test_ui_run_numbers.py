"""Numbers per run (src/ui/run_numbers.py): what the Numbers table and Compare runs show."""
from pathlib import Path

import pandas as pd
import pytest

from src.ui import run_numbers


def _csv(path: Path, cols: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cols).to_csv(path / "results_stats.csv", index=False)


@pytest.fixture
def fake_run(tmp_path):
    run = tmp_path / "myrun"
    # sweep 1: 8 matrices, sweep 2: 7 -> the common first 7 rows, minus 5 warm-up = rows 5 and 6
    for s, n, t in ((1, 8, 0.010), (2, 7, 0.030)):
        rows = range(n)
        _csv(run / f"sweep{s}" / "radix" / "heavy" / "20261201_000000",
             {"matrix_index": list(rows), "bvn_perms": [0] * n, "bvn_cycle": [None] * n,
              "heavy_4_time": [t] * n, "heavy_4_cycle": [100.0 + i for i in rows],
              "heavy_4_perms": [10 + i for i in rows]})
        _csv(run / f"sweep{s}" / "baseline" / "heavy" / "20261201_000001",
             {"matrix_index": list(rows), "bvn_perms": [20] * n, "bvn_cycle": [200.0] * n,
              "bvn_runtime": [t * 2] * n})
        _csv(run / f"sweep{s}" / "euler" / "heavy" / "20261201_000002",
             {"matrix_index": list(rows), "bvn_perms": [21] * n, "bvn_cycle": [200.0] * n,
              "bvn_runtime": [5.0] * n, "euler_heuristic_ruined_depth1_time": [t] * n,
              "euler_heuristic_ruined_depth1_cycle": [150.0] * n,
              "euler_heuristic_ruined_depth1_perms": [15] * n,
              "euler_euler_depth2_time": [t] * n, "euler_euler_depth2_cycle": [160.0] * n,
              "euler_euler_depth2_perms": [16] * n})
    # never read: a step cut short, and a disturbed one
    _csv(run / "sweep1" / "radix" / "heavy" / "20261201_000000_incomplete_20261202_000000",
         {"matrix_index": [0], "heavy_4_time": [99.0], "heavy_4_cycle": [1.0], "heavy_4_perms": [1]})
    _csv(run / "sweep1" / "baseline" / "heavy" / "20261201_000001_disturbed_20261202_000000",
         {"matrix_index": [0], "bvn_runtime": [99.0], "bvn_cycle": [1.0], "bvn_perms": [1]})
    return run


def test_setups_means_over_common_rows_after_warmup(fake_run):
    rows = {r["setup"]: r for r in run_numbers.setups(fake_run)}
    assert set(rows) == {"Radix 4 · GW Dynamic", "Unsplit · GW Dynamic",
                         "Euler depth 1 · GW Dynamic", "Euler depth 2 (euler) · GW Dynamic"}
    r = rows["Radix 4 · GW Dynamic"]
    assert r["sweeps"] == 2 and r["matrices"] == 2
    assert r["time_ms"] == pytest.approx(20.0)                 # (10 + 30) / 2 ms
    assert r["time_spread_pct"] == pytest.approx(100.0)        # (30 - 10) / 20
    assert r["cycle"] == pytest.approx(105.5)                  # rows 5 and 6
    assert r["perms"] == pytest.approx(15.5)
    assert len(r["sources"]) == 2 and all("incomplete" not in s for s in r["sources"])
    b = rows["Unsplit · GW Dynamic"]
    assert b["time_ms"] == pytest.approx(40.0) and b["cycle"] == 200.0 and b["perms"] == 20
    assert rows["Euler depth 2 (euler) · GW Dynamic"]["method"] == "euler"
    assert rows["Euler depth 1 · GW Dynamic"]["param"] == 1


def test_unsplit_from_the_baseline_step_only(fake_run):
    """The Euler step also times the unsplit run (euler_bvn); the baseline step's numbers win."""
    b = {r["setup"]: r for r in run_numbers.setups(fake_run)}["Unsplit · GW Dynamic"]
    assert b["sweeps"] == 2 and all("/baseline/" in s for s in b["sources"])


def test_unsplit_from_the_euler_step_when_there_is_no_baseline(fake_run):
    import shutil
    for s in (1, 2):
        shutil.rmtree(fake_run / f"sweep{s}" / "baseline")
    b = {r["setup"]: r for r in run_numbers.setups(fake_run)}["Unsplit · GW Dynamic"]
    assert b["perms"] == 21 and all("/euler/" in s for s in b["sources"])


def test_one_sweep_has_no_spread(fake_run, tmp_path):
    import shutil
    shutil.rmtree(fake_run / "sweep2")
    r = {r["setup"]: r for r in run_numbers.setups(fake_run)}["Radix 4 · GW Dynamic"]
    assert r["sweeps"] == 1 and r["time_spread_pct"] is None and r["matrices"] == 3


def test_export_csv(fake_run, tmp_path):
    out = run_numbers.export_csv(run_numbers.setups(fake_run), tmp_path / "n.csv")
    d = pd.read_csv(out)
    assert list(d.columns)[:3] == ["setup", "sweeps", "matrices"] and len(d) == 4


def test_a_run_without_the_campaign_layout(tmp_path):
    """run/<name>/<time>/results_stats.csv straight from main.py: the engine from the column names."""
    _csv(tmp_path / "old" / "20261101_000000", {"matrix_index": list(range(7)),
         "bvn_perms": [0] * 7, "bvn_cycle": [None] * 7, "wfa_2_time": [0.001] * 7,
         "wfa_2_cycle": [9.0] * 7, "wfa_2_perms": [3] * 7})
    rows = run_numbers.setups(tmp_path / "old")
    assert [r["setup"] for r in rows] == ["Radix 2 · WFA"] and rows[0]["time_ms"] == pytest.approx(1.0)


def test_compare_chart_one_series_per_run(fake_run):
    from src.ui.numbers_ui import chart_options
    rows = run_numbers.setups(fake_run)
    o = chart_options({"a": rows, "b": rows[:1]}, "time_ms", "perms", True, False)
    assert [s["name"] for s in o["series"]] == ["a", "b"]
    assert o["xAxis"]["type"] == "log" and o["yAxis"]["type"] == "value"
    assert o["series"][1]["data"] == [[rows[0]["time_ms"], rows[0]["perms"], rows[0]["setup"]]]


def test_a_short_run_keeps_every_matrix_and_says_so(tmp_path):
    # 5 matrices or fewer: Numbers averages all of them, but the paper's figure scripts drop the
    # first 5 and draw nothing, so the Figures view warns (QA, 2026-12-10)
    run = tmp_path / "short"
    _csv(run / "sweep1" / "radix" / "heavy" / "20261201_000000",
         {"matrix_index": [0, 1, 2], "bvn_perms": [0] * 3, "bvn_cycle": [None] * 3,
          "heavy_4_time": [0.01] * 3, "heavy_4_cycle": [100.0] * 3, "heavy_4_perms": [10] * 3})
    r = run_numbers.setups(run)[0]
    assert r["matrices"] == 3 and r["warmup_left_out"] is False
    assert run_numbers.too_short_for_figures(run)


def test_a_long_run_leaves_the_warmup_out(fake_run):
    assert all(r["warmup_left_out"] for r in run_numbers.setups(fake_run))
    assert not run_numbers.too_short_for_figures(fake_run)
