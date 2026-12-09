"""Campaign specs: the steps a campaign runs, built like experiments/run_fast_engines_2026_12.ps1."""
from pathlib import Path

from src.campaign.spec import CampaignSpec, build_spec, load_preset, preset_names, steps_summary

FAST = dict(engines=["heavy", "heavy_static", "wwfa"], radix_bases=[2, 4, 8, 16], baseline=True,
            euler_depths=[1, 2, 3, 4], samples=1000, euler_block=200)


def test_fast_engines_layout():
    spec = build_spec("fast", "run/x", **FAST)
    labels = [s.label for s in spec.steps]
    assert len(spec.steps) == 3 + 3 + 3 * 5 + 1 and labels[-1] == "euler merge"
    assert labels[:3] == ["radix heavy", "radix heavy_static", "radix wwfa"]
    assert "baseline wwfa" in labels and "euler heavy block 800" in labels
    last = next(s for s in spec.steps if s.label == "euler heavy block 800")
    a = last.argv
    assert a[0] == "main.py"
    assert a[a.index("-s") + 1] == "200" and a[a.index("--random-seed") + 1] == "842"
    assert a[a.index("--euler-depths") + 1: a.index("--euler-depths") + 5] == ["1", "2", "3", "4"]
    assert last.out == "run/x/sweep1/euler/heavy/block_800"
    radix = spec.steps[0].argv
    assert radix[radix.index("--engine") + 1] == "heavy" and "--no-plot" in radix
    assert radix[radix.index("--radix-bases") + 1: radix.index("--radix-bases") + 5] == ["2", "4", "8", "16"]
    base = next(s for s in spec.steps if s.label == "baseline heavy").argv
    assert base[base.index("--engine") + 1] == "heavy_bvn"
    assert base[base.index("--radix-bases") + 1] == "-o"          # empty list: no Radix


def test_hungarian_code_names_and_sweeps():
    spec = build_spec("h", "run/h", engines=["maximum"], radix_bases=[16], baseline=True,
                      euler_depths=[1], samples=20, sweeps=(1, 2))
    by = {s.label: s.argv for s in spec.steps}
    assert by["sweep1 radix maximum"][by["sweep1 radix maximum"].index("--engine") + 1] == "max"
    assert by["sweep2 baseline maximum"][by["sweep2 baseline maximum"].index("--engine") + 1] == "maximum_bvn"
    eul = by["sweep1 euler maximum"]
    assert eul[eul.index("--euler-leaf-engine") + 1] == "maximum"
    assert eul[eul.index("-s") + 1] == "20"                       # no blocks: one call
    assert any(s.out == "run/h/sweep2/radix/maximum" for s in spec.steps)


def test_round_trip(tmp_path: Path):
    spec = build_spec("r", "run/r", engines=["wfa"], radix_bases=[4], baseline=False,
                      euler_depths=[], samples=7, idle_check=True, window=("03:00", "08:45"))
    p = tmp_path / "s.json"
    spec.to_json(p)
    assert CampaignSpec.from_json(p) == spec


def test_presets_and_summary():
    names = preset_names()
    assert {"fast_engines_2026_12", "euler_1000_2026_11", "smoke"} <= set(names)
    fast = load_preset("fast_engines_2026_12")
    assert len([s for s in fast.steps if s.label.startswith(("radix", "baseline", "euler")) and s.label != "euler merge"]) == 21
    e1000 = load_preset("euler_1000_2026_11")
    assert e1000.idle_check and e1000.window == ("03:00", "08:45")
    assert len([s for s in e1000.steps if " block " in s.label]) == 3 * 4 * 20
    summary = steps_summary(load_preset("smoke"))
    assert "Radix 4 · GW Dynamic" in summary[0]
