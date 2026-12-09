"""The campaign launcher, run in-process on steps that only sleep and print."""
import datetime as dt
import sys

import pytest

from src.campaign import launcher, status
from src.campaign.spec import CampaignSpec, Step


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(launcher, "SAMPLE_S", 0.05)


def fake(root, label, secs=0.1, code=0, marker=None):
    argv = ["-m", "src.campaign._fake_step", str(secs), str(code)] + ([str(marker)] if marker else [])
    return Step(label, argv, f"{root}/logs/{label}.log", out=f"{root}/out_{label}", timed=False,
                meta={"kind": "baseline", "engine": "heavy"})


def spec_at(tmp_path, steps, **kw):
    spec = CampaignSpec("t", str(tmp_path), steps, **kw)
    p = tmp_path / "campaign_spec.json"
    spec.to_json(p)
    return p


def test_runs_all_then_skips_on_relaunch(tmp_path):
    p = spec_at(tmp_path, [fake(tmp_path, "a"), fake(tmp_path, "b")])
    assert launcher.run_campaign(str(p)) == 0
    assert status.steps_done(tmp_path) == ["a", "b"]
    st = status.read_status(tmp_path)
    assert st["state"] == "done" and st["steps_done"] == 2 and st["steps_total"] == 2
    assert "Progress: 1/2" in (tmp_path / "logs" / "a.log").read_text()
    assert (tmp_path / "resources.csv").exists()
    mtime = (tmp_path / "logs" / "a.log").stat().st_mtime
    assert launcher.run_campaign(str(p)) == 0
    assert (tmp_path / "logs" / "a.log").stat().st_mtime == mtime


def test_failing_step_retried_then_failed(tmp_path):
    marker = tmp_path / "flaky"
    p = spec_at(tmp_path, [fake(tmp_path, "flaky", code=3, marker=marker), fake(tmp_path, "bad", code=2)])
    assert launcher.run_campaign(str(p)) == 1
    st = status.read_status(tmp_path)
    assert status.steps_done(tmp_path) == ["flaky"]          # failed once, passed on the retry
    assert st["state"] == "failed" and [f.split(" ")[0] for f in st["failed"]] == ["bad"]


def test_pause_stops_after_current_step(tmp_path):
    p = spec_at(tmp_path, [fake(tmp_path, "a"), fake(tmp_path, "b")])
    (tmp_path / status.PAUSE).write_text("", encoding="utf-8")
    assert launcher.run_campaign(str(p)) == 0
    assert status.read_status(tmp_path)["state"] == "paused" and status.steps_done(tmp_path) == []
    assert launcher.run_campaign(str(p), resume=True) == 0    # resume clears PAUSE
    assert status.steps_done(tmp_path) == ["a", "b"]


def test_leftover_output_is_kept_not_deleted(tmp_path):
    p = spec_at(tmp_path, [fake(tmp_path, "a")])
    (tmp_path / "out_a").mkdir()
    (tmp_path / "out_a" / "half.csv").write_text("x", encoding="utf-8")
    assert launcher.run_campaign(str(p)) == 0
    kept = [d for d in tmp_path.iterdir() if d.name.startswith("out_a_incomplete_")]
    assert len(kept) == 1 and (kept[0] / "half.csv").exists()


def test_window():
    at = lambda h, m: dt.datetime(2026, 12, 9, h, m)
    assert launcher.in_window(None, at(14, 0))
    assert launcher.in_window(("03:00", "08:45"), at(3, 0)) and not launcher.in_window(("03:00", "08:45"), at(9, 0))
    assert launcher.in_window(("22:00", "06:00"), at(23, 30)) and launcher.in_window(("22:00", "06:00"), at(5, 0))


def test_heartbeat_during_a_long_call(tmp_path):
    import time as _t
    p = spec_at(tmp_path, [fake(tmp_path, "a")])
    r = launcher._Run(CampaignSpec.from_json(p), p)
    r.save()
    before = status.read_status(tmp_path)["heartbeat"]
    code = r.call([sys.executable, "-c", "import time; time.sleep(0.4)"], None)
    assert code == 0 and status.read_status(tmp_path)["heartbeat"] > before + 0.2
