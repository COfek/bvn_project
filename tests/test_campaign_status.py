"""Status files, liveness and resource sampling of the campaign launcher."""
import os
import time

import psutil

from src.campaign import resources, status


def test_atomic_write_and_bad_file(tmp_path):
    status.write_json_atomic(tmp_path / "campaign_status.json", {"state": "running", "x": 1})
    assert status.read_status(tmp_path)["x"] == 1
    (tmp_path / "campaign_status.json").write_text("{half", encoding="utf-8")
    assert status.read_status(tmp_path) is None
    assert status.read_status(tmp_path / "nowhere") is None


def test_alive():
    me = psutil.Process(os.getpid())
    st = {"pid": me.pid, "create_time": me.create_time(), "heartbeat": time.time()}
    assert status.is_alive(st)
    assert not status.is_alive({**st, "heartbeat": time.time() - 120})
    assert not status.is_alive({**st, "create_time": me.create_time() - 50})
    assert not status.is_alive({**st, "pid": 999999})
    assert not status.is_alive({})


def test_find_campaigns(tmp_path):
    status.write_json_atomic(tmp_path / "a" / "campaign_status.json", {"name": "a"})
    status.write_json_atomic(tmp_path / "g" / "b" / "campaign_status.json", {"name": "b"})
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "campaign_status.json").write_text("not json", encoding="utf-8")
    found = sorted(st["name"] for _, st in status.find_campaigns(tmp_path))
    assert found == ["a", "b"]


def test_step_progress(tmp_path):
    log = tmp_path / "x.log"
    assert status.step_progress(log) is None
    log.write_text("start\nINFO Progress: 3/20 matrices processed (15%)\nINFO Progress: 7/20 matrices "
                   "processed (35%)\nother line\n", encoding="utf-8")
    assert status.step_progress(log) == (7, 20)


def test_sampler_and_resources_csv(tmp_path):
    s = resources.OthersSampler(os.getpid())
    s.sample()
    time.sleep(0.3)
    row = s.sample()
    assert set(row) >= {"t", "cpu_total", "cpu_others", "mem_used_gb", "mem_total_gb"}
    assert 0 <= row["cpu_others"] <= 100 and 0 <= row["cpu_total"] <= 100
    assert 0 < row["mem_used_gb"] <= row["mem_total_gb"]
    resources.append_resources(tmp_path, row)
    resources.append_resources(tmp_path, {**row, "t": row["t"] - 5000})
    rows = resources.read_resources(tmp_path, last_s=600)
    assert len(rows) == 1 and abs(rows[0]["cpu_total"] - row["cpu_total"]) < 1e-6
    assert isinstance(s.top_others(3), list)


def test_run_log_is_the_newest(tmp_path):
    import os
    assert status.run_log(None) is None and status.run_log(tmp_path) is None
    for i, stamp in enumerate(("20260101_000000", "20260102_000000")):
        (tmp_path / stamp).mkdir()
        (tmp_path / stamp / "log.txt").write_text("x", encoding="utf-8")
        os.utime(tmp_path / stamp / "log.txt", (1000 + i, 1000 + i))
    assert status.run_log(tmp_path).parent.name == "20260102_000000"


def test_folder_in_use(tmp_path):
    # a new campaign must not start in the folder of an earlier one: the launcher would skip
    # every step whose label is in the earlier campaign's steps_done.txt (Ofek, 2026-12-10)
    root = tmp_path / "my_campaign"
    assert not status.folder_in_use(root)          # no folder
    root.mkdir()
    assert not status.folder_in_use(root)          # empty folder
    (root / status.DONE).write_text("radix heavy\n", encoding="utf-8")
    assert status.folder_in_use(root)


def test_free_name(tmp_path):
    # the New campaign form proposes a name no earlier campaign uses
    assert status.free_name(tmp_path, "my_campaign") == "my_campaign"
    (tmp_path / "my_campaign").mkdir()
    assert status.free_name(tmp_path, "my_campaign") == "my_campaign"          # empty folder: free
    (tmp_path / "my_campaign" / status.DONE).write_text("x\n", encoding="utf-8")
    assert status.free_name(tmp_path, "my_campaign") == "my_campaign_2"
    (tmp_path / "my_campaign_2").mkdir()
    (tmp_path / "my_campaign_2" / "campaign.log").write_text("", encoding="utf-8")
    assert status.free_name(tmp_path, "my_campaign") == "my_campaign_3"
