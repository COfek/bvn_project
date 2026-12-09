"""The campaign queue (src/campaign/queue.py): campaigns run one after another, in the order given."""
import pytest

from src.campaign import queue, status
from tests.test_campaign_launcher import fake, spec_at


@pytest.fixture
def qfile(tmp_path, monkeypatch):
    q = tmp_path / "q" / "queue.json"
    monkeypatch.setattr(queue, "QFILE", q)
    monkeypatch.setattr(queue, "POLL_S", 0.05)
    return q


def _spec(tmp_path, name, steps):
    root = tmp_path / name
    root.mkdir()
    return spec_at(root, [fake(root, s, code=c) for s, c in steps])


def test_add_move_remove(qfile, tmp_path):
    a = queue.add(_spec(tmp_path, "a", [("x", 0)]))
    b = queue.add(_spec(tmp_path, "b", [("x", 0)]))
    c = queue.add(_spec(tmp_path, "c", [("x", 0)]))
    assert [i["name"] for i in queue.items()] == ["t", "t", "t"]
    queue.move(c["id"], -1)
    assert [i["id"] for i in queue.items()] == [a["id"], c["id"], b["id"]]
    queue.move(a["id"], -1)                                  # already first: no change
    assert queue.items()[0]["id"] == a["id"]
    queue.remove(c["id"])
    assert [i["id"] for i in queue.items()] == [a["id"], b["id"]]


def test_runs_in_order_and_goes_on_after_a_failure(qfile, tmp_path):
    a = _spec(tmp_path, "a", [("x", 0)])
    bad = _spec(tmp_path, "bad", [("y", 2)])
    c = _spec(tmp_path, "c", [("z", 0)])
    for p in (a, bad, c):
        queue.add(p)
    assert queue.run_queue() == 0
    assert [i["state"] for i in queue.items()] == ["done", "failed", "done"]
    assert status.steps_done(tmp_path / "c") == ["z"]
    starts = [i["started"] for i in queue.items()]
    assert starts == sorted(starts)                           # one after another
    assert queue.read()["runner"]["state"] == "idle"


def test_stop_after_the_current_campaign(qfile, tmp_path, monkeypatch):
    for n in ("a", "b"):
        queue.add(_spec(tmp_path, n, [("x", 0)]))
    real = queue._run_one

    def first_then_stop(item):
        code = real(item)
        queue.stop_after_current()
        return code
    monkeypatch.setattr(queue, "_run_one", first_then_stop)
    queue.run_queue()
    assert [i["state"] for i in queue.items()] == ["done", "pending"]
    assert queue.read()["runner"]["state"] == "idle"


def test_a_paused_campaign_stops_the_queue(qfile, tmp_path):
    a = _spec(tmp_path, "a", [("x", 0)])
    (tmp_path / "a" / status.PAUSE).write_text("", encoding="utf-8")
    queue.add(a)
    queue.add(_spec(tmp_path, "b", [("x", 0)]))
    queue.run_queue()
    assert [i["state"] for i in queue.items()] == ["paused", "pending"]


def test_only_pending_items_change(qfile, tmp_path):
    a = queue.add(_spec(tmp_path, "a", [("x", 0)]))
    queue.run_queue()
    queue.remove(a["id"])
    queue.move(a["id"], 1)
    assert queue.items()[0]["state"] == "done"
    queue.clear_finished()
    assert queue.items() == []


def test_a_second_runner_does_not_start(qfile, tmp_path, monkeypatch):
    queue.add(_spec(tmp_path, "a", [("x", 0)]))
    monkeypatch.setattr(queue, "runner_alive", lambda q=None: True)
    assert queue.run_queue() == 2
    assert queue.items()[0]["state"] == "pending"
