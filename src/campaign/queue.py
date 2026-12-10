"""A queue of campaigns, run one after another.

    python -m src.campaign --queue           run the queue in this terminal
    (BvN Lab: New campaign -> Add to queue, then Runs -> Queue -> Start queue)

The queue is the file .bvn_lab/queue.json. The queue runner is a process of its own: it takes the
first pending campaign, runs its launcher (python -m src.campaign <spec>) and waits for it, then
takes the next. Each campaign keeps its own settings, its idle check included. A failed campaign
does not stop the queue; a paused or stopped one does (it stays in the list, marked so). "Stop after
the current campaign" lets the running one finish and starts no other.
"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import psutil

from src.campaign import status
from src.campaign.spec import CampaignSpec

REPO = Path(__file__).resolve().parents[2]
QFILE = REPO / ".bvn_lab" / "queue.json"
POLL_S = 2.0
LOCK_STALE_S = 10.0


@contextlib.contextmanager
def _locked():
    """Every read-modify-write of the queue file holds this lock (the UI and the runner both write)."""
    lock = QFILE.with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > LOCK_STALE_S:     # left by a killed process
                    lock.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            if time.time() - t0 > 3 * LOCK_STALE_S:
                raise TimeoutError(f"the queue file is locked: {lock}")
            time.sleep(0.02)
    try:
        yield
    finally:
        os.close(fd)
        lock.unlink(missing_ok=True)


def read() -> dict:
    try:
        q = json.loads(QFILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        q = {}
    q.setdefault("items", [])
    q.setdefault("runner", {"state": "idle"})
    return q


def _write(q: dict) -> None:
    QFILE.parent.mkdir(parents=True, exist_ok=True)
    status.write_json_atomic(QFILE, q)


def items() -> list[dict]:
    return read()["items"]


def add(spec_path) -> dict:
    spec_path = Path(spec_path).resolve()
    spec = CampaignSpec.from_json(spec_path)
    item = {"id": uuid.uuid4().hex[:8], "spec": str(spec_path), "name": spec.name, "root": spec.root,
            "steps": len(spec.steps), "timed": spec.idle_check, "state": "pending",
            "added": time.time(), "started": None, "ended": None}
    with _locked():
        q = read()
        q["items"].append(item)
        _write(q)
    return item


def remove(item_id: str) -> None:
    with _locked():
        q = read()
        gone = [i for i in q["items"] if i["id"] == item_id and i["state"] == "pending"]
        q["items"] = [i for i in q["items"] if i not in gone]
        _write(q)
    for i in gone:                     # never ran: its folder holds only the spec the UI wrote, so free the name
        spec = Path(i["spec"])
        if spec.parent.is_dir() and [f.name for f in spec.parent.iterdir()] == [spec.name]:
            spec.unlink()
            spec.parent.rmdir()


def move(item_id: str, delta: int) -> None:
    """Move a pending campaign up (delta -1) or down (+1) among the pending ones."""
    with _locked():
        q = read()
        pend = [k for k, i in enumerate(q["items"]) if i["state"] == "pending"]
        at = next((k for k in pend if q["items"][k]["id"] == item_id), None)
        if at is not None:
            j = pend.index(at) + delta
            if 0 <= j < len(pend):
                other = pend[j]
                q["items"][at], q["items"][other] = q["items"][other], q["items"][at]
                _write(q)


def clear_finished() -> None:
    with _locked():
        q = read()
        q["items"] = [i for i in q["items"] if i["state"] in ("pending", "running")]
        _write(q)


def runner_alive(q: dict | None = None) -> bool:
    r = (q or read())["runner"]
    if r.get("state") not in ("running", "stopping") or not r.get("pid"):
        return False
    try:
        return abs(psutil.Process(int(r["pid"])).create_time() - float(r["create_time"])) < 1.0
    except (psutil.Error, ValueError, KeyError, TypeError):
        return False


def stop_after_current() -> None:
    with _locked():
        q = read()
        if q["runner"].get("state") == "running":
            q["runner"]["state"] = "stopping"
            _write(q)


def _run_one(item: dict) -> int:
    """Run one campaign's launcher and wait for it."""
    return subprocess.call([sys.executable, "-m", "src.campaign", item["spec"]], cwd=REPO,
                           stdin=subprocess.DEVNULL)


def run_queue() -> int:
    """Run pending campaigns until none is left or the queue is told to stop. 2 if a runner is already on."""
    me = psutil.Process(os.getpid())
    with _locked():
        q = read()
        if runner_alive(q):
            return 2
        q["runner"] = {"state": "running", "pid": me.pid, "create_time": me.create_time(), "started": time.time()}
        _write(q)
    try:
        while True:
            with _locked():
                q = read()
                if q["runner"].get("state") == "stopping":
                    break
                item = next((i for i in q["items"] if i["state"] == "pending"), None)
                if item is None:
                    break
                item.update(state="running", started=time.time())
                _write(q)
            code = _run_one(item)
            st = status.read_status((REPO / item["root"]).resolve()) or {}
            end = st.get("state") if st.get("state") in ("paused", "stopped") else ("done" if code == 0 else "failed")
            with _locked():
                q = read()
                for i in q["items"]:
                    if i["id"] == item["id"]:
                        i.update(state=end, ended=time.time(), exit=code)
                _write(q)
            if end in ("paused", "stopped"):
                break
            time.sleep(POLL_S)
    finally:
        with _locked():
            q = read()
            q["runner"]["state"] = "idle"
            _write(q)
    return 0


def start_detached() -> int:
    """Start the queue runner as its own process (what the UI does); returns its PID."""
    QFILE.parent.mkdir(parents=True, exist_ok=True)
    out = open(QFILE.with_name("queue.log"), "ab")
    kw = {}
    if sys.platform == "win32":
        kw["creationflags"] = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                               | subprocess.CREATE_NO_WINDOW)
    else:
        kw["start_new_session"] = True
    p = subprocess.Popen([sys.executable, "-m", "src.campaign", "--queue"], cwd=REPO, stdout=out,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **kw)
    out.close()
    return p.pid
