"""The files a running campaign keeps in its folder, and how the UI reads them.

campaign_status.json  written by the launcher (atomically) at every change and every 15 s heartbeat
steps_done.txt        one finished step label per line; a relaunch skips them
resources.csv         the launcher's CPU and memory samples (resources.py)
PAUSE                 written by the UI: the launcher stops after the current step
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from pathlib import Path

import psutil

STATUS = "campaign_status.json"
DONE = "steps_done.txt"
PAUSE = "PAUSE"
HEARTBEAT_MAX_AGE = 60.0
_PROGRESS = re.compile(r"Progress: (\d+)/(\d+) matrices")


def write_json_atomic(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    for _ in range(20):                       # Windows: a reader may hold the file for a moment
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    os.replace(tmp, path)


def read_status(folder) -> dict | None:
    try:
        return json.loads((Path(folder) / STATUS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def is_alive(st: dict) -> bool:
    """The launcher that wrote `st` still runs: same PID and start time, and a recent heartbeat."""
    try:
        p = psutil.Process(int(st["pid"]))
        if abs(p.create_time() - float(st["create_time"])) > 1.0:
            return False                      # the PID was reused by another program
        return time.time() - float(st["heartbeat"]) < HEARTBEAT_MAX_AGE
    except (KeyError, TypeError, ValueError, psutil.Error):
        return False


def find_campaigns(run_root) -> list[tuple[Path, dict]]:
    root = Path(run_root)
    found = []
    for pattern in (f"*/{STATUS}", f"*/*/{STATUS}"):
        for f in root.glob(pattern):
            st = read_status(f.parent)
            if st is not None:
                found.append((f.parent, st))
    return found


def steps_done(folder) -> list[str]:
    try:
        return [l.strip() for l in (Path(folder) / DONE).read_text(encoding="utf-8").splitlines() if l.strip()]
    except OSError:
        return []


def step_progress(log_path) -> tuple[int, int] | None:
    """The last `Progress: i/n matrices` line main.py logged (every 5% of the matrices)."""
    try:
        with open(log_path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 65536))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return None
    hits = _PROGRESS.findall(text)
    return (int(hits[-1][0]), int(hits[-1][1])) if hits else None


def run_log(out_dir) -> Path | None:
    """main.py's own log (unwrapped, with the Progress lines): the newest <out>/<stamp>/log.txt."""
    if not out_dir:
        return None
    logs = sorted(Path(out_dir).glob("*/log.txt"), key=lambda p: p.stat().st_mtime)
    return logs[-1] if logs else None


def tail(path, lines: int = 20) -> list[str]:
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 16384))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    return text.splitlines()[-lines:]


def folder_in_use(folder) -> bool:
    """True if `folder` holds anything: an earlier campaign (or a queued one) already uses this name.

    A new campaign must not start there, because the launcher skips every step listed in the
    earlier campaign's steps_done.txt. Resuming a campaign (Runs) is the one case that should."""
    folder = Path(folder)
    return folder.is_dir() and any(folder.iterdir())


def free_name(run_dir, base: str) -> str:
    """`base`, or `base_2`, `base_3`, ...: the first name whose folder under `run_dir` is not in use."""
    name, i = base, 1
    while folder_in_use(Path(run_dir) / name):
        i += 1
        name = f"{base}_{i}"
    return name
