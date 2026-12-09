"""Runs a campaign's steps one after another, in the background, and reports through files.

    python -m src.campaign <spec.json>             run in this terminal
    python -m src.campaign --start <spec.json>     start it detached and return (what the UI does)
    python -m src.campaign --resume <spec.json>    start it detached, clearing a pause

A Python port of what experiments/run_euler_1000.ps1 and run_fast_engines_2026_12.ps1 do, so it runs
on any system: finished steps (steps_done.txt) are skipped, a failed step is tried once more, the
machine is kept awake, and with idle_check a timed step starts only inside the campaign's time window
and once other programs use under 3% of the CPU over a minute; a step whose samples show other
programs above 3% on average, or above 15% once, was disturbed: its folder is renamed
<out>_disturbed_<time> (kept, never merged) and the step runs again at the end of the queue.
"""
from __future__ import annotations

import datetime as dt
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

from src.campaign import notify, resources, status
from src.campaign.spec import CampaignSpec, Step, step_title

REPO = Path(__file__).resolve().parents[2]
SAMPLE_S = resources.SAMPLE_S
IDLE_PROBE_S = 60.0
WAIT_RETRY_S = 240.0


def in_window(window, now: dt.datetime | None = None) -> bool:
    if not window:
        return True
    now = now or dt.datetime.now()
    f, u = (dt.time.fromisoformat(x) for x in window)
    t = now.time()
    return f <= t <= u if f <= u else (t >= f or t <= u)


def _stamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def _keep_awake() -> None:
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        except Exception:
            pass


class _Run:
    def __init__(self, spec: CampaignSpec, spec_path: Path):
        self.spec = spec
        self.root = (REPO / spec.root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        me = psutil.Process(os.getpid())
        self.sampler = resources.OthersSampler(me.pid)
        self.st = {
            "name": spec.name, "spec": str(spec_path), "description": spec.description,
            "state": "running", "pid": me.pid, "create_time": me.create_time(),
            "started": time.time(), "heartbeat": time.time(), "steps_total": len(spec.steps),
            "steps_done": 0, "current_label": None, "current_title": None, "current_log": None,
            "step_started": None, "durations": [], "failed": [], "disturbed": [],
            "idle_check": spec.idle_check, "note": "",
        }

    def save(self, **kw) -> None:
        self.st.update(kw, heartbeat=time.time())
        status.write_json_atomic(self.root / status.STATUS, self.st)

    def log(self, msg: str) -> None:
        line = f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        print(line, flush=True)
        with open(self.root / "campaign.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def sample(self) -> dict:
        row = self.sampler.sample()
        resources.append_resources(self.root, row)
        return row

    def wait_until_free(self) -> None:
        """Inside the window, and other programs under START_MAX over IDLE_PROBE_S."""
        while True:
            if not in_window(self.spec.window):
                self.save(state="waiting", note=f"waiting for the time window {self.spec.window[0]}-{self.spec.window[1]}")
                self._sleep(WAIT_RETRY_S)
                continue
            self.sample()
            others = []
            t_end = time.time() + IDLE_PROBE_S
            while time.time() < t_end:
                self._sleep(min(SAMPLE_S, max(0.0, t_end - time.time())))
                others.append(self.sample()["cpu_others"])
            mean = sum(others) / max(len(others), 1)
            if mean < resources.START_MAX:
                self.save(state="running", note="")
                return
            self.log(f"waiting: other programs at {mean:.1f}% of the CPU")
            self.save(state="waiting", note=f"waiting: other programs at {mean:.1f}% of the CPU")
            self._sleep(WAIT_RETRY_S)

    def _sleep(self, secs: float) -> None:
        end = time.time() + secs
        while time.time() < end:
            time.sleep(min(SAMPLE_S, max(0.0, end - time.time())))
            self.save()

    def run_step(self, step: Step) -> tuple[int, list[float]]:
        out = REPO / step.out if step.out else None
        if out is not None and out.exists():               # cut short last time: keep it, out of the way
            out.rename(out.with_name(f"{out.name}_incomplete_{_stamp()}"))
        log = REPO / step.log
        log.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, **step.env, "PYTHONUNBUFFERED": "1"}
        self.save(state="running", current_label=step.label, current_title=step_title(step),
                  current_log=str(log), current_out=str(out) if out else None, step_started=time.time(), note="")
        self.log(f"{step.label}  starting")
        others: list[float] = []
        self.sample()
        code = self.call([sys.executable, *step.argv], log, env=env, others=others)
        return code, others

    def call(self, args: list[str], log, env=None, others: list[float] | None = None) -> int:
        """Run a child process, sampling resources and keeping the heartbeat every SAMPLE_S."""
        fh = open(log, "ab") if log else subprocess.DEVNULL
        try:
            proc = subprocess.Popen(args, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)
            while True:
                try:
                    proc.wait(timeout=SAMPLE_S)
                    break
                except subprocess.TimeoutExpired:
                    row = self.sample()
                    if others is not None:
                        others.append(row["cpu_others"])
                    self.save()
        finally:
            if log:
                fh.close()
        return proc.returncode

    def run(self, resume: bool) -> int:
        _keep_awake()
        if resume:
            (self.root / status.PAUSE).unlink(missing_ok=True)
        done = set(status.steps_done(self.root))
        queue = [s for s in self.spec.steps if s.label not in done]
        self.save(steps_done=len(self.spec.steps) - len(queue))
        self.log(f"launcher started: {len(queue)} of {len(self.spec.steps)} steps to run")
        tries: dict[str, int] = {}
        while queue:
            if (self.root / status.PAUSE).exists():
                self.log("paused")
                self.save(state="paused", current_label=None, current_title=None)
                notify.toast(f"Campaign {self.spec.name} paused",
                             f"{self.st['steps_done']} of {len(self.spec.steps)} steps done; resume it in BvN Lab (Runs)")
                return 0
            step = queue.pop(0)
            if self.spec.idle_check and step.timed:
                self.wait_until_free()
            t0 = time.time()
            code, others = self.run_step(step)
            secs = time.time() - t0
            if code == 0 and self.spec.idle_check and step.timed and resources.disturbed(others):
                mean = sum(others) / len(others)
                self.log(f"{step.label}  disturbed (others mean {mean:.1f}%, peak {max(others):.1f}%): runs again later")
                if step.out and (REPO / step.out).exists():
                    p = REPO / step.out
                    p.rename(p.with_name(f"{p.name}_disturbed_{_stamp()}"))
                self.st["disturbed"].append(step.label)
                queue.append(step)
                continue
            if code == 0:
                with open(self.root / status.DONE, "a", encoding="utf-8") as f:
                    f.write(step.label + "\n")
                self.st["durations"].append({"label": step.label, "seconds": secs})
                self.log(f"{step.label}  done in {secs / 60:.1f} min")
                self.save(steps_done=self.st["steps_done"] + 1)
                continue
            tries[step.label] = tries.get(step.label, 0) + 1
            self.log(f"{step.label}  failed with exit {code} (try {tries[step.label]})")
            if tries[step.label] <= self.spec.retries:
                queue.insert(0, step)
            else:
                self.st["failed"].append(f"{step.label} (exit {code}, log {step.log})")
                self.save()
        state = "failed" if self.st["failed"] else "done"
        self.log(f"campaign {state}")
        self.save(state=state, current_label=None, current_title=None, note="")
        failed = ", ".join(f.split(" ")[0] for f in self.st["failed"])
        notify.toast(f"Campaign {self.spec.name} {state}",
                     f"{self.st['steps_done']} of {len(self.spec.steps)} steps done" + (f"; failed: {failed}" if failed else ""))
        return 1 if self.st["failed"] else 0


def run_campaign(spec_path: str, resume: bool = False) -> int:
    path = Path(spec_path).resolve()
    return _Run(CampaignSpec.from_json(path), path).run(resume)


def start_detached(spec_path, resume: bool = False) -> int:
    """Start the launcher as its own process, independent of the caller; returns its PID."""
    spec = CampaignSpec.from_json(spec_path)
    root = (REPO / spec.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    args = [sys.executable, "-m", "src.campaign", str(Path(spec_path).resolve())] + (["--resume"] if resume else [])
    out = open(root / "launcher.log", "ab")
    kw = {}
    if sys.platform == "win32":
        kw["creationflags"] = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                               | subprocess.CREATE_NO_WINDOW)
    else:
        kw["start_new_session"] = True
    p = subprocess.Popen(args, cwd=REPO, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **kw)
    out.close()
    return p.pid


def stop(folder) -> None:
    """End a campaign's launcher and its running step; the step's folder is kept as it is."""
    folder = Path(folder)
    st = status.read_status(folder)
    if st and status.is_alive(st):
        root = psutil.Process(int(st["pid"]))
        for p in [*root.children(recursive=True), root]:
            try:
                p.kill()
            except psutil.Error:
                pass
        psutil.wait_procs([root], timeout=5)
        st.update(state="stopped", note=f"stopped during {st.get('current_label')}", heartbeat=time.time())
        status.write_json_atomic(folder / status.STATUS, st)


def pause(folder) -> None:
    (Path(folder) / status.PAUSE).write_text("pause after the current step\n", encoding="utf-8")
