"""CPU and memory samples, and the share of the CPU that other programs take from a run.

"Other programs" is everything except the launcher and its children, as a share of the whole
machine: the same quantity as OthersPercent in experiments/run_euler_1000.ps1, measured here from
the machine's busy CPU time minus the run's own CPU time, so one sample needs no scan of every
process. The idle rule of the campaigns uses it: a timed step starts only when others are below
START_MAX over a minute, and a step whose samples average above MEAN_MAX, or have one above PEAK_MAX,
was disturbed.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import psutil

START_MAX, MEAN_MAX, PEAK_MAX = 3.0, 3.0, 15.0
SAMPLE_S = 15.0
FIELDS = ["t", "cpu_total", "cpu_others", "mem_used_gb", "mem_total_gb"]


def _busy_seconds() -> float:
    t = psutil.cpu_times()
    return sum(t) - t.idle - getattr(t, "iowait", 0.0)


class OthersSampler:
    def __init__(self, tree_root_pid: int | None):
        self.root = tree_root_pid
        self.cores = psutil.cpu_count() or 1
        self._last = None

    def _tree_seconds(self) -> float:
        if self.root is None:
            return 0.0
        total = 0.0
        try:
            root = psutil.Process(self.root)
            procs = [root, *root.children(recursive=True)]
        except psutil.Error:
            return 0.0
        for p in procs:
            try:
                c = p.cpu_times()
                total += c.user + c.system
            except psutil.Error:
                pass
        return total

    def sample(self) -> dict:
        now, busy, tree = time.time(), _busy_seconds(), self._tree_seconds()
        vm = psutil.virtual_memory()
        row = {"t": now, "cpu_total": 0.0, "cpu_others": 0.0,
               "mem_used_gb": (vm.total - vm.available) / 2**30, "mem_total_gb": vm.total / 2**30}
        if self._last is not None:
            dt = max(now - self._last[0], 1e-6) * self.cores
            d_busy = max(busy - self._last[1], 0.0)
            d_tree = max(tree - self._last[2], 0.0)   # a child that ended drops out: clamp below
            row["cpu_total"] = min(100.0, 100.0 * d_busy / dt)
            row["cpu_others"] = min(100.0, max(0.0, 100.0 * (d_busy - min(d_tree, d_busy)) / dt))
        self._last = (now, busy, tree)
        return row

    def top_others(self, k: int = 3) -> list[tuple[str, float]]:
        """The k programs outside the run using the most CPU right now (blocks ~0.2 s)."""
        skip = set()
        if self.root is not None:
            try:
                r = psutil.Process(self.root)
                skip = {r.pid, *(c.pid for c in r.children(recursive=True))}
            except psutil.Error:
                pass
        procs = []
        for p in psutil.process_iter(["name"]):
            if p.pid in skip or p.pid == 0:
                continue
            try:
                p.cpu_percent(None)
                procs.append(p)
            except psutil.Error:
                pass
        time.sleep(0.2)
        use = []
        for p in procs:
            try:
                use.append((p.info["name"] or str(p.pid), p.cpu_percent(None) / self.cores))
            except psutil.Error:
                pass
        return sorted(use, key=lambda x: -x[1])[:k]


def append_resources(folder, row: dict) -> None:
    path = Path(folder) / "resources.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def read_resources(folder, last_s: float = 600.0) -> list[dict]:
    path = Path(folder) / "resources.csv"
    cutoff = time.time() - last_s
    try:
        with open(path, newline="", encoding="utf-8") as f:
            rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    except (OSError, ValueError):
        return []
    return [r for r in rows if r["t"] >= cutoff]


def disturbed(samples: list[float]) -> bool:
    return bool(samples) and (sum(samples) / len(samples) > MEAN_MAX or max(samples) > PEAK_MAX)
