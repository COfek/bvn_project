# BvN Lab: five features, implementation plan

> For agentic workers: executed inline (superpowers:executing-plans), Ofek 2026-12-10: "implement all
> those features proceed without asking questions".

**Goal:** add to BvN Lab (1) the algorithm demonstrations, (2) compare runs, (3) numbers per run,
(4) a notice when a campaign ends, (5) a queue of campaigns.

**Spec:** demonstrations: `docs/superpowers/specs/2026-12-09-algorithm-demos-design.md` (approved
2026-12-10 by "implement all those features"). The other four: the five-point list given to Ofek on
2026-12-10, one line each, written out below.

## Global constraints

- No change to `src/algorithms/`, `src/runner.py`, `main.py` or any timing or measurement code.
- Never start a timed campaign from the code or the tests; the queue starts only on Ofek's button.
- Every number shown comes from a `results_stats.csv`, and the table says which.
- Run everything with `../../../.venv/Scripts/python.exe` from the worktree; tests `pytest -q -k "not visual"`.

## Review focus

1. A run whose sweeps hold different numbers of matrices: means must use the common first rows, as
   `campaign_data._mean_over_sweeps` does.
2. `_incomplete_` and `_disturbed_` folders must never be read.
3. The queue file edited by the UI while the queue runner reads it.
4. A typed demo matrix that is not k-regular, or k odd on the Euler page: refused with a message.
5. Ties in the GW sorts: the demo mirror must break them as the kernel does.

## Tasks

1. **Numbers per run** (`src/ui/run_numbers.py`, test `tests/test_ui_run_numbers.py`).
   `setups(run_dir) -> list[dict]` with keys `setup, kind, engine, param, method, sweeps, matrices,
   time_ms, time_spread_pct, cycle, perms, sources`. Means after the first `WARMUP = 5` matrices
   (the paper's), over the first rows common to all sweeps. Runs → **Numbers** dialog: sortable
   table, Export CSV to `figures_ui/runs/<name>/numbers.csv`.
2. **Compare runs** (Runs → **Compare runs**): choose runs, x and y among time, cycle length and N,
   log axes; an ECharts scatter, one series per run, a label per setup; the data from task 1.
3. **Notice when a campaign ends** (`src/campaign/notify.py`): the launcher shows a Windows toast at
   the end (done / failed / paused), best effort, never fails the campaign; the UI also shows a
   notification when a campaign it watched stops running.
4. **Queue** (`src/campaign/queue.py`, file `.bvn_lab/queue.json`, gitignored): New campaign → **Add to
   queue**; a Queue card in Runs (order, remove, start, stop after the current campaign). The queue
   runner is its own detached process, starts each campaign's launcher and waits for it; each
   campaign keeps its own idle check.
5. **Demonstrations** (`src/demos/`, `gallery/demo_euler.html`, `gallery/demo_engines.html`, routes
   `/api/demo/euler`, `/api/demo/engine`): Python mirrors that record every step; tests require the
   mirrors to give the kernels' results on many matrices, ties included.
