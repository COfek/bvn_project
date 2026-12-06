# BvN Lab: a UI for the bvn_project repository (design, 2026-12-06)

Status: draft for Ofek's approval. Mockup: `2026-12-06-bvn-ui-mockup.html` next to this file (open it
in a browser; the tabs switch, and the residual viewer plays with random data). Every number in the
mockup is a placeholder, and so are the setups listed under Earlier runs. Its "What will run" command
is illustrative only: the real flag for the number of matrices is `--samples`, see `src/cli.py`.

## 1. Why

Running anything in this repository today means remembering the command-line flags and the engine
names (`max` vs `maximum`, `heavy` = GW Dynamic, `heavy_static` = GW Static, `<engine>_bvn`,
`euler_bvn` with its four `--euler-*` flags), and the long campaigns live in Windows-only PowerShell
launchers. Ofek wants a UI that replaces the CLI for three kinds of people: himself, his advisor
(Prof. Chen Avin), and anyone who clones the repository. A user installs the dependencies himself.

What success looks like: a person who has never seen the CLI can start any campaign the paper ran
(or a new one), watch it run cleanly, look inside a decomposition, and redraw every figure of the
paper, without reading the code.

## 2. Goals

1. **Run any kind of campaign** from the UI, starting from one of the paper's campaigns or from
   empty, with the paper's names on screen (code names shown small).
2. **Help button** that lists every flag: its paper name, its values and what it does.
3. **Runs survive the UI.** A run is a background process. Closing the UI or the browser never
   stops it. Opening the UI again finds the runs in progress and shows their live state.
4. **Live run view**: two progress bars (this setup's matrices, the whole campaign's blocks), the
   tail of the log, the setup running now, ETA, and the results so far as a figure.
5. **Resource view and warning**: CPU total, CPU used by other programs, memory, with a warning
   when other programs could disturb the timings (rule in section 6.4).
6. **Residual viewer**: pick a campaign, a setup and a matrix, and step through the residual matrix
   permutation by permutation as a 256×256 heat map.
7. **Paper figures**: redraw any figure or table of the paper, from the paper's campaigns or from
   any finished campaign. Every campaign produces its full baseline figure set when it finishes.
8. **Gallery** of further visualizations, related to a run or not (first items: the two WWFA
   demos). Items are added only through code edits.

## 3. Non-goals

- Users adding gallery items or making ad-hoc plots inside the UI (Ofek: "should be something we
  add through code edits").
- Renaming result folders: run folders keep their campaign names (`rerun_2026_11c`, ...). Only the
  UI shows runs by splitting and engine (Ofek).
- Starting runs automatically after a reboot. After a restart the UI shows the campaign as
  interrupted with a Resume button (section 6.3).
- Several users or remote access. The UI serves on 127.0.0.1 only.
- Changing the paper's numbers, the existing `.ps1` launchers, or any result already in `run/`
  or `euler_exp/`.

## 4. Anti-goals (a failure even if it works)

- The UI disturbs the timings of a timed run.
- Closing a window kills a run.
- `python -m src.reproduce` gives a single output that differs from today's (83 outputs).
- The UI shows a number that does not come from a CSV in the campaign's folder.
- The help list drifts from the real flags.

## 5. Approaches considered

| Approach | Trade-off | Verdict |
| :--- | :--- | :--- |
| **NiceGUI** (Python, Vue/Quasar/Tailwind underneath, browser or native window) | All Python, pip only, live updates over websockets, shows HTML files as they are. Less control over the look than a hand-built frontend. | **Picked** (Ofek handed over the choice; he asked for something current, not tkinter/Kivy). |
| Python server (FastAPI) + React frontend | Most control and most current look. Two languages, and Node.js is needed to change the UI. | Rejected: anyone who clones would need Node to change it. |
| Flet (Flutter in Python) | Modern desktop look. Weak at showing HTML files, so the gallery is awkward. | Rejected. |
| Streamlit | Reruns the page on every interaction. Fits dashboards, not watching a run for a night. | Dropped early. |

Node.js is never needed: NiceGUI ships its frontend inside the pip package.

## 6. Design

### 6.1 Layout

A top bar with the name "BvN Lab", five tabs (Runs, New campaign, Residual viewer, Paper figures,
Gallery), one compact resource pill (CPU · RAM · Others) and a round "?" Help button. Each tab is
its own screen (Ofek preferred tabs to one long page). Below about 1000 px the resource pill moves
to a second row. Dark theme as in the mockup.

**Runs tab.** One card per run in progress:
- Title: the setup running now, splitting then engine ("Euler depth 3 · GW Dynamic"). Smaller line:
  campaign folder, sweep, block ("campaign euler_1000 · sweep 2 · block 149 of 240").
- Tag "timed" when the idle rule applies.
- Bar 1: this setup's matrices (37 / 100). Bar 2: the whole campaign (149 / 240 blocks, start time,
  ETA from the mean block time so far).
- Log tail (last ~20 lines of the campaign log).
- Buttons: "Pause after block", "Stop".
- Resources panel: three small graphs over the last 10 minutes, each with its name, its current
  value and its scale: CPU total (0-100%), Other programs (0-20%, dashed line at the 3% limit),
  Memory (GB of the machine's total).
- Results so far: the trade-off figure from the matrices finished so far (section 6.5).
- A warning banner across the tab when the rule of 6.4 fires, naming the top other processes.

Below the cards, **Earlier runs**: one row per finished or interrupted campaign found on disk. The
first column lists its setups in bold (splittings · engines), read from the campaign's own
results; then the folder name in grey, status (done / interrupted / disturbed blocks), matrices,
finish time, and a "Figures" button.

**New campaign tab.** "Start from" (a paper campaign preset or empty), engine chips (Hungarian
`max`, GW Dynamic `heavy`, GW Static `heavy_static`, WFA `wfa`, WWFA `wwfa`), splitting chips
(Unsplit, Radix 16/8/4/2, Euler depth 1-4, and the split method), n, k, max weight, matrices, seed,
sweeps, block size, timed yes/no and the time window. Each field has an ⓘ that opens its Help
entry. On the right, "What will run": the exact `main.py` commands, so a campaign can be repeated
without the UI. Buttons: "Start in background", "Save as preset".

**Residual viewer tab.** Section 6.6. **Paper figures tab.** Section 6.7. **Gallery tab.**
Section 6.8. **Help.** Section 6.9.

### 6.2 Names in one place

One module (`src/ui/names.py`) maps code names to paper names for engines, compound modes, split
methods and leaf engines, including the two spellings of Hungarian (`max` for `--engine`,
`maximum` for `--euler-leaf-engine`). The chips, the run titles, the help table and the figure
labels all read from it.

### 6.3 Runs: process model and status files

The UI never runs a decomposition in its own process. It starts a **campaign launcher**
(`python -m src.campaign <spec.json>`) as a detached process (Windows: `DETACHED_PROCESS |
CREATE_NEW_PROCESS_GROUP`; elsewhere `start_new_session=True`), with stdout/stderr to the
campaign's log file. The launcher runs `main.py` once per block, as the `.ps1` launchers do.

The launcher is a Python port of what `experiments/run_euler_1000.ps1` does, so it runs on any OS:
- work cut into blocks of B matrices (default 50) with 5 warm-up matrices thrown away per block, a
  block starting at matrix a runs `--random-seed 42+a` and keeps a+5 .. a+B+4 (same rule as the
  Euler 1000 campaign);
- optional time window (default none for a new campaign; the Euler 1000 preset carries 03:00-08:45);
- wait until other programs use under 3% CPU over a minute before a timed block starts;
- sample other programs every 15 s during a block; a block whose mean exceeds 3% or whose one sample
  exceeds 15% is renamed `*_disturbed_<time>` (kept, never merged) and queued again;
- `blocks_done.txt` lists finished blocks, so a relaunch resumes where it stopped;
- keeps the machine awake while it runs (Windows `SetThreadExecutionState`; elsewhere best effort);
- merges the blocks at the end (`src.workloads.merge_euler_blocks` generalized) and draws the
  campaign's baseline figure set (6.7).

The `.ps1` files in `experiments/` stay as they are: they are the record of how the paper's numbers
were made. The paper campaigns become **presets** (JSON in `experiments/presets/`) that reproduce
their settings in the new launcher. Two things the presets must keep:
- **Block structure.** Only the Euler 1000 campaign ran in blocks of 50. The Radix and baseline
  campaigns (`run_full_rerun_2026_11.ps1`, `_11b`, `_11c`, `run_wwfa_campaign.ps1`) ran each
  setup as one `main.py` call over all 1000 matrices, with the first 5 dropped at analysis
  (`WARMUP_DROP`). So the block size may be "all", and a preset uses the structure its campaign
  used.
- **Steps that are not `main.py`.** The workload campaigns (`run_workloads_2026_11d.ps1`,
  `run_extraction_rerun.ps1`) run `python -m src.workloads.<module>`. A campaign step is therefore
  either a `main.py` command or a module command, each with its own arguments.

**Status files** in the campaign folder, each written atomically (temp file + `os.replace`):
- `campaign_status.json`: spec, launcher PID and process start time, state (waiting / running /
  paused / done / failed / stopped), current block, blocks done / total, start time, heartbeat
  timestamp (updated at least every 15 s).
- `resources.csv`: the launcher's 15 s samples (CPU total, CPU others, memory, top others).
- Per block, from the runner (below): `progress.json` and `results_partial.csv`.

The UI finds runs by scanning `run/` for `campaign_status.json`. A run is **alive** if its PID
exists with the recorded start time (guards against PID reuse) and the heartbeat is recent. A run
whose status says running but whose process is gone shows as **interrupted** with a Resume button,
which starts the launcher again on the same spec (finished blocks are skipped).

Pause: the UI writes `PAUSE` into the campaign folder; the launcher stops after the current block.
Stop: the UI ends the launcher's process tree; the current block's folder is renamed
`*_stopped_<time>`.

Campaigns started by the old `.ps1` launchers have no status file. They appear under Earlier runs
from their CSVs.

### 6.4 Resources and the warning

The launcher samples, so the rule is checked even when the UI is closed. The UI only reads
`resources.csv` while a campaign runs, and samples with psutil itself (every 2 s) when none runs.

"Others" = CPU of all processes except the campaign's process tree, as a share of the whole
machine (same definition as `OthersPercent` in `run_euler_1000.ps1`). The warning fires when, over
the current block, the mean exceeds 3% or one sample exceeds 15%: the same thresholds that mark a
block disturbed.

The UI itself (its Python server and the browser tab) counts as "other programs". Its cost has to
be measured (check 8.2). During a timed run the UI refreshes at most every 5 s, never computes
anything heavy on its own, and the Runs tab says that closing the browser tab is the cleanest way
to let a timed run go on.

### 6.5 Results while a run is going (runner change)

Today `run_experiment` (`src/runner.py`) logs every 5% and `main.py` writes `results_stats.csv`
only at the end. Change: in the main process, after each finished matrix (the `as_completed` loop
and the serial loop), append its row to `results_partial.csv` and rewrite `progress.json`
(done, total, current setup, time). Both happen in the main process, outside every timed section
(the clocks are inside the workers, around the decomposition). The final `results_stats.csv` is
written as today, so every reader stays unchanged.

The "results so far" figure is drawn from the `results_partial.csv` of finished and running
blocks. During a **timed** run it is drawn only when the user clicks "Refresh", with a note that
drawing uses CPU. During an untimed run it refreshes after each block.

This change touches code on the measurement path. It goes in only after check 8.2, and Ofek goes
over the change before it is made.

### 6.6 Residual viewer

The run's output does not keep the residuals, and the GW/WFA/WWFA loops run inside one Numba
function (`_bvn_plan` in `src/algorithms/bvn.py`) that returns only the final weights and
matchings. Reading the residual out live would add work inside the clock, so the viewer never
touches a running decomposition.

Instead: the residual after step t is the input minus the first t weighted permutations, so the
whole sequence is rebuilt exactly from the output. The viewer regenerates matrix i (seed + i, with
the campaign's n, k, max weight), decomposes it once with the chosen setup outside any timing,
and plays the residual back:
- 256×256 heat map, dark = zero, fixed colour scale (max of the input) by default, "rescale each
  step" as an option; hover shows row, column, value;
- the permutation just removed drawn as white dots;
- step counter, remaining weight (%), non-zero cells, a slider and Play/Pause;
- for Radix and Euler splitting a "part" selector: the whole matrix, or one plane / one leaf, each
  with its own sequence.

During a timed run the viewer asks before decomposing (it takes a core from the run).

It shows the campaign's real residuals only if the decomposition is deterministic: check 8.1.

### 6.7 Paper figures and the baseline figure set

Today each module in `src/plotting/paper/` and `src/tables/` reads fixed campaign folders through
`src/utils/campaign_data.py` (`BVN_CAMPAIGN`) and `BVN_RUN_ROOT`. Change: split each module into
**load** (find the CSVs) and **draw** (frames in, figure out), and let load take a campaign folder.
With no folder given, load reads the paper's campaigns as today.

- The Paper figures tab: choose "the paper's campaigns" or a finished campaign, and the version
  (main paper / SAND 2027, i.e. `BVN_VENUE`), then redraw one figure or all. Previews as PNG,
  downloads as PDF / .tex.
- **Baseline set**: when a campaign finishes, the launcher draws every paper figure and table whose
  data the campaign contains, into `run/<campaign>/figures/`. A figure whose data is missing (for
  example, no Euler setups) is skipped with a one-line note in `figures/README.md`.
- Figures 1 and 2 (drawings of the method, not of results) are always available.

Acceptance: `python -m src.reproduce` gives the same 83 outputs as before the change (pixel
compare of PNGs, text compare of .tex without comment lines, as on 2026-12-06).

### 6.8 Gallery

A folder `gallery/` with the item files and a manifest `gallery/gallery.toml` (read with
`tomllib`). One entry per item: `title`, `description`, `file`, `kind` (html / png / pdf),
optional `campaign`, optional `script` that redraws it. The tab shows cards; an HTML item opens
in a sandboxed iframe. Adding an item = adding the file and one entry, then committing.

First items: the two interactive WWFA demos (`wwfa_figure1_matrix_demo`,
`wwfa_wrapped_diagonal_demo`), recovered from the session transcript of 2026-12-06 and saved as
standalone HTML; the GW Static depths 0-14 figure (example for Chen, not in the paper).

### 6.9 Help

`src/cli.py` gets a `build_parser()` that `parse_args()` uses. The Help screen reads the parser's
actions (flag, default, choices, help text) and adds the paper name from `src/ui/names.py`, plus
the campaign launcher's own options. Searchable table: Flag · In the paper · Values · What it does.
A test fails when a flag has no entry in the names module, so the list cannot drift.

## 7. Where things go

- `src/ui/`: the NiceGUI app (`python -m src.ui`, opens the browser at 127.0.0.1:8080, `--port`,
  `--native` for its own window), one module per tab, `names.py`.
- `src/campaign/`: the launcher, spec loading, block scheduling, idle check, status files.
- `experiments/presets/*.json`: the paper campaigns as presets.
- `gallery/`: items and manifest.
- `requirements-ui.txt`: `nicegui`, `psutil`. Kept apart from `requirements.txt`, so reproducing
  the paper does not need the UI's packages.
- README: a section "Using the UI".
- `.gitignore`: `.superpowers/`.

## 8. Checks before relying on a feature

1. **Determinism** (for 6.6). Decompose a few matrices of a paper campaign twice per engine and
   splitting. The matchings must be identical, and N must equal the N in the campaign's CSV for
   that matrix. If an engine is not deterministic, the viewer says so on screen for it.
2. **No effect on timings** (for 6.5 and 6.4). On an idle machine, run the same small block
   (e.g. 50 matrices, two engines) three ways: as today, with per-matrix saving, and with the UI
   open on the Runs tab. Compare T_compute per matrix against the known spread between runs
   (about 6%). Keep a change only if its difference stays inside that spread. Only start this
   check once Ofek confirms the computer is free.
3. **Paper outputs unchanged** (for 6.7): the 83-output compare.
4. `pytest -q -k "not visual"` passes.

## 9. Order of building (for the plan)

1. Help and names (no risk, immediate use).
2. Campaign launcher + presets + status files, tested with untimed small campaigns.
3. Runs tab with resources and warning, reading the status files.
4. Check 8.2, then the per-matrix saving in the runner and the "results so far" figure.
5. Check 8.1, then the residual viewer.
6. Load/draw split of the figure modules, check 8.3, Paper figures tab and baseline set.
7. Gallery with the WWFA demos.

## 10. Calls made without Ofek (please check)

- NiceGUI, since the choice was handed over.
- A new Python launcher instead of driving the `.ps1` files, so the UI works on any OS; the
  `.ps1` files stay as the paper's record.
- After a reboot, Resume is a button, not automatic.
- Help is generated from the parser, with a test that every flag has a paper name.
- The UI's packages in a separate `requirements-ui.txt`.
- During a timed run: "results so far" only on click, viewer asks before decomposing, UI refreshes
  at most every 5 s.
- Residual viewer for Radix/Euler: whole matrix or one part at a time.
- Gallery manifest in TOML.

## 11. Left to the builder

The heat map component (a canvas element as in the mockup, or ECharts, which NiceGUI bundles), the
exact spec JSON schema, how the ETA is computed, the poll intervals (within the limits above),
NiceGUI page structure, and the UI's tests.
