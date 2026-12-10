## What BvN Lab is

A local web app over this repository. It starts campaigns, follows them while they run, replays a
decomposition as a heat map, and redraws the paper's figures, without typing a command.
Everything it runs is the same code the command line runs (`main.py`, `src.campaign`,
`src.reproduce`), so a result from the app is the same as one from the shell.

Start it from the repository folder:

```
python -m src.ui                 # opens http://127.0.0.1:8080
python -m src.ui --port 8090     # another port
python -m src.ui --no-show       # do not open a browser
```

The bar at the top shows the CPU and memory of the whole computer. While a campaign runs it also
shows **Others**: the CPU used by every other program, which is what can disturb a timed run.
It turns orange above 3%.

## Runs

The campaigns running now, one card each. A card is titled with the setup running at the moment,
as splitting · engine (for example *Radix 16 · GW Static*); the folder names on disk stay as they are.

- **This step**: how many matrices of the current step are done. `main.py` reports every 5%, so the
  bar moves in 5% steps.
- **Whole campaign**: steps done out of all steps, when it started, and an estimate of when it ends.
- **Log**: the last lines of the current step's log.
- **Graphs**: the last 10 minutes of total CPU, CPU of other programs (with the 3% line), and memory.
- **Pause after step** finishes the current step and then waits. **Stop** ends the campaign now
  (it asks first); the step that was running is run again from the start next time.

A campaign runs as its own background process. **Closing the app or the browser does not stop it.**
Open the app again and the card is back, where the run is.

When a campaign ends (done, failed or paused), Windows shows a notification, even with the app
closed; with the app open, a notice also stays on the page until you click OK.

**Queue** (shown when campaigns are queued): campaigns added with **Add to queue** in New campaign
run one after another, in the order listed. **↑ / ↓** reorder the waiting ones, **Remove** takes one
out, **Start queue** starts the first, and **Stop after the current campaign** lets the running one
finish and starts no other. Each campaign keeps its own settings, its idle check included. A failed
campaign does not hold up the queue; a paused or stopped one stops it. The queue is kept in
`.bvn_lab/queue.json` and runs as its own process, so closing the app does not stop it either.

Below the cards, **Earlier runs** lists every campaign folder under `run/`, with its setups:

- **Numbers**: for every setup of the run, the mean time per matrix, cycle length and N, the number
  of sweeps and matrices, and the spread of the time between sweeps ((largest - smallest) / mean).
  Averaged as the paper's scripts: the first 5 matrices (warm-up) left out, then over the sweeps.
  The last column names the CSV files each row comes from. **Export CSV** saves the table.
- **Compare runs** (next to the title): pick runs and put their setups on one chart, any two of
  time, cycle length and N, log scales if wanted, filtered by splitting or by name. Hover a point for
  its values.

- **Figures** draws the paper's trade-off figures (Radix and Euler: time, cycle length and N) from
  this run's results, with the paper's own script, into `figures_ui/runs/<name>/`; the paper's folder
  is never touched. An engine, base or depth the run does not have is left out.
  They are drawn again only when the run's results or the script change. The window works like
  a folder in Windows: **List** (click a column to sort) or **Thumbnails** (S, M, L), remembered; search;
  click a figure to see it large, then **Previous** / **Next**, or open the PDF in a new tab.
- **Resume** continues an interrupted campaign. Finished steps are skipped.

## New campaign

1. **Start from** a saved campaign (the paper's own, in `experiments/presets/`) or from empty. A saved
   campaign runs exactly as saved until you change a field.
2. Choose the **engines**, and the **splittings**: unsplit, Radix bases, Euler depths and the Euler
   split method. Every combination becomes one step.
3. Set **n**, **k**, the max weight, the number of matrices, the seed and the number of sweeps.
   **Euler block** splits a long Euler step into blocks that are merged at the end (0 = one step).
4. **Idle check** is for timed runs: a step starts only when other programs use under 3% of the CPU,
   and a step during which they used more than 3% on average, or 15% at once, is set aside as
   `*_disturbed_<time>` and run again. **Window** limits the steps to hours of the day, for example
   03:00 to 08:45.
5. **What will run** lists the exact `main.py` commands. **Start in background** starts it, and the
   campaign appears under Runs. **Add to queue** puts it in the queue instead (see Runs).

The campaign name becomes its folder, `run/<name>/`, so use letters, digits, `_`, `-` and `.` only.
A new campaign needs a new name: the app refuses a name whose folder already holds a campaign, so the steps of an earlier run are never taken for this one's. To continue a stopped or paused campaign, use **Resume** in Runs: it skips the steps already done.

## Residual viewer

Pick a matrix and a setup. The app regenerates that matrix exactly as the campaigns do (matrix *i*
uses seed + *i*), decomposes it once, outside any timing, and plays the residual back permutation by
permutation: dark cells are zero, white dots are the permutation just removed.

- **Part**: for Radix and Euler, the whole matrix or one digit plane or leaf.
- **Play**, the arrows and the slider move through the steps. **Speed** goes from 0.25× to 64× (1× = 16
  steps a second; it says how long the whole run takes, and is remembered). **Rescale each step** stretches the
  colours to the cells that are left.
- Hover over a cell to read its value.

The number of permutations it shows is the one the campaigns record for that matrix (checked for
GW Dynamic, GW Static and WWFA). If a timed campaign is running, it asks before decomposing, since
the decomposition uses the CPU.

## Paper figures

Redraws the paper's tables and figures with the same scripts as `python -m src.reproduce`.

- **Data from**: which campaign the scripts read, with its workloads (traffic model, MoE, Radix scale):
  `2026_12` is the fast engines, one sweep of every engine, the data the paper quotes since 2026-12-09
  (`run/fast_engines_2026_12`); `2026_11` the November rerun (`run/rerun_2026_11e`); `variance_2026`
  the August campaign.
- **Version**: the main paper or the SAND 2027 copy.
- **Table or figure**: one, or all of them.

The results are shown in the paper's order with the paper's numbers (Figure 3, Table 6, ...), read
from the paper's `.tex` files; click a figure to open its PDF. **Also the files the paper does not
include** shows the further figures and tables the same scripts write. The output goes to
`figures_ui/` in this repository, never into the paper's own folder. While a
timed campaign is running, drawing is refused, since it would take that run's CPU.

## Gallery

Further visualizations. **Open** shows one inside the app; **Open in a new tab** gives it the whole
browser window. New items are added in code: a file in `gallery/` and an entry in `gallery/gallery.toml`.

Two of them show the algorithms step by step, on an example or on a matrix you type (up to 8 × 8,
every row and column with the same sum):

- **One Euler split, step by step**: the paper's four-tier heuristic or the plain walk. At every
  step: the vertex the walk stands on, its four stacks (consistent, empty, non consistent, opposite)
  with the stale entries it throws away, the walk array, cnt, the direction of every pair, and the red
  and blue halves. The one sort is the first step. The plain walk shows its stack, node_path and the
  colouring after the walk.
- **The matching engines, step by step**: WFA and WWFA with their diagonals (WWFA's start moving on
  by one each permutation); GW Dynamic and GW Static with the list made from the matrix, the sort,
  the pass down the list, the repair path and the subtraction. GW Dynamic re-sorts every time (it
  splits the list into the unmatched and the lowered entries and merges them); GW Static sorts once.

- **Radix, step by step**: every entry written in base B, the digit planes with their weights B^d, each
  plane decomposed permutation by permutation, and a table and chart of every base on the same matrix.
- **Euler splitting down to depth d**: the whole tree of splits with the paper's split, then each leaf
  decomposed; N and cycle length for every depth.
- **One matrix, every method**: unsplit, every Radix base and every Euler depth with every engine, N and
  cycle length in a sortable table and a chart (no time: on a small matrix it says nothing).
- **The schedule as a timeline**: each setup's permutations in time with a reconfiguration delay δ before
  each; one pass lasts cycle length + N·δ. Its first example is a matrix on which the best setup changes
  with δ (Unsplit below δ = 16, Radix 16 above, with GW Dynamic).

These four run the campaigns' own code (`src/demos/methods.py`, untimed), and the tests hold their N and
cycle length to it. The first two pages' steps are computed by the app from copies of the kernels (`src/demos/`) that the tests hold to the
kernels' exact result, so the page shows what the code does. ←, → and space step and play.

## If something goes wrong

- **A campaign shows *interrupted* under Earlier runs**: its launcher process is gone (the computer restarted, or
  it was stopped). Use **Resume** under Earlier runs.
- **A JIT engine crashes in a fresh clone** (an access violation in `src/algorithms`): delete the
  Numba cache files `src/**/__pycache__/*.nbi` and `*.nbc` and try again.
- The launcher's own log is `run/<campaign>/campaign.log`, and every step's log is in
  `run/<campaign>/logs/`.
