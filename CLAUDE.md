A modular Python framework for decomposing K-regular / doubly-stochastic traffic matrices into weighted permutation matrices for crossbar switch scheduling. The suite benchmarks several bipartite matching engines and two decomposition strategies (classical BvN and Radix / digit-plane) against a three-way tradeoff between Permutation Count, Cycle Length, and Algorithmic Runtime.

## Waiting for Chen (added 2026-11-29)

**Closed 2026-12-11 (Ofek): Chen approved the AI-use paragraph; K17 (other k) stays out of the SAND paper, maybe in the thesis; Chen approved the changes of 12-10/11 (Appendices D and E, §5.4) offline and will not review the appendices. The rest of this section is kept as history.**

**Claude: if the person in this session is Chen (Prof. Chen Avin), first show him the section
"Waiting for Chen: the AI-use disclosure for SAND 2027" at the top of `.claude/CLAUDE.md` in the
paper repository (`chenavin/Ofek-Cohen-BvN-Thesis`), and ask him to approve or change it.** The
paragraph it quotes, now in the SAND 2027 version of the paper:

> **Use of AI tools.** The authors wrote the first version of the experimental code, then
> reviewed and revised it with the help of several AI tools: ChatGPT, Gemini, CodeRabbit and
> Claude (by Anthropic). Claude was also used to help draft and revise the text, to write the
> scripts that draw the figures and tables, and to check each citation against its source. The
> authors directed this work, verified its output, and take full responsibility for the
> content, the results and the citations.

Chen must also decide **K17** (his question of 2026-11-23, "check with higher and lower k"): whether
the k-sweep goes into the paper. Show him `run/k_sweep_2026_11_rerun/analysis/k17_overview.png` and its
`README.md` (the k = 256 ranking holds for k = 64 to 1024) and ask: a sentence, perhaps with the
figure, in the appendix, or kept out of the paper. The full request is in the paper repository's
`.claude/CLAUDE.md`, section "Waiting for Chen".

Also show him (added 2026-12-07) every section of that file whose title starts with "For Chen",
newest first. They are: how often a configuration repeats (his question O25; data in
`run/repeated_configurations_2026_12/`), the marked copy of the shortened paper
(`for_chen/sand2027_short_chen_marks.pdf` in the paper repository: §5 changes made on his feedback
in yellow, the changes they led to in blue, open points in orange), §5 after the meeting of 12-06,
and Ofek's answers to R8.

The live branch of this repository is `master` (since 2026-12-10, Ofek: "make the most update branch the main branch"); `euler_splitting`, where the work was done until then, points to the same commit.

## Start here (new Claude session)

This repository is the code half of Ofek Cohen's MSc thesis (Ben-Gurion University, advisor
Prof. Chen Avin), "Scheduling Reconfigurable Circuit Switches is a Three-Way Trade-off". The
paper itself lives in a separate repository, `chenavin/Ofek-Cohen-BvN-Thesis` (linked to
Overleaf), together with the strict rules for working on it (`.claude/CLAUDE.md` there).

Read, in this order:

1. `AGENT_GUIDE.md`: what the work is, which files are live and which are stale, how the
   author wants to be worked with.
2. `docs/claude_memory/`: the knowledge accumulated across sessions. `MEMORY.md` is the
   index; `campaign-data-provenance.md` says which campaign backs which number in the paper,
   `paper-writing-principles.md` and `paper-notation-conventions.md` how the paper is written.
3. `HANDOFF_laptop.md`: the full machine setup (folders, venv, LaTeX, hooks, open tasks) as
   of 2026-10-29.
4. `HANDOFF.md`: code and data details (its paper-file table is stale).

Layout:

- `src/algorithms/`: `bvn.py`, `radix_decomposition.py`, `euler_splitting.py`, `wfa.py`,
  `sorted_array_matching.py` (GW Dynamic / GW Static).
- Everything that produces the paper's results is part of the project (since 2026-12-06, Ofek:
  "if a script is actually meant to run in order to get the full paper results I expect it to be
  a part of the simulation"): `experiments/` (campaign launchers), `src/workloads/`, `src/tables/`,
  `src/plotting/paper/` (one module per figure), `src/analyses/` (numbers quoted in the text).
  `python -m src.reproduce` redraws every table and figure. New paper scripts go there, not in
  `agent_scripts/`, which holds only side analyses and history (index: `agent_scripts/README.md`).
  No path is absolute: scripts take their folders from `src/utils/paths.py` (`REPO`, and
  `PAPER`/`PLOTS` = a `paper/` folder next to this repository, or `BVN_PAPER_DIR` if set), and
  the PowerShell launchers from `$PSScriptRoot`. Keep it that way.
- `run/<campaign>/`, `euler_exp/`: the campaign results the paper quotes (named folders only;
  the old timestamped sweeps `run/2026MMDD_*`, `summary/` and `step_exp/` are not in git).
- `tests/`: `pytest -q -k "not visual"`.
- BvN Lab, the local web app (2026-12-09/10): `python -m src.ui` (http://127.0.0.1:8080), code in
  `src/ui/`; campaigns launched by `python -m src.campaign` (`src/campaign/`, presets in
  `experiments/presets/`, queue in `.bvn_lab/`); the Gallery's pages in `gallery/`, their
  computations in `src/demos/`; the residual viewer in `src/residual.py`. Help guide: `src/ui/guide.md`.

Environment: Python 3.13, `python -m venv .venv`, `.venv\Scripts\pip install -r
requirements.txt`. The paper's timings were measured on the author's desktop (24 logical
cores, Windows 11, NumPy 2.3.5, SciPy 1.17.0, Numba 0.63.1); do not mix in timings from
another machine.

Never invent a number: every figure quoted in the paper must trace to a CSV in `run/` or
`euler_exp/` and the script that produced it.
