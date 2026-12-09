# Algorithm demonstrations in BvN Lab: design

Date: 2026-12-09. Asked for by Ofek in the BvN Lab session. Status: waiting for his approval.

## Intent

Two interactive pages in the Gallery that show, step by step, what the code does inside: the
Euler split and the four matching engines. They are for explaining the algorithms (to Chen, to
a reader, to a student), so what they show must be exactly what the code does, data structures
included.

## The two pages

### 1. Euler walk

One example matrix, its bipartite multigraph drawn with rows on the left and columns on the right
(an edge per pair, its multiplicity on it). A choice of walk:

- **Plain Euler** (`split_method="euler"`): Hierholzer's walk takes any free edge (the order of
  the adjacency dict), then colours the tour alternately red and blue.
  Shown: the stack, `node_path`, the adjacency counts, then the colouring pass.
- **Heuristic** (`split_method="heuristic_ruined"`, the paper's default, kernel
  `_euler_split_heuristic_fast_jit` with `ruined_tier=1`).
  Shown at every step:
  - the vertex the walk stands on and the edge it takes;
  - that vertex's four tier stacks (consistent, empty, non consistent, opposite), in pop order,
    with the stale entries it throws away marked as they go;
  - the `walk` array (which is also the stack, `top` marked);
  - `cnt`, `deg`, the direction of every pair (free / red / blue / non consistent);
  - the red and blue halves as they grow.

  **Sorting:** the one sort is shown as its own first step: every vertex's empty stack is filled
  sorted so that the smallest M[i, j] pops first. Nothing is sorted after it.

A line of text under the picture says what happened at this step, for example "row 1: consistent
is empty; empty pops col 2 (M = 1); the pair locks red; it goes to col 2's opposite stack".

### 2. Matching engines

One page, an engine menu: WFA, WWFA, GW Dynamic, GW Static. The matrix is drawn with its residual,
and every permutation the engine extracts is played step by step, then subtracted (min step).

- **WFA:** the anti-diagonals i + j light up one after another; a cell is taken if its row and
  column are free.
- **WWFA:** the wrapped diagonals (j − i) mod n progress one after another from the start diagonal,
  and the start moves on by one for every permutation (as `_jit_decompose_wwfa`).
- **GW Dynamic:** the list of the non-zero entries (row, column, value) built from the matrix, then
  that list being **sorted** (descending), every permutation, as the kernel re-sorts every time;
  then the greedy pass down the list (taken / row or column busy), the BFS repair path for each row
  left unmatched, and the subtraction.
- **GW Static:** the same list, **sorted once** at the start and shown in that order throughout;
  each permutation is only the **selection**: the pass down the fixed order, drained entries greyed
  out, values updated in place, then the repair and the subtraction.

## Approaches

- **A. Python trace, page replays it (chosen).** A small Python mirror of each kernel, in
  `src/demos/`, records every step as JSON. A test runs each mirror next to the real kernel on many
  matrices and requires the same result (the same red/blue halves; the same permutations and
  weights). The app serves the trace (`/api/demo/...`) for the matrix on the page, and the page
  only draws. The demo cannot drift from the code the paper measures.
- B. Rewrite the algorithms in JavaScript inside the page. Works without the app, but nothing would
  check it against the Python kernels (no Node here to test it), so it could quietly differ.
- C. Pre-computed traces of fixed examples only. Simplest, but no matrix of your own.

## The example matrix (my call, to check)

Three choices on each page: the 3 × 3 matrix of Figure 2; a 4 × 4 example I choose so that all four
tiers are used (Figure 2's is too small for that); and a box to type your own. A typed matrix must be
k-regular (k even for the Euler page); the page says so if it is not. Up to 8 × 8, so it stays readable.

## Constraints

- No change to `src/algorithms/`. The mirrors are separate and read-only towards it.
- Ties: the mirrors use the same sort calls as the kernels; the equality test covers matrices with
  equal entries, where tie order matters.
- The step is the min step only (the paper's).
- Gallery items stay added by code; these two are entries in `gallery/gallery.toml`.
- The existing WWFA demos stay.

## Not included

The three-tier `heuristic` and `heuristic_ruined_last`, `grouped`, the median/max steps, Hungarian.
Any of them can be added to the menus later.
