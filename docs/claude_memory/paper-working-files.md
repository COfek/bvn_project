---
name: paper-working-files
description: "Which paper files to edit, the folder layout since 2026-12-01, how it syncs to Overleaf, how to build"
metadata:
  node_type: memory
  type: project
  originSessionId: 26bcde8f-a14e-4d6d-9736-b16700cca933
  modified: 2026-12-01T14:57:29.486Z
---

As of 2026-12-01 (Ofek: "only the final documents that I wanna present" in the root):

- **Root of `Thesis\paper\` (local git repo, branch master) holds only** `main_paper.tex`,
  `sand2027_regular.tex`, `sand2027_short.tex` and their PDFs. Edit these directly.
  `main_paper_with_comments.tex` is GONE (it was a byte-identical twin; in git history).
- Folders: `tables/` (generated tables; scripts write there via `_paths.TABLES`), `bib/`
  (references.bib, references_sand.bib), `lipics/` (class + 3 logos; the SAND files set
  `\makeatletter\def\input@path{{lipics/}}\makeatother` before `\documentclass`, because the class
  finds its logos by plain name), `plots_pdf/`, `plots_pdf_sand/`, `figure_options/`, and locally
  only `archive/` (old drafts: archive/drafts_2026), `notes/` (HANDOFF.md etc.), `tools/`.
- **Build:** `latexmk -pdf -f -interaction=nonstopmode -silent <file>.tex` in `paper/`;
  `paper/.latexmkrc` puts aux files in `build/` ($bibtex_fudge = 0 so `bib/...` resolves). `-f` is
  needed for main_paper: references.bib's "@entries" comment makes BibTeX report an error.
- **Overleaf** (`chenavin/Ofek-Cohen-BvN-Thesis`): worktree `Thesis\paper_overleaf` on branch
  `overleaf-main`, same layout (root = the three papers + README.md). Publish with
  `bash paper/tools/push_overleaf.sh "msg"` (or `--dry-run`); first move
  `paper_overleaf/.claude/reviews/cold_2026-11-07.md` out (the script does `git add -A`) and back
  after. It copies files Overleaf tracks plus what the three papers reference; a NEW file is
  picked up only if a paper references it. If Overleaf has unseen commits it stops; merge, rerun
  with `--integrated`. Ofek then pulls in Overleaf (Menu > GitHub > Pull GitHub changes).
- `sand2027_short.tex` is the 15-page cut copy (Ofek 2026-12-01), on Overleaf since f2365c3;
  `sand2027_regular.tex` is the full SAND version. Changes to one are not carried to the other.

**Why:** the root was 130+ files and work once went to the wrong copy of the paper.

**How to apply:** edit the paper in `paper/`, compile, commit in `paper/`, push with the tools
script. See [[paper-writing-principles]] and [[paper-notation-conventions]].
