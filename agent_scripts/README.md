# agent_scripts: side analyses and history

The scripts that produce the paper's results are no longer here (moved 2026-12-06): the campaign
launchers are in `experiments/`, the workloads in `src/workloads/`, the tables in `src/tables/`,
the figures in `src/plotting/paper/`, and the analyses behind single numbers of the paper in
`src/analyses/`. To reproduce the paper, see "Reproducing the paper" in the repository's
`README.md`.

What stays here are the analyses made along the way: answers to review questions, the development
of the same-direction heuristic, and earlier campaigns and figures. None of them is needed to
reproduce the paper. Run them from the repository root, for example
`.venv/Scripts/python.exe agent_scripts/wwfa_check.py`.

## Stubs for the moved helpers

`_paths.py`, `_venue.py`, `variance_data.py`, `winner_colors.py`, `radix_extraction.py` and
`moe_trace_experiment.py` only import their moved versions (`src/utils/paths.py`,
`src/plotting/venue.py`, `src/utils/campaign_data.py`, `src/plotting/winner_colors.py`,
`src/utils/radix_extraction.py`, `src/workloads/moe_trace_experiment.py`), so that the scripts
here keep working. New code imports the moved modules directly.

## Questions from reviews and meetings

Each answers one question, most of them for a discussion with the advisor. Their results are in
`run/` or in the paper repository's notes.

| Script | Question |
| :--- | :--- |
| `analyze_timing_drift.py` | Do the measured times drift over a run? |
| `measure_odd_split.py` | What does the perfect matching taken out at an odd S cost? |
| `check_support_and_N.py` | Why GW Static's N stays flat with the Euler depth. |
| `moe_upsample_example.py` | One measured 8x8 trace next to a 256x256 matrix sampled from it. |
| `wwfa_check.py` | Does WWFA give the cycle ratio the BhaVaN dissertation reports? |
| `run_k_sweep.ps1`, `analyze_k_sweep.py` | Does the ranking hold for k from 64 to 1024? |
| `run_deep_euler.ps1` | Euler splitting beyond depth 4. |
| `run_gw_static_full_depth.ps1`, `fig_gw_static_full_depth.py` | GW Static at every Euler depth from 0 to 14. |
| `dct_winner_map_radix_only.py` | The DCT winner map with unsplit and Radix only. |
| `fig_dominance_preview.py` | The setups no other setup beats on all three costs. |
| `fig_scan_paper.py` | A figure of the Scan procedure, kept as an example. |
| `sample_memory.ps1` | Records the memory of the running processes during a campaign. |
| `fig_euler_vs_radix.py`, `fig_wwfa_diagonals.py`, `measure_plain_split.py` | Not yet committed (see `git status`). |

## Development of the same-direction heuristic

The study that led to the four-tier heuristic (`heuristic_ruined`), the variant every experiment
uses.

`euler_ruined_tier_compare.py`, `run_euler_ruined_tier_detached.ps1`, `analyze_ruined_tier.py`,
`analyze_ruined_tier_campaigns.py`, `ruined_tier_report_tables.py`, `check_ruined_tier_paper_examples.py`,
`ablate_ruined_tier.py`, `run_ablation_after_ruined_tier.ps1`, `analyze_ablation.py`,
`run_heuristic_ablation.ps1`, `run_tier_rules_freed_detached.ps1`, `augment_ablation.py`,
`summarise_memtrace.py`, `proto_heuristic_fast.py` (the prototype of the fast tier stacks).

## Earlier campaigns and figures, kept for the record

Superseded by the November 2026 rerun or by later figures. Their results are not quoted in the
paper; see the repository's `docs/` before using any of them.

- Campaigns: `run_variance_campaign.ps1` (the August 2026 campaign, `BVN_CAMPAIGN=variance_2026`),
  `run_baselines_after_sweeps.ps1`, `run_sweep3_again.ps1`, `run_euler_freed_campaign.ps1`,
  `run_euler_d4_detached.ps1`, `run_euler_static_detached.ps1`, `run_euler_strategies_detached.ps1`,
  `run_rerun_detached.ps1`, `run_step_strategy_detached.ps1`, `verify_strategy_runs.py`,
  `build_full_strategy_table.py`, `skew_campaign.py`, `skew_figures.py`, `moe_raw_campaign.py`,
  `moe_raw_figures.py`, `moe_workload_experiment.py`, `ttfp_experiment.py`,
  `task1_leaf_runtime.py`, `task2_euler_vs_bitplane.py`, `task3_split_bottleneck.py`,
  `analyze_euler_results.py`.
- Tables and figures: `make_moe_table.py`, `make_scale_table.py`, `regen_euler_paper_panels.py`,
  `regenerate_total_runtime.py`, `plot_combined_tradeoff.py`, `plot_dct_vs_tconfig.py`,
  `plot_scaled_tradeoff.py`, `plot_thesis_candidates.py`, `make_figure_board.py`,
  `make_meeting_doc.py`, `fig_euler_bipartite_paper.py` and `fig_euler_bipartite_column.py`
  (earlier drawings of the multigraph), `fig_euler_heatmap_paper.py`.

## One-off checks and scratch

Small checks from the early stages of the project, most without a header: `analyze_results.py`,
`quick_summary.py`, `summarize_results.py`, `merge_csvs.py`, `run_sweep.py`, `experiment_high_k.py`,
`debug_matrix_values.py`, `debug_performance.py`, `diagnose_b16_vs_bvn.py`, `diagnose_step_sizes.py`,
`prove_bvn_bottleneck.py`, `prove_heavy_opt.py`, `verify_bvn_flexible.py`, `verify_scaling.py`,
`verify_sinkhorn.py`, `show_matrix_examples.py`, `decomposition_space_demo.py`, `check_frontier.py`,
`scan_matrix_choice.py`, `scan_pareto.py`, `tmp_gen_tables.py`, and the notes `base_breakdowns.md`
and `summary_table.txt`.
