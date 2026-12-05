"""Plotting: the per-run diagnostic plots of main.py (run_plots) and the paper's figures (paper/).

plot_results is imported lazily, so that importing src.plotting.venue or a paper figure does not apply
run_plots' matplotlib style.
"""


def plot_results(*args, **kwargs):
    from .run_plots import plot_results as _plot_results
    return _plot_results(*args, **kwargs)
