"""One @K metric at a time, with one line per predictor and one for the final list.

The curves come from ``metrics.evaluate.at_k_curves`` (columns k, P, R, FDR, FPR).
The same figure is used for P@K, R@K, FDR@K and FPR@K.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from plots.style import (
    FIG_PANEL,
    baseline_line,
    display_name,
    legend_below,
    method_styles,
    new_figure,
    set_k_axis,
    style_axes,
    styled,
)

METRIC_LABELS = {"P": "Precision@K", "R": "Recall@K", "FDR": "FDR@K", "FPR": "FPR@K"}


@styled
def plot_metric_at_k_comparison(
    at_k: pd.DataFrame,
    metric: str,
    *,
    baseline: float | np.ndarray | None = None,
    baseline_label: str = "random",
    title: str | None = None,
    log_x: bool = False,
):
    """One @K metric for every ranking in ``at_k`` (one line per predictor plus the final list)."""
    fig, ax = new_figure(FIG_PANEL)
    groups = list(at_k.groupby(["object", "predictor"], dropna=False, sort=False))
    names = [display_name(obj, predictor) for (obj, predictor), _ in groups]
    styles = method_styles(names)

    for name, (_, curve) in zip(names, groups):
        ax.plot(curve["k"], curve[metric], label=name, **styles[name])

    k = np.sort(at_k["k"].unique())
    if baseline is not None:
        baseline_line(ax, baseline, None if np.isscalar(baseline) else k, baseline_label)

    set_k_axis(ax, k, log_x)
    ax.set_ylim(0, 1.02)
    label = METRIC_LABELS.get(metric, metric)
    style_axes(ax, title=title or label, xlabel="K (top-ranked pairs)", ylabel=label)
    legend_below(fig, ax, ncol=min(4, len(names) + 1))
    return fig, ax
