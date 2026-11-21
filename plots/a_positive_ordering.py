"""One @K metric at a time, with one line per predictor and one for the final list.

The curves come from ``metrics.evaluate.at_k_curves`` (columns k, P, R, FDR, FPR).
The same figure is used for P@K, R@K, FDR@K and FPR@K.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from plots.style import (
    FIG_PANEL,
    PALETTE,
    display_name,
    method_colors,
    prepare_publication_figure,
    set_k_axis,
    style_ax_publication,
    styled_legend,
)

METRIC_LABELS = {"P": "Precision@K", "R": "Recall@K", "FDR": "FDR@K", "FPR": "FPR@K"}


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
    fig, ax = prepare_publication_figure(FIG_PANEL)
    groups = list(at_k.groupby(["object", "predictor"], dropna=False, sort=False))
    names = [display_name(obj, predictor) for (obj, predictor), _ in groups]
    colors = method_colors(names)

    for name, (_, curve) in zip(names, groups):
        is_final = name == "final list"
        ax.plot(curve["k"], curve[metric], color=colors[name],
                linewidth=2.2 if is_final else 1.4, zorder=3 if is_final else 2, label=name)

    k = np.sort(at_k["k"].unique())
    if baseline is not None:
        if np.isscalar(baseline):
            ax.axhline(baseline, color=PALETTE["neutral"], linestyle="--", linewidth=1, label=baseline_label)
        else:
            ax.plot(k, baseline, color=PALETTE["neutral"], linestyle="--", linewidth=1, label=baseline_label)

    set_k_axis(ax, k, log_x)
    ax.set_ylim(0, 1.02)
    label = METRIC_LABELS.get(metric, metric)
    style_ax_publication(ax, title=title or f"{label} by method", xlabel="top K predictions", ylabel=label, xgrid=True)
    styled_legend(ax)
    fig.tight_layout(pad=1.5)
    return fig, ax
