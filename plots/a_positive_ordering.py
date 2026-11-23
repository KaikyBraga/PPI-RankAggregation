"""One @K metric at a time, with one line per predictor and one for the final list.

The curves come from ``metrics.evaluate.at_k_curves`` (columns k, P, R, FDR, FPR).
The same panel is used for P@K, R@K, FDR@K and FPR@K.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from plots.style import baseline_line, display_name, set_k_axis

METRIC_LABELS = {"P": "Precision@K", "R": "Recall@K", "FDR": "FDR@K", "FPR": "FPR@K"}


def draw_metric_at_k(
    ax: Axes,
    at_k: pd.DataFrame,
    metric: str,
    styles: dict[str, dict],
    *,
    baseline: float | np.ndarray | None = None,
    baseline_label: str = "random",
    log_x: bool = False,
) -> None:
    """One @K metric for every ranking in ``at_k`` (one line per predictor plus the final list)."""
    for (obj, predictor), curve in at_k.groupby(["object", "predictor"], dropna=False, sort=False):
        name = display_name(obj, predictor)
        ax.plot(curve["k"], curve[metric], label=name, **styles[name])

    k = np.sort(at_k["k"].unique())
    if baseline is not None:
        baseline_line(ax, baseline, None if np.isscalar(baseline) else k, baseline_label)

    set_k_axis(ax, k, log_x)
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y")
