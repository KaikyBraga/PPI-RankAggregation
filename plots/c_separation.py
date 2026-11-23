"""Separation between positives and negatives: ROC curves, then AP and AUC apart."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from plots.style import PALETTE, baseline_line, display_name

RANKINGS = ["full_ranking", "final"]


def draw_roc_curves(ax: Axes, roc: pd.DataFrame, styles: dict[str, dict]) -> None:
    """One ROC curve per predictor plus the final list."""
    for (obj, predictor), curve in roc.groupby(["object", "predictor"], dropna=False, sort=False):
        name = display_name(obj, predictor)
        ax.plot(curve["fpr"], curve["tpr"], label=name, **styles[name])
    ax.plot([0, 1], [0, 1], color=PALETTE["baseline"], linestyle=(0, (4, 2)), linewidth=0.9, zorder=1,
            label="random")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(axis="both")


def draw_ranking_bars(
    ax: Axes,
    table: pd.DataFrame,
    metric: str,
    styles: dict[str, dict],
    *,
    baseline: float,
    baseline_label: str,
) -> None:
    """Bars of one ranking metric for every predictor and for the final list, coloured by method."""
    rows = table[table["object"].isin(RANKINGS)]
    for x, (row, value) in enumerate(zip(rows.itertuples(), rows[metric])):
        name = display_name(row.object, row.predictor)
        bar = ax.bar(x, value, width=0.7, color=styles[name]["color"], edgecolor="black", linewidth=0.5,
                     label=name)
        ax.bar_label(bar, fmt="%.2f", fontsize=7, padding=1.5)
    baseline_line(ax, baseline, label=baseline_label)
    ax.set_xticks([])
    ax.set_ylim(0, 1.1)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.grid(axis="y")
