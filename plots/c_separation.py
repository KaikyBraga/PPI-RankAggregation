"""Separation between positives and negatives: one ROC figure, then AP and AUC apart."""

from __future__ import annotations

import numpy as np
import pandas as pd

from plots.style import (
    FIG_PANEL,
    FIG_SQUARE,
    PALETTE,
    baseline_line,
    display_name,
    method_styles,
    new_figure,
    style_axes,
    styled,
)

RANKINGS = ["full_ranking", "final"]


@styled
def plot_roc_curves(roc: pd.DataFrame, table: pd.DataFrame, title: str = "ROC curves"):
    """One ROC curve per predictor plus the final list, with the AUC in the legend."""
    fig, ax = new_figure(FIG_SQUARE)
    groups = list(roc.groupby(["object", "predictor"], dropna=False, sort=False))
    names = [display_name(obj, predictor) for (obj, predictor), _ in groups]
    styles = method_styles(names)
    auc = {display_name(r.object, r.predictor): r.AUC for r in table.itertuples() if r.object in RANKINGS}

    for name, (_, curve) in zip(names, groups):
        ax.plot(curve["fpr"], curve["tpr"], label=f"{name} (AUC = {auc[name]:.3f})", **styles[name])
    ax.plot([0, 1], [0, 1], color=PALETTE["baseline"], linestyle=(0, (4, 2)), linewidth=0.9, zorder=1,
            label="random (AUC = 0.500)")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    style_axes(ax, title=title, xlabel="False positive rate", ylabel="True positive rate", xgrid=True)
    ax.legend(loc="lower right")
    return fig, ax


@styled
def plot_ranking_bars(
    table: pd.DataFrame,
    metric: str,
    *,
    baseline: float,
    baseline_label: str,
    title: str,
    ylabel: str,
):
    """Bars of one ranking metric for every predictor and for the final list."""
    rows = table[table["object"].isin(RANKINGS)]
    names = [display_name(r.object, r.predictor) for r in rows.itertuples()]
    styles = method_styles(names)
    x = np.arange(len(names))

    fig, ax = new_figure(FIG_PANEL)
    bars = ax.bar(x, rows[metric], width=0.62, color=[styles[name]["color"] for name in names],
                  edgecolor="black", linewidth=0.6)
    ax.bar_label(bars, fmt="%.3f", fontsize=8.5, padding=2)
    baseline_line(ax, baseline, label=baseline_label)
    ax.set_xticks(x, names)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.1)
    ax.set_yticks(np.linspace(0, 1, 6))
    style_axes(ax, title=title, xlabel="", ylabel=ylabel)
    ax.legend(loc="upper right")
    return fig, ax
