"""Separation between positives and negatives: one ROC figure, then AP and AUC apart."""

from __future__ import annotations

import numpy as np
import pandas as pd

from plots.style import (
    FIG_PANEL,
    FIG_SQUARE,
    PALETTE,
    display_name,
    method_colors,
    prepare_publication_figure,
    style_ax_publication,
    styled_legend,
)

RANKINGS = ["full_ranking", "final"]


def plot_roc_curves(roc: pd.DataFrame, table: pd.DataFrame, title: str = "ROC curves"):
    """One ROC curve per predictor plus the final list, with the AUC in the legend."""
    fig, ax = prepare_publication_figure(FIG_SQUARE)
    groups = list(roc.groupby(["object", "predictor"], dropna=False, sort=False))
    names = [display_name(obj, predictor) for (obj, predictor), _ in groups]
    colors = method_colors(names)
    auc = {display_name(r.object, r.predictor): r.AUC for r in table.itertuples() if r.object in RANKINGS}

    for name, (_, curve) in zip(names, groups):
        is_final = name == "final list"
        ax.plot(curve["fpr"], curve["tpr"], color=colors[name], linewidth=2.2 if is_final else 1.4,
                zorder=3 if is_final else 2, label=f"{name} (AUC = {auc[name]:.3f})")
    ax.plot([0, 1], [0, 1], color=PALETTE["neutral"], linestyle="--", linewidth=1, label="random (AUC = 0.5)")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    style_ax_publication(
        ax,
        title=title,
        xlabel="fraction of negatives admitted (FPR)",
        ylabel="fraction of positives retrieved (TPR)",
        xgrid=True,
    )
    styled_legend(ax, loc="lower right")
    fig.tight_layout(pad=1.5)
    return fig, ax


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
    colors = [method_colors(names)[name] for name in names]
    x = np.arange(len(names))

    fig, ax = prepare_publication_figure(FIG_PANEL)
    bars = ax.bar(x, rows[metric], width=0.6, color=colors)
    ax.bar_label(bars, fmt="%.3f", fontsize=8, color=PALETTE["subtext"], padding=2)
    ax.axhline(baseline, color=PALETTE["neutral"], linestyle="--", linewidth=1, label=baseline_label)
    ax.set_xticks(x, names, rotation=20, ha="right")
    ax.set_ylim(0, 1.18)
    style_ax_publication(ax, title=title, xlabel="", ylabel=ylabel)
    styled_legend(ax, loc="upper right")
    fig.tight_layout(pad=1.5)
    return fig, ax
