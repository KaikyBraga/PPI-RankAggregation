"""Thresholds and filtering: one metric per figure, compared across pipeline stages."""

from __future__ import annotations

import numpy as np
import pandas as pd

from plots.style import (
    FIG_WIDE,
    PALETTE,
    baseline_line,
    display_name,
    legend_below,
    new_figure,
    style_axes,
    styled,
    thousands,
)

STAGES = ["threshold", "consensus", "final"]


@styled
def plot_metric_by_stage(table: pd.DataFrame, metric: str, *, title: str, ylabel: str):
    """Bars of one filtering metric for every threshold tau_i, the consensus and the final list."""
    rows, names = _stage_rows(table)
    x = np.arange(len(names))

    fig, ax = new_figure(FIG_WIDE)
    bars = ax.bar(x, rows[metric], width=0.62, color=PALETTE["positive"], edgecolor="black", linewidth=0.6)
    ax.bar_label(bars, fmt="%.2f", fontsize=8.5, padding=2)
    _stage_ticks(ax, x, names)
    ax.set_ylim(0, 1.1)
    ax.set_yticks(np.linspace(0, 1, 6))
    style_axes(ax, title=title, xlabel="", ylabel=ylabel)
    return fig, ax


@styled
def plot_kept_pairs_by_stage(table: pd.DataFrame, title: str = "Pairs kept by stage"):
    """How many pairs each stage keeps, split into positives (VP) and negatives (FP)."""
    rows, names = _stage_rows(table)
    x = np.arange(len(names))
    n_pos = int(rows["VP"].iloc[0] + rows["FN"].iloc[0])

    fig, ax = new_figure(FIG_WIDE)
    ax.bar(x, rows["VP"], width=0.62, color=PALETTE["positive"], edgecolor="black", linewidth=0.6,
           label="positives kept (VP)")
    top = ax.bar(x, rows["FP"], width=0.62, bottom=rows["VP"], color="white", edgecolor=PALETTE["negative"],
                 hatch="////", linewidth=0.6, label="negatives kept (FP)")
    ax.bar_label(top, labels=[f"{int(n):,}" for n in rows["VP"] + rows["FP"]], fontsize=8.5, padding=2)
    baseline_line(ax, n_pos, label=f"all positives ($n_+$ = {n_pos:,})")

    _stage_ticks(ax, x, names)
    thousands(ax.yaxis)
    ax.set_ylim(0, max((rows["VP"] + rows["FP"]).max(), n_pos) * 1.12)
    style_axes(ax, title=title, xlabel="", ylabel="Number of pairs")
    legend_below(fig, ax, ncol=3)
    return fig, ax


def _stage_rows(table: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    rows = table[table["object"].isin(STAGES)]
    return rows, [display_name(r.object, r.predictor) for r in rows.itertuples()]


def _stage_ticks(ax, x, names) -> None:
    ax.set_xticks(x, [name.replace(" (τ)", "\n(τ)") for name in names])
    ax.tick_params(axis="x", length=0, labelsize=8 if len(names) > 6 else 9)
