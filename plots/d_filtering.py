"""Thresholds and filtering: one metric per figure, compared across pipeline stages."""

from __future__ import annotations

import numpy as np
import pandas as pd

from plots.style import (
    FIG_WIDE,
    PALETTE,
    display_name,
    prepare_publication_figure,
    style_ax_publication,
    styled_legend,
)

STAGES = ["threshold", "consensus", "final"]


def plot_metric_by_stage(table: pd.DataFrame, metric: str, *, title: str, ylabel: str):
    """Bars of one filtering metric for every threshold tau_i, the consensus and the final list."""
    rows, names = _stage_rows(table)
    x = np.arange(len(names))

    fig, ax = prepare_publication_figure(FIG_WIDE)
    bars = ax.bar(x, rows[metric], width=0.6, color=PALETTE["primary"])
    ax.bar_label(bars, fmt="%.2f", fontsize=8, color=PALETTE["subtext"], padding=2)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.12)
    style_ax_publication(ax, title=title, xlabel="pipeline stage", ylabel=ylabel)
    fig.tight_layout(pad=1.5)
    return fig, ax


def plot_kept_pairs_by_stage(table: pd.DataFrame, title: str = "Pairs kept by stage"):
    """How many pairs each stage keeps, split into positives (VP) and negatives (FP)."""
    rows, names = _stage_rows(table)
    x = np.arange(len(names))
    n_pos = int(rows["VP"].iloc[0] + rows["FN"].iloc[0])

    fig, ax = prepare_publication_figure(FIG_WIDE)
    ax.bar(x, rows["VP"], width=0.6, color=PALETTE["primary"], label="positives kept (VP)")
    top = ax.bar(x, rows["FP"], width=0.6, bottom=rows["VP"], color=PALETTE["accent"], label="negatives kept (FP)")
    ax.bar_label(top, labels=[f"{int(n):,}" for n in rows["VP"] + rows["FP"]],
                 fontsize=8, color=PALETTE["subtext"], padding=2)
    ax.axhline(n_pos, color=PALETTE["neutral"], linestyle="--", linewidth=1, label=f"all positives (n+ = {n_pos:,})")

    ax.set_xticks(x, names)
    style_ax_publication(ax, title=title, xlabel="pipeline stage", ylabel="number of pairs")
    styled_legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
    fig.tight_layout(pad=1.5)
    return fig, ax


def _stage_rows(table: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    rows = table[table["object"].isin(STAGES)]
    return rows, [display_name(r.object, r.predictor) for r in rows.itertuples()]
