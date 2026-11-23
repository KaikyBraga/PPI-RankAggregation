"""Thresholds and filtering: one metric per panel, compared across pipeline stages."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.patches import Patch

from plots.style import baseline_line, display_name, thousands

STAGES = ["threshold", "consensus", "final"]
KEPT_PAIRS_LEGEND = [
    Patch(facecolor="#BBBBBB", edgecolor="black", linewidth=0.5, label="positives kept (VP)"),
    Patch(facecolor="white", edgecolor="#555555", hatch="////", linewidth=0.5, label="negatives kept (FP)"),
]


def draw_metric_by_stage(ax: Axes, table: pd.DataFrame, metric: str, styles: dict[str, dict]) -> None:
    """Bars of one filtering metric for every threshold tau_i, the consensus and the final list."""
    for x, (name, value) in enumerate(zip(*_stage_rows(table, metric))):
        bar = ax.bar(x, value, width=0.7, color=styles[name]["color"], edgecolor="black", linewidth=0.5,
                     label=name)
        ax.bar_label(bar, fmt="%.2f", fontsize=7, padding=1.5)
    ax.set_xticks([])
    ax.set_ylim(0, 1.1)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.grid(axis="y")


def draw_kept_pairs_by_stage(ax: Axes, table: pd.DataFrame, styles: dict[str, dict]) -> None:
    """How many pairs each stage keeps: positives (VP) solid, negatives (FP) hatched on top."""
    names, vp = _stage_rows(table, "VP")
    _, fp = _stage_rows(table, "FP")
    _, fn = _stage_rows(table, "FN")
    n_pos = int(vp[0] + fn[0])

    for x, (name, kept_pos, kept_neg) in enumerate(zip(names, vp, fp)):
        color = styles[name]["color"]
        ax.bar(x, kept_pos, width=0.7, color=color, edgecolor="black", linewidth=0.5, label=name)
        ax.bar(x, kept_neg, width=0.7, bottom=kept_pos, color="white", edgecolor=color, hatch="////",
               linewidth=0.5)
    baseline_line(ax, n_pos, label="all positives ($n_+$)")

    ax.set_xticks([])
    thousands(ax.yaxis)
    ax.set_ylim(0, max((vp + fp).max(), n_pos) * 1.08)
    ax.grid(axis="y")


def _stage_rows(table: pd.DataFrame, metric: str) -> tuple[list[str], np.ndarray]:
    rows = table[table["object"].isin(STAGES)]
    return [display_name(r.object, r.predictor) for r in rows.itertuples()], rows[metric].to_numpy()
