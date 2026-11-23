"""Figures of the evaluation metrics, in the order of the report's evaluation section.

    style.py                 manuscript rcParams, Okabe-Ito palette, two-column grid, export
    grid.py                  one figure per plot type with one panel per organism
    a_positive_ordering.py   one @K metric compared across methods
    c_separation.py          ROC curves; AP bars; AUC bars
    d_filtering.py           PC by stage, TNR by stage, pairs kept by stage

Each panel compares methods or pipeline stages on a single metric for one organism.
The figures read the CSVs written by ``python -m metrics``; nothing is recomputed.
"""

from .a_positive_ordering import draw_metric_at_k
from .c_separation import draw_ranking_bars, draw_roc_curves
from .d_filtering import draw_kept_pairs_by_stage, draw_metric_by_stage
from .grid import Panel, plot_grid

__all__ = [
    "Panel",
    "draw_kept_pairs_by_stage",
    "draw_metric_at_k",
    "draw_metric_by_stage",
    "draw_ranking_bars",
    "draw_roc_curves",
    "plot_grid",
]
