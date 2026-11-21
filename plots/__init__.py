"""Figures of the evaluation metrics, in the order of the report's evaluation section.

    style.py                 manuscript rcParams, Okabe-Ito palette, figure sizes, export
    a_positive_ordering.py   one @K metric compared across methods
    c_separation.py          ROC curves; AP bars; AUC bars
    d_filtering.py           PC by stage, TNR by stage, pairs kept by stage

Each figure compares methods or pipeline stages on a single metric.
The figures read the CSVs written by ``python -m metrics``; nothing is recomputed.
"""

from .a_positive_ordering import plot_metric_at_k_comparison
from .c_separation import plot_ranking_bars, plot_roc_curves
from .d_filtering import plot_kept_pairs_by_stage, plot_metric_by_stage

__all__ = [
    "plot_kept_pairs_by_stage",
    "plot_metric_at_k_comparison",
    "plot_metric_by_stage",
    "plot_ranking_bars",
    "plot_roc_curves",
]
