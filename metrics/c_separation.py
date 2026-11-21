"""Separation between positives and negatives.

    AUC = 1/(n_+ n_-) sum_{p in +} sum_{q in -} ( 1[pos(p) < pos(q)] + 1/2 1[pos(p) = pos(q)] )

The ROC curve plots the fraction of positives retrieved against the fraction of negatives
admitted while walking down the ranking.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def roc_auc(positions: np.ndarray, is_positive: np.ndarray) -> float:
    """Normalized Mann-Whitney statistic; average ranks make each tie count 1/2."""
    is_positive = np.asarray(is_positive, dtype=bool)
    n_pos = int(is_positive.sum())
    n_neg = len(is_positive) - n_pos
    ranks = rankdata(-np.asarray(positions, dtype=float))
    return float((ranks[is_positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def roc_curve(positions: np.ndarray, is_positive: np.ndarray) -> pd.DataFrame:
    """One point per distinct position, from (0, 0) to (1, 1)."""
    positions = np.asarray(positions, dtype=float)
    is_positive = np.asarray(is_positive, dtype=bool)
    order = np.argsort(positions, kind="mergesort")
    positions, is_positive = positions[order], is_positive[order]

    group_end = np.append(positions[1:] != positions[:-1], True)
    tpr = np.cumsum(is_positive)[group_end] / is_positive.sum()
    fpr = np.cumsum(~is_positive)[group_end] / (~is_positive).sum()
    return pd.DataFrame({"fpr": np.r_[0.0, fpr], "tpr": np.r_[0.0, tpr]})
