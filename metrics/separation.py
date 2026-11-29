from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

def roc_auc(positions: np.ndarray, is_positive: np.ndarray) -> float:
    is_positive = np.asarray(is_positive, dtype=bool)
    n_pos = int(is_positive.sum())
    n_neg = len(is_positive) - n_pos
    ranks = rankdata(-np.asarray(positions, dtype=float))
    return float((ranks[is_positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

def roc_curve(positions: np.ndarray, is_positive: np.ndarray) -> pd.DataFrame:
    positions = np.asarray(positions, dtype=float)
    is_positive = np.asarray(is_positive, dtype=bool)
    order = np.argsort(positions, kind="mergesort")
    positions, is_positive = positions[order], is_positive[order]

    group_end = np.append(positions[1:] != positions[:-1], True)
    tpr = np.cumsum(is_positive)[group_end] / is_positive.sum()
    fpr = np.cumsum(~is_positive)[group_end] / (~is_positive).sum()
    return pd.DataFrame({"fpr": np.r_[0.0, fpr], "tpr": np.r_[0.0, tpr]})
