"""Ordering of the positives.

    P@K = (1/K)   sum_{t<=K} y_t
    R@K = (1/n_+) sum_{t<=K} y_t
    AP  = (1/n_+) sum_t y_t * P@t

If L has fewer than K pairs, the missing positions count as negatives.
Positives removed from L contribute zero to AP.
K may be a single cutoff or an array of cutoffs.
"""

from __future__ import annotations
import numpy as np

from metrics.conventions import hits_at_k


def precision_at_k(y: np.ndarray, k: int | np.ndarray) -> np.ndarray:
    return hits_at_k(y, k) / np.asarray(k)


def recall_at_k(y: np.ndarray, k: int | np.ndarray, n_pos: int) -> np.ndarray:
    return hits_at_k(y, k) / n_pos


def average_precision(y: np.ndarray, n_pos: int) -> float:
    precision = precision_at_k(y, np.arange(1, len(y) + 1))
    return float((y * precision).sum() / n_pos)
