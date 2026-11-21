"""Ordering of the negatives.

    FDR@K = (1/K)   sum_{t<=K} (1 - y_t)
    FPR@K = (1/n_-) sum_{t<=K} (1 - y_t)

Lower is better. As in P@K, missing positions of a list shorter than K count as negatives.
K may be a single cutoff or an array of cutoffs.
"""

from __future__ import annotations
import numpy as np

from metrics.conventions import hits_at_k


def false_discovery_rate_at_k(y: np.ndarray, k: int | np.ndarray) -> np.ndarray:
    k = np.asarray(k)
    return (k - hits_at_k(y, k)) / k


def false_positive_rate_at_k(y: np.ndarray, k: int | np.ndarray, n_neg: int) -> np.ndarray:
    k = np.asarray(k)
    return (k - hits_at_k(y, k)) / n_neg
