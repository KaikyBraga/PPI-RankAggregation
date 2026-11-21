"""Conventions.

Each organism is evaluated with all its N = n_+ + n_- labeled pairs, and phi = n_+ / N.
A list L orders pairs by pos(p), with 1 at the top, and y_t = 1 when the pair at
position t is positive. A pair removed from L counts as not retrieved: it is absent
from y and ties with the other removed pairs at the end of the ranking.
"""

from __future__ import annotations
import numpy as np
import pandas as pd

REMOVED = np.inf


def class_counts(labels: pd.Series) -> tuple[int, int]:
    n_pos = int(labels.sum())
    return n_pos, len(labels) - n_pos


def prevalence(labels: pd.Series) -> float:
    return float(labels.mean())


def ordered_labels(positions: pd.Series, labels: pd.Series) -> np.ndarray:
    """y_t: labels of the pairs in L, sorted by position."""
    positions = positions[positions.index.isin(labels.index)]
    order = positions.sort_values(kind="mergesort").index
    return labels.loc[order].to_numpy(dtype=int)


def hits_at_k(y: np.ndarray, k: int | np.ndarray) -> np.ndarray:
    """sum_{t<=K} y_t for one or many K; positions beyond |L| add nothing."""
    hits = np.r_[0, np.cumsum(y)]
    return hits[np.minimum(np.asarray(k), len(y))]


def all_positions(positions: pd.Series, labels: pd.Series) -> np.ndarray:
    """pos(p) of all N pairs, aligned with ``labels``; removed pairs get REMOVED."""
    return positions.reindex(labels.index).fillna(REMOVED).to_numpy(dtype=float)
