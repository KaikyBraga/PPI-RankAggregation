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
    positions = positions[positions.index.isin(labels.index)]
    order = positions.sort_values(kind="mergesort").index
    return labels.loc[order].to_numpy(dtype=int)

def hits_at_k(y: np.ndarray, k: int | np.ndarray) -> np.ndarray:
    hits = np.r_[0, np.cumsum(y)]
    return hits[np.minimum(np.asarray(k), len(y))]

def all_positions(positions: pd.Series, labels: pd.Series) -> np.ndarray:
    return positions.reindex(labels.index).fillna(REMOVED).to_numpy(dtype=float)
