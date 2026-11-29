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
