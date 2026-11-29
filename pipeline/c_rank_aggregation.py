from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import beta

MISSING_RANK = 1.0

def robust_rank_aggregation(scores: pd.DataFrame, filtered: pd.DataFrame) -> pd.DataFrame:
    rank = full_rankings(scores).loc[filtered.index]
    r = normalized_positions(rank, filtered, n_candidates=len(scores))

    result = pd.DataFrame({"rho": rho_scores(r.to_numpy())}, index=filtered.index)
    for name in scores.columns:
        result[f"rank_{name}"] = rank[name]
        result[f"r_{name}"] = r[name]
    return result

def full_rankings(scores: pd.DataFrame) -> pd.DataFrame:
    return scores.rank(axis=0, method="average", ascending=False, na_option="keep")

def normalized_positions(rank: pd.DataFrame, selected: pd.DataFrame, n_candidates: int) -> pd.DataFrame:
    if n_candidates <= 0:
        raise ValueError("The number of candidates N must be positive.")
    selected_rank = rank.where(selected)
    if (selected_rank.isna() & selected).any(axis=None):
        raise ValueError("Every selected pair must have a rank.")
    if ((selected_rank < 1) | (selected_rank > n_candidates)).any(axis=None):
        raise ValueError(f"Ranks must lie in [1, N={n_candidates}].")
    return (selected_rank / n_candidates).fillna(MISSING_RANK)

def order_statistic_probabilities(sorted_r: np.ndarray) -> np.ndarray:
    sorted_r = np.atleast_2d(np.asarray(sorted_r, dtype=float))
    m = sorted_r.shape[1]
    k = np.arange(1, m + 1)
    return beta.cdf(sorted_r, k, m - k + 1)

def rho_scores(r: np.ndarray, bonferroni: bool = True) -> np.ndarray:
    r = np.atleast_2d(np.asarray(r, dtype=float))
    if np.isnan(r).any():
        raise ValueError("Normalized positions must not contain NaN; missing ones must be 1.")
    if ((r < 0) | (r > 1)).any():
        raise ValueError("Normalized positions must lie in [0, 1].")
    if r.shape[0] == 0:
        return np.empty(0)

    m = r.shape[1]
    rho = order_statistic_probabilities(np.sort(r, axis=1)).min(axis=1)
    if bonferroni:
        rho = np.minimum(1.0, m * rho)
    return rho
