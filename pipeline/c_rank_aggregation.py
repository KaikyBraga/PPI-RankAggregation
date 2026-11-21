"""Stage 3 - Rank aggregation using Robust Rank Aggregation (RRA).

For each pair, collect its normalized rank across all predictors. Ranks are
calculated over the full set of candidate pairs, with 1 representing the
highest score. If a predictor did not select a pair, its rank is set to 1.

RRA evaluates how likely it is to obtain such a set of ranks under a random
ranking model. It considers the ordered ranks and takes the smallest
probability across all possible agreement levels, applying a Bonferroni
correction.

The resulting rho score measures how consistently a pair ranks near the
top across predictors. Lower values indicate stronger agreement.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import beta

MISSING_RANK = 1.0


def robust_rank_aggregation(scores: pd.DataFrame, filtered: pd.DataFrame) -> pd.DataFrame:
    """RRA score rho of every pair that survived the consensus filter.

    Args:
        scores: Score matrix S of all N candidate pairs (used for the full rankings).
        filtered: Selection matrix restricted to the remaining pairs (output of stage 2).

    Returns a frame indexed by pair with ``rho`` and, for each predictor j,
    ``rank_<j>`` (position in its full ranking) and ``r_<j>`` (normalized position used by RRA).
    """
    rank = full_rankings(scores).loc[filtered.index]
    r = normalized_positions(rank, filtered, n_candidates=len(scores))

    result = pd.DataFrame({"rho": rho_scores(r.to_numpy())}, index=filtered.index)
    for name in scores.columns:
        result[f"rank_{name}"] = rank[name]
        result[f"r_{name}"] = r[name]
    return result


def full_rankings(scores: pd.DataFrame) -> pd.DataFrame:
    """rank_j(p): position of each pair in each predictor's ranking (1 = highest score).

    Tied scores share the average of the positions they span; unscored pairs get NaN.
    """
    return scores.rank(axis=0, method="average", ascending=False, na_option="keep")


def normalized_positions(rank: pd.DataFrame, selected: pd.DataFrame, n_candidates: int) -> pd.DataFrame:
    """r_j = rank_j(p) / N where predictor j selected p, and 1 otherwise."""
    if n_candidates <= 0:
        raise ValueError("The number of candidates N must be positive.")
    selected_rank = rank.where(selected)
    if (selected_rank.isna() & selected).any(axis=None):
        raise ValueError("Every selected pair must have a rank.")
    if ((selected_rank < 1) | (selected_rank > n_candidates)).any(axis=None):
        raise ValueError(f"Ranks must lie in [1, N={n_candidates}].")
    return (selected_rank / n_candidates).fillna(MISSING_RANK)


def order_statistic_probabilities(sorted_r: np.ndarray) -> np.ndarray:
    """pi_{k,m}(r_(k)) for k = 1..m, given rows of normalized positions sorted increasingly."""
    sorted_r = np.atleast_2d(np.asarray(sorted_r, dtype=float))
    m = sorted_r.shape[1]
    k = np.arange(1, m + 1)
    return beta.cdf(sorted_r, k, m - k + 1)


def rho_scores(r: np.ndarray, bonferroni: bool = True) -> np.ndarray:
    """rho of each row of a matrix of normalized positions (pairs x predictors)."""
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
