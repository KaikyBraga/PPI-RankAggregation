"""Stage 2 - Consensus filter.

Count how many predictors selected each pair. A pair is kept if it appears
in at least c of the m predictor lists and removed otherwise.

The filter is applied to all lists, but a retained pair does not need to
appear in every list.
"""

from __future__ import annotations
import pandas as pd


def agreement(selected: pd.DataFrame) -> pd.Series:
    """Count how many predictors selected each pair."""
    return selected.sum(axis=1).astype(int).rename("agreement")


def consensus_filter(selected: pd.DataFrame, min_agreement: int) -> pd.DataFrame:
    """Remove pairs selected by fewer than min_agreement predictors.

    Args:
        selected: Boolean selection matrix (pairs x predictors).
        min_agreement: Minimum number of predictors that must select a pair.

    Returns:
        Selection matrix containing only pairs that meet the agreement threshold.
    """
    n_predictors = selected.shape[1]

    if not 1 <= min_agreement <= n_predictors:
        raise ValueError(
            f"min_agreement must be between 1 and {n_predictors}, "
            f"got {min_agreement}."
        )

    keep = selected.sum(axis=1) >= min_agreement
    return selected.loc[keep]
