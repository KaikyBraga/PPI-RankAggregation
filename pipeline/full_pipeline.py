"""
Aggregation pipeline: the three stages applied in sequence.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping

import pandas as pd

from .a_thresholding import individual_thresholding
from .b_consensus import agreement, consensus_filter
from .c_rank_aggregation import robust_rank_aggregation
from scripts.data import PAIR, build_score_matrix

logger = logging.getLogger(__name__)

DEFAULT_MIN_AGREEMENT = 3


@dataclass
class PipelineConfig:
    """Hyperparameters: tau_i for each predictor and the minimum agreement c."""

    thresholds: dict[str, float]
    min_agreement: int = DEFAULT_MIN_AGREEMENT

    def validate(self, predictors: Iterable[str]) -> None:
        predictors = set(predictors)
        missing = predictors - set(self.thresholds)
        unknown = set(self.thresholds) - predictors
        if missing or unknown:
            raise ValueError(
                "Thresholds must cover exactly the input predictors. "
                f"Missing thresholds: {sorted(missing)}; unknown predictors: {sorted(unknown)}."
            )
        m = len(predictors)
        if not 1 <= self.min_agreement <= m:
            raise ValueError(f"c must be between 1 and m={m}, got {self.min_agreement}.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PipelineResult:
    """Final ranking and the number of pairs left after each stage.

    ``ranking`` columns: rank, p1, p2, rho, agreement and, for each predictor j,
    rank_<j> (position in its full ranking) and r_<j> (normalized position used by RRA).
    """

    ranking: pd.DataFrame
    stage_counts: dict[str, Any] = field(default_factory=dict)


def run_pipeline(predictions: Mapping[str, pd.DataFrame], config: PipelineConfig) -> PipelineResult:
    config.validate(predictions)

    scores = build_score_matrix(predictions)
    selected = individual_thresholding(scores, config.thresholds)
    filtered = consensus_filter(selected, config.min_agreement)
    aggregated = robust_rank_aggregation(scores, filtered)

    ranking = final_ranking(aggregated, agreement(filtered))
    counts = stage_counts(scores, selected, filtered)
    if ranking.empty:
        logger.warning("No pair passed the consensus filter (c=%d).", config.min_agreement)
    logger.info("N=%d candidates, %d after consensus (c=%d).", len(scores), len(filtered), config.min_agreement)
    return PipelineResult(ranking=ranking, stage_counts=counts)


def final_ranking(aggregated: pd.DataFrame, m_of_pair: pd.Series) -> pd.DataFrame:
    """Sort by rho; ties go to the pair with larger M(p), then to the pair identifier."""
    ranking = aggregated.join(m_of_pair).reset_index()
    ranking = ranking[[*PAIR, "rho", "agreement", *[c for c in aggregated.columns if c != "rho"]]]
    ranking = ranking.sort_values(
        ["rho", "agreement", *PAIR], ascending=[True, False, True, True], kind="mergesort"
    ).reset_index(drop=True)
    ranking.insert(0, "rank", range(1, len(ranking) + 1))
    return ranking


def stage_counts(scores: pd.DataFrame, selected: pd.DataFrame, filtered: pd.DataFrame) -> dict[str, Any]:
    return {
        "n_candidates": len(scores),
        "n_predictors": scores.shape[1],
        "selected_per_predictor": {name: int(n) for name, n in selected.sum().items()},
        "n_after_consensus": len(filtered),
    }
