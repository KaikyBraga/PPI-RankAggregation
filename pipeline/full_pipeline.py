from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping

import pandas as pd

from .a_thresholding import individual_thresholding
from .c_rank_aggregation import robust_rank_aggregation
from scripts.data import PAIR, build_score_matrix

logger = logging.getLogger(__name__)

@dataclass
class PipelineConfig:

    thresholds: dict[str, float]

    def validate(self, predictors: Iterable[str]) -> None:
        predictors = set(predictors)
        missing = predictors - set(self.thresholds)
        unknown = set(self.thresholds) - predictors
        if missing or unknown:
            raise ValueError(
                "Thresholds must cover exactly the input predictors. "
                f"Missing thresholds: {sorted(missing)}; unknown predictors: {sorted(unknown)}."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

@dataclass
class PipelineResult:

    ranking: pd.DataFrame
    stage_counts: dict[str, Any] = field(default_factory=dict)

def run_pipeline(predictions: Mapping[str, pd.DataFrame], config: PipelineConfig) -> PipelineResult:
    config.validate(predictions)

    scores = build_score_matrix(predictions)
    selected = individual_thresholding(scores, config.thresholds)
    retained = selected.loc[selected.any(axis=1)]
    aggregated = robust_rank_aggregation(scores, retained)

    ranking = final_ranking(aggregated, agreement(retained))
    counts = stage_counts(scores, selected, retained)
    if ranking.empty:
        logger.warning("No pair passed individual thresholding.")
    logger.info("N=%d candidates, %d after thresholding.", len(scores), len(retained))
    return PipelineResult(ranking=ranking, stage_counts=counts)

def agreement(selected: pd.DataFrame) -> pd.Series:
    return selected.sum(axis=1).astype(int).rename("agreement")

def final_ranking(aggregated: pd.DataFrame, m_of_pair: pd.Series) -> pd.DataFrame:
    ranking = aggregated.join(m_of_pair).reset_index()
    ranking = ranking[[*PAIR, "rho", "agreement", *[c for c in aggregated.columns if c != "rho"]]]
    ranking = ranking.sort_values(
        ["rho", "agreement", *PAIR], ascending=[True, False, True, True], kind="mergesort"
    ).reset_index(drop=True)
    ranking.insert(0, "rank", range(1, len(ranking) + 1))
    return ranking

def stage_counts(scores: pd.DataFrame, selected: pd.DataFrame, retained: pd.DataFrame) -> dict[str, Any]:
    return {
        "n_candidates": len(scores),
        "n_predictors": scores.shape[1],
        "selected_per_predictor": {name: int(n) for name, n in selected.sum().items()},
        "n_after_threshold": len(retained),
    }
