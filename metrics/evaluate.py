"""Metrics of the four evaluated objects.

    full_ranking   ranking of predictor i by S_i(p)      -> ordering metrics
    threshold      list of predictor i after tau_i       -> PC and TNR
    consensus      pairs left after M(p) >= c            -> PC and TNR
    final          final list ordered by rho             -> both
"""

from __future__ import annotations

import logging
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from metrics.a_positive_ordering import average_precision, precision_at_k, recall_at_k
from metrics.b_negative_ordering import false_discovery_rate_at_k, false_positive_rate_at_k
from metrics.c_separation import roc_auc, roc_curve
from metrics.conventions import all_positions, class_counts, ordered_labels, prevalence
from metrics.d_filtering import confusion, pairs_completeness, true_negative_rate
from pipeline.a_thresholding import individual_thresholding
from pipeline.b_consensus import agreement, consensus_filter
from pipeline.c_rank_aggregation import full_rankings, robust_rank_aggregation
from pipeline.full_pipeline import PipelineConfig, final_ranking
from scripts.data import PAIR, build_score_matrix

logger = logging.getLogger(__name__)


def ranking_metrics(positions: pd.Series, labels: pd.Series, ks: Iterable[int]) -> dict[str, float]:
    n_pos, n_neg = class_counts(labels)
    y = ordered_labels(positions, labels)

    row = {"size": len(y)}
    for at_k in _at_k_table(y, list(ks), n_pos, n_neg).itertuples(index=False):
        row[f"P@{at_k.k}"] = at_k.P
        row[f"R@{at_k.k}"] = at_k.R
        row[f"FDR@{at_k.k}"] = at_k.FDR
        row[f"FPR@{at_k.k}"] = at_k.FPR
    row["AP"] = average_precision(y, n_pos)
    row["AUC"] = roc_auc(all_positions(positions, labels), labels.to_numpy() == 1)
    return row


def at_k_curves(positions: pd.Series, labels: pd.Series, k_max: int) -> pd.DataFrame:
    """P@K, R@K, FDR@K and FPR@K for every K = 1..k_max."""
    n_pos, n_neg = class_counts(labels)
    y = ordered_labels(positions, labels)
    return _at_k_table(y, np.arange(1, k_max + 1), n_pos, n_neg)


def _at_k_table(y: np.ndarray, k: Iterable[int], n_pos: int, n_neg: int) -> pd.DataFrame:
    k = np.asarray(k)
    return pd.DataFrame({
        "k": k,
        "P": precision_at_k(y, k),
        "R": recall_at_k(y, k, n_pos),
        "FDR": false_discovery_rate_at_k(y, k),
        "FPR": false_positive_rate_at_k(y, k, n_neg),
    })


def filter_metrics(kept: pd.Index, labels: pd.Series) -> dict[str, float]:
    c = confusion(kept, labels)
    return {
        "size": c.vp + c.fp,
        "VP": c.vp,
        "FP": c.fp,
        "FN": c.fn,
        "VN": c.vn,
        "PC": pairs_completeness(kept, labels),
        "TNR": true_negative_rate(kept, labels),
    }


def evaluate(
    predictions: Mapping[str, pd.DataFrame],
    labels: pd.Series,
    config: PipelineConfig,
    ks: Iterable[int],
    k_max: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Metrics table (one row per object), ROC points and @K curves of the rankings.

    The @K curves go from K = 1 to ``k_max`` (default: N).
    """
    ks = list(ks)
    k_max = len(labels) if k_max is None else k_max
    config.validate(predictions)

    scores = build_score_matrix(predictions)
    unlabeled = scores.index.difference(labels.index)
    if len(unlabeled):
        logger.warning("%d scored pairs have no label and are ignored.", len(unlabeled))

    rank = full_rankings(scores)
    selected = individual_thresholding(scores, config.thresholds)
    filtered = consensus_filter(selected, config.min_agreement)
    final = final_ranking(robust_rank_aggregation(scores, filtered), agreement(filtered))
    final_positions = final.set_index(list(PAIR))["rank"]

    base = {"N": len(labels), "prevalence": prevalence(labels)}
    rows, roc, at_k = [], [], []

    for name in scores.columns:
        positions = rank[name].dropna()
        rows.append({"object": "full_ranking", "predictor": name, **base, **ranking_metrics(positions, labels, ks)})
        roc.append(_tagged("full_ranking", name, _roc_points(positions, labels)))
        at_k.append(_tagged("full_ranking", name, at_k_curves(positions, labels, k_max)))

    for name in scores.columns:
        kept = selected.index[selected[name]]
        rows.append({"object": "threshold", "predictor": name, **base, **filter_metrics(kept, labels)})

    rows.append({"object": "consensus", "predictor": None, **base, **filter_metrics(filtered.index, labels)})

    rows.append({
        "object": "final",
        "predictor": None,
        **base,
        **ranking_metrics(final_positions, labels, ks),
        **filter_metrics(final_positions.index, labels),
    })
    roc.append(_tagged("final", None, _roc_points(final_positions, labels)))
    at_k.append(_tagged("final", None, at_k_curves(final_positions, labels, k_max)))

    return pd.DataFrame(rows), pd.concat(roc, ignore_index=True), pd.concat(at_k, ignore_index=True)


def _roc_points(positions: pd.Series, labels: pd.Series) -> pd.DataFrame:
    return roc_curve(all_positions(positions, labels), labels.to_numpy() == 1)


def _tagged(obj: str, predictor: str | None, frame: pd.DataFrame) -> pd.DataFrame:
    frame.insert(0, "predictor", predictor)
    frame.insert(0, "object", obj)
    return frame
