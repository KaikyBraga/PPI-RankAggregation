"""Validation step - choosing the threshold tau_i of each predictor.

Before aggregation, each predictor labels a pair as a potential interaction when
S_i(p) >= tau_i. On the validation organism, tau_i is the score that maximizes the
generalized F-score of that rule,

    F_beta = (1 + beta^2) * P * R / (beta^2 * P + R),

where P is the precision and R the recall. beta < 1 favors precision; the default
beta = 0.25 keeps few false positives in the lists that feed the consensus.

The thresholds are saved to a JSON file and applied unchanged to the test organisms.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_BETA = 0.25


@dataclass(frozen=True)
class ThresholdResult:
    """Best threshold of one predictor and its validation metrics."""

    threshold: float
    f_beta: float
    precision: float
    recall: float
    n_selected: int


@dataclass
class ThresholdFile:
    """Content of the thresholds JSON: tau_i per predictor plus how they were obtained."""

    thresholds: dict[str, float]
    beta: float = DEFAULT_BETA
    calibration: dict[str, dict[str, float]] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)


def calibrate_thresholds(
    scores: pd.DataFrame, labels: pd.Series, beta: float = DEFAULT_BETA
) -> dict[str, ThresholdResult]:
    """Choose tau_i independently for each predictor (column of the score matrix)."""
    unlabeled = scores.index.difference(labels.index)
    if len(unlabeled):
        logger.warning("%d scored pairs have no label and are ignored in calibration.", len(unlabeled))

    results = {}
    for name in scores.columns:
        results[name] = best_threshold(scores[name], labels, beta)
        r = results[name]
        logger.info(
            "Predictor '%s': tau=%.6g, F_%g=%.4f (precision=%.4f, recall=%.4f, selected=%d)",
            name, r.threshold, beta, r.f_beta, r.precision, r.recall, r.n_selected,
        )
    return results


def best_threshold(scores: pd.Series, labels: pd.Series, beta: float = DEFAULT_BETA) -> ThresholdResult:
    """Threshold that maximizes F_beta of the rule S(p) >= tau against the labels.

    Every distinct score is a candidate threshold. Labeled positives without a score count
    as false negatives. When several thresholds reach the maximum F_beta, the highest
    (most conservative) one is returned.
    """
    if beta <= 0:
        raise ValueError("beta must be positive.")
    n_positives = int(labels.sum())
    if n_positives == 0:
        raise ValueError("The labels contain no positive pairs.")

    aligned = scores.reindex(labels.index)
    has_score = aligned.notna().to_numpy()
    values = aligned.to_numpy(dtype=float)[has_score]
    is_positive = labels.to_numpy(dtype=int)[has_score]
    if values.size == 0:
        raise ValueError("None of the labeled pairs has a score.")

    order = np.argsort(-values, kind="mergesort")
    values, is_positive = values[order], is_positive[order]

    # Selecting S >= tau keeps every pair tied with tau, so each candidate threshold is
    # evaluated at the last position of its group of equal scores.
    group_end = np.append(values[1:] != values[:-1], True)
    candidates = values[group_end]
    true_positives = np.cumsum(is_positive)[group_end]
    n_selected = np.arange(1, values.size + 1)[group_end]

    precision = true_positives / n_selected
    recall = true_positives / n_positives
    f = f_beta_score(precision, recall, beta)

    best = int(np.argmax(f))
    return ThresholdResult(
        threshold=float(candidates[best]),
        f_beta=float(f[best]),
        precision=float(precision[best]),
        recall=float(recall[best]),
        n_selected=int(n_selected[best]),
    )


def f_beta_score(precision: np.ndarray, recall: np.ndarray, beta: float) -> np.ndarray:
    b2 = beta**2
    numerator = (1 + b2) * precision * recall
    denominator = b2 * precision + recall
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominator > 0, numerator / denominator, 0.0)


def save_thresholds(path: str | Path, content: ThresholdFile) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(content), indent=2), encoding="utf-8")


def load_thresholds(path: str | Path) -> ThresholdFile:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "thresholds" not in data:
        raise ValueError(f"{path}: missing 'thresholds' key.")
    return ThresholdFile(
        thresholds={str(k): float(v) for k, v in data["thresholds"].items()},
        beta=float(data.get("beta", DEFAULT_BETA)),
        calibration=dict(data.get("calibration", {})),
        provenance=dict(data.get("provenance", {})),
    )
