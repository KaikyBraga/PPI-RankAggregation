"""Stage 1 - Individual thresholding.

Each predictor applies its own confidence threshold to select protein pairs.
A pair p is retained by predictor i if S_i(p) >= tau_i.

This produces a separate list of selected pairs for each predictor. Thresholds
are determined during validation (see ``threshold_calibration.py``).
"""

from __future__ import annotations
from typing import Mapping
import pandas as pd


def individual_thresholding(scores: pd.DataFrame, thresholds: Mapping[str, float]) -> pd.DataFrame:
    missing = [name for name in scores.columns if name not in thresholds]
    if missing:
        raise ValueError(f"No threshold given for predictors {missing}.")
    tau = pd.Series({name: float(thresholds[name]) for name in scores.columns})
    return scores.ge(tau, axis="columns")
