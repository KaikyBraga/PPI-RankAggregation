from __future__ import annotations
from typing import Mapping
import pandas as pd

def individual_thresholding(scores: pd.DataFrame, thresholds: Mapping[str, float]) -> pd.DataFrame:
    missing = [name for name in scores.columns if name not in thresholds]
    if missing:
        raise ValueError(f"No threshold given for predictors {missing}.")
    tau = pd.Series({name: float(thresholds[name]) for name in scores.columns})
    return scores.ge(tau, axis="columns")
