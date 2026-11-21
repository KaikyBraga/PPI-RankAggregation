"""Thresholds and filtering.

VP and FP are the positives and negatives kept by a filter, FN and VN the removed ones.

    PC  = VP / n_+
    TNR = VN / n_-
"""

from __future__ import annotations
from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class Confusion:
    vp: int
    fp: int
    fn: int
    vn: int


def confusion(kept: pd.Index, labels: pd.Series) -> Confusion:
    is_kept = labels.index.isin(kept)
    is_positive = labels.to_numpy() == 1
    return Confusion(
        vp=int((is_kept & is_positive).sum()),
        fp=int((is_kept & ~is_positive).sum()),
        fn=int((~is_kept & is_positive).sum()),
        vn=int((~is_kept & ~is_positive).sum()),
    )


def pairs_completeness(kept: pd.Index, labels: pd.Series) -> float:
    c = confusion(kept, labels)
    return c.vp / (c.vp + c.fn)


def true_negative_rate(kept: pd.Index, labels: pd.Series) -> float:
    c = confusion(kept, labels)
    return c.vn / (c.vn + c.fp)
