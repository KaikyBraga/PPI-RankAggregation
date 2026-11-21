"""Aggregation pipeline for protein-protein interaction (PPI) predictors.

Module layout, in the order the pipeline runs:

    threshold_calibration.py   validation: choose tau_i maximizing F_beta
    a_thresholding.py          stage 1: S_i(p) >= tau_i
    b_consensus.py             stage 2: M(p) >= c
    c_rank_aggregation.py      stage 3: Robust Rank Aggregation (rho)
    full_pipeline.py           runs the three stages in sequence
    scripts/data.py            reading the CSVs and writing the outputs
    __main__.py                command line interface
"""

from .full_pipeline import PipelineConfig, PipelineResult, run_pipeline
from .threshold_calibration import ThresholdFile, calibrate_thresholds, load_thresholds, save_thresholds

__all__ = [
    "PipelineConfig",
    "PipelineResult",
    "ThresholdFile",
    "calibrate_thresholds",
    "load_thresholds",
    "run_pipeline",
    "save_thresholds",
]
