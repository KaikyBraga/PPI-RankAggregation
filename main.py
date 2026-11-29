from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")

from metrics.__main__ import AT_K_FILENAME, METRICS_FILENAME, ROC_FILENAME
from metrics.evaluate import evaluate
from pipeline.full_pipeline import PipelineConfig
from pipeline.threshold_calibration import ThresholdFile, calibrate_thresholds, save_thresholds
from plots.__main__ import render_all
from plots.grid import Panel
from scripts.config import ExperimentConfig, load_config
from scripts.data import file_hashes, write_ranking
from scripts.organisms import load_organism, validation_pool

logger = logging.getLogger(__name__)

def run(config: ExperimentConfig) -> None:
    scores, labels, score_paths, label_paths = validation_pool(config)
    results = calibrate_thresholds(scores, labels, beta=config.beta)
    thresholds = {name: result.threshold for name, result in results.items()}

    out = config.out_dir
    save_thresholds(
        out / "thresholds.json",
        ThresholdFile(
            thresholds=thresholds,
            beta=config.beta,
            calibration={name: vars(result) for name, result in results.items()},
            provenance={
                "validation": list(config.validation),
                "scores": file_hashes(score_paths),
                "labels": file_hashes(label_paths),
            },
        ),
    )
    logger.info("Thresholds written to %s", out / "thresholds.json")

    pipeline = PipelineConfig(thresholds=thresholds)
    panels: dict[str, Panel] = {}
    for organism in (*config.validation, *config.test):
        table, roc, at_k = _evaluate(config, organism, pipeline, out / "tables" / organism)
        panels[organism] = Panel(table, roc, at_k, validation=organism in config.validation)

    render_all(panels, out / "figures", config.log_k)
    logger.info("Figures written to %s", out / "figures")

def _evaluate(
    config: ExperimentConfig, organism: str, pipeline: PipelineConfig, out_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    predictions, labels, _, _ = load_organism(config, organism)
    thresholds = {name: pipeline.thresholds[name] for name in predictions if name in pipeline.thresholds}
    left_out = sorted(set(predictions) - set(thresholds))
    if left_out:
        logger.warning("%s: %s were not calibrated and are left out.", organism, ", ".join(left_out))
    if not thresholds:
        raise FileNotFoundError(f"No calibrated predictor scores found for {organism}.")
    predictions = {name: predictions[name] for name in thresholds}
    pipeline = PipelineConfig(thresholds=thresholds)
    table, roc, at_k = evaluate(predictions, labels, pipeline, config.k, config.k_max)
    write_ranking(table, out_dir / METRICS_FILENAME)
    write_ranking(roc, out_dir / ROC_FILENAME)
    write_ranking(at_k, out_dir / AT_K_FILENAME)
    logger.info("Evaluated %s (%d pairs) in %s.", organism, len(labels), out_dir)
    return table, roc, at_k

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Calibrate on validation and evaluate every organism.")
    parser.add_argument("--config", default="config.yaml", help="experiment configuration YAML")
    return parser

def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        run(load_config(args.config))
    except (ValueError, FileNotFoundError) as exc:
        logging.error("%s", exc)
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
