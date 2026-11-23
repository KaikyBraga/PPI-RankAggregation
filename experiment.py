"""Run the experiment described by a configuration file.

    python -m experiment
    python -m experiment --config config.yaml

Thresholds are calibrated on the validation organisms and applied unchanged to every organism.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import pandas as pd
import yaml

matplotlib.use("Agg")

from metrics.__main__ import AT_K_FILENAME, METRICS_FILENAME, ROC_FILENAME
from metrics.evaluate import evaluate
from pipeline.full_pipeline import PipelineConfig
from pipeline.threshold_calibration import ThresholdFile, calibrate_thresholds, save_thresholds
from plots.__main__ import render_all
from plots.grid import Panel
from scripts.data import build_score_matrix, file_hashes, load_labels, read_predictor_csv, write_ranking

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExperimentConfig:
    """Predictors, organisms and hyperparameters of one experiment."""

    scores_dir: Path
    labels_dir: Path
    predictors: list[str]
    validation: list[str]
    test: list[str]
    beta: float
    min_agreement: int
    k: list[int]
    k_max: int | None
    log_k: bool
    out_dir: Path


def load_config(path: str | Path) -> ExperimentConfig:
    """Read the YAML configuration. Relative paths are resolved from the file's directory."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: the configuration must be a mapping.")

    root = path.parent
    try:
        k_max = data.get("k_max")
        config = ExperimentConfig(
            scores_dir=_resolve(root, data["scores_dir"]),
            labels_dir=_resolve(root, data["labels_dir"]),
            predictors=_names(data, "predictors", required=True),
            validation=_names(data, "validation", required=True),
            test=_names(data, "test", required=False),
            beta=_positive(data["beta"], "beta"),
            min_agreement=_at_least_one(data["min_agreement"], "min_agreement"),
            k=_cutoffs(data["k"]),
            k_max=None if k_max is None else _at_least_one(k_max, "k_max"),
            log_k=bool(data.get("log_k", False)),
            out_dir=_resolve(root, data.get("out_dir", "results")),
        )
    except KeyError as exc:
        raise ValueError(f"{path}: missing '{exc.args[0]}'.") from exc
    return config


def load_organism(config: ExperimentConfig, organism: str):
    """Scores and labels of one organism. The predictor name is its directory, not the file name."""
    predictions, score_paths = {}, []
    for name in config.predictors:
        path = config.scores_dir / name / f"{organism}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Input not found: {path}")
        if path.stat().st_size == 0:
            logger.warning("%s: %s has no rows and is left out of %s.", path, name, organism)
            continue
        predictions[name] = read_predictor_csv(path)
        score_paths.append(path)
    if not predictions:
        raise FileNotFoundError(f"No predictor scores found for {organism}.")

    labels_path = config.labels_dir / f"{organism}.csv"
    if not labels_path.is_file():
        raise FileNotFoundError(f"Input not found: {labels_path}")
    return predictions, load_labels(labels_path), score_paths, labels_path


def validation_pool(config: ExperimentConfig):
    """One score matrix and one label series for every validation organism.

    The same pair in two organisms stops the run: the two labels would be mixed.
    """
    matrices, labels, score_paths, label_paths = [], [], [], []
    seen = pd.Index([])
    for organism in config.validation:
        predictions, lab, organism_scores, labels_path = load_organism(config, organism)
        scores = build_score_matrix(predictions)
        pairs = scores.index.union(lab.index)
        overlap = pairs.intersection(seen)
        if len(overlap):
            raise ValueError(f"{organism}: {len(overlap)} pairs also appear in another validation organism.")
        seen = seen.union(pairs)
        matrices.append(scores)
        labels.append(lab)
        score_paths.extend(organism_scores)
        label_paths.append(labels_path)
    return pd.concat(matrices), pd.concat(labels), score_paths, label_paths


def run(config: ExperimentConfig) -> None:
    """Calibrate on the validation organisms, then evaluate validation and test with those thresholds."""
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

    pipeline = PipelineConfig(thresholds=thresholds, min_agreement=config.min_agreement)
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
    pipeline = PipelineConfig(thresholds=thresholds, min_agreement=config.min_agreement)
    table, roc, at_k = evaluate(predictions, labels, pipeline, config.k, config.k_max)
    write_ranking(table, out_dir / METRICS_FILENAME)
    write_ranking(roc, out_dir / ROC_FILENAME)
    write_ranking(at_k, out_dir / AT_K_FILENAME)
    logger.info("Evaluated %s (%d pairs) in %s.", organism, len(labels), out_dir)
    return table, roc, at_k


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="experiment", description="Calibrate on validation and evaluate every organism.")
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


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _names(data: dict, key: str, required: bool = True) -> list[str]:
    value = data[key]
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise ValueError(f"{key} must be a list of names.")
    if required and not value:
        raise ValueError(f"{key} must list at least one name.")
    if len(value) != len(set(value)):
        raise ValueError(f"{key} contains duplicate names.")
    return value


def _positive(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"{name} must be positive.")
    return float(value)


def _at_least_one(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1.")
    return value


def _cutoffs(value) -> list[int]:
    if not isinstance(value, list) or not value or any(_invalid_cutoff(item) for item in value):
        raise ValueError("k must be a list of integers >= 1.")
    return list(value)


def _invalid_cutoff(value) -> bool:
    return isinstance(value, bool) or not isinstance(value, int) or value < 1


if __name__ == "__main__":
    sys.exit(main())
