from __future__ import annotations

import logging

import pandas as pd

from scripts.config import ExperimentConfig
from scripts.data import build_score_matrix, load_labels, read_predictor_csv

logger = logging.getLogger(__name__)

def load_organism(config: ExperimentConfig, organism: str):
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
