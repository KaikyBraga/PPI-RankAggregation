
"""Input and output utilities for the PPI prediction pipeline."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

logger = logging.getLogger(__name__)

PAIR = ("p1", "p2")
PREDICTION_COLUMNS = (*PAIR, "score")
LABEL_COLUMNS = (*PAIR, "label")


# --- Predictions ----------------------------------------------------------------


def load_predictions(
    inputs: Iterable[str | Path],
    exclude: Iterable[str | Path] = (),
) -> tuple[dict[str, pd.DataFrame], list[Path]]:
    """Load predictor CSVs, using each filename as its predictor name."""
    files = _resolve_input_files(inputs, exclude)
    predictions = {}

    for path in files:
        name = path.stem

        if name in predictions:
            raise ValueError(f"Duplicate predictor name '{name}': {path}")

        predictions[name] = read_predictor_csv(path)
        logger.info("Loaded %s: %d pairs", name, len(predictions[name]))

    return predictions, files


def read_predictor_csv(path: str | Path) -> pd.DataFrame:
    """Read predictions, canonicalize pairs and keep the highest duplicate score."""
    path = Path(path)
    df = _read_csv(path, PREDICTION_COLUMNS)

    df["score"] = pd.to_numeric(df["score"], errors="raise")
    missing = df["score"].isna()

    if missing.any():
        logger.warning("%s: dropping %d rows without scores.", path, missing.sum())
        df = df.loc[~missing]

    df = _canonical_pairs(df)

    duplicates = df.duplicated(PAIR, keep=False)
    if duplicates.any():
        count = df.loc[duplicates, list(PAIR)].drop_duplicates().shape[0]
        logger.warning("%s: keeping the highest score for %d duplicated pairs.", path, count)

        df = (
            df.sort_values("score", ascending=False, kind="stable")
            .drop_duplicates(PAIR)
        )

    return df.reset_index(drop=True)


def build_score_matrix(
    predictions: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Build a pair-by-predictor score matrix using the union of candidate pairs."""
    if not predictions:
        raise ValueError("No predictor results provided.")

    columns = {
        name: df.set_index(list(PAIR))["score"].rename(name)
        for name, df in predictions.items()
    }

    scores = pd.concat(columns.values(), axis=1).sort_index()

    if scores.empty:
        raise ValueError("No candidate pairs found in the inputs.")

    for name, count in scores.isna().sum().items():
        if count:
            logger.warning(
                "%s: missing scores for %d of %d candidate pairs.",
                name, count, len(scores),
            )

    return scores


# --- Ground truth ---------------------------------------------------------------


def load_labels(path: str | Path) -> pd.Series:
    """Load binary ground-truth labels indexed by canonical protein pairs."""
    path = Path(path)
    df = _read_csv(path, LABEL_COLUMNS)

    labels = pd.to_numeric(df["label"], errors="coerce")

    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError(f"{path}: labels must contain only 0 and 1.")

    df["label"] = labels.astype(int)
    df = _canonical_pairs(df)

    conflicts = df.groupby(list(PAIR))["label"].nunique()
    conflicts = conflicts[conflicts > 1]

    if not conflicts.empty:
        raise ValueError(
            f"{path}: {len(conflicts)} pairs have conflicting labels."
        )

    return df.drop_duplicates(PAIR).set_index(list(PAIR))["label"]


# --- Outputs --------------------------------------------------------------------


def write_ranking(ranking: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(path, index=False)


def write_json(content: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(content, indent=2, default=str),
        encoding="utf-8",
    )


def sha256(path: str | Path) -> str:
    """Calculate the SHA-256 checksum of a file."""
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def file_hashes(files: Iterable[str | Path]) -> dict[str, str]:
    """Return SHA-256 checksums for multiple files."""
    return {str(path): sha256(path) for path in map(Path, files)}


# --- Internal helpers -----------------------------------------------------------


def _resolve_input_files(
    inputs: Iterable[str | Path],
    exclude: Iterable[str | Path] = (),
) -> list[Path]:
    """Resolve CSV files from input paths, excluding specified files."""
    excluded = {Path(path).resolve() for path in exclude}
    files = []

    for item in inputs:
        path = Path(item)

        if path.is_dir():
            candidates = sorted(path.glob("*.csv"))
        elif path.is_file():
            candidates = [path]
        else:
            raise FileNotFoundError(f"Input not found: {path}")

        files.extend(
            file for file in candidates
            if file.resolve() not in excluded
        )

    if not files:
        raise ValueError("No input CSV files found.")

    return files


def _read_csv(path: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    """Read a CSV and validate its required columns and protein identifiers."""
    df = pd.read_csv(path, dtype={"p1": str, "p2": str})
    df.columns = df.columns.str.strip()

    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing required columns: {sorted(missing)}")

    df = df[list(columns)].copy()
    df["p1"] = df["p1"].str.strip()
    df["p2"] = df["p2"].str.strip()

    invalid = df[list(PAIR)].isna().any(axis=1) | df[list(PAIR)].eq("").any(axis=1)

    if invalid.any():
        raise ValueError(f"{path}: {invalid.sum()} rows have empty protein identifiers.")

    return df


def _canonical_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure p1 <= p2 for every undirected protein pair."""
    swap = df["p1"] > df["p2"]
    result = df.copy()

    result.loc[swap, list(PAIR)] = df.loc[swap, ["p2", "p1"]].to_numpy()

    return result
