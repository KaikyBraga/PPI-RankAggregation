from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

@dataclass(frozen=True)
class ExperimentConfig:

    scores_dir: Path
    labels_dir: Path
    predictors: list[str]
    validation: list[str]
    test: list[str]
    beta: float
    k: list[int]
    k_max: int | None
    log_k: bool
    out_dir: Path

def load_config(path: str | Path) -> ExperimentConfig:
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
            k=_cutoffs(data["k"]),
            k_max=None if k_max is None else _at_least_one(k_max, "k_max"),
            log_k=bool(data.get("log_k", False)),
            out_dir=_resolve(root, data.get("out_dir", "results")),
        )
    except KeyError as exc:
        raise ValueError(f"{path}: missing '{exc.args[0]}'.") from exc
    return config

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
