"""Command line interface.

    python -m pipeline calibrate --inputs DIR_OR_CSV... --labels LABELS.csv --out thresholds.json
    python -m pipeline run --inputs DIR_OR_CSV... --thresholds thresholds.json --out OUT_DIR
"""

from __future__ import annotations

import argparse
import logging
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from .full_pipeline import DEFAULT_MIN_AGREEMENT, PipelineConfig, run_pipeline
from scripts.data import build_score_matrix, file_hashes, load_labels, load_predictions, sha256, write_json, write_ranking
from .threshold_calibration import DEFAULT_BETA, ThresholdFile, calibrate_thresholds, load_thresholds, save_thresholds

RANKING_FILENAME = "final_ranking.csv"
METADATA_FILENAME = "run_metadata.json"


def calibrate(args: argparse.Namespace) -> None:
    predictions, files = load_predictions(args.inputs, exclude=[args.labels, *args.exclude])
    labels = load_labels(args.labels)
    results = calibrate_thresholds(build_score_matrix(predictions), labels, beta=args.beta)

    save_thresholds(
        args.out,
        ThresholdFile(
            thresholds={name: r.threshold for name, r in results.items()},
            beta=args.beta,
            calibration={name: vars(r) for name, r in results.items()},
            provenance={
                "inputs": file_hashes(files),
                "labels": file_hashes([args.labels]),
                **_run_info(),
            },
        ),
    )
    logging.info("Thresholds written to %s", args.out)


def run(args: argparse.Namespace) -> None:
    threshold_file = load_thresholds(args.thresholds)
    config = PipelineConfig(thresholds=threshold_file.thresholds, min_agreement=args.min_agreement)
    predictions, files = load_predictions(args.inputs, exclude=args.exclude)

    result = run_pipeline(predictions, config)

    out_dir = Path(args.out)
    write_ranking(result.ranking, out_dir / RANKING_FILENAME)
    write_json(
        {
            "config": config.to_dict(),
            "thresholds_file": {
                "path": str(args.thresholds),
                "sha256": sha256(args.thresholds),
                "beta": threshold_file.beta,
            },
            "stage_counts": result.stage_counts,
            "inputs": file_hashes(files),
            **_run_info(),
        },
        out_dir / METADATA_FILENAME,
    )
    logging.info("Final ranking (%d pairs) written to %s", len(result.ranking), out_dir / RANKING_FILENAME)


def _run_info() -> dict[str, object]:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pipeline", description="PPI predictor aggregation with RRA.")
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug messages")
    sub = parser.add_subparsers(dest="command", required=True)

    inputs_help = "predictor CSVs (p1, p2, score) or directories containing them"
    exclude_help = "CSV files to skip when scanning input directories"

    p_cal = sub.add_parser("calibrate", help="choose tau_i maximizing F_beta on a labeled validation set")
    p_cal.add_argument("--inputs", nargs="+", required=True, help=inputs_help)
    p_cal.add_argument("--labels", required=True, help="CSV with columns p1, p2, label (1 = positive, 0 = negative)")
    p_cal.add_argument("--beta", type=float, default=DEFAULT_BETA, help=f"F_beta parameter (default: {DEFAULT_BETA})")
    p_cal.add_argument("--exclude", nargs="*", default=[], help=exclude_help)
    p_cal.add_argument("--out", required=True, help="output JSON with the thresholds")
    p_cal.set_defaults(func=calibrate)

    p_run = sub.add_parser("run", help="apply thresholding, consensus filter and RRA")
    p_run.add_argument("--inputs", nargs="+", required=True, help=inputs_help)
    p_run.add_argument("--thresholds", required=True, help="JSON produced by 'calibrate'")
    p_run.add_argument(
        "--min-agreement", type=int, default=DEFAULT_MIN_AGREEMENT,
        help=f"minimum number of predictors c (default: {DEFAULT_MIN_AGREEMENT})",
    )
    p_run.add_argument("--exclude", nargs="*", default=[], help=exclude_help)
    p_run.add_argument("--out", required=True, help="output directory")
    p_run.set_defaults(func=run)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        args.func(args)
    except (ValueError, FileNotFoundError) as exc:
        logging.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
