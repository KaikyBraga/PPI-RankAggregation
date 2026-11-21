"""Command line interface.

    python -m metrics --inputs DIR_OR_CSV... --labels LABELS.csv --thresholds thresholds.json \
        --k 50 100 --out OUT_DIR
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from metrics.evaluate import evaluate
from pipeline.full_pipeline import DEFAULT_MIN_AGREEMENT, PipelineConfig
from pipeline.threshold_calibration import load_thresholds
from scripts.data import load_labels, load_predictions, write_ranking

METRICS_FILENAME = "metrics.csv"
ROC_FILENAME = "roc_curves.csv"
AT_K_FILENAME = "at_k_curves.csv"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="metrics", description="Evaluate the predictors and the pipeline.")
    parser.add_argument("--inputs", nargs="+", required=True, help="predictor CSVs or directories containing them")
    parser.add_argument("--labels", required=True, help="CSV with columns p1, p2, label")
    parser.add_argument("--thresholds", required=True, help="JSON produced by 'python -m pipeline calibrate'")
    parser.add_argument("--min-agreement", type=int, default=DEFAULT_MIN_AGREEMENT, help="minimum agreement c")
    parser.add_argument("--k", type=int, nargs="+", required=True, help="cutoffs K for the @K metrics")
    parser.add_argument("--k-max", type=int, default=None, help="last K of the @K curves (default: N)")
    parser.add_argument("--exclude", nargs="*", default=[], help="CSV files to skip in input directories")
    parser.add_argument("--out", required=True, help="output directory")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    try:
        if any(k < 1 for k in args.k) or (args.k_max is not None and args.k_max < 1):
            raise ValueError("Every K must be at least 1.")
        thresholds = load_thresholds(args.thresholds).thresholds
        config = PipelineConfig(thresholds=thresholds, min_agreement=args.min_agreement)
        predictions, _ = load_predictions(args.inputs, exclude=[args.labels, *args.exclude])
        table, roc, at_k = evaluate(predictions, load_labels(args.labels), config, args.k, args.k_max)
    except (ValueError, FileNotFoundError) as exc:
        logging.error("%s", exc)
        return 1

    out_dir = Path(args.out)
    write_ranking(table, out_dir / METRICS_FILENAME)
    write_ranking(roc, out_dir / ROC_FILENAME)
    write_ranking(at_k, out_dir / AT_K_FILENAME)
    logging.info("Metrics written to %s", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
