"""Command line interface.

    python -m plots --metrics-dir METRICS_DIR --out FIGURES_DIR [--formats png pdf] [--log-k]

METRICS_DIR is the --out directory of ``python -m metrics``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Iterable

import matplotlib
import numpy as np
import pandas as pd

from metrics.__main__ import AT_K_FILENAME, METRICS_FILENAME, ROC_FILENAME
from plots.a_positive_ordering import plot_metric_at_k_comparison
from plots.c_separation import plot_ranking_bars, plot_roc_curves
from plots.d_filtering import plot_kept_pairs_by_stage, plot_metric_by_stage
from plots.style import save_figure


def render_all(
    table: pd.DataFrame,
    roc: pd.DataFrame,
    at_k: pd.DataFrame,
    out_dir: str | Path,
    formats: Iterable[str] = ("png", "pdf"),
    log_k: bool = False,
) -> list[Path]:
    """Write every figure to ``out_dir`` and return the written files."""
    out_dir = Path(out_dir)
    n_total = int(table["N"].iloc[0])
    phi = float(table["prevalence"].iloc[0])
    random_k = np.minimum(np.sort(at_k["k"].unique()) / n_total, 1)
    paths: list[Path] = []

    def save(figure, name: str) -> None:
        paths.extend(save_figure(figure[0], out_dir / name, formats))

    baselines = {
        "P": (phi, f"random (φ = {phi:.2f})"),
        "R": (random_k, "random (K/N)"),
        "FDR": (1 - phi, f"random (1 − φ = {1 - phi:.2f})"),
        "FPR": (random_k, "random (K/N)"),
    }
    for metric, (baseline, baseline_label) in baselines.items():
        save(plot_metric_at_k_comparison(at_k, metric, baseline=baseline, baseline_label=baseline_label, log_x=log_k),
             f"compare_{metric.lower()}_at_k")

    save(plot_roc_curves(roc, table), "roc_curves")
    save(plot_ranking_bars(table, "AP", baseline=phi, baseline_label=f"random (φ = {phi:.2f})",
                           title="Average precision", ylabel="AP"), "ap_by_method")
    save(plot_ranking_bars(table, "AUC", baseline=0.5, baseline_label="random (0.5)",
                           title="Area under the ROC curve", ylabel="ROC-AUC"), "auc_by_method")
    save(plot_metric_by_stage(table, "PC", title="Positives kept by stage",
                              ylabel="PC (fraction of positives kept)"), "pc_by_stage")
    save(plot_metric_by_stage(table, "TNR", title="Negatives removed by stage",
                              ylabel="TNR (fraction of negatives removed)"), "tnr_by_stage")
    save(plot_kept_pairs_by_stage(table), "kept_pairs_by_stage")
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="plots", description="Plot the metrics written by 'python -m metrics'.")
    parser.add_argument("--metrics-dir", required=True, help="directory with the CSVs of 'python -m metrics'")
    parser.add_argument("--out", required=True, help="output directory for the figures")
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"], help="figure formats")
    parser.add_argument("--log-k", action="store_true", help="logarithmic K axis")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    matplotlib.use("Agg")

    metrics_dir = Path(args.metrics_dir)
    try:
        table = pd.read_csv(metrics_dir / METRICS_FILENAME)
        roc = pd.read_csv(metrics_dir / ROC_FILENAME)
        at_k = pd.read_csv(metrics_dir / AT_K_FILENAME)
    except FileNotFoundError as exc:
        logging.error("%s", exc)
        return 1

    paths = render_all(table, roc, at_k, args.out, args.formats, args.log_k)
    logging.info("%d figures written to %s", len(paths), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
