"""Command line interface.

    python -m plots --metrics-dir DIR [DIR ...] --out FIGURES_DIR [--log-k]

Each DIR is the --out directory of ``python -m metrics`` for one organism; the folder name is the
organism. Names passed to ``--validation`` are marked as the validation organism.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from metrics.__main__ import AT_K_FILENAME, METRICS_FILENAME, ROC_FILENAME
from plots.a_positive_ordering import METRIC_LABELS, draw_metric_at_k
from plots.c_separation import draw_ranking_bars, draw_roc_curves
from plots.d_filtering import KEPT_PAIRS_LEGEND, draw_kept_pairs_by_stage, draw_metric_by_stage
from plots.grid import Panel, plot_grid
from plots.style import save_figure


def render_all(panels: dict[str, Panel], out_dir: str | Path, log_k: bool = False) -> list[Path]:
    """Write every figure, one panel per organism, to ``out_dir`` and return the written files."""
    out_dir = Path(out_dir)
    paths: list[Path] = []

    def save(name: str, draw, **kwargs) -> None:
        paths.append(save_figure(plot_grid(panels, draw, **kwargs), out_dir / name))

    for metric, label in METRIC_LABELS.items():
        def draw_at_k(ax, panel, styles, metric=metric):
            baseline, baseline_label = _at_k_baseline(panel, metric)
            draw_metric_at_k(ax, panel.at_k, metric, styles, baseline=baseline, baseline_label=baseline_label,
                             log_x=log_k)
        save(f"compare_{metric.lower()}_at_k", draw_at_k, title=label, xlabel="K (top-ranked pairs)",
             ylabel="", sharey=True)

    save("roc_curves", lambda ax, panel, styles: draw_roc_curves(ax, panel.roc, styles),
         title="ROC curves", xlabel="False positive rate", ylabel="True positive rate", row_height=2.3)
    save("ap_by_method",
         lambda ax, panel, styles: draw_ranking_bars(ax, panel.table, "AP", styles, baseline=_prevalence(panel),
                                                     baseline_label="random (φ)"),
         title="Average precision", xlabel="", ylabel="", sharey=True)
    save("auc_by_method",
         lambda ax, panel, styles: draw_ranking_bars(ax, panel.table, "AUC", styles, baseline=0.5,
                                                     baseline_label="random (0.5)"),
         title="Area under the ROC curve", xlabel="", ylabel="", sharey=True)
    save("pc_by_stage", lambda ax, panel, styles: draw_metric_by_stage(ax, panel.table, "PC", styles),
         title="Positives kept by stage", xlabel="", ylabel="", sharey=True)
    save("tnr_by_stage", lambda ax, panel, styles: draw_metric_by_stage(ax, panel.table, "TNR", styles),
         title="Negatives removed by stage", xlabel="", ylabel="", sharey=True)
    save("kept_pairs_by_stage", lambda ax, panel, styles: draw_kept_pairs_by_stage(ax, panel.table, styles),
         title="Pairs kept by stage", xlabel="", ylabel="Number of pairs", extra_legend=KEPT_PAIRS_LEGEND)
    return paths


def _prevalence(panel: Panel) -> float:
    return float(panel.table["prevalence"].iloc[0])


def _at_k_baseline(panel: Panel, metric: str) -> tuple[float | np.ndarray, str]:
    phi = _prevalence(panel)
    random_k = np.minimum(np.sort(panel.at_k["k"].unique()) / int(panel.table["N"].iloc[0]), 1)
    return {
        "P": (phi, "random (φ)"),
        "R": (random_k, "random (K/N)"),
        "FDR": (1 - phi, "random (1 − φ)"),
        "FPR": (random_k, "random (K/N)"),
    }[metric]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="plots", description="Plot the metrics written by 'python -m metrics'.")
    parser.add_argument("--metrics-dir", nargs="+", required=True,
                        help="one directory per organism with the CSVs of 'python -m metrics'")
    parser.add_argument("--out", required=True, help="output directory for the figures")
    parser.add_argument("--validation", nargs="*", default=[], help="organisms calibrated on, marked on the panels")
    parser.add_argument("--log-k", action="store_true", help="logarithmic K axis")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    matplotlib.use("Agg")

    panels: dict[str, Panel] = {}
    for metrics_dir in map(Path, args.metrics_dir):
        try:
            panels[metrics_dir.name] = Panel(
                table=pd.read_csv(metrics_dir / METRICS_FILENAME),
                roc=pd.read_csv(metrics_dir / ROC_FILENAME),
                at_k=pd.read_csv(metrics_dir / AT_K_FILENAME),
                validation=metrics_dir.name in args.validation,
            )
        except FileNotFoundError as exc:
            logging.error("%s", exc)
            return 1

    paths = render_all(panels, args.out, args.log_k)
    logging.info("%d figures written to %s", len(paths), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
