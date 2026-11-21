"""Shared look of the figures: palette, figure sizes, axis and legend styling."""

from __future__ import annotations
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

PALETTE = {
    "primary": "#1f4e79",
    "accent": "#c0504d",
    "neutral": "#8c8c8c",
    "final": "#111111",
    "bg": "#fbfbf8",
    "border": "#d0d0c8",
    "grid": "#e6e6e0",
    "text": "#222222",
    "subtext": "#555555",
}
SERIES = ["#1f4e79", "#c0504d", "#4f8a3c", "#8064a2", "#d08c2f", "#2c8c99"]

FIG_PANEL = (6.4, 4.4)
FIG_SQUARE = (5.2, 5.2)
FIG_WIDE = (10.0, 4.4)


def prepare_publication_figure(figsize: tuple[float, float] = FIG_PANEL, ncols: int = 1):
    fig, axes = plt.subplots(1, ncols, figsize=figsize)
    fig.patch.set_facecolor("white")
    for ax in np.atleast_1d(axes):
        ax.set_facecolor(PALETTE["bg"])
    return fig, axes


def style_ax_publication(ax: Axes, *, title: str, xlabel: str, ylabel: str, xgrid: bool = False) -> None:
    ax.set_title(title, loc="left", fontsize=12, fontfamily="serif", color=PALETTE["text"], pad=10)
    ax.set_xlabel(xlabel, fontsize=10, color=PALETTE["subtext"])
    ax.set_ylabel(ylabel, fontsize=10, color=PALETTE["subtext"])
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.8)
    if xgrid:
        ax.grid(axis="x", color=PALETTE["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(PALETTE["border"])
    ax.tick_params(colors=PALETTE["subtext"], labelsize=9)


def styled_legend(ax: Axes, loc: str = "best", **kwargs):
    leg = ax.legend(frameon=True, fontsize=9, loc=loc, **kwargs)
    leg.get_frame().set_facecolor(PALETTE["bg"])
    leg.get_frame().set_edgecolor(PALETTE["border"])
    for txt in leg.get_texts():
        txt.set_fontfamily("serif")
        txt.set_fontstyle("italic")
        txt.set_color(PALETTE["subtext"])
    return leg


def annotate_publication(ax: Axes, text: str, *, x: float, y: float, ha: str = "left", va: str = "top") -> None:
    ax.text(
        x, y, text,
        transform=ax.transAxes, ha=ha, va=va,
        fontsize=8.5, fontfamily="serif", color=PALETTE["subtext"],
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": PALETTE["border"], "linewidth": 0.8},
    )


def auto_markevery(n: int) -> int:
    return 1 if n <= 80 else max(1, n // 40)


def set_k_axis(ax: Axes, k, log_x: bool = False) -> None:
    if log_x:
        ax.set_xscale("log")
    ax.set_xlim(1, max(k))


def display_name(obj: str, predictor: str | None) -> str:
    names = {"consensus": "consensus", "final": "final list"}
    if obj in names:
        return names[obj]
    return f"{predictor} (τ)" if obj == "threshold" else str(predictor)


def method_colors(names: Iterable[str]) -> dict[str, str]:
    colors, i = {}, 0
    for name in names:
        if name in ("final list", "consensus"):
            colors[name] = PALETTE["final"] if name == "final list" else PALETTE["neutral"]
        else:
            colors[name] = SERIES[i % len(SERIES)]
            i += 1
    return colors


def save_figure(fig: Figure, stem: str | Path, formats: Iterable[str] = ("png", "pdf")) -> list[Path]:
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(f".{fmt}") for fmt in formats]
    for path in paths:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return paths
