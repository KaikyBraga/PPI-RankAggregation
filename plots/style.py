"""Shared look of the figures: one-column manuscript style, colour-blind safe palette, export.

The rcParams are applied only while a figure is built (``styled``) and saved (``save_figure``),
so importing this module does not change the global Matplotlib state.
"""

from __future__ import annotations

import logging
from functools import wraps
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

# Embedding TrueType fonts in PDFs makes fontTools log every glyph subset at INFO.
logging.getLogger("fontTools").setLevel(logging.WARNING)

PALETTE = {
    "final": "#000000",
    "consensus": "#6E6E6E",
    "baseline": "#8C8C8C",
    "positive": "#0072B2",
    "negative": "#D55E00",
    "grid": "#E6E6E6",
    "axis": "#333333",
}
# Okabe-Ito; the first five keep a 3:1 contrast against white.
SERIES = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]

FIG_PANEL = (6.0, 3.6)
FIG_SQUARE = (4.6, 4.6)
FIG_WIDE = (6.0, 3.4)

FINAL = "Final list"
CONSENSUS = "Consensus"
PREDICTOR_NAMES = {
    "dscript": "D-SCRIPT",
    "intrepppid": "INTREPPPID",
    "peppi": "PEPPI",
    "plm_interact": "PLM-interact",
    "s2f": "S2F",
    "sprint": "SPRINT",
}

RC = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titlelocation": "left",
    "axes.titlepad": 8,
    "axes.labelsize": 10,
    "axes.linewidth": 0.8,
    "axes.edgecolor": PALETTE["axis"],
    "axes.labelcolor": "black",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.grid": False,
    "grid.color": PALETTE["grid"],
    "grid.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.color": PALETTE["axis"],
    "ytick.color": PALETTE["axis"],
    "legend.fontsize": 9,
    "legend.frameon": False,
    "legend.handlelength": 2.8,
    "lines.linewidth": 1.4,
    "hatch.linewidth": 0.6,
    "figure.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
    "savefig.bbox": "standard",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def styled(func):
    """Build the figure inside the manuscript rcParams."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        with mpl.rc_context(RC):
            return func(*args, **kwargs)
    return wrapper


def new_figure(figsize: tuple[float, float] = FIG_PANEL) -> tuple[Figure, Axes]:
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    return fig, ax


def style_axes(ax: Axes, *, title: str, xlabel: str, ylabel: str, xgrid: bool = False) -> None:
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y")
    if xgrid:
        ax.grid(axis="x")


def legend_below(fig: Figure, ax: Axes, ncol: int = 3):
    """Legend in one block under the axes, outside the plotted data."""
    handles, labels = ax.get_legend_handles_labels()
    return fig.legend(handles, labels, loc="outside lower center", ncol=ncol)


def thousands(axis) -> None:
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))


def set_k_axis(ax: Axes, k, log_x: bool = False) -> None:
    if log_x:
        ax.set_xscale("log")
    else:
        thousands(ax.xaxis)
    ax.set_xlim(1, max(k))


def display_name(obj: str, predictor: str | None) -> str:
    if obj == "final":
        return FINAL
    if obj == "consensus":
        return CONSENSUS
    name = PREDICTOR_NAMES.get(str(predictor), str(predictor))
    return f"{name} (τ)" if obj == "threshold" else name


def method_styles(names: Iterable[str]) -> dict[str, dict]:
    """Solid line and colour per method; known predictors keep the same colour in every figure."""
    known = list(PREDICTOR_NAMES.values())
    styles, extra = {}, len(known)
    for name in names:
        if name == FINAL:
            styles[name] = {"color": PALETTE["final"], "linestyle": "-", "linewidth": 2.2, "zorder": 4}
        elif name == CONSENSUS:
            styles[name] = {"color": PALETTE["consensus"], "linestyle": "-", "linewidth": 1.6, "zorder": 3}
        else:
            base = name.removesuffix(" (τ)")
            if base in known:
                i = known.index(base)
            else:
                i, extra = extra, extra + 1
            styles[name] = {"color": SERIES[i % len(SERIES)], "linestyle": "-", "linewidth": 1.4, "zorder": 2}
    return styles


def baseline_line(ax: Axes, y, x=None, label: str = "random") -> None:
    style = {"color": PALETTE["baseline"], "linestyle": (0, (4, 2)), "linewidth": 0.9, "zorder": 1, "label": label}
    if x is None:
        ax.axhline(y, **style)
    else:
        ax.plot(x, y, **style)


def save_figure(fig: Figure, stem: str | Path, formats: Iterable[str] = ("png", "pdf")) -> list[Path]:
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(f".{fmt}") for fmt in formats]
    with mpl.rc_context(RC):
        for path in paths:
            fig.savefig(path)
    plt.close(fig)
    return paths
