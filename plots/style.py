"""Shared look of the figures: one-column manuscript style, colour-blind safe palette, export.

The rcParams are applied only while a figure is built (``styled``) and saved (``save_figure``),
so importing this module does not change the global Matplotlib state.
"""

from __future__ import annotations

import math
from functools import wraps
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

PALETTE = {
    "final": "#000000",
    "consensus": "#6E6E6E",
    "baseline": "#8C8C8C",
    "grid": "#E6E6E6",
    "axis": "#333333",
}
# Okabe-Ito; the first five keep a 3:1 contrast against white.
SERIES = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]

FIG_WIDTH = 6.0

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
ORGANISM_NAMES = {
    "e_coli": "E. coli",
    "fly": "D. melanogaster",
    "worm": "C. elegans",
    "yeast": "S. cerevisiae",
    "l_donovani": "L. donovani",
    "t_brucei": "T. brucei",
    "t_cruzi": "T. cruzi",
}

RC = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "figure.titlesize": 11,
    "axes.titlesize": 10,
    "axes.titlelocation": "left",
    "axes.titlepad": 6,
    "axes.labelsize": 9,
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
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.color": PALETTE["axis"],
    "ytick.color": PALETTE["axis"],
    "legend.fontsize": 8,
    "legend.frameon": False,
    "legend.handlelength": 2.2,
    "lines.linewidth": 1.2,
    "hatch.linewidth": 0.6,
    "figure.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
    "savefig.bbox": "standard",
}


def styled(func):
    """Build the figure inside the manuscript rcParams."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        with mpl.rc_context(RC):
            return func(*args, **kwargs)
    return wrapper


def new_grid(n: int, *, row_height: float = 2.1, sharey: bool = False) -> tuple[Figure, list[Axes], Axes | None]:
    """Two columns of panels; the cell left over when ``n`` is odd is returned for the legend."""
    rows = math.ceil(n / 2)
    fig, grid = plt.subplots(rows, 2, figsize=(FIG_WIDTH, row_height * rows + 0.6), sharey=sharey,
                             squeeze=False, layout="constrained")
    cells = list(grid.flat)
    slot = cells[n] if n < len(cells) else None
    if slot is not None:
        slot.axis("off")
    return fig, cells[:n], slot


def shared_legend(fig: Figure, axes: Iterable[Axes], slot: Axes | None, extra: Iterable = ()):
    """One legend for the whole grid, with each label once and the reference line after the methods."""
    entries = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            entries.setdefault(label, handle)
    labels = sorted(entries, key=lambda label: _is_baseline(entries[label]))
    handles = [entries[label] for label in labels] + list(extra)
    labels += [handle.get_label() for handle in extra]
    if slot is None:
        return fig.legend(handles, labels, loc="outside lower center", ncol=min(4, len(labels)))
    return slot.legend(handles, labels, loc="center", ncol=1 if len(labels) <= 8 else 2)


def _is_baseline(handle) -> bool:
    return isinstance(handle, Line2D) and handle.get_color() == PALETTE["baseline"]


def organism_title(organism: str, validation: bool = False) -> str:
    name = ORGANISM_NAMES.get(organism)
    title = "$\\mathit{" + name.replace(" ", "\\ ") + "}$" if name else organism
    return f"{title} (validation)" if validation else title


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
    """Solid line and colour per method; a predictor and its threshold share one colour in every panel."""
    order = list(PREDICTOR_NAMES.values())
    styles = {}
    for name in names:
        if name == FINAL:
            styles[name] = {"color": PALETTE["final"], "linestyle": "-", "linewidth": 2.0, "zorder": 4}
        elif name == CONSENSUS:
            styles[name] = {"color": PALETTE["consensus"], "linestyle": "-", "linewidth": 1.5, "zorder": 3}
        else:
            base = name.removesuffix(" (τ)")
            if base not in order:
                order.append(base)
            i = order.index(base)
            styles[name] = {"color": SERIES[i % len(SERIES)], "linestyle": "-", "linewidth": 1.2, "zorder": 2}
    return styles


def baseline_line(ax: Axes, y, x=None, label: str = "random") -> None:
    style = {"color": PALETTE["baseline"], "linestyle": (0, (4, 2)), "linewidth": 0.9, "zorder": 1, "label": label}
    if x is None:
        ax.axhline(y, **style)
    else:
        ax.plot(x, y, **style)


def save_figure(fig: Figure, stem: str | Path) -> Path:
    """Write the figure as a PNG and close it."""
    path = Path(stem).with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(RC):
        fig.savefig(path)
    plt.close(fig)
    return path
