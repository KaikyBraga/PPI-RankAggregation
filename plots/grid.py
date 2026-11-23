"""One figure per plot type, with one panel per organism."""

from __future__ import annotations

from typing import Callable, Iterable, NamedTuple

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from plots.style import display_name, method_styles, new_grid, organism_title, shared_legend, styled


class Panel(NamedTuple):
    """The three tables written by ``python -m metrics`` for one organism."""

    table: pd.DataFrame
    roc: pd.DataFrame
    at_k: pd.DataFrame
    validation: bool = False


@styled
def plot_grid(
    panels: dict[str, Panel],
    draw: Callable[[Axes, Panel, dict[str, dict]], None],
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    sharey: bool = False,
    row_height: float = 2.1,
    extra_legend: Iterable = (),
) -> Figure:
    """Call ``draw`` once per organism; every panel uses the same colour for the same method."""
    fig, axes, slot = new_grid(len(panels), row_height=row_height, sharey=sharey)
    names = [display_name(r.object, r.predictor) for p in panels.values() for r in p.table.itertuples()]
    styles = method_styles(dict.fromkeys(names))

    for i, (ax, (organism, panel)) in enumerate(zip(axes, panels.items())):
        draw(ax, panel, styles)
        ax.set_title(organism_title(organism, panel.validation))
        ax.set_xlabel(xlabel if i + 2 >= len(axes) else "")

    fig.suptitle(title, x=0.02, ha="left")
    if ylabel:
        fig.supylabel(ylabel)
    shared_legend(fig, axes, slot, extra_legend)
    return fig
