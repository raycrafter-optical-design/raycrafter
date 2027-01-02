"""Interactive curves for the HTML report (stage 4 of the report redesign).

A ``Chart`` is the data of one plot: its axes, its series and its reference lines, all
numbers taken from a core result (``raycrafter.report.chart_specs`` makes them). ``chart_html``
writes it into the page as JSON, and ``assets/charts.js`` draws it as SVG at the size the
card has, with a read-out on hover, a legend that hides a series, a drag-box zoom (double-click
to undo) and a CSV download. The matplotlib figures of ``raycrafter.report.figures`` remain for
scripts, agents and the comparison page; the report draws its curves with this.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from raycrafter.report.viewer_3d import json_for_script

# Dash patterns the script understands, by the names matplotlib calls them.
SOLID, DASHED, DOTTED, DASH_DOT = "solid", "dashed", "dotted", "dashdot"
# Marker names: matplotlib's "o", "s", "^", "D", "v" in the order the figures cycle them.
MARKERS = ("circle", "square", "triangle", "diamond", "triangle_down")

SIGNIFICANT_DIGITS = 6  # plenty for a plot, and keeps the page small


@dataclass
class Series:
    """One curve: x and y of its points (a non-finite value breaks the line there).

    ``hollow`` marks points drawn as open markers (light cut off there); ``marker`` is one of
    ``MARKERS`` or "" for a plain line. A ``silent`` curve is not read out under the pointer: a line
    drawn through points that are a series of their own.
    """

    label: str
    x: Sequence[float]
    y: Sequence[float]
    colour: str
    style: str = SOLID
    width: float = 2.0
    marker: str = ""
    hollow: Sequence[bool] | None = None
    silent: bool = False


@dataclass
class Reference:
    """A line across the plot: at ``value`` on the x axis if ``vertical``, else on the y axis."""

    value: float
    vertical: bool
    colour: str
    style: str = SOLID
    width: float = 1.0
    label: str = ""  # a label puts it in the legend, where it can be hidden


@dataclass
class Chart:
    """The data of one plot (see the module docstring).

    ``independent`` is the axis the hover follows: the read-out gives each series at the point
    nearest the pointer along it. ``aspect`` is height over width, up to ``max_height_px``.
    """

    x_label: str
    y_label: str
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    series: list[Series] = field(default_factory=list)
    references: list[Reference] = field(default_factory=list)
    independent: str = "x"
    aspect: float = 0.6
    max_height_px: int = 560
    name: str = "plot"  # the CSV's file name

    def to_dict(self) -> dict:
        """The chart as the JSON-ready dictionary ``assets/charts.js`` reads."""
        return {
            "x_label": self.x_label,
            "y_label": self.y_label,
            "x_range": [_number(value) for value in self.x_range],
            "y_range": [_number(value) for value in self.y_range],
            "independent": self.independent,
            "aspect": self.aspect,
            "max_height": self.max_height_px,
            "name": self.name,
            "series": [
                {
                    "label": each.label,
                    "x": _numbers(each.x),
                    "y": _numbers(each.y),
                    "colour": each.colour,
                    "style": each.style,
                    "width": each.width,
                    "marker": each.marker,
                    "hollow": None if each.hollow is None else [bool(item) for item in each.hollow],
                    "silent": each.silent,
                }
                for each in self.series
            ],
            "references": [
                {
                    "value": _number(each.value),
                    "vertical": each.vertical,
                    "colour": each.colour,
                    "style": each.style,
                    "width": each.width,
                    "label": each.label,
                }
                for each in self.references
            ],
        }


def _number(value: float) -> float | None:
    """A value rounded to ``SIGNIFICANT_DIGITS`` digits; None for one that is not finite."""
    value = float(value)
    if not math.isfinite(value):
        return None
    return float(f"{value:.{SIGNIFICANT_DIGITS}g}") + 0.0  # + 0.0: never "-0"


def _numbers(values: Sequence[float]) -> list[float | None]:
    return [_number(value) for value in np.asarray(values, dtype=float).ravel()]


def chart_html(chart: Chart) -> str:
    """The chart as the element ``assets/charts.js`` fills in with the plot."""
    return f'<div class="chart"><script type="application/json">{json_for_script(chart.to_dict())}</script></div>'
