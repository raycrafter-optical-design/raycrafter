"""The map of the Strehl ratio and RMS wavefront error over a scan (``core.scan_map``, #645), in the web
report and as a figure.

In the report the map is data, not a picture: ``scan_map_html`` writes every cell's numbers, colours and
hover text into the page as JSON (``scan_map_dict``), and ``assets/scan_map.js`` draws the two values side by
side, with a read-out of the cell under the pointer. ``draw_scan_map`` is the matplotlib figure for scripts,
agents, the SVG export and the comparison page. Both, and the window's "Quality 2D" tab, take their words,
colours and marks from the core.
"""

from __future__ import annotations

from matplotlib.collections import PatchCollection
from matplotlib.figure import Figure
from matplotlib.patches import Polygon, Rectangle

from raycrafter import palette
from raycrafter.core.own_focus import IGNORE_CURVATURE
from raycrafter.core.scan_map import (
    CUT_TEXT,
    RMS_WAVEFRONT,
    VIEWS,
    ScanMapResult,
    angle_ticks,
    axis_label,
    cell_colour,
    cell_position_text,
    cell_text,
    cell_value_lines,
    ink_on,
    is_marked,
    title_text,
    top_of_scale,
)
from raycrafter.core.wavefront import DIFFRACTION_LIMIT_RMS_WAVES, DIFFRACTION_LIMIT_STREHL
from raycrafter.report.figures import not_applicable_figure, notes_html, style_axes
from raycrafter.report.viewer_3d import json_for_script

FIGURE_SIZE, STACKED_FIGURE_SIZE = (9.6, 4.0), (4.6, 7.0)  # inches
LARGEST_TEXT_PT = 10.0
TEXT_SHARE = 0.86  # of a cell's width that its value may take
DIGIT_WIDTH = 0.62  # of a letter's height
PLOT_SHARE = 0.84  # about how much of the figure's width its plots take
CORNER_SHARE, FRAME_INSET = 0.12, 0.07  # of a cell, as in the window


def scan_map_dict(result: ScanMapResult, other: ScanMapResult | None = None) -> dict:
    """The map as the JSON-ready dictionary ``assets/scan_map.js`` reads. ``maps`` is the map as the
    design is judged and, if there is an ``other`` (``compute_scan_map_both_ways``), that with field
    curvature and tilt counted the other way, which the page's ``box`` switches to: its text, and
    whether it starts ticked. Both have one colour scale, so that the switch shows what changes."""
    tops = {
        view: max(top_of_scale(each, view) for each in (result, other) if each is not None)
        for view in VIEWS
    }
    return {
        "x_label": axis_label(result.across_name),
        "y_label": axis_label(result.up_name),
        "across": angle_ticks(result.across_deg),
        "up": angle_ticks(result.up_deg),
        "box": None if other is None else {"text": IGNORE_CURVATURE, "ticked": result.at_own_foci},
        "maps": [_map_dict(each, tops) for each in (result, other) if each is not None],
    }


def _map_dict(result: ScanMapResult, tops: dict[str, float]) -> dict:
    """One map: each of ``views`` has an entry for every cell, and so has ``cells``, whose ``lines`` are
    what a hover says. The cells go row by row, from the lowest angles."""
    places = [
        (row, column)
        for row in range(result.up_deg.size)
        for column in range(result.across_deg.size)
    ]
    views = []
    for view in VIEWS:
        values, marked, top = result.values(view), is_marked(result, view), tops[view]
        cells = []
        for place in places:
            colour = cell_colour(float(values[place]), view, top)
            cells.append(
                {
                    "text": cell_text(result, view, *place),
                    "colour": colour,
                    "ink": None if colour is None else ink_on(colour),
                    "framed": bool(marked[place]),
                }
            )
        views.append({"label": title_text(result, view), "cells": cells})
    return {
        "views": views,
        "cells": [
            {
                "head": cell_position_text(result, *place),
                "lines": cell_value_lines(result, *place),
                "cut": bool(result.vignetted[place]),
            }
            for place in places
        ],
    }


def scan_map_html(result: ScanMapResult, other: ScanMapResult | None = None) -> str:
    """The map as the element ``assets/scan_map.js`` fills in, and the notes on it; those on the
    ``other`` are there but hidden, until the box is clicked."""
    data = json_for_script(scan_map_dict(result, other))
    notes = f'<div class="scan-map-notes">{notes_html(result.notes)}</div>'
    if other is not None:
        notes += f'<div class="scan-map-notes" hidden>{notes_html(other.notes)}</div>'
    return f'<div class="scan-map"><script type="application/json">{data}</script></div>{notes}'


def marks_text(result: ScanMapResult) -> str:
    """What the frames and missing corners of the two maps mean, in a line; "" with none."""
    lines = []
    if any(is_marked(result, view).any() for view in VIEWS):
        limits = (
            f"Strehl ratio {DIFFRACTION_LIMIT_STREHL:g} or more, "
            f"RMS wavefront {DIFFRACTION_LIMIT_RMS_WAVES:.3f} waves or less"
        )
        lines.append(f"Framed: diffraction limited ({limits})")
    if result.vignetted.any():
        lines.append(f"Corner missing: {CUT_TEXT}")
    return ". ".join(lines)


def draw_scan_map(
    result: ScanMapResult,
    stacked: bool = False,
    width_inches: float | None = None,
    rms_top: float | None = None,
) -> Figure:
    """The two maps side by side, or ``stacked``; with none, the title says why.

    ``width_inches``: how wide the figure will be shown, for the size of the lettering, if not as it
    is made. ``rms_top``: the top of the wavefront error's colour scale, for designs that are to
    share one."""
    if result.unavailable_reason:
        return not_applicable_figure(result.unavailable_reason)
    figure = Figure(figsize=STACKED_FIGURE_SIZE if stacked else FIGURE_SIZE)
    rows, columns = (2, 1) if stacked else (1, 2)
    plots = figure.subplots(rows, columns, sharex=True, sharey=True)
    if stacked:
        figure.subplots_adjust(left=0.15, right=0.98, top=0.95, bottom=0.11, hspace=0.18)
    else:
        figure.subplots_adjust(left=0.07, right=0.99, top=0.92, bottom=0.17, wspace=0.08)
    cell_pt = (
        (width_inches or figure.get_figwidth())
        * 72.0
        * PLOT_SHARE
        / columns
        / result.across_deg.size
    )
    for axes, view in zip(plots, VIEWS):
        top = rms_top if view == RMS_WAVEFRONT and rms_top else top_of_scale(result, view)
        _draw_view(axes, result, view, top, cell_pt)
    plots[-1].set_xlabel(axis_label(result.across_name))
    plots[0].set_ylabel(axis_label(result.up_name))
    if stacked:
        plots[1].set_ylabel(axis_label(result.up_name))
    else:
        plots[0].set_xlabel(axis_label(result.across_name))
    figure.text(0.01, 0.015, marks_text(result), fontsize=7.5, color=palette.TEXT)
    return figure


def _draw_view(axes, result: ScanMapResult, view: str, top: float, cell_pt: float) -> None:
    """One of the two maps on its axes, its cells ``cell_pt`` points wide."""
    style_axes(axes)
    axes.grid(False)
    axes.set_title(title_text(result, view), fontsize=9.5, color=palette.TEXT)
    values, marked = result.values(view), is_marked(result, view)
    step_x, step_y = (each[1] - each[0] for each in (result.across_deg, result.up_deg))
    texts = [
        [cell_text(result, view, row, column).split(" ") if not result.lit[row, column] else
         [cell_text(result, view, row, column)] for column in range(result.across_deg.size)]
        for row in range(result.up_deg.size)
    ]  # fmt: skip
    longest = max(len(line) for row in texts for lines in row for line in lines)
    size_pt = min(LARGEST_TEXT_PT, TEXT_SHARE * cell_pt / (DIGIT_WIDTH * longest))
    faces, colours, frames, inks = [], [], [], []
    for row, y in enumerate(result.up_deg):
        for column, x in enumerate(result.across_deg):
            colour = cell_colour(float(values[row, column]), view, top)
            cut = CORNER_SHARE if result.vignetted[row, column] else 0.0
            left, right, low, high = x - step_x / 2, x + step_x / 2, y - step_y / 2, y + step_y / 2
            corners = [(left, low), (right, low), (right, high - cut * step_y)]
            corners += [(right - cut * step_x, high), (left, high)]
            faces.append(Polygon(corners))
            colours.append(colour or "none")
            ink = ink_on(colour)
            if marked[row, column]:
                share = 1.0 - 2.0 * FRAME_INSET
                corner = (x - share * step_x / 2, y - share * step_y / 2)
                frames.append(Rectangle(corner, share * step_x, share * step_y))
                inks.append(ink)
            text = "\n".join(texts[row][column])
            axes.text(x, y, text, ha="center", va="center", fontsize=size_pt, color=ink)
    axes.add_collection(
        PatchCollection(faces, facecolors=colours, edgecolors=palette.BORDER_SOFT, linewidths=0.5)
    )
    if frames:
        axes.add_collection(
            PatchCollection(frames, facecolors="none", edgecolors=inks, linewidths=1.5)
        )
    axes.set_xlim(result.across_deg[0] - step_x / 2, result.across_deg[-1] + step_x / 2)
    axes.set_ylim(result.up_deg[0] - step_y / 2, result.up_deg[-1] + step_y / 2)
    axes.set_xticks(result.across_deg, angle_ticks(result.across_deg))
    axes.set_yticks(result.up_deg, angle_ticks(result.up_deg))
