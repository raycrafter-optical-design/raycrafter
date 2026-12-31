"""The footprint diagram's picture (#238): every field's rays on one surface, the clear
aperture as a circle, a legend of the fields and Zemax's summary beside it.

The window draws the same (``raycrafter.gui.footprint_panel``), with these helpers' data from
``raycrafter.core.footprint_diagram``.
"""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

from raycrafter import palette
from raycrafter.core.field_colours import field_colours
from raycrafter.core.footprint_diagram import (
    FootprintDiagramResult,
    legend_label,
    rays_drawn,
    summary_lines,
    view_half_width_mm,
)
from raycrafter.core.plot_geometry import opening_outline
from raycrafter.core.state import OpticalState
from raycrafter.report import linking
from raycrafter.report.figures import (
    SQUARE_FIGURE_SIZE,
    SQUARE_MARGINS,
    WIDE_FIGURE_SIZE,
    new_axes,
)
from raycrafter.report.scan_fields import colour_key

DIAGRAM_MARGINS = dict(left=0.09, right=0.55, top=0.93, bottom=0.13)
# One marker for each field, in turn, as Zemax gives each its own.
FIELD_MARKERS = ("o", "s", "^", "D", "v", "P", "X")
RAY_MARKER_SIZE = 7  # points squared
SUMMARY_LEFT = 0.58  # figure fraction: where the right-hand column of text starts
# Tried in turn, the first that fits being kept (the last is the fallback): each font size
# (points), largest first, with 1 to 4 columns, the plot narrowing (its right edge as a figure
# fraction) to make room for more columns. Long labels (several wavelengths) need the smaller
# fonts.
LEGEND_FONT_SIZES = (8.5, 7.0, 6.0, 5.0)
PLOT_RIGHT_BY_COLUMNS = {1: 0.55, 2: 0.48, 3: 0.45, 4: 0.42}
LEGEND_LAYOUTS = tuple(
    (columns, font_size, plot_right)
    for font_size in LEGEND_FONT_SIZES
    for columns, plot_right in PLOT_RIGHT_BY_COLUMNS.items()
)
# The short key of a scan's colours leaves the plot more room.
SCAN_KEY_LAYOUTS = ((1, 8.5, 0.62), (2, 8.5, 0.55), (2, 7.0, 0.55), *LEGEND_LAYOUTS)
LEGEND_SUMMARY_GAP = 0.02  # figure fraction kept clear between the legend and the summary


def draw_footprint_diagram(
    state: OpticalState,
    result: FootprintDiagramResult,
    fill_beams: bool = False,
    plot_only: bool = False,
) -> Figure:
    """The surface face-on: its clear aperture (a circle), each field's rim rays (an outline of
    its beam, as Zemax's; with ``fill_beams`` the rays over its area too) in its colour and
    marker (hollow where the surface cuts them off), a cross at each chief ray, and to the
    right the legend and the summary Zemax prints. The points of a scan share one marker, and
    the legend says what their colours stand for (``scan_fields.colour_key``). ``plot_only``
    leaves out the title, the legend and the summary, for the report's card, where the fields at
    the top of the page pick out a beam (``linking``)."""
    size, margins = (
        (SQUARE_FIGURE_SIZE, SQUARE_MARGINS) if plot_only else (WIDE_FIGURE_SIZE, DIAGRAM_MARGINS)
    )
    figure, axes = new_axes(size, margins, "x (mm)", "y (mm)")
    axes.set_aspect("equal", adjustable="box")
    if not plot_only:
        axes.set_title(result.label, fontsize=10, color=palette.TEXT)
    lines = summary_lines(result)
    if result.unavailable_reason:
        axes.set_axis_off()
        figure.text(0.05, 0.5, lines[0], fontsize=10, color=palette.TEXT)
        return figure

    if result.radius_mm is not None:
        outline = opening_outline(result.radius_mm, result.rectangle_half_sides_mm)
        axes.plot(*outline, color=palette.APERTURE, linewidth=1.8)
    colours = field_colours(state)
    several_wavelengths = len(result.wavelengths_nm) > 1
    key = colour_key(state)
    for footprint in result.footprints:
        colour = colours[footprint.field_index]
        marker = FIELD_MARKERS[0]
        label = None
        if key is None:
            marker = FIELD_MARKERS[footprint.field_index % len(FIELD_MARKERS)]
            label = legend_label(state, footprint, several_wavelengths)
        with linking.tagged(axes, f"field-{footprint.field_index}"):
            x, y, inside = rays_drawn(footprint, fill_beams or result.has_beam_without_rim)
            axes.scatter(
                x[inside],
                y[inside],
                s=RAY_MARKER_SIZE,
                marker=marker,
                color=colour,
                linewidths=0,
                label=label,
                zorder=3,
            )
            axes.scatter(
                x[~inside],
                y[~inside],
                s=RAY_MARKER_SIZE,
                marker=marker,
                facecolors="none",
                edgecolors=colour,
                linewidths=0.6,
                zorder=3,
            )
            if np.isfinite(footprint.chief_ray_point).all():
                axes.plot(
                    *footprint.chief_ray_point,
                    marker="+",
                    markersize=9,
                    color=colour,
                    markeredgewidth=1.2,
                    zorder=4,
                )
    for colour, words in key or []:
        axes.scatter([], [], s=RAY_MARKER_SIZE, color=colour, linewidths=0, label=words)
    half_width = view_half_width_mm(result)
    axes.set_xlim(-half_width, half_width)
    axes.set_ylim(-half_width, half_width)
    if plot_only:
        return figure

    summary = figure.text(
        SUMMARY_LEFT,
        DIAGRAM_MARGINS["bottom"],
        "\n".join(lines),
        fontsize=8.5,
        color=palette.TEXT,
        va="bottom",
        family="monospace",
    )
    place_legend(figure, axes, summary, LEGEND_LAYOUTS if key is None else SCAN_KEY_LAYOUTS)
    return figure


def place_legend(figure: Figure, axes, summary, layouts=LEGEND_LAYOUTS) -> None:
    """Put the legend at the top right and the summary at the bottom right, the legend in as
    many columns as it takes to stay clear of the summary (the plot narrows to make room): with
    many fields they must not overlap."""
    # Measured with the figure's own renderer (matplotlib makes one if needed), so the figure
    # keeps whatever canvas it has.
    summary_top = summary.get_window_extent().y1 / figure.bbox.height
    for columns, font_size, plot_right in layouts:
        figure.subplots_adjust(right=plot_right)
        summary.set_x(plot_right + 0.03)
        left = summary.get_position()[0]
        legend = axes.legend(
            loc="upper left",
            bbox_to_anchor=(left, DIAGRAM_MARGINS["top"]),
            bbox_transform=figure.transFigure,
            frameon=False,
            fontsize=font_size,
            labelcolor=palette.TEXT,
            markerscale=1.6,
            ncols=columns,
            columnspacing=0.8,
            handlelength=1.0,
            handletextpad=0.4,
        )
        extent = legend.get_window_extent()
        fits_above = extent.y0 / figure.bbox.height > summary_top + LEGEND_SUMMARY_GAP
        if fits_above and extent.x1 <= figure.bbox.width:
            break
