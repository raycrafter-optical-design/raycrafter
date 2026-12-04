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
from raycrafter.core.plot_geometry import circle_outline
from raycrafter.core.state import OpticalState
from raycrafter.report.figures import WIDE_FIGURE_SIZE, new_axes

DIAGRAM_MARGINS = dict(left=0.09, right=0.55, top=0.93, bottom=0.13)
# One marker for each field, in turn, as Zemax gives each its own.
FIELD_MARKERS = ("o", "s", "^", "D", "v", "P", "X")
RAY_MARKER_SIZE = 7  # points squared


def draw_footprint_diagram(
    state: OpticalState, result: FootprintDiagramResult, fill_beams: bool = False
) -> Figure:
    """The surface face-on: its clear aperture (a circle), each field's rim rays (an outline of
    its beam, as Zemax's; with ``fill_beams`` the rays over its area too) in its colour and
    marker (hollow where the surface cuts them off), a cross at each chief ray, and to the
    right the legend and the summary Zemax prints."""
    figure, axes = new_axes(WIDE_FIGURE_SIZE, DIAGRAM_MARGINS, "x (mm)", "y (mm)")
    axes.set_aspect("equal", adjustable="box")
    axes.set_title(result.label, fontsize=10, color=palette.TEXT)
    lines = summary_lines(result)
    if result.unavailable_reason:
        axes.set_axis_off()
        figure.text(0.05, 0.5, lines[0], fontsize=10, color=palette.TEXT)
        return figure

    if result.radius_mm is not None:
        axes.plot(*circle_outline(result.radius_mm), color=palette.APERTURE, linewidth=1.8)
    colours = field_colours(state)
    several_wavelengths = len(result.wavelengths_nm) > 1
    for position, footprint in enumerate(result.footprints):
        colour = colours[footprint.field_index]
        marker = FIELD_MARKERS[footprint.field_index % len(FIELD_MARKERS)]
        x, y, inside = rays_drawn(footprint, fill_beams)
        axes.scatter(
            x[inside],
            y[inside],
            s=RAY_MARKER_SIZE,
            marker=marker,
            color=colour,
            linewidths=0,
            label=legend_label(state, footprint, several_wavelengths),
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
    half_width = view_half_width_mm(result)
    axes.set_xlim(-half_width, half_width)
    axes.set_ylim(-half_width, half_width)

    axes.legend(
        loc="upper left",
        bbox_to_anchor=(1.04, 1.0),
        frameon=False,
        fontsize=8.5,
        labelcolor=palette.TEXT,
        markerscale=1.6,
    )
    legend_rows = len({each.field_index for each in result.footprints}) * (
        len(result.wavelengths_nm) if several_wavelengths else 1
    )
    summary_top = max(0.3, 0.92 - 0.062 * legend_rows - 0.08)
    figure.text(
        0.58,
        summary_top,
        "\n".join(lines),
        fontsize=8.5,
        color=palette.TEXT,
        va="top",
        family="monospace",
    )
    return figure
