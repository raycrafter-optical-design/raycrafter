"""The picture of an image simulation (#125): the source beside its image."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

from raycrafter import palette
from raycrafter.core.image_simulation import ImageSimulationResult, compute_image_simulation
from raycrafter.core.state import OpticalState

FIGURE_SIZE = (9.0, 4.6)  # inches
PLOT_PIXELS = 300  # across the image drawn by name


def draw_selected_image_simulation(state: OpticalState) -> Figure:
    """Simulate the image of a chessboard with the design's defaults, and draw it."""
    return draw_image_simulation(compute_image_simulation(state, pixels=PLOT_PIXELS))


def draw_image_simulation(result: ImageSimulationResult) -> Figure:
    """The picture (left) and its image on the image plane (right), as seen from the same
    side: x to the right and y up, so that an inverted image is upside down."""
    figure = Figure(figsize=FIGURE_SIZE)
    source_axes, image_axes = figure.subplots(1, 2)
    figure.subplots_adjust(left=0.07, right=0.98, top=0.91, bottom=0.12, wspace=0.22)
    if result.evaluation_plane:  # so that no one takes it for the image plane (#249)
        figure.text(
            0.5,
            0.995,
            result.evaluation_plane,
            ha="center",
            va="top",
            fontsize=8,
            color=palette.EVALUATION_PLANE,
        )
        figure.subplots_adjust(top=0.86)
    for axes in (source_axes, image_axes):
        axes.tick_params(labelsize=8, colors=palette.TEXT)
    if result.unavailable_reason:
        image_axes.set_title(result.unavailable_reason, fontsize=8, color=palette.TEXT, wrap=True)
        source_axes.set_axis_off()
        image_axes.set_axis_off()
        return figure
    unit = result.width_unit
    source_axes.imshow(np.clip(result.source, 0.0, 1.0), interpolation="nearest")
    source_axes.set_title(
        f"Picture: {result.width:.3g} x {result.height:.3g} {unit}",
        fontsize=10,
        color=palette.TEXT,
    )
    source_axes.set_xticks([])
    source_axes.set_yticks([])
    half_width, half_height = result.half_width_mm, result.half_height_mm
    # An image turned upright has +x on its left and +y at its bottom: the axes run that way.
    turn = -1.0 if result.turned_upright else 1.0
    image_axes.imshow(
        result.shown,
        extent=(-turn * half_width, turn * half_width, -turn * half_height, turn * half_height),
    )
    wavelengths = ", ".join(f"{value:g}" for value in result.wavelengths_nm)
    image_axes.set_title(f"Image at {wavelengths} nm", fontsize=10, color=palette.TEXT)
    image_axes.set_xlabel("x (mm)", fontsize=9, color=palette.TEXT)
    image_axes.set_ylabel("y (mm)", fontsize=9, color=palette.TEXT)
    if result.image_orientation:
        figure.text(
            0.01, 0.005, result.image_orientation, fontsize=7, color=palette.TEXT_MUTED, wrap=True
        )
    return figure
