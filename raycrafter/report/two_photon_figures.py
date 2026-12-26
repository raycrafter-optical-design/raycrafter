"""The plots of the two-photon spot (#595): its pictures, and its size and signal across the scan
(``core.two_photon``)."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from raycrafter import palette
from raycrafter.core.two_photon import TwoPhotonScan, TwoPhotonSpot
from raycrafter.report.figures import not_applicable_figure, style_axes

SPOT_FIGURE_SIZE = (7.2, 2.3)  # inches
SCAN_FIGURE_SIZE = (6.4, 5.6)


def draw_two_photon_spot(result: TwoPhotonSpot) -> Figure:
    """The spot along the light (x, y) and from the side (z, x), at one scale, with a line round
    the part brighter than half."""
    if result.unavailable_reason:
        return not_applicable_figure(result.unavailable_reason)
    figure = Figure(figsize=SPOT_FIGURE_SIZE)
    shares = [np.ptp(result.across_um), np.ptp(result.along_um)]
    axes_pair = figure.subplots(1, 2, width_ratios=shares)
    figure.subplots_adjust(left=0.09, right=0.98, top=0.96, bottom=0.17, wspace=0.24)
    for axes, values, along, names in (
        (axes_pair[0], result.face_on, result.across_um, ("x (µm)", "y (µm)")),
        (axes_pair[1], result.side_on, result.along_um, ("z, along the light (µm)", "x (µm)")),
    ):
        style_axes(axes)
        axes.grid(False)
        up = result.across_um
        axes.imshow(
            values,
            origin="lower",
            extent=(along[0], along[-1], up[0], up[-1]),
            cmap="inferno",
            vmin=0.0,
            vmax=1.0,
            aspect="equal",
        )
        axes.contour(along, up, values, levels=[0.5], colors="white", linewidths=0.8)
        axes.set_xlabel(names[0])
        axes.set_ylabel(names[1])
        for axis in (axes.xaxis, axes.yaxis):
            axis.set_major_locator(MaxNLocator(5))
    return figure


def draw_two_photon_scan(result: TwoPhotonScan) -> Figure:
    """The spot's widths in x and y, its length in z, and the signal against angle, with the same
    light's widths without aberrations dashed."""
    if result.unavailable_reason:
        return not_applicable_figure(result.unavailable_reason)
    figure = Figure(figsize=SCAN_FIGURE_SIZE)
    size_axes, length_axes, signal_axes = figure.subplots(3, 1, sharex=True)
    figure.subplots_adjust(left=0.12, right=0.97, top=0.97, bottom=0.1, hspace=0.12)
    for axes, name in (
        (size_axes, "x, y (µm)"),
        (length_axes, "z (µm)"),
        (signal_axes, "signal"),
    ):
        style_axes(axes)
        axes.set_ylabel(name)
    signal_axes.set_xlabel(result.angle_label)
    for axis, axes, colour, name in (
        (1, size_axes, palette.TANGENTIAL, "y"),
        (0, size_axes, palette.SAGITTAL, "x"),
        (2, length_axes, palette.TANGENTIAL, "z"),
    ):
        # The first of two is the wider, so that it shows under the other where they agree
        width = 3.2 if axis == 1 else 1.6
        axes.plot(
            result.angles_deg,
            result.width_um[axis],
            "o-",
            color=colour,
            linewidth=width,
            markersize=3 + width,
            label=name,
        )
        axes.plot(result.angles_deg, result.best_width_um[axis], "--", color=colour, linewidth=1.0)
    length_axes.plot([], [], "--", color=palette.TEXT_MUTED, linewidth=1.0, label="perfect lens")
    for values, colour, name, width in (
        (result.signal, palette.TANGENTIAL, "large object", 3.2),
        (result.peak_signal, palette.SAGITTAL, "tiny object", 1.6),
    ):
        signal_axes.plot(
            result.angles_deg,
            values,
            "o-",
            color=colour,
            linewidth=width,
            markersize=3 + width,
            label=name,
        )
    for axes in (size_axes, length_axes, signal_axes):
        axes.set_ylim(0.0, 1.3 * axes.get_ylim()[1])
        axes.legend(fontsize=8, frameon=False, ncols=2, loc="upper right")
    return figure
