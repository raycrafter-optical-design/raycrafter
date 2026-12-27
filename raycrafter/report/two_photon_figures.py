"""The plots of the two-photon spot (#595): its pictures, and its size and signal across the scan
(``core.two_photon``)."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from raycrafter import palette
from raycrafter.core.two_photon import TwoPhotonScan, TwoPhotonSpot, figure_text, width_rows
from raycrafter.report.figures import not_applicable_figure, style_axes

SPOT_FIGURE_SIZE = (7.0, 5.0)  # inches
SCAN_FIGURE_SIZE = (6.4, 5.6)
# Of the spot's figure, in inches: the margins of its pictures, and the table's columns
SPOT_LEFT, SPOT_RIGHT, SPOT_TOP, SPOT_BOTTOM = 0.65, 0.12, 0.12, 0.55
WIDEST_SPOT_PICTURE = 2.2  # inches: beyond it there is no room for the table
TABLE_BELOW_PICTURE = 0.7  # room for the axis's name
TABLE_LINE = 0.23
NUMBER_COLUMNS = (2.3, 2.95, 3.75)  # the right edges of x, y and z, from the table's left


def draw_two_photon_spot(result: TwoPhotonSpot) -> Figure:
    """The spot from the side, upright, the light coming from above (x, z), and at its left along the
    light (x, y), at one scale, with a line round the part brighter than half; its full widths at half
    maximum are under that."""
    if result.unavailable_reason:
        return not_applicable_figure(result.unavailable_reason)
    figure = Figure(figsize=SPOT_FIGURE_SIZE)
    width, height = SPOT_FIGURE_SIZE
    tall = height - SPOT_TOP - SPOT_BOTTOM
    wide = tall * float(np.ptp(result.across_um) / np.ptp(result.along_um))
    if wide > WIDEST_SPOT_PICTURE:
        tall, wide = tall * WIDEST_SPOT_PICTURE / wide, WIDEST_SPOT_PICTURE
    top = height - SPOT_TOP
    across, along = result.across_um, result.along_um
    for left, values, up, picture_height, name in (
        (SPOT_LEFT, result.face_on, across, wide, "y (µm)"),
        (width - SPOT_RIGHT - wide, result.side_on.T, along, tall, "z, along the light (µm)"),
    ):
        axes = figure.add_axes(
            (left / width, (top - picture_height) / height, wide / width, picture_height / height)
        )
        style_axes(axes)
        axes.grid(False)
        axes.imshow(
            values,
            origin="lower",
            extent=(across[0], across[-1], up[0], up[-1]),
            cmap="inferno",
            vmin=0.0,
            vmax=1.0,
            aspect="auto",  # the axes have the picture's own shape
        )
        axes.contour(across, up, values, levels=[0.5], colors="white", linewidths=0.8)
        axes.set_xlabel("x (µm)")
        axes.set_ylabel(name)
        axes.xaxis.set_major_locator(MaxNLocator(3))
        axes.yaxis.set_major_locator(MaxNLocator(3 if up is across else 7))
    axes.invert_yaxis()  # of the side view: the light comes from above
    axes.annotate(
        "light",
        xy=(0.88, 0.89),
        xytext=(0.88, 0.985),
        xycoords="axes fraction",
        ha="center",
        va="top",
        color="white",
        fontsize=9,
        arrowprops={"arrowstyle": "->", "color": "white", "linewidth": 1.0},
    )
    _write_widths(figure, result, top - wide - TABLE_BELOW_PICTURE)
    return figure


def _write_widths(figure: Figure, result: TwoPhotonSpot, top_inches: float) -> None:
    """The table of full widths at half maximum, under the picture along the light."""
    width, height = SPOT_FIGURE_SIZE

    def write(right_inches: float | None, line: int, text: str, **style) -> None:
        left = SPOT_LEFT - 0.45
        x = left if right_inches is None else left + right_inches
        figure.text(
            x / width,
            (top_inches - line * TABLE_LINE) / height,
            text,
            ha="left" if right_inches is None else "right",
            va="baseline",
            fontsize=9,
            **style,
        )

    write(None, 0, "FWHM, two-photon (µm)", color=palette.TEXT, weight="bold")
    for right, name in zip(NUMBER_COLUMNS, ("x", "y", "z (depth)")):
        write(right, 1, name, color=palette.TEXT_SECONDARY)
    for line, (name, widths) in enumerate(width_rows(result), start=2):
        style = {"color": palette.TEXT if line == 2 else palette.TEXT_SECONDARY}
        if line == 2:
            style["weight"] = "bold"
        write(None, line, name, **style)
        for right, each in zip(NUMBER_COLUMNS, widths):
            write(right, line, figure_text(each), **style)


def draw_two_photon_scan(result: TwoPhotonScan) -> Figure:
    """The spot's full widths at half maximum in x and y, that in z, and the signal against angle, with the same
    light's widths without aberrations dashed."""
    if result.unavailable_reason:
        return not_applicable_figure(result.unavailable_reason)
    figure = Figure(figsize=SCAN_FIGURE_SIZE)
    size_axes, length_axes, signal_axes = figure.subplots(3, 1, sharex=True)
    figure.subplots_adjust(left=0.12, right=0.97, top=0.97, bottom=0.1, hspace=0.12)
    for axes, name in (
        (size_axes, "FWHM in x, y (µm)"),
        (length_axes, "FWHM in z (µm)"),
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
