"""The plots of all the design's wavelengths together (#89): the combined spot, the
polychromatic MTF and the focus shift against wavelength."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

from raycrafter import palette
from raycrafter.core.polychromatic import (
    FocalShiftResult,
    PolychromaticMtfResult,
    PolychromaticSpotResult,
    compute_focal_shift,
    compute_polychromatic_mtf,
    compute_polychromatic_spot,
)
from raycrafter.core.state import OpticalState
from raycrafter.report.figures import new_axes, note_airy

FIGURE_SIZE = (4.4, 4.2)  # inches: three side by side in the report
MARGINS = dict(left=0.17, right=0.96, top=0.96, bottom=0.13)


def draw_colour_plot(state: OpticalState, kind: str) -> Figure:
    """Compute and draw "colour_spot", "colour_mtf" or "focal_shift" for the selected field."""
    if kind == "colour_spot":
        return draw_colour_spot(compute_polychromatic_spot(state))
    if kind == "colour_mtf":
        return draw_colour_mtf(compute_polychromatic_mtf(state))
    return draw_focal_shift(compute_focal_shift(state))


def draw_colour_spot(result: PolychromaticSpotResult) -> Figure:
    """Every wavelength's spot about the centroid of them all, with the Airy radius dashed."""
    figure, axes = new_axes(FIGURE_SIZE, MARGINS, "x (µm)", "y (µm)")
    if result.unavailable_reason:
        _say(axes, result.unavailable_reason)
        return figure
    axes.set_aspect("equal", adjustable="box")
    colours = palette.curve_colours([each.wavelength_nm for each in result.wavelengths])
    reach = 0.0
    for each, colour in zip(result.wavelengths, colours):
        axes.scatter(
            each.x_um,
            each.y_um,
            s=9,
            color=colour,
            linewidths=0,
            label=f"{each.wavelength_nm:g} nm",
        )
        reach = max(reach, float(np.abs([each.x_um, each.y_um]).max(initial=0.0)))
    if np.isfinite(result.airy_radius_um):
        angles = np.linspace(0.0, 2.0 * np.pi, 160)
        axes.plot(
            result.airy_radius_um * np.cos(angles),
            result.airy_radius_um * np.sin(angles),
            color=palette.AIRY,
            linewidth=1.3,
            linestyle="--",
        )
        reach = max(reach, result.airy_radius_um)
        note_airy(axes, result.airy_note)
    half_width = 1.25 * reach or 1.0
    axes.set_xlim(-half_width, half_width)
    axes.set_ylim(-half_width, half_width)
    axes.legend(frameon=False, fontsize=8, labelcolor=palette.TEXT, loc="upper right")
    return figure


def draw_colour_mtf(result: PolychromaticMtfResult) -> Figure:
    """The polychromatic MTF, tangential and sagittal, with the diffraction limit dashed; a
    geometric MTF (#551) says so in its curves' names."""
    figure, axes = new_axes(FIGURE_SIZE, MARGINS, "spatial frequency (cycles/mm)", "modulation")
    if result.unavailable_reason:
        _say(axes, result.unavailable_reason)
        return figure
    for values, label in (
        (result.limit_tangential, "diffraction limit"),
        (result.limit_sagittal, None),
    ):
        axes.plot(
            result.frequency, values, color=palette.AIRY, linewidth=1.3, linestyle="--", label=label
        )
    kind = " (geometric)" if result.geometric else ""
    for values, colour, label in (
        (result.tangential, palette.TANGENTIAL, f"tangential{kind}"),
        (result.sagittal, palette.SAGITTAL, f"sagittal{kind}"),
    ):
        axes.plot(result.frequency, values, color=colour, linewidth=2, label=label)
    axes.set_xlim(0, result.frequency[-1])
    axes.set_ylim(0, 1.02)
    axes.legend(frameon=False, fontsize=8, labelcolor=palette.TEXT)
    return figure


def draw_focal_shift(result: FocalShiftResult) -> Figure:
    """Best focus against wavelength, with the image plane and the design's wavelengths."""
    figure, axes = new_axes(FIGURE_SIZE, MARGINS, "wavelength (nm)", "focus from image plane (mm)")
    if result.unavailable_reason:
        _say(axes, result.unavailable_reason)
        return figure
    axes.axhline(0, color=palette.IMAGE, linewidth=1.5)
    axes.plot(result.wavelengths_nm, result.shift_mm, color=palette.TEXT, linewidth=1.6)
    colours = palette.curve_colours(result.design_wavelengths_nm)
    for wavelength, shift, colour in zip(
        result.design_wavelengths_nm, result.design_shift_mm, colours
    ):
        axes.plot(wavelength, shift, marker="o", markersize=7, color=colour, linestyle="none")
    return figure


def _say(axes, text: str) -> None:
    """Why there is nothing to draw, in the middle of the empty axes."""
    axes.text(
        0.5,
        0.5,
        text,
        ha="center",
        va="center",
        wrap=True,
        fontsize=9,
        color=palette.TEXT,
        transform=axes.transAxes,
    )
