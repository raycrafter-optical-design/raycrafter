"""The plots of what the glass does: transmission (#88) and GDD (#87) against wavelength."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

from raycrafter import palette
from raycrafter.core.dispersion import DispersionSpectrum
from raycrafter.core.transmission import TransmissionSpectrum
from raycrafter.report.figures import LEGEND_ABOVE_MARGINS, WIDE_FIGURE_SIZE, WIDE_MARGINS, new_axes


def _mark_wavelength(axes, wavelength_nm: float) -> None:
    """A pale line at the field's own wavelength, labelled with it."""
    axes.axvline(wavelength_nm, color=palette.FAINT, linewidth=4, alpha=0.7, zorder=1)
    axes.annotate(
        f"{wavelength_nm:g} nm",
        (wavelength_nm, 0.03),
        xycoords=("data", "axes fraction"),
        xytext=(4, 0),
        textcoords="offset points",
        fontsize=8,
        color=palette.TEXT,
    )


def draw_transmission(spectrum: TransmissionSpectrum, wavelength_nm: float) -> Figure:
    """The share of the light that gets through the lenses against wavelength: in all, and
    what the surfaces and the glass would each pass alone."""
    figure, axes = new_axes(
        WIDE_FIGURE_SIZE, LEGEND_ABOVE_MARGINS, "wavelength (nm)", "transmission (%)"
    )
    if spectrum.unavailable_reason:
        axes.set_title(spectrum.unavailable_reason, fontsize=10, color=palette.TEXT)
        return figure
    lines = [
        (spectrum.total, "through the lenses", palette.TANGENTIAL, "-", 2.0),
        (spectrum.surfaces, "surfaces alone", palette.SAGITTAL, "--", 1.2),
        (spectrum.glass, "glass alone", palette.AIRY, ":", 1.6),
    ]
    if spectrum.objectives_not_counted:
        axes.set_title("Objective not counted", fontsize=10, color=palette.TEXT, loc="left")
    if spectrum.has_black_box:
        lines.append((spectrum.black_box, "black box alone", palette.FAINT, "-.", 1.4))
    if spectrum.polarisation is not None:
        lines.append((spectrum.polarisation, "polarisation alone", palette.FAINT, "--", 1.4))
    for values, label, colour, style, width in lines:
        axes.plot(
            spectrum.wavelengths_nm,
            100.0 * values,
            color=colour,
            linestyle=style,
            linewidth=width,
            label=label,
        )
    _mark_wavelength(axes, wavelength_nm)
    axes.set_xlim(spectrum.wavelengths_nm[0], spectrum.wavelengths_nm[-1])
    axes.set_ylim(0, 103)
    axes.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncols=len(lines),
        frameon=False,
        fontsize=8,
        labelcolor=palette.TEXT,
    )
    return figure


def draw_dispersion(spectrum: DispersionSpectrum, wavelength_nm: float) -> Figure:
    """The GDD of all the glass against wavelength."""
    figure, axes = new_axes(WIDE_FIGURE_SIZE, WIDE_MARGINS, "wavelength (nm)", "GDD (fs²)")
    if spectrum.unavailable_reason:
        axes.set_title(spectrum.unavailable_reason, fontsize=10, color=palette.TEXT)
        return figure
    axes.axhline(0, color=palette.FAINT, linewidth=1)
    axes.plot(spectrum.wavelengths_nm, spectrum.gdd_fs2, color=palette.TANGENTIAL, linewidth=2)
    _mark_wavelength(axes, wavelength_nm)
    if spectrum.objectives_not_counted:
        axes.set_title("Objective not counted", fontsize=10, color=palette.TEXT)
    axes.set_xlim(spectrum.wavelengths_nm[0], spectrum.wavelengths_nm[-1])
    largest = float(np.max(np.abs(spectrum.gdd_fs2), initial=0.0)) or 1.0
    axes.set_ylim(min(0.0, float(spectrum.gdd_fs2.min())) - 0.05 * largest, 1.1 * largest)
    return figure
