"""The plots of the wavefront: the point spread function (#49), and the Strehl ratio and RMS
wavefront error against field angle (#47)."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

from raycrafter import palette
from raycrafter.core.far_field import picture_scale
from raycrafter.core.light_sheet import SQRT_2, LightSheetResult
from raycrafter.core.plot_geometry import PSF_LOG_DECADES, psf_levels
from raycrafter.core.wavefront import DIFFRACTION_LIMIT_STREHL
from raycrafter.core.wavefront_results import PsfResult, WavefrontVsFieldResult
from raycrafter.report.figures import new_axes, note_airy, style_axes

PSF_FIGURE_SIZE = (5.6, 4.2)  # inches
SWEEP_FIGURE_SIZE = (6.4, 5.0)
# The RMS wavefront error (waves) of a Strehl ratio of 0.8, for small errors (Marechal).
DIFFRACTION_LIMIT_RMS_WAVES = float(np.sqrt(-np.log(DIFFRACTION_LIMIT_STREHL)) / (2.0 * np.pi))


def draw_psf(result: PsfResult, logarithmic: bool = False) -> Figure:
    """The PSF face-on about where the chief ray lands, with the Airy radius dashed; against
    the angle for light that leaves parallel (``far_field``, #596)."""
    scale = picture_scale(result)
    figure, axes = new_axes(
        PSF_FIGURE_SIZE,
        dict(left=0.15, right=0.93, top=0.96, bottom=0.13),
        scale.x_label,
        scale.y_label,
    )
    if result.unavailable_reason:
        title = result.unavailable_reason
        if np.isfinite(result.rms_wavefront_waves):  # too steep for a PSF, not for the RMS (#218)
            title += f"\n\nRMS wavefront error {result.rms_wavefront_waves:.4g} waves"
        axes.set_title(title, fontsize=8.5, color=palette.TEXT, wrap=True)
        return figure
    axes.grid(False)
    values, low, high = psf_levels(result.intensity, logarithmic)
    extent = (scale.x[0], scale.x[-1], scale.y[0], scale.y[-1])
    image = axes.imshow(
        values, origin="lower", extent=extent, cmap="inferno", vmin=low, vmax=high, aspect="equal"
    )
    if np.isfinite(scale.peak[0]):
        angles = np.linspace(0.0, 2.0 * np.pi, 120)
        axes.plot(
            scale.peak[0] + scale.airy_half_widths[0] * np.cos(angles),
            scale.peak[1] + scale.airy_half_widths[1] * np.sin(angles),
            color="white",
            linestyle="--",
            linewidth=1.0,
        )
        note_airy(axes, result.airy_note, colour="white")
    bar = figure.colorbar(image, ax=axes, shrink=0.85)
    label = f"log10 of intensity over {PSF_LOG_DECADES:g} decades" if logarithmic else "intensity"
    bar.set_label(label, fontsize=9, color=palette.TEXT)
    bar.ax.tick_params(labelsize=8, colors=palette.TEXT)
    return figure


def draw_light_sheet(result: LightSheetResult) -> Figure:
    """A light sheet's FWHM (solid) and 1/e^2 width (dashed) against the distance from the
    image plane, its waist a dot and its length (FWHM within sqrt(2) of the waist's) shaded
    (#439; the window's ``LightSheetPlot``)."""
    figure, axes = new_axes(
        PSF_FIGURE_SIZE,
        dict(left=0.13, right=0.96, top=0.96, bottom=0.13),
        "from the image plane (mm)",
        "sheet thickness (µm)",
    )
    if np.isfinite(result.length_mm):
        axes.axvspan(
            result.length_start_mm, result.length_end_mm, color=palette.TANGENTIAL, alpha=0.15
        )
    axes.axvline(0.0, color=palette.IMAGE, linewidth=1.5)
    axes.axhline(SQRT_2 * result.waist_fwhm_um, color=palette.AIRY, linestyle=":", linewidth=1)
    axes.plot(result.z_mm, result.fwhm_um, color=palette.TANGENTIAL, linewidth=1.8, label="FWHM")
    axes.plot(
        result.z_mm,
        result.e2_width_um,
        color=palette.TANGENTIAL,
        linestyle="--",
        linewidth=1.1,
        label="1/e²",
    )
    axes.plot([result.waist_z_mm], [result.waist_fwhm_um], "o", color=palette.TANGENTIAL)
    axes.set_xlim(result.z_mm[0], result.z_mm[-1])
    axes.set_ylim(0.0, 1.05 * float(np.nanmax(result.e2_width_um, initial=1.0)))
    axes.legend(fontsize=8, frameon=False)
    return figure


def draw_wavefront_vs_field(result: WavefrontVsFieldResult) -> Figure:
    """Strehl ratio (above) and RMS wavefront error (below) against field angle, a curve for
    each wavelength, with the diffraction limit dashed. A hollow marker means part of the
    light is cut off at that angle."""
    figure = Figure(figsize=SWEEP_FIGURE_SIZE)
    strehl_axes, rms_axes = figure.subplots(2, 1, sharex=True)
    figure.subplots_adjust(left=0.12, right=0.97, top=0.9, bottom=0.1, hspace=0.12)
    for axes, label in ((strehl_axes, "Strehl ratio"), (rms_axes, "RMS wavefront (waves)")):
        style_axes(axes)
        axes.set_ylabel(label, fontsize=10, color=palette.TEXT)
    rms_axes.set_xlabel(result.angle_label, fontsize=10, color=palette.TEXT)
    if result.unavailable_reason:
        strehl_axes.set_title(result.unavailable_reason, fontsize=8.5, color=palette.TEXT)
        return figure
    colours = palette.curve_colours(result.wavelengths_nm)
    for row, (wavelength, colour) in enumerate(zip(result.wavelengths_nm, colours)):
        marker = "os^Dv"[row % 5]
        for axes, values in ((strehl_axes, result.strehl), (rms_axes, result.rms_waves)):
            whole = [int(n) for n in np.flatnonzero(~result.vignetted[row])]
            axes.plot(
                result.angles_deg,
                values[row],
                color=colour,
                linewidth=1.6,
                marker=marker,
                markersize=4,
                markevery=whole,
                label=f"{wavelength:g} nm",
            )
            cut = result.vignetted[row]
            axes.plot(
                result.angles_deg[cut],
                values[row][cut],
                linestyle="none",
                marker=marker,
                markersize=4,
                color=colour,
                markerfacecolor="white",
            )
    for axes, limit in (
        (strehl_axes, DIFFRACTION_LIMIT_STREHL),
        (rms_axes, DIFFRACTION_LIMIT_RMS_WAVES),
    ):
        axes.axhline(limit, color=palette.AIRY, linestyle="--", linewidth=1.1)
    strehl_axes.set_ylim(0, 1.04)
    finite = result.rms_waves[np.isfinite(result.rms_waves)]
    top = max(float(finite.max(initial=0.0)), DIFFRACTION_LIMIT_RMS_WAVES)
    rms_axes.set_ylim(0, 1.15 * top)
    rms_axes.set_xlim(0, result.angles_deg[-1] * 1.02)
    strehl_axes.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncols=min(len(result.wavelengths_nm), 4),
        frameon=False,
        fontsize=8.5,
        labelcolor=palette.TEXT,
    )
    return figure
