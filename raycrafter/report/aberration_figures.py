"""The plots of the aberrations in depth (#229): the wavefront map and OPD fan, the encircled
energy, the angle of incidence on the image against image height, the Seidel diagram, and the
wavefront's Zernike terms as bars and as a triangle of their shapes (#504).

For now they are in the report only, not in the window.
"""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from raycrafter import palette
from raycrafter.core import aberrated_lens
from raycrafter.core.encircled_energy import EncircledEnergyResult, compute_encircled_energy
from raycrafter.core.plot_geometry import opd_fan_limit_waves
from raycrafter.core.seidel import TERM_NAMES, TERM_TITLES, SeidelResult, compute_seidel
from raycrafter.core.state import OpticalState
from raycrafter.core.telecentricity import IncidentAngleResult, compute_incident_angles
from raycrafter.core.wavefront_map import (
    OpdFanResult,
    WavefrontMapResult,
    compute_opd_fan,
    compute_wavefront_map,
)
from raycrafter.core.zernike import (
    ZernikeResult,
    compute_zernike,
    zernike_terms,
    zernike_text,
    zernike_values,
)
from raycrafter.report.figures import (
    LEGEND_ABOVE_MARGINS,
    WIDE_FIGURE_SIZE,
    new_axes,
    note_airy,
    style_axes,
)

MAP_FIGURE_SIZE = (5.6, 4.2)  # inches, as the PSF's
FAN_FIGURE_SIZE = (6.6, 3.9)
SEIDEL_FIGURE_SIZE = (13.4, 4.0)  # the full width of the page
SEIDEL_SUM_FIGURE_SIZE = (13.4, 2.6)
ZERNIKE_BARS_FIGURE_SIZE = (13.4, 2.8)  # the full width of the page, as the Seidel sums
ZERNIKE_TRIANGLE_FIGURE_SIZE = (13.4, 6.4)
# Terms 1 to 4 (piston, tilt, defocus) depend on the reference and the evaluation plane: muted.
ZERNIKE_PLACEMENT_TERMS = 4
# In the triangle, a term is faded if it is smaller than this share of the largest aberration
# (terms 5 to 21), or than this many waves; a term below the last is written as 0.
ZERNIKE_FADE_SHARE = 0.02
ZERNIKE_FADE_WAVES = 0.005
ZERNIKE_ZERO_WAVES = 5e-5
ZERNIKE_DISC_PIXELS = 101  # across each shape in the triangle
# One colour for each Seidel term, in the order of ``seidel.TERM_NAMES``.
SEIDEL_COLOURS = (
    palette.TANGENTIAL,
    palette.SAGITTAL,
    palette.STOP,
    palette.DETECTOR,
    palette.SOURCE,
    palette.CHIEF_RAY,
    palette.CARDINAL,
)


def draw_aberration_plot(state: OpticalState, kind: str) -> Figure:
    """Run the analysis behind one of ``figures.ABERRATION_PLOTS`` on ``state`` and draw it."""
    if kind == "wavefront_map":
        return draw_wavefront_map(compute_wavefront_map(state))
    if kind == "opd_fan":
        return draw_opd_fan(compute_opd_fan(state))
    if kind == "encircled_energy":
        return draw_encircled_energy(compute_encircled_energy(state))
    if kind == "incident_angles":
        return draw_incident_angles(compute_incident_angles(state))
    if kind == "seidel":
        return draw_seidel(compute_seidel(state))
    if kind == "zernike":
        return draw_zernike_bars(compute_zernike(state))
    if kind == "zernike_triangle":
        return draw_zernike_triangle(compute_zernike(state))
    raise ValueError(f"Not a plot of the aberrations: {kind!r}")


def _say_why(axes, reason: str) -> None:
    """Say in an empty plot's title why it is empty."""
    axes.set_title(reason, fontsize=8.5, color=palette.TEXT, wrap=True)


def draw_wavefront_map(result: WavefrontMapResult) -> Figure:
    """The optical path difference across the pupil, face-on, with the pupil's rim."""
    figure, axes = new_axes(
        MAP_FIGURE_SIZE,
        dict(left=0.15, right=0.93, top=0.96, bottom=0.13),
        "pupil x",
        "pupil y",
    )
    if result.unavailable_reason:
        _say_why(axes, result.unavailable_reason)
        return figure
    axes.grid(False)
    # Red where the OPD is positive, blue where negative (Zemax's sign, #505), white at zero.
    largest = float(np.nanmax(np.abs(result.opd_waves))) or 1e-3
    step_x = result.pupil_x[1] - result.pupil_x[0] if result.pupil_x.size > 1 else 0.01
    step_y = result.pupil_y[1] - result.pupil_y[0] if result.pupil_y.size > 1 else 0.01
    extent = (
        result.pupil_x[0] - step_x / 2,
        result.pupil_x[-1] + step_x / 2,
        result.pupil_y[0] - step_y / 2,
        result.pupil_y[-1] + step_y / 2,
    )
    image = axes.imshow(
        np.ma.masked_invalid(result.opd_waves),
        origin="lower",
        extent=extent,
        cmap="RdBu_r",
        vmin=-largest,
        vmax=largest,
        aspect="equal",
        interpolation="nearest",
    )
    # The rays on the rim would poke out of it as half pixels: show the disc only.
    rim = Circle(
        (0.0, 0.0),
        1.0,
        transform=axes.transData,
        facecolor="none",
        edgecolor=palette.FAINT,
        linewidth=1.0,
    )
    axes.add_patch(rim)
    image.set_clip_path(rim)
    axes.set_xlim(-1.05, 1.05)
    axes.set_ylim(-1.05, 1.05)
    bar = figure.colorbar(image, ax=axes, shrink=0.85)
    bar.set_label("OPD (waves)", fontsize=9, color=palette.TEXT)
    bar.ax.tick_params(labelsize=8, colors=palette.TEXT)
    return figure


def draw_opd_fan(result: OpdFanResult) -> Figure:
    """The optical path difference along y (tangential, left) and x (sagittal, right) of the
    pupil, a curve for each wavelength."""
    figure = Figure(figsize=FAN_FIGURE_SIZE)
    tangential_axes, sagittal_axes = figure.subplots(1, 2, sharey=True)
    figure.subplots_adjust(left=0.11, right=0.98, top=0.84, bottom=0.16, wspace=0.08)
    for axes, label in ((tangential_axes, "pupil y"), (sagittal_axes, "pupil x")):
        style_axes(axes)
        axes.set_xlabel(label)
        axes.axhline(0, color=palette.FAINT, linewidth=1)
        axes.set_xlim(-1.02, 1.02)
    tangential_axes.set_ylabel("OPD (waves)")
    tangential_axes.set_title("tangential", fontsize=9, color=palette.TEXT_MUTED)
    sagittal_axes.set_title("sagittal", fontsize=9, color=palette.TEXT_MUTED)
    if result.unavailable_reason:
        _say_why(tangential_axes, result.unavailable_reason)
        return figure

    colours = palette.curve_colours(result.wavelengths_nm)
    for row, (wavelength, colour) in enumerate(zip(result.wavelengths_nm, colours)):
        for axes, pupil, values in (
            (tangential_axes, result.pupil, result.tangential_waves[row]),
            (sagittal_axes, result.sagittal_pupil, result.sagittal_waves[row]),
        ):
            axes.plot(pupil, values, color=colour, linewidth=1.8, label=f"{wavelength:g} nm")
    every = np.concatenate([result.tangential_waves.ravel(), result.sagittal_waves.ravel()])
    every = every[np.isfinite(every)]
    largest = float(np.abs(every).max(initial=0.0))
    limit = opd_fan_limit_waves(largest)
    tangential_axes.set_ylim(-limit, limit)
    figure.legend(
        *tangential_axes.get_legend_handles_labels(),
        loc="upper center",
        ncols=min(len(result.wavelengths_nm), 5),
        frameon=False,
        fontsize=8.5,
        labelcolor=palette.TEXT,
    )
    return figure


def draw_encircled_energy(result: EncircledEnergyResult) -> Figure:
    """The share of the light within a radius of the image's centre: from diffraction, from
    the rays alone, and for a perfect lens; the Airy radius dotted."""
    figure, axes = new_axes(
        WIDE_FIGURE_SIZE, LEGEND_ABOVE_MARGINS, "radius (µm)", "share of the light"
    )
    if result.unavailable_reason:
        _say_why(axes, result.unavailable_reason)
        return figure
    radius = result.radius_um
    if result.diffraction.size:
        axes.plot(
            radius, result.diffraction, color=palette.TANGENTIAL, linewidth=2.0, label="diffraction"
        )
    axes.plot(
        radius,
        result.geometric,
        color=palette.SAGITTAL,
        linewidth=1.6,
        linestyle="--",
        label="geometric (rays)",
    )
    if result.limit.size:  # none for a cylinder's unfocused section (#400)
        axes.plot(
            radius,
            result.limit,
            color=palette.AIRY,
            linewidth=1.2,
            linestyle="-.",
            label="diffraction limit",
        )
    if np.isfinite(result.airy_radius_um) and result.airy_radius_um <= radius[-1]:
        axes.axvline(result.airy_radius_um, color=palette.AIRY, linestyle=":", linewidth=1.0)
    axes.set_xlim(0.0, encircled_energy_view_um(result))
    axes.set_ylim(0.0, 1.02)
    axes.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncols=3,
        frameon=False,
        fontsize=8.5,
        labelcolor=palette.TEXT,
    )
    note_airy(axes, result.airy_note, what="Airy radius")
    return figure


def encircled_energy_view_um(result: EncircledEnergyResult) -> float:
    """How far along the radius (um) to show. The curves are worked out further out than is
    worth looking at (for the share of the whole), so the plot stops once they have nearly all
    risen: at least 4 Airy radii, and past where the rays reach 99 % and the main curve 90 %."""
    curve = "diffraction" if result.diffraction.size else "geometric"
    candidates = [
        4.0 * result.airy_radius_um,
        1.2 * result.radius_for_share_um(0.99, "geometric"),
        1.5 * result.radius_for_share_um(0.9, curve),
    ]
    reached = [value for value in candidates if np.isfinite(value)]  # NaN: never got there
    furthest = float(result.radius_um[-1])
    return min(furthest, max(reached)) if reached else furthest


def draw_incident_angles(result: IncidentAngleResult) -> Figure:
    """The angles at which the chief and marginal rays meet the image, against image height."""
    figure, axes = new_axes(
        WIDE_FIGURE_SIZE, LEGEND_ABOVE_MARGINS, "image height (mm)", "angle of incidence (deg)"
    )
    if result.unavailable_reason:
        _say_why(axes, result.unavailable_reason)
        return figure
    axes.axhline(0, color=palette.FAINT, linewidth=1)
    styles = (
        ("chief ray", palette.CHIEF_RAY, "-", 2.0),
        ("upper marginal ray", palette.MARGINAL_RAY, "--", 1.4),
        ("lower marginal ray", palette.MARGINAL_RAY, ":", 1.4),
    )
    height = result.image_height_mm
    for values, (label, colour, line, width) in zip(result.angles_deg, styles):
        axes.plot(
            height,
            values,
            color=colour,
            linestyle=line,
            linewidth=width,
            label=label,
            marker="o",
            markersize=2.5,
        )
    finite = np.isfinite(height)
    if finite.any() and np.nanmax(height) > 0.0:
        axes.set_xlim(0.0, 1.02 * float(np.nanmax(height)))
    axes.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncols=3,
        frameon=False,
        fontsize=8.5,
        labelcolor=palette.TEXT,
    )
    return figure


def draw_seidel(result: SeidelResult, sum_only: bool = False) -> Figure:
    """Each surface's Seidel coefficients (mm) as a group of bars, and their sums at the right.
    With ``sum_only`` just the sums, one bar for each term (the report's default, Rob 261206)."""
    # The full chart keeps room at the top for its legend; the sums have none, so little gap.
    figure, axes = new_axes(
        SEIDEL_SUM_FIGURE_SIZE if sum_only else SEIDEL_FIGURE_SIZE,
        dict(left=0.06, right=0.99, top=0.96 if sum_only else 0.86, bottom=0.2),
        "",
        "coefficient (mm)",
    )
    if result.unavailable_reason:
        _say_why(axes, result.unavailable_reason)
        return figure
    if sum_only:
        return _draw_seidel_sums(figure, axes, result)
    legend = [f"{name} {TERM_TITLES[name]}" for name in TERM_NAMES]
    _draw_surface_groups(axes, result, np.vstack([result.terms, result.sums]), legend)
    return figure


def _draw_surface_groups(axes, result: SeidelResult, rows: np.ndarray, legend: list[str]) -> None:
    """One group of bars for each surface and one for the sums at the right (``rows``, the last
    of them the sums), a bar for each term, named in a legend above."""
    # At the evaluation plane the sums are over the surfaces in front of it only (#249).
    labels = [*result.surface_labels, "Sum to the plane" if result.evaluation_plane else "Sum"]
    width = 0.8 / len(legend)
    places = np.arange(len(labels), dtype=float)
    places[-1] += 0.5  # a gap before the sums
    for column, (label, colour) in enumerate(zip(legend, SEIDEL_COLOURS)):
        offset = (column - (len(legend) - 1) / 2) * width
        axes.bar(places + offset, rows[:, column], width=width, color=colour, label=label)
    axes.axhline(0, color=palette.AIRY, linewidth=0.8)
    axes.axvline(places[-1] - 0.75, color=palette.FAINT, linewidth=1.0)
    axes.set_xticks(places)
    axes.set_xticklabels(
        labels,
        rotation=30 if len(labels) > 8 else 0,
        ha="right" if len(labels) > 8 else "center",
        fontsize=8.5,
    )
    axes.grid(axis="x", visible=False)
    axes.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncols=len(legend),
        frameon=False,
        fontsize=8.5,
        labelcolor=palette.TEXT,
    )


def _draw_seidel_sums(figure: Figure, axes, result: SeidelResult) -> Figure:
    """The sums over the surfaces, one bar for each Seidel term."""
    places = np.arange(len(TERM_NAMES))
    axes.bar(places, result.sums, width=0.6, color=SEIDEL_COLOURS)
    axes.axhline(0, color=palette.AIRY, linewidth=0.8)
    axes.set_xticks(places)
    axes.set_xticklabels([f"{name} {TERM_TITLES[name]}" for name in TERM_NAMES], fontsize=8.5)
    axes.set_ylabel("sum of the surfaces (mm)")
    axes.grid(axis="x", visible=False)
    return figure


def draw_seidel_waves(result: SeidelResult, sum_only: bool = True) -> Figure:
    """The wavefront coefficients of the sums (W040, W131, W222, W220, W311, in waves at the
    selected field's wavelength), one bar each, in the colours of the S they come from: the same
    numbers as ``draw_seidel``'s in other units. Without ``sum_only``, each surface's too."""
    figure, axes = new_axes(
        SEIDEL_SUM_FIGURE_SIZE if sum_only else SEIDEL_FIGURE_SIZE,
        dict(left=0.06, right=0.99, top=0.96 if sum_only else 0.86, bottom=0.2),
        "",
        f"waves at {result.wavelength_nm:g} nm",
    )
    if result.unavailable_reason:
        _say_why(axes, result.unavailable_reason)
        return figure
    names = aberrated_lens.TERM_NAMES
    legend = [f"{name} {aberrated_lens.TERM_TITLES[name]}" for name in names]
    waves_of_sums = list(result.wavefront_coefficients_waves.values())
    if not sum_only:
        _draw_surface_groups(
            axes, result, np.vstack([result.waves_by_surface, waves_of_sums]), legend
        )
        return figure
    places = np.arange(len(names))
    # W040 to W311 are in the colours of S1 to S5
    axes.bar(places, waves_of_sums, width=0.6, color=SEIDEL_COLOURS[: len(names)])
    axes.axhline(0, color=palette.AIRY, linewidth=0.8)
    axes.set_xticks(places)
    axes.set_xticklabels(legend, fontsize=8.5)
    axes.set_ylabel("sum of the surfaces (waves)")
    axes.grid(axis="x", visible=False)
    return figure


def draw_zernike_bars(result: ZernikeResult) -> Figure:
    """The 21 Zernike coefficients (waves, Noll's order) as bars; piston, tilt and defocus
    muted, as they depend on the reference and on where the image plane is."""
    figure, axes = new_axes(
        ZERNIKE_BARS_FIGURE_SIZE,
        dict(left=0.06, right=0.99, top=0.9, bottom=0.2),
        "Noll index j",
        "coefficient (waves)",
    )
    if result.unavailable_reason:
        _say_why(axes, result.unavailable_reason)
        return figure
    values = result.coefficients_waves
    indices = np.arange(1, values.size + 1)
    colours = [
        palette.TEXT_MUTED if index <= ZERNIKE_PLACEMENT_TERMS else palette.ACCENT
        for index in indices
    ]
    axes.bar(indices, values, width=0.7, color=colours)
    axes.axhline(0, color=palette.AIRY, linewidth=0.8)
    axes.set_xticks(indices)
    axes.set_xlim(0.4, indices[-1] + 0.6)
    axes.grid(axis="x", visible=False)
    axes.set_title(zernike_text(result), fontsize=9, color=palette.TEXT_MUTED)
    return figure


def draw_zernike_triangle(result: ZernikeResult) -> Figure:
    """The 21 Zernike shapes in the usual triangle: a row for each radial order n (0 at the
    top), placed across by the azimuthal order m. Each shape is drawn in its own colour scale
    (red positive, blue negative, as the wavefront map), with its index, name
    and this design's coefficient; terms too small to matter are faded. With no terms, only
    the reason."""
    if result.unavailable_reason:
        figure, axes = new_axes(ZERNIKE_TRIANGLE_FIGURE_SIZE, dict(top=0.9), "", "")
        axes.set_axis_off()
        _say_why(axes, result.unavailable_reason)
        return figure
    figure = Figure(figsize=ZERNIKE_TRIANGLE_FIGURE_SIZE)
    terms = zernike_terms()
    rows = max(term.radial_order for term in terms) + 1
    columns = 2 * rows - 1  # m from -(rows - 1) to rows - 1
    line = np.linspace(-1.0, 1.0, ZERNIKE_DISC_PIXELS)
    x, y = np.meshgrid(line, line)
    outside = x**2 + y**2 > 1.0
    values = result.coefficients_waves
    largest = float(np.abs(values[ZERNIKE_PLACEMENT_TERMS:]).max(initial=0.0))
    threshold = max(ZERNIKE_FADE_SHARE * largest, ZERNIKE_FADE_WAVES)
    # Each disc's axes, in figure fractions: a cell of the grid, with room below for the words.
    cell_width, cell_height = 1.0 / columns, 1.0 / rows
    disc = 0.62 * cell_height
    for term in terms:
        column = term.azimuthal_order + rows - 1
        left = (column + 0.5) * cell_width - disc * ZERNIKE_TRIANGLE_FIGURE_SIZE[1] / (
            2 * ZERNIKE_TRIANGLE_FIGURE_SIZE[0]
        )
        bottom = 1.0 - (term.radial_order + 1) * cell_height + 0.3 * cell_height
        width = disc * ZERNIKE_TRIANGLE_FIGURE_SIZE[1] / ZERNIKE_TRIANGLE_FIGURE_SIZE[0]
        axes = figure.add_axes((left, bottom, width, disc))
        axes.set_axis_off()
        shape = np.ma.masked_where(outside, zernike_values(term, x, y))
        value = values[term.noll_index - 1]
        faded = abs(value) < threshold
        alpha = 0.35 if faded else 1.0
        axes.imshow(
            shape,
            origin="lower",
            extent=(-1, 1, -1, 1),
            cmap="RdBu_r",
            vmin=-np.abs(shape).max() or -1.0,
            vmax=np.abs(shape).max() or 1.0,
            alpha=alpha,
            interpolation="bilinear",
        )
        rim = Circle((0, 0), 1.0, fill=False, edgecolor=palette.FAINT, linewidth=0.8, alpha=alpha)
        axes.add_patch(rim)
        amount = f"{value:+.3g} λ" if abs(value) >= ZERNIKE_ZERO_WAVES else "0 λ"
        words = f"Z{term.noll_index} {term.name}\n{amount}"
        figure.text(
            (column + 0.5) * cell_width,
            bottom - 0.03 * cell_height,
            words,
            ha="center",
            va="top",
            fontsize=7.5,
            color=palette.TEXT_MUTED if faded else palette.TEXT,
        )
    return figure
