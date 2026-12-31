"""The interactive curves of the HTML report: for each, a ``charts.Chart`` made from the same core
result, ranges and colours as the matplotlib figure of ``raycrafter.report.figures`` it replaces
on the page (read the two side by side). Each returns None where the figure would only say
why there is nothing to plot; the caller then draws the figure, which says it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
from matplotlib.figure import Figure

from raycrafter import palette
from raycrafter.core import analysis
from raycrafter.core.beam_profile import airy_name
from raycrafter.core.dispersion import DispersionSpectrum
from raycrafter.core.distortion import DistortionResult
from raycrafter.core.evaluation_plane import evaluated_state
from raycrafter.core.fields import chief_ray_angle_deg
from raycrafter.core.focus_curves import (
    FieldCurvatureResult,
    ThroughFocusResult,
    compute_field_curvature,
)
from raycrafter.core.media import image_index
from raycrafter.core.mtf import MtfResult, compute_mtf
from raycrafter.core.plot_geometry import (
    MAPPING_NAMES,
    distortion_limit_percent,
    field_curvature_axis,
    largest_magnitude,
    ray_fan_limit_um,
    vignetting_curves,
)
from raycrafter.core.state import OpticalState
from raycrafter.core.transmission import TransmissionSpectrum
from raycrafter.core.vignetting import VignettingResult
from raycrafter.core.wavefront import DIFFRACTION_LIMIT_STREHL
from raycrafter.core.wavefront_results import WavefrontVsFieldResult
from raycrafter.report import figures
from raycrafter.report.charts import (
    DASH_DOT,
    DASHED,
    DOTTED,
    MARKERS,
    Chart,
    Reference,
    Series,
    chart_html,
)
from raycrafter.report.scan_fields import sweep_zero_name

# The RMS wavefront error (waves) of a Strehl ratio of 0.8, for small errors (Marechal).
DIFFRACTION_LIMIT_RMS_WAVES = float(np.sqrt(-np.log(DIFFRACTION_LIMIT_STREHL)) / (2.0 * np.pi))


# Charts of the design report are no higher than this, however wide their card, so that those
# side by side match and none runs away with the page (``report.css`` does the same for figures).
CHART_MAX_HEIGHT_PX = 310
STACKED_CHART_MAX_HEIGHT_PX = 170  # of two charts one above the other in a card


def plot_html(chart: Chart | None, draw: Callable[[], Figure]) -> str:
    """The chart for the page; where there is none (the analysis has nothing to plot), the
    figure ``draw`` makes, which says why."""
    if chart is None:
        return figures.figure_to_inline_svg(draw())
    return chart_html(replace(chart, max_height_px=CHART_MAX_HEIGHT_PX))


SQUARE_ASPECT = 4.4 / 4.6  # the proportions of the figures these replace
WIDE_ASPECT = 3.9 / 6.6


def through_focus_chart(result: ThroughFocusResult) -> Chart | None:
    """RMS radius against image plane offset, the best focus and the Airy radius."""
    if result.unavailable_reason:
        return None
    rms_um = result.rms_current * 1000.0
    curve_maximum_um = largest_magnitude(rms_um) or 1.0  # no light: any range will do
    y_maximum_um = curve_maximum_um
    references = [
        Reference(0.0, True, palette.IMAGE, width=2.0, label="image plane"),
        Reference(result.best_offset, True, palette.TANGENTIAL, DOTTED, label="best focus"),
    ]
    if result.airy_radius is not None:
        airy_um = result.airy_radius * 1000.0
        label = airy_name(result.airy_note)
        references.append(Reference(airy_um, False, palette.AIRY, DASHED, 1.3, label))
        # The Airy line is left out of the range when it is far above the curve.
        y_maximum_um = max(curve_maximum_um, min(airy_um, 3.0 * curve_maximum_um))
    return Chart(
        "image plane offset (mm)",
        "RMS radius (µm)",
        (float(result.offsets[0]), float(result.offsets[-1])),
        (0.0, y_maximum_um * 1.08),
        [Series("RMS radius", result.offsets, rms_um, palette.TANGENTIAL)],
        references,
        aspect=SQUARE_ASPECT,
        name="through_focus",
    )


def mtf_chart(mtf: MtfResult) -> Chart | None:
    """Tangential and sagittal MTF and the diffraction limit of the light that gets through; a
    geometric MTF (#551) says so in its curves' names."""
    if mtf.unavailable_reason:
        return None
    if mtf.limits_agree:
        limits = [(mtf.limit_tangential, palette.AIRY, "diffraction limit")]
    else:
        limits = [
            (mtf.limit_tangential, palette.TANGENTIAL, "tangential limit"),
            (mtf.limit_sagittal, palette.SAGITTAL, "sagittal limit"),
        ]
    series = [
        Series(name, mtf.frequency, values, colour, DASHED, 1.3) for values, colour, name in limits
    ]
    kind = " (geometric)" if mtf.geometric else ""
    series += [
        Series(f"tangential{kind}", mtf.frequency, mtf.tangential, palette.TANGENTIAL),
        Series(f"sagittal{kind}", mtf.frequency, mtf.sagittal, palette.SAGITTAL),
    ]
    # A parallel output beam has no cutoff (#57): its frequency axis is 0 long.
    last = float(mtf.frequency[-1])
    return Chart(
        "spatial frequency (cycles/mm)",
        "modulation",
        (0.0, last if last > 0.0 else 1.0),
        (0.0, 1.02),
        series,
        aspect=SQUARE_ASPECT,
        name="mtf",
    )


def ray_fan_chart(fan) -> Chart:
    """Transverse ray aberration against pupil coordinate (``RayFanResult``)."""
    limit_um = ray_fan_limit_um(largest_magnitude(fan.tangential_error, fan.sagittal_error))
    sagittal_pupil = fan.pupil if fan.sagittal_pupil is None else fan.sagittal_pupil
    return Chart(
        "pupil coordinate",
        "image plane error (µm)",
        (-1.02, 1.02),
        (-limit_um, limit_um),
        [
            Series("tangential", fan.pupil, fan.tangential_error * 1000.0, palette.TANGENTIAL),
            Series(
                "sagittal", sagittal_pupil, fan.sagittal_error * 1000.0, palette.SAGITTAL, DASHED
            ),
        ],
        [Reference(0.0, False, palette.FAINT)],
        aspect=WIDE_ASPECT,
        name="ray_fan",
    )


def field_curvature_chart(
    curvature: FieldCurvatureResult, current_angle: float, zero_name: str = "axial focus"
) -> Chart | None:
    """Focus shift against field angle; a dashed line marks the current beam angle.

    The shifts are always from the focus on the axis (``axial_shift_mm``), so that the plot shows
    the curvature alone: how far the image plane is from focus is ``field_curvature_zero_text``. ``zero_name``: what
    that focus is called (``scan_fields.sweep_zero_name``)."""
    if curvature.unavailable_reason:
        return None
    tangential = curvature.tangential_shift - curvature.axial_shift_mm
    sagittal = curvature.sagittal_shift - curvature.axial_shift_mm
    scale, unit, half_range = field_curvature_axis(largest_magnitude(tangential, sagittal))
    return Chart(
        f"focus shift from {zero_name} ({unit})",
        curvature.angle_label,
        (-half_range, half_range),
        (0.0, curvature.max_angle_deg * 1.02),
        [
            Series(
                "tangential",
                tangential * scale,
                curvature.angles,
                palette.TANGENTIAL,
                marker=MARKERS[0],
            ),
            Series(
                "sagittal",
                sagittal * scale,
                curvature.angles,
                palette.SAGITTAL,
                DASHED,
                marker=MARKERS[1],
            ),
        ],
        [
            Reference(0.0, True, palette.AIRY, width=1.5, label=f"0 = {zero_name}"),
            Reference(abs(current_angle), False, palette.FAINT, DASHED),
        ],
        independent="y",
        aspect=WIDE_ASPECT,
        name="field_curvature",
    )


def field_curvature_zero_text(
    state: OpticalState, curvature: FieldCurvatureResult, plane: str = "image plane"
) -> str:
    """That the plot is zeroed, and where its zero is, e.g. "Zeroed on the axial focus, which is
    258 µm in front of the image plane" (``plane``: what the focus was worked out at).
    The curves are in air, as Zemax's; the distance said here is the real one, in the medium the
    image is in."""
    zeroed = f"Zeroed on the {sweep_zero_name(state, state.selected_field_index)}"
    if not (
        np.isfinite(curvature.tangential_shift).any() or np.isfinite(curvature.sagittal_shift).any()
    ):
        return zeroed
    index = image_index(state, state.selected_field.wavelength_nm)
    shift_mm = curvature.axial_shift_mm * index
    size = f"{abs(shift_mm):.3g} mm" if abs(shift_mm) >= 0.9995 else f"{abs(shift_mm) * 1e3:.3g} µm"
    side = "in front of" if shift_mm < 0.0 else "behind"
    where = "on" if abs(shift_mm) < 5e-5 else f"{size} {side}"
    in_air = " (the plot is in air)" if index > 1.001 else ""
    return f"{zeroed}, which is {where} the {plane}{in_air}"


def distortion_chart(result: DistortionResult, current_value: float) -> Chart | None:
    """Distortion against object height, or against field angle by both rules."""
    if not result.has_grid:
        return None
    if result.is_angle_field:
        curves = [
            (result.f_tan_percent, MAPPING_NAMES["f-tan"], palette.TANGENTIAL, None),
            (result.f_theta_percent, MAPPING_NAMES["f-theta"], palette.SAGITTAL, DASHED),
        ]
    else:
        curves = [(result.height_distortion_percent, "distortion", palette.TANGENTIAL, None)]
    limit = distortion_limit_percent(result)
    return Chart(
        "distortion (%)",
        result.curve_label,
        (-limit, limit),
        (0.0, float(result.curve_values[-1]) * 1.02),
        [
            Series(label, percent, result.curve_values, colour, style or "solid", marker=MARKERS[0])
            for percent, label, colour, style in curves
        ],
        [
            Reference(0.0, True, palette.FAINT),
            Reference(current_value, False, palette.FAINT, DASHED),
        ],
        independent="y",
        aspect=WIDE_ASPECT,
        name="distortion",
    )


def rms_vs_field_chart(result) -> Chart | None:
    """RMS spot radius against field angle, a curve for each wavelength with its Airy radius
    dashed in the same colour; an open marker means part of the light is cut off there."""
    if result.unavailable_reason:
        return None
    colours = palette.curve_colours(result.wavelengths_nm)
    rms_um = result.rms_radius * 1000.0
    airy_um = result.airy_radius * 1000.0
    series, references = [], []
    for row, (wavelength, colour) in enumerate(zip(result.wavelengths_nm, colours)):
        label = f"{wavelength:g} nm"
        if np.isfinite(airy_um[row]):
            kind = "Equivalent Airy" if result.airy_note else "Airy"
            label += f" ({kind} {airy_um[row]:.2f} µm)"
            references.append(Reference(airy_um[row], False, colour, DASHED, 1.1))
        series.append(
            Series(
                label,
                result.angles_deg,
                rms_um[row],
                colour,
                width=1.6,
                marker=MARKERS[row % len(MARKERS)],
                hollow=result.vignetted[row],
            )
        )
    return Chart(
        result.angle_label,
        "RMS spot radius (µm)",
        (0.0, float(result.angles_deg[-1]) * 1.02),
        (0.0, (largest_magnitude(rms_um, airy_um) or 1.0) * 1.1),
        series,
        references,
        aspect=WIDE_ASPECT,
        name="rms_vs_field",
    )


def vignetting_chart(result: VignettingResult) -> Chart | None:
    """The share of the light transmitted and the relative illumination against field angle,
    with what is lost at each rim or aperture."""
    if result.unavailable_reason:
        return None
    curves = vignetting_curves(result)
    # Relative illumination can pass 100%, where the image is brighter off the axis.
    top = largest_magnitude(*[values for _name, values, _colour, _dashed in curves], floor=100.0)
    return Chart(
        result.angle_label,
        "percent",
        (0.0, float(result.angles_deg[-1])),
        (-2.0, 1.04 * top),
        [
            Series(
                name,
                result.angles_deg,
                values,
                colour,
                DASHED if dashed else "solid",
                1.1 if name.startswith("lost") else 2.0,
            )
            for name, values, colour, dashed in curves
        ],
        aspect=0.5,  # with the note below it, as high as the distortion beside it
        name="vignetting",
    )


def wavefront_vs_field_charts(result: WavefrontVsFieldResult) -> list[Chart] | None:
    """The Strehl ratio and the RMS wavefront error against field angle, one above the other,
    a curve for each wavelength with the diffraction limit dashed; open markers where light is
    cut off."""
    if result.unavailable_reason:
        return None
    colours = palette.curve_colours(result.wavelengths_nm)
    finite = result.rms_waves[np.isfinite(result.rms_waves)]
    rms_top = 1.15 * max(float(finite.max(initial=0.0)), DIFFRACTION_LIMIT_RMS_WAVES)
    charts = []
    for label, values, limit, y_range, name in (
        ("Strehl ratio", result.strehl, DIFFRACTION_LIMIT_STREHL, (0.0, 1.04), "strehl"),
        (
            "RMS wavefront (waves)",
            result.rms_waves,
            DIFFRACTION_LIMIT_RMS_WAVES,
            (0.0, rms_top),
            "rms_wavefront",
        ),
    ):
        series = [
            Series(
                f"{wavelength:g} nm",
                result.angles_deg,
                values[row],
                colour,
                width=1.6,
                marker=MARKERS[row % len(MARKERS)],
                hollow=result.vignetted[row],
            )
            for row, (wavelength, colour) in enumerate(zip(result.wavelengths_nm, colours))
        ]
        charts.append(
            Chart(
                result.angle_label,
                label,
                (0.0, float(result.angles_deg[-1]) * 1.02),
                y_range,
                series,
                [Reference(limit, False, palette.AIRY, DASHED, 1.1, "diffraction limit")],
                aspect=0.42,
                name=name,
            )
        )
    return charts


def encircled_energy_chart(result, view_um: float) -> Chart | None:
    """The share of the light within a radius of the image's centre, by diffraction, by the rays
    alone and for a perfect lens; the Airy radius dotted. ``view_um`` is how far to show
    (``aberration_figures.encircled_energy_view_um``)."""
    if result.unavailable_reason:
        return None
    radius = result.radius_um
    series = []
    if result.diffraction.size:
        series.append(Series("diffraction", radius, result.diffraction, palette.TANGENTIAL))
    series.append(
        Series("geometric (rays)", radius, result.geometric, palette.SAGITTAL, DASHED, 1.6)
    )
    if result.limit.size:  # none for a cylinder's unfocused section (#400)
        series.append(
            Series("diffraction limit", radius, result.limit, palette.AIRY, DASH_DOT, 1.2)
        )
    references = []
    if np.isfinite(result.airy_radius_um) and result.airy_radius_um <= radius[-1]:
        references.append(
            Reference(
                result.airy_radius_um,
                True,
                palette.AIRY,
                DOTTED,
                1.0,
                airy_name(result.airy_note),
            )
        )
    return Chart(
        "radius (µm)",
        "share of the light",
        (0.0, view_um),
        (0.0, 1.02),
        series,
        references,
        aspect=WIDE_ASPECT,
        name="encircled_energy",
    )


def transmission_chart(spectrum: TransmissionSpectrum, wavelength_nm: float) -> Chart | None:
    """The share of the light that gets through the lenses against wavelength: in all, and what
    the surfaces and the glass would each pass alone."""
    if spectrum.unavailable_reason:
        return None
    wavelengths = spectrum.wavelengths_nm
    series = [
        Series("through the lenses", wavelengths, 100.0 * spectrum.total, palette.TANGENTIAL),
        Series(
            "surfaces alone", wavelengths, 100.0 * spectrum.surfaces, palette.SAGITTAL, DASHED, 1.2
        ),
        Series("glass alone", wavelengths, 100.0 * spectrum.glass, palette.AIRY, DOTTED, 1.6),
    ]
    if spectrum.has_black_box:
        series.append(
            Series(
                "black box alone", wavelengths, 100.0 * spectrum.black_box, palette.FAINT, DOTTED
            )
        )
    if spectrum.polarisation is not None:  # what wave plates, polarisers and cubes leave (#592)
        shares = 100.0 * spectrum.polarisation
        series.append(Series("polarisation alone", wavelengths, shares, palette.FAINT, DASHED))
    return Chart(
        "wavelength (nm)",
        "transmission (%)",
        (float(wavelengths[0]), float(wavelengths[-1])),
        (0.0, 103.0),
        series,
        [Reference(wavelength_nm, True, palette.FAINT, width=4.0, label=f"{wavelength_nm:g} nm")],
        aspect=WIDE_ASPECT,
        name="transmission",
    )


def dispersion_chart(spectrum: DispersionSpectrum, wavelength_nm: float) -> Chart | None:
    """The GDD of all the glass against wavelength."""
    if spectrum.unavailable_reason:
        return None
    wavelengths = spectrum.wavelengths_nm
    largest = float(np.max(np.abs(spectrum.gdd_fs2), initial=0.0)) or 1.0
    return Chart(
        "wavelength (nm)",
        "GDD (fs²)",
        (float(wavelengths[0]), float(wavelengths[-1])),
        (min(0.0, float(spectrum.gdd_fs2.min())) - 0.05 * largest, 1.1 * largest),
        [Series("GDD", wavelengths, spectrum.gdd_fs2, palette.TANGENTIAL)],
        [
            Reference(0.0, False, palette.FAINT),
            Reference(wavelength_nm, True, palette.FAINT, width=4.0, label=f"{wavelength_nm:g} nm"),
        ],
        aspect=WIDE_ASPECT,
        name="dispersion",
    )


def wavefront_vs_field_html(result: WavefrontVsFieldResult, draw: Callable[[], Figure]) -> str:
    """The Strehl ratio and RMS wavefront charts, one above the other; else the figure."""
    charts = wavefront_vs_field_charts(result)
    if charts is None:
        return figures.figure_to_inline_svg(draw())
    return "".join(
        chart_html(replace(chart, max_height_px=STACKED_CHART_MAX_HEIGHT_PX)) for chart in charts
    )


def evaluation_plane_chart(state: OpticalState, kind: str) -> Chart | None:
    """The chart of one plot of the "At the evaluation plane" section (MTF, ray fan, field
    curvature), worked out at the evaluation plane; None for the other kinds, which stay
    figures."""
    if kind not in ("mtf", "ray_fan", "field_curvature"):
        return None
    evaluated = evaluated_state(state)
    if kind == "mtf":
        return mtf_chart(compute_mtf(evaluated))
    if kind == "ray_fan":
        return ray_fan_chart(analysis.compute_ray_fan(evaluated))
    return field_curvature_chart(
        compute_field_curvature(evaluated),
        chief_ray_angle_deg(evaluated, evaluated.selected_field),
        sweep_zero_name(evaluated, evaluated.selected_field_index),
    )
