"""matplotlib figures for the HTML report and for agents.

Each ``draw_*`` function takes analysis results from ``raycrafter.core`` and returns a
matplotlib ``Figure`` with the same picture as the matching GUI panel, in the same colours
(``raycrafter.palette``). ``draw_named_plot`` runs the analysis and draws it in one go, for a
plot chosen by name. ``figure_to_inline_svg`` and ``figure_to_png_bytes`` turn a figure
into something that can be embedded in the report or sent to an agent.
"""

from __future__ import annotations

import html
import io
import re
from dataclasses import dataclass

import numpy as np
from matplotlib import rcParams
from matplotlib.figure import Figure

from raycrafter import palette
from raycrafter.core import analysis
from raycrafter.core.analysis import DetectorLight, FastTrace, RayFanResult
from raycrafter.core.beam_profile import airy_name, airy_note
from raycrafter.core.dispersion import compute_dispersion_spectrum
from raycrafter.core.distortion import DistortionResult, compute_distortion
from raycrafter.core.evaluation_plane import evaluated_state, evaluation_plane_text
from raycrafter.core.field_colours import field_colours, wavelength_colours
from raycrafter.core.field_names import scan_line
from raycrafter.core.field_sweep import (
    BackApertureResult,
    FootprintResult,
    RmsVsFieldResult,
    compute_back_aperture,
    compute_footprint,
    compute_rms_vs_field,
)
from raycrafter.core.fields import chief_ray_angle_deg
from raycrafter.core.focal_rays import (
    FocalRaysResult,
    compute_focal_rays,
    extended_rays,
    focus_groups,
)
from raycrafter.core.focus_curves import (
    FieldCurvatureResult,
    ThroughFocusResult,
    compute_field_curvature,
    compute_through_focus,
)
from raycrafter.core.fold_path import ORIENTED_PLOTS, image_orientation_text
from raycrafter.core.footprint_diagram import compute_footprint_diagram
from raycrafter.core.light_guide_image import CoreImage, compute_core_image
from raycrafter.core.mtf import MtfResult, compute_mtf
from raycrafter.core.overlays import compute_annotations
from raycrafter.core.plot_geometry import (
    MAPPING_NAMES,
    back_aperture_view_half_width_mm,
    detector_outline,
    detector_view_half_width_mm,
    distortion_current_value,
    distortion_limit_percent,
    distortion_title,
    field_curvature_axis,
    focus_entry_labels,
    footprint_view_half_width_mm,
    grid_polylines,
    largest_magnitude,
    opening_outline,
    power_angles_deg,
    power_axis_label,
    power_curves,
    ray_fan_limit_um,
    ray_line_segments,
    spot_view_half_width_um,
    vignetting_curves,
)
from raycrafter.core.scan_map import GRID_SIZES, compute_scan_map
from raycrafter.core.scan_view import scan_views
from raycrafter.core.spots import airy_ring
from raycrafter.core.state import OpticalState
from raycrafter.core.transmission import compute_transmission_spectrum
from raycrafter.core.two_photon import compute_two_photon_scan, compute_two_photon_spot
from raycrafter.core.vignetting import VignettingResult, compute_vignetting
from raycrafter.core.wavefront_results import compute_psf, compute_wavefront_vs_field
from raycrafter.report import linking

# Keep text as text in the SVG, so the page's own font is used and stays crisp.
rcParams["svg.fonttype"] = "none"

SQUARE_FIGURE_SIZE = (4.6, 4.4)  # inches; the three plots in the middle row of the page
WIDE_FIGURE_SIZE = (6.6, 3.9)  # the two plots in the bottom row
SQUARE_MARGINS = dict(left=0.17, right=0.97, top=0.97, bottom=0.14)
WIDE_MARGINS = dict(left=0.11, right=0.98, top=0.97, bottom=0.16)
WIDE_TITLED_MARGINS = {**WIDE_MARGINS, "top": 0.92}  # room for a title
GRID_MARGINS = dict(left=0.17, right=0.97, top=0.92, bottom=0.14)  # room for a title
LEGEND_ABOVE_MARGINS = dict(left=0.11, right=0.98, top=0.84, bottom=0.16)

_figure_counter = 0  # gives each SVG its own id prefix, so inline SVGs on one page cannot clash


def style_axes(axes) -> None:
    """Apply the report's shared look: light grid, no top and right edges, soft grey text."""
    axes.set_facecolor("none")
    axes.grid(True, color=palette.SIDE_GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(palette.FAINT)
    axes.tick_params(colors=palette.TEXT_SECONDARY, labelsize=9, length=3)  # 4.5:1 or more
    for label in (axes.xaxis.label, axes.yaxis.label):
        label.set_color(palette.TEXT_SECONDARY)
        label.set_size(10)


VIGNETTING_FIGURE_SIZE = (10.0, 3.2)  # inches: wide, with its legend beside it
VIGNETTING_MARGINS = dict(left=0.07, right=0.72, top=0.93, bottom=0.15)


def new_axes(figure_size: tuple, margins: dict, x_label: str, y_label: str):
    """A styled figure with one set of labelled axes; returns (figure, axes)."""
    figure = Figure(figsize=figure_size)
    axes = figure.add_subplot(111)
    figure.subplots_adjust(**margins)
    style_axes(axes)
    axes.set_xlabel(x_label)
    axes.set_ylabel(y_label)
    return figure, axes


CROP_PADDING_IN = 0.03  # left round a cropped figure


def figure_to_inline_svg(figure: Figure, crop: bool = True) -> str:
    """Render a matplotlib figure to an SVG string that scales to the width of its container.

    ``crop`` leaves out the empty margins round what is drawn, so that the plot fills its card.
    Plots side by side that must share a scale are not cropped (each would be by its own labels)."""
    global _figure_counter
    _figure_counter += 1
    rcParams["svg.hashsalt"] = f"figure-{_figure_counter}"  # unique clip-path ids per figure

    buffer = io.StringIO()
    cropped = {"bbox_inches": "tight", "pad_inches": CROP_PADDING_IN} if crop else {}
    figure.savefig(buffer, format="svg", transparent=True, **cropped)
    svg_text = buffer.getvalue()

    # Drop the XML header and doctype, and the fixed width and height so CSS controls the size.
    svg_text = svg_text[svg_text.index("<svg") :]
    # matplotlib's licence metadata (dates and namespaces) is about 1 KB a figure and unseen.
    svg_text = re.sub(r"\s*<metadata>.*?</metadata>", "", svg_text, flags=re.S)
    svg_text = linking.link_attributes(svg_text)
    root_tag_end = svg_text.index(">")
    root_tag = re.sub(r'\s(width|height)="[^"]*"', "", svg_text[:root_tag_end])
    return root_tag + svg_text[root_tag_end:]


def notes_html(notes: list[str]) -> str:
    """A short list of notes to go under a plot in a report; nothing if there are none."""
    if not notes:
        return ""
    items = "".join(f"<li>{html.escape(note)}</li>" for note in notes)
    return f'<ul class="notes">{items}</ul>'


def figure_to_png_bytes(figure: Figure, dots_per_inch: int = 100) -> bytes:
    """Render a matplotlib figure to PNG bytes, on a white background (for agents to look at)."""
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=dots_per_inch, facecolor="white")
    return buffer.getvalue()


def note_airy(axes, note: str, what: str = "Airy circle", colour: str = palette.AIRY) -> None:
    """Say in a plot's bottom left corner that its Airy circle or line (``what``) is the
    equivalent one, if ``note`` (``beam_profile.airy_note``) is not ""."""
    if note:
        axes.text(
            0.02, 0.02, f"Equivalent {what}", transform=axes.transAxes, color=colour, fontsize=8
        )


def draw_spot_diagram(state: OpticalState, fast_trace: FastTrace) -> Figure:
    """Every field's spot (micrometres about its centroid), with the selected field's Airy circle."""
    figure, axes = new_axes(SQUARE_FIGURE_SIZE, SQUARE_MARGINS, "x (µm)", "y (µm)")
    axes.set_aspect("equal", adjustable="box")
    axes.axhline(0, color="#dee2e6", linewidth=1)
    axes.axvline(0, color="#dee2e6", linewidth=1)

    # The selected field's spot is drawn last, so it lies on top.
    selected_index = fast_trace.selected_field_index
    drawing_order = [index for index in range(len(fast_trace.spots)) if index != selected_index]
    colours = field_colours(state)
    for index in drawing_order + [selected_index]:
        field_spot = fast_trace.spots[index]
        colour = colours[index]
        axes.scatter(
            field_spot.x * 1000.0,
            field_spot.y * 1000.0,
            s=9,
            color=colour,
            linewidths=0,
            gid=f"field-{index}",
        )

    airy = airy_ring(state, fast_trace.spot)  # an ellipse with a cylinder (#477)
    if airy is not None:
        angles = np.linspace(0.0, 2.0 * np.pi, 160)
        axes.plot(
            airy.x_mm * 1000.0 * np.cos(angles),
            airy.y_mm * 1000.0 * np.sin(angles),
            color=palette.AIRY,
            linewidth=1.3,
            linestyle="--",
        )
        note_airy(axes, airy_note(state))
    half_width = spot_view_half_width_um(fast_trace.spots, fast_trace.spot)
    axes.set_xlim(-half_width, half_width)
    axes.set_ylim(-half_width, half_width)
    return figure


def draw_core_image(state: OpticalState, image: CoreImage) -> Figure:
    """A light guide's spot diagram: the image of its whole core (#330), every ray in its place
    about the image's centroid, in its wavelength's colour. No Airy circle: the core is not a
    point."""
    figure, axes = new_axes(SQUARE_FIGURE_SIZE, SQUARE_MARGINS, "x (µm)", "y (µm)")
    axes.set_aspect("equal", adjustable="box")
    axes.axhline(0, color="#dee2e6", linewidth=1)
    axes.axvline(0, color="#dee2e6", linewidth=1)
    for wavelength_nm, colour in wavelength_colours(state).items():
        mine = image.wavelength_nm == wavelength_nm
        axes.scatter(image.x_um[mine], image.y_um[mine], s=9, color=colour, linewidths=0)
    if not image.has_light:
        _say_why(axes, "No light reaches the image plane")
        return figure
    half_width = max(float(np.max(np.hypot(image.x_um, image.y_um))) * 1.1, 1.0)
    axes.set_xlim(-half_width, half_width)
    axes.set_ylim(-half_width, half_width)
    return figure


def not_applicable_figure(reason: str) -> Figure:
    """An empty plot that only says why its analysis does not apply."""
    figure, axes = new_axes(SQUARE_FIGURE_SIZE, SQUARE_MARGINS, "", "")
    axes.set_xticks([])
    axes.set_yticks([])
    _say_why(axes, reason)
    return figure


def draw_detector(state: OpticalState, light: list[DetectorLight]) -> Figure:
    """The detector's outline and every field's light on and around it, at true positions."""
    assert state.detector is not None  # there is light on it only if there is one
    figure, axes = new_axes(SQUARE_FIGURE_SIZE, SQUARE_MARGINS, "x (mm)", "y (mm)")
    axes.set_aspect("equal", adjustable="box")

    # The selected field's light is drawn last, so it lies on top.
    selected_index = state.selected_field_index
    drawing_order = [index for index in range(len(light)) if index != selected_index]
    colours = field_colours(state)
    for index in drawing_order + [selected_index]:
        axes.scatter(
            light[index].x,
            light[index].y,
            s=2,
            color=colours[index],
            linewidths=0,
            gid=f"field-{index}",
        )
    axes.plot(*detector_outline(state.detector), color=palette.DETECTOR, linewidth=1.8)

    half_width = detector_view_half_width_mm(state.detector, light)
    axes.set_xlim(-half_width, half_width)
    axes.set_ylim(-half_width, half_width)
    return figure


def _say_why(axes, reason: str) -> None:
    """Say in an empty plot's title why it is empty (the comparison page reads it there)."""
    axes.figure.subplots_adjust(top=0.9)  # room for the title
    axes.set_title(reason, fontsize=8.5, color=palette.TEXT, wrap=True)


def draw_through_focus(result: ThroughFocusResult) -> Figure:
    """RMS radius against image plane offset, with the best focus and the Airy radius; with
    no focus, the title says why."""
    figure, axes = new_axes(
        SQUARE_FIGURE_SIZE, SQUARE_MARGINS, "image plane offset (mm)", "RMS radius (µm)"
    )
    if result.unavailable_reason:
        _say_why(axes, result.unavailable_reason)
        return figure

    rms_current_um = result.rms_current * 1000.0
    curve_maximum_um = largest_magnitude(rms_current_um) or 1.0  # no light: any range will do
    axes.plot(result.offsets, rms_current_um, color=palette.TANGENTIAL, linewidth=2)

    axes.axvline(0, color=palette.IMAGE, linewidth=2)
    axes.axvline(result.best_offset, color=palette.TANGENTIAL, linewidth=1, linestyle=":")

    # Show the Airy radius line unless it is far above the curve.
    y_maximum_um = curve_maximum_um
    if result.airy_radius is not None:
        airy_um = result.airy_radius * 1000.0
        axes.axhline(airy_um, color=palette.AIRY, linewidth=1.3, linestyle="--")
        note_airy(axes, result.airy_note, "Airy radius")
        y_maximum_um = max(curve_maximum_um, min(airy_um, 3.0 * curve_maximum_um))
    axes.set_xlim(result.offsets[0], result.offsets[-1])
    axes.set_ylim(0, y_maximum_um * 1.08)
    return figure


def draw_mtf(mtf: MtfResult) -> Figure:
    """Tangential and sagittal MTF with the diffraction limit of the light that gets through:
    one dashed curve where the two axes agree, else one for each. A geometric MTF (#551) says
    so in its curves' names."""
    figure, axes = new_axes(
        SQUARE_FIGURE_SIZE, SQUARE_MARGINS, "spatial frequency (cycles/mm)", "modulation"
    )
    if mtf.unavailable_reason:
        _say_why(axes, mtf.unavailable_reason)
        return figure
    if mtf.limits_agree:
        limits = [(mtf.limit_tangential, palette.AIRY, "diffraction limit")]
    else:
        limits = [
            (mtf.limit_tangential, palette.TANGENTIAL, "tangential limit"),
            (mtf.limit_sagittal, palette.SAGITTAL, "sagittal limit"),
        ]
    for values, colour, name in limits:
        axes.plot(mtf.frequency, values, color=colour, linewidth=1.3, linestyle="--", label=name)
    kind = " (geometric)" if mtf.geometric else ""
    axes.plot(
        mtf.frequency,
        mtf.tangential,
        color=palette.TANGENTIAL,
        linewidth=2,
        label=f"tangential{kind}",
    )
    axes.plot(
        mtf.frequency, mtf.sagittal, color=palette.SAGITTAL, linewidth=2, label=f"sagittal{kind}"
    )
    if mtf.frequency[-1] > 0.0:  # 0 for a parallel output beam, which has no cutoff (#57)
        axes.set_xlim(0, mtf.frequency[-1])
    axes.set_ylim(0, 1.02)
    axes.legend(frameon=False, fontsize=9, labelcolor=palette.TEXT)
    return figure


def draw_ray_fan(fan: RayFanResult) -> Figure:
    """Transverse ray aberration against pupil coordinate."""
    figure, axes = new_axes(
        WIDE_FIGURE_SIZE, WIDE_MARGINS, "pupil coordinate", "image plane error (µm)"
    )
    if fan.unavailable_reason:
        _say_why(axes, fan.unavailable_reason)
        return figure
    axes.axhline(0, color=palette.FAINT, linewidth=1)
    axes.plot(
        fan.pupil,
        fan.tangential_error * 1000.0,
        color=palette.TANGENTIAL,
        linewidth=2,
        label="tangential",
    )
    axes.plot(
        fan.pupil if fan.sagittal_pupil is None else fan.sagittal_pupil,
        fan.sagittal_error * 1000.0,
        color=palette.SAGITTAL,
        linewidth=2,
        linestyle="--",
        label="sagittal",
    )

    largest_error_mm = largest_magnitude(fan.tangential_error, fan.sagittal_error)
    limit_um = ray_fan_limit_um(largest_error_mm)
    axes.set_xlim(-1.02, 1.02)
    axes.set_ylim(-limit_um, limit_um)
    axes.legend(frameon=False, fontsize=9, labelcolor=palette.TEXT)
    if fan.note:  # a fan moved off a spider vane (#394)
        axes.text(0.02, 0.02, fan.note, transform=axes.transAxes, color=palette.TEXT, fontsize=8)
    return figure


def draw_field_curvature(
    curvature: FieldCurvatureResult,
    current_angle: float,
    largest_shift_mm: float | None = None,
    zero_on_axis: bool = False,
) -> Figure:
    """Focus shift against field angle (as Zemax's plot); a dashed line marks the current beam angle. With
    nothing to show, the title says why. ``largest_shift_mm`` sets the unit and range in place of
    this result's own largest shift, so that plots of several designs share them (comparison).
    ``zero_on_axis`` measures the shifts from the on-axis focus (``axial_shift_mm``) instead of
    the image plane, as the window's "Zero on axial focus"."""
    zero_mm = curvature.axial_shift_mm if zero_on_axis else 0.0
    tangential = curvature.tangential_shift - zero_mm
    sagittal = curvature.sagittal_shift - zero_mm
    if largest_shift_mm is None:
        largest_shift_mm = largest_magnitude(tangential, sagittal)
    origin = "axial focus" if zero_on_axis else "image plane"
    scale, unit, half_range = field_curvature_axis(largest_shift_mm)
    figure, axes = new_axes(
        WIDE_FIGURE_SIZE,
        WIDE_MARGINS,
        f"focus shift from {origin} ({unit})",
        curvature.angle_label,
    )
    if curvature.unavailable_reason:
        _say_why(axes, curvature.unavailable_reason)
        return figure
    if curvature.note:  # a section with no focus (#401)
        _say_why(axes, curvature.note)
    axes.axvline(-zero_mm * scale, color=palette.IMAGE, linewidth=2)  # may be off the plot
    axes.axhline(abs(current_angle), color=palette.FAINT, linewidth=1, linestyle="--")
    axes.plot(
        tangential * scale,
        curvature.angles,
        color=palette.TANGENTIAL,
        linewidth=2,
        marker="o",
        markersize=4,
        label="tangential",
    )
    axes.plot(
        sagittal * scale,
        curvature.angles,
        color=palette.SAGITTAL,
        linewidth=2,
        linestyle="--",
        marker="s",
        markersize=4,
        label="sagittal",
    )

    axes.set_xlim(-half_range, half_range)
    axes.set_ylim(0, curvature.max_angle_deg * 1.02)
    axes.legend(frameon=False, fontsize=9, labelcolor=palette.TEXT)
    return figure


def draw_distortion_grid(result: DistortionResult) -> Figure:
    """The ideal grid (grey, dashed) and where its points really land, seen face-on.

    The largest distortion is written above the plot, or why there is no grid.
    """
    figure, axes = new_axes(SQUARE_FIGURE_SIZE, GRID_MARGINS, *result.image_axis_labels)
    axes.set_title(distortion_title(result), fontsize=10, color=palette.TEXT)
    ideal_x, ideal_y = grid_polylines(result.ideal_x, result.ideal_y)
    axes.plot(ideal_x, ideal_y, color=palette.AIRY, linewidth=1, linestyle="--", label="ideal")
    image_x, image_y = grid_polylines(result.image_x, result.image_y)
    axes.plot(image_x, image_y, color=palette.TANGENTIAL, linewidth=1.3, label="image")
    axes.plot(
        result.image_x.ravel(),
        result.image_y.ravel(),
        color=palette.TANGENTIAL,
        linestyle="none",
        marker="o",
        markersize=2.5,
    )
    half_width = (largest_magnitude(ideal_x, ideal_y, image_x, image_y) or 1.0) * 1.08
    axes.set_xlim(-half_width, half_width)
    axes.set_ylim(-half_width, half_width)
    axes.set_aspect("equal")
    return figure


def draw_distortion_curve(result: DistortionResult, current_value: float) -> Figure:
    """Distortion against object height, or for beams against field angle by both rules; a
    dashed line marks the current field (``plot_geometry.distortion_current_value``)."""
    figure, axes = new_axes(WIDE_FIGURE_SIZE, WIDE_MARGINS, "distortion (%)", result.curve_label)
    axes.axvline(0, color=palette.FAINT, linewidth=1)
    if result.has_grid:
        axes.axhline(current_value, color=palette.FAINT, linewidth=1, linestyle="--")
        axes.set_ylim(0, result.curve_values[-1] * 1.02)
    else:
        axes.set_title(result.unavailable_reason, fontsize=10, color=palette.TEXT)
    curves: list[tuple]
    if result.is_angle_field:
        curves = [
            (result.f_tan_percent, MAPPING_NAMES["f-tan"], palette.TANGENTIAL, "-"),
            (result.f_theta_percent, MAPPING_NAMES["f-theta"], palette.SAGITTAL, "--"),
        ]
    else:
        curves = [(result.height_distortion_percent, None, palette.TANGENTIAL, "-")]
    for percent, label, colour, style in curves:
        axes.plot(
            percent,
            result.curve_values,
            color=colour,
            linestyle=style,
            linewidth=2,
            marker="o",
            markersize=3,
            label=label,
        )
    if result.is_angle_field:
        axes.legend(frameon=False, fontsize=9, labelcolor=palette.TEXT)
    limit = distortion_limit_percent(result)
    axes.set_xlim(-limit, limit)
    return figure


def draw_footprint(state: OpticalState, result: FootprintResult) -> Figure:
    """The image plane face-on, everything at its true position: the design's fields in their
    colours (each chief ray ringed), the scan of angles in grey, the two-dimensional scan as
    a faint grid, and the detector's outline."""
    figure, axes = new_axes(SQUARE_FIGURE_SIZE, GRID_MARGINS, "x (mm)", "y (mm)")
    axes.set_aspect("equal", adjustable="box")

    if result.unavailable_reason:
        axes.set_title(result.unavailable_reason, fontsize=10, color=palette.TEXT)
    else:
        grid = result.grid_chief_ray_points
        axes.plot(*grid_polylines(grid[..., 0], grid[..., 1]), color=palette.FAINT, linewidth=0.8)
        for spot in result.scan_spots:
            axes.scatter(
                spot.drawn_position_x, spot.drawn_position_y, s=2, color=palette.AIRY, linewidths=0
            )
        chief_x, chief_y = result.scan_chief_ray_points.T
        axes.plot(chief_x, chief_y, color=palette.AIRY, linewidth=1, marker="o", markersize=2.5)
        for end in (0, -1):  # label the two ends of the scan with their angles
            if np.isfinite(chief_y[end]):
                axes.annotate(
                    f"{result.angles_deg[end]:+.4g}°",
                    (chief_x[end], chief_y[end]),
                    xytext=(8, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=9,
                    color=palette.TEXT,
                )

    # The selected field is drawn last, so it lies on top.
    selected_index = state.selected_field_index
    drawing_order = [index for index in range(len(state.fields)) if index != selected_index]
    colours = field_colours(state)
    for index in drawing_order + [selected_index]:
        spot = result.field_spots[index]
        colour = colours[index]
        axes.scatter(
            spot.drawn_position_x, spot.drawn_position_y, s=5, color=colour, linewidths=0, zorder=3
        )
        axes.plot(
            *result.field_chief_ray_points[index],
            color=colour,
            linestyle="none",
            marker="o",
            markersize=9,
            markerfacecolor="none",
            zorder=3,
        )

    if state.detector is not None:
        axes.plot(*detector_outline(state.detector), color=palette.DETECTOR, linewidth=1.8)

    half_width = footprint_view_half_width_mm(result, state.detector)
    axes.set_xlim(-half_width, half_width)
    axes.set_ylim(-half_width, half_width)
    return figure


def draw_rms_vs_field(result: RmsVsFieldResult) -> Figure:
    """RMS spot radius against field angle, a curve for each wavelength, with its Airy radius
    dashed in the same colour. A hollow marker means part of the light is cut off at that
    angle."""
    figure, axes = new_axes(
        WIDE_FIGURE_SIZE, LEGEND_ABOVE_MARGINS, result.angle_label, "RMS spot radius (µm)"
    )
    if result.unavailable_reason:
        axes.set_title(result.unavailable_reason, fontsize=10, color=palette.TEXT)
        return figure

    colours = palette.curve_colours(result.wavelengths_nm)
    rms_um = result.rms_radius * 1000.0
    airy_um = result.airy_radius * 1000.0
    for row, (wavelength, colour) in enumerate(zip(result.wavelengths_nm, colours)):
        marker = "os^Dv"[row % 5]
        style = dict(color=colour, linestyle="none", marker=marker, markersize=4)
        label = f"{wavelength:g} nm"
        if np.isfinite(airy_um[row]):
            kind = "Equivalent Airy" if result.airy_note else "Airy"
            label += f" ({kind} {airy_um[row]:.2f} µm)"
            axes.axhline(airy_um[row], color=colour, linewidth=1.1, linestyle="--")
            # Named on the plot, above its dashed line, as well as in the legend.
            axes.text(
                result.angles_deg[-1] * 1.02,
                airy_um[row],
                airy_name(result.airy_note),
                color=colour,
                fontsize=8,
                ha="right",
                va="bottom",
            )
        axes.plot(
            result.angles_deg,
            rms_um[row],
            color=colour,
            linewidth=1.6,
            marker=marker,
            markersize=4,
            markevery=[int(n) for n in np.flatnonzero(~result.vignetted[row])],
            label=label,
        )
        cut = result.vignetted[row]
        axes.plot(result.angles_deg[cut], rms_um[row][cut], markerfacecolor="white", **style)

    axes.set_xlim(0, result.angles_deg[-1] * 1.02)
    axes.set_ylim(0, (largest_magnitude(rms_um, airy_um) or 1.0) * 1.1)
    axes.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncols=2,
        frameon=False,
        fontsize=8,
        labelcolor=palette.TEXT,
    )
    return figure


def draw_back_aperture(state: OpticalState, result: BackApertureResult) -> Figure:
    """The back aperture face-on: its clear aperture, and each field's footprint in its
    colour (an outline round the rim rays, a cross at the beam's centre)."""
    figure, axes = new_axes(SQUARE_FIGURE_SIZE, GRID_MARGINS, "x (mm)", "y (mm)")
    axes.set_aspect("equal", adjustable="box")
    if not result.field_footprints:
        axes.set_title(result.unavailable_reason, fontsize=10, color=palette.TEXT)
        return figure
    axes.set_title(result.element_name, fontsize=10, color=palette.TEXT)
    if result.radius_mm is not None:
        outline = opening_outline(result.radius_mm, result.rectangle_half_sides_mm)
        axes.plot(*outline, color=palette.APERTURE, linewidth=1.8)

    colours = field_colours(state)
    for footprint, colour in zip(result.field_footprints, colours):
        axes.plot(footprint.rim_x, footprint.rim_y, color=colour, linewidth=1.3)
        axes.plot(*footprint.centre, color=colour, marker="+", markersize=9)

    half_width = back_aperture_view_half_width_mm(result)
    axes.set_xlim(-half_width, half_width)
    axes.set_ylim(-half_width, half_width)
    return figure


def draw_vignetting(result: VignettingResult) -> Figure:
    """The share of the light transmitted and the relative illumination against field angle,
    with what is lost at each rim or aperture."""
    figure, axes = new_axes(
        VIGNETTING_FIGURE_SIZE, VIGNETTING_MARGINS, result.angle_label, "percent"
    )
    if result.unavailable_reason:
        axes.set_title(result.unavailable_reason, fontsize=10, color=palette.TEXT)
        return figure
    curves = vignetting_curves(result)
    for name, values, colour, dashed in curves:
        axes.plot(
            result.angles_deg,
            values,
            color=colour,
            linestyle="--" if dashed else "-",
            linewidth=1.1 if name.startswith("lost") else 2.0,
            label=name,
        )
    axes.set_xlim(0, result.angles_deg[-1])
    # Relative illumination can pass 100%, where the image is brighter off the axis.
    top = largest_magnitude(*[values for _name, values, _colour, _dashed in curves], floor=100.0)
    axes.set_ylim(-2, 1.04 * top)
    axes.legend(
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        fontsize=8.5,
        labelcolor=palette.TEXT,
    )
    return figure


def draw_pupil_walk(result: BackApertureResult) -> Figure:
    """Where the beam's centre is on the back aperture (y and x) against scan angle."""
    figure, axes = new_axes(
        WIDE_FIGURE_SIZE, WIDE_MARGINS, "optical scan angle (deg)", "beam centre (mm)"
    )
    if result.angles_deg.size == 0:
        axes.set_title(result.unavailable_reason, fontsize=10, color=palette.TEXT)
        return figure
    centres = result.scan_centres
    axes.axhline(0, color=palette.FAINT, linewidth=1)
    for column, name, colour, style in (
        (1, "y", palette.TANGENTIAL, "-"),
        (0, "x", palette.SAGITTAL, "--"),
    ):
        axes.plot(
            result.angles_deg,
            centres[:, column],
            color=colour,
            linestyle=style,
            linewidth=2,
            marker="o",
            markersize=3.5,
            label=name,
        )
    # Never zoomed in on rounding noise: a conjugate plane shows a flat line on zero.
    limit = largest_magnitude(centres, floor=0.1) * 1.1
    axes.set_ylim(-limit, limit)
    axes.legend(frameon=False, fontsize=9, labelcolor=palette.TEXT)
    return figure


def draw_pupil_power(result: BackApertureResult) -> Figure:
    """The power off the scanners and in the back aperture against scan angle."""
    curves = power_curves(result)
    label = power_axis_label(result)
    figure, axes = new_axes(WIDE_FIGURE_SIZE, WIDE_MARGINS, "optical scan angle (deg)", label)
    if not curves:
        axes.set_title(result.unavailable_reason, fontsize=10, color=palette.TEXT)
        return figure
    angles = power_angles_deg(result)
    for name, values, colour, dashed in reversed(curves):  # the dashed one on top
        style = "--" if dashed else "-"
        axes.plot(
            angles,
            values,
            color=colour,
            linestyle=style,
            linewidth=2,
            marker="o",
            markersize=3.5,
            label=name,
        )
    low = min(float(np.nanmin(values, initial=100.0)) for _n, values, _c, _d in curves)
    axes.set_ylim(max(0.0, low - 10.0), 102.0)
    if len(curves) > 1:  # the card's subtitle names a single one
        axes.legend(frameon=False, fontsize=9, labelcolor=palette.TEXT, loc="lower center")
    return figure


def draw_focal_rays(
    result: FocalRaysResult,
    label: str,
    z_range_mm: tuple[float, float] | None = None,
    size: tuple[float, float] = WIDE_FIGURE_SIZE,
    margins: dict[str, float] = WIDE_TITLED_MARGINS,
    legend: bool = True,
) -> Figure:
    """The rays near the image plane (green) for every wavelength, each in its colour
    (``FocalRaysResult.colours``: with one wavelength, the field's), with its best focus as a
    dashed line. ``label`` names the field. ``z_range_mm`` (from the image plane), if wider than
    the result's, draws the rays out to fill it (``extended_rays``), so that plots of several
    designs sharing an axis are all filled (comparison). ``size`` (inches) and ``margins`` are by
    default those of the report's card, shaped as the ray fan's. Without ``legend`` the
    wavelengths are named elsewhere."""
    figure, axes = new_axes(size, margins, "distance from image plane (mm)", "height in y (µm)")
    if result.unavailable_reason:
        axes.set_title(result.unavailable_reason, fontsize=10, color=palette.TEXT)
        return figure
    axes.set_title(label, fontsize=10, color=palette.TEXT)
    axes.axvline(0, color=palette.IMAGE, linewidth=2)
    for rays, colour in zip(result.wavelengths, result.colours):
        if np.isfinite(rays.best_focus_mm):
            axes.axvline(rays.best_focus_mm, color=colour, linewidth=1.5, linestyle="--", alpha=0.7)
        drawn_range = result.z_range_mm
        if z_range_mm is not None:
            drawn_range, rays = extended_rays(result, rays, *z_range_mm)
        z, y = ray_line_segments(drawn_range, rays)
        axes.plot(z, y, color=colour, linewidth=0.9, label=f"{rays.wavelength_nm:g} nm")
    axes.set_xlim(*(z_range_mm or result.z_range_mm))
    if legend:
        axes.legend(frameon=False, fontsize=9, labelcolor=palette.TEXT, loc="upper left")
    return figure


def focus_label(state: OpticalState, result: FocalRaysResult) -> str:
    """What the rays through focus show: the label of the traced field's entry."""
    groups = focus_groups(state)
    labels = focus_entry_labels(state, groups)
    return next(label for group, label in zip(groups, labels) if result.field_index in group)


def draw_focal_rays_of_field(state: OpticalState, field_index: int) -> Figure:
    """Compute and draw the rays through focus of one field (``compute_focal_rays``), near
    square as the window's plot is (for the plot by name and the SVG export)."""
    result = compute_focal_rays(state, field_index)
    return draw_focal_rays(
        result, focus_label(state, result), size=SQUARE_FIGURE_SIZE, margins=GRID_MARGINS
    )


def draw_selected_focal_rays(state: OpticalState) -> Figure:
    """Compute and draw the rays through focus of the selected field."""
    return draw_focal_rays_of_field(state, state.selected_field_index)


# The plots that can be asked for by name (by scripts and AI agents), as in the GUI's panels.
PLOT_KINDS = (
    "ray_diagram",
    "spot_diagram",
    "detector",
    "through_focus",
    "mtf",
    "ray_fan",
    "field_curvature",
    "grid_distortion",
    "distortion",
    "footprint",
    "rms_vs_field",
    "vignetting",
    "psf",
    "two_photon",
    "two_photon_scan",
    "wavefront_vs_field",
    "scan_map",
    "colour_spot",
    "colour_mtf",
    "focal_shift",
    "image_simulation",
    "back_aperture",
    "footprint_diagram",
    "pupil_walk",
    "pupil_power",
    "focal_rays",
    "teaching",
    "transmission",
    "dispersion",
    "wavefront_map",
    "opd_fan",
    "encircled_energy",
    "incident_angles",
    "seidel",
    "zernike",
    "zernike_triangle",
    "star_field",
    "star_test",
)


# The plots of ``aberration_figures`` (#229).
ABERRATION_PLOTS = (
    "wavefront_map",
    "opd_fan",
    "encircled_energy",
    "incident_angles",
    "seidel",
    "zernike",
    "zernike_triangle",
)
# The plots worked out at the evaluation plane while it is separate (#245); the others are of
# the whole design and its image plane.
EVALUATION_PLANE_PLOTS = (
    "spot_diagram",
    "through_focus",
    "mtf",
    "ray_fan",
    "field_curvature",
    "grid_distortion",
    "distortion",
    "footprint",
    "rms_vs_field",
    "vignetting",
    "psf",
    "two_photon",
    "two_photon_scan",
    "wavefront_vs_field",
    "scan_map",
    "colour_spot",
    "colour_mtf",
    "focal_shift",
    "focal_rays",
    "wavefront_map",
    "opd_fan",
    "encircled_energy",
    "incident_angles",
    "seidel",  # the sums of the surfaces in front of the plane (#249)
    "zernike",
    "zernike_triangle",
)
# The plots that swing the selected field: with scanners, along one line of the scan (#645).
SWEEP_PLOTS = (
    "field_curvature",
    "distortion",
    "footprint",
    "rms_vs_field",
    "vignetting",
    "two_photon_scan",
    "wavefront_vs_field",
    "pupil_walk",
    "pupil_power",
)
EVALUATION_CAPTION_TOP = 0.9  # of the figure's height: room left above the plot for the caption


AUTOMATIC_SECTION = "auto"  # the ray diagram shows what the design scans in (``scan_figure``)
RAY_DIAGRAM_SECTIONS = (AUTOMATIC_SECTION, "y", "x")


@dataclass(frozen=True)
class PlotChoices:
    """The choices that change how a plot is drawn: the window's, for its SVG export, and the
    ray diagram's section."""

    zero_on_axis: bool = False  # "Zero on axial focus" (``draw_field_curvature``)
    distortion_reference: str = "chief_ray"  # "centroid" with "Spot centroid" ticked
    section: str = AUTOMATIC_SECTION  # of the ray diagram (``_draw_ray_diagram``)


def draw_named_plot(
    state: OpticalState,
    kind: str,
    fill_beams: bool = False,
    choices: PlotChoices = PlotChoices(),
) -> Figure:
    """Run the analysis behind one of PLOT_KINDS on ``state`` and draw it (see ``_draw_plot``).
    ``fill_beams`` is for "footprint_diagram" only (see there), ``choices`` for the ray
    diagram, the field curvature and the two distortion plots (``PlotChoices``).

    A picture of the image (``fold_path.ORIENTED_PLOTS``) says, in a footnote, if the folds
    of the design make the real image a mirror image of it. The plots of
    ``EVALUATION_PLANE_PLOTS`` are worked out at the evaluation plane while it is separate, and
    say so at the top (#245). On a bench that scans, those of ``SWEEP_PLOTS`` say in a footnote
    which line of the scan they follow (``field_names.scan_line``).
    """
    caption = evaluation_plane_text(state) if kind in EVALUATION_PLANE_PLOTS else ""
    drawn_state = evaluated_state(state) if caption else state
    figure = _draw_plot(drawn_state, kind, fill_beams, choices)
    add_evaluation_caption(figure, caption)
    notes = [image_orientation_text(state)] if kind in ORIENTED_PLOTS else []
    if kind in SWEEP_PLOTS:  # which line of a scan it follows (#645)
        notes.append(scan_line(drawn_state, state.selected_field_index))
    add_footnote(figure, ". ".join(filter(None, notes)))
    return figure


def add_evaluation_caption(figure: Figure, caption: str) -> None:
    """Say at the top of a figure that it is of the evaluation plane (``evaluation_plane_text``), so
    that no one takes it for the image plane; nothing with ""."""
    if not caption:
        return
    figure.text(
        0.5, 0.995, caption, ha="center", va="top", fontsize=8, color=palette.EVALUATION_PLANE
    )
    figure.subplots_adjust(top=min(figure.subplotpars.top, EVALUATION_CAPTION_TOP))


def add_footnote(figure: Figure, note: str) -> None:
    """Write a note in small letters at the foot of a figure; nothing with ""."""
    if not note:
        return
    figure.text(0.01, 0.003, note, fontsize=7, color=palette.TEXT_MUTED, va="bottom", wrap=True)
    figure.subplots_adjust(bottom=max(figure.subplotpars.bottom, 0.18))


def _draw_ray_diagram(state: OpticalState, section: str) -> Figure:
    """The ray diagram: "y" from the side and "x" from above, each with every field; "auto" the
    scan of a design with a scanner (``scan_figure``), from the side for any other."""
    from raycrafter.report import ray_diagram_figures, scan_figure  # here: they import this module

    if section not in RAY_DIAGRAM_SECTIONS:
        allowed = ", ".join(repr(each) for each in RAY_DIAGRAM_SECTIONS)
        raise ValueError(f"The section must be one of {allowed}, not {section!r}")
    if section == AUTOMATIC_SECTION:
        if scan_views(state):
            return scan_figure.draw_scan_diagram(state)
        section = "y"
    fast_trace = analysis.trace_fast(state, fan_along=section)
    return ray_diagram_figures.draw_ray_diagram(state, fast_trace, section=section)


def _draw_plot(state: OpticalState, kind: str, fill_beams: bool, choices: PlotChoices) -> Figure:
    """Run the analysis behind one of PLOT_KINDS on ``state`` and draw it.

    MTF, ray fan, through-focus and field curvature show the selected field; the ray and
    spot diagrams show every field. The two distortion plots cover the whole field of view,
    at the selected field's wavelength. The detector plot shows every field. The footprint
    shows every field and a scan of the selected one, and RMS against field angle sweeps the
    selected one; both go to the largest angle of the design's fields (see ``field_sweep``).
    The footprint diagram shows the rim of every field's beam (as Zemax's; ``fill_beams`` adds
    the rays over its area) on the default surface of ``footprint_diagram.default_surface``.
    The back aperture plots show every field on the marked element, and the beam centre as
    the selected field is scanned; with no element marked they only say so. With a light
    guide the spot diagram is the image of its core, and the analyses that follow one field
    (``light_guide.NOT_FOR_LIGHT_GUIDE``) only say that they do not apply, as their results
    say (#331).

    Raises
    ------
    ValueError
        If ``kind`` is not one of PLOT_KINDS, or it is "detector" and there is none.
    """
    if kind not in PLOT_KINDS:
        raise ValueError(f"Unknown plot {kind!r}; choose one of: {', '.join(PLOT_KINDS)}")
    if kind == "spot_diagram" and state.light_guide is not None:
        return draw_core_image(state, compute_core_image(state))

    if kind == "ray_diagram":
        return _draw_ray_diagram(state, choices.section)
    if kind == "teaching":
        from raycrafter.report import ray_diagram_figures  # here: it imports this module

        annotations = compute_annotations(state)
        if annotations.unavailable_reason:
            return not_applicable_figure(annotations.unavailable_reason)
        return ray_diagram_figures.draw_ray_diagram(state, analysis.trace_fast(state), annotations)
    if kind in ("spot_diagram", "through_focus"):
        fast_trace = analysis.trace_fast(state)
    if kind == "spot_diagram":
        return draw_spot_diagram(state, fast_trace)
    if kind == "detector":
        return draw_detector(state, analysis.compute_detector(state))
    if kind == "through_focus":
        return draw_through_focus(compute_through_focus(state, fast_trace))
    if kind == "mtf":
        return draw_mtf(compute_mtf(state))
    if kind == "ray_fan":
        return draw_ray_fan(analysis.compute_ray_fan(state))
    if kind == "field_curvature":
        return draw_field_curvature(
            compute_field_curvature(state),
            chief_ray_angle_deg(state, state.selected_field),
            zero_on_axis=choices.zero_on_axis,
        )
    if kind == "footprint":
        return draw_footprint(state, compute_footprint(state))
    if kind == "rms_vs_field":
        return draw_rms_vs_field(compute_rms_vs_field(state))
    if kind == "vignetting":
        return draw_vignetting(compute_vignetting(state))
    if kind in ("psf", "wavefront_vs_field"):
        from raycrafter.report import wavefront_figures  # here: it imports this module

        if kind == "psf":
            return wavefront_figures.draw_psf(compute_psf(state))
        return wavefront_figures.draw_wavefront_vs_field(compute_wavefront_vs_field(state))
    if kind == "scan_map":
        from raycrafter.report import scan_map_report  # here: it imports this module

        return scan_map_report.draw_scan_map(compute_scan_map(state, GRID_SIZES[1]))
    if kind in ("two_photon", "two_photon_scan"):
        from raycrafter.report import two_photon_figures  # here: it imports this module

        if kind == "two_photon":
            return two_photon_figures.draw_two_photon_spot(compute_two_photon_spot(state))
        return two_photon_figures.draw_two_photon_scan(compute_two_photon_scan(state))
    if kind in ("colour_spot", "colour_mtf", "focal_shift"):
        from raycrafter.report import polychromatic_figures  # here: it imports this module

        return polychromatic_figures.draw_colour_plot(state, kind)
    if kind == "image_simulation":
        from raycrafter.report import image_figures  # here: it imports this module

        return image_figures.draw_selected_image_simulation(state)
    if kind in ("star_field", "star_test"):
        from raycrafter.report import star_figures

        if kind == "star_field":
            return star_figures.draw_selected_star_field(state)
        return star_figures.draw_selected_star_test(state)
    if kind == "focal_rays":
        return draw_selected_focal_rays(state)
    if kind in ("transmission", "dispersion"):
        from raycrafter.report import glass_figures  # here: it imports this module

        wavelength_nm = state.selected_field.wavelength_nm
        if kind == "transmission":
            return glass_figures.draw_transmission(
                compute_transmission_spectrum(state), wavelength_nm
            )
        return glass_figures.draw_dispersion(compute_dispersion_spectrum(state), wavelength_nm)
    if kind in ABERRATION_PLOTS:
        from raycrafter.report import aberration_figures  # here: it imports this module

        return aberration_figures.draw_aberration_plot(state, kind)
    if kind == "footprint_diagram":
        from raycrafter.report import footprint_figures  # here: it imports this module

        return footprint_figures.draw_footprint_diagram(
            state, compute_footprint_diagram(state), fill_beams
        )
    if kind == "back_aperture":
        return draw_back_aperture(state, compute_back_aperture(state))
    if kind == "pupil_walk":
        return draw_pupil_walk(compute_back_aperture(state))
    if kind == "pupil_power":
        return draw_pupil_power(compute_back_aperture(state))
    if kind == "grid_distortion":
        return draw_distortion_grid(compute_distortion(state, choices.distortion_reference))
    return draw_distortion_curve(
        compute_distortion(state, choices.distortion_reference), distortion_current_value(state)
    )
