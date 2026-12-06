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
import math
import re

import numpy as np
from matplotlib import rcParams
from matplotlib.figure import Figure

from raycrafter import palette
from raycrafter.core import analysis
from raycrafter.core.analysis import (
    DetectorLight,
    FastTrace,
    RayFanResult,
    airy_radius,
)
from raycrafter.core.back_aperture import has_no_size
from raycrafter.core.beam_profile import airy_note
from raycrafter.core.dispersion import compute_dispersion_spectrum
from raycrafter.core.distortion import DistortionResult, compute_distortion
from raycrafter.core.evaluation_plane import evaluated_state, evaluation_plane_text
from raycrafter.core.field_colours import field_colours
from raycrafter.core.field_sweep import (
    BackApertureResult,
    FootprintResult,
    RmsVsFieldResult,
    compute_back_aperture,
    compute_footprint,
    compute_rms_vs_field,
)
from raycrafter.core.fields import chief_ray_angle_deg
from raycrafter.core.focal_rays import FocalRaysResult, compute_focal_rays, focus_groups
from raycrafter.core.focus_curves import (
    FIELD_CURVATURE_MAX_ANGLE,
    FieldCurvatureResult,
    ThroughFocusResult,
    compute_field_curvature,
    compute_through_focus,
)
from raycrafter.core.fold_path import ORIENTED_PLOTS, image_orientation_text
from raycrafter.core.footprint_diagram import compute_footprint_diagram
from raycrafter.core.image_surface import (
    image_aperture_marks,
    image_half_height_mm,
    image_profile,
)
from raycrafter.core.mtf import MtfResult, compute_mtf
from raycrafter.core.overlays import Annotations, compute_annotations
from raycrafter.core.plot_geometry import (
    MAPPING_NAMES,
    NO_SIZE_PLANE_HALF_HEIGHT_MM,
    STAMP_ALPHA,
    aperture_blade_mm,
    aperture_radius_mm,
    axis_ranges,
    back_aperture_tag_text,
    back_aperture_view_half_width_mm,
    black_box_stamp,
    circle_outline,
    detector_outline,
    detector_view_half_width_mm,
    distortion_current_value,
    distortion_limit_percent,
    distortion_title,
    focus_entry_labels,
    footprint_view_half_width_mm,
    grid_polylines,
    largest_magnitude,
    length_line_heights_mm,
    lens_outline,
    medium_regions,
    mirror_outline_mm,
    mirror_tag_text,
    overlay_plane_labels,
    power_angles_deg,
    power_axis_label,
    power_curves,
    principal_plane_half_height_mm,
    ray_fan_limit_um,
    ray_line_segments,
    ray_polylines,
    scan_mirror_outlines,
    spot_view_half_width_um,
    stamp_font_px,
    vignetting_curves,
)
from raycrafter.core.state import OpticalState, PlacedAperture, PlacedLens, PlacedMirror
from raycrafter.core.stop import stop_index
from raycrafter.core.transmission import compute_transmission_spectrum
from raycrafter.core.vignetting import VignettingResult, compute_vignetting
from raycrafter.core.wavefront import compute_psf, compute_wavefront_vs_field
from raycrafter.report import linking

# Keep text as text in the SVG, so the page's own font is used and stays crisp.
rcParams["svg.fonttype"] = "none"

SQUARE_FIGURE_SIZE = (4.6, 4.4)  # inches; the three plots in the middle row of the page
WIDE_FIGURE_SIZE = (6.6, 3.9)  # the two plots in the bottom row
SQUARE_MARGINS = dict(left=0.17, right=0.97, top=0.97, bottom=0.14)
WIDE_MARGINS = dict(left=0.11, right=0.98, top=0.97, bottom=0.16)
GRID_MARGINS = dict(left=0.17, right=0.97, top=0.92, bottom=0.14)  # room for a title
FOCUS_FIGURE_SIZE = (13.4, 3.9)  # inches: the full width of the page
FOCUS_MARGINS = dict(left=0.06, right=0.99, top=0.92, bottom=0.15)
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
    axes.tick_params(colors=palette.TEXT_MUTED, labelsize=9, length=3)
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


def figure_to_inline_svg(figure: Figure) -> str:
    """Render a matplotlib figure to an SVG string that scales to the width of its container."""
    global _figure_counter
    _figure_counter += 1
    rcParams["svg.hashsalt"] = f"figure-{_figure_counter}"  # unique clip-path ids per figure

    buffer = io.StringIO()
    figure.savefig(buffer, format="svg", transparent=True)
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


def draw_paraxial_lens(axes, lens: PlacedLens) -> None:
    """A paraxial lens: a thick vertical line with an arrowhead at each end.

    The arrowheads point outwards for a positive lens and inwards for a negative one, the
    usual symbols for a converging and a diverging thin lens.
    """
    half_height = lens.semi_aperture
    axes.plot([lens.z, lens.z], [-half_height, half_height], color=palette.LENS, lw=2.2, zorder=4)
    top_marker, bottom_marker = ("v", "^") if lens.is_negative else ("^", "v")
    for marker, height in ((top_marker, half_height), (bottom_marker, -half_height)):
        axes.plot(
            lens.z, height, marker=marker, markersize=8, color=palette.PARAXIAL_ARROW, zorder=5
        )


def draw_aperture(axes, aperture: PlacedAperture, open_diameter_mm: float) -> None:
    """An aperture: a thick blade from each edge of its opening outwards, paler while open.
    A back aperture with no size is a dashed line of fixed height, with its tag."""
    if has_no_size(aperture):
        reach = NO_SIZE_PLANE_HALF_HEIGHT_MM
        axes.plot(
            [aperture.z, aperture.z],
            [-reach, reach],
            color=palette.BACK_APERTURE,
            linewidth=1.8,
            linestyle="--",
            zorder=5.2,  # over the image plane, which may be just behind it
        )
        axes.text(
            aperture.z,
            reach + 1.0,
            back_aperture_tag_text(aperture),
            color="white",
            fontsize=9.0,
            ha="center",
            va="bottom",
            zorder=6,
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": palette.BACK_APERTURE,
                "edgecolor": "none",
            },
        )
        return
    colour = palette.APERTURE_OPEN if aperture.is_open else palette.APERTURE
    inner_mm, outer_mm = aperture_blade_mm(aperture_radius_mm(aperture, open_diameter_mm))
    for side in (1.0, -1.0):
        axes.plot(
            [aperture.z, aperture.z],
            [side * inner_mm, side * outer_mm],
            color=colour,
            linewidth=3,
            solid_capstyle="butt",
            zorder=4,
        )


def stamp_black_box(axes, lens: PlacedLens, colour: str) -> None:
    """A black box's name across its middle, faint, as big as fits the box as drawn (the
    window's side view does the same, with ``plot_geometry.stamp_font_px``)."""
    stamp = black_box_stamp(lens)
    if stamp is None:
        return
    bounds = axes.get_position()
    width_pt = bounds.width * axes.figure.get_figwidth() * 72.0
    height_pt = bounds.height * axes.figure.get_figheight() * 72.0
    z_low, z_high = axes.get_xlim()
    y_low, y_high = axes.get_ylim()
    size_pt = stamp_font_px(
        stamp.text,
        stamp.width_mm / abs(z_high - z_low) * width_pt,
        stamp.height_mm / abs(y_high - y_low) * height_pt,
    )
    if size_pt is not None:  # points here, as pixels there: only the scale differs
        axes.text(
            stamp.z_mm,
            stamp.y_mm,
            stamp.text,
            color=colour,
            alpha=STAMP_ALPHA,
            fontsize=size_pt,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=5,
        )


def draw_fold_mirror(axes, mirror: PlacedMirror, y_range: tuple[float, float]) -> None:
    """A fold mirror: its tilted face at true angle and size, with a tag saying that the path
    is drawn straight past it (as the window's side view does)."""
    colour = palette.ASSEMBLY if mirror.assembly_id is not None else palette.FOLD_MIRROR
    outline_z, outline_y = mirror_outline_mm(mirror)
    axes.plot(outline_z, outline_y, color=colour, linewidth=2.4, zorder=4, solid_capstyle="butt")
    axes.text(
        mirror.z,
        min(float(outline_y.max()) + 1.0, y_range[1] * 0.95),
        mirror_tag_text(mirror),
        color="white",
        fontsize=9.0,
        ha="center",
        va="bottom",
        zorder=6,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": colour, "edgecolor": "none"},
    )


def draw_element(axes, element, open_diameter_mm: float, y_range: tuple[float, float]) -> None:
    """One lens, aperture or mirror of the side view."""
    if isinstance(element, PlacedAperture):
        draw_aperture(axes, element, open_diameter_mm)
        return
    if isinstance(element, PlacedMirror):
        draw_fold_mirror(axes, element, y_range)
        return
    colour = palette.ASSEMBLY if element.assembly_id is not None else palette.LENS
    if element.is_paraxial:
        draw_paraxial_lens(axes, element)
        return
    shapes = lens_outline(element, point_count=80)
    for body_z, body_y in shapes.bodies:
        axes.fill(body_z, body_y, color=colour, alpha=0.27, linewidth=0, zorder=2)
    for line_z, line_y in shapes.lines:
        axes.plot(line_z, line_y, color=colour, linewidth=1.6, zorder=4)
    stamp_black_box(axes, element, colour)


def draw_ray_diagram(
    state: OpticalState,
    fast_trace: FastTrace,
    annotations: Annotations | None = None,
    ranges: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> Figure:
    """The side view: lenses and apertures, every field's rays (in its colour) and the image
    plane. With ``annotations``, the teaching overlays on top, the fields' rays faded.
    ``ranges`` (z and y, mm) replaces the side view's own (``plot_geometry.axis_ranges``)."""
    figure, axes = new_axes(
        (13.0, 4.4), dict(left=0.05, right=0.99, top=0.97, bottom=0.14), "z (mm)", "y (mm)"
    )
    z_range, y_range = ranges or axis_ranges(state)
    axes.set_xlim(*z_range)
    axes.set_ylim(*y_range)
    axes.axhline(0, color=palette.AXIS_LINE, linewidth=0.9, linestyle="--", zorder=1)

    ray_alpha = 1.0 if annotations is None else palette.FADED_RAY_ALPHA
    for field_index, (paths, field_colour) in enumerate(
        zip(fast_trace.paths, field_colours(state))
    ):
        for ray_z, ray_y in ray_polylines(paths):
            axes.plot(
                ray_z,
                ray_y,
                color=field_colour,
                linewidth=1.3,
                zorder=3,
                alpha=ray_alpha,
                gid=f"field-{field_index}",
            )
    if annotations is not None:
        draw_annotations(axes, state, annotations, y_range)
    for outline_z, outline_y, faint in scan_mirror_outlines(state):  # its cross-section
        alpha = palette.FAINT_MIRROR_ALPHA if faint else 1.0
        axes.fill(
            outline_z,
            outline_y,
            facecolor=palette.MIRROR if not faint else "none",
            edgecolor=palette.MIRROR,
            linewidth=1.4,
            alpha=alpha,
            zorder=2.8,  # under the rays, so that where each starts on a face is seen
        )

    for region in medium_regions(state):  # immersion media: a wash behind lenses and rays
        alpha = palette.MEDIUM_ALPHA / 255
        axes.fill(region.z, region.y, color=region.colour, alpha=alpha, linewidth=0, zorder=1.5)

    # Lenses: filled glass, with every surface outlined (``plot_geometry.lens_outline``).
    for element_index, element in enumerate(state.elements):
        with linking.tagged(axes, f"element-{element_index}"):
            draw_element(
                axes,
                element,
                fast_trace.aperture_open_diameters_mm.get(element_index, 0.0),
                y_range,
            )

    stop = stop_index(state)
    if stop is not None:  # a tag above the aperture stop
        element = state.elements[stop]
        if isinstance(element, PlacedAperture):
            _inner, top_mm = aperture_blade_mm(
                aperture_radius_mm(element, fast_trace.aperture_open_diameters_mm[stop])
            )
        else:
            assert isinstance(element, PlacedLens)  # a mirror is never the stop
            top_mm = element.semi_aperture
        axes.text(
            0.5 * (element.z + element.back_z),
            min(top_mm + 1.0, y_range[1] * 0.95),
            "stop",
            color="white",
            fontsize=9.0,
            ha="center",
            va="bottom",
            zorder=6,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": palette.STOP, "edgecolor": "none"},
        )

    # Image plane: a green bar with a white-on-green caption over it.
    if math.isinf(state.image_tangential_radius_mm):
        axes.axvline(state.image_z, color=palette.IMAGE, linewidth=3, zorder=5)
    else:  # the surface, and a faint line at its vertex
        axes.axvline(state.image_z, color=palette.IMAGE, linewidth=1, linestyle=":", zorder=5)
        z, y = image_profile(state, image_half_height_mm(state))
        axes.plot(z, y, color=palette.IMAGE, linewidth=3, zorder=5)
    for bar_z, bar_y in zip(*(array.reshape(-1, 2) for array in image_aperture_marks(state))):
        axes.plot(bar_z, bar_y, color=palette.IMAGE, linewidth=5, solid_capstyle="butt", zorder=5)
    if state.detector is not None:  # a thicker bar as tall as its active area
        half_height = state.detector.half_height_mm
        axes.plot(
            *image_profile(state, half_height),
            color=palette.DETECTOR,
            linewidth=6,
            solid_capstyle="butt",
            zorder=5.5,
        )
    axes.text(
        state.image_z,
        y_range[1] * 0.95,
        "image",
        color="white",
        fontsize=9.5,
        ha="center",
        va="top",
        zorder=6,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": palette.IMAGE, "edgecolor": "none"},
    )
    return figure


def draw_annotations(
    axes, state: OpticalState, annotations: Annotations, y_range: tuple[float, float]
) -> None:
    """The teaching overlays (``raycrafter.core.overlays``) on a side view's axes."""
    ray_colours = {"chief": palette.CHIEF_RAY, "marginal": palette.MARGINAL_RAY}
    for ray in annotations.rays:
        colour = ray_colours[ray.kind]
        axes.plot(ray.z, ray.y, color=colour, linewidth=2.0, zorder=7)
        for virtual_z, virtual_y in zip(ray.virtual_z, ray.virtual_y):
            axes.plot(virtual_z, virtual_y, color=colour, linewidth=1.3, linestyle="--", zorder=7)

    top = y_range[1]
    labels = overlay_plane_labels(annotations)
    for plane in annotations.planes:
        style = "--" if plane.virtual else "-"
        if plane.radius_mm is None:  # a principal plane: dotted across the lenses
            half = principal_plane_half_height_mm(state)
            axes.plot(
                [plane.z_mm] * 2, [-half, half], color=palette.CARDINAL, linestyle=":", lw=1.4
            )
            axes.text(
                plane.z_mm, half, plane.label, color=palette.CARDINAL, ha="center", va="bottom"
            )
            continue
        colour = palette.STOP if plane.kind == "stop" else palette.PUPIL
        for side in (1.0, -1.0):  # a short bar beyond each edge of the opening
            edge = side * plane.radius_mm
            axes.plot(
                [plane.z_mm] * 2,
                [edge, edge + side * 0.06 * top],
                color=colour,
                lw=3,
                linestyle=style,
                solid_capstyle="butt",
                zorder=8,
            )
        label = labels[plane.kind]
        if not label:
            continue  # named with another plane, or by the diagram's own "stop" tag
        # The entrance pupil is named above the axis, the exit pupil below it.
        side = -1.0 if plane.kind == "exit_pupil" else 1.0
        axes.text(
            plane.z_mm,
            side * min(plane.radius_mm + 0.08 * top, 0.9 * top),
            label,
            color=colour,
            ha="center",
            va="top" if side < 0 else "bottom",
            fontsize=8.5,
            zorder=8,
        )

    for point in annotations.points:
        axes.plot(point.z_mm, 0.0, marker="o", markersize=5, color=palette.CARDINAL, zorder=8)
        below = -0.06 * top if point.kind.startswith("focal") else -0.12 * top
        axes.text(point.z_mm, below, point.label, color=palette.CARDINAL, ha="center", va="top")

    heights = length_line_heights_mm(y_range, len(annotations.lengths))
    for length, height in zip(annotations.lengths, heights):
        axes.annotate(
            "",
            (length.end_z_mm, height),
            (length.start_z_mm, height),
            arrowprops={"arrowstyle": "<->", "color": palette.LENGTH, "lw": 1.0},
        )
        middle = 0.5 * (length.start_z_mm + length.end_z_mm)
        axes.text(
            middle,
            height,
            length.label,
            color=palette.LENGTH,
            ha="center",
            va="bottom",
            fontsize=8.5,
        )


def note_airy(axes, note: str, what: str = "Airy circle", colour: str = palette.AIRY) -> None:
    """Say in a plot's bottom left corner what must be said of its Airy circle or line
    (``beam_profile.airy_note``; nothing for "")."""
    if note:
        axes.text(0.02, 0.02, f"{what}: {note}", transform=axes.transAxes, color=colour, fontsize=8)


def draw_spot_diagram(state: OpticalState, fast_trace: FastTrace) -> Figure:
    """Every field's spot (micrometres about its centroid), with the selected field's Airy circle."""
    figure, axes = new_axes(SQUARE_FIGURE_SIZE, SQUARE_MARGINS, "x (um)", "y (um)")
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

    airy = airy_radius(fast_trace.spot)
    if airy is not None:
        airy_um = airy * 1000.0
        angles = np.linspace(0.0, 2.0 * np.pi, 160)
        axes.plot(
            airy_um * np.cos(angles),
            airy_um * np.sin(angles),
            color=palette.AIRY,
            linewidth=1.3,
            linestyle="--",
        )
        note_airy(axes, airy_note(state))
    half_width = spot_view_half_width_um(fast_trace.spots, fast_trace.spot)
    axes.set_xlim(-half_width, half_width)
    axes.set_ylim(-half_width, half_width)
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
        SQUARE_FIGURE_SIZE, SQUARE_MARGINS, "image plane offset (mm)", "RMS radius (um)"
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
    one dashed curve where the two axes agree, else one for each."""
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
    axes.plot(
        mtf.frequency, mtf.tangential, color=palette.TANGENTIAL, linewidth=2, label="tangential"
    )
    axes.plot(mtf.frequency, mtf.sagittal, color=palette.SAGITTAL, linewidth=2, label="sagittal")
    if mtf.frequency[-1] > 0.0:  # 0 for a parallel output beam, which has no cutoff (#57)
        axes.set_xlim(0, mtf.frequency[-1])
    axes.set_ylim(0, 1.02)
    axes.legend(frameon=False, fontsize=9, labelcolor=palette.TEXT)
    return figure


def draw_ray_fan(fan: RayFanResult) -> Figure:
    """Transverse ray aberration against pupil coordinate."""
    figure, axes = new_axes(
        WIDE_FIGURE_SIZE, WIDE_MARGINS, "pupil coordinate", "image plane error (um)"
    )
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
    return figure


def draw_field_curvature(curvature: FieldCurvatureResult, current_angle: float) -> Figure:
    """Focus shift against field angle (as Zemax's plot); a dashed line marks the current beam angle. With
    nothing to show, the title says why."""
    figure, axes = new_axes(
        WIDE_FIGURE_SIZE, WIDE_MARGINS, "focus shift from image plane (mm)", "field angle (deg)"
    )
    if curvature.unavailable_reason:
        _say_why(axes, curvature.unavailable_reason)
        return figure
    axes.axvline(0, color=palette.IMAGE, linewidth=2)
    axes.axhline(abs(current_angle), color=palette.FAINT, linewidth=1, linestyle="--")
    axes.plot(
        curvature.tangential_shift,
        curvature.angles,
        color=palette.TANGENTIAL,
        linewidth=2,
        marker="o",
        markersize=4,
        label="tangential",
    )
    axes.plot(
        curvature.sagittal_shift,
        curvature.angles,
        color=palette.SAGITTAL,
        linewidth=2,
        linestyle="--",
        marker="s",
        markersize=4,
        label="sagittal",
    )

    largest_shift = largest_magnitude(
        curvature.tangential_shift, curvature.sagittal_shift, floor=0.5
    )
    axes.set_xlim(-largest_shift * 1.1, largest_shift * 1.1)
    axes.set_ylim(0, FIELD_CURVATURE_MAX_ANGLE * 1.02)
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
    value_label = "field angle (deg)" if result.is_angle_field else "object height (mm)"
    figure, axes = new_axes(WIDE_FIGURE_SIZE, WIDE_MARGINS, "distortion (%)", value_label)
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
        WIDE_FIGURE_SIZE, LEGEND_ABOVE_MARGINS, "field angle (deg)", "RMS spot radius (um)"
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
            kind = f"{result.airy_note} " if result.airy_note else ""
            label += f" ({kind}Airy {airy_um[row]:.2f} um)"
            axes.axhline(airy_um[row], color=colour, linewidth=1.1, linestyle="--")
            # Named on the plot, above its dashed line, as well as in the legend.
            axes.text(
                result.angles_deg[-1] * 1.02,
                airy_um[row],
                "Airy radius",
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
        axes.plot(*circle_outline(result.radius_mm), color=palette.APERTURE, linewidth=1.8)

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
        VIGNETTING_FIGURE_SIZE, VIGNETTING_MARGINS, "field angle (deg)", "percent"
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
    """The power off the scan mirror and in the back aperture against scan angle."""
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
    axes.legend(frameon=False, fontsize=9, labelcolor=palette.TEXT, loc="lower center")
    return figure


def draw_focal_rays(result: FocalRaysResult, label: str) -> Figure:
    """The rays near the image plane (green) for every wavelength, each in its colour, with
    its best focus as a pale line. ``label`` names the field."""
    figure, axes = new_axes(
        FOCUS_FIGURE_SIZE, FOCUS_MARGINS, "distance from image plane (mm)", "height (um)"
    )
    if result.unavailable_reason:
        axes.set_title(result.unavailable_reason, fontsize=10, color=palette.TEXT)
        return figure
    axes.set_title(label, fontsize=10, color=palette.TEXT)
    axes.axvline(0, color=palette.IMAGE, linewidth=2)
    colours = palette.curve_colours([each.wavelength_nm for each in result.wavelengths])
    for rays, colour in zip(result.wavelengths, colours):
        if np.isfinite(rays.best_focus_mm):
            axes.axvline(rays.best_focus_mm, color=colour, linewidth=5, alpha=0.3)
        z, y = ray_line_segments(result.z_range_mm, rays)
        axes.plot(z, y, color=colour, linewidth=0.9, label=f"{rays.wavelength_nm:g} nm")
    axes.set_xlim(*result.z_range_mm)
    axes.legend(frameon=False, fontsize=9, labelcolor=palette.TEXT, loc="upper left")
    return figure


def _focus_label(state: OpticalState, result: FocalRaysResult) -> str:
    """What the rays through focus show: the label of the traced field's entry."""
    groups = focus_groups(state)
    labels = focus_entry_labels(state, groups)
    return next(label for group, label in zip(groups, labels) if result.field_index in group)


def draw_focal_rays_of_field(state: OpticalState, field_index: int) -> Figure:
    """Compute and draw the rays through focus of one field (``compute_focal_rays``)."""
    result = compute_focal_rays(state, field_index)
    return draw_focal_rays(result, _focus_label(state, result))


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
    "wavefront_vs_field",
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
)


# The plots of ``aberration_figures`` (#229).
ABERRATION_PLOTS = ("wavefront_map", "opd_fan", "encircled_energy", "incident_angles", "seidel")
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
    "wavefront_vs_field",
    "colour_spot",
    "colour_mtf",
    "focal_shift",
    "focal_rays",
    "wavefront_map",
    "opd_fan",
    "encircled_energy",
    "incident_angles",
    "seidel",  # the sums of the surfaces in front of the plane (#249)
)
EVALUATION_CAPTION_TOP = 0.9  # of the figure's height: room left above the plot for the caption


def draw_named_plot(state: OpticalState, kind: str, fill_beams: bool = False) -> Figure:
    """Run the analysis behind one of PLOT_KINDS on ``state`` and draw it (see ``_draw_plot``).
    ``fill_beams`` is for "footprint_diagram" only (see there).

    A picture of the image (``fold_path.ORIENTED_PLOTS``) says, in a footnote, if the folds
    of the design make the real image a mirror image of it. The plots of
    ``EVALUATION_PLANE_PLOTS`` are worked out at the evaluation plane while it is separate, and
    say so at the top (#245).
    """
    caption = evaluation_plane_text(state) if kind in EVALUATION_PLANE_PLOTS else ""
    figure = _draw_plot(evaluated_state(state) if caption else state, kind, fill_beams)
    if caption:  # so that no one takes it for the image plane
        figure.text(
            0.5, 0.995, caption, ha="center", va="top", fontsize=8, color=palette.EVALUATION_PLANE
        )
        figure.subplots_adjust(top=min(figure.subplotpars.top, EVALUATION_CAPTION_TOP))
    note = image_orientation_text(state) if kind in ORIENTED_PLOTS else ""
    if note:
        figure.text(0.01, 0.003, note, fontsize=7, color=palette.TEXT_MUTED, va="bottom", wrap=True)
        figure.subplots_adjust(bottom=max(figure.subplotpars.bottom, 0.18))
    return figure


def _draw_plot(state: OpticalState, kind: str, fill_beams: bool = False) -> Figure:
    """Run the analysis behind one of PLOT_KINDS on ``state`` and draw it.

    MTF, ray fan, through-focus and field curvature show the selected field; the ray and
    spot diagrams show every field. The two distortion plots cover the whole field of view,
    at the selected field's wavelength. The detector plot shows every field. The footprint
    shows every field and a scan of the selected one, and RMS against field angle sweeps the
    selected one; both go to the largest angle of the design's fields (see ``field_sweep``).
    The footprint diagram shows the rim of every field's beam (as Zemax's; ``fill_beams`` adds
    the rays over its area) on the default surface of ``footprint_diagram.default_surface``.
    The back aperture plots show every field on the marked element, and the beam centre as
    the selected field is scanned; with no element marked they only say so.

    Raises
    ------
    ValueError
        If ``kind`` is not one of PLOT_KINDS, or it is "detector" and there is none.
    """
    if kind not in PLOT_KINDS:
        raise ValueError(f"Unknown plot {kind!r}; choose one of: {', '.join(PLOT_KINDS)}")

    if kind in ("ray_diagram", "spot_diagram", "through_focus"):
        fast_trace = analysis.trace_fast(state)
    if kind == "ray_diagram":
        return draw_ray_diagram(state, fast_trace)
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
    if kind in ("colour_spot", "colour_mtf", "focal_shift"):
        from raycrafter.report import polychromatic_figures  # here: it imports this module

        return polychromatic_figures.draw_colour_plot(state, kind)
    if kind == "image_simulation":
        from raycrafter.report import image_figures  # here: it imports this module

        return image_figures.draw_selected_image_simulation(state)
    if kind == "teaching":
        return draw_ray_diagram(state, analysis.trace_fast(state), compute_annotations(state))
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
        return draw_distortion_grid(compute_distortion(state))
    return draw_distortion_curve(compute_distortion(state), distortion_current_value(state))
