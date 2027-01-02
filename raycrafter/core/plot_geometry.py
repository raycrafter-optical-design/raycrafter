"""Geometry for drawing the bench, shared by the GUI and the HTML report.

These functions turn model data into plain arrays to draw (lens outlines, rays, plot
ranges). They know nothing about Qt or matplotlib, so both front ends draw the same
picture.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from raycrafter import palette
from raycrafter.core import collimation, obstructions
from raycrafter.core.analysis import FNumberResult, RayPaths
from raycrafter.core.beam_profile import (
    airy_name,
    airy_scale,
    fill_factor_applies,
    is_gaussian,
)
from raycrafter.core.box_shells import box_shell
from raycrafter.core.clear_aperture import LightOutside
from raycrafter.core.collimation import CollimationResult
from raycrafter.core.distortion import DistortionResult
from raycrafter.core.element_drawing import mirror_outline_mm
from raycrafter.core.far_field import far_field_text, refocused_text
from raycrafter.core.field_names import field_name, scan_position_text
from raycrafter.core.field_sweep import BackApertureResult, FootprintResult
from raycrafter.core.fields import chief_ray_angle_deg, field_height_mm
from raycrafter.core.focal_rays import WavelengthRays
from raycrafter.core.overlays import Annotations
from raycrafter.core.polarisation import percent_of
from raycrafter.core.polychromatic import FocalShiftResult, PolychromaticSpotResult
from raycrafter.core.spots import SpotResult, airy_radius
from raycrafter.core.state import (
    AXIS_START_Z,
    AnyElement,
    AnyField,
    BeamField,
    Detector,
    DetectorShape,
    OpticalState,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)
from raycrafter.core.stop import filled_stop
from raycrafter.core.strehl_bound import bound_text, is_known
from raycrafter.core.vignetting import VignettingResult
from raycrafter.core.wavefront_results import PsfResult

DEFAULT_AXIS_Z_RANGE = (AXIS_START_Z, 450.0)  # mm of optical axis shown for a design that fits
DEFAULT_AXIS_Y_RANGE = (-32.0, 32.0)  # mm either side of the axis shown for a design that fits
IMAGE_EDGE_GAP_MM = 5.0  # the image plane is kept at least this far inside the right edge
AXIS_Z_ROOM_FRACTION = 0.1  # a design too long for the default is shown with 10% spare axis
CLOSE_Z_ROOM_FRACTION = 0.05  # spare axis of a closely fitted view: room for the image caption
AXIS_Y_ROOM_FRACTION = 0.15  # space above the tallest lens, as a fraction of its semi-aperture
MIN_SPOT_HALF_WIDTH_UM = 5.0  # the spot plot never zooms in beyond +/-5 um
PSF_LOG_DECADES = 4.0  # how far below its peak the logarithmic PSF picture reaches
# The distortion curve never zooms in beyond this, so a perfect system shows a line on zero
# rather than numerical noise.
MIN_DISTORTION_LIMIT_PERCENT = 0.1
MAPPING_NAMES = {"f-tan": "f-tan θ", "f-theta": "f-θ"}  # the ideal rules for beams

DETECTOR_VIEW_MARGIN = 1.15  # a detector plot reaches this far beyond what it must hold
FOOTPRINT_VIEW_MARGIN = 0.04  # of its span, around what the field of view plot must hold
ZERO_TO_ROUNDING = 1e-9  # of the field of view's larger side (mm): a size below this is none
MAX_DETECTOR_VIEW_FACTOR = 3.0  # but no further than this many detector sizes


# How far from the axis (mm) a back aperture with no size is drawn, whatever the beams do.
NO_SIZE_PLANE_HALF_HEIGHT_MM = 15.0


def axis_ranges(
    state: OpticalState,
    close_z: bool = False,
    reach_z: float | None = None,
    incoming: Sequence[AnyElement] = (),
    reach_y: float = 0.0,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """The z and y ranges (mm) of the side view that show the whole design.

    A design that fits in the default ranges (0-450 mm of axis, +/-32 mm) is shown in
    them, so the view of ordinary designs never changes. A longer design is shown up to 10%
    beyond its image plane (or last lens), which leaves room to drag the image plane
    further. A taller design is shown with some space above and below its tallest lens or
    detector.
    A fold mirror counts by the height and length of its tilted face as drawn.
    Rays are not considered: they can diverge without limit after the last lens.

    Parameters
    ----------
    state : OpticalState
        The bench to fit.
    close_z : bool
        End the z axis just beyond the image plane (or whatever reaches furthest), however
        short the design, for a side view that has little width.
    reach_z : float, optional
        A z (mm) to be shown too, e.g. an evaluation plane behind the image plane.
    incoming : sequence of elements, optional
        Elements about to be placed: the height makes room for them already, and for two
        or more (an assembly) the z range leaves room behind the last element to put them.
    reach_y : float
        A height (mm) to be shown too: of the light leaving a cube (``cube_ways.reach_mm``).

    Returns
    -------
    z_range, y_range : tuple of (float, float)
        The (min, max) of each axis, in mm.
    """
    mirror_outlines = [
        mirror_outline_mm(mirror) for mirror in state.elements if isinstance(mirror, PlacedMirror)
    ]
    elements = [*state.elements, *incoming]
    lenses = [element for element in elements if isinstance(element, PlacedLens)]
    content_end_z = max(state.image_z, state.last_back_z())
    if reach_z is not None:
        content_end_z = max(content_end_z, reach_z)
    for outline_z, _outline_y in mirror_outlines:
        content_end_z = max(content_end_z, float(outline_z.max()))  # its tilted face reaches on
    if len(incoming) > 1:  # a long assembly or instrument would otherwise fit nowhere
        length_mm = incoming[-1].back_z - incoming[0].z
        behind_z = state.last_back_z() + length_mm + 2.0 * IMAGE_EDGE_GAP_MM
        content_end_z = max(content_end_z, behind_z)
    z_max = DEFAULT_AXIS_Z_RANGE[1]
    if close_z:
        room_mm = CLOSE_Z_ROOM_FRACTION * (content_end_z - AXIS_START_Z)
        z_max = content_end_z + max(room_mm, 2.0 * IMAGE_EDGE_GAP_MM)
    elif content_end_z > z_max - IMAGE_EDGE_GAP_MM:
        z_max = content_end_z + AXIS_Z_ROOM_FRACTION * (content_end_z - AXIS_START_Z)

    tallest_semi_aperture = max((lens.outside_semi_diameter_mm for lens in lenses), default=0.0)
    for element in incoming:
        if isinstance(element, PlacedMirror):
            height_mm = float(np.abs(mirror_outline_mm(element)[1]).max())
            tallest_semi_aperture = max(tallest_semi_aperture, height_mm)
    for lens in lenses:  # a black box's housing is wider than its optics
        if (shell := box_shell(lens)) is not None:
            tallest_semi_aperture = max(tallest_semi_aperture, shell.radius_mm)
    if state.detector is not None:
        tallest_semi_aperture = max(tallest_semi_aperture, state.detector.half_height_mm)
    for _outline_z, outline_y in mirror_outlines:
        tallest_semi_aperture = max(tallest_semi_aperture, float(np.abs(outline_y).max()))
    for element in elements:
        if isinstance(element, PlacedObstruction) and element.has_body:
            lowest, highest = obstructions.y_extent_mm(element)
            tallest_semi_aperture = max(tallest_semi_aperture, abs(lowest), abs(highest))
    y_half_height = max(
        DEFAULT_AXIS_Y_RANGE[1], tallest_semi_aperture * (1.0 + AXIS_Y_ROOM_FRACTION), reach_y
    )
    return (DEFAULT_AXIS_Z_RANGE[0], z_max), (-y_half_height, y_half_height)


def length_line_heights_mm(y_range: tuple[float, float], count: int) -> list[float]:
    """Heights (mm) for ``count`` dimension lines of the teaching overlays, stacked upwards
    from near the bottom of the side view, clear of its row of gap labels."""
    span = y_range[1] - y_range[0]
    return [y_range[0] + (0.14 + 0.075 * number) * span for number in range(count)]


COINCIDENT_PLANES_MM = 0.01  # planes this close are named together


def overlay_plane_labels(annotations: Annotations) -> dict[str, str]:
    """What each of the stop and pupils is called on the diagram, by kind; "" for one named
    with another.

    A pupil at the stop (as when nothing stands in front of or behind it) is named with it,
    e.g. "stop · entrance pupil", so that the labels do not print over each other. A stop
    standing in for none chosen is e.g. "stop (first lens)". The diagram's own "stop" tag names a
    chosen stop, so it gets no label of its own unless a pupil shares it.
    """
    planes = {plane.kind: plane for plane in annotations.planes if plane.radius_mm is not None}
    stop = planes.get("stop")
    stop_name = "stop" if annotations.stop_chosen else f"stop ({annotations.stop_stand_in})"
    labels = {kind: plane.label for kind, plane in planes.items()}
    names_at_stop = [stop_name]
    for kind in ("entrance_pupil", "exit_pupil"):
        pupil = planes.get(kind)
        if stop is not None and pupil is not None:
            if abs(pupil.z_mm - stop.z_mm) < COINCIDENT_PLANES_MM:
                names_at_stop.append(pupil.label)
                labels[kind] = ""
    alone = annotations.stop_chosen and len(names_at_stop) == 1
    labels["stop"] = "" if alone else " · ".join(names_at_stop)
    return labels


def ray_polylines(paths: RayPaths, along: str = "y") -> list[tuple[np.ndarray, np.ndarray]]:
    """Each traced side-view ray as a (z, y) pair of arrays, from the start of the axis; (z, x)
    with ``along`` "x" (the side view from above, #449).

    Points after a ray is blocked are NaN; drawing code should leave gaps there.
    """
    across = paths.x if along == "x" else paths.y
    return [(paths.z[:, ray_index], across[:, ray_index]) for ray_index in range(paths.z.shape[1])]


def ray_extensions(
    paths: RayPaths, end_z: float, along: str = "y"
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Where side-view rays would go beyond their last point (on the image plane) with nothing
    there: a straight (z, y) segment per ray, on to ``end_z`` (mm); (z, x) with ``along`` "x".

    A ray blocked on the way, or already as far as ``end_z``, has none.
    """
    if paths.z.shape[0] < 2:
        return []
    across = paths.x if along == "x" else paths.y
    last_z, last_y = paths.z[-1], across[-1]
    run_z = last_z - paths.z[-2]
    reaching = np.isfinite(last_z) & np.isfinite(last_y) & np.isfinite(run_z) & (run_z > 0)
    segments = []
    for ray_index in np.flatnonzero(reaching & (last_z < end_z)):
        slope = (last_y[ray_index] - across[-2, ray_index]) / run_z[ray_index]
        end_y = last_y[ray_index] + slope * (end_z - last_z[ray_index])
        segments.append(
            (np.array([last_z[ray_index], end_z]), np.array([last_y[ray_index], end_y]))
        )
    return segments


def spot_view_half_width_um(spots: list[SpotResult], selected_spot: SpotResult) -> float:
    """Half-width (um) of the square spot plot, in which every field's spot is centred.

    The view reaches 20% beyond the spots and is never smaller than MIN_SPOT_HALF_WIDTH_UM.
    It also widens to show the selected field's Airy circle, unless that is far bigger than
    the spots: then the circle is cropped rather than shrinking the spots to a dot.
    With Gaussian light that is the equivalent Airy circle (``beam_profile.airy_scale``).
    """
    extent_um = largest_magnitude(
        *[coordinate for spot in spots for coordinate in (spot.x, spot.y)]
    )
    extent_um *= 1000.0

    half_width = max(extent_um * 1.2, MIN_SPOT_HALF_WIDTH_UM)
    airy = airy_radius(selected_spot)
    if airy is not None:
        airy *= airy_scale(selected_spot.light_fill_factor)
        half_width = max(half_width, min(airy * 1000.0 * 1.2, half_width * 3.0))
    return float(half_width)


def largest_magnitude(*arrays: np.ndarray, floor: float = 0.0) -> float:
    """The largest absolute value in the arrays, ignoring NaN, and never less than ``floor``.

    Analyses give NaN for rays or angles where no light gets through, and empty arrays when
    none does at all, so plot ranges are worked out with this rather than ``.max()``.
    """
    largest = floor
    for values in arrays:
        finite = np.abs(np.asarray(values, dtype=float))
        finite = finite[np.isfinite(finite)]
        if finite.size:
            largest = max(largest, float(finite.max()))
    return largest


def detector_fraction_text(fraction: float) -> str:
    """The share of the light on the detector for display, e.g. "42%".

    The fraction is good to about half a percent, so whole percent are shown; "<1%" and
    ">99%" stand for what would otherwise read as none or all.
    """
    if 0.0 < fraction < 0.01:
        return "<1%"
    if 0.99 < fraction < 1.0:
        return ">99%"
    return f"{100.0 * fraction:.0f}%"


def detector_outline(detector: Detector, points: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """The (x, y) of the closed outline of the detector's active area, in mm."""
    if detector.shape == DetectorShape.ROUND:
        angle = np.linspace(0.0, 2.0 * np.pi, points)
        return detector.half_width_mm * np.cos(angle), detector.half_height_mm * np.sin(angle)
    x = detector.half_width_mm * np.array([-1.0, 1.0, 1.0, -1.0, -1.0])
    y = detector.half_height_mm * np.array([-1.0, -1.0, 1.0, 1.0, -1.0])
    return x, y


def detector_view_half_width_mm(detector: Detector, light: list) -> float:
    """How far (mm) a plot of the detector reaches from the axis, in x and y.

    Far enough for the active area and the light (``analysis.DetectorLight``, per field), but
    never beyond MAX_DETECTOR_VIEW_FACTOR detector sizes, however far away light lands.
    """
    detector_reach = max(detector.half_width_mm, detector.half_height_mm)
    light_reach = largest_magnitude(*[each.x for each in light], *[each.y for each in light])
    reach = max(detector_reach, min(light_reach, MAX_DETECTOR_VIEW_FACTOR * detector_reach))
    return DETECTOR_VIEW_MARGIN * reach


def stop_warnings(state: OpticalState, stop_values: list, clipped_by: int | None) -> list[str]:
    """What is wrong with filling the stop, a sentence for each trouble (none: all well).

    Parameters
    ----------
    state : OpticalState
        The bench.
    stop_values : list
        ``FastTrace.stop_values``: None for each field that cannot fill the stop.
    clipped_by : int or None
        ``analysis.stop_clipped_by``: the element cutting the on-axis light before the stop.
    """
    warnings = [
        f"{field_name(number)} cannot fill the stop: it is launched as typed"
        for number, values in enumerate(stop_values)
        if values is None
    ]
    if clipped_by is not None:
        warnings.append(
            f"{state.elements[clipped_by].name} (element {clipped_by}) clips the light "
            "before the stop does"
        )
    return warnings


def outside_clear_warnings(state: OpticalState, lights: list[LightOutside]) -> list[str]:
    """A sentence for each lens that much light passes outside its stated clear aperture
    (``clear_aperture.light_outside``, #145), naming the worst field where there are several."""
    several = len(state.fields) > 1 and state.light_guide is None
    return [
        f"{field_name(light.worst)}: {light.text()}" if several else light.text()
        for light in lights
    ]


# What a Gaussian beam's width is measured to (``CollimationResult.width_is``), as shown after it.
WIDTH_WORDS = {
    collimation.GAUSSIAN_WIDTH: " at 1/e²",
    collimation.PARTLY_CUT: " at 1/e², partly cut",
    collimation.CUT_EDGE: " to its cut edge",
}


def collimation_text(result: CollimationResult) -> str:
    """The output for display, e.g. "collimated: 12 µrad RMS (diffraction 135), Ø5.00 mm
    (0.50x), angle -2.00x", or why there is none."""
    if result.unavailable_reason:
        return result.unavailable_reason
    state = "collimated" if result.is_collimated else "not collimated"
    text = (
        f"{state}: {result.divergence_urad:.0f} µrad RMS "
        f"(diffraction {result.diffraction_angle_urad:.0f}), "
    )
    if result.x_section is not None and result.y_section is not None:
        return text + ", ".join(_section_beam_texts(result, 2)) + _measured_to(result)
    text += f"Ø{result.output_diameter_mm:.2f} mm{_measured_to(result)}"
    if np.isfinite(result.diameter_ratio):
        text += f" ({result.diameter_ratio:.2f}x)"
    if np.isfinite(result.angular_magnification):
        text += f", angle {result.angular_magnification:.2f}x"
    return text


def _measured_to(result: CollimationResult) -> str:
    """What a Gaussian beam's width is measured to, to follow it, e.g. " at 1/e²"; "" for
    uniform light, whose width is to its edge."""
    return WIDTH_WORDS.get(result.width_is, "")


def collimation_tooltip(result: CollimationResult) -> str:
    """The status bar's tooltip for ``collimation_status_texts``."""
    return (
        "The output is collimated (below 1 mrad), so spots and other image-plane plots say "
        "little.\nShown for the selected field after the last lens: RMS divergence, with the "
        f"diffraction angle as the limit;\nbeam diameter{_measured_to(result)} (output over "
        "input); angular magnification."
    )


def collimation_status_texts(result: CollimationResult) -> list[str]:
    """The status bar's readouts of a collimated output, short enough to stand in place of
    the image-plane ones: e.g. "Collimated: 36 µrad (limit 43)", "Ø15.9 mm (3.97x)" and
    "angle -0.25x". The limit is the diffraction angle."""
    texts = [
        f"Collimated: {result.divergence_urad:.0f} µrad (limit {result.diffraction_angle_urad:.0f})"
    ]
    if result.x_section is not None and result.y_section is not None:
        return texts + _section_beam_texts(result, 1)
    diameter = f"Ø{result.output_diameter_mm:.1f} mm"
    if np.isfinite(result.diameter_ratio):
        diameter += f" ({result.diameter_ratio:.2f}x)"
    texts.append(diameter)
    if np.isfinite(result.angular_magnification):
        texts.append(f"angle {result.angular_magnification:.2f}x")
    return texts


def _section_beam_texts(result: CollimationResult, decimals: int) -> list[str]:
    """A cylindrical design's output beam in each section (#365): its width along x and along
    y, each with its ratio to the input, and each's angular magnification, e.g. "x 8.0 mm
    (2.00x), y 4.0 mm (1.00x)" and "angle x -0.50x, y 1.00x". Only for a result that has
    both sections."""
    assert result.x_section is not None and result.y_section is not None
    widths = []
    for name, section in (("x", result.x_section), ("y", result.y_section)):
        width = f"{name} {section.output_width_mm:.{decimals}f} mm"
        if np.isfinite(section.width_ratio):
            width += f" ({section.width_ratio:.2f}x)"
        widths.append(width)
    texts = [", ".join(widths)]
    magnifications = (
        result.x_section.angular_magnification,
        result.y_section.angular_magnification,
    )
    if all(np.isfinite(each) for each in magnifications):
        texts.append(f"angle x {magnifications[0]:.2f}x, y {magnifications[1]:.2f}x")
    return texts


def footprint_view_half_width_mm(result: FootprintResult, detector: Detector | None) -> float:
    """How far (mm) a plot of the footprint reaches from the axis, in x and y: far enough for
    all the light, and for the detector if there is one."""
    spots = [*result.field_spots, *result.scan_spots]
    reach = largest_magnitude(
        *[spot.position_x for spot in spots],
        *[spot.position_y for spot in spots],
        result.grid_chief_ray_points,
    )
    if detector is not None:
        reach = max(reach, detector.half_width_mm, detector.half_height_mm)
    return DETECTOR_VIEW_MARGIN * (reach or 1.0)  # no light and no detector: any range will do


def footprint_view_ranges_mm(
    result: FootprintResult, detector: Detector | None
) -> tuple[tuple[float, float], tuple[float, float]]:
    """The x and y ranges (mm) of a face-on plot of the footprint: just around the grid, the
    spots and the detector, with a small margin, so that the field fills the plot (#345: the
    square range of ``footprint_view_half_width_mm`` left a fifth of a small window empty).
    The plot keeps x and y to one scale, so it widens one of them to fit its shape."""
    spots = [*result.field_spots, *result.scan_spots]
    xs = [result.grid_chief_ray_points[..., 0].ravel(), *[s.position_x for s in spots]]
    ys = [result.grid_chief_ray_points[..., 1].ravel(), *[s.position_y for s in spots]]
    if detector is not None:
        xs.append(np.array([-detector.half_width_mm, detector.half_width_mm]))
        ys.append(np.array([-detector.half_height_mm, detector.half_height_mm]))
    ranges = []
    for values in (xs, ys):
        joined = np.concatenate([np.ravel(v) for v in values]) if values else np.empty(0)
        joined = joined[np.isfinite(joined)]
        if joined.size == 0:
            ranges.append((-1.0, 1.0))  # no light and no detector: any range will do
            continue
        low, high = float(joined.min()), float(joined.max())
        margin = FOOTPRINT_VIEW_MARGIN * max(high - low, 1e-3)
        ranges.append((low - margin, high + margin))
    return ranges[0], ranges[1]


def field_of_view_sizes_mm(result: FootprintResult) -> list[float]:
    """The field of view's x and y sizes (mm) for display: 0 for a size that is only rounding,
    as of light that lands on one point at every angle. NaN where blocked."""
    sizes = [result.field_of_view_x_mm, result.field_of_view_y_mm]
    # Of the larger side, and never less than a picometre, for when both are rounding
    largest = max((size for size in sizes if np.isfinite(size)), default=0.0)
    rounding_mm = ZERO_TO_ROUNDING * max(largest, 1.0)
    return [0.0 if abs(size) < rounding_mm else size for size in sizes]


def field_of_view_size_texts(result: FootprintResult) -> tuple[str, str]:
    """``field_of_view_sizes_mm`` in words, 3 significant figures: a size that is NaN is
    "blocked", or "not scanned" where a single scanner scans only the other direction."""
    sizes = field_of_view_sizes_mm(result)
    missing = "blocked"
    if np.isfinite(sizes).any() and not np.isfinite(sizes).all():
        missing = "blocked" if result.grid_angles_deg.size else "not scanned"
    x, y = (f"{size:.3g}" if np.isfinite(size) else missing for size in sizes)
    return x, y


def field_of_view_out_deg(distortions: list[DistortionResult]) -> tuple[float, float] | None:
    """The field of view (x, y) of light that leaves parallel, as the full angles (degrees) its
    chief rays leave over: every field of a scan relay lands on one point of the back aperture,
    so mm there say nothing. None for light with an image, or where a side is blocked."""
    for result in distortions:
        if not (result.has_grid and result.output_angles):
            continue
        middle_row, middle_column = (size // 2 for size in result.image_x.shape)
        sizes = []
        for slopes in (result.image_x, result.image_y):
            # Along the grid's two middle lines: which of them runs along x depends on the scanners
            lines = (slopes[middle_row, :], slopes[:, middle_column])
            if not all(np.isfinite(line[[0, -1]]).all() for line in lines):
                return None
            out_deg = [np.degrees(np.arctan(line[np.isfinite(line)])) for line in lines]
            sizes.append(max(float(np.ptp(line)) for line in out_deg))
        return sizes[0], sizes[1]
    return None


def _angles_in_text(distortions: list[DistortionResult]) -> str:
    """The angles in (x, y) that ``field_of_view_out_deg`` is over, e.g. "±5°", or "±5 × ±3°" where
    the two differ: those of the grid's sides, which for beams that are not scanned are not the
    largest angle of the design (its corners have that)."""
    grid = next(each for each in distortions if each.has_grid and each.output_angles)
    half_deg = [0.5 * float(np.ptp(angles)) for angles in (grid.object_x, grid.object_y)]
    texts = [f"±{half:.3g}" for half in half_deg if half > ZERO_TO_ROUNDING]
    return " × ".join(texts if len(set(texts)) > 1 else texts[:1]) + "°"


def field_of_view_heading(result: FootprintResult, distortions: list[DistortionResult]) -> str:
    """The size of the field of view, short enough to stand beside the plot's name:
    "3.59 × 3.65 mm, ±4°", or for light that leaves parallel the angles it leaves over,
    "3.3 × 3.3° out, ±5° in". "" where there is no size to give."""
    if result.unavailable_reason:
        return ""
    scanned = f"±{result.max_angle_deg:.3g}°"
    out_deg = field_of_view_out_deg(distortions)
    if out_deg is not None:
        angles_in = _angles_in_text(distortions)
        return f"{out_deg[0]:.3g} × {out_deg[1]:.3g}° out, {angles_in} in"
    sizes = field_of_view_sizes_mm(result)
    if not np.isfinite(sizes).all() or not any(sizes):
        return ""
    return f"{sizes[0]:.3g} × {sizes[1]:.3g} mm, {scanned}"


def field_of_view_title(result: FootprintResult, distortions: list[DistortionResult]) -> str:
    """The field of view tab's title in one short line, to fit a narrow pane (#345): the largest
    distortion by each rule given, e.g. "Distortion -2.43% f-tan θ, -1.62% f-θ"; where one has no
    plain value (none to show, or measured on output angles) its own title, ``distortion_title``.
    A field of view blocked at an end, or not available, is said as ``field_of_view_text`` says
    it; otherwise its size is beside the plot's name (``field_of_view_heading``)."""
    parts = [] if field_of_view_heading(result, distortions) else [field_of_view_text(result)]
    if not distortions:
        return parts[0] if parts else ""
    plain = all(
        d.has_grid and not d.output_angles and np.isfinite(d.max_distortion_percent)
        for d in distortions
    )
    if not plain:
        reason = distortion_title(distortions[0])
        if not result.unavailable_reason and not any(field_of_view_sizes_mm(result)):
            return reason  # with no size, it says already that all angles land on one point
        return " · ".join([*parts, reason])
    values = []
    for result_of_rule in distortions:
        value = f"{round(result_of_rule.max_distortion_percent, 2) + 0.0:+.2f}%"
        if result_of_rule.is_angle_field:
            value += f" {MAPPING_NAMES[result_of_rule.mapping]}"
        values.append(value)
    return " · ".join([*parts, f"Distortion {', '.join(values)}"])


def field_of_view_text(result: FootprintResult) -> str:
    """The field of view for display, e.g. "x 3.49, y 3.49 mm over ±2 deg", or why there
    is none. A direction whose chief ray is blocked at an end says so, as does one that no
    scanner scans (``field_of_view_size_texts``)."""
    if result.unavailable_reason:
        return result.unavailable_reason
    angles = f"±{result.max_angle_deg:.4g} deg"
    sizes = field_of_view_sizes_mm(result)
    if not np.isfinite(sizes).any():
        return f"chief ray blocked within {angles}"
    if not any(sizes):
        return f"every angle of {angles} lands on one point"
    x, y = field_of_view_size_texts(result)
    return f"x {x}, y {y} mm over {angles}"


def back_aperture_text(result: BackApertureResult, with_name: bool = True) -> str:
    """The plane looked at and how far the beam moves on it, e.g. "Paraxial f=+16 mm: beam
    centre moves up to 0.12 mm over ±5 deg", or why there is nothing to say."""
    if result.unavailable_reason:
        return result.unavailable_reason
    name = f"{result.element_name}: " if with_name else ""
    angles = f"±{result.angles_deg[-1]:.4g} deg"
    if not np.isfinite(result.max_walk_mm):
        return f"{name}the beam is lost within {angles}"
    walk = round(result.max_walk_mm, 3) + 0.0
    return f"{name}beam centre moves up to {walk:g} mm over {angles}"


def power_curves(result: BackApertureResult) -> list[tuple[str, np.ndarray, str, bool]]:
    """The curves of the power plot, against ``power_angles_deg``: (name, values in percent,
    colour, dashed). With the share of the laser off the scanners known, that and how much
    of the laser is in the back aperture; without it, the share of the beam's light there."""
    curves = []
    from_mirror = result.mirror_share
    if from_mirror.size:
        curves.append((result.mirror_name, 100.0 * from_mirror, palette.MIRROR, True))
    if result.scan_footprints:
        there = "reaching" if result.radius_mm is None else "inside"
        launched = result.share_of_launched
        inside = result.share_inside * (launched if launched.size else 1.0)
        name = f"{there} the back aperture"
        curves.append((name, 100.0 * inside, palette.BACK_APERTURE, False))
    return curves


def power_angles_deg(result: BackApertureResult) -> np.ndarray:
    """The scan angles of ``power_curves``."""
    return result.angles_deg if result.scan_footprints else result.mirror_angles_deg


def power_axis_label(result: BackApertureResult) -> str:
    """What the percentages of ``power_curves`` are shares of."""
    return "% of the laser's power" if result.mirror_share.size else "% of the beam's light"


def power_text(result: BackApertureResult) -> str:
    """The power plot's numbers in a line, from end to end of the scan, e.g. "off the mirror:
    88% to 84%", or why there are none."""
    curves = power_curves(result)
    if not curves:
        return result.unavailable_reason
    angles = power_angles_deg(result)
    parts = [
        f"{name}: {values[0]:.1f}% at {angles[0]:+.4g} deg, "
        f"{values[angles.size // 2]:.1f}% at 0, {values[-1]:.1f}% at {angles[-1]:+.4g} deg"
        for name, values, _colour, _dashed in curves
    ]
    return "; ".join(parts)


def beam_profile_text(state: OpticalState) -> str:
    """The beam profile in words, "" for uniform light, which needs no saying."""
    if not is_gaussian(state):
        return ""
    edge = "the beam's width"
    if state.light_guide is not None:
        edge = f"the light guide's NA ({state.light_guide.numerical_aperture:g})"
    if filled_stop(state) is not None:
        fraction = state.stop_fill_fraction
        edge = "the stop" if fraction == 1.0 else f"{fraction:.0%} of the stop's radius"
    fill_factor = state.gaussian_fill_factor if fill_factor_applies(state) else 1.0
    return f"Gaussian, 1/e² diameter {fill_factor:g} × {edge}"


def back_aperture_view_half_width_mm(result: BackApertureResult) -> float:
    """How far (mm) a plot of the back aperture reaches from the axis: far enough for the
    fields' footprints and the aperture's outline."""
    footprints = result.field_footprints
    reach = largest_magnitude(
        *[each.x for each in footprints],
        *[each.y for each in footprints],
        *[each.rim_x for each in footprints],
        *[each.rim_y for each in footprints],
        floor=result.radius_mm or 0.0,
    )
    return DETECTOR_VIEW_MARGIN * (reach or 1.0)


def circle_outline(radius_mm: float, points: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """The (x, y) of a closed circle about the axis."""
    angle = np.linspace(0.0, 2.0 * np.pi, points)
    return radius_mm * np.cos(angle), radius_mm * np.sin(angle)


def opening_outline(
    radius_mm: float, rectangle_half_sides_mm: tuple[float, float] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The (x, y) of a clear opening's closed outline: a rectangular lens's or aperture's
    rectangle (#365, #23) if it has one, else a circle of this radius."""
    if rectangle_half_sides_mm is None:
        return circle_outline(radius_mm)
    half_width, half_height = rectangle_half_sides_mm
    return (
        np.array([-half_width, half_width, half_width, -half_width, -half_width]),
        np.array([-half_height, -half_height, half_height, half_height, -half_height]),
    )


def unaimable_sweep_text(angles_deg: list[float]) -> str:
    """The warning for the angles of a sweep that could not fill the stop ("" if none)."""
    if not angles_deg:
        return ""
    angles = ", ".join(f"{angle:+.4g}" for angle in angles_deg)
    return f"Cannot fill the stop at {angles} deg: launched as typed there"


def source_caption(state: OpticalState) -> str:
    """The side view's caption for the source plane: "light guide" for one (#330), "object"
    for another finite object, else "source"."""
    if state.light_guide is not None:
        return "light guide"
    if state.has_finite_object:
        return "object"
    return "source"


def field_position_text(light: AnyField) -> str:
    """Where a field is, for plot titles: "+2.5 deg" for a beam, "y = +0.50 mm" for a point.

    A beam that leans in x too gives both angles, e.g. "x = -1.9, y = +8.0 deg".

    An object point off the y axis gives both heights, e.g. "x = +0.30, y = -0.20 mm".

    A scan position gives the angle of each scanning mirror, in the order the light meets them,
    e.g. "scan -8, +4 deg": the beam itself, in front of them, is the same for all.
    """
    if light.scan_angles_deg:
        angles = ", ".join(f"{angle:+.3g}" if angle else "0" for angle in light.scan_angles_deg)
        return f"scan {angles} deg"
    if isinstance(light, BeamField):
        if light.angle_x_deg != 0.0:
            return f"x = {light.angle_x_deg:+.1f}, y = {light.angle_deg:+.1f} deg"
        return f"{light.angle_deg:+.1f} deg"
    if light.height_x_mm == 0.0:
        return f"y = {light.height_y_mm:+.2f} mm"
    return f"x = {light.height_x_mm:+.2f}, y = {light.height_y_mm:+.2f} mm"


def position_text(state: OpticalState, light: AnyField) -> str:
    """Where a field of a bench is: for a scan position its angles as its name gives them
    (``field_names.scan_position_text``), "x=-10.00°, y=0.00°"; else ``field_position_text``."""
    return scan_position_text(state, light) or field_position_text(light)


def magnification_text(magnification: float) -> str:
    """The paraxial magnification for display, e.g. "M=-20.00x", or "M=-" if it has none."""
    if not np.isfinite(magnification):
        return "M=-"
    return f"M={magnification:.2f}x"


def image_point_text(image_x_mm: float, image_y_mm: float) -> str:
    """Where a chief ray meets the image plane, e.g. "image y=-10.000 mm".

    Both coordinates are given if x is not zero, and "image: chief ray blocked" if the ray
    does not get there (NaN).
    """
    if not (np.isfinite(image_x_mm) and np.isfinite(image_y_mm)):
        return "image: chief ray blocked"
    if abs(image_x_mm) < 5e-4:  # shows as 0.000
        return f"image y={image_y_mm:.3f} mm"
    return f"image x={image_x_mm:.3f}, y={image_y_mm:.3f} mm"


def rms_radius_text(spot: SpotResult, micrometre_symbol: str = "µm") -> str:
    """The spot's RMS radius for display, e.g. "1.23 um", or "no light" if no ray arrives."""
    if not spot.has_light:
        return "no light"
    return f"{spot.rms_radius * 1000:.2f} {micrometre_symbol}"


def focal_length_text(focal_length_mm: float, decimals: int = 1) -> str:
    """A focal length for display, e.g. "50.0 mm"; "∞" for an afocal system."""
    if np.isinf(focal_length_mm):
        return "∞"
    return f"{focal_length_mm:.{decimals}f} mm"


# One short line: the full explanation (how it compares with Zemax) is in the user docs and in
# the `SystemSummary.f_number` docstring in `raycrafter/analysis_methods.py`.
F_NUMBER_HELP = (
    "f-number of the light that gets through every lens; see the docs for how it compares "
    "with Zemax"
)


def f_number_text(result: FNumberResult) -> str:
    """The f-number for display, e.g. "f/4.0", noting when a lens rim cuts the beam.

    When the beam is clipped the f-number is based on the part that gets through, so the
    text says so, e.g. "f/1.9 (beam clipped to 10.8 mm)".
    """
    if not np.isfinite(result.f_number):
        return "f/- (no light)"
    text = f"f/{result.f_number:.1f}"
    if result.beam_is_clipped:
        text += f" (beam clipped to {result.transmitted_beam_diameter:.1f} mm)"
    return text


def grid_polylines(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every row and column of a grid of points, as one line broken by NaN between them.

    Parameters
    ----------
    x, y : numpy.ndarray
        The points' coordinates, each of shape (rows, columns).

    Returns
    -------
    tuple of numpy.ndarray
        x and y along the line; drawing code should leave gaps at NaN (which also leaves out
        missing points).
    """
    lines = []
    for coordinate in (x, y):
        pieces = []
        for line in (*coordinate, *coordinate.T):
            pieces += [line, [np.nan]]
        lines.append(np.concatenate(pieces) if pieces else np.empty(0))
    return lines[0], lines[1]


def distortion_title(result: DistortionResult) -> str:
    """The grid plot's title: the largest distortion, or why there is none to show."""
    if not result.has_grid:
        return result.unavailable_reason
    largest = result.max_distortion_percent
    if not np.isfinite(largest):
        return "No image: light blocked"
    # "+ 0.0" turns a rounded -0.000 into 0.000.
    title = f"Max distortion {round(largest, 3) + 0.0:+.3f}%"
    if result.is_angle_field:
        measured_on = ""
        if result.output_angles:
            # Zemax's rule: the tangent of the leaving angle against m times the field angle.
            measured_on = (
                ", output tan θ vs m·θ" if result.mapping == "f-theta" else ", output angles"
            )
        title += f" ({MAPPING_NAMES[result.mapping]}{measured_on})"
    elif result.output_angles:
        title += " (output angles)"
    if result.blocked_point_count:
        title += " (some points blocked)"
    return title


def focus_entry_labels(state: OpticalState, groups: list[tuple[int, ...]]) -> list[str]:
    """A label for each of ``focal_rays.focus_groups``: where its fields are, e.g.
    "+2.0 deg", and where entries share that, what tells them apart."""
    lights = [state.fields[group[0]] for group in groups]
    labels = [position_text(state, light) for light in lights]
    details = (
        ("diameter_mm", "Ø{:g} mm"),
        ("vergence_dioptres", "{:+g} D"),
        ("offset_mm", "offset {:+g} mm"),
        ("numerical_aperture", "NA {:g}"),
    )
    for position in set(labels):
        alike = [number for number, label in enumerate(labels) if label == position]
        if len(alike) < 2:
            continue
        for name, pattern in details:
            values = [getattr(lights[number], name, None) for number in alike]
            if len(set(values)) > 1:
                for number, value in zip(alike, values):
                    labels[number] += f", {pattern.format(value)}"
    # Whatever still reads alike (angles that round to the same) is told apart by number.
    return [
        f"{label} (field {group[0]})" if labels.count(label) > 1 else label
        for label, group in zip(labels, groups)
    ]


def ray_line_segments(
    z_range_mm: tuple[float, float], rays: WavelengthRays
) -> tuple[np.ndarray, np.ndarray]:
    """The z and y of one wavelength's fan through focus as one line, broken by NaN between
    the rays."""
    count = rays.start_y_um.size
    gaps = np.full(count, np.nan)
    z = np.column_stack(
        [np.full(count, z_range_mm[0]), np.full(count, z_range_mm[1]), gaps]
    ).ravel()
    y = np.column_stack([rays.start_y_um, rays.end_y_um, gaps]).ravel()
    return z, y


def distortion_limit_percent(result: DistortionResult) -> float:
    """Half-width (%) of the zero-centred plot of distortion against height or angle."""
    curves = [result.height_distortion_percent, result.f_tan_percent, result.f_theta_percent]
    return largest_magnitude(*curves, floor=MIN_DISTORTION_LIMIT_PERCENT) * 1.1


def distortion_current_value(state: OpticalState) -> float:
    """Where the selected field is on the distortion curve: an object point's height (mm),
    or the size of a beam's angle (degrees)."""
    if state.has_finite_object:
        return field_height_mm(state.selected_field)
    return abs(chief_ray_angle_deg(state, state.selected_field))


def ray_fan_limit_um(largest_error_mm: float) -> float:
    """Half-height (um) of the zero-centred ray fan plot.

    The range is fixed about zero so that a perfect system shows as a flat line rather than
    a zoomed-in plot of numerical noise.
    """
    return max(largest_error_mm * 1000.0 * 1.15, 1.0)


# An optical path difference below this (waves) is rounding: a path of 10 m is 2e7 waves, known to
# some 1e-9 of a wave.
ROUNDING_WAVES = 1e-6
LEAST_OPD_LIMIT_WAVES = 0.01  # so a perfect system is not zoomed into noise


def without_rounding_waves(waves: float) -> float:
    """An optical path difference for display: 0 where it is only rounding (NaN stays)."""
    return 0.0 if abs(waves) < ROUNDING_WAVES else waves


def opd_fan_limit_waves(largest_waves: float) -> float:
    """Half-height (waves) of the zero-centred OPD fan plot, as ``ray_fan_limit_um``."""
    return max(1.15 * largest_waves, LEAST_OPD_LIMIT_WAVES)


FIELD_CURVATURE_PADDING = 1.2  # the axis reaches 20% beyond the largest shift
FIELD_CURVATURE_MIN_HALF_SPAN_UM = 5.0  # so a perfect system is not zoomed into noise


def field_curvature_axis(largest_shift_mm: float) -> tuple[float, str, float]:
    """The unit and half-range for the field curvature plot's focus shift axis.

    Returns ``(scale, unit, half_range)``: multiply the shifts in mm by ``scale`` to plot them in
    ``unit``, and show ``-half_range`` to ``half_range``. Shifts below 1 mm are shown in um, so
    that a well corrected design's curves are readable, and larger ones in mm. The range is
    symmetric about zero, 20% beyond the data, and never narrower than +-5 um.
    """
    if largest_shift_mm < 1.0:
        scale, unit, floor = 1000.0, "µm", FIELD_CURVATURE_MIN_HALF_SPAN_UM
    else:
        scale, unit, floor = 1.0, "mm", 0.0  # the padded data is already wider than 5 um
    return scale, unit, max(largest_shift_mm * scale * FIELD_CURVATURE_PADDING, floor)


def percent_text(fraction: float) -> str:
    """A share of the light as readouts show it, e.g. "84.1%"; "-" if there is none."""
    return "-" if not np.isfinite(fraction) else f"{percent_of(fraction):.1f}%"


def share_with_error_text(fraction: float, standard_error: float = math.nan) -> str:
    """A share in percent with its standard error if known, to as many decimals as the error
    justifies, e.g. "1.54 ± 0.02%"; "-" for none."""
    if not math.isfinite(fraction):
        return "-"
    percent = 100.0 * fraction
    if math.isfinite(standard_error) and standard_error > 0.0:
        error = 100.0 * standard_error
        decimals = min(3, max(0, -math.floor(math.log10(error))))  # one figure of error
        return f"{percent:.{decimals}f} ± {error:.{decimals}f}%"
    return f"{percent:.{2 if percent < 10.0 else 1}f}%"


def gdd_text(gdd_fs2: float) -> str:
    """A group delay dispersion as readouts show it, e.g. "3,350 fs²"; "-" if there is none."""
    return "-" if not np.isfinite(gdd_fs2) else f"{gdd_fs2:,.0f} fs²"


def vignetting_curves(result: VignettingResult) -> list[tuple[str, np.ndarray, str, bool]]:
    """The curves of the vignetting plot, against ``result.angles_deg``: (name, values in
    percent, colour, dashed). The share transmitted, the relative illumination if there is
    one, then the share lost at each thing that stops light."""
    curves = [("transmitted", 100.0 * result.transmitted, palette.TRANSMITTED, False)]
    if np.isfinite(result.relative_illumination).any():
        curves.append(
            (
                "relative illumination",
                100.0 * result.relative_illumination,
                palette.ILLUMINATION,
                True,
            )
        )
    for number, blocker in enumerate(result.blockers):
        colour = palette.LOSS_COLOURS[number % len(palette.LOSS_COLOURS)]
        curves.append((f"lost: {blocker.name}", 100.0 * blocker.fraction, colour, False))
    return curves


def vignetting_text(result: VignettingResult) -> str:
    """What happens at the largest angle, in a line: e.g. "At 10 deg: 41% transmitted,
    59% lost at LA1708 (element 1)"."""
    if result.unavailable_reason:
        return result.unavailable_reason
    parts = [f"{percent_text(result.transmitted[-1])} transmitted"]
    parts += [f"{percent_text(share)} lost at {name}" for name, share in result.blocked_at(-1)]
    illumination = result.relative_illumination[-1]
    if np.isfinite(illumination):
        parts.append(f"relative illumination {percent_text(illumination)}")
    return f"At {result.angles_deg[-1]:.4g} deg: " + ", ".join(parts)


def vignetting_notes(result: VignettingResult) -> list[str]:
    """What the vignetting plot's numbers assume or lack."""
    notes = []
    if result.of_scanned_beam and np.isfinite(result.relative_illumination).any():
        notes.append("Relative illumination: the beam as it is set, scanned at an even rate")
    elif np.isfinite(result.relative_illumination).any():
        stop = f"{result.stop_name} as the stop"
        if not result.stop_chosen:
            stop += f" (no stop is chosen, so the {result.stop_stand_in} stands in)"
        notes.append(f"Relative illumination: an evenly bright scene, with {stop}")
    if result.illumination_note:
        notes.append(result.illumination_note)
    for light in result.outside_clear:
        notes.append(f"At {result.angles_deg[light.worst]:.4g} deg: {light.text()}")
    warning = unaimable_sweep_text(result.unaimable_angles_deg)
    if warning:
        notes.append(warning)
    return notes


def strehl_text(strehl: float, bound: float = math.nan) -> str:
    """A Strehl ratio as readouts show it; where only a ``bound`` on it is known (too
    aberrated to work it out, #551), e.g. "≈ 0 (< 0.01)"; "-" where there is neither."""
    if np.isfinite(bound):
        return bound_text(bound)
    return f"{strehl:.3f}" if np.isfinite(strehl) else "-"


def psf_text(result: PsfResult) -> str:
    """The PSF's numbers in a line, e.g. "Strehl 0.912   RMS wavefront 0.048 waves"; with no
    PSF, why not, and the Strehl ratio's bound if there is one."""
    if result.unavailable_reason:
        if is_known(result.strehl_bound):
            return (
                f"{result.unavailable_reason}. Strehl "
                f"{strehl_text(result.strehl, result.strehl_bound)}   RMS wavefront "
                f"{result.rms_wavefront_waves:.3f} waves"
            )
        return result.unavailable_reason
    if result.far_field is not None:  # light that leaves parallel: angles (#596)
        return far_field_text(result)
    return (
        f"Strehl {strehl_text(result.strehl, result.strehl_bound)}{refocused_text(result)}   "
        f"RMS wavefront {result.rms_wavefront_waves:.3f} waves   "
        f"{airy_name(result.airy_note)} {result.airy_radius_um:.2f} µm"
    )


def colour_spot_text(result: PolychromaticSpotResult) -> str:
    """The combined spot's numbers in a line, e.g. "Combined RMS radius 2.90 um, lateral
    colour 0.64 um"."""
    if result.unavailable_reason:
        return result.unavailable_reason
    text = f"Combined RMS radius {result.rms_radius_um:.2f} µm"
    if len(result.wavelengths) > 1:
        text += f", lateral colour {result.lateral_colour_um:.2f} µm"
    return text


def focal_shift_text(result: FocalShiftResult) -> str:
    """How far apart the design's wavelengths focus, e.g. "Foci 0.105 mm apart"."""
    if result.unavailable_reason:
        return result.unavailable_reason
    if not np.isfinite(result.spread_mm):
        return "Focus shift against wavelength"
    return f"Foci {result.spread_mm:.3f} mm apart"


def psf_levels(intensity: np.ndarray, logarithmic: bool) -> tuple[np.ndarray, float, float]:
    """The PSF as it is shown: the values, and those drawn darkest and brightest. Linear, from
    0 to the brightest point; or the base-10 logarithm relative to it, over PSF_LOG_DECADES."""
    peak = float(intensity.max(initial=0.0)) or 1.0
    if not logarithmic:
        return intensity, 0.0, peak
    floor = 10.0**-PSF_LOG_DECADES
    return np.log10(np.maximum(intensity / peak, floor)), -PSF_LOG_DECADES, 0.0
