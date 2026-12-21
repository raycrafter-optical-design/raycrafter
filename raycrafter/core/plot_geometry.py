"""Geometry for drawing the bench, shared by the GUI and the HTML report.

These functions turn model data into plain arrays to draw (lens outlines, rays, plot
ranges). They know nothing about Qt or matplotlib, so both front ends draw the same
picture.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from raycrafter import palette
from raycrafter.core import obstructions
from raycrafter.core.analysis import FNumberResult, RayPaths, SpotResult, airy_radius
from raycrafter.core.back_aperture import has_no_size
from raycrafter.core.beam_profile import (
    airy_name,
    is_gaussian,
)
from raycrafter.core.box_shells import box_shell
from raycrafter.core.collimation import CollimationResult
from raycrafter.core.cylinders import power_axis, side_section
from raycrafter.core.distortion import DistortionResult
from raycrafter.core.field_sweep import BackApertureResult, FootprintResult
from raycrafter.core.fields import chief_ray_angle_deg, field_height_mm
from raycrafter.core.focal_rays import WavelengthRays
from raycrafter.core.fold_mirrors import (
    face_profile_mm,
    is_mirror_hole,
    rim_points,
    swing_rims,
)
from raycrafter.core.gaps import SOURCE_GAP_INDEX, facing_surface
from raycrafter.core.materials import (
    CARGILLE_FF,
    CARGILLE_LDF,
    GLYCEROL,
    ISO_OIL,
    WATER,
)
from raycrafter.core.overlays import Annotations
from raycrafter.core.plate_tilt import plate_section
from raycrafter.core.polychromatic import FocalShiftResult, PolychromaticSpotResult
from raycrafter.core.prescription import (
    face_sag,
    glass_elements,
    surface_sag,
    surfaces_in_air,
)
from raycrafter.core.scan_mirror import scan_angles_deg, side_outline
from raycrafter.core.state import (
    AXIS_START_Z,
    AnyElement,
    AnyField,
    BeamField,
    Detector,
    DetectorShape,
    MirrorShape,
    OpticalState,
    PlacedAperture,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)
from raycrafter.core.stop import filled_stop
from raycrafter.core.vignetting import VignettingResult
from raycrafter.core.wavefront_results import PsfResult
from raycrafter.lenscatalog import whitebox
from raycrafter.lenscatalog.vendors import vendor_code

DEFAULT_AXIS_Z_RANGE = (AXIS_START_Z, 450.0)  # mm of optical axis shown for a design that fits
DEFAULT_AXIS_Y_RANGE = (-32.0, 32.0)  # mm either side of the axis shown for a design that fits
IMAGE_EDGE_GAP_MM = 5.0  # the image plane is kept at least this far inside the right edge
AXIS_Z_ROOM_FRACTION = 0.1  # a design too long for the default is shown with 10% spare axis
CLOSE_Z_ROOM_FRACTION = 0.05  # spare axis of a closely fitted view: room for the image caption
AXIS_Y_ROOM_FRACTION = 0.15  # space above the tallest lens, as a fraction of its semi-aperture
APERTURE_MIN_BLADE_MM = 5.0  # an aperture's blades are drawn at least this long
APERTURE_BLADE_FRACTION = 0.25  # ... or this fraction of the opening's radius
MIN_SPOT_HALF_WIDTH_UM = 5.0  # the spot plot never zooms in beyond +/-5 um
PSF_LOG_DECADES = 4.0  # how far below its peak the logarithmic PSF picture reaches
# The distortion curve never zooms in beyond this, so a perfect system shows a line on zero
# rather than numerical noise.
MIN_DISTORTION_LIMIT_PERCENT = 0.1
MAPPING_NAMES = {"f-tan": "f-tan θ", "f-theta": "f-θ"}  # the ideal rules for beams

DETECTOR_VIEW_MARGIN = 1.15  # a detector plot reaches this far beyond what it must hold
FOOTPRINT_VIEW_MARGIN = 0.04  # of its span, around what the field of view plot must hold
MAX_DETECTOR_VIEW_FACTOR = 3.0  # but no further than this many detector sizes


# How far from the axis (mm) a back aperture with no size is drawn, whatever the beams do.
NO_SIZE_PLANE_HALF_HEIGHT_MM = 15.0


def axis_ranges(
    state: OpticalState,
    close_z: bool = False,
    reach_z: float | None = None,
    incoming: Sequence[AnyElement] = (),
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

    tallest_semi_aperture = max((lens.semi_aperture for lens in lenses), default=0.0)
    for element in incoming:
        if isinstance(element, PlacedMirror):
            height_mm = float(np.abs(mirror_outline_mm(element)[1]).max())
            tallest_semi_aperture = max(tallest_semi_aperture, height_mm)
    for lens in lenses:  # a black box's housing is wider than its optics
        if (shell := box_shell(lens)) is not None:
            tallest_semi_aperture = max(tallest_semi_aperture, shell.radius_mm)
    if state.detector is not None:
        tallest_semi_aperture = max(tallest_semi_aperture, state.detector.half_height_mm)
    for _z, outline_y, _faint in scan_mirror_outlines(state):
        tallest_semi_aperture = max(tallest_semi_aperture, float(np.abs(outline_y).max()))
    for _outline_z, outline_y in mirror_outlines:
        tallest_semi_aperture = max(tallest_semi_aperture, float(np.abs(outline_y).max()))
    for element in elements:
        if isinstance(element, PlacedObstruction) and element.has_body:
            lowest, highest = obstructions.y_extent_mm(element)
            tallest_semi_aperture = max(tallest_semi_aperture, abs(lowest), abs(highest))
    y_half_height = max(
        DEFAULT_AXIS_Y_RANGE[1], tallest_semi_aperture * (1.0 + AXIS_Y_ROOM_FRACTION)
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
    standing in for none chosen is "stop (first lens)". The diagram's own "stop" tag names a
    chosen stop, so it gets no label of its own unless a pupil shares it.
    """
    planes = {plane.kind: plane for plane in annotations.planes if plane.radius_mm is not None}
    stop = planes.get("stop")
    stop_name = "stop" if annotations.stop_chosen else "stop (first lens)"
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


def principal_plane_half_height_mm(state: OpticalState) -> float:
    """How far from the axis (mm) a principal plane is drawn: as tall as the tallest lens."""
    return max((lens.semi_aperture for lens in state.lenses), default=10.0)


@dataclass(frozen=True)
class LensOutline:
    """How a lens with glass in it is drawn in the side view, each part as (z, y) arrays.

    Attributes
    ----------
    bodies : list of (numpy.ndarray, numpy.ndarray)
        Closed shapes to fill as glass.
    lines : list of (numpy.ndarray, numpy.ndarray)
        Lines to draw: the surfaces, the edges, and the blades of any opening in air.
    faint_lines : list of (numpy.ndarray, numpy.ndarray)
        Lines to draw faint (dashed): what is behind the plane of the view, such as the far
        rims of a plate tilted across it (``plate_tilt.plate_section``).
    """

    bodies: list[tuple[np.ndarray, np.ndarray]]
    lines: list[tuple[np.ndarray, np.ndarray]]
    faint_lines: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)


def lens_outline(lens: PlacedLens, point_count: int = 60) -> LensOutline:
    """The shapes that draw a lens, in its current position and orientation.

    A lens whose surfaces all have the lens's clear aperture is one body, from its first
    surface to its last, with every surface drawn across it. Where surfaces have their own
    (a complete design, #146), each glass element is a body of its own, its narrower face
    flat out to the wider one's rim, and a surface in air is drawn as the blades about its
    opening. A cylindrical or rectangular lens is drawn as its y-z section
    (``cylinders.side_section``, #365), a tilted flat plate as ``plate_tilt.plate_section``.

    Parameters
    ----------
    lens : PlacedLens
        A lens with surfaces (not a paraxial one).
    point_count : int
        How many points each surface is drawn with.
    """
    if lens.is_objective:
        return _objective_outline(lens)
    if lens.is_black_box:
        # What is inside is not known: the body is drawn as a box that narrows towards its
        # output side (the focus or the sample, as an objective does), so that which way round
        # it faces can be seen (#299); with the blades of the stop on its input plane where its
        # vendor's file has one (#294)
        box = _box_body_outline(lens)
        stop = whitebox.input_stop(lens.black_box)
        if stop is not None and stop.radius_mm < lens.semi_aperture:
            # The input plane is behind the front of the body, or turned round (#299) behind
            # its far end: the same distance from the end the light arrives at the other way
            behind_mm = (
                lens.thickness - stop.behind_front_mm if lens.flipped else stop.behind_front_mm
            )
            blade_z = np.full(2, lens.z + behind_mm)
            for side in (1.0, -1.0):
                box.lines.append((blade_z, side * np.array([stop.radius_mm, lens.semi_aperture])))
        return box
    if lens.is_tilted:  # a flat plate (#425): cut through its centre, its far rims faint
        section = plate_section(lens, point_count)
        return LensOutline([section.body], [section.body, *section.near_rims], section.far_rims)
    lens = side_section(lens)
    if all(surface.semi_aperture_mm is None for surface in lens.surfaces):
        return _single_body_outline(lens, point_count)

    surfaces = lens.surfaces_in_use()
    bodies, lines = [], []
    for element in glass_elements(surfaces, lens.semi_aperture):
        outer_mm = element.outer_radius_mm
        corners = [element.front_semi_aperture_mm, element.back_semi_aperture_mm]
        edge_y = np.union1d(
            np.linspace(-outer_mm, outer_mm, point_count), [*corners, *np.negative(corners)]
        )
        front_z = (
            lens.z
            + element.front_z
            + face_sag(element.front, np.abs(edge_y), element.front_semi_aperture_mm)
        )
        back_z = front_z + element.thickness_at_mm(np.abs(edge_y))
        body, body_lines = _glass_body(edge_y, [front_z, back_z])
        bodies.append(body)
        lines += body_lines

    semi_apertures_mm = lens.surface_semi_apertures_mm()
    for number, vertex_z in surfaces_in_air(surfaces):
        opening_mm = semi_apertures_mm[number]
        if opening_mm < lens.semi_aperture:
            rim_sag = float(surface_sag(surfaces[number], np.array(opening_mm)))
            blade_z = np.full(2, lens.z + vertex_z + rim_sag)
            for side in (1.0, -1.0):
                lines.append((blade_z, side * np.array([opening_mm, lens.semi_aperture])))
    return LensOutline(bodies, lines)


STAMP_ALPHA = 0.25  # a black box's name is stamped across it this opaque (75% transparent)
STAMP_CHARACTER_WIDTH_EM = 0.65  # a character is about this wide (of the font size), capitals
STAMP_FILL_OF_WIDTH = 0.85  # the name takes at most this fraction of the box's drawn width
STAMP_FILL_OF_HEIGHT = 0.6  # ... and its letters this fraction of the box's drawn height
STAMP_LARGEST_PX = 60.0  # however big the box is drawn
STAMP_SMALLEST_PX = 9.0  # smaller than this the name is not legible, so it is left out


@dataclass(frozen=True)
class BoxStamp:
    """The name stamped across a black box in the side view: its text, and the box it fills.

    Attributes
    ----------
    text : str
        The short name (``black_box_short_name``).
    z_mm, y_mm : float
        The centre of the box.
    width_mm, height_mm : float
        The box's drawn size along z and along y.
    """

    text: str
    z_mm: float
    y_mm: float
    width_mm: float
    height_mm: float


def black_box_short_name(lens: PlacedLens) -> str:
    """The short name stamped on a black box: the maker's part number or product name, without
    the maker: "SL50-2P2", "LSM54-850", "LSM04-BB" or "Cousa" (``whitebox.short_name``). A box
    that is not a packaged one keeps its part name. The user's own name for the lens
    (``label``) is not used, so the stamp says what the part is.
    """
    return whitebox.short_name(lens.part_number)


def black_box_facing(lens: PlacedLens) -> str | None:
    """Which side of a black box faces the light, in words ("sample side faces the light"); None
    for any other lens (#299)."""
    if not lens.is_black_box:
        return None
    return whitebox.facing_text(lens.part_number, lens.flipped)


def black_box_side_text(lens: PlacedLens) -> str | None:
    """How a black box is placed, for a tag or a table: "back aperture side faces the light", or
    turned round "reversed: sample side faces the light"; None for any other lens (#299)."""
    facing = black_box_facing(lens)
    return facing if facing is None or not lens.flipped else f"reversed: {facing}"


def element_stamp(lens: PlacedLens) -> BoxStamp | None:
    """The name stamped across a black box or a datasheet objective, the power's direction
    across a cylindrical lens, or None for any other lens."""
    return objective_stamp(lens) or black_box_stamp(lens) or cylinder_stamp(lens)


def cylinder_text(lens: PlacedLens) -> str:
    """Which way a cylindrical lens has its power (#365): "cyl y" for power in the y-z section
    the side view shows, "cyl x" for none in it (``cylinders.power_axis``). "" for any other
    lens."""
    axis = power_axis(lens)
    return f"cyl {axis}" if axis else ""


def cylinder_stamp(lens: PlacedLens) -> BoxStamp | None:
    """The stamp across a cylindrical lens: which way it has its power (``cylinder_text``),
    centred on the lens and as wide as it is drawn high, so that it can be read across a thin
    lens; None for any other lens."""
    text = cylinder_text(lens)
    if not text:
        return None
    height_mm = 2.0 * side_section(lens).semi_aperture
    return BoxStamp(text, 0.5 * (lens.z + lens.back_z), 0.0, height_mm, height_mm)


def objective_stamp(lens: PlacedLens) -> BoxStamp | None:
    """The stamp of a datasheet objective ("f 9 mm NA 0.8"), as big as its drawn body; None for
    any other lens (#355)."""
    if lens.objective is None:
        return None
    shape = objective_shape(lens)
    objective = lens.objective
    return BoxStamp(
        f"f {objective.focal_length_mm:g} mm  NA {objective.numerical_aperture:g}",
        0.5 * (shape.front_z + shape.back_z),
        0.0,
        shape.back_z - shape.front_z,
        2.0 * shape.barrel_radius,
    )


def black_box_stamp(lens: PlacedLens) -> BoxStamp | None:
    """The stamp for a lens, or None if it is not a black box.

    The box is drawn from its front to its output plane, as wide as its aperture
    (``lens_outline``), so the stamp is centred on that and as big as it.
    """
    if not lens.is_black_box:
        return None
    return BoxStamp(
        black_box_short_name(lens),
        lens.z + 0.5 * (lens.back_z - lens.z),
        0.0,
        lens.back_z - lens.z,
        2.0 * lens.semi_aperture,
    )


def stamp_font_px(text: str, box_width_px: float, box_height_px: float) -> float | None:
    """How tall (pixels, the font size) to stamp a name across a box drawn this size: as big
    as fits within the box (``STAMP_FILL_OF_WIDTH``, ``STAMP_FILL_OF_HEIGHT``) up to
    ``STAMP_LARGEST_PX``; None if that is too small to read (``STAMP_SMALLEST_PX``)."""
    fitting_width = STAMP_FILL_OF_WIDTH * box_width_px / (STAMP_CHARACTER_WIDTH_EM * len(text))
    size = min(fitting_width, STAMP_FILL_OF_HEIGHT * box_height_px, STAMP_LARGEST_PX)
    return size if size >= STAMP_SMALLEST_PX else None


def _single_body_outline(lens: PlacedLens, point_count: int) -> LensOutline:
    """One body from the first surface to the last, all of them as wide as the lens."""
    edge_y = np.linspace(-lens.semi_aperture, lens.semi_aperture, point_count)
    surface_arcs_z = []
    vertex_z = lens.z
    for surface in lens.surfaces_in_use():
        surface_arcs_z.append(vertex_z + surface_sag(surface, edge_y))
        vertex_z += surface.thickness_after
    body, lines = _glass_body(edge_y, surface_arcs_z)
    return LensOutline([body], lines)


BOX_TAPER_START = 0.7  # a black box narrows from this fraction of its length (from its input)
BOX_TAPER_WIDTH = 0.6  # to this fraction of its width, at its output end


def _box_body_outline(lens: PlacedLens) -> LensOutline:
    """A black box's body: its full width from the input end to ``BOX_TAPER_START`` of its
    length, then narrowing to ``BOX_TAPER_WIDTH`` of it at the output end, with a line across
    where the narrowing starts. The input end is the front, or turned round the back (#299)."""
    width, length = lens.semi_aperture, lens.thickness
    along = np.array([0.0, BOX_TAPER_START, 1.0]) * length
    half_widths = np.array([1.0, 1.0, BOX_TAPER_WIDTH]) * width
    if lens.flipped:  # the output end is the front
        along, half_widths = length - along[::-1], half_widths[::-1]
    z = lens.z + along
    outline_z = np.concatenate([z, z[::-1]])
    outline_y = np.concatenate([half_widths, -half_widths[::-1]])
    closed = (np.append(outline_z, outline_z[0]), np.append(outline_y, outline_y[0]))
    lines = [closed, (np.full(2, z[1]), np.array([-width, width]))]  # z[1]: where it narrows
    return LensOutline([closed], lines)


# A datasheet objective is drawn as a snout from its front (the working distance from the object
# plane), widening to the barrel at ``OBJECTIVE_SHOULDER`` of its length, up to the back aperture.
OBJECTIVE_SHOULDER = 0.4
OBJECTIVE_BARREL_OVER_PUPIL = 1.2  # the barrel's radius over the back aperture's
OBJECTIVE_FRONT_MIN_OVER_BARREL = 0.15  # the front face is at least this fraction of the barrel
# The front is drawn at this fraction of the longest working distance the NA allows, where the
# datasheet gives none.
OBJECTIVE_UNSTATED_WORKING_DISTANCE = 0.25


@dataclass(frozen=True)
class ObjectiveShape:
    """Where a datasheet objective is drawn (mm): the front face and the barrel's start, the
    back aperture's plane, and the radius of the front face and of the barrel."""

    front_z: float
    shoulder_z: float
    back_z: float
    front_radius: float
    barrel_radius: float


def objective_shape(lens: PlacedLens) -> ObjectiveShape:
    """How a datasheet objective is drawn (``ObjectiveShape``): the front is at the working
    distance from the object plane (``n f`` in front of the lens), the front face is as wide as
    the NA cone is there and at least a visible tip."""
    objective = lens.objective
    assert objective is not None
    working_distance = objective.working_distance_mm
    if working_distance is None:
        working_distance = OBJECTIVE_UNSTATED_WORKING_DISTANCE * objective.front_limit_distance_mm
    front_z = lens.z - objective.object_sphere_radius_mm + working_distance
    back_z = lens.z + objective.pupil_plane_distance_mm
    barrel_radius = OBJECTIVE_BARREL_OVER_PUPIL * objective.back_aperture_diameter_mm / 2.0
    sin_theta = objective.sin_theta_max
    cone_radius = working_distance * sin_theta / math.sqrt(1.0 - sin_theta**2)
    front_radius = min(
        max(cone_radius, OBJECTIVE_FRONT_MIN_OVER_BARREL * barrel_radius), barrel_radius
    )
    shoulder_z = front_z + OBJECTIVE_SHOULDER * (back_z - front_z)
    return ObjectiveShape(front_z, shoulder_z, back_z, front_radius, barrel_radius)


def _objective_outline(lens: PlacedLens) -> LensOutline:
    """A datasheet objective's body: a snout widening from the front face to the barrel, then
    the barrel up to the back aperture, with a line across where the barrel starts."""
    shape = objective_shape(lens)
    along = np.array([shape.front_z, shape.shoulder_z, shape.back_z])
    half_widths = np.array([shape.front_radius, shape.barrel_radius, shape.barrel_radius])
    outline_z = np.concatenate([along, along[::-1]])
    outline_y = np.concatenate([half_widths, -half_widths[::-1]])
    closed = (np.append(outline_z, outline_z[0]), np.append(outline_y, outline_y[0]))
    lines = [closed, (np.full(2, shape.shoulder_z), np.array([-1.0, 1.0]) * shape.barrel_radius)]
    return LensOutline([closed], lines)


def _glass_body(
    edge_y: np.ndarray, surface_arcs_z: list[np.ndarray]
) -> tuple[tuple[np.ndarray, np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    """The glass from the first of these surfaces to the last, and its lines: every surface
    (the ones between are cemented faces) and the bottom and top edges."""
    front_z, back_z = surface_arcs_z[0], surface_arcs_z[-1]
    body = (np.concatenate([front_z, back_z[::-1]]), np.concatenate([edge_y, edge_y[::-1]]))
    lines = [(arc_z, edge_y) for arc_z in surface_arcs_z]
    for rim in (0, -1):
        lines.append((np.array([front_z[rim], back_z[rim]]), np.full(2, edge_y[rim])))
    return body, lines


# A medium in the gap from the source plane, or to the image plane, is drawn this far past
# the plane (mm): the medium goes on beyond it, where nothing is traced.
MEDIUM_BEYOND_PLANE_MM = 5.0
MEDIUM_COLOURS = {
    WATER: palette.MEDIUM_WATER,
    ISO_OIL: palette.MEDIUM_OIL,
    CARGILLE_LDF: palette.MEDIUM_OIL,
    CARGILLE_FF: palette.MEDIUM_OIL,
    GLYCEROL: palette.MEDIUM_GLYCEROL,
}


def medium_colour(medium: str) -> str:
    """The colour a medium is drawn in (a custom one is lavender)."""
    return MEDIUM_COLOURS.get(medium, palette.MEDIUM_CUSTOM)


def gap_outline(
    state: OpticalState, gap_index: int, point_count: int = 40
) -> tuple[np.ndarray, np.ndarray]:
    """The closed (z, y) outline of a gap, as a medium fills it: from the face of the element
    in front to the face of the element behind, following their curves, as tall as the
    tallest lens. A gap from the source plane, or to the image plane, reaches a little past
    the plane (``MEDIUM_BEYOND_PLANE_MM``). There must be elements on the bench."""
    elements = state.elements
    half_height_mm = principal_plane_half_height_mm(state)
    heights = np.linspace(-half_height_mm, half_height_mm, point_count)
    if gap_index == SOURCE_GAP_INDEX:
        start_z = min(state.source_z, elements[0].z) - MEDIUM_BEYOND_PLANE_MM
        front = np.full_like(heights, start_z)
    else:
        front = _face_z(elements[gap_index], heights, at_back=True)
    if gap_index == len(elements) - 1:
        end_z = max(state.image_z, elements[-1].back_z) + MEDIUM_BEYOND_PLANE_MM
        back = np.full_like(heights, end_z)
    else:
        back = _face_z(elements[gap_index + 1], heights, at_back=False)
    outline_z = np.concatenate([front, back[::-1], front[:1]])
    outline_y = np.concatenate([heights, heights[::-1], heights[:1]])
    return outline_z, outline_y


def _face_z(element: AnyElement, heights: np.ndarray, at_back: bool) -> np.ndarray:
    """z (mm) of an element's back or front face at these heights; flat beyond its rim, and
    flat for an aperture, a mirror or a paraxial lens."""
    vertex_z = element.back_z if at_back else element.z
    if isinstance(element, PlacedLens):
        element = side_section(element)  # a cylinder's y-z section (#365)
    if not isinstance(element, PlacedLens):
        return np.full_like(heights, vertex_z)  # a curved mirror's face too: drawn unfolded
    face = facing_surface(element, at_back)
    if face is None:
        return np.full_like(heights, vertex_z)
    surface, clear_radius_mm, _element_radius_mm = face
    return vertex_z + face_sag(surface, np.abs(heights), clear_radius_mm)


@dataclass(frozen=True)
class MediumRegion:
    """A gap filled with a medium, as drawn: its outline (``gap_outline``) and colour."""

    gap_index: int
    medium: str
    colour: str
    z: np.ndarray
    y: np.ndarray


def medium_regions(state: OpticalState) -> list[MediumRegion]:
    """Every gap that holds a medium other than air, front to back."""
    if not state.elements:
        return []
    regions = []
    for gap_index in range(SOURCE_GAP_INDEX, len(state.elements)):
        medium = state.medium_behind(gap_index)
        if medium != "air":
            outline_z, outline_y = gap_outline(state, gap_index)
            regions.append(
                MediumRegion(gap_index, medium, medium_colour(medium), outline_z, outline_y)
            )
    return regions


def back_aperture_tag_text(element: AnyElement) -> str:
    """What the tag over the back aperture says."""
    return "back aperture \u00b7 no size set" if has_no_size(element) else "back aperture"


def short_number(value: float) -> str:
    """A number for a label, to 0.1 and without trailing zeros: "25.5", "200", "-100"."""
    return f"{round(value, 1):g}"


def focal_length_label(focal_length_mm: float, with_units: bool) -> str:
    """A focal length for a label: "f=200", or "f=200 mm" if ``with_units``; "f=\u221e" for a lens
    with no power."""
    if np.isinf(focal_length_mm):
        return "f=\u221e"
    units = " mm" if with_units else ""
    return f"f={short_number(focal_length_mm)}{units}"


def lens_label_text(lens: PlacedLens, focal_length_mm: float) -> str:
    """A lens's label while Option (Alt) is held over it: its supplier, clear diameter and
    focal length, e.g. "TL, \u00d825.5, f=200" or "EO, \u00d875, f=120".

    The label drops units to stay short. A supplier with no short code is named in full, and
    a lens with no supplier leaves that part out.
    """
    parts = []
    supplier = vendor_code(lens.vendor) or lens.vendor
    if supplier:
        parts.append(supplier)
    if lens.rectangle_mm is None:
        parts.append(f"\u00d8{short_number(2.0 * lens.semi_aperture)}")
    else:
        width_mm, height_mm = lens.rectangle_mm
        parts.append(f"{short_number(width_mm)}x{short_number(height_mm)}")
    parts.append(focal_length_label(focal_length_mm, with_units=False))
    if lens.is_cylindrical:
        parts.append(cylinder_text(lens))
    return ", ".join(parts)


def aperture_radius_mm(aperture: PlacedAperture, open_diameter_mm: float) -> float:
    """The radius of the opening an aperture is drawn with: its own, or while it is open
    that which follows the rays (``FastTrace.aperture_open_diameters_mm``)."""
    diameter_mm = open_diameter_mm if aperture.diameter_mm is None else aperture.diameter_mm
    return diameter_mm / 2.0


def aperture_blade_mm(opening_radius_mm: float) -> tuple[float, float]:
    """The heights (mm) from and to which each blade of an aperture is drawn, above the axis
    (and mirrored below it): from the edge of the opening outwards."""
    length_mm = max(APERTURE_MIN_BLADE_MM, APERTURE_BLADE_FRACTION * opening_radius_mm)
    return opening_radius_mm, opening_radius_mm + length_mm


# Where a fold mirror turns the light, named by the direction the light goes after it, in the
# axes just in front of the mirror (Rob, 261220): ``turn_deg`` 0 is +x, 90 is +y, 180 is -x and
# 270 is -y. (In the side view +x runs away from the viewer and +y is up.) First, the four
# named directions.
TURN_DIRECTIONS: tuple[tuple[float, str], ...] = (
    (90.0, "+y"),
    (270.0, "-y"),
    (0.0, "+x"),
    (180.0, "-x"),
)


def mirror_outline_mm(
    mirror: PlacedMirror, hole_radius_mm: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """The z and y (mm) of a mirror's face as the side view draws it, at true size: a fold
    mirror's outline at its true angle, closed; a curved mirror's profile as the unfolded path
    sees it (``fold_mirrors.face_profile_mm``: a concave one curves towards +z, where the rays
    go on); an off-axis parabola's rim as the unfolded path sees it, closed, as a fold
    mirror's. A central hole (``fold_mirrors.hole_radius_mm``) leaves a gap, a NaN point."""
    if mirror.is_curved and not mirror.is_off_axis:
        return face_profile_mm(mirror, hole_radius_mm)
    rim = rim_points(mirror)
    if hole_radius_mm > 0.0:  # a flat mirror at normal incidence, seen edge on
        upper = np.array([hole_radius_mm, mirror.half_width_mm])
        heights = np.concatenate([-upper[::-1], [np.nan], upper])
        return np.full(heights.size, mirror.z), heights
    return rim[:, 2], rim[:, 1]


def mirror_swing_outlines_mm(mirror: PlacedMirror) -> list[tuple[np.ndarray, np.ndarray]]:
    """The z and y (mm) of a scanning mirror's face turned to each end of its scan
    (``fold_mirrors.swing_rims``), which the drawings show faint beside the face at rest (as
    the scan mirror's, ``scan_mirror_poses``). Empty for a mirror that does not scan."""
    return [(rim[:, 2], rim[:, 1]) for rim in swing_rims(mirror)]


@dataclass(frozen=True)
class ObstructionLines:
    """An obstruction (#374) as the side view draws it, each a line (z, y in mm) across the
    axis at its z: ``body`` the span of its body, drawn thick; ``vanes`` the span of its vanes
    seen from the side, drawn thin. None for what it does not have."""

    body: tuple[np.ndarray, np.ndarray] | None
    vanes: tuple[np.ndarray, np.ndarray] | None


def obstruction_lines_mm(state: OpticalState, obstruction: PlacedObstruction) -> ObstructionLines:
    """What the side view draws of an obstruction, its vanes out to
    ``obstructions.drawn_reach_mm``; nothing of one that is a mirror's hole."""
    if is_mirror_hole(state, obstruction):
        return ObstructionLines(body=None, vanes=None)
    body, vanes = obstructions.side_profile_mm(
        obstruction, obstructions.drawn_reach_mm(state, obstruction)
    )
    z = np.full(2, obstruction.z)
    return ObstructionLines(
        body=None if body is None else (z, np.array(body)),
        vanes=None if vanes is None else (z, np.array(vanes)),
    )


def mirror_turn_text(turn_deg: float) -> str:
    """The direction a fold mirror turns the light to: "+x", "+y", "-x" or "-y" (the direction
    the light goes after it, in the axes in front of it), or for another direction its angle
    from +x towards +y ("30\u00b0 from +x")."""
    for angle_deg, name in TURN_DIRECTIONS:
        if abs((turn_deg - angle_deg + 180.0) % 360.0 - 180.0) < 1e-9:
            return name
    return f"{turn_deg % 360.0:g}\u00b0 from +x"


def mirror_size_text(mirror: PlacedMirror) -> str:
    """A fold mirror's size: "\u00d825.4 mm", the minor diameter of an ellipse "\u00d825.4 mm minor",
    a rectangle's "25.4 x 36 mm" (across the tilt by along it), a free ellipse's "25.4 x 36 mm
    ellipse" or a polygon's "polygon 9.2 x 12.5 mm" (its overall size)."""
    if mirror.shape == MirrorShape.RECTANGLE:
        return f"{mirror.width_mm:g} x {mirror.length_mm:g} mm"
    if mirror.shape == MirrorShape.ELLIPSE_FREE:
        return f"{mirror.width_mm:g} x {mirror.length_mm:g} mm ellipse"
    if mirror.shape == MirrorShape.POLYGON:
        spans = np.ptp(np.asarray(mirror.outline_mm or ((0.0, 0.0),), dtype=float), axis=0)
        return f"polygon {spans[0]:.3g} x {spans[1]:.3g} mm"
    minor = " minor" if mirror.shape == MirrorShape.ELLIPSE else ""
    return f"\u00d8{mirror.diameter_mm:g} mm{minor}"


def mirror_text(mirror: PlacedMirror) -> str:
    """A mirror's name and what the unfolded drawing leaves out, e.g.
    "Fold mirror: 45\u00b0, turns light to +y" (with ", offset 2.73 mm" for a face off centre; a flat
    mirror at normal incidence "Flat mirror: 0\u00b0, sends light back"),
    or for a curved one "Concave mirror f 100 mm: R 200 mm, sends light back", or for an
    off-axis parabola "Off-axis parabola 90\u00b0 RFL 50.8 mm: parent f 25.4 mm, turns light
    to -y"."""
    if mirror.is_off_axis:
        turns = mirror_turn_text(mirror.turn_deg)
        way = ", collimates" if mirror.collimates else ""
        return (
            f"{mirror.name}: parent f {mirror.parent_focal_length_mm:.4g} mm{way}, "
            f"turns light to {turns}"
        )
    if mirror.is_curved:
        conic = f", K {mirror.conic:g}" if mirror.conic != 0.0 else ""
        return f"{mirror.name}: R {mirror.radius_mm:g} mm{conic}, sends light back"
    if mirror.is_normal_incidence:
        return f"{mirror.name}: 0\u00b0, sends light back"
    offset = f", offset {mirror.offset_mm:.3g} mm" if mirror.offset_mm != 0.0 else ""
    turns = mirror_turn_text(mirror.turn_deg)
    return f"{mirror.name}: {mirror.incidence_deg:g}\u00b0, turns light to {turns}{offset}"


def scanner_hover_text(mirror: PlacedMirror) -> str:
    """What the side view's name tag says of a scanning mirror, e.g. "GVS002: scans in y".

    The side view shows the y-z plane: a mirror turning the light to +y or -y scans in y, one
    turning it to +x or -x scans in x. Another direction gives its angle, as
    ``mirror_turn_text`` does. A catalogue scanner is named by its part number.
    """
    assert mirror.scan is not None
    part = mirror.scan.part
    name = part.part_number if part is not None else mirror.name
    turn = mirror_turn_text(mirror.turn_deg)
    if turn in ("+y", "-y"):
        axis = "in y"
    elif turn in ("+x", "-x"):
        axis = "in x"
    else:
        axis = f"at {turn}"
    return f"{name}: scans {axis}"


def mirror_tag_text(mirror: PlacedMirror) -> str:
    """The short tag the side view puts by a mirror to say that the path is drawn straight past
    it, e.g. "fold, to +y", or "mirror, light back" for a curved one ("OAP, to +y" for an
    off-axis parabola). A scanning mirror's says how it scans (``scanner_hover_text``)."""
    if mirror.scan is not None:
        return scanner_hover_text(mirror)
    if mirror.is_off_axis:
        return f"OAP, to {mirror_turn_text(mirror.turn_deg)}"
    if mirror.is_curved:
        return "mirror, light back"
    return f"fold, to {mirror_turn_text(mirror.turn_deg)}"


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
    """
    extent_um = largest_magnitude(
        *[coordinate for spot in spots for coordinate in (spot.x, spot.y)]
    )
    extent_um *= 1000.0

    half_width = max(extent_um * 1.2, MIN_SPOT_HALF_WIDTH_UM)
    airy = airy_radius(selected_spot)
    if airy is not None:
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


def field_name(field_index: int) -> str:
    """What a field is called, e.g. ``"Field 0"``.

    Fields are numbered from 0, as the Python API and the agent tools number them.
    """
    return f"Field {field_index}"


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
        return text + ", ".join(_section_beam_texts(result, 2))
    text += f"Ø{result.output_diameter_mm:.2f} mm"
    if np.isfinite(result.diameter_ratio):
        text += f" ({result.diameter_ratio:.2f}x)"
    if np.isfinite(result.angular_magnification):
        text += f", angle {result.angular_magnification:.2f}x"
    return text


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


def field_of_view_title(result: FootprintResult, distortions: list[DistortionResult]) -> str:
    """The field of view tab's title in one short line, to fit a narrow pane (#345): the field
    of view, and its largest distortion by each rule given, e.g. "3.59 × 3.65 mm, ±4° ·
    distortion -2.43% f-tan θ, -1.62% f-θ"; where a distortion has no plain value (none to
    show, or measured on output angles) its own title, ``distortion_title``. A field of view
    blocked at an end, or not available, is said as ``field_of_view_text`` says it."""
    sizes = [result.field_of_view_x_mm, result.field_of_view_y_mm]
    if result.unavailable_reason or not np.isfinite(sizes).all():
        title = field_of_view_text(result)
    else:
        title = f"{sizes[0]:.3g} × {sizes[1]:.3g} mm, ±{result.max_angle_deg:.3g}°"
    if not distortions:
        return title
    plain = all(
        d.has_grid and not d.output_angles and np.isfinite(d.max_distortion_percent)
        for d in distortions
    )
    if not plain:
        return f"{title} · {distortion_title(distortions[0])}"
    values = []
    for result_of_rule in distortions:
        value = f"{round(result_of_rule.max_distortion_percent, 2) + 0.0:+.2f}%"
        if result_of_rule.is_angle_field:
            value += f" {MAPPING_NAMES[result_of_rule.mapping]}"
        values.append(value)
    return f"{title} · distortion {', '.join(values)}"


def field_of_view_text(result: FootprintResult) -> str:
    """The field of view for display, e.g. "x 3.492, y 3.492 mm over ±2 deg", or why there
    is none. A direction whose chief ray is blocked at an end says "blocked"."""
    if result.unavailable_reason:
        return result.unavailable_reason
    angles = f"±{result.max_angle_deg:.4g} deg"
    sizes = [result.field_of_view_x_mm, result.field_of_view_y_mm]
    if not np.isfinite(sizes).any():
        return f"chief ray blocked within {angles}"
    x, y = (f"{size:.4g}" if np.isfinite(size) else "blocked" for size in sizes)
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
    colour, dashed). With the share of the laser off the scan mirror known, that and how much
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
    if state.scan_mirror.enabled:
        edge = "the laser's width" if state.scan_mirror.underfilled else "the mirror at rest"
    if filled_stop(state) is not None:
        fraction = state.stop_fill_fraction
        edge = "the stop" if fraction == 1.0 else f"{fraction:.0%} of the stop's radius"
    return f"Gaussian, 1/e² diameter {state.gaussian_fill_factor:g} × {edge}"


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
    """The (x, y) of a clear opening's closed outline: a rectangular lens's rectangle (#365)
    if it has one, else a circle of this radius."""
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
    for another finite object, else "scan mirror" if one is on it, else "source"."""
    if state.light_guide is not None:
        return "light guide"
    if state.has_finite_object:
        return "object"
    return "scan mirror" if state.scan_mirror.enabled else "source"


def scan_mirror_text(state: OpticalState) -> str:
    """The scan mirror's size and scan, e.g.
    "10 mm minor axis, 0 mm thick; 3 angles to \u00b15 deg"."""
    mirror = state.scan_mirror
    count = scan_angles_deg(state).size
    angles = (
        "1 angle"
        if count == 1
        else f"{count} angles to \u00b1{mirror.max_scan_angle_deg:g} deg optical"
    )
    laser = f", laser {mirror.laser_diameter_mm:g} mm" if mirror.underfilled else ""
    return (
        f"{mirror.minor_diameter_mm:g} mm minor axis, {mirror.thickness_mm:g} mm thick{laser}; "
        f"{angles}"
    )


def scan_mirror_outlines(state: OpticalState) -> list[tuple[np.ndarray, np.ndarray, bool]]:
    """What the side view draws of the scan mirror: the z and y (mm) of its cross-section at
    each of ``scan_mirror_poses``, with whether it is drawn faint."""
    return [(*side_outline(state, angle), faint) for angle, faint in scan_mirror_poses(state)]


def scan_mirror_poses(state: OpticalState) -> list[tuple[float, bool]]:
    """The positions the scan mirror is drawn in, as the angle (deg) of the beam it then
    sends out, each with whether it is drawn faint: at rest, then turned for the two outermost
    beams, faint. Empty with no mirror."""
    if not state.scan_mirror.enabled:
        return []
    poses = [(0.0, False)]
    angles = scan_angles_deg(state)
    if angles.size > 1:
        poses += [(float(angle), True) for angle in (angles[0], angles[-1])]
    return poses


def field_position_text(light: AnyField) -> str:
    """Where a field is, for plot titles: "+2.5 deg" for a beam, "y = +0.50 mm" for a point.

    A beam that leans in x too gives both angles, e.g. "x = -1.9, y = +8.0 deg".

    An object point off the y axis gives both heights, e.g. "x = +0.30, y = -0.20 mm".
    """
    if isinstance(light, BeamField):
        if light.angle_x_deg != 0.0:
            return f"x = {light.angle_x_deg:+.1f}, y = {light.angle_deg:+.1f} deg"
        return f"{light.angle_deg:+.1f} deg"
    if light.height_x_mm == 0.0:
        return f"y = {light.height_y_mm:+.2f} mm"
    return f"x = {light.height_x_mm:+.2f}, y = {light.height_y_mm:+.2f} mm"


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
    labels = [field_position_text(light) for light in lights]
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
    return "-" if not np.isfinite(fraction) else f"{100.0 * fraction:.1f}%"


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
    if np.isfinite(result.relative_illumination).any():
        stop = f"{result.stop_name} as the stop"
        if not result.stop_chosen:
            stop += " (no stop is chosen, so the first lens stands in)"
        notes.append(f"Relative illumination: an evenly bright scene, with {stop}")
    if result.illumination_note:
        notes.append(result.illumination_note)
    warning = unaimable_sweep_text(result.unaimable_angles_deg)
    if warning:
        notes.append(warning)
    return notes


def strehl_text(strehl: float) -> str:
    """A Strehl ratio as readouts show it; "-" where there is none."""
    return f"{strehl:.3f}" if np.isfinite(strehl) else "-"


def psf_text(result: PsfResult) -> str:
    """The PSF's numbers in a line, e.g. "Strehl 0.912   RMS wavefront 0.048 waves"."""
    if result.unavailable_reason:
        return result.unavailable_reason
    return (
        f"Strehl {strehl_text(result.strehl)}   RMS wavefront "
        f"{result.rms_wavefront_waves:.3f} waves   "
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
