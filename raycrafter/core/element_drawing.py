"""How each element of the bench is drawn and labelled, shared by the GUI and the HTML report.

Outlines of lenses (glass, black boxes, objectives), the names stamped across boxes, the media
in the gaps, aperture blades, mirror faces and their swing, obstruction lines, and the short
texts that tag or describe each element. Plain arrays and strings: no Qt or matplotlib.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from raycrafter import palette
from raycrafter.core import obstructions
from raycrafter.core.back_aperture import has_no_size
from raycrafter.core.beam_splitter_cube import diagonal_corners_mm
from raycrafter.core.box_shells import box_shell
from raycrafter.core.cylinders import power_axis, side_section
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
from raycrafter.core.optic_apertures import input_stop_diameter_mm
from raycrafter.core.plate_tilt import plate_section
from raycrafter.core.prescription import (
    face_sag,
    glass_elements,
    surface_sag,
    surfaces_in_air,
)
from raycrafter.core.state import (
    AnyElement,
    MirrorShape,
    OpticalState,
    PlacedAperture,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)
from raycrafter.lenscatalog import cousa, whitebox
from raycrafter.lenscatalog.vendors import vendor_code

APERTURE_MIN_BLADE_MM = 5.0  # an aperture's blades are drawn at least this long
APERTURE_BLADE_FRACTION = 0.25  # ... or this fraction of the opening's radius
# The blades about an opening inside a lens, such as an objective's back aperture, are drawn this
# wide (pixels), in every view: a little heavier than the glass, as they tell its way round.
OPENING_LINE_WIDTH_PX = 2.0


def principal_plane_half_height_mm(state: OpticalState) -> float:
    """How far from the axis (mm) a principal plane is drawn: as tall as the tallest lens."""
    return max((lens.outside_semi_diameter_mm for lens in state.lenses), default=10.0)


@dataclass(frozen=True)
class LensOutline:
    """How a lens with glass in it is drawn in the side view, each part as (z, y) arrays.

    Attributes
    ----------
    bodies : list of (numpy.ndarray, numpy.ndarray)
        Closed shapes to fill as glass.
    lines : list of (numpy.ndarray, numpy.ndarray)
        Lines to draw: the surfaces and the edges.
    faint_lines : list of (numpy.ndarray, numpy.ndarray)
        Lines to draw faint (dashed): what is behind the plane of the view, such as the far
        rims of a plate tilted across it (``plate_tilt.plate_section``).
    blades : list of (numpy.ndarray, numpy.ndarray)
        The blades about any opening in air, two to each: the back aperture of an objective or
        another stop that belongs to the lens. Drawn OPENING_LINE_WIDTH_PX wide.
    """

    bodies: list[tuple[np.ndarray, np.ndarray]]
    lines: list[tuple[np.ndarray, np.ndarray]]
    faint_lines: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    blades: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)


def lens_outline(lens: PlacedLens, point_count: int = 60) -> LensOutline:
    """The shapes that draw a lens, in its current position and orientation.

    A lens whose surfaces all have the lens's clear aperture is one body, from its first
    surface to its last, with every surface drawn across it. Where surfaces have their own
    (a complete design, #146), each glass element is a body of its own, its narrower face
    flat out to the wider one's rim, and a surface in air is drawn as the blades about its
    opening. A cylindrical or rectangular lens is drawn as its y-z section
    (``cylinders.side_section``, #365), a tilted flat plate as ``plate_tilt.plate_section``, a
    beam splitter cube with its diagonal. A lens is drawn at its outside size (``PlacedLens.whole_glass``, #145).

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
                box.blades.append((blade_z, side * np.array([stop.radius_mm, lens.semi_aperture])))
        return box
    pupil_stop_mm = None if lens.is_black_box else input_stop_diameter_mm(lens)
    lens = lens.whole_glass()
    if lens.is_tilted:  # a flat plate (#425): cut through its centre, its far rims faint
        section = plate_section(lens, point_count)
        return LensOutline([section.body], [section.body, *section.near_rims], section.far_rims)
    if lens.cube is not None:
        return _cube_outline(lens, point_count)
    lens = side_section(lens)
    if all(surface.semi_aperture_mm is None for surface in lens.surfaces):
        return _single_body_outline(lens, point_count)

    surfaces = lens.surfaces_in_use()
    bodies, lines, blades = [], [], []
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
                blades.append((blade_z, side * np.array([opening_mm, lens.semi_aperture])))
    if pupil_stop_mm is not None:  # a stop inside the first glass (``optic_apertures.PupilStop``)
        behind_mm = cousa.INPUT_STOP_BEHIND_MM
        stop_z = lens.back_z - behind_mm if lens.flipped else lens.z + behind_mm
        rim_mm = semi_apertures_mm[len(surfaces) - 1 if lens.flipped else 0]
        for side in (1.0, -1.0):
            blades.append((np.full(2, stop_z), side * np.array([0.5 * pupil_stop_mm, rim_mm])))
    return LensOutline(bodies, lines, blades=blades)


def _cube_outline(cube: PlacedLens, point_count: int) -> LensOutline:
    """A beam splitter cube (#592): its square section, with its diagonal. One that turns the light
    out of the plane of the drawing is cut across, so it shows as a faint line at the middle."""
    outline = _single_body_outline(cube, point_count)
    corners = diagonal_corners_mm(cube)
    low, high = 0.5 * (corners[0] + corners[1]), 0.5 * (corners[2] + corners[3])
    if abs(high[1] - low[1]) > 0.0:  # turned up or down: the diagonal is seen from its edge
        outline.lines.append((np.array([low[2], high[2]]), np.array([low[1], high[1]])))
    else:
        half_mm = 0.5 * cube.thickness
        middle_z = np.full(2, cube.z + half_mm)
        outline.faint_lines.append((middle_z, np.array([-half_mm, half_mm])))
    return outline


STAMP_ALPHA = 0.25  # a black box's name is stamped across it this opaque (75% transparent)
STAMP_CHARACTER_WIDTH_EM = 0.65  # a character is about this wide (of the font size), capitals
STAMP_FILL_OF_WIDTH = 0.85  # the name takes at most this fraction of the box's drawn width
STAMP_FILL_OF_HEIGHT = 0.6  # ... and its letters this fraction of the box's drawn height
STAMP_FILL_OF_HEIGHT_WITH_TRACE = 0.22  # ... or this, with the engraved trace under it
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
    focus_direction : tuple of float or None
        The direction in the drawing (along z, along y) from the box's collimated side to the
        side it focuses to, for the ray trace engraved under the name (``engraved_trace``);
        None for no trace.
    """

    text: str
    z_mm: float
    y_mm: float
    width_mm: float
    height_mm: float
    focus_direction: tuple[float, float] | None = None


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
    turned round "reversed: sample side faces the light"; None for any other lens (#299). A tube
    lens is used both ways round, so it is never called reversed."""
    facing = black_box_facing(lens)
    if facing is None or not lens.flipped or whitebox.is_tube_lens(lens.part_number):
        return facing
    return f"reversed: {facing}"


def element_stamp(lens: PlacedLens) -> BoxStamp | None:
    """The name stamped across a black box or a datasheet objective, the power's direction
    across a cylindrical lens, or None for any other lens."""
    return objective_stamp(lens) or black_box_stamp(lens) or cylinder_stamp(lens)


def objective_side_text(lens: PlacedLens) -> str | None:
    """Which way the light goes through a datasheet objective, for a tag or a table; None for any
    other lens (#648)."""
    if not lens.is_objective:
        return None
    return "light goes to the sample" if lens.flipped else "light comes from the sample"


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
    height_mm = 2.0 * side_section(lens).outside_semi_diameter_mm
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
        shape.end_z - shape.start_z,
        2.0 * shape.barrel_radius,
    )


def black_box_stamp(lens: PlacedLens) -> BoxStamp | None:
    """The stamp for a lens, or None if it is not a black box.

    The box is drawn from its front to its output plane, as wide as its aperture
    (``lens_outline``), so the stamp is centred on that and as big as it. A packaged box also
    says which way it focuses: towards its output side, which is the front once flipped.
    """
    if not lens.is_black_box:
        return None
    if (expander := whitebox.expander_of(lens.black_box)) is not None:
        return _expander_stamp(lens, expander)
    towards_output = (-1.0, 0.0) if lens.flipped else (1.0, 0.0)
    return BoxStamp(
        black_box_short_name(lens),
        lens.z + 0.5 * (lens.back_z - lens.z),
        0.0,
        lens.back_z - lens.z,
        2.0 * lens.semi_aperture,
        focus_direction=towards_output if whitebox.is_packaged(lens.part_number) else None,
    )


def _expander_stamp(lens: PlacedLens, expander: str) -> BoxStamp | None:
    """The part number of a beam expander (#628), once, on the body round its output group, where the
    maker engraves it; None for its input group."""
    shell = box_shell(lens)
    if shell is None or lens.black_box != whitebox.expander_groups(expander)[1]:
        return None
    return BoxStamp(
        expander.partition(" ")[2],
        0.5 * (shell.front_z + shell.back_z),
        0.0,
        shell.back_z - shell.front_z,
        2.0 * shell.radius_mm,
    )


def stamp_font_px(
    text: str, box_width_px: float, box_height_px: float, trace_below: bool = False
) -> float | None:
    """How tall (pixels, the font size) to stamp a name across a box drawn this size: as big
    as fits within the box (``STAMP_FILL_OF_WIDTH``, ``STAMP_FILL_OF_HEIGHT``) up to
    ``STAMP_LARGEST_PX``; None if that is too small to read (``STAMP_SMALLEST_PX``).
    ``trace_below``: leave room under it for ``engraved_trace``, unless it would then be too
    small to read."""
    fitting_width = STAMP_FILL_OF_WIDTH * box_width_px / (STAMP_CHARACTER_WIDTH_EM * len(text))
    fitting_height = STAMP_FILL_OF_HEIGHT * box_height_px
    if trace_below:
        beside_trace = STAMP_FILL_OF_HEIGHT_WITH_TRACE * box_height_px
        fitting_height = min(fitting_height, max(beside_trace, STAMP_SMALLEST_PX))
    size = min(fitting_width, fitting_height, STAMP_LARGEST_PX)
    return size if size >= STAMP_SMALLEST_PX else None


ENGRAVING_ALPHA = 0.55  # thin lines, so less faint than the big letters of the name
ENGRAVING_WIDTH_OF_BOX = 0.6  # the trace takes this much of the box's drawn width
ENGRAVING_BOTTOM = 0.68  # and reaches this far down from the box's middle to its edge
ENGRAVING_LARGEST_BREADTH_PX = 34.0  # the height of the lens in it
ENGRAVING_SMALLEST_BREADTH_PX = 9.0  # smaller than this the trace is not legible: left out
ENGRAVING_SMALLEST_LENGTH_PX = 24.0
ENGRAVING_LONGEST_OVER_BREADTH = 5.0


def engraved_trace(
    stamp: BoxStamp, font_px: float, mm_per_px: tuple[float, float]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The small ray trace engraved under a black box's name, which shows which way round it
    goes: an infinity sign and three parallel rays on its collimated side, a line for the
    lens, and the rays meeting in a point on the side it focuses to. The cone is long and the
    lens is drawn so that it does not read as an arrow along the light: light may rightly go
    through a lens from its focus side (a tube lens after a scan lens).

    It is laid out in pixels, so that the infinity sign keeps its shape where the drawing's two
    axes have different scales.

    Parameters
    ----------
    stamp : BoxStamp
        The box's name and size, with its ``focus_direction``.
    font_px : float
        The size the name is drawn at (``stamp_font_px``): the trace goes below it.
    mm_per_px : tuple of float
        The drawing's scale along z and along y.

    Returns
    -------
    list of (z, y) arrays
        Lines in the drawing's coordinates (mm); empty if there is no trace to draw, or no
        room for a legible one.
    """
    if stamp.focus_direction is None:
        return []
    scale_z, scale_y = mm_per_px
    room_wide = ENGRAVING_WIDTH_OF_BOX * stamp.width_mm / scale_z
    top = 0.75 * font_px  # clear of the name's letters
    bottom = ENGRAVING_BOTTOM * 0.5 * stamp.height_mm / scale_y
    room_high = bottom - top
    along_z, along_y = stamp.focus_direction
    lies_across = abs(along_z) > abs(along_y)  # False for a box a mirror turned by 90 degrees
    length, breadth = (room_wide, room_high) if lies_across else (room_high, room_wide)
    breadth = min(breadth, ENGRAVING_LARGEST_BREADTH_PX, 0.6 * length)
    length = min(length, ENGRAVING_LONGEST_OVER_BREADTH * breadth)
    if breadth < ENGRAVING_SMALLEST_BREADTH_PX or length < ENGRAVING_SMALLEST_LENGTH_PX:
        return []

    # Along the light from the collimated side (0) to the focus (length), and across it
    sign_half_width = min(0.3 * breadth, 0.1 * length)
    rays_start = 2.0 * sign_half_width + 4.0
    lens_at = rays_start + 0.25 * (length - rays_start)
    turn = np.linspace(0.0, 2.0 * np.pi, 41)
    lines = [
        (  # the infinity sign: a lemniscate
            sign_half_width * (1.0 + np.cos(turn) / (1.0 + np.sin(turn) ** 2)),
            1.3 * sign_half_width * np.sin(turn) * np.cos(turn) / (1.0 + np.sin(turn) ** 2),
        )
    ]
    lens_half_height = 0.5 * breadth
    lines.append((np.full(2, lens_at), np.array([lens_half_height, -lens_half_height])))
    for height in (0.35 * breadth, 0.0, -0.35 * breadth):
        lines.append((np.array([rays_start, lens_at, length]), np.array([height, height, 0.0])))

    middle_y_px = -0.5 * (top + bottom)
    placed = []
    for along, across in lines:
        from_middle = along - 0.5 * length
        z_px = from_middle * along_z - across * along_y
        y_px = from_middle * along_y + across * along_z + middle_y_px
        placed.append((stamp.z_mm + z_px * scale_z, stamp.y_mm + y_px * scale_y))
    return placed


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
    where the narrowing starts. The input end is the front, or turned round the back (#299).
    A tube lens is a plain tube, with no narrowing. (The side view and the report draw the real
    housing instead: ``box_shells``.)"""
    width, length = lens.semi_aperture, lens.thickness
    along = np.array([0.0, BOX_TAPER_START, 1.0]) * length
    half_widths = np.array([1.0, 1.0, BOX_TAPER_WIDTH]) * width
    if whitebox.is_tube_lens(lens.part_number):
        along, half_widths = np.array([0.0, 0.0, length]), np.full(3, width)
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


@dataclass(frozen=True)
class ObjectiveShape:
    """Where a datasheet objective is drawn (mm): the front face (towards the sample) and the
    barrel's start, the back aperture's plane, and the radius of the front face and of the barrel.
    The front is at the larger z where the light goes to the sample (#648)."""

    front_z: float
    shoulder_z: float
    back_z: float
    front_radius: float
    barrel_radius: float

    @property
    def start_z(self) -> float:
        """Where the light comes to the body: the smaller z of its two ends."""
        return min(self.front_z, self.back_z)

    @property
    def end_z(self) -> float:
        """Where the light leaves the body: the larger z of its two ends."""
        return max(self.front_z, self.back_z)


def objective_shape(lens: PlacedLens) -> ObjectiveShape:
    """How a datasheet objective is drawn (``ObjectiveShape``): the front is at the working
    distance from the object plane (``n f`` in front of the lens, or behind it if turned round), the
    front face is as wide as the NA cone is there and at least a visible tip."""
    objective = lens.objective
    assert objective is not None
    working_distance = objective.drawn_working_distance_mm
    to_back = -1.0 if lens.flipped else 1.0  # the way along z from the sample to the back aperture
    front_z = lens.z - to_back * objective.front_behind_plane_mm
    back_z = lens.z + to_back * objective.pupil_plane_distance_mm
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
    assert lens.objective is not None
    open_radius = lens.objective.back_aperture_diameter_mm / 2.0
    blades = [
        (np.full(2, shape.back_z), side * np.array([open_radius, shape.barrel_radius]))
        for side in (1.0, -1.0)
    ]
    return LensOutline([closed], lines, blades=blades)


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
    """The colour a medium is drawn in (a custom one, or a glass, is lavender)."""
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
        front = face_z(elements[gap_index], heights, at_back=True)
    if gap_index == len(elements) - 1:
        end_z = max(state.image_z, elements[-1].back_z) + MEDIUM_BEYOND_PLANE_MM
        back = np.full_like(heights, end_z)
    else:
        back = face_z(elements[gap_index + 1], heights, at_back=False)
    outline_z = np.concatenate([front, back[::-1], front[:1]])
    outline_y = np.concatenate([heights, heights[::-1], heights[:1]])
    return outline_z, outline_y


def face_z(element: AnyElement, heights: np.ndarray, at_back: bool) -> np.ndarray:
    """z (mm) of an element's back or front face at these heights; flat beyond its rim, and
    flat for an aperture, a mirror or a paraxial lens. Of a datasheet objective: the end of its
    drawn body."""
    vertex_z = element.back_z if at_back else element.z
    if isinstance(element, PlacedLens) and element.is_objective:
        shape = objective_shape(element)
        return np.full_like(heights, shape.end_z if at_back else shape.start_z)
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
    """A lens's label while Option (Alt) is held over it: its supplier, outside diameter and
    focal length, e.g. "TL, \u00d825.5, f=200" or "EO, \u00d875, f=120".

    The label drops units to stay short. A supplier with no short code is named in full, and
    a lens with no supplier leaves that part out.
    """
    lens = lens.whole_glass()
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
    """How far from the axis the side view draws the edge of an aperture's opening: its radius,
    half the height of a rectangle (its y-z section), or while it is open the radius that
    follows the rays (``FastTrace.aperture_open_diameters_mm``)."""
    if aperture.rectangle_mm is not None:
        return aperture.rectangle_mm[1] / 2.0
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
        lean = math.tan(math.radians(mirror.tilt_deg)) * math.sin(math.radians(mirror.turn_deg))
        return mirror.z + heights * lean, heights
    return rim[:, 2], rim[:, 1]


def mirror_swing_outlines_mm(mirror: PlacedMirror) -> list[tuple[np.ndarray, np.ndarray]]:
    """The z and y (mm) of a scanning mirror's face turned to each end of its scan
    (``fold_mirrors.swing_rims``), which the drawings show faint beside the face at rest. Empty
    for a mirror that does not scan."""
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


def normal_mirror_text(mirror: PlacedMirror) -> str:
    """What a flat mirror at normal incidence does: "0\u00b0, sends light back", or "tilted 2\u00b0 to +y,
    sends light back" (#588)."""
    stands = "0\u00b0"
    if mirror.is_tilted:
        stands = f"tilted {mirror.tilt_deg:g}\u00b0 to {mirror_turn_text(mirror.turn_deg)}"
    return f"{stands}, sends light back"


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
    mirror at normal incidence "Flat mirror: 0\u00b0, sends light back", or
    "Flat mirror: tilted 2\u00b0 to +y, sends light back"),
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
        return f"{mirror.name}: {normal_mirror_text(mirror)}"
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
