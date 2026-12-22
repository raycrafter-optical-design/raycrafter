"""Flat plates tilted on the bench: dichroics, filters and windows at an angle (#425).

A dichroic in a filter cube sits at 45 degrees to the light; a window or filter is often tilted
a few degrees to keep its reflections out of the beam. In collimated light such a plate only
shifts the beam sideways, but in converging or diverging light it adds astigmatism (and some
coma), which a plate left untilted leaves out: about one wave for a 1 mm dichroic at 45 degrees
in a beam converging at 8 degrees.

**What is tilted.** Only a flat plate (``is_flat_plate``): a lens whose faces are all flat,
such as a window (#185) or an imported dichroic. Its tilt is ``PlacedLens.tilt_x_deg`` and
``tilt_y_deg``: about the bench's x axis, then about its y axis, each by the right-hand rule
(Optiland's ``rx`` and ``ry``, as a tolerance analysis tilts a lens, ``perturbation``), at
most ``MAX_PLATE_TILT_DEG``.

**How.** The plate turns about its centre, the middle of its thickness on the axis, as in a
cube or a tilting holder; the elements behind it stay on the axis (Rob's decision on #425:
follow the hardware). Only the light is shifted, by ``zmx_plate.plate_shift_mm``, and
aberrated. Zemax's own files tilt a plate about its front vertex and carry the axis on through
its tilted back vertex, so that everything behind sits ``t sin(i)`` to the side: the same
light, but a different place for the parts behind. The bench keeps its own z positions for the
plate (``PlacedLens.z`` is the front vertex of the untilted plate); the turn is applied when
the Optiland system is built (``turn_tilted_plates``), by turning each face's coordinate
system about the centre, as ``perturbation.misalign`` turns a misaligned lens.

Optiland's z is anchored on the first surface (``field_launch.local_z``); turning the first
element moves its front vertex along the axis, so the anchor is taken from the untilted plate
(``first_vertex_local_z``).

**Paraxial analyses** (focal lengths, the f-number, aiming seeds) treat the plate as
untilted: Optiland's scalar paraxial trace takes every surface as centred and normal to the
axis, and says so with a ``ParaxialDomainWarning``. A flat plate has no power, so this is the
approximation wanted, and that one warning is silenced here (``_PARAXIAL_IGNORES_TILTS``).

It has no Qt code.
"""

from __future__ import annotations

import copy
import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from optiland.optic import Optic
from optiland.paraxial_path import ParaxialDomainWarning

from raycrafter.core.state import AnyElement, OpticalState, PlacedLens

MAX_PLATE_TILT_DEG = 60.0  # beyond it the light grazes the plate; a cube's dichroic is at 45
ROOM_TOLERANCE_MM = 1e-6  # a tilted rim may come this near a neighbour
TILT_AXES = ("x", "y")  # a plate tilts about one of these, never both

# Optiland's warning that its scalar paraxial results ignore surface tilts and decentres. On a
# straight bench those come only from tilted flat plates, which have no power, and from a
# tolerance analysis's misalignments, whose paraxial values have always been taken centred.
_PARAXIAL_IGNORES_TILTS = ".*scalar first-order results ignore surface tilts"
warnings.filterwarnings("ignore", _PARAXIAL_IGNORES_TILTS, ParaxialDomainWarning)


def is_flat_plate(element: object) -> bool:
    """True for a lens that can be tilted: glass between flat faces, traced surface by surface
    (not an ideal lens, black box or datasheet objective), with no cylinder or asphere."""
    if not isinstance(element, PlacedLens):
        return False
    if element.is_paraxial or element.is_black_box or len(element.surfaces) < 2:
        return False
    return all(
        surface.is_flat and not surface.is_cylinder and not surface.aspheric_coefficients
        for surface in element.surfaces
    )


def tilt_problem(element: object, tilt_x_deg: float, tilt_y_deg: float) -> str:
    """Why an element cannot be tilted by these angles (degrees), or "" if it can."""
    if not all(math.isfinite(angle) for angle in (tilt_x_deg, tilt_y_deg)):
        return "A plate is tilted by finite angles"
    if tilt_x_deg == 0.0 and tilt_y_deg == 0.0:
        return ""
    if not is_flat_plate(element):
        return "Only a flat plate (a window, filter or dichroic) can be tilted"
    if isinstance(element, PlacedLens) and element.rectangle_mm is not None:
        # Its reach and section would need the rectangle's extent across the tilt (#425).
        return "Only a round plate can be tilted, for now"
    if tilt_x_deg != 0.0 and tilt_y_deg != 0.0:
        # As a dichroic or a tilted filter is; a ZMX file would need its breaks' order flags,
        # which Optiland does not read as Zemax does (#425).
        return "A plate is tilted about x or about y, not both"
    if total_tilt_deg(tilt_x_deg, tilt_y_deg) > MAX_PLATE_TILT_DEG:
        return f"A plate is tilted by at most {MAX_PLATE_TILT_DEG:g}°"
    return ""


def tilted_plates(state: OpticalState) -> list[PlacedLens]:
    """The plates on the bench that are tilted, in order."""
    return [
        element
        for element in state.elements
        if isinstance(element, PlacedLens) and element.is_tilted
    ]


def tilt_angles_deg(tilt_deg: float, axis: str) -> tuple[float, float]:
    """The tilts (about x, about y; degrees) for a tilt of ``tilt_deg`` about ``axis``, "x" or
    "y". Raises ValueError for any other axis."""
    if axis not in TILT_AXES:
        raise ValueError(f'The tilt axis is "x" or "y", not {axis!r}')
    return (float(tilt_deg), 0.0) if axis == "x" else (0.0, float(tilt_deg))


def set_plate_tilt(state: OpticalState, index: int, tilt_x_deg: float, tilt_y_deg: float) -> None:
    """Tilt the flat plate at ``index`` about the bench's x axis or its y axis (degrees);
    0, 0 sets it straight. Raises ValueError if it cannot be (``tilt_problem``), or if its
    rim would then reach a neighbour (``rim_reach_mm``; nothing changes)."""
    from raycrafter.core import gaps  # gaps asks this module how far a tilted rim reaches

    element = state.elements[index]
    problem = tilt_problem(element, tilt_x_deg, tilt_y_deg)
    if problem:
        raise ValueError(problem)
    assert isinstance(element, PlacedLens)  # ``tilt_problem`` let only a lens through
    before = copy.copy(element)
    element.tilt_x_deg, element.tilt_y_deg = float(tilt_x_deg), float(tilt_y_deg)
    elements = state.elements
    pairs: list[tuple[AnyElement, AnyElement, AnyElement, AnyElement]] = []
    if index > 0:
        pairs.append((elements[index - 1], element, elements[index - 1], before))
    if index + 1 < len(elements):
        pairs.append((element, elements[index + 1], before, elements[index + 1]))
    if any(gaps.new_overlap_mm(*pair) > ROOM_TOLERANCE_MM for pair in pairs):
        element.tilt_x_deg, element.tilt_y_deg = before.tilt_x_deg, before.tilt_y_deg
        raise ValueError(
            "There is no room to tilt the plate so far: its rim would reach a neighbour"
        )


def total_tilt_deg(tilt_x_deg: float, tilt_y_deg: float) -> float:
    """The angle (degrees) between a plate's normal and the axis after both tilts."""
    normal_z = float(rotation_xy(tilt_x_deg, tilt_y_deg)[2, 2])
    return math.degrees(math.acos(max(-1.0, min(1.0, normal_z))))


# --------------------------------------------------------------- turning surfaces in Optiland


def rotation_xy(angle_x_deg: float, angle_y_deg: float) -> np.ndarray:
    """The rotation by ``angle_x_deg`` about x, then ``angle_y_deg`` about y (Ry Rx), each by
    the right-hand rule, as Optiland turns a surface by ``rx`` and ``ry``."""
    about_x, about_y = math.radians(angle_x_deg), math.radians(angle_y_deg)
    turn_x = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(about_x), -math.sin(about_x)],
            [0.0, math.sin(about_x), math.cos(about_x)],
        ]
    )
    turn_y = np.array(
        [
            [math.cos(about_y), 0.0, math.sin(about_y)],
            [0.0, 1.0, 0.0],
            [-math.sin(about_y), 0.0, math.cos(about_y)],
        ]
    )
    return turn_y @ turn_x


def rotation_z(angle_deg: float) -> np.ndarray:
    """The rotation by ``angle_deg`` about z (from +x towards +y), as Optiland's ``rz``."""
    angle = math.radians(angle_deg)
    return np.array(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )


def optiland_angles(rotation: np.ndarray) -> tuple[float, float, float]:
    """Optiland's ``rx``, ``ry``, ``rz`` (radians) of a rotation matrix: those with
    Rz(rz) Ry(ry) Rx(rx) equal to it (z-y-x Euler angles; the turns here are far from 90 deg
    about y)."""
    angle_y = math.asin(max(-1.0, min(1.0, -float(rotation[2, 0]))))
    angle_x = math.atan2(float(rotation[2, 1]), float(rotation[2, 2]))
    angle_z = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
    return angle_x, angle_y, angle_z


def own_turn(lens: PlacedLens) -> np.ndarray:
    """How a lens is turned as placed on the bench: about the axis (``rotation_deg``, #365),
    then tilted (a flat plate's ``tilt_x_deg``, ``tilt_y_deg``)."""
    return rotation_xy(lens.tilt_x_deg, lens.tilt_y_deg) @ rotation_z(lens.rotation_deg)


def place_turned(
    optic: Optic,
    first: int,
    last: int,
    turn: np.ndarray,
    offset: np.ndarray | None = None,
    back_turn: np.ndarray | None = None,
) -> None:
    """Turn Optiland's surfaces ``first`` to ``last`` (a lens, built centred) as one body
    by ``turn`` about its centre, the middle of its thickness on the axis, and move it across
    by ``offset`` (x, y, 0 in mm). ``back_turn`` turns the last surface further about its
    own vertex (a wedge, ``perturbation``).

    Optiland places each surface by its own coordinate system: rays are taken into it by
    moving them by -(x, y, z) and turning them by -rz, -ry, then -rx, and back out by the
    reverse. So a surface turned by the rotation Q = Rz Ry Rx and placed at p has its points
    at p + Q (local point). A surface is not linked to the next, so each is set on its own.
    """
    surfaces = optic.surfaces.surfaces
    vertices_z = [float(surfaces[number].geometry.cs.z) for number in range(first, last + 1)]
    pivot = np.array([0.0, 0.0, 0.5 * (vertices_z[0] + vertices_z[-1])])
    shift = np.zeros(3) if offset is None else offset
    for number, vertex_z in zip(range(first, last + 1), vertices_z, strict=True):
        place = pivot + turn @ np.array([0.0, 0.0, vertex_z - pivot[2]]) + shift
        surface_turn = turn @ back_turn if number == last and back_turn is not None else turn
        cs = surfaces[number].geometry.cs
        cs.x, cs.y, cs.z = (float(value) for value in place)
        cs.rx, cs.ry, cs.rz = optiland_angles(surface_turn)


def turn_tilted_plates(optic: Optic, state: OpticalState) -> None:
    """Tilt each tilted flat plate's faces in its Optiland system, about the plate's centre
    (see the module docstring). A plate a tolerance analysis also misaligns is turned by
    ``perturbation.misalign`` instead, with both. Called by ``optic_builder``."""
    misaligned = _misaligned_ids(state)
    for index, element in enumerate(state.elements):
        if not isinstance(element, PlacedLens) or not element.is_tilted:
            continue
        if element.element_id in misaligned:
            continue
        first, last = state.surface_range(index)
        place_turned(optic, first, last, own_turn(element))


def first_vertex_local_z(state: OpticalState, optic: Optic) -> float:
    """Optiland's local z of the first element's front vertex as placed on the bench, untilted:
    the anchor of Optiland's z (``field_launch.local_z``). A first element that is turned
    (tilted here, or misaligned by a tolerance analysis) has its centre where it was, but its
    front vertex moved along the axis; the centre and its thickness give the anchor."""
    surfaces = optic.surfaces.surfaces
    first_element = state.elements[0] if state.elements else None
    turned = isinstance(first_element, PlacedLens) and (
        first_element.is_tilted or first_element.element_id in _misaligned_ids(state)
    )
    if not turned:
        return float(surfaces[1].geometry.cs.z)
    assert isinstance(first_element, PlacedLens)
    first, last = state.surface_range(0)
    centre_z = 0.5 * (float(surfaces[first].geometry.cs.z) + float(surfaces[last].geometry.cs.z))
    thickness_mm = sum(surface.thickness_after for surface in first_element.surfaces_in_use()[:-1])
    return centre_z - 0.5 * thickness_mm


# ------------------------------------------------------------ the plate's place on the bench


def rim_reach_mm(element: object, height_mm: float | None = None) -> float:
    """How far (mm) a tilted plate reaches along the axis beyond each of its untilted faces,
    counting its face out to ``height_mm`` from its centre (its whole rim if None); 0 for
    anything else.

    A plate of thickness t and radius R turned by i about its centre reaches
    ``R sin(i) + (t / 2) cos(i)`` either side of its centre, ``R sin(i) - (t / 2)(1 - cos(i))``
    beyond the faces it has untilted. Within ``height_mm`` (h) of the axis, as a narrower
    neighbour sees it, the face's point that reaches furthest is ``(h + (t / 2) sin(i)) / cos(i)``
    from the centre along the face (out to R): the tilt carries the face's outer part past the
    neighbour's rim. Neighbours are kept that much further away (``gaps.closest_sag_difference_mm``).
    """
    if not isinstance(element, PlacedLens) or not element.is_tilted:
        return 0.0
    tilt = math.radians(total_tilt_deg(element.tilt_x_deg, element.tilt_y_deg))
    half_thickness_mm = 0.5 * element.thickness
    along_face_mm = element.semi_aperture
    if height_mm is not None:
        within_mm = (height_mm + half_thickness_mm * math.sin(tilt)) / math.cos(tilt)
        along_face_mm = min(along_face_mm, within_mm)
    reach_mm = along_face_mm * math.sin(tilt) - half_thickness_mm * (1.0 - math.cos(tilt))
    return max(0.0, reach_mm)


@dataclass(frozen=True)
class PlateSection:
    """How a tilted plate is drawn in the side view, as (z, y) arrays (``plate_section``).

    Attributes
    ----------
    body : (numpy.ndarray, numpy.ndarray)
        The plate cut through its centre by the plane of the view, closed.
    near_rims, far_rims : list of (numpy.ndarray, numpy.ndarray)
        For a plate tilted about y (across the view), the halves of its two faces' rims nearer
        the viewer and further away: drawn solid and faint, so that which way it leans shows.
        Empty for a plate tilted about x, which leans in the plane of the view.
    """

    body: tuple[np.ndarray, np.ndarray]
    near_rims: list[tuple[np.ndarray, np.ndarray]]
    far_rims: list[tuple[np.ndarray, np.ndarray]]


def plate_section(lens: PlacedLens, point_count: int = 60) -> PlateSection:
    """A tilted plate as the side view draws it (``PlateSection``).

    The viewer looks along +x, with z to the right and y up (``plot_geometry``). Tilted about
    x, the plate is a slab turned in the view. Tilted about y, the cut through its centre is a
    slab ``1 / cos`` of the tilt thicker, and its rims are ellipses either side: the half of
    each nearer the viewer (at negative x) solid, the other faint.
    """
    centre_z = lens.z + 0.5 * lens.thickness
    half_thickness, radius = 0.5 * lens.thickness, lens.semi_aperture
    turn = rotation_xy(lens.tilt_x_deg, lens.tilt_y_deg)
    if lens.tilt_y_deg == 0.0:
        corners = (
            np.array(
                [
                    [0.0, radius, -half_thickness],
                    [0.0, radius, half_thickness],
                    [0.0, -radius, half_thickness],
                    [0.0, -radius, -half_thickness],
                ]
            )
            @ turn.T
        )
        z = np.append(corners[:, 2], corners[0, 2]) + centre_z
        y = np.append(corners[:, 1], corners[0, 1])
        return PlateSection((z, y), [], [])
    # Where the view's plane (x = 0) cuts each face: z = (face's own z) / cos(tilt).
    half_cut = half_thickness / float(turn[2, 2])
    body_z = centre_z + np.array([-half_cut, half_cut, half_cut, -half_cut, -half_cut])
    body_y = np.array([radius, radius, -radius, -radius, radius])
    near: list[tuple[np.ndarray, np.ndarray]] = []
    far: list[tuple[np.ndarray, np.ndarray]] = []
    angles = np.linspace(0.0, 2.0 * math.pi, 2 * point_count + 1)
    for face_z in (-half_thickness, half_thickness):
        rim = (
            np.stack(
                [radius * np.cos(angles), radius * np.sin(angles), np.full_like(angles, face_z)],
                axis=1,
            )
            @ turn.T
        )
        nearer = rim[:, 0] <= 0.0
        for wanted, pieces in ((True, near), (False, far)):
            # The half wanted, as one run of points (the circle starts at x > 0 or x < 0).
            chosen = np.roll(rim, -int(np.argmax(nearer == wanted)), axis=0)
            run = chosen[: int(np.sum(nearer == wanted))]
            pieces.append((centre_z + run[:, 2], run[:, 1]))
    return PlateSection((body_z, body_y), near, far)


def _misaligned_ids(state: OpticalState) -> Mapping[str, object]:
    """The misalignments of a tolerance analysis's copy, by element id (``perturbation``)."""
    return getattr(state, "misalignments", None) or {}
