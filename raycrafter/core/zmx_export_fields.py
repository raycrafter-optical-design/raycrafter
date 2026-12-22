"""The fields that Save ZMX writes: beam angles, object heights and vignetting factors.

A Zemax file has one list of fields for every wavelength, so each angle (or object height) is
written once. On a bench that is the same on both sides of the axis, a beam at -3 degrees does
what one at +3 does, so the file gets the size of the angle only. On any other bench the sign
says which way the light goes, and is kept (#518). ``signs_matter`` decides, for x and for y,
from the whole bench: a tilted plate, a fold mirror, a scanner or an off-axis parabola makes the
two sides differ across its tilt, and an obstruction off the axis, or some spiders, too.

Object points on a bench that is round about the axis are written at their distance from it, in
y; on any other, with their x and y (a point off the axis in x sees another section of a
cylindrical lens than one in y).

This module has no Qt code and does not use Optiland.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from raycrafter.core.cylinders import is_shaped
from raycrafter.core.image_surface import image_shape
from raycrafter.core.obstructions import vane_angles_deg
from raycrafter.core.state import (
    AnyElement,
    BeamField,
    MirrorShape,
    ObjectPoint,
    ObstructionShape,
    OpticalState,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)

SAME_DIRECTION = 1e-9  # a direction cosine (or a sum of angles, degrees) this small is 0

Pair = tuple[float, float]  # a field's angles (degrees) or heights (mm): in y, then in x


def signs_matter(state: OpticalState) -> tuple[bool, bool]:
    """Whether a field's sign matters in x, and in y: whether something on the bench is not its
    own mirror image left to right (x), or up and down (y).

    Give it the whole bench, with its fold mirrors and its plates tilted.
    """
    in_x = in_y = False
    for element in state.elements:
        element_x, element_y = _one_sided(element)
        in_x, in_y = in_x or element_x, in_y or element_y
    return in_x, in_y


def _one_sided(element: AnyElement) -> tuple[bool, bool]:
    """Whether an element differs from its mirror image in x, and in y."""
    if isinstance(element, PlacedLens):
        return element.tilt_y_deg != 0.0, element.tilt_x_deg != 0.0  # about y it leans in x
    if isinstance(element, PlacedMirror):
        if element.incidence_deg == 0.0 and not element.is_off_axis:
            return False, False  # a curved or flat mirror at normal incidence
        if element.shape == MirrorShape.POLYGON:
            return True, True  # its plate need not be the same on both sides
        turn = math.radians(element.turn_deg)
        return abs(math.cos(turn)) > SAME_DIRECTION, abs(math.sin(turn)) > SAME_DIRECTION
    if isinstance(element, PlacedObstruction) and not element.blocks_nothing:
        in_x, in_y = element.centre_x_mm != 0.0, element.centre_y_mm != 0.0
        if element.has_vanes:
            angles = vane_angles_deg(element)
            in_x = in_x or not _same_directions(angles, 180.0 - angles)
            in_y = in_y or not _same_directions(angles, -angles)
        return in_x, in_y
    return False, False


def _same_directions(first_deg: np.ndarray, second_deg: np.ndarray) -> bool:
    """Whether two sets of directions (degrees) are the same, whatever their order."""
    apart = np.abs((first_deg[:, None] - second_deg[None, :] + 180.0) % 360.0 - 180.0)
    return bool(np.all(apart.min(axis=1) < SAME_DIRECTION))


def is_round_about_axis(state: OpticalState) -> bool:
    """Whether the bench is the same however it is turned about the axis."""
    if any(signs_matter(state)):
        return False
    if not image_shape(state).is_spherical:
        return False
    for element in state.elements:
        if isinstance(element, PlacedLens) and is_shaped(element):
            return False
        if isinstance(element, PlacedObstruction) and not element.blocks_nothing:
            if element.has_vanes or element.shape != ObstructionShape.ROUND:
                return False
    return True


def exported_tilts(state: OpticalState) -> list[Pair]:
    """The beam angles (y, x; degrees) of the exported fields, each pair once, in their order
    (by y, then x). Without their signs where these make no difference (``signs_matter``).

    With vignetting factors the signs are always kept, as a beam's factors say which side of
    its pupil it takes.
    """
    return _in_order(exported_tilt(state, beam) for beam in _beams(state))


def exported_tilt(state: OpticalState, beam: BeamField) -> Pair:
    """The angles (y, x; degrees) a beam is written with (``exported_tilts``)."""
    in_x, in_y = signs_matter(state)
    if any(not other.vignetting.is_default for other in _beams(state)):
        in_x = in_y = True
    return _signed(beam.angle_deg, in_y), _signed(beam.angle_x_deg, in_x)


def exported_heights(state: OpticalState) -> list[Pair]:
    """The object heights (y, x; mm) of the exported fields, each pair once, in their order
    (by y, then x). Each point's distance from the axis, in y, on a bench that is round about
    it (``is_round_about_axis``)."""
    return _in_order(exported_height(state, point) for point in _points(state))


def exported_height(state: OpticalState, point: ObjectPoint) -> Pair:
    """The heights (y, x; mm) an object point is written with (``exported_heights``)."""
    if is_round_about_axis(state):
        return float(np.hypot(point.height_x_mm, point.height_y_mm)), 0.0
    in_x, in_y = signs_matter(state)
    return _signed(point.height_y_mm, in_y), _signed(point.height_x_mm, in_x)


def loses_a_side(state: OpticalState) -> bool:
    """Whether some field is written on another side of the axis than it is on."""
    return any(
        exported_tilt(state, beam) != (beam.angle_deg, beam.angle_x_deg) for beam in _beams(state)
    ) or any(
        exported_height(state, point) != (point.height_y_mm, point.height_x_mm)
        for point in _points(state)
    )


def write_vignetting_factors(lines: list[str], state: OpticalState) -> list[str]:
    """Write the beams' vignetting factors (VDXN, VDYN, VCXN, VCYN, VANN) for each exported
    field, as those of the first beam with its angles (#222). Nothing changes while no beam
    has any, so the files of other designs stay as they are."""
    beams = _beams(state)
    if all(beam.vignetting.is_default for beam in beams):
        return lines
    first_with_tilt: dict[Pair, BeamField] = {}
    for beam in beams:
        first_with_tilt.setdefault(exported_tilt(state, beam), beam)
    columns = {
        "VDXN": "decenter_x",
        "VDYN": "decenter_y",
        "VCXN": "compress_x",
        "VCYN": "compress_y",
        "VANN": "angle_deg",
    }
    written = []
    for line in lines:
        name = line.split(" ", 1)[0]
        if name in columns:
            values = [
                getattr(first_with_tilt[tilt].vignetting, columns[name])
                for tilt in exported_tilts(state)
            ]
            line = f"{name} " + " ".join(f"{value:.16E}" for value in values)
        written.append(line)
    return written


def _beams(state: OpticalState) -> list[BeamField]:
    return [light for light in state.fields if isinstance(light, BeamField)]


def _points(state: OpticalState) -> list[ObjectPoint]:
    return [light for light in state.fields if isinstance(light, ObjectPoint)]


def _signed(value: float, keep_sign: bool) -> float:
    """The value, or its size only; never -0.0."""
    return (value if keep_sign else abs(value)) + 0.0


def _in_order(pairs: Iterable[Pair]) -> list[Pair]:
    """Each pair once, by y and then by x."""
    return sorted(set(pairs))
