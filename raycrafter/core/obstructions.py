"""Obstructions on the bench: a central obstruction and its spider vanes (#374).

An obstruction (``state.PlacedObstruction``) is an opaque body across the beam (a disc, an
ellipse or a rectangle, perhaps off the axis) held by spider vanes: a telescope's secondary
mirror, or the shadow of a Newtonian's diagonal on the light coming in. It has no thickness and
bends no light, so it is placed and moved as an aperture is (``state.is_thin_insert``). It is
never the aperture stop or the back aperture (``stop.set_stop``, ``back_aperture``).

It is traced as a flat surface that blocks the rays that meet the body or a vane
(``optic_builder``: ``blocked`` decides which). One that blocks nothing (no body, no vanes) has
no surface, as an open aperture has none. Like an open aperture it never holds two media apart
(``media.joined_gaps``): it is not an interface.

The body's outline is given in the plane across the axis, x across and y up, about its centre
(``centre_x_mm``, ``centre_y_mm``). Each vane is a strip of ``vane_width_mm`` from that centre
outwards without end, the first at ``vane_angle_deg`` from +x towards +y and the others spread
evenly round, so 4 vanes at 0 degrees make a "+" and 3 a "Y" turned on its side.

It has no Qt code.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from raycrafter.core.state import ObstructionShape, OpticalState, PlacedObstruction

SIZE_RANGE_MM = (0.0, 1000.0)  # of the body; 0 for vanes alone
SIZE_NAMES = ("diameter_mm", "width_mm", "height_mm")
CENTRE_RANGE_MM = 100.0  # the body's centre is at most this far off the axis, either way
MAX_VANE_COUNT = 12
VANE_WIDTH_RANGE_MM = (0.0, 20.0)
OUTLINE_POINTS = 64  # round the outline of a round or elliptical body, for drawing
NUMBER_SETTINGS = (*SIZE_NAMES, "centre_x_mm", "centre_y_mm", "vane_width_mm", "vane_angle_deg")


def check_obstruction(obstruction: PlacedObstruction) -> None:
    """Raise ValueError, with a reason for the user, unless the settings are valid."""
    if not math.isfinite(obstruction.z):
        raise ValueError("A position must be a finite number of mm")
    smallest, largest = SIZE_RANGE_MM
    for name in SIZE_NAMES:
        if not smallest <= getattr(obstruction, name) <= largest:  # also refuses NaN
            raise ValueError(
                f"An obstruction's {name} must be from {smallest:g} to {largest:g} mm, "
                f"not {getattr(obstruction, name)!r}"
            )
    for name in ("centre_x_mm", "centre_y_mm"):
        if not abs(getattr(obstruction, name)) <= CENTRE_RANGE_MM:
            raise ValueError(
                f"An obstruction's {name} must be within {CENTRE_RANGE_MM:g} mm of the axis, "
                f"not {getattr(obstruction, name)!r}"
            )
    if not 0 <= obstruction.vane_count <= MAX_VANE_COUNT:
        raise ValueError(
            f"An obstruction has from 0 to {MAX_VANE_COUNT} vanes, not {obstruction.vane_count!r}"
        )
    lowest, highest = VANE_WIDTH_RANGE_MM
    if not lowest <= obstruction.vane_width_mm <= highest:
        raise ValueError(
            f"A vane's width must be from {lowest:g} to {highest:g} mm, "
            f"not {obstruction.vane_width_mm!r}"
        )
    if not math.isfinite(obstruction.vane_angle_deg):
        raise ValueError("The vanes' angle must be a finite number of degrees")


def make_obstruction(z: float, **settings: Any) -> PlacedObstruction:
    """An obstruction at ``z`` (mm), not yet on the bench.

    Parameters
    ----------
    z : float
        Its position.
    **settings
        Any of ``shape`` (an ``ObstructionShape`` or its value), ``diameter_mm``, ``width_mm``,
        ``height_mm``, ``centre_x_mm``, ``centre_y_mm``, ``vane_count``, ``vane_width_mm``,
        ``vane_angle_deg`` and ``label`` (see ``PlacedObstruction``). The default is a disc of
        3 mm held by 4 vanes of 1 mm at 45 degrees (an "x").

    Raises
    ------
    ValueError
        As ``check_obstruction``, or for a shape or setting that does not exist.
    """
    obstruction = PlacedObstruction(z=float(z))
    _apply(obstruction, settings)
    return obstruction


def set_obstruction(state: OpticalState, element_index: int, **settings: Any) -> None:
    """Change some settings of an obstruction on the bench (as for ``make_obstruction``).

    Raises
    ------
    IndexError
        If there is no such element.
    ValueError
        If the element is not an obstruction, or as ``make_obstruction``. Nothing is changed
        then.
    """
    if not 0 <= element_index < len(state.elements):
        raise IndexError(f"There is no element {element_index}")
    element = state.elements[element_index]
    if not isinstance(element, PlacedObstruction):
        raise ValueError(f"Element {element_index} ({element.name}) is not an obstruction")
    _apply(copy.copy(element), settings)  # tried on a copy first
    _apply(element, settings)


def obstruction_settings(obstruction: PlacedObstruction) -> dict[str, Any]:
    """The obstruction's shape, sizes, place and vanes (not its name) as keyword arguments for
    ``make_obstruction``, e.g. to make another like it."""
    return {
        "shape": obstruction.shape,
        **{name: getattr(obstruction, name) for name in NUMBER_SETTINGS},
        "vane_count": obstruction.vane_count,
    }


def _apply(obstruction: PlacedObstruction, settings: dict[str, Any]) -> None:
    """Change the obstruction's settings and check them."""
    for name, value in settings.items():
        if name == "shape":
            try:
                obstruction.shape = ObstructionShape(value)
            except ValueError:
                names = ", ".join(shape.value for shape in ObstructionShape)
                raise ValueError(
                    f"An obstruction's shape is one of {names}, not {value!r}"
                ) from None
        elif name == "label":
            obstruction.label = "" if value is None else str(value).strip()
        elif name == "vane_count":
            if isinstance(value, bool) or not float(value).is_integer():
                raise ValueError(f"The number of vanes must be a whole number, not {value!r}")
            obstruction.vane_count = int(value)
        elif name in NUMBER_SETTINGS:
            try:
                setattr(obstruction, name, float(value))
            except (TypeError, ValueError):
                raise ValueError(
                    f"An obstruction's {name} must be a number, not {value!r}"
                ) from None
        else:
            raise ValueError(f"An obstruction has no setting {name!r}")
    check_obstruction(obstruction)
    obstruction.vane_angle_deg %= 360.0
    if obstruction.vane_angle_deg == 360.0:  # as a tiny negative angle rounds to
        obstruction.vane_angle_deg = 0.0


def has_obstructions(state: OpticalState) -> bool:
    """True if the bench has an obstruction that blocks any light (one with a surface)."""
    return any(
        isinstance(element, PlacedObstruction) and element.surface_count
        for element in state.elements
    )


def has_spider_vanes(state: OpticalState) -> bool:
    """True if an obstruction on the bench has vanes that block light."""
    return any(
        isinstance(element, PlacedObstruction) and element.has_vanes for element in state.elements
    )


# Why the image simulation, which traces one radius of the scene and turns it round the axis,
# refuses an obstruction that is not the same all round it.
IMAGE_SIMULATION_REASON = (
    "An obstruction with vanes, off the axis or not round is not the same all round the axis, "
    "and a picture is made from one radius of the scene turned round it: not yet with one"
)


def is_round_about_axis(obstruction: PlacedObstruction) -> bool:
    """True if the obstruction is the same all round the axis: a centred disc with no vanes (or
    one that blocks nothing)."""
    if obstruction.blocks_nothing:
        return True
    return (
        not obstruction.has_vanes
        and obstruction.shape == ObstructionShape.ROUND
        and obstruction.centre_x_mm == 0.0
        and obstruction.centre_y_mm == 0.0
    )


def image_simulation_reason(state: OpticalState) -> str:
    """``IMAGE_SIMULATION_REASON`` if an obstruction on the bench is not the same all round the
    axis (``is_round_about_axis``), else ""."""
    if all(
        is_round_about_axis(element)
        for element in state.elements
        if isinstance(element, PlacedObstruction)
    ):
        return ""
    return IMAGE_SIMULATION_REASON


# ------------------------------------------------------------------------------- geometry


def vane_angles_deg(obstruction: PlacedObstruction) -> np.ndarray:
    """The direction of each vane from the body's centre (degrees from +x towards +y)."""
    count = obstruction.vane_count if obstruction.has_vanes else 0
    return obstruction.vane_angle_deg + 360.0 * np.arange(count) / max(count, 1)


def in_body(
    obstruction: PlacedObstruction, x: np.ndarray, y: np.ndarray, shrink_mm: float = 0.0
) -> np.ndarray:
    """Boolean for each point (x, y in mm across the axis): True inside the body, whose edge
    is pulled in by ``shrink_mm`` (one for all points, or one for each; negative pushes it
    out)."""
    x_from_centre = np.asarray(x, dtype=float) - obstruction.centre_x_mm
    y_from_centre = np.asarray(y, dtype=float) - obstruction.centre_y_mm
    if not obstruction.has_body:
        return np.zeros(np.broadcast(x_from_centre, y_from_centre).shape, dtype=bool)
    half_width = np.maximum(obstruction.half_width_mm - shrink_mm, 1e-300)
    half_height = np.maximum(obstruction.half_height_mm - shrink_mm, 1e-300)
    if obstruction.shape == ObstructionShape.RECTANGLE:
        return (np.abs(x_from_centre) <= half_width) & (np.abs(y_from_centre) <= half_height)
    with np.errstate(over="ignore"):  # a body shrunk to nothing: inf, so outside
        return (x_from_centre / half_width) ** 2 + (y_from_centre / half_height) ** 2 <= 1.0


def on_vane(
    obstruction: PlacedObstruction, x: np.ndarray, y: np.ndarray, shrink_mm: float = 0.0
) -> np.ndarray:
    """Boolean for each point (x, y in mm across the axis): True on a vane, whose sides are
    pulled in by ``shrink_mm``."""
    x_from_centre = np.asarray(x, dtype=float) - obstruction.centre_x_mm
    y_from_centre = np.asarray(y, dtype=float) - obstruction.centre_y_mm
    hit = np.zeros(np.broadcast(x_from_centre, y_from_centre).shape, dtype=bool)
    half_width = 0.5 * obstruction.vane_width_mm - shrink_mm
    for angle in np.radians(vane_angles_deg(obstruction)):
        along = x_from_centre * math.cos(angle) + y_from_centre * math.sin(angle)
        across = -x_from_centre * math.sin(angle) + y_from_centre * math.cos(angle)
        hit |= (along >= 0.0) & (np.abs(across) <= half_width)
    return hit


def blocked(
    obstruction: PlacedObstruction, x: np.ndarray, y: np.ndarray, shrink_mm: float = 0.0
) -> np.ndarray:
    """Boolean for each point (x, y in mm across the axis): True where the obstruction blocks
    the light, on its body or a vane. ``shrink_mm`` pulls every edge in by that much (see
    ``optic_apertures.RIM_TOLERANCE_MM``)."""
    return in_body(obstruction, x, y, shrink_mm) | on_vane(obstruction, x, y, shrink_mm)


def body_outline_mm(obstruction: PlacedObstruction) -> tuple[np.ndarray, np.ndarray]:
    """The body's outline across the axis, closed (x, y in mm), for drawing; empty if it has
    no body."""
    if not obstruction.has_body:
        return np.empty(0), np.empty(0)
    half_width, half_height = obstruction.half_width_mm, obstruction.half_height_mm
    if obstruction.shape == ObstructionShape.RECTANGLE:
        x = np.array([-1.0, 1.0, 1.0, -1.0, -1.0]) * half_width
        y = np.array([-1.0, -1.0, 1.0, 1.0, -1.0]) * half_height
    else:
        turn = np.linspace(0.0, 2.0 * math.pi, OUTLINE_POINTS + 1)
        x, y = half_width * np.cos(turn), half_height * np.sin(turn)
    return x + obstruction.centre_x_mm, y + obstruction.centre_y_mm


def vane_outlines_mm(
    obstruction: PlacedObstruction, reach_mm: float
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each vane as a closed outline across the axis (x, y in mm), from the body's centre to
    ``reach_mm`` from the axis, for drawing (a vane itself has no end)."""
    outlines = []
    half_width = 0.5 * obstruction.vane_width_mm
    centre = np.array([obstruction.centre_x_mm, obstruction.centre_y_mm])
    for angle in np.radians(vane_angles_deg(obstruction)):
        along = np.array([math.cos(angle), math.sin(angle)])
        across = np.array([-along[1], along[0]])
        length = _distance_to_circle(centre, along, reach_mm)
        corners = [
            centre - half_width * across,
            centre + length * along - half_width * across,
            centre + length * along + half_width * across,
            centre + half_width * across,
            centre - half_width * across,
        ]
        points = np.array(corners)
        outlines.append((points[:, 0], points[:, 1]))
    return outlines


def _distance_to_circle(start: np.ndarray, direction: np.ndarray, radius_mm: float) -> float:
    """How far from ``start`` along ``direction`` (a unit vector) a circle about the axis of
    ``radius_mm`` is; 0 if the start is outside it."""
    along = float(start @ direction)
    inside = along**2 - float(start @ start) + radius_mm**2
    if inside <= 0.0:
        return 0.0
    return max(-along + math.sqrt(inside), 0.0)


MINIMUM_REACH_MM = 5.0  # the vanes are drawn at least this far from the axis


def drawn_reach_mm(state: OpticalState, obstruction: PlacedObstruction) -> float:
    """How far from the axis (mm) the vanes are drawn: as far as the widest lens reaches, and
    past the body. A vane itself has no end: it runs to the mount."""
    lenses = [lens.semi_aperture for lens in state.lenses]
    body_reach = math.hypot(obstruction.centre_x_mm, obstruction.centre_y_mm) + max(
        obstruction.half_width_mm, obstruction.half_height_mm
    )
    return max([MINIMUM_REACH_MM, body_reach, *lenses])


def side_profile_mm(
    obstruction: PlacedObstruction, reach_mm: float
) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """What the side view (the y-z plane, seen from the side) draws of it: the span in y of
    the body, and that of the vanes; None for what it does not have. A vane seen from the
    side spans from its start to its end in y, whatever its angle."""
    body = y_extent_mm(obstruction) if obstruction.has_body else None
    if not obstruction.has_vanes:
        return body, None
    heights = np.concatenate([y for _, y in vane_outlines_mm(obstruction, reach_mm)])
    return body, (float(heights.min()), float(heights.max()))


def y_extent_mm(obstruction: PlacedObstruction) -> tuple[float, float]:
    """The lowest and highest y of the body (mm), as the side view sees it; (centre, centre)
    if it has no body."""
    centre, half = obstruction.centre_y_mm, obstruction.half_height_mm
    if not obstruction.has_body:
        return centre, centre
    return centre - half, centre + half


def description(obstruction: PlacedObstruction) -> str:
    """The obstruction in a few words, e.g. "Ø3 mm, 4 vanes of 1 mm" or "10 x 6 mm
    rectangle, 2.5 mm off, no vanes", for lists and tags."""
    if not obstruction.has_body:
        body = "no body"
    elif obstruction.shape == ObstructionShape.ROUND:
        body = f"Ø{obstruction.diameter_mm:g} mm"
    else:
        body = f"{obstruction.width_mm:g} × {obstruction.height_mm:g} mm {obstruction.shape}"
    off = math.hypot(obstruction.centre_x_mm, obstruction.centre_y_mm)
    if off > 0.0:
        body += f", {off:.3g} mm off"
    if not obstruction.has_vanes:
        return f"{body}, no vanes"
    vanes = "vane" if obstruction.vane_count == 1 else "vanes"
    return f"{body}, {obstruction.vane_count} {vanes} of {obstruction.vane_width_mm:g} mm"
