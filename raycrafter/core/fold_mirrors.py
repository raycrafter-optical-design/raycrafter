"""Flat fold mirrors on the bench: making them, setting them, and the face in path coordinates.

A fold mirror (``state.PlacedMirror``) is an element of the bench with no thickness along the
light path. The design stays a straight path: the mirror is traced as a tilted flat surface in
air that blocks rays outside its outline (``optic_builder``), so no reflection is traced and
every distance and result is as it would be without it, but for the light it blocks: what
misses the face, or would meet its back.
Where the folded path is in space is worked out apart from the tracing, for drawing and files.

It is placed and moved as an aperture is (``state.is_thin_insert``): it may go into a locked gap
or an assembly. It is never the aperture stop or the back aperture, and an assembly that holds
one cannot be turned round. Nothing keeps a tilted face clear of its neighbours.

It has no Qt code.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from raycrafter.core.state import MirrorShape, OpticalState, PlacedMirror

# The axis meets the face at (lowest, highest); nearly along the normal, the light would go
# back the way it came, and nearly along the face it would miss it.
INCIDENCE_RANGE_DEG = (5.0, 85.0)
SIZE_RANGE_MM = (0.1, 1000.0)
SIZE_NAMES = ("diameter_mm", "width_mm", "length_mm")
RIM_POINTS = 64  # of a round or elliptical face


def check_mirror(mirror: PlacedMirror) -> None:
    """Raise ValueError, with a reason for the user, unless the mirror's settings are valid."""
    if not math.isfinite(mirror.z):
        raise ValueError("A position must be a finite number of mm")
    lowest, highest = INCIDENCE_RANGE_DEG
    if not lowest <= mirror.incidence_deg <= highest:  # also refuses NaN
        raise ValueError(
            f"A mirror's angle of incidence must be from {lowest:g} to {highest:g} degrees, "
            f"not {mirror.incidence_deg!r}"
        )
    if not math.isfinite(mirror.turn_deg):
        raise ValueError("The direction a mirror turns the light must be a finite angle")
    smallest, largest = SIZE_RANGE_MM
    for name in SIZE_NAMES:
        if not smallest <= getattr(mirror, name) <= largest:
            raise ValueError(
                f"A mirror's {name} must be from {smallest:g} to {largest:g} mm, "
                f"not {getattr(mirror, name)!r}"
            )


def make_mirror(z: float, **settings: Any) -> PlacedMirror:
    """A fold mirror at ``z`` (mm), not yet on the bench.

    Parameters
    ----------
    z : float
        Where the axis meets its face.
    **settings
        Any of ``incidence_deg``, ``turn_deg``, ``shape`` (a ``MirrorShape`` or its value),
        ``diameter_mm``, ``width_mm``, ``length_mm`` and ``label`` (see ``PlacedMirror``).

    Raises
    ------
    ValueError
        As ``check_mirror``, or for a shape or setting that does not exist.
    """
    mirror = PlacedMirror(z=float(z))
    _apply(mirror, settings)
    return mirror


def set_mirror(state: OpticalState, element_index: int, **settings: Any) -> None:
    """Change some settings of a mirror on the bench (as for ``make_mirror``).

    Raises
    ------
    IndexError
        If there is no such element.
    ValueError
        If the element is not a mirror, or as ``make_mirror``. Nothing is changed then.
    """
    if not 0 <= element_index < len(state.elements):
        raise IndexError(f"There is no element {element_index}")
    element = state.elements[element_index]
    if not isinstance(element, PlacedMirror):
        raise ValueError(f"Element {element_index} ({element.name}) is not a fold mirror")
    _apply(copy.copy(element), settings)  # tried on a copy first
    _apply(element, settings)


def mirror_settings(mirror: PlacedMirror) -> dict[str, Any]:
    """The mirror's shape, angles and sizes (not its name) as keyword arguments for
    ``make_mirror``, e.g. to make another like it."""
    return {
        "shape": mirror.shape,
        "incidence_deg": mirror.incidence_deg,
        "turn_deg": mirror.turn_deg,
        **{name: getattr(mirror, name) for name in SIZE_NAMES},
    }


def _apply(mirror: PlacedMirror, settings: dict[str, Any]) -> None:
    """Change the mirror's settings and check them."""
    for name, value in settings.items():
        if name == "shape":
            try:
                mirror.shape = MirrorShape(value)
            except ValueError:
                names = ", ".join(shape.value for shape in MirrorShape)
                raise ValueError(f"A mirror's shape is one of {names}, not {value!r}") from None
        elif name == "label":
            mirror.label = "" if value is None else str(value).strip()
        elif name in ("incidence_deg", "turn_deg", *SIZE_NAMES):
            try:
                setattr(mirror, name, float(value))
            except (TypeError, ValueError):
                raise ValueError(f"A mirror's {name} must be a number, not {value!r}") from None
        else:
            raise ValueError(f"A mirror has no setting {name!r}")
    check_mirror(mirror)
    mirror.turn_deg %= 360.0
    if mirror.turn_deg == 360.0:  # as a tiny negative angle rounds to
        mirror.turn_deg = 0.0


def face_axes(mirror: PlacedMirror) -> np.ndarray:
    """The face's own axes in path coordinates, as the columns of a 3x3 matrix: across the
    tilt, along it, and the normal on the side the light goes on to (unfolded).

    The matrix turns the path's axes by ``incidence_deg`` about x and then by
    ``turn_deg`` - 90 degrees about z, as ``optic_builder`` has Optiland do.
    """
    tilt = math.radians(mirror.incidence_deg)
    turn = math.radians(mirror.turn_deg - 90.0)
    about_x = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(tilt), -math.sin(tilt)],
            [0.0, math.sin(tilt), math.cos(tilt)],
        ]
    )
    about_z = np.array(
        [
            [math.cos(turn), -math.sin(turn), 0.0],
            [math.sin(turn), math.cos(turn), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    return about_z @ about_x


def rim_points(mirror: PlacedMirror) -> np.ndarray:
    """The outline of the face in path coordinates (mm): n x 3 points, closed."""
    if mirror.shape == MirrorShape.RECTANGLE:
        across = np.array([-1.0, 1.0, 1.0, -1.0, -1.0])
        along = np.array([-1.0, -1.0, 1.0, 1.0, -1.0])
    else:
        angle = np.linspace(0.0, 2.0 * np.pi, RIM_POINTS + 1)
        across, along = np.cos(angle), np.sin(angle)
    on_face = np.column_stack(
        [across * mirror.half_width_mm, along * mirror.half_length_mm, np.zeros_like(across)]
    )
    return on_face @ face_axes(mirror).T + np.array([0.0, 0.0, mirror.z])
