"""A tilted flat mirror that sends the light back, in a Zemax file (#588).

Such a mirror (``PlacedMirror.tilt_deg``) turns the light by twice its tilt while the axis, and the
lenses along it, stay where they are. In the file it stands between two coordinate breaks, the second
of which undoes the first::

    COORDBRK  tilt a about x and b about y (PARM 3 and 4), thickness 0
    MIRROR    a flat standard surface, thickness 0
    COORDBRK  -a and -b in the reverse order (PARM 6 = 1), then the thickness to the next surface

The breaks round a fold mirror are equal instead, which takes the axis along with the light
(``zmx_fold_export``). A round mirror needs no turn about z, so the two tilts say every direction.

``zmx_fold_export`` writes the surfaces and ``zmx_unfold`` reads them; this module has the angles both
ways. As there, Zemax's z points against the light after an odd number of mirrors. It has no Qt code
and does not use Optiland.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from raycrafter.core.fold_mirrors import TILT_RANGE_DEG
from raycrafter.core.state import PlacedMirror

SAME_FRAME = 1e-9  # two breaks undo each other if their matrices do to this
ANGLE_DIGITS = 9  # decimals kept when an angle is worked out from a tilt

TiltedNormal = tuple[float, float, float]  # the mirror's own z axis in the file's axes there


def break_tilts_deg(mirror: PlacedMirror, mirrors_passed: int) -> tuple[float, float]:
    """The tilts about x and then y (degrees) of the break in front of a tilted mirror.

    The mirror's normal in the path's axes is ``n = sin(tilt) t - cos(tilt) z`` with t the
    direction ``turn_deg`` (``PlacedMirror``); the break turns the file's z axis onto it, either
    way along it.
    """
    tilt, turn = math.radians(mirror.tilt_deg), math.radians(mirror.turn_deg)
    sign = 1.0 if mirrors_passed % 2 == 1 else -1.0
    # A direction along x or y leaves a rounding error in the other, which would be written
    normal_x, normal_y = (
        0.0 if abs(part) < 1e-15 else sign * math.sin(tilt) * part
        for part in (math.cos(turn), math.sin(turn))
    )
    about_y = math.asin(normal_x)
    about_x = math.atan2(-normal_y, math.cos(tilt))
    return tuple(  # type: ignore[return-value]
        round(math.degrees(angle), 12) + 0.0 for angle in (about_x, about_y)
    )


def read_tilted_mirror(
    surfaces: list[Any], index: int, parm: Callable[[Any, int], float]
) -> TiltedNormal | None:
    """The normal of the flat mirror between the break at ``index`` and one that undoes it, as the
    direction of its own z axis; None if that is not what is there, or it is tilted too far.

    ``parm(surface, n)`` reads a break's ``PARM n``; surfaces are ``zmx_unfold``'s.
    """
    if index + 3 > len(surfaces) - 1:
        return None
    first, mirror, second = surfaces[index : index + 3]
    if first.kind != "COORDBRK" or second.kind != "COORDBRK" or not mirror.is_mirror:
        return None
    is_flat = mirror.kind == "STANDARD" and mirror.number_after("CURV") == 0.0
    if not is_flat or max(abs(first.thickness_mm), abs(mirror.thickness_mm)) > SAME_FRAME:
        return None
    if any(abs(parm(each, number)) > SAME_FRAME for each in (first, second) for number in (1, 2)):
        return None  # decentred
    turned = _break_matrix(first, parm)
    if np.abs(turned @ _break_matrix(second, parm) - np.eye(3)).max() > SAME_FRAME:
        return None
    normal = turned[:, 2]
    largest_tilt = math.radians(TILT_RANGE_DEG[1]) + SAME_FRAME
    if math.hypot(normal[0], normal[1]) > math.sin(largest_tilt) or normal[2] <= 0.0:
        return None
    return tuple(float(part) for part in normal)  # type: ignore[return-value]


def tilt_and_turn(normal: TiltedNormal, mirrors_passed: int) -> tuple[float, float]:
    """A mirror's ``tilt_deg`` and ``turn_deg`` from its normal: ``break_tilts_deg`` undone."""
    across = math.hypot(normal[0], normal[1])
    tilt = round(math.degrees(math.atan2(across, normal[2])), ANGLE_DIGITS)
    if tilt == 0.0:
        return 0.0, 90.0  # square to the axis: no direction to turn to
    sign = 1.0 if mirrors_passed % 2 == 1 else -1.0
    turn = math.degrees(math.atan2(sign * normal[1], sign * normal[0]))
    return tilt, round(turn, ANGLE_DIGITS) % 360.0


def _break_matrix(surface: Any, parm: Callable[[Any, int], float]) -> np.ndarray:
    """The axes a coordinate break turns to, as columns: tilts about its x, then y, then z, or
    the reverse with the order flag (``PARM 6``) set."""
    x, y, z = (math.radians(parm(surface, number)) for number in (3, 4, 5))
    about_x = np.array(
        [[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]], dtype=float
    )
    about_y = np.array(
        [[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]], dtype=float
    )
    about_z = np.array(
        [[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]], dtype=float
    )
    if parm(surface, 6) != 0.0:
        return about_z @ about_y @ about_x
    return about_x @ about_y @ about_z
