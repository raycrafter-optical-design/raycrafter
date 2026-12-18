"""A fold mirror's angle of incidence and turn, from the tilt of its coordinate breaks.

``zmx_unfold`` reads a fold (break, mirror, break) and calls ``incidence_and_turn``; its module
docstring has the conventions (Zemax's local z points against the light after an odd number of
mirrors), and ``zmx_fold_export._tilt`` is the inverse. Split from ``zmx_unfold`` (#380) to keep
that module under 1000 lines. It has no Qt code and does not use Optiland.
"""

from __future__ import annotations

import math

from raycrafter.core.fold_mirrors import INCIDENCE_RANGE_DEG
from raycrafter.core.zmx_errors import ZmxImportError

ZERO_TOLERANCE = 1e-9  # tilts this small count as zero (as in ``zmx_unfold``)
ANGLE_DIGITS = 9  # decimals kept when an angle is worked out from a tilt


def incidence_and_turn(
    tilt_x_deg: float, tilt_y_deg: float, mirrors_passed: int, surface_number: int
) -> tuple[float, float]:
    """The angle of incidence and turn direction (degrees) of a mirror from the file's tilt.

    The conventions are in ``zmx_unfold``'s docstring. ``mirrors_passed`` is how many mirrors
    (fold or curved) are in front of this one; ``surface_number`` (the file's, of the break
    that starts the fold) is for messages.

    Raises
    ------
    ZmxImportError
        For a tilt of 90 degrees, or an angle of incidence RayCrafter does not handle (0 is a
        flat mirror at normal incidence; otherwise ``INCIDENCE_RANGE_DEG``).
    """
    if abs(tilt_x_deg) > ZERO_TOLERANCE:
        angle = math.radians(tilt_x_deg)
        axis_in_zemax = (0.0, -math.sin(angle), math.cos(angle))  # R_x(angle) applied to z
    else:
        angle = math.radians(tilt_y_deg)
        axis_in_zemax = (math.sin(angle), 0.0, math.cos(angle))  # R_y(angle) applied to z
    sign = -1.0 if mirrors_passed % 2 == 1 else 1.0  # Zemax's z points back after a fold
    normal = [axis_in_zemax[0], axis_in_zemax[1], sign * axis_in_zemax[2]]
    if normal[2] > 0.0:
        normal = [-component for component in normal]
    if abs(normal[2]) <= ZERO_TOLERANCE:
        raise ZmxImportError(
            f"The fold at surface {surface_number} is tilted by 90 degrees: the light would "
            "graze the mirror."
        )
    incidence = round(math.degrees(math.acos(-normal[2])), ANGLE_DIGITS)
    lowest, highest = INCIDENCE_RANGE_DEG
    if incidence != 0.0 and not lowest <= incidence <= highest:
        raise ZmxImportError(
            f"The fold at surface {surface_number} has an angle of incidence of {incidence:g} "
            f"degrees; RayCrafter handles 0 or {lowest:g} to {highest:g}."
        )
    if incidence == 0.0:
        return 0.0, 90.0  # the light goes straight back: no direction to turn to
    turn = round(math.degrees(math.atan2(normal[1], normal[0])), ANGLE_DIGITS) % 360.0
    return incidence, turn
