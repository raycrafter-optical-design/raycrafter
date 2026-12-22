"""A ray fan that runs along a spider vane is moved just off it (#394).

A ray fan (``analysis.compute_ray_fan``) is a line of rays across the pupil, along y or x.
Spider vanes (``obstructions``, #374) block strips of the beam; where a fan's line lies along a
vane, the vane blocks all of the fan's rays on that side of the body (all of them, with a vane
either side), and the plot is empty. The default vanes at 45 degrees leave the x and y fans
clear, but vanes at 0 degrees (a "+") lie along both.

Zemax users move such a fan by a hair. A vane has a width, so here the fan is moved sideways
just past the vane's edge: the fan's line where it crosses the obstruction is found by tracing
it with the obstructions blocking nothing (``vane_shares.obstructions_recorded``), and if it runs along a
vane (within ``ANGLE_TOLERANCE_DEG``, and inside its width), it is moved across the pupil by
the vane's half width, the line's distance from the vane's middle and a hair
(``HAIR_SHARE``), whichever way the pupil maps onto the obstruction. The fan then shows the
aberration of the rays just beside the vane, which differs from that along it by a term of the
order of the offset (a few thousandths of the pupil for a vane of 1 mm on a beam of 200 mm).

A fan that crosses a vane at an angle loses the rays on it, as the light does: it is not moved.
Designs without vanes trace nothing more.

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from optiland.optic import Optic

from raycrafter.core import obstructions
from raycrafter.core.ray_launch import (
    launch_rays,
    trace_rays,
)
from raycrafter.core.state import AnyField, OpticalState
from raycrafter.core.vane_shares import VaneCrossing, obstructions_recorded

ANGLE_TOLERANCE_DEG = 0.01  # a fan within this of a vane's direction runs along it
HAIR_SHARE = 1e-6  # beyond the vane's edge, as a share of the fan's length on the obstruction


@dataclass(frozen=True)
class FanOffsets:
    """How far each fan is moved across the pupil (normalised pupil units), and the note for
    the plot ("" if neither is moved)."""

    tangential: float = 0.0  # the y fan, moved along x
    sagittal: float = 0.0  # the x fan, moved along y
    note: str = ""

    def pupil_points(
        self, along_y: np.ndarray, along_x: np.ndarray
    ) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
        """The pupil x and y of the y fan's rays, then the x fan's, for the places along
        each line (-1 to +1). A moved fan spans the chord of the pupil at its offset, so that
        its end rays are still inside a pupil the beam fills (its ends are then a fraction
        offset^2 / 2 of the radius short of the rim)."""
        chords = [np.sqrt(1.0 - offset**2) for offset in (self.tangential, self.sagittal)]
        return (
            (np.full_like(along_y, self.tangential), along_y * chords[0]),
            (along_x * chords[1], np.full_like(along_x, self.sagittal)),
        )


def fan_offsets(
    state: OpticalState, optic: Optic, light: AnyField, pupil: np.ndarray
) -> FanOffsets:
    """How far the y and x fans of ``light`` must be moved across the pupil to run beside,
    not along, a spider vane (see the module docstring).

    Parameters
    ----------
    state : OpticalState
        The design.
    optic : Optic
        Its system (``optic_builder.build_optic``).
    light : AnyField
        The field whose fans are drawn.
    pupil : numpy.ndarray
        The fans' normalised pupil coordinates along their own lines (-1 to +1).
    """
    if not obstructions.has_spider_vanes(state):
        return FanOffsets()
    zeros = np.zeros_like(pupil)
    launched = [
        launch_rays(state, light, optic, zeros, pupil),  # the y fan
        launch_rays(state, light, optic, pupil, zeros),  # the x fan
    ]
    offsets = []
    for rays in launched:
        with obstructions_recorded(optic) as crossings:
            trace_rays(optic, rays)
        offsets.append(
            max(
                (
                    _offset(crossing, pupil)
                    for crossing in crossings
                    if crossing.obstruction.has_vanes
                ),
                default=0.0,
            )
        )
    tangential, sagittal = offsets
    if tangential == 0.0 and sagittal == 0.0:
        return FanOffsets()
    largest = max(tangential, sagittal)
    return FanOffsets(
        tangential,
        sagittal,
        f"Fan along a spider vane: moved {largest:.2g} of the pupil off it",
    )


def _offset(crossing: VaneCrossing, pupil: np.ndarray) -> float:
    """How far (normalised pupil units) one fan must move to run beside one obstruction's vanes;
    0 if it runs along none of them."""
    obstruction = crossing.obstruction
    finite = np.isfinite(crossing.x) & np.isfinite(crossing.y)
    if np.count_nonzero(finite) < 2:
        return 0.0
    x, y, along_pupil = crossing.x[finite], crossing.y[finite], pupil[finite]
    # The fan's line on the obstruction: through the mean of its crossings, along their main
    # direction, with its length per unit of pupil.
    middle_x, middle_y = x.mean(), y.mean()
    _, _, directions = np.linalg.svd(np.column_stack([x - middle_x, y - middle_y]))
    direction_x, direction_y = directions[0]
    reach_mm = (x - middle_x) * direction_x + (y - middle_y) * direction_y
    mm_per_pupil = abs(float(np.polyfit(along_pupil, reach_mm, 1)[0]))
    if mm_per_pupil == 0.0:
        return 0.0
    fan_angle_deg = math.degrees(math.atan2(direction_y, direction_x))
    half_width_mm = 0.5 * obstruction.vane_width_mm
    hair_mm = HAIR_SHARE * mm_per_pupil * float(np.ptp(along_pupil))
    needed_mm = 0.0
    for vane_angle_deg in obstructions.vane_angles_deg(obstruction):
        # A line has no sense: 0 and 180 degrees apart are the same line.
        apart_deg = (fan_angle_deg - vane_angle_deg + 90.0) % 180.0 - 90.0
        if abs(apart_deg) > ANGLE_TOLERANCE_DEG:
            continue
        angle = math.radians(vane_angle_deg)
        # The line's distance from the vane's middle line, across the vane.
        across_mm = abs(
            -(middle_x - obstruction.centre_x_mm) * math.sin(angle)
            + (middle_y - obstruction.centre_y_mm) * math.cos(angle)
        )
        if across_mm > half_width_mm:
            continue
        # Moving the line this far either way takes it past the vane's edge.
        needed_mm = max(needed_mm, half_width_mm + across_mm + hair_mm)
    return needed_mm / mm_per_pupil
