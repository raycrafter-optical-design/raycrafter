"""Colouring rays by their height in the pupil, to show what a ray fan is (#360).

A teaching view, as on the spherical aberration teaching page: one field is drawn with
``HEIGHT_RAY_COUNT`` rays across its pupil, and each ray takes a colour from its distance
from the middle of the pupil (its "height"), so the rays at +h and -h share a colour. The
chief ray (height 0) is the first colour. The same colours mark

- the side view's rays;
- the rings of the spot diagram that pass through those heights (the others are faint), since
  every ray of a ring has the same height in the pupil;
- the points of the ray fan at those heights.

Each height has a number, its "class": 0 for the chief ray up to ``HEIGHT_RAY_COUNT // 2``
for the rim. Nothing here changes the design: the window draws ``HEIGHT_RAY_COUNT`` rays in
place of ``OpticalState.rays_per_field`` while the view is on.

It has no Qt code.
"""

from __future__ import annotations

import numpy as np

from raycrafter.core.analysis import RayFanResult
from raycrafter.core.state import OpticalState

HEIGHT_RAY_COUNT = 7  # the chief ray and three heights each side of it
HEIGHT_CLASS_COUNT = HEIGHT_RAY_COUNT // 2 + 1
NO_CLASS = -1  # a spot point between the coloured rings
# A spot ray is on a coloured ring if its pupil radius is this close to the ring's (rounding).
RADIUS_TOLERANCE = 1e-6

ONE_FIELD_REASON = "Needs exactly one field"
LIGHT_GUIDE_REASON = "Not for a light guide"


def colour_by_height_reason(state: OpticalState) -> str:
    """Why the rays cannot be coloured by height for this design; "" if they can.

    It needs exactly one field, whose spot the rings belong to. A light guide's spot is the
    image of its core, which has no rings.
    """
    if state.light_guide is not None:
        return LIGHT_GUIDE_REASON
    if len(state.fields) != 1:
        return ONE_FIELD_REASON
    return ""


def fan_ray_classes(ray_count: int = HEIGHT_RAY_COUNT) -> np.ndarray:
    """The height class of each ray of a fan of ``ray_count`` (odd) rays from -1 to +1 across
    the pupil, as the side view draws them: 0 in the middle, rising to the edges."""
    return np.abs(np.arange(ray_count) - ray_count // 2)


def spot_ray_classes(pupil_radius: np.ndarray) -> np.ndarray:
    """The height class of each spot ray from its normalised pupil radius: the class of the
    side view's ray at that height, or ``NO_CLASS`` between them."""
    steps = np.asarray(pupil_radius, dtype=float) * (HEIGHT_CLASS_COUNT - 1)
    nearest = np.rint(steps)
    on_ring = np.abs(steps - nearest) <= RADIUS_TOLERANCE * (HEIGHT_CLASS_COUNT - 1)
    return np.where(on_ring, nearest, NO_CLASS).astype(int)


def fan_points_by_class(fan: RayFanResult) -> list[tuple[np.ndarray, np.ndarray]]:
    """For each height class, the points of the ray fan at that height: (pupil coordinate,
    error in mm), tangential then sagittal, at -h and +h (the chief ray once each).

    The fan's rays are evenly spaced in the nominal pupil coordinate; the points are read off
    the fan's lines between them, so each sits on the line drawn. A blocked ray's point is NaN.
    """
    if fan.pupil.size == 0:
        return [(np.empty(0), np.empty(0)) for _ in range(HEIGHT_CLASS_COUNT)]
    nominal = np.linspace(-1.0, 1.0, fan.pupil.size)
    sagittal_pupil = fan.pupil if fan.sagittal_pupil is None else fan.sagittal_pupil
    lines = ((fan.pupil, fan.tangential_error), (sagittal_pupil, fan.sagittal_error))
    points = []
    for height_class in range(HEIGHT_CLASS_COUNT):
        height = height_class / (HEIGHT_CLASS_COUNT - 1)
        heights = np.array([0.0]) if height_class == 0 else np.array([-height, height])
        pupils, errors = [], []
        for pupil, error in lines:
            pupils.append(np.interp(heights, nominal, pupil))
            errors.append(np.interp(heights, nominal, error))
        points.append((np.concatenate(pupils), np.concatenate(errors)))
    return points
