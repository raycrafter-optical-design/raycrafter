"""The detector: a sensor's active area on the image plane, and how much light lands on it.

A design has at most one detector (``OpticalState.detector``). It lies in the image plane,
centred on the axis, so it moves with that plane and has no position of its own. It is round
or rectangular, and blocks nothing.

The light on it is counted with rays spread evenly over the area of each field's pupil
(``pupil_points``): the fraction is that of the light *launched*, so rays cut off by a lens
rim or an aperture count as lost, as do those that arrive beside the active area. The light
is taken to be uniform across the pupil, with no losses in the glass. ``analysis`` traces
the rays. With DETECTOR_RAYS the fraction is good to about half a percentage point.

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np

from raycrafter.core.gaps import MIN_IMAGE_GAP_MM
from raycrafter.core.state import Detector, DetectorShape, OpticalState

DETECTOR_RAYS = 1000  # per field, for the fraction of the light on the detector
DRAG_DETECTOR_RAYS = 300  # while something is dragged: good to about a percentage point
MAX_DETECTOR_SIZE_MM = 9999.9
GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))  # radians


def check_size(size_mm: float, name: str) -> None:
    """Raise ValueError unless this can be a detector's diameter, width or height (mm)."""
    if not (math.isfinite(size_mm) and 0.0 < size_mm <= MAX_DETECTOR_SIZE_MM):
        raise ValueError(
            f"A detector's {name} must be more than 0 and at most {MAX_DETECTOR_SIZE_MM} mm, "
            f"not {size_mm!r}"
        )


def changed_detector(
    detector: Detector,
    shape: str | None = None,
    diameter_mm: float | None = None,
    width_mm: float | None = None,
    height_mm: float | None = None,
) -> Detector:
    """A copy of ``detector`` with the given settings; what is not given keeps its value.

    Parameters
    ----------
    detector : Detector
        The one to start from.
    shape : {"round", "rectangle"}, optional
        If not given: round when only a diameter is, a rectangle when only a width or a
        height is.
    diameter_mm : float, optional
        Of a round detector.
    width_mm, height_mm : float, optional
        Of a rectangular detector: along x and along y.

    Raises
    ------
    ValueError
        If the shape is unknown, a size is not positive, or sizes of both shapes are given
        without saying which.
    """
    has_sides = width_mm is not None or height_mm is not None
    if shape is None:
        if diameter_mm is not None and has_sides:
            raise ValueError("Give a diameter (round) or a width and height (rectangle)")
        if diameter_mm is not None:
            shape = DetectorShape.ROUND
        elif has_sides:
            shape = DetectorShape.RECTANGLE
    if shape is not None and shape not in list(DetectorShape):
        allowed = ", ".join(repr(str(each)) for each in DetectorShape)
        raise ValueError(f"A detector's shape is one of {allowed}, not {shape!r}")

    sizes = {"diameter_mm": diameter_mm, "width_mm": width_mm, "height_mm": height_mm}
    changes: dict[str, Any] = {
        name: float(value) for name, value in sizes.items() if value is not None
    }
    for name, value in changes.items():
        check_size(value, name.removesuffix("_mm"))

    if shape is not None:
        changes["shape"] = DetectorShape(shape)
    return replace(detector, **changes)


def set_detector(
    state: OpticalState,
    shape: str | None = None,
    diameter_mm: float | None = None,
    width_mm: float | None = None,
    height_mm: float | None = None,
) -> Detector:
    """Put a detector on the image plane, or change the one there; return it.

    The settings are those of ``changed_detector``; a new detector starts from
    ``Detector``'s defaults. Nothing is changed if they are refused (ValueError).
    """
    state.detector = changed_detector(
        state.detector or Detector(), shape, diameter_mm, width_mm, height_mm
    )
    return state.detector


def remove_detector(state: OpticalState) -> None:
    """Take the detector off the image plane.

    Raises
    ------
    ValueError
        If there is none.
    """
    if state.detector is None:
        raise ValueError("There is no detector")
    state.detector = None


def place_detector(
    state: OpticalState,
    z_mm: float,
    max_z_mm: float = math.inf,
    image_fixed: bool = False,
    detector: Detector | None = None,
) -> bool:
    """Put the image plane at ``z_mm`` with a detector on it.

    The detector is ``detector`` if given; otherwise an existing one is kept as it is, and
    without one a default one is added.

    The plane is kept behind the last element and not beyond ``max_z_mm``. It is not moved
    if its gap is locked, or with ``image_fixed`` True (e.g. it is held at best focus).

    Returns
    -------
    bool
        False if the image plane could not be moved.
    """
    state.detector = detector or state.detector or Detector()
    if image_fixed or (state.elements and state.image_gap_locked):
        return False
    lowest_z = state.last_back_z() + MIN_IMAGE_GAP_MM if state.elements else 0.0
    state.image_z = max(min(z_mm, max_z_mm), lowest_z)
    return True


def pupil_points(ray_count: int) -> tuple[np.ndarray, np.ndarray]:
    """``ray_count`` normalised pupil coordinates, each standing for the same area.

    They lie on a sunflower (golden angle) spiral, which covers a disc evenly. The spot
    diagram's rings would count the pupil's edge too heavily.
    """
    index = np.arange(ray_count)
    radius = np.sqrt((index + 0.5) / ray_count)
    angle = index * GOLDEN_ANGLE
    return radius * np.cos(angle), radius * np.sin(angle)


def contains(detector: Detector, x_mm: np.ndarray, y_mm: np.ndarray) -> np.ndarray:
    """Boolean mask of the points of the image plane that are on the active area."""
    x_mm, y_mm = np.asarray(x_mm, dtype=float), np.asarray(y_mm, dtype=float)
    if detector.shape == DetectorShape.ROUND:
        return np.hypot(x_mm, y_mm) <= detector.half_width_mm
    return (np.abs(x_mm) <= detector.half_width_mm) & (np.abs(y_mm) <= detector.half_height_mm)
