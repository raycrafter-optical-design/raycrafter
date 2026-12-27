"""The detector: a sensor's active area on the image plane, and how much light lands on it.

A design has at most one detector (``OpticalState.detector``). It lies in the image plane,
centred on the axis, so it moves with that plane and has no position of its own. It is round
or rectangular, and blocks nothing in front of it, unless it is a named one
(``Detector.part_number``): then its shape and size are the maker's, and the openings of its
housing clip the light on its way to the active area (``detector_parts``).

It may take light only up to an acceptance NA (``Detector.acceptance_na``), as a fibre whose
face is at the image does: a ray counts as on it if it lands on the active area and n sin(theta)
is no more than that NA, theta being its angle to the axis and n the image medium's index
(``accepted``). The angle is to the axis even on a curved image surface, and the NA is a
sharp cut (a step-index fibre's), with no fall-off and no Fresnel loss at the face.

It may also take light only within a half-angle of its normal
(``Detector.acceptance_half_angle_deg``), as a recessed photocathode does. The normal is the
image-plane axis (+z), pointing back at the arriving light, so a ray counts if its angle to
+z is at most the half-angle: rays arriving from the lens side, as every analysis traces
them. The angle is geometric (in the image medium, no index) and a sharp cut. It combines with
the NA: a ray must pass both. Every count goes through ``accepted`` or ``within_acceptance``.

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

from raycrafter.core.detector_parts import CUSTOM, check_housing, find_part
from raycrafter.core.gaps import minimum_image_gap_mm
from raycrafter.core.state import Detector, DetectorHousing, DetectorShape, OpticalState

DETECTOR_RAYS = 1000  # per field, for the fraction of the light on the detector
DRAG_DETECTOR_RAYS = 300  # while something is dragged: good to about a percentage point
MAX_DETECTOR_SIZE_MM = 9999.9
MAX_ACCEPTANCE_NA = 2.0  # above any medium's index: no cut at all
MAX_ACCEPTANCE_HALF_ANGLE_DEG = 90.0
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
    acceptance_na: float | None = None,
    acceptance_half_angle_deg: float | None = None,
    part_number: str | None = None,
    housing: DetectorHousing | None = None,
    label: str | None = None,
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
    acceptance_na : float, optional
        The largest NA it takes light at (``Detector.acceptance_na``); 0 for none (light at any
        angle).
    acceptance_half_angle_deg : float, optional
        The largest angle to the detector's normal it takes light at
        (``Detector.acceptance_half_angle_deg``), more than 0 and at most 90; 0 for none.
    part_number : str, optional
        A named detector (``detector_parts``), which sets the shape and size; "custom" frees
        them again, starting from what they were.
    housing : DetectorHousing, optional
        Of a custom detector; a named one's is its own.
    label : str, optional
        What a custom detector is called; empty for its usual name.

    Raises
    ------
    ValueError
        If the shape is unknown, a size is not positive, sizes of both shapes are given
        without saying which, the NA is negative or above MAX_ACCEPTANCE_NA, the half-angle is
        negative or above 90, there is no detector of that name, or a shape or size is given
        for a named one.
    """
    gives_size = any(value is not None for value in (shape, diameter_mm, width_mm, height_mm))
    if part_number is not None:
        detector = _named(detector, part_number)
    if detector.part_number is not None and gives_size:
        raise ValueError(
            f"The shape and size of a {detector.part_number} are fixed; choose the part number "
            f'"{CUSTOM}" to set them'
        )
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
    if detector.part_number is not None and (housing is not None or label):
        raise ValueError(
            f"A {detector.part_number} has its own housing and name; choose the part number "
            f'"{CUSTOM}" to give others'
        )
    changes: dict[str, Any] = {
        name: float(value) for name, value in sizes.items() if value is not None
    }
    for name, value in changes.items():
        check_size(value, name.removesuffix("_mm"))

    if housing is not None:
        check_housing(housing)
        changes["housing"] = housing
    if label is not None:
        changes["label"] = label.strip()
    if shape is not None:
        changes["shape"] = DetectorShape(shape)
    if acceptance_na is not None:
        if not 0.0 <= acceptance_na <= MAX_ACCEPTANCE_NA:
            raise ValueError(
                f"A detector's acceptance NA is 0 (none) to {MAX_ACCEPTANCE_NA:g}, "
                f"not {acceptance_na!r}"
            )
        changes["acceptance_na"] = float(acceptance_na) if acceptance_na > 0.0 else None
    if acceptance_half_angle_deg is not None:
        if not (
            math.isfinite(acceptance_half_angle_deg)
            and 0.0 <= acceptance_half_angle_deg <= MAX_ACCEPTANCE_HALF_ANGLE_DEG
        ):
            raise ValueError(
                f"A detector's acceptance half-angle is 0 (none) to "
                f"{MAX_ACCEPTANCE_HALF_ANGLE_DEG:g} degrees, not {acceptance_half_angle_deg!r}"
            )
        changes["acceptance_half_angle_deg"] = (
            float(acceptance_half_angle_deg) if acceptance_half_angle_deg > 0.0 else None
        )
    return replace(detector, **changes)


def _named(detector: Detector, part_number: str) -> Detector:
    """``detector`` as the packaged one of this name, or free of any with CUSTOM."""
    if part_number.strip().lower() == CUSTOM:
        return replace(detector, part_number=None)
    part = find_part(part_number)
    sizes: dict[str, Any] = part.sizes_mm
    return replace(
        detector, part_number=part.part_number, shape=part.shape, housing=None, label="", **sizes
    )


def set_detector(
    state: OpticalState,
    shape: str | None = None,
    diameter_mm: float | None = None,
    width_mm: float | None = None,
    height_mm: float | None = None,
    acceptance_na: float | None = None,
    acceptance_half_angle_deg: float | None = None,
    part_number: str | None = None,
    housing: DetectorHousing | None = None,
    label: str | None = None,
) -> Detector:
    """Put a detector on the image plane, or change the one there; return it.

    The settings are those of ``changed_detector``; a new detector starts from
    ``Detector``'s defaults. Nothing is changed if they are refused (ValueError).
    """
    state.detector = changed_detector(
        state.detector or Detector(),
        shape,
        diameter_mm,
        width_mm,
        height_mm,
        acceptance_na,
        acceptance_half_angle_deg,
        part_number,
        housing,
        label,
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
    lowest_z = state.last_back_z() + minimum_image_gap_mm(state) if state.elements else 0.0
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


def within_acceptance(
    detector: Detector, direction_z: np.ndarray, index: float | np.ndarray
) -> np.ndarray:
    """Boolean mask of the rays the detector takes by their angle: all of them with neither
    an acceptance NA nor a half-angle. Otherwise those with n sin(theta) no more than the NA
    and theta no more than the half-angle, from the z direction cosine (cos theta) of each ray
    arriving and ``index``, the image medium's (n). Rays moving away (cos theta <= 0) fail."""
    direction_z = np.asarray(direction_z, dtype=float)
    taken = np.ones(direction_z.shape, dtype=bool)
    if detector.acceptance_na is not None:
        sine = np.sqrt(np.clip(1.0 - direction_z**2, 0.0, 1.0))
        with np.errstate(invalid="ignore"):
            taken &= (direction_z > 0.0) & (index * sine <= detector.acceptance_na + 1e-12)
    if detector.acceptance_half_angle_deg is not None:
        cosine_limit = math.cos(math.radians(detector.acceptance_half_angle_deg))
        with np.errstate(invalid="ignore"):
            taken &= (direction_z > 0.0) & (direction_z >= cosine_limit - 1e-12)
    return taken


def accepted(
    detector: Detector,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    direction_z: np.ndarray,
    index: float | np.ndarray,
) -> np.ndarray:
    """Boolean mask of the rays the detector takes: on its active area (``contains``) and
    within its acceptance NA and half-angle (``within_acceptance``). Whether a named one's
    housing lets them through is apart (``detector_parts.clears_housing``)."""
    return contains(detector, x_mm, y_mm) & within_acceptance(detector, direction_z, index)
