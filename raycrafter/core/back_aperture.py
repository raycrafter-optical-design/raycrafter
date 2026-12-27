"""The back aperture: the element at whose plane the beams are looked at (#44).

In a scanning system the beam should stay put on the objective's back aperture at every scan
angle. One lens or aperture, or none (the default), is marked as that place
(``is_back_aperture``). The mark blocks and bends no light: it only says which plane
``field_sweep.compute_back_aperture`` looks at. It can be the objective itself, or an
aperture (even an open one, which blocks nothing) put where the back aperture is. An open
one marks a position only: it has no size (``has_no_size``), and is drawn as a plane (#138).
A mirror (fold, curved or off-axis parabola) or an obstruction never is
(``back_aperture_problem``; Rob, #373 and #385: a curved mirror never needs to be).

It has no Qt code.
"""

from __future__ import annotations

import numpy as np

from raycrafter.core.cylinders import is_quarter_turned
from raycrafter.core.state import (
    AnyElement,
    OpticalState,
    PlacedAperture,
    PlacedCubeSection,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)
from raycrafter.lenscatalog import cousa


def back_aperture_index(state: OpticalState) -> int | None:
    """The index of the element marked as the back aperture, or None."""
    marked = (index for index, element in enumerate(state.elements) if element.is_back_aperture)
    return next(marked, None)


def clear_radius_mm(element: AnyElement, surface_number: int = 0) -> float | None:
    """How far from the axis (mm) light gets through the element; None for an open aperture.

    For a lens it is the clear radius of one surface, counted from its front (the front one by
    default, where the beams are looked at as the back aperture). A curved mirror centred on
    the axis has half its diameter, for the footprint diagrams (#385), though no mirror is ever
    the back aperture; a fold mirror or an off-axis parabola has no one radius about the axis:
    None. A rectangular aperture's is that of the circle inside it
    (``clear_rectangle_half_sides_mm`` is its opening).
    """
    if isinstance(element, PlacedAperture):
        if element.rectangle_mm is not None:
            return 0.5 * min(element.rectangle_mm)
        return None if element.diameter_mm is None else 0.5 * element.diameter_mm
    if isinstance(element, PlacedMirror):
        return element.half_width_mm if element.is_curved and not element.is_off_axis else None
    if not isinstance(element, PlacedLens):
        return None
    in_front = len(element.surfaces) - 1 if element.flipped else 0
    if cousa.is_cousa(element.part_number) and surface_number == in_front:
        return cousa.INPUT_STOP_RADIUS_MM  # inside its first glass (``optic_apertures.PupilStop``)
    return element.surface_semi_apertures_mm()[surface_number]


def clear_rectangle_half_sides_mm(element: AnyElement) -> tuple[float, float] | None:
    """Half the width along x and half the height along y (mm) of the opening on the bench of a
    rectangular lens, turned with it (#365), or a rectangular aperture (#23); None for any other
    element, whose opening is round (``clear_radius_mm``)."""
    if isinstance(element, PlacedAperture) and element.rectangle_mm is not None:
        width_mm, height_mm = element.rectangle_mm
        return 0.5 * width_mm, 0.5 * height_mm
    if not isinstance(element, PlacedLens) or element.rectangle_mm is None:
        return None
    width_mm, height_mm = element.rectangle_mm
    if is_quarter_turned(element):
        width_mm, height_mm = height_mm, width_mm
    return 0.5 * width_mm, 0.5 * height_mm


def inside_opening(
    x: np.ndarray,
    y: np.ndarray,
    radius_mm: float | None,
    rectangle_half_sides_mm: tuple[float, float] | None = None,
) -> np.ndarray:
    """Which of the points (mm) are inside a clear opening: a rectangle of these half sides
    if given, else a circle of this radius, else (both None, an open aperture) all of them."""
    if rectangle_half_sides_mm is not None:
        half_width_mm, half_height_mm = rectangle_half_sides_mm
        return (np.abs(x) <= half_width_mm) & (np.abs(y) <= half_height_mm)
    if radius_mm is None:
        return np.ones(np.shape(x), dtype=bool)
    return np.hypot(x, y) <= radius_mm


def has_no_size(element: AnyElement) -> bool:
    """Whether this is a back aperture that only marks a plane: an open aperture."""
    return element.is_back_aperture and clear_radius_mm(element) is None


def back_aperture_problem(element: AnyElement) -> str:
    """Why this element cannot be the back aperture; "" if it can: a lens or an aperture
    (module docstring)."""
    if isinstance(element, PlacedObstruction):
        return "An obstruction cannot be the back aperture"
    if isinstance(element, PlacedCubeSection):
        return "A cage cube cannot be the back aperture"
    if isinstance(element, PlacedMirror):
        return "A mirror cannot be the back aperture"
    return ""


def set_back_aperture(state: OpticalState, element_index: int | None) -> None:
    """Mark an element as the back aperture (instead of any other), or none (None).

    Raises
    ------
    IndexError
        If there is no such element.
    ValueError
        If it cannot be (``back_aperture_problem``): a mirror or an obstruction.
    """
    if element_index is not None and not 0 <= element_index < len(state.elements):
        raise IndexError(f"There is no element {element_index}")
    if element_index is not None and (
        problem := back_aperture_problem(state.elements[element_index])
    ):
        raise ValueError(problem)
    for index, element in enumerate(state.elements):
        element.is_back_aperture = index == element_index
