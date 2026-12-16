"""The back aperture: the element at whose plane the beams are looked at (#44).

In a scanning system the beam should stay put on the objective's back aperture at every scan
angle. One lens or aperture, or none (the default), is marked as that place
(``is_back_aperture``). The mark blocks and bends no light: it only says which plane
``field_sweep.compute_back_aperture`` looks at. It can be the objective itself, or an
aperture (even an open one, which blocks nothing) put where the back aperture is. An open
one marks a position only: it has no size (``has_no_size``), and is drawn as a plane (#138).
A curved mirror centred on the axis may be it too (#385): its face is square to the path, and
the beams are looked at where they meet it. A fold mirror or an off-axis parabola, whose face
is tilted to the path, and an obstruction may not (``back_aperture_problem``).

It has no Qt code.
"""

from __future__ import annotations

from raycrafter.core.state import (
    AnyElement,
    OpticalState,
    PlacedAperture,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)


def back_aperture_index(state: OpticalState) -> int | None:
    """The index of the element marked as the back aperture, or None."""
    marked = (index for index, element in enumerate(state.elements) if element.is_back_aperture)
    return next(marked, None)


def clear_radius_mm(element: AnyElement, surface_number: int = 0) -> float | None:
    """How far from the axis (mm) light gets through the element; None for an open aperture.

    For a lens it is the clear radius of one surface, counted from its front (the front one by
    default, where the beams are looked at as the back aperture); for a curved mirror centred
    on the axis, half its diameter. A fold mirror or an off-axis parabola is never the back
    aperture, and has no one radius about the axis: None.
    """
    if isinstance(element, PlacedAperture):
        return None if element.diameter_mm is None else 0.5 * element.diameter_mm
    if isinstance(element, PlacedMirror):
        return element.half_width_mm if element.is_curved and not element.is_off_axis else None
    if not isinstance(element, PlacedLens):
        return None
    return element.surface_semi_apertures_mm()[surface_number]


def has_no_size(element: AnyElement) -> bool:
    """Whether this is a back aperture that only marks a plane: an open aperture."""
    return element.is_back_aperture and clear_radius_mm(element) is None


def back_aperture_problem(element: AnyElement) -> str:
    """Why this element cannot be the back aperture; "" if it can (module docstring)."""
    if isinstance(element, PlacedObstruction):
        return "An obstruction cannot be the back aperture"
    if isinstance(element, PlacedMirror) and not element.is_curved:
        return "A fold mirror cannot be the back aperture: its face is tilted to the path"
    if isinstance(element, PlacedMirror) and element.is_off_axis:
        return "An off-axis parabola cannot be the back aperture: its face is tilted to the path"
    return ""


def set_back_aperture(state: OpticalState, element_index: int | None) -> None:
    """Mark an element as the back aperture (instead of any other), or none (None).

    Raises
    ------
    IndexError
        If there is no such element.
    ValueError
        If it cannot be (``back_aperture_problem``): a fold mirror, an off-axis parabola or an
        obstruction.
    """
    if element_index is not None and not 0 <= element_index < len(state.elements):
        raise IndexError(f"There is no element {element_index}")
    if element_index is not None and (
        problem := back_aperture_problem(state.elements[element_index])
    ):
        raise ValueError(problem)
    for index, element in enumerate(state.elements):
        element.is_back_aperture = index == element_index
