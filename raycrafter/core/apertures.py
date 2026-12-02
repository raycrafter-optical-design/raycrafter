"""Variable apertures (irises) on the bench: making them, sizing them and their open size.

An aperture (``state.PlacedAperture``) is an element of the bench like a lens: it is placed,
moved, locked, deleted and put in assemblies by the same functions. It is either open or set:

- Open (the default): it never blocks a ray, so it is left out of the optical system. It is
  drawn OPEN_MARGIN times wider than the widest ray that reaches it (``open_diameter_mm``).
- Set to a diameter: a flat surface in the optical system that blocks rays outside it; 0 mm
  is totally closed.

It has no Qt code.
"""

from __future__ import annotations

import math

from raycrafter.core import media
from raycrafter.core.state import OpticalState, PlacedAperture

OPEN_MARGIN = 1.1  # an open aperture is this much wider than the rays
MIN_OPEN_DIAMETER_MM = 1.0  # ... but never narrower than this, e.g. at a focus
DEFAULT_OPEN_DIAMETER_MM = 25.4  # used when no ray reaches it, and for one not yet placed


def check_diameter(diameter_mm: float | None) -> None:
    """Raise ValueError unless this is a diameter an aperture can have (None means open)."""
    if diameter_mm is None:
        return
    if not math.isfinite(diameter_mm) or diameter_mm < 0.0:
        raise ValueError(
            f"An aperture's diameter must be 0 mm (closed) or more, not {diameter_mm!r}"
        )


def make_aperture(z: float, diameter_mm: float | None = None) -> PlacedAperture:
    """An aperture at ``z``, open or of the given diameter, not yet on the bench.

    Raises
    ------
    ValueError
        As ``check_diameter``.
    """
    check_diameter(diameter_mm)
    return PlacedAperture(z=z, diameter_mm=diameter_mm)


def set_aperture_diameter(
    state: OpticalState, element_index: int, diameter_mm: float | None
) -> None:
    """Set an aperture's diameter (mm), or open it (None). It stays where it is.

    Raises
    ------
    IndexError
        If there is no such element.
    ValueError
        If the element is not an aperture, it is the stop and would be opened, or as
        ``check_diameter``. Nothing is changed then.
    """
    element = state.elements[element_index]
    if not isinstance(element, PlacedAperture):
        raise ValueError(f"Element {element_index} ({element.name}) is not an aperture")
    check_diameter(diameter_mm)
    if element.is_stop and diameter_mm is None:
        raise ValueError(
            "This aperture is the stop, so it needs a diameter: choose another stop first"
        )
    if diameter_mm is None and (problem := media.open_aperture_problem(state, element_index)):
        raise ValueError(f"This aperture cannot be opened. {problem}")
    element.diameter_mm = diameter_mm


def open_diameter_mm(widest_ray_radius_mm: float) -> float:
    """The diameter an open aperture is drawn with, given how far from the axis the widest
    ray reaching it is (NaN if none does)."""
    if not math.isfinite(widest_ray_radius_mm):
        return DEFAULT_OPEN_DIAMETER_MM
    return max(2.0 * OPEN_MARGIN * widest_ray_radius_mm, MIN_OPEN_DIAMETER_MM)
