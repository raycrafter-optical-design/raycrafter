"""Variable apertures (irises) on the bench: making them, sizing them and their open size.

An aperture (``state.PlacedAperture``) is an element of the bench like a lens: it is placed,
moved, locked, deleted and put in assemblies by the same functions. It is either open or set:

- Open (the default): it never blocks a ray, so it is left out of the optical system. It is
  drawn OPEN_MARGIN times wider than the widest ray that reaches it (``open_diameter_mm``).
- Set to a diameter: a flat surface in the optical system that blocks rays outside it; 0 mm
  is totally closed.
- Set to a rectangle (#23), a width along x and a height along y centred on the axis, instead of
  a diameter: setting either clears the other. It cannot be the aperture stop, as aiming at the
  stop takes it to be round.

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


def check_rectangle(width_mm: float, height_mm: float) -> None:
    """Raise ValueError unless these are the sides of an opening an aperture can have."""
    for name, size_mm in (("width", width_mm), ("height", height_mm)):
        if not (math.isfinite(size_mm) and size_mm > 0.0):
            raise ValueError(
                f"A rectangular aperture's {name} must be more than 0 mm, not {size_mm!r} "
                "(a closed aperture has a diameter of 0 mm)"
            )


def make_aperture(
    z: float,
    diameter_mm: float | None = None,
    rectangle_mm: tuple[float, float] | None = None,
) -> PlacedAperture:
    """An aperture at ``z``, not yet on the bench: round if given a diameter, rectangular if
    given a width and height, open if given neither.

    Raises
    ------
    ValueError
        As ``check_diameter`` and ``check_rectangle``, or if both sizes are given.
    """
    if rectangle_mm is None:
        check_diameter(diameter_mm)
        return PlacedAperture(z=z, diameter_mm=diameter_mm)
    if diameter_mm is not None:
        raise ValueError("Give an aperture a diameter, or a width and height, not both")
    width_mm, height_mm = rectangle_mm
    check_rectangle(width_mm, height_mm)
    return PlacedAperture(z=z, rectangle_mm=(float(width_mm), float(height_mm)))


def set_aperture_diameter(
    state: OpticalState, element_index: int, diameter_mm: float | None
) -> None:
    """Make an aperture round, of this diameter (mm), or open it (None). It stays where it is.

    Raises
    ------
    IndexError
        If there is no such element.
    ValueError
        If the element is not an aperture, it is the stop and would be opened, or as
        ``check_diameter``. Nothing is changed then.
    """
    element = _aperture_at(state, element_index)
    check_diameter(diameter_mm)
    if element.is_stop and diameter_mm is None:
        raise ValueError(
            "This aperture is the stop, so it needs a diameter: choose another stop first"
        )
    if diameter_mm is None and (problem := media.open_aperture_problem(state, element_index)):
        raise ValueError(f"This aperture cannot be opened. {problem}")
    element.diameter_mm = diameter_mm
    element.rectangle_mm = None


def set_aperture_rectangle(
    state: OpticalState,
    element_index: int,
    width_mm: float | None = None,
    height_mm: float | None = None,
) -> None:
    """Make an aperture rectangular, of this width along x and height along y (mm). It stays
    where it is. Of one that is rectangular already, a side left out (None) is kept.

    Raises
    ------
    IndexError
        If there is no such element.
    ValueError
        If the element is not an aperture, it is the stop, a side is missing, or as
        ``check_rectangle``. Nothing is changed then.
    """
    element = _aperture_at(state, element_index)
    kept_width_mm, kept_height_mm = element.rectangle_mm or (None, None)
    width_mm = kept_width_mm if width_mm is None else width_mm
    height_mm = kept_height_mm if height_mm is None else height_mm
    if width_mm is None or height_mm is None:
        raise ValueError("A rectangular aperture needs both a width and a height")
    check_rectangle(width_mm, height_mm)
    if element.is_stop:
        raise ValueError(
            "This aperture is the stop, so it must be round: choose another stop first"
        )
    element.rectangle_mm = (float(width_mm), float(height_mm))
    element.diameter_mm = None


def _aperture_at(state: OpticalState, element_index: int) -> PlacedAperture:
    """The aperture with this index; ValueError if the element is something else."""
    element = state.elements[element_index]
    if not isinstance(element, PlacedAperture):
        raise ValueError(f"Element {element_index} ({element.name}) is not an aperture")
    return element


def open_diameter_mm(widest_ray_radius_mm: float) -> float:
    """The diameter an open aperture is drawn with, given how far from the axis the widest
    ray reaching it is (NaN if none does)."""
    if not math.isfinite(widest_ray_radius_mm):
        return DEFAULT_OPEN_DIAMETER_MM
    return max(2.0 * OPEN_MARGIN * widest_ray_radius_mm, MIN_OPEN_DIAMETER_MM)
