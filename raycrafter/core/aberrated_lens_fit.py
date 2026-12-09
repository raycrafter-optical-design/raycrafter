"""Fitting the beams to a paraxial lens with aberrations, and saying when they do not fit (#323).

The terms of a paraxial lens with aberrations are set at the lens's rim and full field
(``raycrafter.core.aberrated_lens``), but the Seidel analysis sees the design's own pupil and
largest field, so it reads the set terms back only when the beams fill the lens and its full field
is the design's largest. ``fit_beams_to_lens`` arranges that with the machinery that exists: the
lens becomes the aperture stop and the fields fill it (``raycrafter.core.stop``), which also
handles optics in front of it, and the full field is set to the design's largest field angle
at the lens.
Nothing is locked: the user may change the beams afterwards, and ``seidel.scale_note`` then says
in one line how the Seidel sums read the set terms.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import replace

from raycrafter.core.seidel import field_angle_at_element_deg
from raycrafter.core.state import OpticalState, PlacedLens
from raycrafter.core.stop import light_set_elsewhere, set_fields_fill_stop, set_stop

MAXIMUM_FULL_FIELD_DEG = 89.9


def fit_beams_to_lens(state: OpticalState, element_index: int) -> bool:
    """Make a paraxial lens with aberrations the stop that the fields fill (all of it), and set
    its full field to the field angle of the design's largest field there, so the Seidel
    analysis reads its terms as they were set.

    The largest field is the one the Seidel analysis uses (``seidel.field_angle_at_element_deg``):
    that of ``field_sweep.default_max_angle_deg``, or its default (10 degrees) when every field
    is on the axis. Its angle at the lens is that of the light seen from the lens's centre (the
    chief ray's, as the lens is the stop), so with optics in front it is the angle after them.
    The lens's terms (lengths) are kept. Another stop is replaced.

    Parameters
    ----------
    state : OpticalState
        The bench.
    element_index : int
        A paraxial lens with aberrations.

    Returns
    -------
    bool
        False, and nothing changed, while the scan mirror or a light guide is on: it sets the
        light, so the fields cannot be made to fill the lens (``stop.fill_refusal``).

    Raises
    ------
    ValueError
        If the element is not a paraxial lens with aberrations.
    """
    lens = state.elements[element_index]
    if not (isinstance(lens, PlacedLens) and lens.aberrations is not None):
        raise ValueError("Only a paraxial lens with aberrations has beams to fit to it")
    if light_set_elsewhere(state):
        return False
    set_stop(state, element_index)
    set_fields_fill_stop(state, True)
    state.stop_fill_fraction = 1.0
    largest_deg = field_angle_at_element_deg(state, element_index)
    if largest_deg > 0.0:  # a lens with no field at it keeps its full field
        lens.aberrations = replace(
            lens.aberrations, full_field_deg=min(largest_deg, MAXIMUM_FULL_FIELD_DEG)
        )
    return True
