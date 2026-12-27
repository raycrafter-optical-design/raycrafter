"""With "Lock focus" on, the image plane gives way to what is moved towards it.

The window's "Lock focus" puts the image plane in focus after every edit. A lens used to stop
1 mm in front of the image plane where it stood, and the image plane was then put in focus
that much further on: a lens with a short working distance crept along by a millimetre for
each movement of the mouse, however far the mouse had gone.

So while ``OpticalModel.focus_is_locked`` is true the edits of MOVES are made with the image plane
out of the way (``out_of_the_way``). Afterwards it is where it was if that is still behind the last
element, else it has gone along with the last element, as with a locked gap. The window then puts
it in focus, or leaves it there if there is no focus or it is out of view.

A part that does not focus the light (an iris, a fold mirror, a window, a cube, a wave plate) does
not move the focus, so a real focus stays in its way, as the image plane on it did: beyond it, the
image plane could not be in focus. Where the image plane only follows the last element (one beam
that leaves collimated) or has no place of its own (light that diverges), it gives way to these too.

With a return pass (#588) every element on it moves the light behind it, so there the image plane also
gives way to the mirror, and to the edits of RETURN_PASS_EDITS, which change how long the way back is.

It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Any

from raycrafter.core import analysis, focusing, gaps, return_pass
from raycrafter.core.state import (
    AnyElement,
    OpticalState,
    PlacedLens,
    is_focusing,
    is_thin_insert,
)

# The methods of ``OpticalModel`` that move an element towards the image plane, and what each
# calls the z that is wanted for its front.
MOVES = {"move_element": "requested_front_z", "move_to": "front_z"}
# With a return pass, the others that can bring its last element nearer to the image plane.
RETURN_PASS_EDITS = frozenset({"set_gap", "flip_lens", "set_window", "replace_lens", "make_plossl"})
FAR_AWAY_MM = 1e6  # further than any bench is long


def for_edit(
    state: OpticalState, focus_is_locked: bool, method_name: str, arguments: Mapping[str, Any]
) -> AbstractContextManager[None]:
    """What to run an edit in: with the image plane out of its way if it ``gives_way``, else with
    the bench as it is."""
    if focus_is_locked and gives_way(state, method_name, arguments):
        return out_of_the_way(state)
    return nullcontext()


def gives_way(state: OpticalState, method_name: str, arguments: Mapping[str, Any]) -> bool:
    """Whether the image plane gives way to this edit, for a design whose focus is locked.

    Parameters
    ----------
    state : OpticalState
        The bench before the edit.
    method_name : str
        The method of ``OpticalModel`` that makes it.
    arguments : mapping
        What that method is given, by name.
    """
    if not state.elements or state.image_gap_locked:
        return False
    places = return_pass.layout(state)
    if method_name not in MOVES:
        return places is not None and method_name in RETURN_PASS_EDITS
    index = arguments["element_index"]
    if not 0 <= index < len(state.elements):
        return False  # the edit itself refuses it
    moved = [state.elements[each] for each in gaps.block_indices(state, index)]
    if any(moves_the_focus(element) for element in moved):
        return True
    if places is not None and index == places.mirror:
        return True
    wanted_back_z = moved[-1].back_z + arguments[MOVES[method_name]] - state.elements[index].z
    is_on_return_pass = places is not None and index <= places.last
    if not is_on_return_pass and wanted_back_z <= state.image_z - gaps.MIN_IMAGE_GAP_MM:
        return False  # the image plane is not in its way (and nothing need be traced)
    return not has_place_of_its_own(state)


def moves_the_focus(element: AnyElement) -> bool:
    """True for an element that focuses light, so that the focus moves with it: a lens or a curved
    mirror, but not glass between flat faces (a window, a cube, a wave plate or polariser)."""
    if is_thin_insert(element) or not is_focusing(element):
        return False
    if isinstance(element, PlacedLens) and element.surfaces and not element.is_paraxial:
        if element.is_black_box or element.is_objective:
            return True
        return not all(
            surface.is_flat and not surface.is_cylinder and not surface.aspheric_coefficients
            for surface in element.surfaces
        )
    return True


def has_place_of_its_own(state: OpticalState) -> bool:
    """True if the image plane belongs at one place whatever stands behind the last lens: on a real
    focus or, for collimated light at several angles, where the beams cross (``focusing``)."""
    spot = analysis.trace_spot(state)
    if not spot.has_light:
        return False
    image_z = focusing.real_focus_z(state, spot)
    if image_z is None and focusing.is_collimated(spot):
        image_z = focusing.collimated_image_z(state)
        if image_z == focusing.behind_last_element_z(state):  # it only follows what is last
            return False
    return image_z is not None and image_z > state.last_back_z()


@contextmanager
def out_of_the_way(state: OpticalState) -> Iterator[None]:
    """Make an edit with the image plane out of the way, then put it back (see the module)."""
    gap_mm = state.image_z - state.last_back_z()
    before_z = state.image_z
    away_z = before_z + FAR_AWAY_MM
    state.image_z = away_z
    try:
        yield
    finally:
        # An edit that moves the image plane itself (a gap in front of it is set) still does
        moved_mm = state.image_z - away_z
        image_z = before_z + moved_mm
        nearest_z = state.last_back_z() + min(gap_mm, gaps.MIN_IMAGE_GAP_MM)
        if image_z < nearest_z:
            image_z = state.last_back_z() + gap_mm
        state.image_z = image_z
