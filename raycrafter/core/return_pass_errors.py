"""Build errors met twice: the return pass of a design with errors (#588).

Light a mirror sends straight back (``return_pass``) meets the same lenses again, so a lens has
**one** set of errors, given for its first pass, and the way back sees the same lens from behind.
``way_back`` makes the return elements of a build from the first pass as built.

Which signs: x and y are the same directions in space on both passes and only the axis is reversed.
So a decentre and a turn about the axis are the same on both; a tilt about x or y has the opposite
sign, and so has a displacement along the axis; and the wedge, which turns the back surface, turns
the surface the light now meets first, with the opposite sign. A longer focal length or a thicker
glass is the same lens again. A fold mirror met twice is ``mirror_errors.met_from_behind``.

Lengths: a longer gap or a thicker lens on the first pass moves the mirror, so the light passes
the change twice. What stands behind the return pass keeps its distance from where the two passes
part, as when the bench is edited (``return_pass_edits``), or its gap to the last return element
where that gap is locked, nothing stands in front, or a beam splitter cube parts the light (#592).

It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

from raycrafter.core import mirror_errors
from raycrafter.core.mirror_errors import MirrorMisalignment
from raycrafter.core.return_pass import ends_at_a_cube, layout, mirrored
from raycrafter.core.state import AnyElement, OpticalState, PlacedMirror

if TYPE_CHECKING:
    from raycrafter.core.perturbation import ElementErrors, Misalignment


def misplaced_error(state: OpticalState, errors: Mapping[int, ElementErrors]) -> str | None:
    """Why these errors cannot be a build's, given that a lens met twice has one set of them;
    None if they can.

    Only the gap behind the last return element is one of its own; any other error of the way
    back is an error of the first pass.
    """
    places = layout(state)
    if places is None:
        return None
    for index, given in errors.items():
        name = state.elements[index].name if 0 <= index < len(state.elements) else ""
        if places.is_return(index) and not replace(given, gap_mm=0.0).is_zero:
            return (
                f"Element {index} is {name} met again on the way back: give its errors to "
                f"element {places.twin(index)}, and both passes have them"
            )
        if given.gap_mm != 0.0 and places.first_pass_gap(index) != index:
            return (
                f"The gap behind element {index} is one the light has passed before: give its "
                f"error to element {places.first_pass_gap(index)}, and both passes have it"
            )
    return None


def way_back(
    state: OpticalState,
    built: list[AnyElement],
    misalignments: dict[str, Misalignment | MirrorMisalignment],
) -> list[AnyElement]:
    """The return elements of a build, in order.

    Parameters
    ----------
    state : OpticalState
        The design, which has a return pass.
    built : list
        The build's elements up to the mirror.
    misalignments : dict of str to Misalignment
        Those of the first pass, by element id; the return elements' are added.
    """
    places = layout(state)
    assert places is not None  # only asked of a design with a return pass
    mirror_z = built[places.mirror].z
    made = []
    for index in range(places.mirror + 1, places.last + 1):
        part, designed = built[places.twin(index)], state.elements[index]
        twin = mirrored(part, mirror_z)
        twin.element_id = designed.element_id
        twin.is_back_aperture = designed.is_back_aperture
        twin.medium_after = designed.medium_after
        twin.locked_to_next = designed.locked_to_next
        misalignment = misalignments.get(part.element_id)
        if isinstance(misalignment, MirrorMisalignment):
            assert isinstance(part, PlacedMirror)
            again = mirror_errors.met_from_behind(misalignment, part)
            misalignments[twin.element_id] = again
        elif misalignment is not None:
            misalignments[twin.element_id] = met_from_behind(misalignment)
        made.append(twin)
    return made


def met_from_behind(misalignment: Misalignment) -> Misalignment:
    """How a misaligned lens stands for light that comes back through it (module docstring)."""
    return replace(
        misalignment,
        decentre_z_mm=-misalignment.decentre_z_mm,
        tilt_x_deg=-misalignment.tilt_x_deg,
        tilt_y_deg=-misalignment.tilt_y_deg,
        wedge_x_deg=-misalignment.wedge_x_deg,
        wedge_y_deg=-misalignment.wedge_y_deg,
        wedge_is_in_front=not misalignment.wedge_is_in_front,
    )


def shift_behind_mm(
    state: OpticalState, built: list[AnyElement], back_shift_mm: list[float]
) -> float:
    """How far what stands behind the return pass moves along the axis in a build.

    Parameters
    ----------
    state : OpticalState
        The design, which has a return pass.
    built : list
        The build's elements up to the last return element.
    back_shift_mm : list of float
        How far the back of each of them has moved.
    """
    places = layout(state)
    assert places is not None
    last = state.elements[places.last]
    is_last = places.last == len(state.elements) - 1
    is_held = state.image_gap_locked if is_last else last.locked_to_next
    if is_held or places.first == 0 or ends_at_a_cube(state):
        return back_shift_mm[places.last]
    mirror_shift_mm = built[places.mirror].z - state.elements[places.mirror].z
    return 2.0 * mirror_shift_mm - back_shift_mm[places.first - 1]
