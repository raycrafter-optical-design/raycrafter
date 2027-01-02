"""An assembly that is off its place as one body, in a tolerance analysis (#611).

A scan lens or a Plossl pair put together in one tube is mounted as one part. The tube may be off
the axis or tipped by what its mount allows, and every lens in it goes with it; the lenses are off
against each other by much less. While ``ToleranceSet.assemblies_as_one`` is set, each assembly of
two lenses or more (``bodies``) has a decentre and a tilt of its own, and its lenses are held to
those of machined holders (``tolerances.lens_tolerances``) unless they have their own values.

The errors of a body are given under a key of its own, ``body_index``: a number below 0, as the
source's is. ``spread`` turns them into errors of its lenses. A tilt turns the body about the middle
of its length: every lens is tilted as much, and moved across the axis by the sine of the tilt times
its distance from that middle. (It also moves along the axis by that distance times one minus the
cosine: 0.2 um at 50 mm and 10', left out.) It has no Qt code.

A part sold in one housing (``sealed_parts``: a bought beam expander, a custom tunable lens) is always
off as one body, whatever that setting: its elements are one part, so they have no errors against
each other (#639). It may also be met twice, by light that a mirror sends back (#588).

An aperture or obstruction inside the assembly stays where it is; the report says so.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

from raycrafter.core.assemblies import assembly_indices, assembly_name
from raycrafter.core.instruments import cage_cube_indices
from raycrafter.core.sealed_parts import sealed_indices
from raycrafter.core.state import OpticalState, PlacedLens, is_beam_splitter_cube

if TYPE_CHECKING:
    from raycrafter.core.perturbation import ElementErrors

BODY_BASE = -1000  # the key of the body whose first element is 0; the next ones are below it
BODY_ERRORS = ("decentre_x_mm", "decentre_y_mm", "tilt_x_deg", "tilt_y_deg")


def body_index(first_element: int) -> int:
    """The key of the errors of the assembly that begins with this element."""
    return BODY_BASE - first_element


def is_body(index: int) -> bool:
    """True for the key of an assembly's errors."""
    return index <= BODY_BASE


def first_element(index: int) -> int:
    """The first element of the assembly with this key."""
    return BODY_BASE - index


def bodies(state: OpticalState) -> dict[int, list[int]]:
    """The assemblies that can be off as one body, by key: their elements, in order. One with a
    mirror or a beam splitter cube is left out (its errors would steer the light), and so are cage
    cubes, single lenses and, in a design whose light is sent back through its lenses (#588), all but the
    sealed parts."""
    found = sealed_bodies(state)
    if state.return_passes:
        return found
    for index, element in enumerate(state.elements):
        if element.assembly_id is None:
            continue
        members = assembly_indices(state, index)
        parts = [state.elements[member] for member in members]
        lenses = [each for each in parts if isinstance(each, PlacedLens)]
        if (
            members[0] == index
            and body_index(index) not in found
            and sum(each.window is None for each in lenses) > 1
            and len(lenses) == sum(not _is_only_an_opening(each) for each in parts)
            and not any(map(is_beam_splitter_cube, lenses))
            and cage_cube_indices(state, index) is None
        ):
            found[body_index(index)] = members
    return found


def sealed_bodies(state: OpticalState) -> dict[int, list[int]]:
    """Of ``bodies``, the parts in one housing."""
    found: dict[int, list[int]] = {}
    if not state.instruments:
        return found
    for index in range(len(state.elements)):
        members = sealed_indices(state, index)
        if members is not None and members[0] == index:
            found[body_index(index)] = members
    return found


def _is_only_an_opening(element: object) -> bool:
    from raycrafter.core.state import PlacedAperture, PlacedObstruction

    return isinstance(element, PlacedAperture | PlacedObstruction)


def bodies_toleranced(state: OpticalState) -> dict[int, list[int]]:
    """The bodies that the analysis moves: all of them if the design's tolerance set says so, else the
    sealed parts alone."""
    return bodies(state) if state.tolerances.assemblies_as_one else sealed_bodies(state)


def body_name(state: OpticalState, index: int) -> str:
    """What the assembly with this key is called."""
    return assembly_name(state, first_element(index)) or "Assembly"


def spread(state: OpticalState, errors: Mapping[int, ElementErrors]) -> dict[int, ElementErrors]:
    """The errors with those of the assemblies given to their lenses (module docstring).

    Raises
    ------
    ValueError
        For an assembly that is not on the bench, or an error it cannot have.
    """
    from raycrafter.core.perturbation import ElementErrors

    given = {index: each for index, each in errors.items() if not is_body(index)}
    known = bodies(state) if len(given) < len(errors) else {}
    for index, body in errors.items():
        if not is_body(index):
            continue
        if index not in known:
            raise ValueError(f"No assembly of lenses begins with element {first_element(index)}")
        if other := [name for name in body.to_dict() if name not in BODY_ERRORS]:
            raise ValueError(f"An assembly has a decentre and a tilt as one body, not {other}")
        members = [state.elements[member] for member in known[index]]
        middle_mm = 0.5 * (members[0].z + members[-1].back_z)
        for number, member in zip(known[index], members, strict=True):
            if not isinstance(member, PlacedLens):
                continue
            arm_mm = 0.5 * (member.z + member.back_z) - middle_mm
            # An ideal lens says nothing of how a real one takes a tilt (``tolerances.IDEAL_TILT_BASIS``)
            turns = 0.0 if member.is_paraxial and member.objective is None else 1.0
            own = ElementErrors(
                decentre_x_mm=body.decentre_x_mm + arm_mm * math.sin(math.radians(body.tilt_y_deg)),
                decentre_y_mm=body.decentre_y_mm - arm_mm * math.sin(math.radians(body.tilt_x_deg)),
                tilt_x_deg=turns * body.tilt_x_deg,
                tilt_y_deg=turns * body.tilt_y_deg,
            )
            given[number] = given.get(number, ElementErrors()).plus(own)
    return given
