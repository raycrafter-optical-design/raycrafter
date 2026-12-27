"""Assemblies: runs of neighbouring elements grouped so that they move and flip as one.

An assembly is a named run of two or more neighbouring elements (lenses and apertures) that
share an ``assembly_id`` (``raycrafter.core.state``). The gaps inside it are always locked,
so it moves as one block (``raycrafter.core.gaps``). It can be flipped as a whole, which
reverses the order of its elements and turns each lens round, and it can be saved as a user
part (``raycrafter.core.user_parts``) to be inserted again later. A Plossl pair is an
assembly named PLOSSL_NAME (see ``raycrafter.core.plossl``, which makes them). Flipping a
single lens (``flip_lens``) is here too. It has no Qt code.
"""

from __future__ import annotations

import copy
import math
from dataclasses import replace

from raycrafter.core import gaps, placement
from raycrafter.core.state import (
    AnyElement,
    OpticalState,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
    is_beam_splitter_cube,
)

PLOSSL_NAME = "Plossl pair"
CUBE_TURN_REASON = (
    "A beam splitter cube, or an assembly that holds one, cannot be turned round: choose the side "
    "its light leaves by, or which way the light goes, in its settings"
)


def assembly_indices(state: OpticalState, element_index: int) -> list[int]:
    """The indices of the elements in this element's assembly, in order (just itself if none)."""
    assembly_id = state.elements[element_index].assembly_id
    if assembly_id is None:
        return [element_index]
    return [index for index, lens in enumerate(state.elements) if lens.assembly_id == assembly_id]


def assembly_name(state: OpticalState, element_index: int) -> str | None:
    """The name of this element's assembly, or None if it is in none."""
    assembly_id = state.elements[element_index].assembly_id
    return None if assembly_id is None else state.assembly_names[assembly_id]


def make_assembly(
    state: OpticalState, first_index: int, last_index: int, name: str | None = None
) -> int:
    """Group the elements from ``first_index`` to ``last_index`` (inclusive) into an assembly.

    The gaps between them are locked. Assemblies wholly inside the run are absorbed into the
    new one. Nothing is moved.

    Parameters
    ----------
    state : OpticalState
        The bench to change.
    first_index, last_index : int
        The first and last element of the run.
    name : str, optional
        The assembly's name; "Assembly <id>" if not given.

    Returns
    -------
    int
        The new assembly's id.

    Raises
    ------
    ValueError
        If the run has fewer than two lenses, goes beyond the bench, or would cut an
        existing assembly in two. Nothing is changed then.
    """
    lenses = state.elements
    if not 0 <= first_index < last_index < len(lenses):
        raise ValueError(
            f"An assembly needs two or more neighbouring elements; elements {first_index} to "
            f"{last_index} are not that"
        )
    for edge_index in (first_index, last_index):
        members = assembly_indices(state, edge_index)
        if members[0] < first_index or members[-1] > last_index:
            raise ValueError(
                f"Element {edge_index} is in an assembly that reaches beyond elements "
                f"{first_index} to {last_index}: include all of it, or split it first"
            )

    for absorbed_id in {lens.assembly_id for lens in lenses[first_index : last_index + 1]}:
        if absorbed_id is not None:
            del state.assembly_names[absorbed_id]

    assembly_id = state.next_assembly_id
    state.next_assembly_id += 1
    state.assembly_names[assembly_id] = name if name else default_assembly_name(assembly_id)
    for index in range(first_index, last_index + 1):
        lenses[index].assembly_id = assembly_id
        lenses[index].locked_to_next = index < last_index
    return assembly_id


def split_assembly(state: OpticalState, element_index: int, unlock: bool = True) -> None:
    """Dissolve this element's assembly; its elements stay where they are.

    Parameters
    ----------
    state : OpticalState
        The bench to change.
    element_index : int
        Any element of the assembly. Nothing happens if it is in none.
    unlock : bool
        If True (the default), also unlock the gaps inside the assembly, so that its
        elements move independently again.
    """
    assembly_id = state.elements[element_index].assembly_id
    if assembly_id is None:
        return
    members = assembly_indices(state, element_index)
    for index in members:
        state.elements[index].assembly_id = None
        if unlock and index < members[-1]:
            state.elements[index].locked_to_next = False
    del state.assembly_names[assembly_id]


def rename_assembly(state: OpticalState, element_index: int, name: str) -> None:
    """Rename this element's assembly, e.g. "Scan lens" (#109); blank gives it its usual
    name, "Assembly N". Spaces at either end are dropped.

    Raises
    ------
    ValueError
        If the element is in no assembly.
    """
    assembly_id = state.elements[element_index].assembly_id
    if assembly_id is None:
        raise ValueError(f"Element {element_index} is in no assembly")
    state.assembly_names[assembly_id] = name.strip() or default_assembly_name(assembly_id)


def default_assembly_name(assembly_id: int) -> str:
    """What an assembly is called until the user names it."""
    return f"Assembly {assembly_id}"


def flip_assembly(state: OpticalState, element_index: int) -> list[int]:
    """Turn this element's assembly round as a whole, in the same stretch of the axis.

    The order of the elements is reversed and each catalogue lens is flipped, so the
    assembly is the mirror image of what it was, with the gaps inside it in reverse order. A
    paraxial lens and an aperture are the same both ways round, so only their positions
    change; an obstruction, turned about the vertical axis, is mirrored in x. Flipping twice
    restores the assembly. An element in no assembly is mirrored on its own.

    Returns
    -------
    list of int
        The new order as a list of old element indices, so the caller can reorder anything
        it keeps per element.

    Raises
    ------
    ValueError
        If the assembly holds the first lens and turning it would break the rules for the
        source plane (``placement.source_plane_problem``), if its turned ends would overlap
        a neighbour, if it holds a fold mirror, as light would then meet the fold from the
        other side, or a curved mirror (``curved_mirror_turn_reason``, #383), or if it holds
        a datasheet objective (#355), which works one way only. Nothing is changed then.
    """
    members = assembly_indices(state, element_index)
    _refuse_one_way_parts([state.elements[index] for index in members])

    # Try it on copies first, so that a refusal leaves the bench as it was.
    trial = replace(state, elements=[copy.copy(element) for element in state.elements])
    _mirror(trial.elements, members)
    placement.keep_source_gap(trial, placement.source_gap_mm(state))
    problem = placement.source_plane_problem(trial)
    problem = problem or overlap_when_turned(state, members)
    if problem is not None:
        raise ValueError(f"The assembly cannot be turned round here. {problem}")

    _mirror(state.elements, members)
    state.source_z = trial.source_z
    first, last = members[0], members[-1]
    return list(range(first)) + members[::-1] + list(range(last + 1, len(state.elements)))


def _refuse_one_way_parts(assembly: list[AnyElement]) -> None:
    """Raise ValueError, saying why, if an assembly of these elements has one way round only
    (``flip_assembly``)."""
    mirrors = [element for element in assembly if isinstance(element, PlacedMirror)]
    curved = [mirror for mirror in mirrors if mirror.is_curved]
    if curved:
        raise ValueError(curved_mirror_turn_reason(curved[0], alone=len(assembly) == 1))
    if mirrors:
        raise ValueError("A fold mirror, or an assembly that holds one, cannot be turned round")
    if any(is_beam_splitter_cube(element) for element in assembly):
        raise ValueError(CUBE_TURN_REASON)
    if any(getattr(element, "objective", None) for element in assembly):
        raise ValueError(
            "A datasheet objective, or an assembly that holds one, cannot be turned round"
        )


def turned_round(new_elements: list[AnyElement]) -> list[AnyElement]:
    """New elements that are not on the bench yet, turned round in place as ``flip_lens`` (one) or
    ``flip_assembly`` (several, which are placed as an assembly) turns them once they are there.

    Returns
    -------
    list of AnyElement
        Turned copies, in their new order; as they were where turning changes nothing (a
        paraxial lens, an aperture).

    Raises
    ------
    ValueError
        If they have one way round only, saying why.
    """
    turned = [copy.copy(element) for element in new_elements]
    if len(turned) == 1:
        flip_lens(OpticalState(elements=turned), 0)
        return turned
    _refuse_one_way_parts(turned)
    _mirror(turned, list(range(len(turned))))
    return turned


def _mirror(elements: list[AnyElement], members: list[int]) -> None:
    """Turn the run ``members`` of ``elements`` round in place (see ``flip_assembly``)."""
    first, last = members[0], members[-1]
    start_z, end_z = elements[first].z, elements[last].back_z
    gap_after_locked = elements[last].locked_to_next  # the gap behind the whole assembly
    # Each gap keeps its medium (``media``): the inner gaps' come in the reverse order.
    inner_media = [elements[index].medium_after for index in members[:-1]][::-1]
    medium_behind = elements[last].medium_after

    # Mirror each element about the middle of the stretch: its back vertex lands where the
    # mirror image of its front vertex was.
    for index in members:
        element = elements[index]
        element.z = start_z + end_z - element.back_z
        if isinstance(element, PlacedLens) and not element.is_paraxial:
            element.flipped = not element.flipped
        if isinstance(element, PlacedLens) and element.tilt_x_deg != 0.0:
            element.tilt_x_deg = -element.tilt_x_deg  # turned about y, a lean about x reverses
        if isinstance(element, PlacedLens) and element.polarisation is not None:
            element.polarisation = element.polarisation.turned_round()
        if isinstance(element, PlacedObstruction):
            # Turned round about the vertical (y) axis, it is mirrored in x.
            element.centre_x_mm = -element.centre_x_mm
            element.vane_angle_deg = (180.0 - element.vane_angle_deg) % 360.0

    elements[first : last + 1] = elements[first : last + 1][::-1]
    # A lock belongs to a gap, not to an element. The gaps inside the assembly are all
    # locked, and the gap behind it is unchanged, so set the flags by position again.
    for index in members:
        elements[index].locked_to_next = index < last or gap_after_locked
    for index, medium in zip(members, [*inner_media, medium_behind], strict=True):
        elements[index].medium_after = medium


def curved_mirror_turn_reason(mirror: PlacedMirror, alone: bool = True) -> str:
    """Why a curved mirror, or an assembly that holds one (``alone`` False), is not turned
    round (#383): the mirror is coated on one side, the side the light meets. A convex mirror
    is a mirror of negative radius (``PlacedMirror``: positive is concave)."""
    what = mirror.name if alone else "An assembly that holds a curved mirror"
    reason = f"{what} cannot be turned round: a curved mirror is coated on one side only"
    if mirror.is_off_axis or mirror.oap_part is not None:  # its shape is fixed
        return f"{reason}."
    return f"{reason}. For a convex mirror give it a negative radius (positive is concave)."


def flip_lens(state: OpticalState, element_index: int) -> None:
    """Turn one lens around.

    Lenses in an assembly cannot be flipped on their own (see ``flip_assembly``). A
    paraxial lens and an aperture are the same both ways round. None of those changes, nor
    does any other element on its own (a lone obstruction is not mirrored, #396).

    Raises
    ------
    ValueError
        If the lens is a datasheet objective (its object side is its front), or the turned
        lens would overlap a neighbour, or the element is a curved mirror
        (``curved_mirror_turn_reason``). Nothing is changed then.
    """
    element = state.elements[element_index]
    if isinstance(element, PlacedMirror) and element.is_curved:
        raise ValueError(curved_mirror_turn_reason(element))
    if isinstance(element, PlacedLens) and element.is_objective:
        raise ValueError(f"{element.name} cannot be turned round: its object side is its front")
    if is_beam_splitter_cube(element):
        raise ValueError(CUBE_TURN_REASON)
    if isinstance(element, PlacedLens) and element.assembly_id is None and not element.is_paraxial:
        problem = overlap_when_turned(state, [element_index])
        if problem is not None:
            raise ValueError(f"The lens cannot be turned round here. {problem}")
        element.flipped = not element.flipped
        if element.tilt_x_deg != 0.0:
            element.tilt_x_deg = -element.tilt_x_deg  # turned about y, as ``_mirror`` turns it
        if element.polarisation is not None:
            element.polarisation = element.polarisation.turned_round()


def overlap_when_turned(
    state: OpticalState, members: list[int], gap_to_be_set: int | None = None
) -> str | None:
    """Why the run ``members`` cannot be turned round without overlapping a neighbour; None
    if it can. The bench is not changed.

    Only the gaps either side of the run can be affected. ``gap_to_be_set`` names a gap (by
    the index of the element in front) that the caller is about to set, so is not checked.
    """
    turned = [copy.copy(element) for element in state.elements]
    _mirror(turned, members)
    for front_index in (members[0] - 1, members[-1]):
        if front_index == gap_to_be_set or not 0 <= front_index < len(turned) - 1:
            continue
        excess_mm = gaps.new_overlap_mm(
            *turned[front_index : front_index + 2], *state.elements[front_index : front_index + 2]
        )
        if excess_mm:
            shown_mm = math.ceil(excess_mm * 10.0) / 10.0  # rounded up, so it is enough
            return (
                f"It would overlap its neighbour: it needs {shown_mm:g} mm more room. "
                "Move the neighbour away first"
            )
    return None


# ---------------------------------------------------------------------- Plossl pairs


def in_plossl_pair(state: OpticalState, element_index: int) -> bool:
    """True if the lens is one of a Plossl pair."""
    return assembly_name(state, element_index) == PLOSSL_NAME
