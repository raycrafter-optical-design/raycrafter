"""Moving elements along the axis, as dragging them does, and swapping neighbouring blocks.

An element moves with its *block*: the elements joined to it by locked gaps
(``gaps.block_indices``). Dragged past the centre of a neighbouring block, a block with a
lens in it changes places with that block.

Apertures are treated differently, as an iris is slipped in and out of a system without
disturbing the lenses. A single aperture that is on its own, or held between locked gaps
among lenses (``gaps.is_held_aperture``), moves by itself to the free place nearest where it is
wanted: past lenses, and into or out of locked gaps and assemblies, which close up behind it
and open to take it in, as when it is deleted and placed afresh (``placement``). A block of
apertures alone likewise goes past lenses, though not into locked gaps, and a lens dragged
past apertures leaves them where they stand. Dragging a lens of a block moves the whole
block, the apertures in it too. (An aperture that a locked gap joins to the image plane and
to nothing in front moves like a lens, taking the image plane with it.) A fold mirror, which has
no thickness along the path either, follows the rules for apertures throughout.

No move leaves surfaces overlapping: neighbours with concave facing surfaces stop where these
touch towards the rim (``gaps.Clearances``, which lets a bench that already overlaps be
edited without getting worse).

Every function works on an ``OpticalState`` and has no Qt code; ``OpticalModel`` offers them
as methods.
"""

from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np

from raycrafter.core import gaps, placement
from raycrafter.core.black_box import black_box_medium_problem
from raycrafter.core.state import AnyElement, OpticalState, is_thin_insert


def block_centre_z(state: OpticalState, members: list[int]) -> float:
    """z of the middle of a block of adjacent elements, from its first front to last back."""
    elements = state.elements
    return 0.5 * (elements[members[0]].z + elements[members[-1]].back_z)


def move_element(
    state: OpticalState, element_index: int, requested_front_z: float
) -> list[int] | None:
    """Move an element (and its block) so its front vertex is near the request.

    The rules at the front of the bench hold (``placement``): with the source gap locked the
    source plane moves with the first lens. A block with a lens in it that is carried past
    the centre of the neighbouring block changes places with it
    if there is room (``_try_swap``); otherwise it stays between its neighbours (nothing
    overlaps), and the last element stays before the image plane. A single free or held
    aperture, and a block of apertures alone, goes to the free place nearest the request
    (see the module docstring). If the gap to the image plane is locked, the image plane
    moves with the last block. If the element cannot be moved as asked, it stays as near as
    it can, or does not move.

    Returns
    -------
    list of int or None
        If the order changed, the new order as a list of old indices, so the caller can
        reorder anything it keeps per element. None when the order is unchanged.

    A move that would leave a black box beside an immersion medium is not made at all
    (``box_move_refusal``, #270): the media stay with their gaps, so a box carried past a lens,
    or past an iris or mirror that separates two media, may end up beside one.
    """
    placement.check_position(requested_front_z)
    if box_move_refusal(state, element_index, requested_front_z) is not None:
        return None
    return _move_unchecked(state, element_index, requested_front_z)


def _move_unchecked(
    state: OpticalState, element_index: int, requested_front_z: float
) -> list[int] | None:
    """``move_element`` without the black-box check."""
    members = gaps.block_indices(state, element_index)
    loose = _loose_apertures(state)
    is_loose = _contains(loose, state.elements[element_index])
    if gaps.is_held_aperture(state, element_index) or (is_loose and len(members) == 1):
        return _move_single_aperture(state, element_index, requested_front_z)
    shift_wanted = requested_front_z - state.elements[element_index].z
    if is_loose:
        return _move_apertures(state, members, shift_wanted)

    # Move the block on a bench without the loose apertures, then put them back.
    before = list(state.elements)
    clearances = gaps.Clearances(before)
    positions = [element.z for element in before]
    media = [element.medium_after for element in before]
    source_z, image_z, image_gap_locked = state.source_z, state.image_z, state.image_gap_locked
    before_ends = (before[0].z, image_z - before[-1].back_z)
    moved = [before[index] for index in members]
    others = [element for element in loose if not _contains(moved, element)]
    state.elements = [element for element in before if not _contains(others, element)]
    # A locked image gap belongs to the last element; if that is one set aside, it stays.
    state.image_gap_locked = image_gap_locked and not _contains(others, before[-1])
    new_index = _index_of(state.elements, before[element_index])
    _slide_or_swap(state, new_index, shift_wanted, clearances)
    state.image_gap_locked = image_gap_locked
    # The block moved, or one it changed places with, may now cover a standing aperture.
    for block in gaps.blocks(state):
        moved_block = [state.elements[index] for index in block]
        _step_clear_of(state, moved_block, others, before_ends, clearances)
    state.elements = _in_axis_order(state.elements + others, before)

    problem = placement.source_plane_problem(state)
    lowest_z, image_gap_mm = _end_limits(before_ends)
    ends_broken = state.elements[0].z < lowest_z - placement.Z_TOLERANCE_MM or (
        state.image_z - state.elements[-1].back_z < image_gap_mm - placement.Z_TOLERANCE_MM
    )
    broken = ends_broken or _overlaps(state, clearances) or _splits_an_assembly(state)
    if problem is not None or broken:
        for element, z, medium in zip(before, positions, media):
            element.z, element.medium_after = z, medium
        state.elements, state.source_z, state.image_z = before, source_z, image_z
        return None
    return _new_order(before, state.elements)


def _move_single_aperture(
    state: OpticalState, element_index: int, requested_z: float
) -> list[int] | None:
    """Take one aperture or mirror out and put it into the free place nearest ``requested_z``, which
    may be in a locked gap; only the locks and assembly around it follow."""
    before = list(state.elements)
    aperture = before[element_index]
    # Between the same two neighbours nothing but its position changes.
    if gaps.is_held_aperture(state, element_index):
        clearances = gaps.Clearances(before)
        in_front = before[element_index - 1]  # a held aperture is never the first element
        if element_index == len(before) - 1:
            behind_z = highest_z = state.image_z - gaps.MIN_IMAGE_GAP_MM
        else:
            behind = before[element_index + 1]
            behind_z = behind.z
            highest_z = behind.z - clearances.gap_mm(aperture, behind)
        if in_front.back_z <= requested_z <= behind_z:
            lowest_z = in_front.back_z + clearances.gap_mm(in_front, aperture)
            aperture.z = float(np.clip(requested_z, lowest_z, highest_z))
            return None

    # Taken out and put back, so that what was around it closes up and what is around its
    # new place opens to take it. If it cannot go back in, everything is put back as it was.
    saved = (
        [(element.z, element.locked_to_next, element.assembly_id) for element in before],
        dict(state.assembly_names),
        state.image_gap_locked,
        state.source_z,
        state.fields_fill_stop,
    )
    try:
        placement.delete_element(state, element_index)
    except ValueError:  # it would leave a black box beside an immersion medium (#270)
        return None  # refused before anything changed
    state.fields_fill_stop = saved[4]  # it is the same aperture, if it is the stop
    front_z = placement.free_front_z(
        state, [aperture], requested_z, max_back_z=state.image_z - gaps.MIN_IMAGE_GAP_MM
    )
    try:
        if front_z is None:
            raise ValueError("no free place")
        aperture.z = front_z
        aperture.locked_to_next, aperture.assembly_id = False, None
        placement.insert_elements(state, [aperture])
    except ValueError:
        for element, (z, locked, assembly_id) in zip(before, saved[0]):
            element.z, element.locked_to_next, element.assembly_id = z, locked, assembly_id
        state.elements = before
        state.assembly_names = saved[1]
        state.image_gap_locked, state.source_z = saved[2], saved[3]
        return None
    return _new_order(before, state.elements)


def _loose_apertures(state: OpticalState) -> list[AnyElement]:
    """The apertures and mirrors in blocks without a lens, except a block joined to the image
    plane."""
    loose = []
    for members in gaps.blocks(state):
        block = [state.elements[index] for index in members]
        joined_to_image = state.image_gap_locked and members[-1] == len(state.elements) - 1
        if all(is_thin_insert(element) for element in block) and not joined_to_image:
            loose += block
    return loose


def _move_apertures(
    state: OpticalState, members: list[int], shift_wanted: float
) -> list[int] | None:
    """Move a block of loose apertures or mirrors to the free place nearest where it is
    wanted."""
    before = list(state.elements)
    block = [before[index] for index in members]
    rest = replace(state, elements=[element for element in before if not _contains(block, element)])
    front_z = placement.free_front_z(
        rest,
        block,
        block[0].z + shift_wanted,
        max_back_z=state.image_z - gaps.MIN_IMAGE_GAP_MM,
        into_locked_gaps=False,  # a drag does not capture it in a locked gap
    )
    if front_z is None:
        return None
    shift = front_z - block[0].z
    for element in block:
        element.z += shift
    # Put back as one run: an element left standing at an end of it must not come between.
    centre_z = 0.5 * (block[0].z + block[-1].back_z)
    new_index = sum(
        (0.5 * (other.z + other.back_z), _index_of(before, other)) < (centre_z, members[0])
        for other in rest.elements
    )
    state.elements = rest.elements[:new_index] + block + rest.elements[new_index:]
    return _new_order(before, state.elements)


def _slide_or_swap(
    state: OpticalState, element_index: int, shift_wanted: float, clearances: gaps.Clearances
) -> None:
    """Move the block of one element: swap it with a neighbour it is carried past, or slide it."""
    elements = state.elements
    members = gaps.block_indices(state, element_index)
    first, last = members[0], members[-1]
    is_last_block = last == len(elements) - 1
    wanted_centre_z = block_centre_z(state, members) + shift_wanted

    # Dragged past the centre of the next block to the right, or the previous one?
    if not is_last_block:
        right_members = gaps.block_indices(state, last + 1)
        if wanted_centre_z > block_centre_z(state, right_members):
            if _try_swap(state, members, right_members, clearances):
                return
    if first > 0:
        left_members = gaps.block_indices(state, first - 1)
        if wanted_centre_z < block_centre_z(state, left_members):
            if _try_swap(state, left_members, members, clearances):
                return

    block = [elements[index] for index in members]
    block_width = block[-1].back_z - block[0].z
    first_lens_offset = placement.lens_offset_mm(block)
    lowest_front_z, highest_front_z = -np.inf, np.inf
    if first > 0:
        in_front = elements[first - 1]
        lowest_front_z = in_front.back_z + clearances.gap_mm(in_front, block[0])
    else:
        lowest_front_z, highest_front_z = placement.front_limits(state, 0, first_lens_offset)
    image_moves_too = is_last_block and state.image_gap_locked
    if not image_moves_too:
        if is_last_block:
            next_front_z = state.image_z - gaps.MIN_IMAGE_GAP_MM
        else:
            behind = elements[last + 1]
            next_front_z = behind.z - clearances.gap_mm(block[-1], behind)
        highest_front_z = min(highest_front_z, next_front_z - block_width)

    shift_min = lowest_front_z - block[0].z
    shift_max = highest_front_z - block[0].z
    has_first_lens = bool(state.focusing_elements) and _contains(block, state.focusing_elements[0])
    if has_first_lens and state.source_gap_locked:
        shift_min = max(shift_min, -state.source_z)  # the source plane moves too
    elif has_first_lens:
        shift_min = max(shift_min, state.source_z - state.focusing_elements[0].z)
    if shift_max < shift_min:
        return
    shift = float(np.clip(shift_wanted, shift_min, shift_max))
    for element in block:
        element.z += shift
    if image_moves_too:
        state.image_z += shift
    if has_first_lens and state.source_gap_locked:
        state.source_z += shift  # the source plane moves with the first lens


def _exchange_blocks(
    state: OpticalState, left_members: list[int], right_members: list[int]
) -> None:
    """Exchange two adjacent blocks of elements, so the left one ends up on the right.

    Each block keeps its internal spacing and locks. The air gap between them is kept, unless
    the surfaces now facing each other across it need a longer one
    (``gaps.touching_gap_mm``). The two together start where they did.
    """
    elements = state.elements
    left_block = [elements[index] for index in left_members]
    right_block = [elements[index] for index in right_members]

    left_start = left_block[0].z
    right_start = right_block[0].z
    gap = right_start - left_block[-1].back_z
    gap = max(gap, gaps.touching_gap_mm(right_block[-1], left_block[0]))
    right_width = right_block[-1].back_z - right_start

    # The old right block now starts where the old left one did; the old left one follows.
    for element in right_block:
        element.z += left_start - right_start
    for element in left_block:
        element.z += right_width + gap

    # A gap's medium is kept by the element in front of it (``media``): the gap between the
    # blocks is now behind the old right one, and the gap behind both behind the old left one.
    left_block[-1].medium_after, right_block[-1].medium_after = (
        right_block[-1].medium_after,
        left_block[-1].medium_after,
    )

    low, high = left_members[0], right_members[-1]
    elements[low : high + 1] = right_block + left_block


def box_move_refusal(
    state: OpticalState, element_index: int, requested_front_z: float
) -> str | None:
    """Why moving an element towards ``requested_front_z`` (as ``move_element`` would) is
    refused: it would leave a black box beside an immersion medium (#270). None if it would not.
    The move is tried on a copy; the bench is not changed."""
    if not any(getattr(element, "black_box", None) for element in state.elements):
        return None
    trial = copy.copy(state)
    trial.elements = [copy.copy(element) for element in state.elements]
    trial.assembly_names = dict(state.assembly_names)
    try:
        _move_unchecked(trial, element_index, requested_front_z)
    except ValueError:  # the move itself will say why
        return None
    return black_box_medium_problem(trial)


def _try_swap(
    state: OpticalState,
    left_members: list[int],
    right_members: list[int],
    clearances: gaps.Clearances,
) -> bool:
    """Swap two neighbouring blocks if there is room and the front of the bench allows it.

    The two keep to the same stretch of axis, so that nothing downstream has to move, unless
    concave surfaces that now face each other or a neighbour need more room: then the pair
    takes it from the gaps either side (``_fit_between_neighbours``).
    """
    gap_from_source_mm = placement.source_gap_mm(state)
    before = list(state.elements)
    positions = [element.z for element in before]
    media = [element.medium_after for element in before]
    source_z, image_z = state.source_z, state.image_z
    first, last = left_members[0], right_members[-1]
    old_start_z, old_back_z = before[first].z, before[last].back_z
    _exchange_blocks(state, left_members, right_members)
    if _fit_between_neighbours(state, first, last, clearances, old_start_z):
        if state.image_gap_locked and last == len(before) - 1:
            state.image_z += state.elements[last].back_z - old_back_z
        placement.keep_source_gap(state, gap_from_source_mm)
        if placement.source_plane_problem(state) is None:
            return True
    for element, z, medium in zip(before, positions, media):
        element.z, element.medium_after = z, medium
    state.elements[:] = before
    state.source_z, state.image_z = source_z, image_z
    return False


def _fit_between_neighbours(
    state: OpticalState,
    first: int,
    last: int,
    clearances: gaps.Clearances,
    old_start_z: float,
) -> bool:
    """Shift the run of elements ``first`` to ``last``, as little as possible, clear of the
    elements either side (and of the image plane, unless that moves with it). False, with
    nothing moved, if there is not room for it."""
    elements = state.elements
    run = elements[first : last + 1]
    if first > 0:
        in_front = elements[first - 1]
        lowest_z = in_front.back_z + clearances.gap_mm(in_front, run[0])
    else:
        lowest_z = min(placement.FIRST_ELEMENT_MIN_Z, old_start_z)
    highest_back_z = np.inf
    if last < len(elements) - 1:
        behind = elements[last + 1]
        highest_back_z = behind.z - clearances.gap_mm(run[-1], behind)
    elif not state.image_gap_locked:
        highest_back_z = state.image_z - gaps.MIN_IMAGE_GAP_MM
    highest_z = highest_back_z - (run[-1].back_z - run[0].z)
    if highest_z < lowest_z - placement.Z_TOLERANCE_MM:
        return False
    shift = min(max(run[0].z, lowest_z), highest_z) - run[0].z
    for element in run:
        element.z += shift
    return True


def _end_limits(before_ends: tuple[float, float]) -> tuple[float, float]:
    """The lowest z a move may leave the first element at, and the shortest gap it may leave
    to the image plane (mm), from what they were before it: the usual limits, or what the
    bench already had if that was less, so that such a bench can still be edited."""
    first_z, image_gap_mm = before_ends
    return (
        min(placement.FIRST_ELEMENT_MIN_Z, first_z),
        min(gaps.MIN_IMAGE_GAP_MM, image_gap_mm),
    )


def _step_clear_of(
    state: OpticalState,
    moved: list[AnyElement],
    apertures: list[AnyElement],
    before_ends: tuple[float, float],
    clearances: gaps.Clearances,
) -> None:
    """If a moved block now covers one of the standing apertures, or a concave face of it
    has come over one, put it beside that aperture.

    It goes to the nearer side: the block "hops" over the aperture as it passes its centre.
    It takes the other side if the nearer one is too close to the start of the axis or to
    the image plane (``_end_limits``).
    """
    lowest_z, image_gap_mm = _end_limits(before_ends)
    front_z, back_z = moved[0].z, moved[-1].back_z
    for aperture in sorted(apertures, key=lambda element: element.z):
        # The stretch of axis the aperture cannot stand in: the block, and its concave faces.
        reach_front_z = front_z - clearances.gap_mm(aperture, moved[0])
        reach_back_z = back_z + clearances.gap_mm(moved[-1], aperture)
        tolerance = placement.Z_TOLERANCE_MM
        if not reach_front_z + tolerance < aperture.z < reach_back_z - tolerance:
            continue
        image_moves = state.image_gap_locked and _contains(moved, state.elements[-1])
        to_behind, to_front = aperture.z - reach_front_z, aperture.z - reach_back_z  # shifts
        shifts = sorted((to_behind, to_front), key=abs)
        if abs(to_behind) == abs(to_front):
            shifts = [to_front, to_behind]
        allowed = [
            shift
            for shift in shifts
            if front_z + shift >= lowest_z - placement.Z_TOLERANCE_MM
            and (image_moves or state.image_z - (back_z + shift) >= image_gap_mm)
        ]
        shift = (allowed or shifts)[0]
        for element in moved:
            element.z += shift
        if image_moves:
            state.image_z += shift
        if (
            state.source_gap_locked
            and state.lenses
            and _contains(moved, state.focusing_elements[0])
        ):
            state.source_z += shift
        return


def _overlaps(state: OpticalState, clearances: gaps.Clearances) -> bool:
    """True if any two neighbouring elements are too close (``gaps.Clearances``), or the last
    one passes the image plane."""
    pairs = zip(state.elements, state.elements[1:])
    if any(clearances.too_close(front, back) for front, back in pairs):
        return True
    return bool(state.elements) and state.elements[-1].back_z > state.image_z + 1e-6


def _splits_an_assembly(state: OpticalState) -> bool:
    """True if the elements of some assembly are no longer neighbours."""
    ids = [element.assembly_id for element in state.elements]
    for assembly_id in set(ids) - {None}:
        members = [index for index, each in enumerate(ids) if each == assembly_id]
        if members[-1] - members[0] != len(members) - 1:
            return True
    return False


def _in_axis_order(elements: list[AnyElement], previous: list[AnyElement]) -> list[AnyElement]:
    """The elements from left to right; ties keep the order they had in ``previous``."""

    def position(element: AnyElement) -> tuple[float, int]:
        return 0.5 * (element.z + element.back_z), _index_of(previous, element)

    return sorted(elements, key=position)


def _new_order(before: list[AnyElement], after: list[AnyElement]) -> list[int] | None:
    """``after`` as a list of indices into ``before``; None if the order is unchanged."""
    order = [_index_of(before, element) for element in after]
    return None if order == list(range(len(before))) else order


def _index_of(elements: list[AnyElement], wanted: AnyElement) -> int:
    """The position of this very object (two lenses of one part may compare equal)."""
    return next(index for index, element in enumerate(elements) if element is wanted)


def _contains(elements: list[AnyElement], wanted: AnyElement) -> bool:
    """True if this very object is in the list."""
    return any(element is wanted for element in elements)
