"""Putting another lens in the place of one, with its gaps (#593): the one way in which both the search
(``lens_swap``) and the user's choice from its list change a bench, so that what is listed is what
the bench then does. It has no Qt code.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import fields, replace

import numpy as np

from raycrafter.core import gaps
from raycrafter.core.design_fingerprint import design_fingerprint
from raycrafter.core.design_request import DesignRequest, checked_request
from raycrafter.core.gap_optimisation import COLLIMATE, FOCUS, apply_gap, current_gap_mm
from raycrafter.core.gap_search import GapChange, gap_ranges_mm, set_design_gaps
from raycrafter.core.lens_swap_request import swap_problem
from raycrafter.core.replacement import replace_lenses
from raycrafter.core.state import OpticalState, PlacedLens

GAP_FITS_MM = 1e-6
ROOM_MM = 1000.0  # made on both sides of a lens while it is replaced
DOES_NOT_FIT = "does not fit between its neighbours"


def put_lens(
    state: OpticalState,
    request: DesignRequest,
    element_index: int,
    lens: PlacedLens | None,
    flipped: bool,
    gaps_mm: np.ndarray | None = None,
) -> None:
    """Put a lens in the place of another and set the request's gaps; every other gap keeps its
    length, and to relay or focus so does the place of the image plane, unless its gap is one of them.

    What hangs on the place (name, lock, stop, own tolerances, medium behind) passes to the new
    lens, as in ``replacement``. The search and ``apply_lens_swap`` both use this function.

    Parameters
    ----------
    state : OpticalState
        Changed; if it raises, some of it may be changed already, so use a copy.
    request : DesignRequest
        The task and the gaps; a checked one.
    element_index : int
        The lens to swap.
    lens : PlacedLens or None
        The new one; None for the present one.
    flipped : bool
        Which way round it is to stand.
    gaps_mm : numpy.ndarray, optional
        The lengths of the request's gaps; left as they come if not given.

    Raises
    ------
    ValueError
        If the lens does not fit.
    """
    elements = state.elements
    old = elements[element_index]
    assert isinstance(old, PlacedLens)
    last_index = len(elements) - 1
    beside = [gap for gap in (element_index - 1, element_index) if 0 <= gap <= last_index]
    lengths_mm = {gap: current_gap_mm(state, gap) for gap in beside}
    overlaps_mm = {gap: gaps.minimum_gap_mm(state, gap) - lengths_mm[gap] for gap in beside}
    source_z, front_z, image_z = state.source_z, old.z, state.image_z
    image_stays = request.goal == FOCUS and not request.moves_image_gap(state)

    if lens is not None:
        lens = copy.deepcopy(lens)
        lens.flipped = flipped
        _replace_with_room(state, element_index, lens)
    elif flipped != old.flipped:
        old.flipped = flipped
    # The front of the lens stays where it was, and what stands behind follows at the same gap.
    new = elements[element_index]
    new.z = front_z
    _move_behind(state, element_index, lengths_mm[element_index])
    state.source_z = source_z
    for gap in beside:
        overlap_mm = gaps.minimum_gap_mm(state, gap) - lengths_mm[gap]
        if overlap_mm <= max(0.0, overlaps_mm[gap]) + GAP_FITS_MM:  # as an imported design may have
            continue
        if gap not in request.gap_indices:
            raise ValueError(DOES_NOT_FIT)
        _move_behind(state, gap, lengths_mm[gap] + overlap_mm)
    if image_stays:
        _make_room(state, request, image_z)
        state.image_z = image_z
    if gaps_mm is not None:
        set_design_gaps(state, request, gaps_mm)


def _move_behind(state: OpticalState, gap: int, length_mm: float) -> None:
    """Give a gap a length by moving all that stands behind it, locks or no locks."""
    behind = state.elements[gap + 1 :]
    shift_mm = state.elements[gap].back_z + length_mm - (behind[0].z if behind else state.image_z)
    for element in behind:
        element.z += shift_mm
    state.image_z += shift_mm


def _replace_with_room(state: OpticalState, element_index: int, lens: PlacedLens) -> None:
    """``replacement.replace_lenses`` with much room on both sides and the gaps beside unlocked for
    the time being: where the lens is to stand is ``put_lens``'s business, and what is refused
    there is that it does not fit in the end."""
    elements = state.elements
    old = elements[element_index]
    in_front = elements[element_index - 1] if element_index > 0 else None
    locks = state.source_gap_locked, state.image_gap_locked, old.locked_to_next
    lock_in_front = in_front is not None and in_front.locked_to_next
    state.source_gap_locked = state.image_gap_locked = old.locked_to_next = False
    if in_front is not None:
        in_front.locked_to_next = False
    for element in elements[element_index:]:
        element.z += ROOM_MM
    for element in elements[element_index + 1 :]:
        element.z += ROOM_MM
    state.image_z += 2.0 * ROOM_MM
    replace_lenses(state, element_index, element_index, [lens])
    state.source_gap_locked, state.image_gap_locked, lock_behind = locks
    state.elements[element_index].locked_to_next = lock_behind
    if in_front is not None:
        in_front.locked_to_next = lock_in_front


def _make_room(state: OpticalState, request: DesignRequest, image_z: float) -> None:
    """Shorten the request's gaps until the last element is in front of an image plane that stays
    where it is."""
    for gap in request.gap_indices:
        over_mm = state.last_back_z() + gaps.MIN_IMAGE_GAP_MM - image_z
        if over_mm <= 0.0:
            return
        shortest, _longest = gap_ranges_mm(state, replace(request, gap_indices=(gap,)))
        length_mm = current_gap_mm(state, gap)
        shorter_mm = max(float(shortest[0]), length_mm - over_mm)
        if shorter_mm < length_mm:
            apply_gap(state, gap, COLLIMATE, shorter_mm)  # what stands behind it follows
    if state.last_back_z() + gaps.MIN_IMAGE_GAP_MM - image_z > GAP_FITS_MM:
        raise ValueError(DOES_NOT_FIT)


def apply_lens_swap(
    state: OpticalState,
    request: DesignRequest,
    element_index: int,
    lens: PlacedLens | None,
    flipped: bool,
    changes: Sequence[GapChange],
    design: str,
) -> None:
    """Put one of the lenses that ``find_better_lenses`` found on the bench, with its gaps: all of
    it or, if it raises, nothing.

    Parameters
    ----------
    state : OpticalState
        The bench to change.
    request : DesignRequest
        The result's ``request.design_request()``.
    element_index : int
        The lens to swap.
    lens : PlacedLens or None
        The part, as ``placement.make_lens`` gives it; None for the present lens.
    flipped : bool
        The alternative's ``flipped``.
    changes : sequence of GapChange
        Its ``changes``.
    design : str
        The result's ``design``.

    Raises
    ------
    ValueError
        If anything the result depends on has changed since, or the lens can no longer be
        swapped, as it was put in an assembly or a gap was locked.
    """
    if design != design_fingerprint(state):
        raise ValueError("The design has changed since these lenses were found: search again")
    problem = swap_problem(state, element_index)
    if problem is not None:
        raise ValueError(problem)
    ordered = sorted(changes, key=lambda change: change.element_index)
    # The gaps were found under the search's own shortest gap, so none is too short here.
    indices = tuple(change.element_index for change in ordered)
    request = replace(request, gap_indices=indices, smallest_gap_mm=0.0)
    request = checked_request(state, request, image_gap_alone=True)
    trial = copy.deepcopy(replace(state, imported_from=None))  # the import record is large
    lengths_mm = np.array([change.after_mm for change in ordered])
    put_lens(trial, request, element_index, lens, flipped, lengths_mm)
    for each in fields(OpticalState):
        if each.name != "imported_from":
            setattr(state, each.name, getattr(trial, each.name))
