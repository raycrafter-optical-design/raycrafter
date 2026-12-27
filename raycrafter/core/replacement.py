"""Replacing lenses in place: swap a lens (or a run of lenses) for another on the bench.

This is how a design sketched with paraxial lenses is turned into real parts, or one part is
compared with another of the same focal length (issue #63). It has no Qt code.

Where the new lens goes
-----------------------
A real lens has thickness, so "in place" needs a rule. The new lens is placed so that its
rear principal plane is where the old lens's was. For a paraxial (thin) lens that plane is
the lens itself. A collimated beam then comes to a focus about where it did before, so what
changes is the aberrations, not the focus. Locked gaps take precedence:

- If the gap in front is locked, the front vertex stays where it is.
- Otherwise, if the gap behind is locked, the back vertex stays where it is.
- If both are locked, the front vertex stays, and the lenses joined to it behind (and the
  image plane, if its gap is locked too) shift by the change in length, so every locked
  gap keeps its length.

If the new lens would then overlap a neighbour, a gap that is free grows to make room: the
run moves back from the lens in front, and the lens behind it, with everything beyond, moves
back (the image plane too; behind the last lens it is pushed back if the new lens would reach
it). Only a locked gap is not changed: if the new lens would overlap what stands beyond it
(only a rim overlap, as every locked gap keeps its length), the replacement is refused with the
reason and nothing changes. A locked gap from the source plane keeps its length.

A lens of a Plossl pair is not replaced on its own unless the pair is split first
(``replace_lens`` with ``split_plossl_pair``); ``plossl.replace_plossl_pair`` replaces both.
"""

from __future__ import annotations

import copy
import functools
import math
from collections.abc import Sequence
from dataclasses import astuple, fields, replace

import numpy as np

from raycrafter.core import assemblies, gaps, optic_builder, placement
from raycrafter.core.black_box import check_black_box_media, check_black_box_wavelengths
from raycrafter.core.cylinders import is_shaped
from raycrafter.core.materials import AIR
from raycrafter.core.prescription import LensSurface
from raycrafter.core.state import (
    AnyElement,
    BeamField,
    OpticalState,
    PlacedLens,
    PlacedMirror,
    new_element_id,
)
from raycrafter.core.stop import take_up_own_stop
from raycrafter.lenscatalog import whitebox

SAME_FOCAL_LENGTH_TOLERANCE = 0.10  # "same f" lists lenses within ±10% of the focal length
OVERLAP_TOLERANCE_MM = 1e-9  # lenses may touch, allowing for rounding
REMEMBERED_FOCAL_LENGTHS = 1000  # of different lenses and wavelengths (``focal_length_mm``)


def lenses_alone(
    lenses: Sequence[PlacedLens | PlacedMirror], wavelength_nm: float, medium_in_front: str = "air"
) -> OpticalState:
    """A bench holding only copies of these lenses (or curved mirrors), traced at one wavelength.

    Each copy keeps the medium behind it (``medium_after``); ``medium_in_front`` fills the
    space in front of the first (#188).
    """
    copies = copy.deepcopy(lenses)
    return OpticalState(
        elements=[*copies],
        fields=[BeamField(wavelength_nm=wavelength_nm)],
        image_z=copies[-1].back_z + 10.0,
        source_medium=medium_in_front,
    )


def focal_length_mm(lens: PlacedLens, wavelength_nm: float) -> float:
    """The effective focal length (mm) of one lens on its own, at this wavelength.

    Negative for a diverging lens; infinite for one with no power (a flat plate).
    """
    if lens.paraxial_focal_length_mm is not None:
        return lens.paraxial_focal_length_mm
    if lens.black_box is not None:
        # Its surfaces are only flat air (``placement.black_box_surfaces``): the power is the
        # surrogate's
        surrogate = whitebox.surrogate(lens.black_box)
        return surrogate.paraxial(wavelength_nm / 1000.0)["effective_focal_length_mm"]
    if all(surface.is_flat for surface in lens.surfaces_in_use()):
        return math.inf  # a window or filter: Optiland's paraxial trace would divide by zero
    surfaces = tuple(astuple(surface) for surface in lens.surfaces_in_use())
    return _focal_length_of_surfaces_mm(surfaces, wavelength_nm)


@functools.lru_cache(maxsize=REMEMBERED_FOCAL_LENGTHS)
def _focal_length_of_surfaces_mm(surface_values: tuple, wavelength_nm: float) -> float:
    """The focal length of a lens with these surfaces (each a ``LensSurface`` as a tuple).

    Remembered, as the bench viewer asks for every lens on each change, even during a drag.
    """
    surfaces = [LensSurface(*values) for values in surface_values]
    # Its place and size do not matter: the trace is paraxial.
    lens = PlacedLens(part_number="", surfaces=surfaces, semi_aperture=1.0, z=10.0)
    return float(optic_builder.build_optic(lenses_alone([lens], wavelength_nm)).paraxial.f2())


def principal_planes_z(
    lenses: list[PlacedLens], wavelength_nm: float
) -> tuple[float, float] | None:
    """z (mm) of the front and rear principal planes of a run of lenses, taken on their own.

    Returns None if the run has no power (it is afocal), as it then has no principal planes.
    """
    if len(lenses) == 1 and lenses[0].is_paraxial:
        return lenses[0].z, lenses[0].z  # a thin lens is its own principal plane
    state = lenses_alone(lenses, wavelength_nm)
    paraxial = optic_builder.build_optic(state).paraxial
    with np.errstate(divide="ignore"):  # a run with no power (a window) has f = infinity
        focal_length_mm = float(paraxial.f2())
    if optic_builder.is_afocal(focal_length_mm):
        return None
    # Optiland gives the front principal plane relative to the first surface, and the rear
    # one relative to the image surface.
    front_z = state.elements[0].z + float(paraxial.P1())
    rear_z = state.image_z + float(paraxial.P2())
    return front_z, rear_z


def anchored_front_z(
    old_lenses: list[PlacedLens], new_lenses: list[PlacedLens], wavelength_nm: float
) -> float:
    """Front-vertex z for the new run so its rear principal plane is where the old one's was.

    If either run is afocal, the new run is centred where the old one was instead.
    """
    old_planes = principal_planes_z(old_lenses, wavelength_nm)
    new_planes = principal_planes_z(new_lenses, wavelength_nm)
    if old_planes is None or new_planes is None:
        old_centre_z = 0.5 * (old_lenses[0].z + old_lenses[-1].back_z)
        new_length = new_lenses[-1].back_z - new_lenses[0].z
        return old_centre_z - 0.5 * new_length
    return new_lenses[0].z + (old_planes[1] - new_planes[1])


def replace_lens(
    state: OpticalState, element_index: int, new_lens: PlacedLens, split_plossl_pair: bool = False
) -> None:
    """Put ``new_lens`` in place of a lens, as the module docstring describes.

    The new lens takes over the old one's place in an assembly, the lock on the gap behind
    it, if both are catalogue lenses whether it is flipped, and if it is cylindrical or
    rectangular the old lens's turn about the axis. It is copied; its z does not
    matter.

    Parameters
    ----------
    state : OpticalState
        The bench to change.
    element_index : int
        The lens to replace.
    new_lens : PlacedLens
        The replacement.
    split_plossl_pair : bool
        If the lens is one of a Plossl pair, the pair must be split first (its gap is then
        unlocked); True does that. To replace both, use ``plossl.replace_plossl_pair``.

    Raises
    ------
    ValueError
        If the lens is one of a Plossl pair and ``split_plossl_pair`` is False, or the new
        lens would overlap a neighbour. Nothing is changed then (the pair is not split).
    """
    in_pair = assemblies.in_plossl_pair(state, element_index)
    if in_pair and not split_plossl_pair:
        raise ValueError(
            "This lens is one of a Plossl pair: replace both lenses, or split the pair first"
        )
    old_lens = state.elements[element_index]
    if not isinstance(old_lens, PlacedLens):
        raise ValueError("Only a lens can be replaced")
    if old_lens.is_objective or new_lens.is_objective:
        raise ValueError("A datasheet objective is edited with set_objective, not replaced")
    new_lens = copy.deepcopy(new_lens)
    new_lens.element_id = old_lens.element_id  # a script's reference passes to the new lens
    # A paraxial lens has no orientation, and a black box's turning round (its input side
    # backwards) has no meaning for a glass lens or the other way about
    unturnable = (
        old_lens.is_paraxial
        or new_lens.is_paraxial
        or old_lens.is_black_box != new_lens.is_black_box
    )
    if not unturnable:
        new_lens.flipped = old_lens.flipped  # else as it comes: a black-box tube lens flipped
    # A cylindrical or rectangular lens in place of another keeps its turn about the axis, so
    # that its power stays in the same section (#365); a round lens of revolution has none.
    new_lens.rotation_deg = old_lens.rotation_deg if is_shaped(new_lens) else 0.0

    # Split and replace on a copy, so that a refusal leaves the pair as it was.
    trial = copy.deepcopy(replace(state, imported_from=None))  # the import record is large
    if in_pair:
        assemblies.split_assembly(trial, element_index)
    replace_lenses(trial, element_index, element_index, [new_lens])
    for state_field in fields(OpticalState):
        if state_field.name != "imported_from":
            setattr(state, state_field.name, getattr(trial, state_field.name))


def replace_lenses(
    state: OpticalState, first_index: int, last_index: int, new_lenses: list[PlacedLens]
) -> None:
    """Put ``new_lenses`` on the bench in place of lenses ``first_index`` to ``last_index``.

    The new run is placed as the module docstring describes. It takes over the old run's
    assembly and the lock on the gap behind it; the gaps inside a new run of two or more
    lenses are locked (it is meant to be one assembly, such as a Plossl pair). Orientation
    is the caller's business.

    Parameters
    ----------
    state : OpticalState
        The bench to change.
    first_index, last_index : int
        The first and last lens to replace (inclusive).
    new_lenses : list of PlacedLens
        The replacement, in axis order, with the spacing it should have; its own z values
        are only relative. The lenses are copied, so the caller's objects are not changed.

    Raises
    ------
    ValueError
        If the new lenses would overlap a neighbour, or one is a black box with no data for a
        beam's wavelength or in a gap with an immersion medium. Nothing is changed then.
    """
    elements = state.elements
    old_run = [
        element
        for element in elements[first_index : last_index + 1]
        if isinstance(element, PlacedLens)
    ]
    if len(old_run) != last_index - first_index + 1:
        raise ValueError("Only lenses can be replaced")
    if any(lens.is_objective for lens in [*old_run, *new_lenses]):
        raise ValueError("A datasheet objective is edited with set_objective, not replaced")
    check_black_box_wavelengths(new_lenses, [light.wavelength_nm for light in state.fields])
    run_is_last = last_index == len(elements) - 1
    locked_before = first_index > 0 and elements[first_index - 1].locked_to_next
    locked_after = state.image_gap_locked if run_is_last else old_run[-1].locked_to_next

    new_run = copy.deepcopy(new_lenses)
    was_stop = any(lens.is_stop for lens in old_run)
    was_back_aperture = any(lens.is_back_aperture for lens in old_run)
    for position, lens in enumerate(new_run):
        # The ids and roles pass to what takes its place.
        lens.element_id = (
            old_run[position].element_id if position < len(old_run) else new_element_id()
        )
        # The user's name for a lens stays when it is replaced (Rob, 261203); a lens with no
        # counterpart in the old run starts unnamed.
        lens.label = old_run[position].label if position < len(old_run) else ""
        lens.is_stop = was_stop and position == 0
        lens.is_back_aperture = was_back_aperture and position == 0
    new_length = new_run[-1].back_z - new_run[0].z
    name = new_run[0].part_number
    if first_index > 0:
        lowest_z = elements[first_index - 1].back_z
    else:
        lowest_z = placement.FIRST_ELEMENT_MIN_Z
    if locked_before:
        front_z = old_run[0].z
    elif locked_after:
        front_z = old_run[-1].back_z - new_length
    else:
        front_z = anchored_front_z(old_run, new_run, state.selected_field.wavelength_nm)
    if front_z < lowest_z - OVERLAP_TOLERANCE_MM:
        if locked_before:  # only a lens whose old place was already too close to what is in front
            neighbour = "the lens in front" if first_index > 0 else "the start of the bench"
            raise ValueError(f"{name} does not fit here: it would overlap {neighbour}")
        front_z = lowest_z  # the gap in front grows to make room
    shift = front_z - new_run[0].z
    for lens in new_run:
        lens.z += shift

    # With the gap behind locked, the lenses joined to the run behind it move with its back.
    followers = []
    if locked_after and not run_is_last:
        followers = [index for index in gaps.block_indices(state, last_index) if index > last_index]
    end_index = followers[-1] if followers else last_index  # the last lens that moves
    end_is_last = end_index == len(elements) - 1
    image_moves_too = end_is_last and state.image_gap_locked

    # Towards the rim too: the new faces may be concave where the old ones were not (#194).
    # A gap that is free grows to make room; a locked one cannot, so the edit is refused.
    growth_mm = new_run[-1].back_z - old_run[-1].back_z  # how far the back vertex moves
    changed = _changed_pairs(elements, first_index, last_index, end_index, new_run, growth_mm)
    for front_index, front, back in changed:
        if front_index < first_index:
            rim_mm = gaps.new_overlap_mm(front, back, *elements[front_index : front_index + 2])
            if rim_mm > 0.0 and locked_before:
                raise ValueError(
                    f"{name} does not fit here: its surface would overlap the element in front. "
                    "Unlock the gap in front to make room"
                )
            if rim_mm > 0.0:  # move the run, and what is locked behind it, back
                for lens in new_run:
                    lens.z += rim_mm
                growth_mm += rim_mm
                changed = _changed_pairs(
                    elements, first_index, last_index, end_index, new_run, growth_mm
                )
    end_back_z = new_run[-1].back_z if not followers else elements[end_index].back_z + growth_mm

    # What stands behind the run, with its gap free to grow, is pushed back as far as it must.
    push_mm = 0.0
    # The image plane may already be nearer than usual, as in an imported design. Behind a cover
    # glass, in water say, it keeps its depth.
    image_gap_before_mm = state.image_z - state.last_back_z()
    image_gap_mm = min(gaps.minimum_image_gap_mm(state), image_gap_before_mm)
    keeps_depth = old_run[-1].window is not None and state.image_medium() != AIR
    if not end_is_last:
        push_mm = max(0.0, end_back_z - elements[end_index + 1].z)
        for front_index, front, back in changed:
            if front_index == end_index:
                pair_before = elements[front_index : front_index + 2]
                push_mm = max(push_mm, gaps.new_overlap_mm(front, back, *pair_before))
    for front_index, front, back in changed:
        if front_index != end_index or end_is_last:
            if gaps.new_overlap_mm(front, back, *elements[front_index : front_index + 2]):
                raise ValueError(
                    f"{name} does not fit here: its surface would overlap the element behind"
                )

    # The source plane is checked on a copy of the new run of elements, before any change.
    widened = replace(state, elements=elements[:first_index] + new_run + elements[last_index + 1 :])
    placement.keep_source_gap(widened, placement.source_gap_mm(state))
    problem = placement.source_plane_problem(widened)
    if problem is not None:
        raise ValueError(f"{name} does not fit here. {problem}")

    following = [elements[index] for index in followers]
    pushed = elements[end_index + 1 :]
    for position, lens in enumerate(new_run):
        lens.assembly_id = old_run[0].assembly_id
        lens.locked_to_next = True
        # Each gap keeps its medium (``media``); a longer run's extra gaps take the last one's.
        lens.medium_after = old_run[min(position, len(old_run) - 1)].medium_after
    new_run[-1].locked_to_next = old_run[-1].locked_to_next
    new_run[-1].medium_after = old_run[-1].medium_after
    check_black_box_media(widened)  # a box in an immersion medium stops every trace (#270)
    elements[first_index : last_index + 1] = new_run
    take_up_own_stop(state, new_run)

    for element in following:
        element.z += growth_mm
    for element in pushed:  # the gap in front of them grows; every gap beyond is as it was
        element.z += push_mm
    state.image_z += push_mm if pushed else 0.0
    if image_moves_too or (end_is_last and keeps_depth):
        state.image_z += growth_mm
    elif end_is_last:
        # The image plane stays put unless the last lens would now reach it.
        state.image_z = max(state.image_z, elements[-1].back_z + image_gap_mm)
    state.source_z = widened.source_z


def _changed_pairs(
    elements: list[AnyElement],
    first_index: int,
    last_index: int,
    end_index: int,
    new_run: list[PlacedLens],
    growth_mm: float,
) -> list[tuple[int, AnyElement, AnyElement]]:
    """The pairs of neighbours a replacement changes, as ``replace_lenses`` would leave them.

    ``new_run`` is already in place along the axis; it replaces elements ``first_index`` to
    ``last_index``. Those behind it up to ``end_index`` are locked to it and move by
    ``growth_mm``. Each entry is the index (before the edit) of the old pair's front element,
    then the new pair.
    """
    pairs: list[tuple[int, AnyElement, AnyElement]] = []
    if first_index > 0:
        pairs.append((first_index - 1, elements[first_index - 1], new_run[0]))
    behind: list[AnyElement] = [new_run[-1]]
    for element in elements[last_index + 1 : end_index + 1]:
        moved = copy.copy(element)
        moved.z += growth_mm
        behind.append(moved)
    behind += elements[end_index + 1 : end_index + 2]  # the one that stays, if any
    for step, (front, back) in enumerate(zip(behind, behind[1:])):
        pairs.append((last_index + step, front, back))
    return pairs
