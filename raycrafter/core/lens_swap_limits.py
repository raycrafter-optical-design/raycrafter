"""The limits of ``search_limits``, a space kept free and a greatest pulse stretching, for swapping a
lens of any design (#593): where the space may be, what is refused, and what is known early.

A search for a whole new lens knows its bench: a few lenses in a row, every gap its own to set. A lens
that is swapped stands on a bench with anything else on it, and most gaps keep their length. So:

- the space is a **stretch** of the axis between two neighbouring elements of any kind, or an end of
  the bench and the element next to it. Each is named, as ``DesignRequest.gap_indices`` names
  gaps, by the element in front. ``free_space_gaps`` finds those that a place in words means; the
  space is kept if any one of them has it;
- a space that no lens could leave free, as its gap is not to change, is refused at once
  (``space_problem``), and so is a limit on the pulse where the rest of the design has a
  dispersion that nobody knows (``rest_gdd``).

``SpaceKept`` is the space as the search needs it: for one trial, and for thousands of lenses at
once, whose rims count too. It has no Qt code.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from raycrafter.core.design_check import field_nearest_axis
from raycrafter.core.design_form import gap_name
from raycrafter.core.gap_optimisation import FOCUS
from raycrafter.core.gaps import SOURCE_GAP_INDEX, air_gaps
from raycrafter.core.materials import AIR
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.replacement import focal_length_mm
from raycrafter.core.search_limits import (
    BEFORE,
    BEHIND,
    BETWEEN,
    NAMED_GAP,
    ROUNDING_MM,
    SpaceAndPulse,
    reach_mm,
    space_and_pulse,
)
from raycrafter.core.state import BeamField, OpticalState, PlacedLens

if TYPE_CHECKING:
    from raycrafter.core.lens_swap_request import LensSwapRequest

# First-order gaps are not quite those of the best light, and the magnification may be a little off:
# a lens is left out early only if it is short of the space by more than this and this share of it.
SPACE_MARGIN_MM = 2.0
SPACE_MARGIN_SHARE = 0.05
NOT_COUNTED = "is not known and not counted"


# -------------------------------------------------------------------- where the space is


def _numbered_lenses(state: OpticalState) -> list[int]:
    """The elements that "gap 1" and "between" count as lenses: not windows, plates and cubes."""
    return [
        index
        for index, element in enumerate(state.elements)
        if isinstance(element, PlacedLens)
        and not (element.window or element.cube or element.polarisation or element.is_tilted)
    ]


def checked_swap_place(state: OpticalState, place: Any) -> str:
    """A place for the free space as the request has it: ``"before"`` or ``"behind"`` the lens that is
    swapped, ``"between"`` two lenses, ``"gap 1"``, ``"gap 2"``, ... (behind the first lens, the
    second, ...; a number alone is one of these, as in the other searches), or an element's id for
    the gap behind it.

    Raises
    ------
    ValueError
        If this design has no such place.
    """
    if any(place == element.element_id for element in state.elements):
        return str(place)
    asked = str(place).strip().lower()
    asked = NAMED_GAP + asked if asked.isdigit() else asked
    most = len(_numbered_lenses(state)) - 1
    named = [f"{NAMED_GAP}{number}" for number in range(1, most + 1)]
    if asked in (BEFORE, BEHIND, *named) or (asked == BETWEEN and named):
        return asked
    if asked == BETWEEN:
        raise ValueError(
            "A space kept free between two lenses needs two, and this design has one: ask for it "
            f"{BEFORE!r} or {BEHIND!r} the lens (free_space_at)"
        )
    gap_words = f", {BETWEEN!r} two lenses, in one gap ({', '.join(map(repr, named))})"
    raise ValueError(
        f"The free space must be {BEFORE!r} or {BEHIND!r} the lens that is swapped"
        f"{gap_words if named else ''} or behind an element given by its id, not {place!r}"
    )


def free_space_gaps(state: OpticalState, request: LensSwapRequest) -> tuple[int, ...]:
    """The stretches, each by the element in front, of which one is to have the free space; empty if
    it is there whatever the lens, as nothing but parallel light is.

    That is so behind the last element where the light leaves collimated, and in front of the
    first where every beam comes in along the axis: the image and the source plane can be anywhere.
    """
    place, last = request.free_space_at, len(state.elements) - 1
    lenses = _numbered_lenses(state)
    if place == BEFORE:
        found = [request.element_index - 1]  # ``SOURCE_GAP_INDEX`` for the first element
    elif place == BEHIND:
        found = [request.element_index]
    elif place == BETWEEN:
        found = list(range(lenses[0], lenses[-1]))
    elif place.startswith(NAMED_GAP) and place not in {e.element_id for e in state.elements}:
        number = int(place.removeprefix(NAMED_GAP))
        found = list(range(lenses[number - 1], lenses[number]))
    else:
        found = [state.element_index(place)]
    if found == [last] and request.design_request().goal != FOCUS:
        return ()
    if found == [SOURCE_GAP_INDEX] and all(
        isinstance(field, BeamField) and not field.angle_to_axis_deg and not field.vergence_dioptres
        for field in state.fields
    ):
        return ()
    return tuple(found)


def swap_place_words(place: str) -> str:
    """A place (``checked_swap_place``) in words."""
    if place == BEFORE:
        return "in front of the lens that is swapped"
    if place == BEHIND:
        return "behind the lens that is swapped"
    if place == BETWEEN:
        return "between two lenses"
    if place.startswith(NAMED_GAP):
        number = int(place.removeprefix(NAMED_GAP))
        return f"between lens {number} and lens {number + 1}"
    return f"behind {place}"


PARALLEL_LIGHT_SENTENCE = (
    "The light is parallel there, so any space can be left free whatever the lens"
)


# ------------------------------------------------------------------- what is refused


def can_change(state: OpticalState, request: LensSwapRequest, gap: int) -> bool:
    """True if the length of a stretch is not the same with every lens and all gaps."""
    assert request.gap_indices is not None
    if gap in request.gap_indices:
        return True
    if gap == len(state.elements) - 1:  # the image plane stays: what moves changes this gap
        return request.design_request().goal == FOCUS
    # The gap from the source plane is set by moving the first lens, whatever stands before it.
    first_lens = state.elements.index(state.focusing_elements[0])
    return SOURCE_GAP_INDEX in request.gap_indices and gap == first_lens - 1


def space_problem(state: OpticalState, request: LensSwapRequest) -> str | None:
    """Why no lens could leave the space free, or None if one might. The request is complete."""
    if request.free_space_mm is None or not request.free_space_gaps:
        return None
    space = SpaceKept.on(state, request)
    if any(can_change(state, request, gap) for gap in space.gaps):
        ends = {SOURCE_GAP_INDEX, len(state.elements) - 1}
        longest_mm = request.longest_mm
        if longest_mm is not None and longest_mm <= space.free_mm and not ends & set(space.gaps):
            return "The free space must be less than the greatest length"
        return None
    lengths_mm = stretches_mm(state)
    # A lens with a flat or bulging face leaves the most: its own reach does not count.
    most_mm = {gap: float(space.free_in(lengths_mm, gap, 0.0, 0.0)) for gap in space.gaps}
    gap = max(most_mm, key=lambda each: most_mm[each])
    if most_mm[gap] >= space.free_mm - ROUNDING_MM:
        return None
    locked = state.source_gap_locked if gap == SOURCE_GAP_INDEX else air_gaps(state)[gap].locked
    why = (
        "is locked: unlock it, let it change (gaps)"
        if locked
        else "is not one of the gaps that may change: add it to them (gaps)"
    )
    return (
        f"{space.free_mm:g} mm cannot stay free {request.free_space_words}: the gap "
        f"{_stretch_name(state, gap)} has at most {max(most_mm[gap], 0.0):.4g} mm, and it {why} or "
        "ask for less"
    )


def _stretch_name(state: OpticalState, gap: int) -> str:
    """``design_form.gap_name``, for the first element of any kind."""
    if gap == SOURCE_GAP_INDEX:
        source = "Object" if state.has_finite_object else "Source plane"
        return f"{source} → {state.elements[0].name}"
    return gap_name(state, gap)


# ------------------------------------------------------------------- the space in the search


def stretches_mm(state: OpticalState) -> list[float]:
    """Every length along the axis, vertex to vertex: from the source plane to the first element,
    behind each element, the last to the image plane."""
    return [state.elements[0].z - state.source_z] + [gap.width_mm for gap in air_gaps(state)]


@dataclass(frozen=True, eq=False)
class SpaceKept:
    """The free space of a swap.

    Attributes
    ----------
    free_mm : float
    gaps : tuple of int
        The stretches (``free_space_gaps``), one of which is to have it.
    element_index : int
        The lens that is swapped.
    reach_front_mm, reach_back_mm : tuple of float
        How far each element reaches into the gap in front of it and behind it
        (``search_limits.reach_mm``); 0 for the lens that is swapped, whose reach each lens brings.
    """

    free_mm: float
    gaps: tuple[int, ...]
    element_index: int
    reach_front_mm: tuple[float, ...]
    reach_back_mm: tuple[float, ...]

    @classmethod
    def on(cls, state: OpticalState, request: LensSwapRequest) -> SpaceKept:
        """That of a complete request that has one."""
        assert request.free_space_mm is not None and request.free_space_gaps is not None
        index = request.element_index
        front, back = (
            tuple(
                0.0 if number == index else reach_mm(element, at_back)
                for number, element in enumerate(state.elements)
            )
            for at_back in (False, True)
        )
        return cls(request.free_space_mm, request.free_space_gaps, index, front, back)

    @property
    def nearly_mm(self) -> float:
        """The space, less what first-order gaps may be off by."""
        return self.free_mm * (1.0 - SPACE_MARGIN_SHARE) - SPACE_MARGIN_MM

    def reaches_mm(self, gap: int, lens_front_mm: Any, lens_back_mm: Any) -> Any:
        """How much of a stretch the glass on its two sides takes, for lenses that reach so far."""
        taken_mm: Any = 0.0
        if gap != SOURCE_GAP_INDEX:
            taken_mm = lens_back_mm if gap == self.element_index else self.reach_back_mm[gap]
        if gap + 1 < len(self.reach_front_mm):
            behind = gap + 1 == self.element_index
            taken_mm = taken_mm + (lens_front_mm if behind else self.reach_front_mm[gap + 1])
        return taken_mm

    def free_in(
        self, lengths_mm: Sequence[Any], gap: int, lens_front_mm: Any, lens_back_mm: Any
    ) -> Any:
        """The free length of one stretch, given them all (``stretches_mm``)."""
        return lengths_mm[gap + 1] - self.reaches_mm(gap, lens_front_mm, lens_back_mm)

    def longest_mm(self, lengths_mm: Sequence[Any], lens_front_mm: Any, lens_back_mm: Any) -> Any:
        """The free length of the stretch that has the most, for one lens or many."""
        free = [self.free_in(lengths_mm, gap, lens_front_mm, lens_back_mm) for gap in self.gaps]
        return np.max(np.broadcast_arrays(*free), axis=0)


def lens_reach_mm(lens: PlacedLens) -> tuple[float, float]:
    """How far a lens, the way round it stands, reaches in front of it and behind it."""
    return reach_mm(lens, at_back=False), reach_mm(lens, at_back=True)


# ------------------------------------------------------------------------- the pulse


def gdd_not_counted(state: OpticalState, but: int | None = None) -> str:
    """A sentence that names the datasheet objectives and ideal lenses of a design ("" with none):
    they have no glass to work the GDD out from, and count as 0, but the real ones do stretch a
    pulse, an objective often more than all the other lenses. ``but`` is an element to pass over."""
    objectives: list[str] = []
    ideal: list[str] = []
    for index, element in enumerate(state.elements):
        if index != but and isinstance(element, PlacedLens) and element.is_paraxial:
            (objectives if element.is_objective else ideal).append(element.name)
    said = []
    if objectives:
        whose = "The objective's" if len(objectives) == 1 else "The objectives'"
        said.append(f"{whose} own pulse stretching {NOT_COUNTED} ({', '.join(objectives)})")
    if ideal:
        what = "the ideal lens" if len(ideal) == 1 else "the ideal lenses"
        said.append(f"The pulse stretching of {what} {NOT_COUNTED} ({', '.join(ideal)})")
    return ". ".join(said)


def measured(state: OpticalState, request: LensSwapRequest) -> SpaceAndPulse:
    """What a design leaves free and does to a pulse, along the field nearest the axis. Its
    ``gdd_note`` names what the GDD leaves out (``gdd_not_counted``)."""
    found = space_and_pulse(state, request, field_nearest_axis(state))
    if found.gdd_fs2 is not None:
        found.gdd_note = ". ".join(
            each for each in (found.gdd_note, gdd_not_counted(state)) if each
        )
    return found


def rest_gdd(state: OpticalState, request: LensSwapRequest) -> SpaceAndPulse:
    """The same of the design without the glass of the lens that is swapped: an ideal lens stands
    in its place, so that a glass of the present lens that has no dispersion formula is no reason to
    refuse a limit."""
    without = copy.deepcopy(replace(state, imported_from=None))
    lens = without.elements[request.element_index]
    assert isinstance(lens, PlacedLens)
    if not lens.is_paraxial:
        focal_mm = focal_length_mm(lens, state.selected_field.wavelength_nm)
        ideal = make_paraxial_lens(focal_mm, 0.5 * (lens.z + lens.back_z))
        ideal.element_id, ideal.medium_after = lens.element_id, lens.medium_after
        without.elements[request.element_index] = ideal
    return measured(without, request)


def pulse_problem(state: OpticalState, request: LensSwapRequest) -> str | None:
    """Why this design's pulse stretching cannot be limited, or None if it can."""
    now = measured(state, request)  # it raises at a wavelength that a black box has no data for
    if request.gdd_limit_fs2 is None or now.gdd_fs2 is not None:
        return None
    rest = rest_gdd(state, request)
    if rest.gdd_fs2 is not None:
        return None
    return (
        "How much this design stretches a pulse is not known, so it cannot be limited: "
        f"{rest.gdd_note}"
    )


def adds_up_on_axis(state: OpticalState) -> bool:
    """True if the dispersion of a design with another lens is that of the rest and that of the lens's
    glass along its axis, whatever the gaps: the ray it is taken along runs on the axis, and no
    gap holds a medium."""
    field = state.fields[field_nearest_axis(state)]
    if isinstance(field, BeamField):
        off = (field.angle_deg, field.angle_x_deg, field.offset_mm, field.offset_x_mm)
    else:
        off = (field.height_x_mm, field.height_y_mm, 0.0, 0.0)
    media = [state.source_medium, *(element.medium_after for element in state.elements)]
    return not any(off) and all(medium == AIR for medium in media)
