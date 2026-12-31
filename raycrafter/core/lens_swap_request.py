"""What the user asks when a lens is to be swapped for a better one (#593): which lens, what the
design is to do, and which lenses may take its place.

Only the lens is needed. The task and its targets are those of ``design_request`` and are read
off the bench where that is safe (``complete_request``): an expander that is collimated is to stay
one with the magnification it has. ``swap_problem`` says which lenses cannot be swapped, and why.

Which lenses are looked at
--------------------------
A magnification to reach decides which lenses can take the place of one, but only as long as the
gaps cannot make up for another focal length. So, unless the user gives a range:

- with one gap free and a magnification asked for, lenses of any focal length are looked at, and
  first-order optics leaves out those that cannot reach it;
- with more gaps free, those from half to twice the present focal length
  (``FOCAL_RATIOS_FREE``), as nearly any lens then reaches it with some gaps;
- without a magnification, those within a tenth of it (``FOCAL_RATIOS_FIXED``): a lens of half the
  focal length would always win, with a spot half as large, and be another design.

What was left out is said in the result.

A space to be kept free and a greatest pulse stretching are asked for as in the other searches
(``SearchLimits``, which the request inherits); ``lens_swap_limits`` says where the space may be on a
bench with anything on it, and what is refused. It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace

from raycrafter.core import gaps
from raycrafter.core.correction_collar import has_collar
from raycrafter.core.cylinders import is_shaped
from raycrafter.core.design_form import (
    NEARLY_PARALLEL_URAD,
    design_now,
    gap_choices,
    likeliest_task,
    starting_magnification,
)
from raycrafter.core.design_request import (
    EXPAND,
    MAGNIFICATION_TOLERANCE_PERCENT,
    RELAY,
    SMALLEST_GAP_MM,
    DesignRequest,
    checked_request,
    task_problem,
)
from raycrafter.core.gap_optimisation import COLLIMATE
from raycrafter.core.instruments import single_part_indices
from raycrafter.core.lens_swap_limits import (
    checked_swap_place,
    free_space_gaps,
    pulse_problem,
    space_problem,
    swap_place_words,
)
from raycrafter.core.replacement import SAME_FOCAL_LENGTH_TOLERANCE, focal_length_mm
from raycrafter.core.search_limits import BETWEEN, SearchLimits, SpaceAndPulse, checked_limits
from raycrafter.core.state import OpticalState, PlacedLens
from raycrafter.core.stop import filled_stop

FOCAL_RATIOS_FREE = (0.5, 2.0)
FOCAL_RATIOS_FIXED = (1.0 - SAME_FOCAL_LENGTH_TOLERANCE, 1.0 + SAME_FOCAL_LENGTH_TOLERANCE)
DESIGNS_LISTED = 10  # lenses listed, beside the present one
SWAP_BUILDS = 40  # of each lens listed: the middle one is then known to about 0.02
PREFERENCE_MARGIN_PERCENT = 5.0  # by which another supplier's lens must be better


@dataclass(frozen=True)
class LensSwapRequest(SearchLimits):
    """Which lens to swap, and for what. The limits on free space and pulse stretching are
    ``SearchLimits``'s, for the whole design; the place of the space is as
    ``lens_swap_limits.checked_swap_place`` has it.

    Attributes
    ----------
    element_index : int
        The lens.
    task : str or None
        As ``DesignRequest.task``; None for the one the bench is set up for.
    gap_indices : tuple of int or None
        The gaps that are set again for each lens, as ``DesignRequest.gap_indices``; None for the
        two beside the lens and, to relay or focus, the one to the image plane, as far as they can
        be moved. Every other gap keeps its length.
    magnification : float or None
        For EXPAND and RELAY; None for the one the bench has, if it is adjusted.
    magnification_tolerance_percent, longest_mm, smallest_gap_mm
        As in ``DesignRequest``.
    suppliers : tuple of str or None
        Only these suppliers' lenses, by their full names; None for all.
    preferred_supplier : str or None
        Another supplier's lens is put before this one's only if it is better by more than
        ``preference_margin_percent`` of the spot or angle; by simulated builds, by 0.01 of the Strehl
        ratio for each per cent.
    same_kind : bool
        True for lenses of the present one's kind only (achromats for an achromat).
    focal_lengths_mm : (float, float) or None
        The shortest and longest focal length, without the sign (the present lens's); None
        for the range in the module docstring.
    largest_diameter_mm : float or None
        Of the glass.
    known_coatings_only : bool
        True, as in the other searches, to leave out parts whose coating's range is not known (a
        zinc selenide lens for 10 um was offered at 850 nm, #611); otherwise they are marked.
    allow_discontinued : bool
        True to try parts that are no longer sold too; they are marked. The present lens is
        listed in any case.
    designs : int
        How many to list.
    builds : int
        How many builds of each of them to simulate, to put them in order by, near the diffraction limit
        (``lens_swap_builds``); 0 for none.
    free_space_gaps : tuple of int or None
        Filled in, not asked for: the gaps, by the element in front, of which one is to have the free
        space (``lens_swap_limits.free_space_gaps``).
    """

    element_index: int
    task: str | None = None
    gap_indices: tuple[int, ...] | None = None
    magnification: float | None = None
    magnification_tolerance_percent: float = MAGNIFICATION_TOLERANCE_PERCENT
    longest_mm: float | None = None
    smallest_gap_mm: float = SMALLEST_GAP_MM
    suppliers: tuple[str, ...] | None = None
    preferred_supplier: str | None = None
    preference_margin_percent: float = PREFERENCE_MARGIN_PERCENT
    same_kind: bool = False
    focal_lengths_mm: tuple[float, float] | None = None
    largest_diameter_mm: float | None = None
    known_coatings_only: bool = True
    allow_discontinued: bool = False
    designs: int = DESIGNS_LISTED
    builds: int = SWAP_BUILDS
    free_space_gaps: tuple[int, ...] | None = None

    @property
    def has_limits(self) -> bool:
        """True if a free space or a greatest pulse stretching is asked for."""
        return self.free_space_mm is not None or self.gdd_limit_fs2 is not None

    @property
    def free_space_words(self) -> str:
        """Where the space is to be, in words."""
        return swap_place_words(self.free_space_at)

    def free_at_place_mm(self, measured: SpaceAndPulse) -> float:
        """The free length that a design has where it is asked for: the longest of the gaps there."""
        if not self.free_space_gaps:
            return math.inf  # any length: only parallel light is there
        free = [measured.free_before_mm, *measured.free_between_mm, measured.free_behind_mm]
        return max(free[gap + 1] for gap in self.free_space_gaps)

    def design_request(self) -> DesignRequest:
        """The task, targets and gaps, once they are filled in (``complete_request``). A limit
        added to ``DesignRequest`` is passed on once it has a field of the same name here."""
        assert self.task is not None and self.gap_indices is not None
        shared = {each.name for each in fields(DesignRequest)} & {
            each.name for each in fields(self)
        }
        return DesignRequest(**{name: getattr(self, name) for name in shared})


def swap_problem(state: OpticalState, element_index: int) -> str | None:
    """Why this element cannot be swapped for a better lens, or None if it can."""
    if not 0 <= element_index < len(state.elements):
        return f"There is no element {element_index}"
    lens = state.elements[element_index]
    if not isinstance(lens, PlacedLens):
        return "Only a lens can be swapped for another"
    if state.return_passes:
        return (
            "The light comes back through the lenses of this design, and meets a lens twice: "
            "swapping one is not possible there yet"
        )
    if lens.is_objective:
        return "A datasheet objective is not swapped: it is an ideal lens with given values"
    if lens.is_black_box:
        return "A black-box lens cannot be swapped for a better one yet"
    if has_collar(lens):  # an objective from its published lenses
        return "An objective is not swapped: no single lens of the catalogue does its work"
    if is_shaped(lens):
        return "A cylindrical or rectangular lens cannot be swapped for a better one yet"
    if single_part_indices(state, element_index) is not None:
        return (
            "This lens is inside a part that is bought or made whole, and cannot be swapped alone"
        )
    if lens.assembly_id is not None:
        return (
            "This lens is part of an assembly, whose lenses belong together: split the assembly "
            "first, or replace the lens by hand"
        )
    if lens.is_tilted:
        return "A tilted plate cannot be swapped for a lens"
    stop = filled_stop(state)
    if stop is not None and stop.element_index >= element_index:
        return (
            "The fields fill the stop, which is "
            + ("this lens" if stop.element_index == element_index else "behind this lens")
            + ": with another lens they would send other light, and the designs could not be "
            "compared. Turn off that the fields fill the stop first"
        )
    wavelength_nm = state.selected_field.wavelength_nm
    power_free = not math.isfinite(focal_length_mm(lens, wavelength_nm))
    if lens.window or lens.cube or lens.polarisation or power_free:
        return "This part does not focus light, so there is no better lens for it"
    return None


def likely_task(state: OpticalState) -> str | None:
    """The task the bench is set up for, or None if that cannot be told: light that is meant to be
    brought to a focus must come together on the image plane, and light that is meant
    to leave collimated must be nearly so."""
    task = likeliest_task(state)
    now = design_now(state, task)
    if DesignRequest(task, ()).goal == COLLIMATE:
        return task if now.quality < NEARLY_PARALLEL_URAD else None
    return task if math.isfinite(now.task.reached) else None


def gaps_to_set(state: OpticalState, element_index: int, task: str) -> tuple[int, ...]:
    """The gaps set again for each lens unless told otherwise (``LensSwapRequest.gap_indices``).

    Raises
    ------
    ValueError
        If none of them can be moved, with the reason.
    """
    beside = {element_index - 1, element_index, len(state.elements) - 1}
    if state.focusing_elements[0] is state.elements[element_index]:
        beside.add(gaps.SOURCE_GAP_INDEX)
    wanted = [choice for choice in gap_choices(state, task) if choice.index in beside]
    chosen = tuple(choice.index for choice in wanted if choice.suggested)
    if not chosen:
        reasons = [choice.problem for choice in wanted if choice.problem is not None]
        raise ValueError(
            "None of the gaps beside this lens can change"
            + (f": {reasons[0][0].lower()}{reasons[0][1:]}" if reasons else "")
        )
    return chosen


def complete_request(state: OpticalState, request: LensSwapRequest) -> LensSwapRequest:
    """The request with the task, the gaps, the magnification and the range of focal lengths
    filled in where they were left open.

    Raises
    ------
    ValueError
        If the lens cannot be swapped, the task cannot be told, or the request makes no sense.
    """
    problem = swap_problem(state, request.element_index)
    if problem is not None:
        raise ValueError(problem)
    _check_limits(request)
    request = _with_shared_limits(state, request)
    task = request.task
    if task is None:
        task = likely_task(state)
        if task is None:
            raise ValueError(
                "What this design is for cannot be told from its light as it is: say which task "
                "it has (expand, relay, focus or collimate)"
            )
    elif (problem := task_problem(state, task)) is not None:
        raise ValueError(problem)
    gap_indices = request.gap_indices
    if gap_indices is None:
        gap_indices = gaps_to_set(state, request.element_index, task)
    magnification = request.magnification
    if magnification is None and task in (EXPAND, RELAY):
        magnification = starting_magnification(design_now(state, task))
    request = replace(
        request, task=task, gap_indices=tuple(gap_indices), magnification=magnification
    )
    checked = checked_request(state, request.design_request(), image_gap_alone=True)
    request = replace(request, gap_indices=checked.gap_indices)
    if request.free_space_mm is not None:
        request = replace(request, free_space_gaps=free_space_gaps(state, request))
    problem = space_problem(state, request) or pulse_problem(state, request)
    if problem is not None:
        raise ValueError(problem)
    if request.focal_lengths_mm is None:
        lens = state.elements[request.element_index]
        assert isinstance(lens, PlacedLens)
        now_mm = abs(focal_length_mm(lens, state.selected_field.wavelength_nm))
        if magnification is None:
            low, high = FOCAL_RATIOS_FIXED
        elif len(checked.gap_indices) > 1:
            low, high = FOCAL_RATIOS_FREE
        else:
            return request
        request = replace(request, focal_lengths_mm=(low * now_mm, high * now_mm))
    return request


def _with_shared_limits(state: OpticalState, request: LensSwapRequest) -> LensSwapRequest:
    """The request with its ``SearchLimits`` checked and filled in."""

    def check_place(place: str) -> str:
        if request.free_space_mm is None and place == BETWEEN:
            return place  # what it is unless told otherwise, on a bench of one lens too
        return checked_swap_place(state, place)

    wavelengths_nm = tuple(sorted({light.wavelength_nm for light in state.fields}))
    return checked_limits(replace(request, free_space_gaps=None), wavelengths_nm, check_place)


def _check_limits(request: LensSwapRequest) -> None:
    """Raise ValueError unless the limits on the lenses make sense."""
    if request.focal_lengths_mm is not None:
        low, high = request.focal_lengths_mm
        if not (0.0 <= low <= high and high > 0.0):
            raise ValueError(
                "The focal lengths must be a shortest and a longest, without a sign: "
                "the lenses found have that of the present one"
            )
    if request.largest_diameter_mm is not None and not request.largest_diameter_mm > 0.0:
        raise ValueError("The largest diameter must be more than 0")
    if not request.preference_margin_percent >= 0.0:
        raise ValueError("The margin for a preferred supplier must be 0 % or more")
    if request.suppliers is not None and not request.suppliers:
        raise ValueError("Give at least one supplier, or none at all for every supplier")
    if not (request.designs >= 1 and request.designs == int(request.designs)):
        raise ValueError("The number of designs must be a whole number, at least 1")
