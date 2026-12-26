"""Swapping one lens of a design for a better one from the catalogue (#593).

``find_better_lenses`` tries the catalogue's lenses in the place of one lens, either way round, with
the gaps set again for each, and lists the best, and ``apply_lens_swap`` puts one of them on the
bench. The bench is not changed before that. It takes from half a minute to many minutes, so it runs
only on request, in a worker process or a script, and can be stopped at any time with the best so
far. What is asked for, and which lenses are looked at, is in ``lens_swap_request``. It has no Qt
code.

The search
----------
1. The bench is checked in full (``design_check``). Its light is the measure for every lens: none may
   lose light that gets through now, or focus it inside glass where it does not now.
2. The present lens has its gaps set again by the full search (``gap_search``), as it is and turned
   round, so that what the gaps alone would gain is not put down to another lens.
3. The catalogue's shapes that suit (``lens_shapes``: each shape once, however many coatings it is
   sold with) are sifted by first-order optics (``lens_swap_first_order``): those that cannot have
   the magnification asked for within ``MAGNIFICATION_MARGIN``, or are too small for the light.
4. Each lens left gets one search downhill from its best starting point, the most promising lens
   first. That ranks the lenses as the full search does, in a tenth of its time. With several
   gaps, the best ``SECOND_LOOK`` get ``MORE_DESCENTS`` more.
5. The best get the full search. Each design is checked in full before it is ranked.
6. The designs listed are made once more from the bench as it was, by the very function that applies
   them (``put_lens``), and what is listed is measured on that.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, fields, replace

import numpy as np

from raycrafter.core import gaps
from raycrafter.core.design_check import DesignCheck, best_of, check_design
from raycrafter.core.design_fingerprint import design_fingerprint
from raycrafter.core.design_request import DesignRequest, checked_request
from raycrafter.core.first_order_gaps import first_order_gaps
from raycrafter.core.gap_optimisation import (
    COLLIMATE,
    FOCUS,
    apply_gap,
    current_gap_mm,
    least_light_allowed,
)
from raycrafter.core.gap_search import (
    SAMPLE_SEED,
    GapChange,
    GapSearch,
    Progress,
    SearchStopped,
    best_first,
    checked_in_full,
    gap_ranges_mm,
    search_everywhere,
    set_design_gaps,
    unlike,
)
from raycrafter.core.gap_trials import MARGIN_MM, Aims, GapTrials, Trial
from raycrafter.core.lens_shape_arrays import surface_arrays
from raycrafter.core.lens_shapes import (
    OTHER_KIND,
    USUAL_KINDS,
    LensChoice,
    LensShapeTable,
    lens_shape_table,
)
from raycrafter.core.lens_swap_first_order import (
    MOST_STARTS,
    BenchFirstOrder,
    FirstOrderFit,
    FirstOrderUnavailable,
    index_of,
    matrices_of_shapes,
)
from raycrafter.core.lens_swap_request import LensSwapRequest, complete_request, swap_problem
from raycrafter.core.placement import make_lens
from raycrafter.core.replacement import focal_length_mm, replace_lenses
from raycrafter.core.scanners import has_scanners
from raycrafter.core.state import OpticalState, PlacedLens
from raycrafter.lenscatalog.catalog import CatalogEntry, LensCatalog

MAGNIFICATION_MARGIN = 0.05  # good designs were up to 3.3 % off to first order (measured, #593)
LARGEST_SHARE = 1.1  # of its radius that a lens's light may need to first order
SECOND_LOOK = 40  # lenses searched from more starting points, where several gaps are free
MORE_DESCENTS = 2
SPARE = 2  # lenses given the full search beyond those listed
SAME_PLACE_PERCENT = 2.0  # designs whose light differs by no more share a place in the list
GAP_FITS_MM = 1e-6
ROOM_MM = 1000.0  # made on both sides of a lens while it is replaced

# Why a lens was left out, beside the reasons of ``lens_shapes``
WRONG_MAGNIFICATION = "cannot give the magnification, to first order"
NO_FOCUS = "cannot do the task with any gaps, to first order"
TOO_SMALL = "too small for the light, to first order"
DOES_NOT_FIT = "does not fit between its neighbours"
LOSES_LIGHT = "loses light, or focuses it inside glass, with the gaps that were tried"


@dataclass(frozen=True)
class LensAlternative:
    """One lens in the place of the present one, with its gaps.

    Attributes
    ----------
    place : int
        Its place in the list, from 1; designs that are as good (``SAME_PLACE_PERCENT``) share one.
    is_present_lens : bool
        True for the lens that is there now, as it is or turned round.
    turned_round : bool
        For the present lens, whether it is turned from how it stands now; for another lens,
        whether it is turned from how the catalogue has it.
    flipped : bool
        ``PlacedLens.flipped`` on the bench.
    part_number, supplier, kind, coating : str
        Of the part; the kind is the catalogue's category. Empty where the present lens is
        not in the catalogue.
    focal_length_mm, diameter_mm : float
        The focal length is the supplier's; the diameter that of the glass.
    transmission : float
        The least share of the light, over the design's wavelengths, that its glass and
        coatings pass on the axis; NaN if it is not known.
    coating_unknown, absorption_unknown : bool
        True where that rests on a guess: the coating has no known range (it is taken as uncoated),
        or a glass no absorption data (it is taken as clear).
    discontinued : bool
        True if it is no longer sold.
    same_shape : tuple of str
        Other parts that would trace alike and suit the wavelengths: "part number (coating)".
    changes : tuple of GapChange
        The gaps that were set, with their lengths on the bench now.
    check : DesignCheck
        The full check of the design with this lens.
    searched_fully : bool
        False if only the short search was done, as it was stopped.
    """

    place: int
    is_present_lens: bool
    turned_round: bool
    flipped: bool
    part_number: str
    supplier: str
    kind: str
    coating: str
    focal_length_mm: float
    diameter_mm: float
    transmission: float
    coating_unknown: bool
    absorption_unknown: bool
    discontinued: bool
    same_shape: tuple[str, ...]
    changes: tuple[GapChange, ...]
    check: DesignCheck
    searched_fully: bool

    @property
    def name(self) -> str:
        """The part and which way round it is, e.g. "AC254-100-A, turned round"."""
        return self.part_number + (", turned round" if self.turned_round else "")


@dataclass(frozen=True)
class LensSwapResult:
    """The result of ``find_better_lenses``.

    Attributes
    ----------
    request : LensSwapRequest
        What was asked, with what was left open filled in.
    design : str
        The ``design_fingerprint`` of the bench it was worked out for.
    before : DesignCheck
        The full check of the bench as it is.
    alternatives : tuple of LensAlternative
        Best first. The present lens, as it stands, is always among them, with its gaps set again.
    shapes_in_catalogue, shapes_searched : int
        How many different lens shapes there are, and how many were tried on the bench.
    candidates, candidates_searched : int
        Lenses left after the sifting, each way round counted, and how many were tried.
    left_out : dict of str to int
        How many shapes were left out, by reason.
    coatings_unknown : int
        How many of the shapes that were left in have a coating whose range is not known.
    stopped : bool
        True if it was stopped before it was done.
    trials : int
        How many designs were traced.
    scanner_not_imaged : bool
        As in ``gap_search.GapsOptimisation``.
    """

    request: LensSwapRequest
    design: str
    before: DesignCheck
    alternatives: tuple[LensAlternative, ...]
    shapes_in_catalogue: int
    shapes_searched: int
    candidates: int
    candidates_searched: int
    left_out: dict[str, int]
    coatings_unknown: int
    stopped: bool
    trials: int
    scanner_not_imaged: bool

    @property
    def present(self) -> LensAlternative:
        """The present lens as it stands, with its gaps set again."""
        return next(
            each for each in self.alternatives if each.is_present_lens and not each.turned_round
        )

    @property
    def better(self) -> tuple[LensAlternative, ...]:
        """The alternatives in a better place than the present lens with its gaps set again."""
        return tuple(each for each in self.alternatives if each.place < self.present.place)

    def notes(self) -> list[str]:
        """What the user should know about the result, in sentences."""
        notes = []
        request, best, present = self.request, self.alternatives[0], self.present
        if self.stopped:
            notes.append(
                "It was stopped before it was done: these are the best so far, from "
                f"{self.candidates_searched} of {self.candidates} lenses"
            )
        if not self.better:
            notes.append("No better lens was found than the present one with its gaps set again")
        elif best.is_present_lens:
            notes.append("The present lens is the best, turned round")
        notes += [
            f"Target not met by the best: {target.describe()}" for target in best.check.missed
        ]
        gained = present.check.quality < self.before.quality * (1.0 - SAME_PLACE_PERCENT / 100.0)
        if gained and self.before.task.met:
            notes.append(
                f"Setting the gaps again with the present lens gives {_quality(present.check)}, "
                f"from {_quality(self.before)} now"
            )
        if request.magnification is None and request.task in ("expand", "relay"):
            notes.append(
                "The magnification was left free, as none was given and the design is not adjusted"
            )
        notes.append(self._what_was_searched())
        if self.coatings_unknown:
            notes.append(
                f"The coating's range is not known for {self.coatings_unknown} of these: they are "
                "marked, and taken as uncoated"
            )
        if self.scanner_not_imaged:
            notes.append(
                "Where the scanned beams cross behind the lenses was not looked at, and may move"
            )
        return notes

    def _what_was_searched(self) -> str:
        """How many shapes were tried, and why the others were not."""
        shares = sorted(self.left_out.items(), key=lambda each: -each[1])
        low_high = self.request.focal_lengths_mm
        reasons = []
        for reason, count in shares:
            if low_high is not None and reason.startswith("focal length"):
                reason = f"focal length outside {low_high[0]:.4g} to {low_high[1]:.4g} mm"
            elif reason == OTHER_KIND and not self.request.same_kind:
                reason = "of a kind not looked at (such as cylinders and camera lenses)"
            reasons.append(f"{count} {reason}")
        text = f"Tried {self.shapes_searched} of {self.shapes_in_catalogue} lens shapes"
        return text + (f"; left out: {'; '.join(reasons)}" if reasons else "")


def _quality(check: DesignCheck) -> str:
    """A design's light in words, e.g. "8.21 µm"."""
    return f"{check.quality:.3g} {check.quality_unit}"


# ------------------------------------------------------------------ a lens on the bench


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
    request = replace(request, gap_indices=tuple(change.element_index for change in ordered))
    request = checked_request(state, request, image_gap_alone=True)
    trial = copy.deepcopy(replace(state, imported_from=None))  # the import record is large
    lengths_mm = np.array([change.after_mm for change in ordered])
    put_lens(trial, request, element_index, lens, flipped, lengths_mm)
    for each in fields(OpticalState):
        if each.name != "imported_from":
            setattr(state, each.name, getattr(trial, each.name))


# -------------------------------------------------------------------------- the search


class _HeldTrials(GapTrials):
    """Trials of one lens on the bench, held to the light that gets through with the present one."""

    def hold_to(self, light: np.ndarray, rims_mm: np.ndarray) -> None:
        """The least light each field may have, and how far each may reach over each rim."""
        self.least_light, self.rim_limits_mm = light, rims_mm

    def require_light(self, start: Trial) -> None:
        """Not that of the lens's own start."""


@dataclass
class _Candidate:
    """A lens, one way round, and the best design found with it so far."""

    part: CatalogEntry | None  # None for the present lens
    flipped: bool
    shape: int = -1  # its number in the table; -1 if it is not in it
    transmission: float = math.nan
    coating_unknown: bool = False
    absorption_unknown: bool = False
    fit: FirstOrderFit | None = None
    closeness: float = 0.0  # how unlike the present lens's its focal length is
    starts: list[np.ndarray] | None = None  # those left to search from
    gaps_mm: np.ndarray | None = None  # the best found,
    check: DesignCheck | None = None  # and its full check
    searched: bool = False
    searched_fully: bool = False
    fits: bool = True

    @property
    def is_present(self) -> bool:
        return self.part is None

    @property
    def promise(self) -> float:
        """The candidates are searched in the order of this, the smallest first."""
        return (self.fit.promise if self.fit is not None else 0.0) + 5.0 * self.closeness


@dataclass
class _Sifted:
    """The lenses to try, and what became of the others."""

    candidates: list[_Candidate]
    left_out: dict[str, int]
    coatings_unknown: int = 0


def find_better_lenses(
    state: OpticalState,
    request: LensSwapRequest,
    progress: Progress | None = None,
    stop: Callable[[], bool] | None = None,
    table: LensShapeTable | None = None,
) -> LensSwapResult:
    """Find the catalogue lenses that do best in the place of one lens, without changing the bench.

    Parameters
    ----------
    state : OpticalState
        The bench. All its fields are used.
    request : LensSwapRequest
        Which lens, and what is wanted.
    progress : callable, optional
        Called with the fraction done (0 to 1) and what is being done, with the best so far.
    stop : callable, optional
        Asked before every trial; once it returns True the search ends with the best so far.
    table : LensShapeTable, optional
        The lenses to choose from; the whole catalogue's if left out.

    Raises
    ------
    ValueError
        If the lens cannot be swapped, or what is asked makes no sense, with the reason.
    """
    request = complete_request(state, request)
    return _LensSwap(state, request, progress, stop, table).run()


class _LensSwap:
    """One search."""

    def __init__(
        self,
        state: OpticalState,
        request: LensSwapRequest,
        progress: Progress | None,
        stop: Callable[[], bool] | None,
        table: LensShapeTable | None,
    ) -> None:
        self.design = design_fingerprint(state)
        self.state = copy.deepcopy(replace(state, imported_from=None))  # it may change meanwhile
        self.request, self.index = request, request.element_index
        self.asked = request.design_request()
        self.report = progress if progress is not None else lambda _fraction, _text: None
        self.stop = stop
        self.trials = 0
        self.report(0.0, "Checking the design as it is")
        self.table = table if table is not None else lens_shape_table()
        if request.suppliers is not None or request.preferred_supplier is not None:
            self._check_suppliers()
        lens = self.state.elements[self.index]
        assert isinstance(lens, PlacedLens)
        self.lens = lens
        self.before = check_design(self.state, self.asked)
        self.now_mm = self._gaps_now(self.state)
        self.present_shape = self._shape_of_present()

        trials = GapTrials(self.state, self.asked, self.before.glass_foci)
        start = trials.evaluate(self.now_mm)
        self.least_light = np.zeros(len(state.fields))
        self.rims_mm = np.full((len(self._rims_of(trials)), len(state.fields)), -MARGIN_MM)
        self.is_cut = sum(self.before.rays_through) < sum(self.before.rays_launched)
        if start is not None:
            self.least_light = np.array([least_light_allowed(float(each)) for each in start.light])
            self.rims_mm = np.maximum(start.over_rims_mm, -MARGIN_MM)
        self.rim_elements = self._rims_of(trials)

    def _check_suppliers(self) -> None:
        """Raise ValueError for a supplier the catalogue does not have."""
        known = sorted({part.vendor for shape in self.table.shapes for part in shape.parts})
        asked = [*(self.request.suppliers or ()), self.request.preferred_supplier]
        for name in asked:
            if name is not None and name not in known:
                raise ValueError(f"There is no supplier {name!r}: there are {', '.join(known)}")

    def _gaps_now(self, state: OpticalState) -> np.ndarray:
        return np.array([current_gap_mm(state, gap) for gap in self.asked.gap_indices])

    def _rims_of(self, trials: GapTrials) -> list[int]:
        """The element each rim of a trace belongs to, in the order the light meets them; -1 for a
        rim that is none's."""
        surfaces = trials.optic.surfaces.surfaces
        owner = [-1] * len(surfaces)
        for index in range(len(trials.state.elements)):
            first, last = trials.state.surface_range(index)
            for number in range(first, last + 1):
                owner[number] = index
        return [
            owner[number] for number, surface in enumerate(surfaces) if surface.aperture is not None
        ]

    def _shape_of_present(self) -> int:
        """The present lens's number in the table; -1 if the catalogue does not have it."""
        for number, shape in enumerate(self.table.shapes):
            for part in shape.parts:
                if part.part_number == self.lens.part_number and (
                    self.lens.vendor is None or part.vendor == self.lens.vendor
                ):
                    return number
        return -1

    # ------------------------------------------------------------------ the whole of it

    def run(self) -> LensSwapResult:
        """Search, and list the best."""
        present = _Candidate(None, self.lens.flipped)
        present.gaps_mm, present.check = self.now_mm, self.before
        self.describe_present(present)
        own = [present]
        if self._can_be_turned():
            turned = _Candidate(None, not self.lens.flipped)
            self.describe_present(turned)
            own.append(turned)
        sifted = _Sifted([], {})
        stopped = False
        try:
            for number, candidate in enumerate(own):
                self._progress(
                    0.02 + 0.03 * number, "The present lens with its gaps set again", own
                )
                self.search_fully(candidate)
            self._progress(0.08, "Choosing lenses", own)
            sifted = self.sift()
            self.search_all(own, sifted.candidates)
        except SearchStopped:
            stopped = True
        self.report(0.98, "Checking the best designs in full")
        return self.result(own, sifted, stopped)

    def _can_be_turned(self) -> bool:
        if self.lens.is_paraxial:
            return False
        if self.present_shape < 0:
            return True
        return not self.table.shapes[self.present_shape].is_symmetric

    def _progress(self, fraction: float, text: str, found: Iterable[_Candidate]) -> None:
        """Report, with the best so far, and see whether to stop."""
        if self.stop is not None and self.stop():
            raise SearchStopped
        best = self.best(found, 1)
        if best and best[0].check is not None:
            part = best[0].part
            name = "the present lens" if part is None else part.part_number
            text += f". Best so far: {name}, {_quality(best[0].check)}"
        self.report(fraction, text)

    def search_all(self, own: list[_Candidate], candidates: list[_Candidate]) -> None:
        """Steps 4 and 5 of the module docstring."""
        several = len(self.asked.gap_indices) > 1
        listed = self.request.alternatives + SPARE
        # Roughly how long each step takes, in searches from one starting point.
        second = MORE_DESCENTS * min(SECOND_LOOK, len(candidates)) if several else 0
        fully = (9.0 if not several else 18.0) * min(listed, len(candidates))
        whole = max(1.0, len(candidates) + second + fully)

        def done(steps: float) -> float:
            return 0.1 + 0.87 * steps / whole

        leader = own
        for number, candidate in enumerate(candidates):
            text = f"Lens {number + 1} of {len(candidates)}"
            self._progress(done(number), text, leader)
            self.search_briefly(candidate, 1)
            leader = self.best([*leader, candidate], 1)
        if second:
            again = self.best(candidates, SECOND_LOOK)
            for number, candidate in enumerate(again):
                text = f"A second look at the best, {number + 1} of {len(again)}"
                self._progress(done(len(candidates) + MORE_DESCENTS * number), text, leader)
                self.search_briefly(candidate, MORE_DESCENTS)
                leader = self.best([*leader, candidate], 1)
        last = self.best(candidates, listed)
        for number, candidate in enumerate(last):
            text = f"The full search for the best, {number + 1} of {len(last)}"
            steps = len(candidates) + second + fully * number / len(last)
            self._progress(done(steps), text, leader)
            self.search_fully(candidate)
            leader = self.best([*leader, candidate], 1)

    def best(self, candidates: Iterable[_Candidate], count: int) -> list[_Candidate]:
        """The best few of the candidates that have a design, best first."""
        left = [each for each in candidates if each.check is not None]
        chosen: list[_Candidate] = []
        while left and len(chosen) < count:
            chosen.append(left.pop(best_of([self._order(each) for each in left])))
        return chosen

    def _order(self, candidate: _Candidate) -> tuple[float, float, float]:
        """``DesignCheck.order``, a supplier that is not the preferred one set back a little."""
        assert candidate.check is not None
        task, others, quality = candidate.check.order
        preferred = self.request.preferred_supplier
        if preferred is not None and candidate.part is not None:
            if candidate.part.vendor != preferred:
                quality *= 1.0 + self.request.preference_margin_percent / 100.0
        return task, others, quality

    # ------------------------------------------------------------------ which lenses

    def describe_present(self, candidate: _Candidate) -> None:
        """What the table knows of the present lens."""
        candidate.shape = self.present_shape
        if self.present_shape < 0:
            return
        shape = self.table.shapes[self.present_shape]
        part = self._present_part()
        if part is None or not shape.is_traceable:
            return
        # (Its own part, whatever wavelengths it is coated for: the bench has it.)
        alone = LensShapeTable(LensCatalog([part]))
        choice = alone.choose(self._wavelengths(), kinds=(part.category,))
        if len(choice.parts):
            candidate.transmission = float(choice.transmission[0].min())
            candidate.coating_unknown = bool(choice.coating_unknown[0])
            candidate.absorption_unknown = bool(choice.absorption_unknown[0])

    def _present_part(self) -> CatalogEntry | None:
        if self.present_shape < 0:
            return None
        return next(
            part
            for part in self.table.shapes[self.present_shape].parts
            if part.part_number == self.lens.part_number
        )

    def _wavelengths(self) -> list[float]:
        return sorted({light.wavelength_nm for light in self.state.fields})

    def choose(self) -> LensChoice:
        """The shapes that suit what was asked for."""
        request = self.request
        kinds: tuple[str, ...] = USUAL_KINDS
        if request.same_kind:
            part = self._present_part()
            if part is None:
                raise ValueError(
                    "The present lens is not in the catalogue, so its kind is not known: "
                    "ask for any kind"
                )
            kinds = (part.category,)
        now_mm = focal_length_mm(self.lens, self.state.selected_field.wavelength_nm)
        ranges = None
        if request.focal_lengths_mm is not None:
            low, high = request.focal_lengths_mm
            ranges = [(low, high) if now_mm > 0.0 else (-high, -low)]
        return self.table.choose(
            self._wavelengths(),
            kinds=kinds,
            vendors=request.suppliers,
            focal_length_ranges_mm=ranges,
            diameter_range_mm=None
            if request.largest_diameter_mm is None
            else (0.0, request.largest_diameter_mm),
            allow_unknown_coating=not request.known_coatings_only,
        )

    def sift(self) -> _Sifted:
        """Step 3: the lenses to try, each way round, the most promising first."""
        choice = self.choose()
        left_out = {reason: len(numbers) for reason, numbers in choice.left_out.items()}
        kept = [place for place, number in enumerate(choice.shapes) if number != self.present_shape]
        if not kept:
            return _Sifted([], left_out)
        parts = self._parts(choice, kept)
        wavelength_nm = self.state.selected_field.wavelength_nm
        now_mm = abs(focal_length_mm(self.lens, wavelength_nm))
        candidates = []
        for place, part in zip(kept, parts, strict=True):
            number = int(choice.shapes[place])
            shape = self.table.shapes[number]
            closeness = abs(math.log(max(abs(part.focal_length), 1e-3) / now_mm))
            for flipped in (False,) if shape.is_symmetric else (False, True):
                candidates.append(
                    _Candidate(
                        part,
                        flipped,
                        number,
                        transmission=float(choice.transmission[place].min()),
                        coating_unknown=bool(choice.coating_unknown[place]),
                        absorption_unknown=bool(choice.absorption_unknown[place]),
                        closeness=closeness,
                    )
                )
        candidates = self._sift_to_first_order(candidates, left_out)
        shapes = {each.shape for each in candidates if each.coating_unknown}
        return _Sifted(sorted(candidates, key=lambda each: each.promise), left_out, len(shapes))

    def _parts(self, choice: LensChoice, kept: list[int]) -> list[CatalogEntry]:
        """The part of each shape kept: the preferred supplier's where it has one that suits."""
        preferred = self.request.preferred_supplier
        parts = [choice.parts[place] for place in kept]
        if preferred is None:
            return parts
        wavelengths = self._wavelengths()
        for number, place in enumerate(kept):
            shape = self.table.shapes[int(choice.shapes[place])]
            own = [
                part
                for part in shape.parts
                if part.vendor == preferred and part.suits_wavelengths(wavelengths)
            ]
            if own and parts[number].vendor != preferred:
                parts[number] = own[0]
        return parts

    def _sift_to_first_order(
        self, candidates: list[_Candidate], left_out: dict[str, int]
    ) -> list[_Candidate]:
        """The candidates that first-order optics lets pass, with their starting points."""
        try:
            bench = BenchFirstOrder(self.state, self.asked, self.index)
        except FirstOrderUnavailable:
            return candidates  # each finds its own starting points
        shapes = [self.table.shapes[each.shape] for each in candidates]
        arrays = surface_arrays(
            shapes, [bench.wavelength_nm], [each.flipped for each in candidates]
        )
        in_front = self._medium_in_front()
        matrices = matrices_of_shapes(
            arrays,
            0,
            index_of(in_front, bench.wavelength_nm),
            index_of(self.lens.medium_after, bench.wavelength_nm),
        )
        self._stop_if_asked()
        semi_diameters_mm = np.array([0.5 * shape.clear_diameter_mm for shape in shapes])
        fits = bench.solve(matrices, arrays.position_mm[:, -1], semi_diameters_mm)
        kept = []
        reason_of: dict[int, str] = {}
        for candidate, fit in zip(candidates, fits, strict=True):
            candidate.fit = fit
            reason = ""
            if not fit.starts:
                reason = NO_FOCUS
            elif fit.magnification_miss > MAGNIFICATION_MARGIN:
                reason = WRONG_MAGNIFICATION
            elif fit.share_of_lens > LARGEST_SHARE and not self.is_cut:
                reason = TOO_SMALL
            if reason:
                reason_of[candidate.shape] = reason
            else:
                kept.append(candidate)
        for number in {each.shape for each in kept}:  # it passed the other way round
            reason_of.pop(number, None)
        for reason in reason_of.values():
            left_out[reason] = left_out.get(reason, 0) + 1
        return kept

    def _stop_if_asked(self) -> None:
        if self.stop is not None and self.stop():
            raise SearchStopped

    def _medium_in_front(self) -> str:
        if self.index == 0:
            return self.state.source_medium
        return self.state.elements[self.index - 1].medium_after

    # ------------------------------------------------------------------ one lens

    def searcher(self, candidate: _Candidate) -> GapSearch | None:
        """The search for one lens's gaps; None if it does not fit on the bench."""
        bench = copy.deepcopy(self.state)
        lens = None if candidate.part is None else make_lens(candidate.part)
        try:
            put_lens(bench, self.asked, self.index, lens, candidate.flipped)
        except ValueError:
            candidate.fits = False
            return None
        trials = _HeldTrials(bench, self.asked, self.before.glass_foci)
        trials.hold_to(self.least_light, self._rim_limits(trials))
        shortest, longest = gap_ranges_mm(bench, self.asked)
        return GapSearch(trials, shortest, longest, self.stop)

    def _rim_limits(self, trials: GapTrials) -> np.ndarray:
        """How far each field may reach over each rim with another lens on the bench: over those
        of the other elements as far as now, and over the lens's as far as over any of the
        present lens's."""
        own = [number for number, index in enumerate(self.rim_elements) if index == self.index]
        others = iter(
            [self.rims_mm[n] for n, index in enumerate(self.rim_elements) if index != self.index]
        )
        over_own = np.full(self.rims_mm.shape[1], -MARGIN_MM)
        if own:
            over_own = np.maximum(over_own, self.rims_mm[own].max(axis=0))
        rows = [
            over_own if index == self.index else next(others) for index in self._rims_of(trials)
        ]
        return np.array(rows).reshape(len(rows), self.rims_mm.shape[1])

    def search_briefly(self, candidate: _Candidate, descents: int) -> None:
        """Search downhill from the best of a lens's starting points that are left."""
        search = self.searcher(candidate)
        if search is None:
            return
        try:
            if candidate.starts is None:
                candidate.starts = self._starts(candidate, search)
            for start_mm in candidate.starts[:descents]:
                end = search.run(start_mm, Aims())
                if end is not None:
                    search.ends.append(end)
            del candidate.starts[:descents]
            self._take(candidate, search)
            candidate.searched = True
        finally:
            self.trials += search.trials.count

    def _starts(self, candidate: _Candidate, search: GapSearch) -> list[np.ndarray]:
        """Where to search from, the best first: the gaps as the lens comes, and those that first-order
        optics gives."""
        now_mm = self._gaps_now(search.trials.state)
        if candidate.fit is not None:
            solved = list(candidate.fit.starts)
        elif now_mm.size > 1:
            generator = np.random.default_rng(SAMPLE_SEED)
            solved = first_order_gaps(
                search.trials, search.shortest_mm, search.longest_mm, MOST_STARTS, generator
            )
        else:
            solved = list(np.linspace(search.shortest_mm, search.longest_mm, 41))
        tried = []
        for gaps_mm in (now_mm, *solved):
            trial = search.evaluate(np.clip(gaps_mm, search.shortest_mm, search.longest_mm))
            if trial is not None and math.isfinite(trial.quality):
                tried.append(trial)
        starts: list[np.ndarray] = []
        for gaps_mm in best_first(tried, Aims()):
            if all(unlike(gaps_mm, other) for other in starts):
                starts.append(gaps_mm)
        return starts

    def search_fully(self, candidate: _Candidate) -> None:
        """The full search for one lens's gaps."""
        search = self.searcher(candidate)
        if search is None:
            return
        try:
            now_mm = np.clip(
                self._gaps_now(search.trials.state), search.shortest_mm, search.longest_mm
            )
            search_everywhere(search, now_mm, lambda _fraction, _text: None)
            self._take(candidate, search)
            candidate.searched = candidate.searched_fully = True
        finally:
            self.trials += search.trials.count

    def _take(self, candidate: _Candidate, search: GapSearch) -> None:
        """Check the ends of a search in full, and keep the best design if it is better."""
        now_mm = self._gaps_now(search.trials.state)
        checked = checked_in_full(
            search.trials.state, self.asked, now_mm, self.before, search, stopped=False
        )[1:]
        if candidate.gaps_mm is not None and candidate.check is not None:
            checked.insert(0, (candidate.gaps_mm, candidate.check))
        if checked:
            chosen = checked[best_of([check.order for _gaps, check in checked])]
            candidate.gaps_mm, candidate.check = chosen

    # ------------------------------------------------------------------ the list

    def result(self, own: list[_Candidate], sifted: _Sifted, stopped: bool) -> LensSwapResult:
        """List the present lens and the best others, measured as they will be once applied."""
        chosen = self.best([*own[1:], *sifted.candidates], self.request.alternatives)
        listed = self.best([own[0], *chosen], len(chosen) + 1)
        checks = {}
        for candidate in list(listed):
            check = self._as_applied(candidate)
            if check is None:
                listed.remove(candidate)
            else:
                candidate.check = check
                checks[id(candidate)] = check
        listed = self.best(listed, len(listed))
        alternatives = self._with_places(listed)
        searched = [each for each in sifted.candidates if each.searched]
        left_out = dict(sifted.left_out)
        for reason, why in (
            (DOES_NOT_FIT, lambda each: not each.fits),
            (LOSES_LIGHT, lambda each: each.searched and each.check is None),
        ):
            failed = {each.shape for each in sifted.candidates if why(each)}
            failed -= {each.shape for each in sifted.candidates if not why(each)}
            if failed:
                left_out[reason] = len(failed)
        tried = {each.shape for each in searched if each.check is not None}
        return LensSwapResult(
            request=self.request,
            design=self.design,
            before=self.before,
            alternatives=tuple(alternatives),
            shapes_in_catalogue=len(self.table.shapes),
            shapes_searched=len(tried),
            candidates=len(sifted.candidates),
            candidates_searched=len(searched),
            left_out=left_out,
            coatings_unknown=sifted.coatings_unknown,
            stopped=stopped,
            trials=self.trials,
            scanner_not_imaged=self.asked.goal != FOCUS and has_scanners(self.state),
        )

    def _as_applied(self, candidate: _Candidate) -> DesignCheck | None:
        """The full check of a design made from the bench as ``apply_lens_swap`` makes it; None if it
        cannot be made, or breaks a limit after all."""
        assert candidate.gaps_mm is not None
        applied = copy.deepcopy(self.state)
        lens = None if candidate.part is None else make_lens(candidate.part)
        if candidate.is_present and candidate.flipped == self.lens.flipped:
            if np.array_equal(candidate.gaps_mm, self.now_mm):
                return self.before  # nothing changes
        try:
            put_lens(applied, self.asked, self.index, lens, candidate.flipped, candidate.gaps_mm)
        except ValueError:
            return None
        check = check_design(applied, self.asked)
        return check if check.keeps_limits_of(self.before) else None

    def _with_places(self, listed: list[_Candidate]) -> list[LensAlternative]:
        """The list, best first; designs as good as the first of a place share it."""
        groups: list[list[_Candidate]] = []
        for candidate in listed:
            if groups and self._as_good(groups[-1][0], candidate):
                groups[-1].append(candidate)
            else:
                groups.append([candidate])
        alternatives: list[LensAlternative] = []
        for group in groups:
            place = len(alternatives) + 1
            alternatives += [self._alternative(place, each) for each in group]
        return alternatives

    def _as_good(self, best: _Candidate, other: _Candidate) -> bool:
        first, second = self._order(best), self._order(other)
        share = 1.0 + SAME_PLACE_PERCENT / 100.0
        return first[:2] == second[:2] and second[2] <= first[2] * share

    def _alternative(self, place: int, candidate: _Candidate) -> LensAlternative:
        assert candidate.gaps_mm is not None and candidate.check is not None
        part = self._present_part() if candidate.part is None else candidate.part
        is_present = candidate.is_present
        lens = self.lens
        same_shape: tuple[str, ...] = ()
        if candidate.shape >= 0 and part is not None:
            wavelengths = self._wavelengths()
            same_shape = tuple(
                f"{each.part_number} ({each.coating})"
                for each in self.table.shapes[candidate.shape].parts
                if each is not part and each.suits_wavelengths(wavelengths)
            )
        elements = self.state.elements
        return LensAlternative(
            place=place,
            is_present_lens=is_present,
            turned_round=candidate.flipped != lens.flipped if is_present else candidate.flipped,
            flipped=candidate.flipped,
            part_number=lens.name if part is None else part.part_number,
            supplier="" if part is None else part.vendor,
            kind="" if part is None else part.category,
            coating="" if part is None else part.coating,
            focal_length_mm=float(
                focal_length_mm(lens, self.state.selected_field.wavelength_nm)
                if part is None
                else part.focal_length
            ),
            diameter_mm=float(
                2.0 * lens.outside_semi_diameter_mm if part is None else part.outer_diameter_mm
            ),
            transmission=candidate.transmission,
            coating_unknown=candidate.coating_unknown,
            absorption_unknown=candidate.absorption_unknown,
            discontinued=False if part is None else part.discontinued,
            same_shape=same_shape,
            changes=tuple(
                GapChange(
                    gap,
                    "" if gap == gaps.SOURCE_GAP_INDEX else elements[gap].element_id,
                    float(before_mm),
                    float(after_mm),
                )
                for gap, before_mm, after_mm in zip(
                    self.asked.gap_indices, self.now_mm, candidate.gaps_mm, strict=True
                )
            ),
            check=candidate.check,
            searched_fully=candidate.searched_fully,
        )
