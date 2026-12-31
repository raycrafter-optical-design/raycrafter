"""Which of the catalogue's lenses are worth a search in the place of one (#593): step 3 of
``lens_swap``, whose search inherits ``LensSifting``.

The lenses that suit what was asked for are sifted in turn: by the glass of each, where a greatest pulse
stretching is asked for; by first-order optics (``lens_swap_first_order``), with a space to keep
free; and by a quick trace of real rays (``lens_swap_sieve``), of which the leaders go on. A
lens is left out for a limit only where it is sure to break it; the search and the full check see to
the rest. It has no Qt code.
"""

from __future__ import annotations

import copy
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from raycrafter.core.design_check import DesignCheck
from raycrafter.core.design_request import DesignRequest
from raycrafter.core.gap_search import SearchStopped
from raycrafter.core.lens_shape_arrays import surface_arrays
from raycrafter.core.lens_shapes import USUAL_KINDS, LensChoice, LensShape, LensShapeTable
from raycrafter.core.lens_swap_bench import put_lens
from raycrafter.core.lens_swap_builds import SwapBuilds
from raycrafter.core.lens_swap_first_order import (
    BenchFirstOrder,
    FirstOrderFit,
    FirstOrderUnavailable,
    index_of,
    matrices_of_shapes,
)
from raycrafter.core.lens_swap_limits import (
    SpaceKept,
    adds_up_on_axis,
    lens_reach_mm,
    measured,
    rest_gdd,
)
from raycrafter.core.lens_swap_request import LensSwapRequest
from raycrafter.core.lens_swap_sieve import QuickTrace, QuickTraceUnavailable
from raycrafter.core.placement import make_lens
from raycrafter.core.replacement import focal_length_mm
from raycrafter.core.search_limits import (
    ROUNDING_MM,
    TOO_MUCH_GDD,
    UNKNOWN_GDD,
    Reached,
    SpaceAndPulse,
    TaskLimits,
    gdd_of_shape,
    what_would_help,
)
from raycrafter.core.state import OpticalState, PlacedLens
from raycrafter.lenscatalog.catalog import CatalogEntry, LensCatalog

MAGNIFICATION_MARGIN = 0.05  # good designs were up to 3.3 % off to first order (measured, #593)
LARGEST_SHARE = 1.1  # of its radius that a lens's light may need to first order
LEADERS = 60  # lenses that go on from the quick trace, each way round counted, or
LEADERS_FOR_EACH_LISTED = 5  # so many for each that is to be listed, if that is more
FIRST_OF_EACH_KIND = 4  # lenses tried before the others, where there is no quick trace

# Why a lens was left out, beside the reasons of ``lens_shapes``
WRONG_MAGNIFICATION = "cannot give the magnification, to first order"
NO_FOCUS = "cannot do the task with any gaps, to first order"
TOO_SMALL = "too small for the light, to first order"
BEHIND_THE_LEADERS = "behind the best by a quick trace of each"
WITH_THE_SPACE = ", with the space kept free"  # added to the reasons to first order
TOO_LITTLE_SPACE = "leaves less space free than asked for"


@dataclass
class Candidate:
    """A lens, one way round, and the best design found with it so far."""

    part: CatalogEntry | None  # None for the present lens
    flipped: bool
    shape: int = -1  # its number in the table; -1 if it is not in it
    transmission: float = math.nan
    coating_unknown: bool = False
    absorption_unknown: bool = False
    fit: FirstOrderFit | None = None
    closeness: float = 0.0  # how unlike the present lens's its focal length is
    quick: float = math.inf  # its light by the quick trace
    reach_mm: tuple[float, float] | None = None  # into the gaps in front of it and behind it
    starts: list[np.ndarray] | None = None  # those left to search from
    gaps_mm: np.ndarray | None = None  # the best found,
    check: DesignCheck | None = None  # and its full check
    searched: bool = False
    searched_fully: bool = False
    fits: bool = True
    has_room: bool = True  # for the space that is to stay free, with some gaps
    space_and_pulse: SpaceAndPulse | None = None  # of the whole design
    over_limits: bool = False  # for the present lens only: no other is kept then
    builds: SwapBuilds | None = None  # where the list is in their order
    not_built: str = ""  # why its builds could not be simulated, where the others' were

    @property
    def is_present(self) -> bool:
        return self.part is None

    @property
    def promise(self) -> float:
        """The candidates are searched in the order of this, the smallest first."""
        return (self.fit.promise if self.fit is not None else 0.0) + 5.0 * self.closeness


@dataclass
class Sifted:
    """The lenses to try, and what became of the others."""

    candidates: list[Candidate]
    left_out: dict[str, int]
    coatings_unknown: int = 0


class LensSifting:
    """Choosing the lenses to search, for ``lens_swap``'s search to inherit."""

    if TYPE_CHECKING:  # provided by the search
        state: OpticalState
        request: LensSwapRequest
        index: int
        asked: DesignRequest
        table: LensShapeTable
        lens: PlacedLens
        present_shape: int
        before: DesignCheck
        is_cut: bool
        space: SpaceKept | None
        all_candidates: list[Candidate]
        stop: Callable[[], bool] | None

    def describe_present(self, candidate: Candidate) -> None:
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
        choice = alone.choose(self._wavelengths(), kinds=(part.category,), allow_discontinued=True)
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

    def choose(self, table: LensShapeTable) -> LensChoice:
        """The shapes of a table that suit what was asked for."""
        request = self.request
        kinds: tuple[str, ...] = USUAL_KINDS
        if request.same_kind:
            part = self._present_part()
            assert part is not None  # as was checked at the start
            kinds = (part.category,)
        now_mm = focal_length_mm(self.lens, self.state.selected_field.wavelength_nm)
        ranges = None
        if request.focal_lengths_mm is not None:
            low, high = request.focal_lengths_mm
            ranges = [(low, high) if now_mm > 0.0 else (-high, -low)]
        return table.choose(
            self._wavelengths(),
            kinds=kinds,
            vendors=request.suppliers,
            focal_length_ranges_mm=ranges,
            diameter_range_mm=None
            if request.largest_diameter_mm is None
            else (0.0, request.largest_diameter_mm),
            allow_unknown_coating=not request.known_coatings_only,
            allow_discontinued=request.allow_discontinued,
        )

    def sift(self) -> Sifted:
        """Step 3: the lenses to try, each way round, the most promising first."""
        choice = self.choose(self.table)
        left_out = {reason: len(numbers) for reason, numbers in choice.left_out.items()}
        kept = [place for place, number in enumerate(choice.shapes) if number != self.present_shape]
        if not kept:
            return Sifted([], left_out)
        wavelength_nm = self.state.selected_field.wavelength_nm
        now_mm = abs(focal_length_mm(self.lens, wavelength_nm))
        candidates = []
        for place in kept:
            number = int(choice.shapes[place])
            shape = self.table.shapes[number]
            chosen = self._part_of(shape, choice, place)
            part = chosen.parts[0]
            closeness = abs(math.log(max(abs(part.focal_length), 1e-3) / now_mm))
            for flipped in (False,) if shape.is_symmetric else (False, True):
                candidates.append(
                    Candidate(
                        part,
                        flipped,
                        number,
                        transmission=float(chosen.transmission[0].min()),
                        coating_unknown=bool(chosen.coating_unknown[0]),
                        absorption_unknown=bool(chosen.absorption_unknown[0]),
                        closeness=closeness,
                    )
                )
        self.all_candidates = candidates
        candidates = self._sift_by_pulse(candidates, left_out)
        candidates, is_judged = self._sift_to_first_order(candidates, left_out)
        shapes = {each.shape for each in candidates if each.coating_unknown}
        if is_judged:
            return Sifted(sorted(candidates, key=self._quick_order), left_out, len(shapes))
        # Without a quick trace that ranks them, a few of every kind come first, so that a search
        # that is stopped soon has something good, and then the present lens's own kind.
        present = self._present_part()
        kind = None if present is None else present.category
        seen: Counter[str] = Counter()
        turns = {}
        for candidate in sorted(candidates, key=lambda each: each.promise):
            assert candidate.part is not None
            category = candidate.part.category
            seen[category] += 1
            is_first = seen[category] <= FIRST_OF_EACH_KIND
            turns[id(candidate)] = (not is_first, category != kind, candidate.promise)
        candidates.sort(key=lambda each: turns[id(each)])
        return Sifted(candidates, left_out, len(shapes))

    def _quick_order(self, candidate: Candidate) -> float:
        """Its light by the quick trace, a supplier that is not the preferred one set back."""
        return candidate.quick * self._set_back(candidate)

    def _set_back(self, candidate: Candidate) -> float:
        """How many times worse a lens counts, as it is not the preferred supplier's."""
        preferred = self.request.preferred_supplier
        if preferred is None or candidate.part is None or candidate.part.vendor == preferred:
            return 1.0
        return 1.0 + self.request.preference_margin_percent / 100.0

    def _part_of(self, shape: LensShape, choice: LensChoice, place: int) -> LensChoice:
        """The part to take of a shape, as a choice of one: the preferred supplier's where it has one
        that suits."""
        preferred = self.request.preferred_supplier
        own = [each for each in shape.parts if each.vendor == preferred]
        if own and choice.parts[place].vendor != preferred:
            chosen = self.choose(LensShapeTable(LensCatalog(own)))
            if chosen.parts:
                return chosen
        return LensChoice(
            shapes=choice.shapes[place : place + 1],
            parts=choice.parts[place : place + 1],
            transmission=choice.transmission[place : place + 1],
            coating_unknown=choice.coating_unknown[place : place + 1],
            absorption_unknown=choice.absorption_unknown[place : place + 1],
            left_out={},
        )

    def _sift_to_first_order(
        self, candidates: list[Candidate], left_out: dict[str, int]
    ) -> tuple[list[Candidate], bool]:
        """The candidates that first-order optics lets pass, with their starting points, and of these
        the leaders by the quick trace; and whether there was one."""
        if not candidates:
            return [], False
        try:
            bench = BenchFirstOrder(self.state, self.asked, self.index)
        except FirstOrderUnavailable:
            return candidates, False  # each finds its own starting points
        self._stop_if_asked()
        fits, free_mm = self._first_order_fits(bench, candidates, self.space)
        kept = []
        reason_of: dict[int, str] = {}
        with_the_space = "" if self.space is None else WITH_THE_SPACE
        for candidate, fit, most_mm in zip(candidates, fits, free_mm, strict=True):
            candidate.fit = fit
            reason = ""
            if not fit.starts:
                reason = NO_FOCUS + with_the_space
            elif fit.magnification_miss > MAGNIFICATION_MARGIN:
                reason = WRONG_MAGNIFICATION + with_the_space
            elif fit.share_of_lens > LARGEST_SHARE and not self.is_cut:
                reason = TOO_SMALL
            elif most_mm < self._least_space_mm(bench):
                reason = TOO_LITTLE_SPACE
            if reason:
                reason_of[candidate.shape] = reason
            else:
                kept.append(candidate)
        is_judged = self._judge_quickly(bench, kept)
        if is_judged:
            count = max(LEADERS, LEADERS_FOR_EACH_LISTED * self.request.designs)
            kept.sort(key=self._quick_order)
            if self.request.gdd_limit_fs2 is not None and not adds_up_on_axis(self.state):
                kept = self._within_pulse_limit(kept, count, reason_of)
            reason_of.update({each.shape: BEHIND_THE_LEADERS for each in kept[count:]})
            del kept[count:]
        for number in {each.shape for each in kept}:  # it passed the other way round
            reason_of.pop(number, None)
        for reason in reason_of.values():
            left_out[reason] = left_out.get(reason, 0) + 1
        return kept, is_judged

    def _first_order_fits(
        self, bench: BenchFirstOrder, candidates: list[Candidate], space: SpaceKept | None
    ) -> tuple[list[FirstOrderFit], np.ndarray]:
        """What first-order optics says of each candidate, and the longest free length of its solutions
        where a space is asked for (inf where none is). With ``space`` its gap is kept long."""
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
        semi_diameters_mm = np.array([0.5 * shape.clear_diameter_mm for shape in shapes])
        thicknesses_mm = arrays.position_mm[:, -1]
        shortest_mm = None
        if space is not None and len(space.gaps) == 1 and space.gaps[0] + 1 in bench.column:
            reaches_mm = self._reaches_mm(candidates)
            shortest_mm = np.zeros((len(candidates), len(bench.free)))
            shortest_mm[:, bench.column[space.gaps[0] + 1]] = space.nearly_mm + space.reaches_mm(
                space.gaps[0], *reaches_mm.T
            )
        fits = bench.solve(matrices, thicknesses_mm, semi_diameters_mm, shortest_mm)
        free_mm = np.full(len(candidates), math.inf)
        if self.space is not None:
            reaches_mm = self._reaches_mm(candidates)
            for number, fit in enumerate(fits):
                near = fit.solutions[fit.misses <= MAGNIFICATION_MARGIN]
                lengths_mm = bench.lengths(near, np.full(len(near), thicknesses_mm[number]))
                free = self.space.longest_mm(lengths_mm, *reaches_mm[number])
                free_mm[number] = free.max(initial=-math.inf)
        return fits, free_mm

    def _least_space_mm(self, bench: BenchFirstOrder) -> float:
        """The free length that a lens must have to first order, or it is sure not to leave the space
        free; -inf where nothing is sure, or no space is asked for."""
        if self.space is None:
            return -math.inf
        changes = {place - 1 for place in bench.column} | (
            {bench.last} if bench.image_stays else set()
        )
        if not changes & set(self.space.gaps):
            return self.space.free_mm - ROUNDING_MM  # its length depends on the lens's rims alone
        # If what is asked leaves no gap to choose, first-order optics finds all a lens can have.
        asked = 1 if self.asked.magnification is None else 2
        return self.space.nearly_mm if len(bench.free) <= asked else -math.inf

    def _reaches_mm(self, candidates: list[Candidate]) -> np.ndarray:
        """(candidates, 2): how far each lens reaches in front of it and behind it."""
        for candidate in candidates:
            if candidate.reach_mm is None:
                assert candidate.part is not None
                lens = make_lens(candidate.part)
                lens.flipped = candidate.flipped
                candidate.reach_mm = lens_reach_mm(lens)
        return np.array([each.reach_mm for each in candidates], dtype=float).reshape(-1, 2)

    def _sift_by_pulse(
        self, candidates: list[Candidate], left_out: dict[str, int]
    ) -> list[Candidate]:
        """Without the lenses whose glass takes the design over the limit on pulse stretching, or
        has a dispersion that is not known. Only where the glass along the axis is all that counts."""
        largest = self.request.gdd_limit_fs2
        if largest is None or not adds_up_on_axis(self.state):
            return candidates
        gdd = self._gdd_with_each(candidates)
        kept = []
        for candidate, each in zip(candidates, gdd, strict=True):
            if abs(each) <= largest * (1.0 + 1e-6):
                kept.append(candidate)
        for reason, is_so in ((UNKNOWN_GDD, np.isnan(gdd)), (TOO_MUCH_GDD, np.abs(gdd) > largest)):
            shapes = {each.shape for each, so in zip(candidates, is_so, strict=True) if so}
            shapes -= {each.shape for each in kept}
            if shapes:
                left_out[reason] = len(shapes)
        return kept

    def _gdd_with_each(self, candidates: list[Candidate]) -> np.ndarray:
        """The dispersion (fs^2) of the design with each lens, by its glass along the axis."""
        rest = rest_gdd(self.state, self.request).gdd_fs2
        wavelength_nm = self.request.pulse_wavelength_nm
        assert rest is not None and wavelength_nm is not None
        of_shape = {
            number: gdd_of_shape(self.table.shapes[number], wavelength_nm)
            for number in {each.shape for each in candidates}
        }
        return np.array([rest + of_shape[each.shape] for each in candidates], dtype=float)

    def _within_pulse_limit(
        self, in_order: list[Candidate], count: int, reason_of: dict[int, str]
    ) -> list[Candidate]:
        """The lenses without those that, among the first so many, are over the limit on pulse
        stretching with the first of their gaps: for a design whose ray does not run along the
        axis, or whose gaps hold a medium (``adds_up_on_axis``)."""
        kept: list[Candidate] = []
        for number, candidate in enumerate(in_order):
            self._stop_if_asked()
            if len(kept) >= count:
                return kept + in_order[number:]  # the caller leaves these out
            assert candidate.part is not None
            bench = copy.deepcopy(self.state)
            first = None if candidate.starts is None else candidate.starts[0]
            try:
                put_lens(
                    bench,
                    self.asked,
                    self.index,
                    make_lens(candidate.part),
                    candidate.flipped,
                    first,
                )
            except ValueError:
                kept.append(candidate)  # with other gaps it may fit
                continue
            gdd = measured(bench, self.request).gdd_fs2
            assert self.request.gdd_limit_fs2 is not None
            if gdd is not None and abs(gdd) > self.request.gdd_limit_fs2:
                reason_of[candidate.shape] = TOO_MUCH_GDD
            else:
                kept.append(candidate)
        return kept

    def _judge_quickly(self, bench: BenchFirstOrder, candidates: list[Candidate]) -> bool:
        """Give each candidate its light by the quick trace, and the gaps to search from; False if
        this bench cannot be traced so."""
        try:
            quick = QuickTrace(bench, self.before.glass_foci, self.space)
        except QuickTraceUnavailable:
            return False
        arrays = surface_arrays(
            [self.table.shapes[each.shape] for each in candidates],
            quick.wavelengths_nm,
            [each.flipped for each in candidates],
        )
        fits = [each.fit for each in candidates if each.fit is not None]
        reaches_mm = None if self.space is None else self._reaches_mm(candidates)
        judged = quick.judge(arrays, fits, self._stop_if_asked, reaches_mm)
        for candidate, found in zip(candidates, judged, strict=True):
            candidate.quick = found.quality
            candidate.starts = list(found.starts) or None
        return True

    def _stop_if_asked(self) -> None:
        if self.stop is not None and self.stop():
            raise SearchStopped

    def _medium_in_front(self) -> str:
        if self.index == 0:
            return self.state.source_medium
        return self.state.elements[self.index - 1].medium_after

    def limits_in_the_way(self) -> list[str]:
        """With no design in the limits: which of them no lens keeps, to first order, and what would
        help (``search_limits.what_would_help``); empty where that cannot be told."""
        candidates, largest = self.all_candidates, self.request.gdd_limit_fs2
        if not candidates or (largest is not None and not adds_up_on_axis(self.state)):
            return []
        try:
            bench = BenchFirstOrder(self.state, self.asked, self.index)
        except FirstOrderUnavailable:
            return []
        fits, free_mm = self._first_order_fits(bench, candidates, None)
        does_it = np.array(
            [
                bool(fit.starts)
                and fit.magnification_miss <= MAGNIFICATION_MARGIN
                and (fit.share_of_lens <= LARGEST_SHARE or self.is_cut)
                for fit in fits
            ],
            dtype=bool,
        )
        gdd = np.zeros(len(candidates))
        if largest is not None:
            gdd = np.nan_to_num(np.abs(self._gdd_with_each(candidates)), nan=math.inf)
        limits = TaskLimits(
            gdd_fs2=None if largest is None else gdd,
            largest_gdd_fs2=math.inf if largest is None else largest,
            free_mm=0.0 if self.space is None else self.space.free_mm,
        )
        reached = Reached()
        reached.add(free_mm[does_it], gdd[does_it], limits)
        return what_would_help(reached, limits, self.request) if reached.allowed else []
