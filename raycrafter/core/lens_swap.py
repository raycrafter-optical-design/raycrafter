"""Swapping one lens of a design for a better one from the catalogue (#593).

``find_better_lenses`` tries the catalogue's lenses in the place of one lens, either way round, with
the gaps set again for each, and lists the best; ``lens_swap_bench.apply_lens_swap`` puts one of them
on the bench. The bench is not changed before that. It takes from half a minute to many minutes, so it
runs only on request, in a worker process or a script, and can be stopped at any time with the best so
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
   A quick trace of real rays (``lens_swap_sieve``) then judges every lens that is left, at each set
   of gaps that first-order optics found for it, in a few seconds, and only the best ``LEADERS`` go
   on. In four known designs the best ten lenses of a search of every lens were among the first 26
   of these (measured, #593). On a bench that it cannot trace, every lens goes on, a few of every
   kind first (``FIRST_OF_EACH_KIND``).
4. Each of these gets one search downhill from its best starting point, the most promising lens
   first, so that the best so far is soon a good one. With several gaps, the best ``SECOND_LOOK``
   get ``MORE_DESCENTS`` more, and at once a lens whose first search does not reach the targets.
   With several gaps the magnification is held at the one asked for (``HELD_PERCENT``); only a
   lens that cannot have it with any gaps that were tried may use the tolerance on it.
5. The best get the full search. With several gaps it ends once it has gained next to nothing for
   ``NO_GAIN_IN_A_ROW`` lenses: it takes the longest of all, and those behind had their second look
   (on 24 lenses it gained up to 1 %, and never changed the best; measured, #593). Each design is
   checked in full before it is ranked.
6. The designs listed are made once more from the bench as it was, by the very function that applies
   them (``put_lens``), and what is listed is measured on that.

A space to keep free and a greatest pulse stretching (``lens_swap_limits``) hold from step 3 on:
lenses that cannot keep them are sifted out, the space is a limit of every search, and a design that
breaks either is not kept. The present lens alone is listed all the same, last, and marked.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core import gaps
from raycrafter.core.design_check import (
    MAGNIFICATION,
    DesignCheck,
    best_of,
    check_design,
    magnification_target,
)
from raycrafter.core.design_fingerprint import design_fingerprint
from raycrafter.core.design_request import DesignRequest
from raycrafter.core.emitter_points import held_cone_note
from raycrafter.core.first_order_gaps import first_order_gaps
from raycrafter.core.gap_descent import Place
from raycrafter.core.gap_optimisation import FOCUS, current_gap_mm, least_light_allowed
from raycrafter.core.gap_search import (
    SAMPLE_SEED,
    GapChange,
    GapSearch,
    Progress,
    SearchStopped,
    checked_in_full,
    gap_ranges_mm,
    search_everywhere,
    set_design_gaps,
    unlike,
)
from raycrafter.core.gap_trials import MARGIN_MM, Aims, GapTrials, Trial
from raycrafter.core.lens_shapes import LensShapeTable, lens_shape_table
from raycrafter.core.lens_swap_bench import DOES_NOT_FIT, put_lens
from raycrafter.core.lens_swap_builds import PREFERRED_STREHL, SAME_STREHL, builds_of_designs
from raycrafter.core.lens_swap_first_order import MOST_STARTS
from raycrafter.core.lens_swap_limits import (
    SpaceKept,
    can_change,
    gdd_not_counted,
    lens_reach_mm,
    measured,
    stretches_mm,
)
from raycrafter.core.lens_swap_request import (
    PREFERENCE_MARGIN_PERCENT,
    LensSwapRequest,
    complete_request,
)
from raycrafter.core.lens_swap_result import (
    NOT_BUILT,
    SAME_RANK_PERCENT,
    BestSoFar,
    LensAlternative,
    LensSwapResult,
    magnification_notes,
    name_of,
    quality_text,
)
from raycrafter.core.lens_swap_sieve import BREAKS_A_LIMIT, OFF_MAGNIFICATION
from raycrafter.core.lens_swap_sifting import TOO_LITTLE_SPACE, Candidate, LensSifting, Sifted
from raycrafter.core.placement import make_lens
from raycrafter.core.replacement import focal_length_mm
from raycrafter.core.scanners import has_scanners
from raycrafter.core.search_limits import ROUNDING_MM, compared_notes, limits_not_kept
from raycrafter.core.state import OpticalState, PlacedLens
from raycrafter.core.work_sharing import between_cores

SECOND_LOOK = 24  # lenses searched from more starting points, where several gaps are free
MORE_DESCENTS = 2
SOON_BACK_MM = 0.3  # how far over a limit a good starting point may be
NO_GAIN_IN_A_ROW = 3  # full searches that better a lens by less than
NEXT_TO_NOTHING = 0.01  # this share, after which the rest are left as they are
SPARE = 2  # lenses given the full search beyond those listed
HELD_PERCENT = 0.02  # how near the magnification is held to the one asked for

# The full check's magnification was up to 0.0003 % off that of a search's quick trials (measured,
# #593). Without this in hand, the best designs, at the edge of the tolerance, were refused.
IN_HAND_PERCENT = 0.001

# Why a lens was left out, beside the reasons of ``lens_shapes``
LOSES_LIGHT = "loses light, or focuses it inside glass, with the gaps that were tried"
OVER_THE_LIMITS = "loses light or breaks a limit, with the gaps that were tried"


# -------------------------------------------------------------------------- the search


@dataclass(frozen=True, eq=False)
class _HeldTrial(Trial):
    """A trial whose magnification has a limit on either side. ``Trial`` gives a search only how far
    it is off, which hides from a step that it goes too far to the other side: with a narrow
    tolerance, searches took up to twice the trials (measured, #593).

    ``free`` is the share of the tolerance that the search may use.
    """

    free: float

    def place(self, aims: Aims) -> Place | None:
        place = super().place(aims)
        if place is None or aims.light_only or aims.missed_by > 0.0:
            return place
        miss, (*others, targets) = self.magnification_miss, place.limits
        sides = np.array([miss - self.free, -miss - self.free])
        values = np.concatenate([sides, targets.values[1:]])
        return replace(place, limits=(*others, replace(targets, values=values)))


class _HeldTrials(GapTrials):
    """Trials of one lens on the bench, held to the light that gets through with the present one and,
    if asked, to a free space."""

    space: SpaceKept | None = None
    reach_mm = (0.0, 0.0)  # of the lens, in front and behind

    def hold_to(self, light: np.ndarray, rims_mm: np.ndarray) -> None:
        """The least light each field may have, and how far each may reach over each rim."""
        self.least_light, self.rim_limits_mm = light, rims_mm

    def require_light(self, start: Trial) -> None:
        """Not that of the lens's own start."""

    def short_of_space_mm(self, trial: OpticalState) -> np.ndarray:
        if self.space is None:
            return super().short_of_space_mm(trial)
        free_mm = self.space.longest_mm(stretches_mm(trial), *self.reach_mm)
        return np.array([self.space.free_mm - float(free_mm)])

    def evaluate(self, gaps_mm: np.ndarray) -> Trial | None:
        trial = super().evaluate(gaps_mm)
        in_hand = IN_HAND_PERCENT / self.request.magnification_tolerance_percent
        free = 1.0 - min(in_hand, 0.5)
        return None if trial is None else _HeldTrial(**vars(trial), free=free)


@between_cores()
def find_better_lenses(
    state: OpticalState,
    request: LensSwapRequest,
    progress: Progress | None = None,
    stop: Callable[[], bool] | None = None,
    table: LensShapeTable | None = None,
    on_best: Callable[[BestSoFar], None] | None = None,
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
    on_best : callable, optional
        Called with the best design so far each time there is a better one, before ``progress``.

    Raises
    ------
    ValueError
        If the lens cannot be swapped, or what is asked makes no sense, with the reason.
    """
    request = complete_request(state, request)
    return _LensSwap(state, request, progress, stop, table, on_best).run()


class _LensSwap(LensSifting):
    """One search."""

    def __init__(
        self,
        state: OpticalState,
        request: LensSwapRequest,
        progress: Progress | None,
        stop: Callable[[], bool] | None,
        table: LensShapeTable | None,
        on_best: Callable[[BestSoFar], None] | None = None,
    ) -> None:
        self.design = design_fingerprint(state)
        self.state = copy.deepcopy(replace(state, imported_from=None))  # it may change meanwhile
        self.request, self.index = request, request.element_index
        self.asked = request.design_request()
        # The magnification is held where the gaps can: one gap alone is taken up by the task.
        self.requests = [self.asked]
        held = min(HELD_PERCENT, self.asked.magnification_tolerance_percent)
        if self.asked.magnification is not None and len(self.asked.gap_indices) > 1:
            self.requests.insert(0, replace(self.asked, magnification_tolerance_percent=held))
        self.report = progress if progress is not None else lambda _fraction, _text: None
        self.stop, self.on_best = stop, on_best
        self.told_best: BestSoFar | None = None
        self.trials = 0
        self.report(0.0, "Checking the design as it is")
        self.table = table if table is not None else lens_shape_table()
        if request.suppliers is not None or request.preferred_supplier is not None:
            self._check_suppliers()
        lens = self.state.elements[self.index]
        assert isinstance(lens, PlacedLens)
        self.lens = lens
        self.present_shape = self._shape_of_present()
        if request.same_kind and self._present_part() is None:
            raise ValueError(
                "The present lens is not in the catalogue, so its kind is not known: "
                "ask for any kind"
            )
        self.before = check_design(self.state, self.asked)
        self.space = None
        if request.free_space_mm is not None and request.free_space_gaps:
            self.space = SpaceKept.on(self.state, request)
        self.all_candidates: list[Candidate] = []  # those before the sifting
        self.now_mm = self._gaps_now(self.state)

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
        present = Candidate(None, self.lens.flipped)
        present.gaps_mm, present.check = self.now_mm, self.before
        present.over_limits = bool(self._limits_broken(self.state))
        self.describe_present(present)
        own = [present]
        if self._can_be_turned():
            turned = Candidate(None, not self.lens.flipped)
            self.describe_present(turned)
            own.append(turned)
        sifted = Sifted([], {})
        stopped = False
        try:
            for number, candidate in enumerate(own):
                self._progress(
                    0.02 + 0.03 * number, "The present lens with its gaps set again", own
                )
                self.search_fully(candidate)
            if self.space is not None and not self._has_space(present):
                # It is listed for comparison: with the best gaps it can have without the space.
                self.search_fully(present, with_space=False)
            self._progress(0.08, "Choosing lenses", own)
            sifted = self.sift()
            self.search_all(own, sifted.candidates)
        except SearchStopped:
            stopped = True
        self.report(0.9, "Checking the best designs in full")
        return self.result(own, sifted, stopped)

    def _can_be_turned(self) -> bool:
        if self.lens.is_paraxial:
            return False
        if self.present_shape < 0:
            return True
        return not self.table.shapes[self.present_shape].is_symmetric

    def _progress(self, fraction: float, text: str, found: Iterable[Candidate]) -> None:
        """Report, with the best so far, and see whether to stop."""
        if self.stop is not None and self.stop():
            raise SearchStopped
        best = self.best(found, 1)
        if best and not best[0].over_limits:
            so_far = self._so_far(best[0])
            name = "the present lens" if so_far.is_present_lens else so_far.name
            assert best[0].check is not None
            text += f". Best so far: {name}, {quality_text(best[0].check)}"
            if self.on_best is not None and so_far != self.told_best:
                self.told_best = so_far
                self.on_best(so_far)
        self.report(0.9 * fraction, text)  # the last tenth is for the builds

    def _so_far(self, candidate: Candidate) -> BestSoFar:
        """What is said of the best while the search runs."""
        assert candidate.check is not None
        part = self._present_part() if candidate.part is None else candidate.part
        turned_round = candidate.flipped != (self.lens.flipped if candidate.is_present else False)
        part_number = self.lens.name if part is None else part.part_number
        check = candidate.check
        return BestSoFar(
            name=name_of(part_number, turned_round),
            part_number=part_number,
            supplier="" if part is None else part.vendor,
            turned_round=turned_round,
            is_present_lens=candidate.is_present,
            quality=check.quality,
            quality_unit=check.quality_unit,
            magnification=check.magnification,
            length_mm=check.length_mm,
            flipped=candidate.flipped,
            changes=self._changes(candidate),
        )

    def _changes(self, candidate: Candidate) -> tuple[GapChange, ...]:
        """The gaps set for a lens, with their lengths on the bench now."""
        assert candidate.gaps_mm is not None
        elements = self.state.elements
        return tuple(
            GapChange(
                gap,
                "" if gap == gaps.SOURCE_GAP_INDEX else elements[gap].element_id,
                float(before_mm),
                float(after_mm),
            )
            for gap, before_mm, after_mm in zip(
                self.asked.gap_indices, self.now_mm, candidate.gaps_mm, strict=True
            )
        )

    def search_all(self, own: list[Candidate], candidates: list[Candidate]) -> None:
        """Steps 4 and 5 of the module docstring."""
        several = len(self.asked.gap_indices) > 1
        listed = self.request.designs + SPARE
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
            if several and not self._meets(candidate.check, self.asked):
                # First-order optics says that it can be done: another start may lead there.
                self.search_briefly(candidate, MORE_DESCENTS)
            leader = self.best([*leader, candidate], 1)
        if second:
            again = self.best(candidates, SECOND_LOOK)
            for number, candidate in enumerate(again):
                text = f"A second look at the best, {number + 1} of {len(again)}"
                self._progress(done(len(candidates) + MORE_DESCENTS * number), text, leader)
                self.search_briefly(candidate, MORE_DESCENTS)
                leader = self.best([*leader, candidate], 1)
        last = self.best(candidates, listed)
        without_gain = 0
        for number, candidate in enumerate(last):
            if several and without_gain >= NO_GAIN_IN_A_ROW:
                break
            text = f"The full search for the best, {number + 1} of {len(last)}"
            steps = len(candidates) + second + fully * number / len(last)
            self._progress(done(steps), text, leader)
            earlier = candidate.check
            self.search_fully(candidate)
            leader = self.best([*leader, candidate], 1)
            assert earlier is not None and candidate.check is not None  # as ``best`` chose it
            gained = candidate.check.quality < (1.0 - NEXT_TO_NOTHING) * earlier.quality
            gained |= len(candidate.check.missed) < len(earlier.missed)
            without_gain = 0 if gained else without_gain + 1

    def best(self, candidates: Iterable[Candidate], count: int) -> list[Candidate]:
        """The best few of the candidates that have a design, best first."""
        designs = [each for each in candidates if each.check is not None]
        chosen: list[Candidate] = []
        for over_limits in (False, True):  # the present lens may break a limit: it is last then
            left = [each for each in designs if each.over_limits == over_limits]
            while left and len(chosen) < count:
                chosen.append(left.pop(best_of([self._order(each) for each in left])))
        return chosen

    def _order(self, candidate: Candidate) -> tuple[float, float, float]:
        """``DesignCheck.order``, a supplier that is not the preferred one set back a little."""
        assert candidate.check is not None
        task, others, quality = candidate.check.order
        if candidate.builds is not None:
            # By as much more as its spot would have to be smaller by
            margin = self.request.preference_margin_percent / PREFERENCE_MARGIN_PERCENT
            back = 0.0 if self._set_back(candidate) == 1.0 else PREFERRED_STREHL * margin
            return (
                task,
                others,
                back - candidate.builds.middle,
            )
        return task, others, quality * self._set_back(candidate)

    # ------------------------------------------------------------------ one lens

    def searcher(
        self, candidate: Candidate, request: DesignRequest, with_space: bool = True
    ) -> GapSearch | None:
        """The search for one lens's gaps; None if it does not fit on the bench, or has no room for
        the space that is to stay free (unless that is not to count)."""
        bench = copy.deepcopy(self.state)
        lens = None if candidate.part is None else make_lens(candidate.part)
        try:
            put_lens(bench, request, self.index, lens, candidate.flipped)
        except ValueError:
            candidate.fits = False
            return None
        trials = _HeldTrials(bench, request, self.before.glass_foci)
        trials.hold_to(self.least_light, self._rim_limits(trials))
        shortest, longest = gap_ranges_mm(bench, request)
        if self.space is not None and with_space:
            placed = bench.elements[self.index]
            assert isinstance(placed, PlacedLens)
            trials.space, trials.reach_mm = self.space, lens_reach_mm(placed)
            if not any(can_change(bench, self.request, gap) for gap in self.space.gaps):
                if trials.short_of_space_mm(bench)[0] > ROUNDING_MM:
                    candidate.has_room = False
                    return None
            gap = self.space.gaps[0]
            if len(self.space.gaps) == 1 and gap in request.gap_indices:
                # (From the source plane the request's gap is to the first lens, and the space ends
                # at the first element of any kind: at least as long a gap is needed.)
                needed_mm = self.space.free_mm + self.space.reaches_mm(gap, *trials.reach_mm)
                number = request.gap_indices.index(gap)
                shortest[number] = max(shortest[number], needed_mm + MARGIN_MM)
                if longest[number] < shortest[number]:
                    candidate.has_room = False
                    return None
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

    def search_briefly(self, candidate: Candidate, descents: int) -> None:
        """Search downhill from the best of a lens's starting points that are left."""
        for request in self.requests:
            search = self.searcher(candidate, request)
            if search is None:
                return
            try:
                if candidate.starts is None:
                    candidate.starts = self._starts(candidate, search)
                for start_mm in candidate.starts[:descents]:
                    start_mm = np.clip(start_mm, search.shortest_mm, search.longest_mm)
                    end = search.run(start_mm, Aims())
                    if end is not None:
                        search.ends.append(end)
                self._take(candidate, search)
                candidate.searched = True
            finally:
                self.trials += search.trials.count
            if self._meets(candidate.check, request):
                break  # else with the whole tolerance on the magnification
        assert candidate.starts is not None
        del candidate.starts[:descents]

    def _starts(self, candidate: Candidate, search: GapSearch) -> list[np.ndarray]:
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
        held = search.trials.request.magnification_tolerance_percent / 100.0
        asked = self.asked.magnification_tolerance_percent / 100.0

        def order(trial: Trial) -> float:
            """Its light, worse if it breaks a limit by more than a search soon brings back, or has
            another magnification. (By the height that a search goes down, a start a hair over
            a rim came last, and good lenses were missed.)"""
            off = max(0.0, abs(trial.magnification_miss) * held - asked)
            is_far_over = trial.limits_mm.max(initial=0.0) > SOON_BACK_MM
            return (
                trial.quality
                * (1.0 + OFF_MAGNIFICATION * off)
                * (BREAKS_A_LIMIT if is_far_over else 1.0)
            )

        for trial in sorted(tried, key=order):
            if all(unlike(trial.gaps_mm, other) for other in starts):
                starts.append(trial.gaps_mm)
        return starts

    def search_fully(self, candidate: Candidate, with_space: bool = True) -> None:
        """The full search for one lens's gaps."""
        for request in self.requests:
            search = self.searcher(candidate, request, with_space)
            if search is None:
                return
            try:
                now_mm = np.clip(
                    self._gaps_now(search.trials.state), search.shortest_mm, search.longest_mm
                )
                search_everywhere(search, now_mm, lambda _fraction, _text: None)
                self._take(candidate, search)
                candidate.searched = True
            finally:
                self.trials += search.trials.count
            if self._meets(candidate.check, request):
                break
        candidate.searched_fully = True

    @staticmethod
    def _measured_against(check: DesignCheck, request: DesignRequest) -> DesignCheck:
        """A check of a design, with its magnification held to a request's tolerance."""
        targets = tuple(
            magnification_target(request, each.reached) if each.name == MAGNIFICATION else each
            for each in check.targets
        )
        return replace(check, targets=targets)

    def _meets(self, check: DesignCheck | None, request: DesignRequest) -> bool:
        """True if a design does all that a request asks."""
        return check is not None and not self._measured_against(check, request).missed

    def _take(self, candidate: Candidate, search: GapSearch) -> None:
        """Check the ends of a search in full, and keep the best design if it is better: one that
        holds the magnification, if there is any."""
        now_mm = self._gaps_now(search.trials.state)
        checked = [
            (gaps_mm, self._measured_against(check, self.asked))
            for gaps_mm, check in checked_in_full(
                search.trials.state,
                search.trials.request,
                now_mm,
                self.before,
                search,
                stopped=False,
            )[1:]
        ]
        if candidate.gaps_mm is not None and candidate.check is not None:
            checked.insert(0, (candidate.gaps_mm, candidate.check))
        if self.request.has_limits:
            checked = self._within_limits(candidate, search, checked)
        if checked:
            held = [each for each in checked if self._meets(each[1], self.requests[0])]
            checked = held or checked
            chosen = checked[best_of([check.order for _gaps, check in checked])]
            candidate.gaps_mm, candidate.check = chosen

    def _limits_broken(self, state: OpticalState) -> list[str]:
        """Each limit asked for that a design does not keep, in words."""
        if not self.request.has_limits:
            return []
        return limits_not_kept(measured(state, self.request), self.request)

    def _has_space(self, candidate: Candidate) -> bool:
        """True if the best design with a lens leaves the space free."""
        applied = self._applied(candidate)
        assert self.request.free_space_mm is not None
        without_pulse = replace(self.request, largest_gdd_fs2=None, longest_pulse_fs=None)
        return not limits_not_kept(measured(applied, self.request), without_pulse)

    def _within_limits(
        self,
        candidate: Candidate,
        search: GapSearch,
        checked: list[tuple[np.ndarray, DesignCheck]],
    ) -> list[tuple[np.ndarray, DesignCheck]]:
        """Those of a lens's designs that keep the limits; of the present lens as it stands, which is
        listed in any case, those that break the fewest."""
        broken = []
        for gaps_mm, _check in checked:
            applied = copy.deepcopy(search.trials.state)
            set_design_gaps(applied, search.trials.request, gaps_mm)
            broken.append(len(self._limits_broken(applied)))
        fewest = min(broken, default=0) if self._is_as_it_stands(candidate) else 0
        candidate.over_limits = fewest > 0
        return [each for each, count in zip(checked, broken, strict=True) if count == fewest]

    def _is_as_it_stands(self, candidate: Candidate) -> bool:
        return candidate.is_present and candidate.flipped == self.lens.flipped

    # ------------------------------------------------------------------ the list

    def result(self, own: list[Candidate], sifted: Sifted, stopped: bool) -> LensSwapResult:
        """List the present lens and the best others, measured as they will be once applied."""
        chosen = self.best(sifted.candidates, self.request.designs)
        # The present lens is always listed, and turned round too if that alone makes it better: what
        # turning it gains is not to be put down to another lens.
        chosen += [each for each in own[1:] if self.best([own[0], each], 1) == [each]]
        listed = self.best([own[0], *chosen], len(chosen) + 1)
        checks = {}
        for candidate in list(listed):
            check = self._as_applied(candidate)
            if check is None and candidate is own[0]:  # it is always listed
                candidate.gaps_mm, check = self.now_mm, self.before
                candidate.check = check
                candidate.space_and_pulse = measured(self.state, self.request)
                candidate.over_limits = bool(self._limits_broken(self.state))
            if check is None:
                listed.remove(candidate)
            else:
                candidate.check = check
                checks[id(candidate)] = check
        listed = self.best(listed, len(listed))
        builds_stopped = False
        if self.request.builds and not stopped:
            listed, builds_stopped = self._by_builds(listed)
        designs = self._with_ranks(listed)
        as_good = [
            each
            for each in sifted.candidates
            if listed[0].builds is None  # those not listed were not built
            and each.check is not None
            and each not in listed
            and self._as_good(listed[0], each)
        ]
        searched = [each for each in sifted.candidates if each.searched]
        left_out = dict(sifted.left_out)
        for reason, why in (
            (DOES_NOT_FIT, lambda each: not each.fits),
            (TOO_LITTLE_SPACE, lambda each: not each.has_room),
            (
                OVER_THE_LIMITS if self.request.has_limits else LOSES_LIGHT,
                lambda each: each.searched and each.check is None,
            ),
        ):
            failed = {each.shape for each in sifted.candidates if why(each)}
            failed -= {each.shape for each in sifted.candidates if not why(each)}
            if failed:
                left_out[reason] = left_out.get(reason, 0) + len(failed)
        tried = {each.shape for each in searched if each.check is not None}
        now = measured(self.state, self.request)
        assert self.request.pulse_wavelength_nm is not None
        return LensSwapResult(
            request=self.request,
            design=self.design,
            before=self.before,
            designs=tuple(designs),
            shapes_in_catalogue=len(self.table.shapes),
            shapes_searched=len(tried),
            candidates=len(sifted.candidates),
            candidates_searched=len(searched),
            left_out=left_out,
            coatings_unknown=sifted.coatings_unknown,
            stopped=stopped or builds_stopped,
            builds_stopped=builds_stopped,
            trials=self.trials,
            scanner_not_imaged=self.asked.goal != FOCUS and has_scanners(self.state),
            as_good_not_listed=len(as_good),
            element_id=self.lens.element_id,
            gdd_fs2=math.nan if now.gdd_fs2 is None else now.gdd_fs2,
            gdd_wavelength_nm=self.request.pulse_wavelength_nm,
            gdd_not_counted=""
            if now.gdd_fs2 is None
            else gdd_not_counted(self.state, but=self.index),
            present_is_ideal=self.lens.is_paraxial,
            limits_in_the_way=()
            if stopped or not all(each.over_limits for each in listed)
            else tuple(self.limits_in_the_way()),
            light_note=held_cone_note(self.state),
        )

    def _by_builds(self, listed: list[Candidate]) -> tuple[list[Candidate], bool]:
        """The list in the order of its simulated builds, if they are to decide
        (``lens_swap_builds``), those that could not be built last; and whether the search was
        stopped while they were simulated."""

        def tell(number: int) -> None:
            share = number / len(listed)
            self.report(0.9 + 0.1 * share, f"Simulating builds, lens {number + 1} of {len(listed)}")

        found = builds_of_designs(
            [self._applied(each) for each in listed], self.request, tell, self.stop
        )
        if found is None:
            return listed, self.stop is not None and self.stop()
        for candidate, builds in zip(listed, found, strict=True):
            if isinstance(builds, str):
                candidate.not_built = builds
            else:
                candidate.builds = builds
        return (
            sorted(
                listed, key=lambda each: (each.over_limits, each.builds is None, *self._order(each))
            ),
            False,
        )

    def _applied(self, candidate: Candidate) -> OpticalState:
        """The bench with a candidate's lens and gaps, as ``apply_lens_swap`` makes it.

        Raises ValueError if it cannot be made."""
        assert candidate.gaps_mm is not None
        applied = copy.deepcopy(self.state)
        if self._is_as_it_stands(candidate) and np.array_equal(candidate.gaps_mm, self.now_mm):
            return applied  # nothing changes
        lens = None if candidate.part is None else make_lens(candidate.part)
        put_lens(applied, self.asked, self.index, lens, candidate.flipped, candidate.gaps_mm)
        return applied

    def _as_applied(self, candidate: Candidate) -> DesignCheck | None:
        """The full check of a design made from the bench as ``apply_lens_swap`` makes it; None if it
        cannot be made, or breaks a limit after all."""
        assert candidate.gaps_mm is not None
        try:
            applied = self._applied(candidate)
        except ValueError:
            return None
        candidate.space_and_pulse = measured(applied, self.request)
        if self.request.has_limits:
            candidate.over_limits = bool(limits_not_kept(candidate.space_and_pulse, self.request))
            if candidate.over_limits and not self._is_as_it_stands(candidate):
                return None
        if self._is_as_it_stands(candidate) and np.array_equal(candidate.gaps_mm, self.now_mm):
            return self.before  # nothing changes
        check = check_design(applied, self.asked)
        return check if check.keeps_limits_of(self.before) else None

    def _with_ranks(self, listed: list[Candidate]) -> list[LensAlternative]:
        """The list, best first; designs as good as the first of a rank share it."""
        groups: list[list[Candidate]] = []
        for candidate in listed:
            if groups and self._as_good(groups[-1][0], candidate):
                groups[-1].append(candidate)
            else:
                groups.append([candidate])
        designs: list[LensAlternative] = []
        for group in groups:
            rank = len(designs) + 1
            designs += [self._alternative(rank, each) for each in group]
        return designs

    def _as_good(self, best: Candidate, other: Candidate) -> bool:
        if best.over_limits != other.over_limits:
            return False
        first, second = self._order(best), self._order(other)
        if best.builds is not None:
            if other.builds is None:
                return False
            return first[:2] == second[:2] and second[2] <= first[2] + SAME_STREHL
        share = 1.0 + SAME_RANK_PERCENT / 100.0
        return first[:2] == second[:2] and second[2] <= first[2] * share

    def _alternative(self, rank: int, candidate: Candidate) -> LensAlternative:
        assert candidate.gaps_mm is not None and candidate.check is not None
        pulse = candidate.space_and_pulse
        assert pulse is not None  # as it was measured with the check
        part = self._present_part() if candidate.part is None else candidate.part
        is_present = candidate.is_present
        lens = self.lens
        same_shape: tuple[str, ...] = ()
        if candidate.shape >= 0 and part is not None:
            wavelengths = self._wavelengths()
            same_shape = tuple(
                f"{each.part_number} ({each.coating})"
                for each in self.table.shapes[candidate.shape].parts
                if each is not part
                and each.suits_wavelengths(wavelengths)
                and (self.request.allow_discontinued or not each.discontinued)
                and (self.request.suppliers is None or each.vendor in self.request.suppliers)
            )
        return LensAlternative(
            rank=rank,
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
            changes=self._changes(candidate),
            check=candidate.check,
            gdd_fs2=math.nan if pulse.gdd_fs2 is None else pulse.gdd_fs2,
            searched_fully=candidate.searched_fully,
            notes=magnification_notes(self.request, candidate.check)
            + tuple(compared_notes(pulse, self.request))
            + ((NOT_BUILT.format(candidate.not_built),) if candidate.not_built else ()),
            space_and_pulse=pulse,
            keeps_limits=not candidate.over_limits,
            builds=candidate.builds,
        )
