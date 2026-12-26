"""The optimiser, step 1 (#593): several air gaps at once, with the lenses as they are.

``optimise_gaps`` looks for the gaps that do what a ``DesignRequest`` asks, on a copy of the bench,
and ``apply_optimised_gaps`` sets them. It takes seconds, so it runs only on request, and can be
stopped at any time. It has no Qt code. One gap is ``gap_optimisation``'s case: its rules are
used here, and with one gap and one field both find the same gap, unless this
search, which has more starting points, finds a better valley.

The search
----------
1. The bench as it is is checked in full (``design_check``).
2. Lengths spread over the allowed ranges are tried (``gap_trials``), and the best few that are
   unlike each other become starting points, with the bench as it is.
3. From each, a least-squares search (Gauss-Newton steps within a trust region) makes the rays'
   deviations small, with the targets and limits as heavily weighted terms of the sum. Where it
   ended just over a limit, a second one with a stiffer limit goes close to it. Where it
   met something it can only turn back from (a focus inside glass, a beam that was cut already),
   a search that needs no slopes goes on from there.
4. If the task itself cannot be done with all the targets, it is searched for without the magnification
   and then also without the length: the task comes first, and the result names what is missed.
5. The best few ends are checked in full. One replaces the bench as it is only if it is better there
   and breaks no limit, so the result is never worse than the start. (With one gap, more light
   counts as better before the quality does, as it does in ``gap_optimisation``.)

Ends that are equally good but have different gaps mean that the request does not settle those
gaps; ends that are worse are other valleys. The result says both.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import least_squares, minimize

from raycrafter.core import gaps, return_pass
from raycrafter.core.design_check import DesignCheck, check_design
from raycrafter.core.design_request import DesignRequest, checked_request
from raycrafter.core.gap_optimisation import (
    AT_BOUND_TOLERANCE_MM,
    COARSE_STEPS,
    COLLIMATE,
    MAX_GAP_MM,
    current_gap_mm,
    gap_limits_mm,
    place_planes_for_collimated_output,
)
from raycrafter.core.gap_trials import (
    LIMIT_PENALTY,
    STIFF_PENALTY,
    Aims,
    GapTrials,
    Trial,
    set_gaps,
)
from raycrafter.core.state import OpticalState

SAMPLES_PER_GAP = 60  # lengths tried to choose the starting points from, for each of several gaps
STARTING_POINTS = 8  # with the bench as it is
UNLIKE_FRACTION = 0.1  # starting points differ by at least this much of their lengths
ENOUGH_ENDS = 4  # if so many starting points all end at the same design, no more are tried
MOST_STEPS = 60  # of one least-squares search
STEP_TOLERANCE = 1e-9  # it ends when a step changes the gaps, or the sum, by less than this share
WALL_TRIALS_PER_GAP = 60  # of the search without slopes
SAME_GAPS_MM = 0.1  # ends whose gaps differ by no more are the same design
SAME_QUALITY_FRACTION = 0.01  # ends whose qualities differ by no more are equally good
SAME_QUALITY = 0.01  # or by no more than this (µm or µrad)
ENDS_CHECKED = 4  # different ends that are checked in full
REFUSED = 1e9  # each residual of a trial to turn back from
UNCHANGED_MM = 1e-3  # a gap this near to what it was has not changed
SAMPLE_SEED = 593  # the same request always gives the same result

Progress = Callable[[float, str], None]


@dataclass(frozen=True)
class GapChange:
    """The change to one gap that ``optimise_gaps`` proposes."""

    element_index: int  # the element in front, or ``gaps.SOURCE_GAP_INDEX``
    front_id: str  # that element's ``element_id``; "" for the source plane
    before_mm: float
    after_mm: float


@dataclass(frozen=True)
class GapsOptimisation:
    """The result of ``optimise_gaps``.

    Attributes
    ----------
    request : DesignRequest
        What was asked, with the gaps in order.
    changes : tuple of GapChange
        For each of its gaps, the length now and in the best design found.
    before, after : DesignCheck
        The full check of both. They are the same where nothing better was found.
    stopped : bool
        True if it was stopped before it was done; the result is then the best so far.
    starting_points : int
        How many starting points were searched from.
    same_design : int
        How many of them ended at the best design.
    unsettled_gaps : tuple of int
        Gaps (by the element in front) for which equally good designs have different lengths.
    gaps_at_limit : tuple of int
        Gaps that ended at the shortest or longest they may be.
    trials : int
        How many designs were traced.
    """

    request: DesignRequest
    changes: tuple[GapChange, ...]
    before: DesignCheck
    after: DesignCheck
    stopped: bool
    starting_points: int
    same_design: int
    unsettled_gaps: tuple[int, ...]
    gaps_at_limit: tuple[int, ...]
    trials: int

    @property
    def improved(self) -> bool:
        """True if a better design than the bench as it is was found."""
        return any(change.after_mm != change.before_mm for change in self.changes)

    @property
    def starts_agree(self) -> bool:
        """True if every starting point ended at the best design."""
        return self.same_design == self.starting_points

    def notes(self) -> list[str]:
        """What the user should know about the result, in sentences."""
        notes = [f"Target not met: {target.describe()}" for target in self.after.missed]
        if self.stopped:
            notes.append("It was stopped before it was done: this is the best so far")
        if not self.improved:
            notes.append("No better design was found: the gaps stay as they are")
        if sum(self.after.rays_through) > sum(self.before.rays_through):
            notes.append(
                f"More light gets through: {sum(self.after.rays_through)} of "
                f"{sum(self.after.rays_launched)} rays, and {sum(self.before.rays_through)} before"
            )
        if self.unsettled_gaps:
            notes.append(
                "Equally good designs have other lengths for "
                f"{_gap_list(self.unsettled_gaps)}: what was asked does not settle them"
            )
        if self.starting_points > 1 and not self.starts_agree:
            notes.append(
                f"The starting points did not all end at the same design: {self.same_design} of "
                f"{self.starting_points} ended at the best one"
            )
        if self.gaps_at_limit:
            notes.append(f"At the end of its range: {_gap_list(self.gaps_at_limit)}")
        return notes


def _gap_list(indices: tuple[int, ...]) -> str:
    """Gaps in words, e.g. "the source gap and gap 1"."""
    names = [
        "the source gap" if index == gaps.SOURCE_GAP_INDEX else f"gap {index}" for index in indices
    ]
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


class _Stopped(Exception):
    """The caller asked to stop."""


@dataclass
class _Search:
    """One search: the trials, their ranges, and the ends reached so far."""

    trials: GapTrials
    shortest_mm: np.ndarray
    longest_mm: np.ndarray
    stop: Callable[[], bool] | None
    best_seen: Trial | None = None
    ends: list[Trial] = field(default_factory=list)
    # Of the latest run: its cheapest allowed trial, and whether it was turned back.
    run_best: tuple[float, Trial | None] = (math.inf, None)
    turned_back: bool = False
    over_limit_cost: float = math.inf  # the lowest cost of its trials that are not allowed
    limit_penalty: float = LIMIT_PENALTY

    def evaluate(self, gaps_mm: np.ndarray) -> Trial | None:
        """A trial, unless the caller has asked to stop."""
        if self.stop is not None and self.stop():
            raise _Stopped
        trial = self.trials.evaluate(gaps_mm)
        if trial is not None and trial.allowed:
            if self.best_seen is None or trial.order < self.best_seen.order:
                self.best_seen = trial
        return trial

    def run(self, start_mm: np.ndarray, aims: Aims) -> Trial | None:
        """Search from one starting point; the best allowed trial met, or None."""
        self.run_best, self.turned_back = (math.inf, None), False
        self.over_limit_cost, self.limit_penalty = math.inf, LIMIT_PENALTY
        first = self._cost_of(start_mm, aims)[1]
        if first is None:
            return None
        self._least_squares(start_mm, first.size, aims)
        if self.run_best[1] is not None and self.over_limit_cost < self.run_best[0]:
            self.limit_penalty = STIFF_PENALTY  # it ended just over a limit: go close to it
            self._least_squares(self.run_best[1].gaps_mm, first.size, aims)
        if self.turned_back and self.run_best[1] is not None:
            self._without_slopes(self.run_best[1].gaps_mm, aims)
        self._try_limits(aims)
        return self.run_best[1]

    def _cost_of(self, gaps_mm: np.ndarray, aims: Aims) -> tuple[float, np.ndarray | None]:
        """The cost and residuals of a trial of this run (inf and None to turn back from)."""
        trial = self.evaluate(gaps_mm)
        residuals = None if trial is None else trial.residuals(aims, self.limit_penalty)
        if trial is None or residuals is None:
            self.turned_back = True
            return math.inf, None
        cost = float(residuals @ residuals)
        if trial.allowed and cost < self.run_best[0]:
            self.run_best = (cost, trial)
        if not trial.allowed:
            self.over_limit_cost = min(self.over_limit_cost, cost)
        return cost, residuals

    def _least_squares(self, start_mm: np.ndarray, size: int, aims: Aims) -> None:
        def residuals(gaps_mm: np.ndarray) -> np.ndarray:
            values = self._cost_of(gaps_mm, aims)[1]
            return np.full(size, REFUSED) if values is None else values

        least_squares(
            residuals,
            start_mm,
            bounds=(self.shortest_mm, self.longest_mm),
            x_scale=np.maximum(start_mm, 10.0),
            xtol=STEP_TOLERANCE,
            ftol=STEP_TOLERANCE,
            max_nfev=MOST_STEPS,
        )

    def _without_slopes(self, start_mm: np.ndarray, aims: Aims) -> None:
        def cost(gaps_mm: np.ndarray) -> float:
            return min(self._cost_of(gaps_mm, aims)[0], REFUSED**2)

        minimize(
            cost,
            start_mm,
            method="Nelder-Mead",
            bounds=list(zip(self.shortest_mm, self.longest_mm)),
            options={"maxfev": WALL_TRIALS_PER_GAP * start_mm.size, "xatol": 1e-3, "fatol": 1e-6},
        )

    def _try_limits(self, aims: Aims) -> None:
        """Put a gap that ended next to its limit on it, as the steps never quite get there."""
        best = self.run_best[1]
        if best is None:
            return
        on_limit = best.gaps_mm.copy()
        for limit_mm in (self.shortest_mm, self.longest_mm):
            near = np.abs(best.gaps_mm - limit_mm) < AT_BOUND_TOLERANCE_MM
            on_limit[near] = limit_mm[near]
        if (on_limit != best.gaps_mm).any():
            self._cost_of(on_limit, aims)


def gap_ranges_mm(state: OpticalState, request: DesignRequest) -> tuple[np.ndarray, np.ndarray]:
    """The shortest and longest each gap of a request may be (mm), as two arrays.

    They are ``gap_optimisation.gap_limits_mm``'s, with ``smallest_gap_mm`` of air added between
    elements. Where the image plane stays put, one gap may grow by what the others can give up as
    well as by the room in front of the image plane; that they do not all do so is seen to in each
    trial. A gap that is outside its range now may stay as it is.
    """
    current = np.array([current_gap_mm(state, index) for index in request.gap_indices])
    shortest, longest = np.zeros_like(current), np.zeros_like(current)
    last = len(state.elements) - 1
    for number, index in enumerate(request.gap_indices):
        goal = COLLIMATE if request.moves_image_gap(state) else request.goal
        shortest[number], longest[number] = gap_limits_mm(state, index, goal)
        if index not in (gaps.SOURCE_GAP_INDEX, last):
            with_air = gaps.minimum_gap_mm(state, index) + request.smallest_gap_mm
            shortest[number] = max(shortest[number], with_air)
    shortest = np.minimum(shortest, current)
    if request.goal != COLLIMATE and not request.moves_image_gap(state):
        moves_by = np.array(
            [return_pass.last_element_moves_by(state, index) for index in request.gap_indices]
        )
        freed = (current - shortest) * moves_by
        longest += (freed.sum() - freed) / moves_by
        longest = np.minimum(longest, MAX_GAP_MM)
    # The search needs a range to move in, however small.
    return shortest, np.maximum(np.maximum(longest, current), shortest + 1e-3)


def optimise_gaps(
    state: OpticalState,
    request: DesignRequest,
    progress: Progress | None = None,
    stop: Callable[[], bool] | None = None,
) -> GapsOptimisation:
    """Find the gaps that best do what is asked, without changing the bench.

    Parameters
    ----------
    state : OpticalState
        The bench. All its fields are used.
    request : DesignRequest
        The task, targets, gaps that may change, and limits.
    progress : callable, optional
        Called with the fraction done (0 to 1) and what is being done.
    stop : callable, optional
        Asked before every trial; once it returns True the search ends, and the best design so far
        is checked and returned (the bench as it is, if there is none yet).

    Returns
    -------
    GapsOptimisation
        Set the gaps with ``apply_optimised_gaps``.

    Raises
    ------
    ValueError
        If the request makes no sense, or one of the gaps cannot be moved, with the reason; or if
        no light can be measured with any gaps that were tried.
    """
    request = checked_request(state, request)
    report = progress if progress is not None else lambda _fraction, _text: None
    report(0.0, "Checking the design as it is")
    before = check_design(state, request)
    current = np.array([current_gap_mm(state, index) for index in request.gap_indices])
    shortest, longest = gap_ranges_mm(state, request)
    trials = GapTrials(state, request, before.glass_foci)
    search = _Search(trials, shortest, longest, stop)
    stopped = False
    try:
        starting_points = _search_all(search, current, report)
    except _Stopped:
        starting_points, stopped = len(search.ends), True
    if not search.ends and search.best_seen is None and not stopped:
        raise ValueError("Too little light gets through to measure, with any gaps that were tried")

    report(0.95, "Checking the best designs in full")
    candidates = _in_order(search, current, stopped)
    chosen, after = current, before
    for candidate in _different(candidates)[:ENDS_CHECKED]:
        applied = copy.deepcopy(replace(state, imported_from=None))
        _set(applied, request, candidate.gaps_mm)
        checked = check_design(applied, request)
        if after is not before and _equally_good(checked, after):
            if sum(checked.rays_through) <= sum(after.rays_through):
                continue  # those nearest to the bench as it is come first
        if checked.keeps_limits_of(before) and _is_better(checked, after, len(current) == 1):
            chosen, after = candidate.gaps_mm, checked
    same, unsettled = _agreement(search.ends, chosen)
    at_limit = np.minimum(chosen - shortest, longest - chosen) < AT_BOUND_TOLERANCE_MM
    report(1.0, "Done")
    return GapsOptimisation(
        request=request,
        changes=tuple(
            GapChange(index, _front_id(state, index), float(before_mm), float(after_mm))
            for index, before_mm, after_mm in zip(request.gap_indices, current, chosen, strict=True)
        ),
        before=before,
        after=after,
        stopped=stopped,
        starting_points=starting_points,
        same_design=same,
        unsettled_gaps=tuple(np.array(request.gap_indices)[unsettled].tolist()),
        gaps_at_limit=tuple(np.array(request.gap_indices)[at_limit].tolist()),
        trials=trials.count,
    )


def _is_better(design: DesignCheck, other: DesignCheck, one_gap: bool) -> bool:
    """True if a design is better than another that it loses no light to.

    For one gap the light counts before the quality, as in ``gap_optimisation``: a rim that cuts
    a beam down makes its spot or its angle small, which is no merit. No target may be lost by it.
    """
    if one_gap and sum(design.rays_through) != sum(other.rays_through):
        more_light = sum(design.rays_through) > sum(other.rays_through)
        missed, missed_before = ({t.name for t in each.missed} for each in (design, other))
        return more_light and missed <= missed_before
    return design.order < other.order


def _search_all(search: _Search, current: np.ndarray, report: Progress) -> int:
    """Try the starting points, with all the targets and, if the task cannot be done so, with
    fewer. Fills ``search.ends``, and returns how many starting points they come from."""
    samples = _samples(search, current)
    request = search.trials.request
    first = search.evaluate(current)
    # No light may be lost that gets through now. For one gap, and where nothing can be measured
    # now, it is as in ``gap_optimisation``: of all the light any trial lets through, none may.
    as_for_one_gap = current.size == 1 or first is None or not math.isfinite(first.quality)
    if first is not None and not as_for_one_gap:
        search.trials.require_light(first.light, first.over_rims_mm)
        first = search.evaluate(current)
    tried = [first]
    for number, gaps_mm in enumerate(samples):
        tried.append(search.evaluate(gaps_mm))
        report(0.3 * number / len(samples), "Looking for starting points")
    measured = [trial for trial in tried if trial is not None and math.isfinite(trial.quality)]
    if as_for_one_gap and measured:
        light = np.max([trial.light for trial in measured], axis=0)
        search.trials.require_light(light, np.zeros(1))
        search.best_seen = None  # it may have lost light
        measured = [
            again for trial in measured if (again := search.evaluate(trial.gaps_mm)) is not None
        ]

    choices = [Aims()]
    if request.magnification is not None:
        choices.append(Aims(magnification=False))
    if request.longest_mm is not None:
        choices.append(Aims(magnification=False, length=False))
    kept: list[Trial] = []
    count, total = 0, 0
    for number, aims in enumerate(choices):
        starts = _starting_points(search, measured, current, aims)
        search.ends = []
        for index, start_mm in enumerate(starts):
            done = (number + index / len(starts)) / len(choices)
            report(0.3 + 0.65 * done, f"Searching from starting point {index + 1}")
            end = search.run(start_mm, aims)
            count = index + 1
            if end is not None:
                search.ends.append(end)
            if count == ENOUGH_ENDS == len(search.ends) and len(_different(search.ends)) == 1:
                break
        if search.ends and min(end.order for end in search.ends)[0] == 0.0:
            break
        kept += search.ends
        total += count
    else:  # the task cannot be done: the ends of every set of targets
        search.ends, count = kept, total
    return count


def _samples(search: _Search, current: np.ndarray) -> list[np.ndarray]:
    """Lengths spread over the ranges: evenly for one gap; for more, at random but with every part
    of each gap's range visited, half of them more closely among the short gaps."""
    low, high = search.shortest_mm, search.longest_mm
    if current.size == 1:
        return [np.array([value]) for value in np.linspace(low[0], high[0], COARSE_STEPS)]
    count = SAMPLES_PER_GAP * current.size
    generator = np.random.default_rng(SAMPLE_SEED)
    parts = np.column_stack([generator.permutation(count) for _ in current])
    places = (parts + generator.random(parts.shape)) / count
    evenly = low + places * (high - low)
    from_mm = np.minimum(np.maximum(low, 1.0), high)
    by_ratio = np.maximum(low, from_mm * (high / from_mm) ** places)
    return [by_ratio[row] if row % 2 else evenly[row] for row in range(count)]


def _starting_points(
    search: _Search, tried: list[Trial], current: np.ndarray, aims: Aims
) -> list[np.ndarray]:
    """The bench as it is and the best of what was tried, each unlike those before it."""
    usable = [trial for trial in tried if math.isfinite(trial.cost(aims))]
    usable.sort(key=lambda trial: trial.cost(aims))
    starts = [np.clip(current, search.shortest_mm, search.longest_mm)]
    if current.size == 1 and usable:
        starts.append(usable[0].gaps_mm)  # the valley that one gap's own optimisation takes
    for trial in usable:
        if len(starts) >= STARTING_POINTS:
            break
        if all(_unlike(trial.gaps_mm, other) for other in starts):
            starts.append(trial.gaps_mm)
    return starts


def _unlike(first_mm: np.ndarray, second_mm: np.ndarray) -> bool:
    """True if two sets of lengths differ enough to be starting points both."""
    share = np.abs(first_mm - second_mm) / (first_mm + second_mm + 10.0)
    return bool(share.max() > UNLIKE_FRACTION)


def _in_order(search: _Search, current: np.ndarray, stopped: bool) -> list[Trial]:
    """The ends (and the best trial of a search that was stopped), best first; of those equally
    good, the one that lets the most light through and then the nearest to
    the bench as it is first."""
    found = list(search.ends)
    if stopped and search.best_seen is not None:
        found.append(search.best_seen)
    if not found:
        return []
    best = min(found, key=lambda trial: trial.order)
    as_good = [trial for trial in found if _equally_good(trial, best)]
    as_good.sort(
        key=lambda trial: (
            -round(float(trial.light.sum())),
            float(np.abs(trial.gaps_mm - current).sum()),
        )
    )
    others = sorted(
        (trial for trial in found if not _equally_good(trial, best)), key=lambda trial: trial.order
    )
    return as_good + others


def _equally_good(trial: Trial | DesignCheck, best: Trial | DesignCheck) -> bool:
    """True if two designs meet the same targets, and their qualities hardly differ."""
    if not np.allclose(trial.order[:2], best.order[:2], atol=1e-3):
        return False
    return trial.quality - best.quality <= SAME_QUALITY + SAME_QUALITY_FRACTION * best.quality


def _different(candidates: list[Trial]) -> list[Trial]:
    """The candidates without those that are the same design as an earlier one."""
    kept: list[Trial] = []
    for trial in candidates:
        if all(np.abs(trial.gaps_mm - other.gaps_mm).max() > SAME_GAPS_MM for other in kept):
            kept.append(trial)
    return kept


def _agreement(ends: list[Trial], chosen: np.ndarray) -> tuple[int, np.ndarray]:
    """How many starting points ended at the design chosen, and which gaps (a mask) differ among
    ends that are as good as it."""
    unsettled = np.zeros(chosen.size, dtype=bool)
    if not ends:
        return 0, unsettled
    best = min(ends, key=lambda end: end.order)
    same = 0
    for end in ends:
        apart = np.abs(end.gaps_mm - chosen) > SAME_GAPS_MM
        same += not apart.any()
        if _equally_good(end, best):
            unsettled |= apart
    return same, unsettled


# -------------------------------------------------------------------------- applying


def _front_id(state: OpticalState, index: int) -> str:
    """``GapChange.front_id`` of a gap."""
    return "" if index == gaps.SOURCE_GAP_INDEX else state.elements[index].element_id


def _set(state: OpticalState, request: DesignRequest, gaps_mm: np.ndarray) -> None:
    """Set the gaps; a collimated output then has its image plane (and perhaps the source plane)
    put where one gap's optimisation puts it."""
    set_gaps(state, request, gaps_mm)
    if request.goal == COLLIMATE:
        place_planes_for_collimated_output(
            state, source_gap_was_set=gaps.SOURCE_GAP_INDEX in request.gap_indices
        )


def apply_optimised_gaps(
    state: OpticalState, request: DesignRequest, changes: Sequence[GapChange]
) -> None:
    """Set the gaps that ``optimise_gaps`` found: all of them or, if it raises, none.

    Parameters
    ----------
    state : OpticalState
        The bench to change.
    request : DesignRequest
        The request they were found for; its task says what the image plane does.
    changes : sequence of GapChange
        The result's ``changes``.

    Raises
    ------
    ValueError
        If the design's gaps are no longer those the changes were worked out from, or a gap
        cannot be set, e.g. as it has been locked since.
    """
    if not all(_still_as_before(state, change) for change in changes):
        raise ValueError("The design has changed since these gaps were found: optimise it again")
    if all(change.after_mm == change.before_mm for change in changes):
        return
    ordered = sorted(changes, key=lambda change: change.element_index)
    request = replace(request, gap_indices=tuple(change.element_index for change in ordered))
    request = checked_request(state, request)
    gaps_mm = np.array([change.after_mm for change in ordered])
    _set(copy.deepcopy(state), request, gaps_mm)  # raises here if it cannot be done
    _set(state, request, gaps_mm)


def _still_as_before(state: OpticalState, change: GapChange) -> bool:
    """True if a gap is where, and as long as, it was when its change was found."""
    index = change.element_index
    if index != gaps.SOURCE_GAP_INDEX and not 0 <= index < len(state.elements):
        return False
    if not state.elements or _front_id(state, index) != change.front_id:
        return False
    return abs(current_gap_mm(state, index) - change.before_mm) <= UNCHANGED_MM
