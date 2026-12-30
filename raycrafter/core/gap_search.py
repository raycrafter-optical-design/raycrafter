"""The optimiser, step 1 (#593): several air gaps at once, with the lenses as they are.

``optimise_gaps`` looks for the gaps that do what a ``DesignRequest`` asks, on a copy of the bench,
and ``apply_optimised_gaps`` sets them. It takes seconds, so it runs only on request, and can be
stopped at any time. It has no Qt code. One gap is ``gap_optimisation``'s case: its rules are
used here, and with one gap and one field both find the same gap, unless this
search, which has more starting points, finds a better valley.

The search
----------
1. The bench as it is is checked in full (``design_check``).
2. Lengths spread over the allowed ranges are tried (``gap_trials``), and with them lengths that do
   the task and have the magnification to first order (``first_order_gaps``). The best few of
   both that are unlike each other become starting points, with the bench as it is.
3. From each, a search downhill (``gap_descent``) goes to the best light within the limits, along
   them if need be. The limits come first, then the task, then the targets, then the light. If the
   first few starting points all lead to designs as good that meet every target, the rest are left.
4. If the targets cannot all be met, the search goes on from the nearest designs, for the best light
   among those as near (``design_check``). If the task cannot be done, it is for the best light.
5. The best few ends are checked in full, and more of them if none of these does there what the
   search said it does (``checked_in_full``). One replaces the bench as it is only if it is better
   by that check and breaks no limit, so the result is never worse than the start, and one that
   fails its check never wins over one that passes. (With one gap, of designs that do as well by the
   task and the targets, more light counts before the quality does, as in ``gap_optimisation``.)

Ends that are equally good but have different gaps mean that the request does not settle those
gaps; ends that are worse are other valleys, each the best for some way around. The result says both.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from raycrafter.core import gaps, return_pass
from raycrafter.core.availability import collects_light
from raycrafter.core.collection import compute_collection
from raycrafter.core.design_check import DesignCheck, as_near, best_of, check_design, still_near
from raycrafter.core.design_fingerprint import design_fingerprint
from raycrafter.core.design_request import DesignRequest, checked_request
from raycrafter.core.emitter_points import held_cone_note
from raycrafter.core.first_order_gaps import first_order_gaps
from raycrafter.core.gap_descent import Place, descend
from raycrafter.core.gap_optimisation import (
    AT_BOUND_TOLERANCE_MM,
    COARSE_STEPS,
    COLLIMATE,
    MAX_GAP_MM,
    current_gap_mm,
    gap_limits_mm,
    place_planes_for_collimated_output,
)
from raycrafter.core.gap_trials import FREE_TOLERANCE, Aims, GapTrials, Trial, set_gaps
from raycrafter.core.scanners import has_scanners
from raycrafter.core.state import OpticalState

SAMPLES_PER_GAP = 30  # lengths tried to choose the starting points from, of each of two kinds
STARTING_POINTS = 12  # with the bench as it is
UNLIKE_FRACTION = 0.1  # starting points differ by at least this much of their lengths
ENOUGH_ENDS = 4  # if so many starting points all end at designs as good, no more are tried
SAME_GAPS_MM = 0.1  # ends whose gaps differ by no more are the same design
SAME_QUALITY_FRACTION = 0.01  # ends whose qualities differ by no more are equally good
SAME_QUALITY = 0.01  # or by no more than this (µm or µrad)
ENDS_CHECKED = 4  # different ends that are checked in full
MOST_CHECKED = 24  # designs, if none of those does by the full check what the search said
SAMPLE_SEED = 593  # the same request always gives the same result

Progress = Callable[[float, str], None]

# A loss of light on the detector of more than this is warned of, in percent of all the light
LIGHT_LOST_PERCENT = 0.5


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
        How many of them ended at the best design, or one as good with other lengths for the
        ``unsettled_gaps``.
    unsettled_gaps : tuple of int
        Gaps (by the element in front) for which equally good designs have different lengths.
    gaps_at_limit : tuple of int
        Gaps that ended at the shortest or longest they may be.
    trials : int
        How many designs were traced.
    design : str
        The ``design_fingerprint`` of the bench it was worked out for.
    scanner_not_imaged : bool
        True if light from a scanner is to leave collimated: only its angles were looked at then, not
        where behind the lenses the scanned beams cross.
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
    design: str
    scanner_not_imaged: bool = False
    light_on_detector: tuple[float, float] | None = None  # the share before and after, 0 to 1
    detector_not_checked: bool = (
        False  # there is a detector, and what reaches it was not worked out
    )
    light_note: str = ""  # on a tissue phantom's rays (``emitter_points.held_cone_note``)

    @property
    def improved(self) -> bool:
        """True if a better design than the bench as it is was found."""
        return any(change.after_mm != change.before_mm for change in self.changes)

    @property
    def starts_agree(self) -> bool:
        """True if every starting point ended at the best design or one as good."""
        return self.same_design == self.starting_points

    def notes(self, gap_names: Mapping[int, str] | None = None) -> list[str]:
        """What the user should know about the result, in sentences. ``gap_names`` has what to
        call the gaps, by the element in front; without it they are called by its number."""
        notes = []
        if self.light_on_detector is not None and self.improved:
            before, after = (100.0 * share for share in self.light_on_detector)
            now = f"{after:.1f} % of the light reaches the detector, and {before:.1f} % before"
            if after < before - LIGHT_LOST_PERCENT:
                now = (
                    f"Less light on the detector: {now}. The gaps were set for the sharpest spot, "
                    "which is not what gives a detector the most light: do not use them for that"
                )
            notes.append(now)
        elif self.detector_not_checked and self.improved:
            notes.append(
                "The gaps were set for the sharpest spot, not for the most light on the detector: "
                "compare the light collected before and after. For the most light, search in "
                "Optimise > A new design\u2026, which looks for the lenses too"
            )
        notes += [f"Target not met: {target.describe()}" for target in self.after.missed]
        if self.after.task.met and self.after.missed:
            notes.append(
                "Of the designs found that are nearest to the targets, this one has the best light"
            )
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
                f"{_gap_list(self.unsettled_gaps, gap_names)}: what was asked does not settle them"
            )
        if self.starting_points > 1 and not self.starts_agree:
            notes.append(
                f"Of {self.starting_points} searches from different gaps, {self.same_design} ended at "
                "a design as good as this: there may be a better one that none of them found"
            )
        if self.scanner_not_imaged and self.improved:
            notes.append(
                "Where the scanned beams cross behind the lenses was not looked at, and may have moved"
            )
        if self.gaps_at_limit:
            notes.append(f"At the end of its range: {_gap_list(self.gaps_at_limit, gap_names)}")
        if self.light_note and self.improved:
            notes.append(self.light_note)
        return notes


def _gap_list(indices: tuple[int, ...], gap_names: Mapping[int, str] | None) -> str:
    """Gaps in words, e.g. "the source gap and gap 1"."""
    names = [
        gap_names[index]
        if gap_names is not None
        else "the source gap"
        if index == gaps.SOURCE_GAP_INDEX
        else f"gap {index}"
        for index in indices
    ]
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


class SearchStopped(Exception):
    """The caller asked to stop."""


@dataclass
class GapSearch:
    """One search: the trials, their ranges, and the ends reached so far."""

    trials: GapTrials
    shortest_mm: np.ndarray
    longest_mm: np.ndarray
    stop: Callable[[], bool] | None
    seen: list[Trial] = field(default_factory=list)  # those allowed that were once the best
    ends: list[Trial] = field(default_factory=list)

    def evaluate(self, gaps_mm: np.ndarray) -> Trial | None:
        """A trial, unless the caller has asked to stop."""
        if self.stop is not None and self.stop():
            raise SearchStopped
        trial = self.trials.evaluate(gaps_mm)
        if trial is not None and trial.allowed:
            if not self.seen or best_of([self.seen[-1].order, trial.order]) == 1:
                self.seen.append(trial)
        return trial

    def run(self, start_mm: np.ndarray, aims: Aims) -> Trial | None:
        """Search downhill from one starting point; the best allowed trial met, or None."""
        lowest, best = math.inf, None

        def look(gaps_mm: np.ndarray) -> Place | None:
            nonlocal lowest, best
            trial = self.evaluate(gaps_mm)
            place = None if trial is None else trial.place(aims)
            if trial is None or place is None:
                return None
            if trial.allowed:
                if place.height < lowest:
                    lowest, best = place.height, trial
            elif (trial.limits_mm <= 0.0).all():
                return None  # it loses light in a way that no rim shows
            return place

        descend(look, start_mm, self.shortest_mm, self.longest_mm)
        return best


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
    design = design_fingerprint(state)
    state = copy.deepcopy(replace(state, imported_from=None))  # it may be changed meanwhile
    report = progress if progress is not None else lambda _fraction, _text: None
    report(0.0, "Checking the design as it is")
    before = check_design(state, request)
    current = np.array([current_gap_mm(state, index) for index in request.gap_indices])
    shortest, longest = gap_ranges_mm(state, request)
    trials = GapTrials(state, request, before.glass_foci)
    search = GapSearch(trials, shortest, longest, stop)
    stopped = False
    try:
        starting_points = search_everywhere(search, current, report)
    except SearchStopped:
        starting_points, stopped = len(search.ends), True
    if not search.ends and not search.seen and not stopped:
        raise ValueError("Too little light gets through to measure, with any gaps that were tried")

    report(0.95, "Checking the best designs in full")
    chosen, after = _best_checked(checked_in_full(state, request, current, before, search, stopped))
    same, unsettled = _agreement(search.ends, chosen)
    at_limit = np.minimum(chosen - shortest, longest - chosen) < AT_BOUND_TOLERANCE_MM
    light = _light_on_detector(state, request, chosen)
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
        design=design,
        scanner_not_imaged=request.goal == COLLIMATE and has_scanners(state),
        light_note=held_cone_note(state),
        light_on_detector=light,
        detector_not_checked=collects_light(state) and light is None,
    )


def _light_on_detector(
    state: OpticalState, request: DesignRequest, gaps_mm: np.ndarray
) -> tuple[float, float] | None:
    """The share of a light guide's light that reaches the detector, with the gaps as they are and with
    these (#611: the sharpest spot can halve it); None if there is no guide and detector, or it
    cannot be worked out. A tissue phantom's takes too long to do here."""
    if not collects_light(state) or state.light_guide is None:
        return None
    changed = copy.deepcopy(state)
    set_design_gaps(changed, request, gaps_mm)
    found = [compute_collection(each) for each in (state, changed)]
    if any(each.unavailable_reason for each in found):
        return None
    before, after = (float(each.delivered) for each in found)
    return before, after


def checked_in_full(
    state: OpticalState,
    request: DesignRequest,
    current: np.ndarray,
    before: DesignCheck,
    search: GapSearch,
    stopped: bool,
) -> list[tuple[np.ndarray, DesignCheck]]:
    """The gaps and the full check of the bench as it is, and of the best designs found that keep
    its limits.

    The quick trials and the full check are to agree, but where a beam is cut they measure it by
    other rays. So if none of the best ends does the task, or comes as near to the targets, as the
    search said the best does, more designs are checked: the other ends, and then those that
    were the best before them, the latest first.
    """
    checked = [(current, before)]
    ranked = _ranked(search, stopped)
    if not ranked:
        return checked
    said = ranked[0].order
    first = min(len(_different(ranked)), ENDS_CHECKED)
    candidates = _different([*ranked, *reversed(search.seen[-MOST_CHECKED:])])[:MOST_CHECKED]
    for number, candidate in enumerate(candidates):
        if number >= first and any(_does_as_said(check, said) for _gaps, check in checked):
            break
        applied = copy.deepcopy(state)
        set_design_gaps(applied, request, candidate.gaps_mm)
        check = check_design(applied, request)
        if check.keeps_limits_of(before):
            checked.append((candidate.gaps_mm, check))
    return checked


def _does_as_said(check: DesignCheck, said: tuple[float, float, float]) -> bool:
    """True if a design does the task by the full check, and comes as near to the targets, as an
    ``order`` from the quick trials has it."""
    return (check.task.met or said[0] > 0.0) and as_near(check.order[1], said[1])


def _best_checked(checked: list[tuple[np.ndarray, DesignCheck]]) -> tuple[np.ndarray, DesignCheck]:
    """The best of the designs checked in full, the first of which is the bench as it is.

    Of others that are as good, it is the one that lets the most light through, and of these the
    nearest to the bench as it is. For one gap the light counts before the quality, as in
    ``gap_optimisation``: a rim that cuts a beam down makes its spot or its angle small, which is no
    merit. No target may be lost by it.
    """
    current, before = checked[0]
    if current.size == 1:
        checked = _with_most_light(checked)
    best = checked[best_of([check.order for _gaps, check in checked])]
    if best[1] is before:
        return best
    nearest = min(check.order[1] for _gaps, check in checked if check.order[0] <= best[1].order[0])
    as_good = [
        each
        for each in checked
        if each[1] is not before
        and each[1].order[0] <= best[1].order[0]
        and as_near(each[1].order[1], nearest)
        and equally_good(each[1].quality, best[1].quality)
    ]
    return min(
        as_good,
        key=lambda each: (-sum(each[1].rays_through), float(np.abs(each[0] - current).sum())),
    )


def _with_most_light(
    checked: list[tuple[np.ndarray, DesignCheck]],
) -> list[tuple[np.ndarray, DesignCheck]]:
    """For one gap: of the designs checked in full that do as well by the task and the targets as
    any, those that let the most light through, if that is more than the bench as it is does."""
    before = checked[0][1]
    does_task = any(check.task.met for _gaps, check in checked)
    left = [each for each in checked if each[1].task.met or not does_task]
    nearest = min(check.order[1] for _gaps, check in left)
    left = [each for each in left if as_near(each[1].order[1], nearest)]
    most = max(sum(check.rays_through) for _gaps, check in left)
    if most <= sum(before.rays_through):
        return checked
    return [each for each in left if sum(each[1].rays_through) == most]


def search_everywhere(search: GapSearch, current: np.ndarray, report: Progress) -> int:
    """Search from every starting point, and again from the designs nearest to the targets if these
    cannot be met. Fills ``search.ends``, and returns how many starting points they come from."""
    first = search.evaluate(current)
    # No light may be lost that gets through now. For one gap, and where nothing can be measured
    # now, it is as in ``gap_optimisation``: of the most light any trial lets through, none may.
    as_for_one_gap = current.size == 1 or first is None or not math.isfinite(first.quality)
    if first is not None and not as_for_one_gap:
        search.trials.require_light(first)
        first = search.evaluate(current)
    tried = [first]
    samples = _samples(search, current)
    solved = _first_order_samples(search, current)
    samples += solved
    for number, gaps_mm in enumerate(samples):
        tried.append(search.evaluate(gaps_mm))
        report(0.3 * number / len(samples), "Looking for starting points")
    measured = [trial for trial in tried if trial is not None and math.isfinite(trial.quality)]
    if as_for_one_gap and measured:
        search.trials.require_light(max(measured, key=lambda trial: float(trial.light.sum())))
        search.seen.clear()  # they may have lost light
        again = [search.evaluate(trial.gaps_mm) for trial in measured]
        measured = [trial for trial in again if trial is not None]

    starts = _starting_points(search, measured, current, Aims(), solved)
    for number, start_mm in enumerate(starts):
        report(0.3 + 0.5 * number / len(starts), f"Searching from starting point {number + 1}")
        end = search.run(start_mm, Aims())
        if end is not None:
            search.ends.append(end)
        count = number + 1
        if count == ENOUGH_ENDS == len(search.ends) == len(_as_good(search.ends)):
            if search.ends[0].order[:2] == (0.0, 0.0):  # else more are tried to meet the targets
                break
    if not any(end.order[0] == 0.0 for end in search.ends):
        # The task cannot be done: the best light is the nearest to doing it.
        light_only = Aims(light_only=True)
        starts = _starting_points(search, measured, current, light_only)
        for number, start_mm in enumerate(starts):
            report(0.8 + 0.15 * number / len(starts), "Looking for the best light")
            end = search.run(start_mm, light_only)
            if end is not None:
                search.ends.append(end)
        return count + len(starts)
    _improve_nearest(search, report)
    return count


def _improve_nearest(search: GapSearch, report: Progress) -> None:
    """If the task can be done but not with all the targets, look for the best light among the designs
    ``as_near`` to them as the nearest end; the ends that are become what is found from them."""
    doing_it = [end for end in search.ends if end.order[0] == 0.0]
    if not doing_it or min(end.order[1] for end in doing_it) == 0.0:
        return
    nearest = min(end.order[1] for end in doing_it)
    aims = Aims(missed_by=nearest + FREE_TOLERANCE * (still_near(nearest) - nearest))
    near = [end for end in doing_it if as_near(end.order[1], nearest)]
    for number, end in enumerate(_different(near)):
        report(0.8 + 0.15 * number / len(near), "Looking for the best light near the targets")
        better = search.run(end.gaps_mm, aims)
        if better is not None:
            search.ends = [better if same_design(each, end) else each for each in search.ends]


def _samples(search: GapSearch, current: np.ndarray) -> list[np.ndarray]:
    """Lengths to choose the starting points from: evenly spread for one gap; for more, at random
    but with every part of each gap's range visited, half of them more closely among the short
    gaps."""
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


def _first_order_samples(search: GapSearch, current: np.ndarray) -> list[np.ndarray]:
    """As many lengths that do the task, and have the magnification asked for if that can be, to
    first order (``first_order_gaps``); none for one gap, whose whole range is looked at."""
    if current.size == 1:
        return []
    count = SAMPLES_PER_GAP * current.size
    generator = np.random.default_rng(SAMPLE_SEED)
    return first_order_gaps(search.trials, search.shortest_mm, search.longest_mm, count, generator)


def _starting_points(
    search: GapSearch,
    tried: list[Trial],
    current: np.ndarray,
    aims: Aims,
    solved: Sequence[np.ndarray] = (),
) -> list[np.ndarray]:
    """The bench as it is and the best of what was tried, each unlike those before it. Every other
    one is the best of those ``solved`` to first order: they may break a limit by a little, and rank
    low for it, and yet be the only ones near a design that meets the targets."""
    starts = [np.clip(current, search.shortest_mm, search.longest_mm)]
    in_order = best_first(tried, aims)
    if current.size == 1 and in_order:
        starts.append(in_order[0])  # the valley that one gap's own optimisation takes
    solutions = {gaps_mm.tobytes() for gaps_mm in solved}
    from_solved = [gaps_mm for gaps_mm in in_order if gaps_mm.tobytes() in solutions]
    queues = [iter(from_solved), iter(in_order)]
    while queues and len(starts) < STARTING_POINTS:
        queue = queues.pop(0)
        for gaps_mm in queue:
            if all(unlike(gaps_mm, other) for other in starts):
                starts.append(gaps_mm)
                queues.append(queue)
                break
    return starts


def best_first(tried: list[Trial], aims: Aims) -> list[np.ndarray]:
    """The gaps of the trials that a search can start from, the most promising first."""
    heights = [(trial.height(aims), number) for number, trial in enumerate(tried)]
    return [tried[number].gaps_mm for height, number in sorted(heights) if math.isfinite(height)]


def unlike(first_mm: np.ndarray, second_mm: np.ndarray) -> bool:
    """True if two sets of lengths differ enough to be starting points both."""
    share = np.abs(first_mm - second_mm) / (first_mm + second_mm + 10.0)
    return bool(share.max() > UNLIKE_FRACTION)


def _ranked(search: GapSearch, stopped: bool) -> list[Trial]:
    """The ends (and the best trial of a search that was stopped), best first."""
    left = list(search.ends)
    if stopped and search.seen:
        left.append(search.seen[-1])
    ranked = []
    while left:
        ranked.append(left.pop(best_of([trial.order for trial in left])))
    return ranked


def equally_good(quality: float, best: float) -> bool:
    """True if two designs' qualities hardly differ."""
    return quality - best <= SAME_QUALITY + SAME_QUALITY_FRACTION * best


def same_design(first: Trial, second: Trial) -> bool:
    return bool(np.abs(first.gaps_mm - second.gaps_mm).max() <= SAME_GAPS_MM)


def _different(candidates: list[Trial]) -> list[Trial]:
    """The candidates without those that are the same design as an earlier one."""
    kept: list[Trial] = []
    for trial in candidates:
        if not any(same_design(trial, other) for other in kept):
            kept.append(trial)
    return kept


def _as_good(ends: list[Trial]) -> list[Trial]:
    """The ends that are as good as the best of them, itself included."""
    if not ends:
        return []
    best = ends[best_of([end.order for end in ends])]
    return [
        end
        for end in ends
        if end.order[0] <= best.order[0]
        and as_near(end.order[1], best.order[1])
        and equally_good(end.quality, best.quality)
    ]


def _agreement(ends: list[Trial], chosen: np.ndarray) -> tuple[int, np.ndarray]:
    """How many starting points ended at the design chosen or one as good, and which gaps (a mask)
    differ among these."""
    unsettled = np.zeros(chosen.size, dtype=bool)
    best = _as_good(ends)
    if not any(np.abs(end.gaps_mm - chosen).max() <= SAME_GAPS_MM for end in best):
        return 0, unsettled  # the bench as it is was better, or it was stopped
    for end in best:
        unsettled |= np.abs(end.gaps_mm - chosen) > SAME_GAPS_MM
    return len(best), unsettled


# -------------------------------------------------------------------------- applying


def _front_id(state: OpticalState, index: int) -> str:
    """``GapChange.front_id`` of a gap."""
    return "" if index == gaps.SOURCE_GAP_INDEX else state.elements[index].element_id


def set_design_gaps(state: OpticalState, request: DesignRequest, gaps_mm: np.ndarray) -> None:
    """Set the gaps; a collimated output then has its image plane (and perhaps the source plane)
    put where one gap's optimisation puts it."""
    set_gaps(state, request, gaps_mm)
    if request.goal == COLLIMATE:
        place_planes_for_collimated_output(
            state, source_gap_was_set=gaps.SOURCE_GAP_INDEX in request.gap_indices
        )


def apply_optimised_gaps(
    state: OpticalState, request: DesignRequest, changes: Sequence[GapChange], design: str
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
    design : str
        The result's ``design``.

    Raises
    ------
    ValueError
        If anything the result depends on has changed since (``design_fingerprint``: a lens, a
        field, a gap, a medium, a mirror, the stop, ...), or a gap cannot be set, as it has been
        locked since.
    """
    if design != design_fingerprint(state):
        raise ValueError("The design has changed since these gaps were found: optimise it again")
    if all(change.after_mm == change.before_mm for change in changes):
        return
    ordered = sorted(changes, key=lambda change: change.element_index)
    request = replace(request, gap_indices=tuple(change.element_index for change in ordered))
    request = checked_request(state, request)
    gaps_mm = np.array([change.after_mm for change in ordered])
    set_design_gaps(copy.deepcopy(state), request, gaps_mm)  # raises here if it cannot be done
    set_design_gaps(state, request, gaps_mm)
