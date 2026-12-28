"""The search for the best combinations of catalogue lenses with a given focal length (#593).

The engine under the recipes that choose lenses (a tube lens now, ``tube_lens_search``; a scan
lens next). It works on arrays of combinations with the fast code of ``fast_trace``, and knows
nothing of RayCrafter's bench: the recipe turns what it finds into designs and checks them.

**What is searched** (measured for tube lenses, #593):

- one lens: every lens of the focal length is traced;
- two lenses: every pair in every orientation, their gap set by the focal length, has its third-order
  aberrations summed; the best ``TRACED_PAIRS`` sums are traced;
- three lenses: every triple in every orientation, the first gap on a grid
  (``SearchTask.first_gap_shares``) and the second set by the focal length, has its third-order
  aberrations summed; the best ``TRACED_TRIPLES`` sums are traced.

Then the first gap of the best triples (``REFINED``) is moved with real rays (``refine``).
``Coverage`` says how much was looked at, and whether the search was stopped before the end.

**The focal length is held at the value asked for** wherever a gap can reach it (``complete``,
``reach``). The tolerance is for the rest: one lens has no gap to set, and some pairs and triples
have another focal length even with their lenses as close as they go. A slower beam is easier, so
if the tolerance were free to use, every design would end at its long end (measured, #593).

**For another recipe.** ``SearchTask`` holds what a combination must do. A subclass changes where
the pupil is (``pupil_distances``: a scan lens puts its mirror where the lens is telecentric) and
adds what else counts (``penalty``). ``complete``, ``sums``, ``trace`` and ``refine`` take any
number of lenses; only the lists of all pairs and all triples are for two and three.

It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace

import numpy as np

from raycrafter.core import fast_trace
from raycrafter.core.fast_trace import Light, Sums, Traced
from raycrafter.core.oriented_lenses import OrientedLenses
from raycrafter.core.search_limits import TaskLimits, each_place

Progress = Callable[[float, str], None]
Stop = Callable[[], bool]

# The best third-order sums of pairs that are traced. Measured by tracing every pair (#593): of the 400
# scan lenses that go on, the deepest stood at place PLACE among the sums, those of the ten best at DEEP
TRACED_PAIRS = 10_000
# Pairs are ranked with light a little further over a rim than triples: they are few
RIM_USE_OF_PAIRS = 1.2
TRACED_TRIPLES = 20_000  # the best third-order sums that are traced
# How many of the best go on, by number of lenses (0: all): of triples, to have the first gap
# moved. A pair's one gap is set by the focal length already.
REFINED = {1: 0, 2: 600, 3: 1500}
REFINE_ROUNDS = 36
FIRST_STEP_SHARE = 0.04  # of the focal length: the first step of a gap that is moved
RIM_USE_BY_SUMS = 1.05  # paraxial rays may say a little over 1 and real rays still pass
ROWS_AT_A_TIME = 150_000  # combinations held at once, which bounds the memory
# For three lenses, where the first gap starts, as shares of the focal length (0: the smallest
# gap the two lenses allow). The gaps of the best are then moved freely.
FIRST_GAP_SHARES = (0.0, 0.04, 0.125, 0.25, 0.45, 0.65)
NOT_ALLOWED = 99.0  # added to the merit of a combination that breaks a limit
# Added while gaps are moved, to the merit of one whose focal length is within its tolerance but
# not the one asked for: any gap that gives the right one is better
FOCAL_LENGTH_OFF = 40.0
SAME_FOCAL_LENGTH = 1e-6  # focal lengths this near one another, as a share, are the same


@dataclass
class SearchTask:
    """What a combination of lenses must do, and how it is judged.

    Attributes
    ----------
    lenses : OrientedLenses
        The lenses to choose from, at ``light``'s wavelengths.
    light : Light
        The beam, its field and wavelengths.
    focal_length_mm : float
        Of the combination, at the middle wavelength.
    focal_tolerance : float
        How far from it a combination may be, as a share (0.01 is 1 %), where no gap gives the
        focal length itself.
    pupil_distance_mm : float
        From the pupil to the first vertex.
    longest_mm : float
        The greatest length from the first vertex to the image.
    least_room_behind_mm : float
        The least distance from the last vertex to the image.
    clearance_mm : float
        The least air between two lenses, on the axis and at the rim.
    first_gap_shares : tuple of float
        For three lenses, the first gap's grid as shares of the focal length; 0 is the
        smallest gap the two lenses allow.
    limits : TaskLimits or None
        A space that stays empty and a limit on pulse stretching (``search_limits``), held by
        ``smallest_gap`` and ``allowed``.
    """

    lenses: OrientedLenses
    light: Light
    focal_length_mm: float
    focal_tolerance: float
    pupil_distance_mm: float
    longest_mm: float
    least_room_behind_mm: float
    clearance_mm: float = 1.0
    first_gap_shares: tuple[float, ...] = FIRST_GAP_SHARES
    limits: TaskLimits | None = None

    def pupil_distances(self, combination: np.ndarray, gaps_mm: np.ndarray) -> np.ndarray:
        """Where the pupil is for each combination, in front of the first vertex. Here it is
        where the request puts it; a recipe that may choose it overrides this."""
        return np.full(len(combination), float(self.pupil_distance_mm))

    def penalty(
        self, combination: np.ndarray, gaps_mm: np.ndarray, pupil_distance_mm: np.ndarray
    ) -> np.ndarray:
        """What is added to the merit (in waves) for what else a combination should do. Nothing
        here; a recipe with more targets (telecentricity) overrides this."""
        return np.zeros(len(combination))

    def smallest_gap(self, front: np.ndarray, back: np.ndarray, place: int) -> np.ndarray:
        """The smallest vertex gap [n] between lenses ``front`` and ``back``, as gap ``place``."""
        smallest = fast_trace.smallest_gaps(self.lenses, front, back, self.clearance_mm)
        if self.limits is None:
            return smallest
        return np.maximum(smallest, self.limits.least_gaps(self.lenses, front, back, place))

    def smallest_gaps(self, combination: np.ndarray) -> np.ndarray:
        """The smallest vertex gap [n, k - 1] between each two lenses that follow each other."""
        gaps = [
            self.smallest_gap(combination[:, place], combination[:, place + 1], place)
            for place in range(combination.shape[1] - 1)
        ]
        return np.stack(gaps, axis=1) if gaps else np.zeros((len(combination), 0))

    def allowed(self, combination: np.ndarray, gaps_mm: np.ndarray) -> np.ndarray:
        """True where a combination with these gaps has the focal length within its tolerance,
        the room behind the last lens, no more than the greatest length (to first order), and
        what ``limits`` asks."""
        focal, back_focal = fast_trace.focal_and_back_focal_length(
            self.lenses, combination, gaps_mm, self.light.reference
        )
        length = self.lenses.length[combination].sum(axis=1) + gaps_mm.sum(axis=1) + back_focal
        with np.errstate(invalid="ignore"):
            allowed = (
                (
                    np.abs(focal - self.focal_length_mm)
                    <= self.focal_tolerance * self.focal_length_mm
                )
                & (back_focal >= self.least_room_behind_mm)
                & (length <= self.longest_mm)
            )
        if self.limits is not None:
            allowed &= self.limits.allows(self.lenses, combination, gaps_mm, back_focal)
        return allowed

    def complete(
        self,
        combination: np.ndarray,
        gaps_mm: np.ndarray,
        focal_length_mm: np.ndarray | float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Set each combination's last gap for the focal length (the others as given, but none
        under the smallest), and say which are then allowed. Where that would need a last gap
        under the smallest, it is the smallest, and the focal length is another one: allowed if
        it is within the tolerance (``has_focal_length`` and ``reach`` tell and mend that).

        Returns
        -------
        allowed : ndarray [n] of bool
        gaps_mm : ndarray [n, k - 1]
        """
        lens_count = combination.shape[1]
        if lens_count == 1:
            return self.allowed(combination, gaps_mm), gaps_mm
        smallest = self.smallest_gaps(combination)
        gaps_mm = np.maximum(gaps_mm, smallest)
        reference = self.light.reference
        front = fast_trace.front_matrix(self.lenses, combination, gaps_mm, reference)
        last = self.lenses.matrices[combination[:, -1], reference]
        wanted = self.focal_length_mm if focal_length_mm is None else focal_length_mm
        last_gap = fast_trace.last_gap_for_focal_length(front, last, wanted)
        last_gap = np.where(np.isfinite(last_gap), last_gap, -1.0)
        gaps_mm[:, -1] = np.maximum(last_gap, smallest[:, -1])
        return self.allowed(combination, gaps_mm), gaps_mm

    def has_focal_length(self, combination: np.ndarray, gaps_mm: np.ndarray) -> np.ndarray:
        """True where a combination has the focal length asked for, not one near it."""
        focal, _ = fast_trace.focal_and_back_focal_length(
            self.lenses, combination, gaps_mm, self.light.reference
        )
        return np.abs(focal / self.focal_length_mm - 1.0) <= SAME_FOCAL_LENGTH

    def reach(self, combination: np.ndarray, gaps_mm: np.ndarray) -> np.ndarray:
        """The gaps [n, k - 1] that give each combination the focal length asked for, where any
        allowed ones do; the given gaps where they do already, or where none was found.

        Tried in turn, each with the last gap set by the focal length: every other gap at the
        steps of ``first_gap_shares``; then, with the last gap at its smallest, every other gap
        set by the focal length instead. Of those that do, the nearest to the gaps given.
        """
        gaps_mm = gaps_mm.copy()
        lens_count = combination.shape[1]
        off = np.where(~self.has_focal_length(combination, gaps_mm))[0]
        if lens_count < 3 or not len(off):  # the one gap of a pair is set already
            return gaps_mm
        some, given = combination[off], gaps_mm[off]
        smallest = self.smallest_gaps(some)
        nearest = np.full(len(off), np.inf)
        found = given.copy()
        for place in range(lens_count - 2):
            tries = []
            for share in self.first_gap_shares:
                trial = given.copy()
                trial[:, place] = share * self.focal_length_mm
                tries.append(trial)
            trial = given.copy()
            trial[:, -1] = smallest[:, -1]
            trial[:, place] = self.gap_for_focal_length(some, trial, place)
            fits = trial[:, place] >= smallest[:, place]
            tries.append(np.where(fits[:, None], trial, given))
            for trial in tries:
                allowed, trial = self.complete(some, trial)
                change = np.abs(trial - given).sum(axis=1)
                better = allowed & self.has_focal_length(some, trial) & (change < nearest)
                found[better], nearest[better] = trial[better], change[better]
        gaps_mm[off] = found
        return gaps_mm

    def gap_for_focal_length(
        self, combination: np.ndarray, gaps_mm: np.ndarray, place: int
    ) -> np.ndarray:
        """The gap behind lens ``place`` that gives the focal length, the others as given; -1
        where none does."""
        reference = self.light.reference
        in_front = fast_trace.whole_matrix(
            self.lenses, combination[:, : place + 1], gaps_mm[:, :place], reference
        )
        behind = fast_trace.whole_matrix(
            self.lenses, combination[:, place + 1 :], gaps_mm[:, place + 1 :], reference
        )
        gap = fast_trace.last_gap_for_focal_length(in_front, behind, self.focal_length_mm)
        return np.where(np.isfinite(gap), gap, -1.0)

    def sums(self, combination: np.ndarray, gaps_mm: np.ndarray) -> Sums:
        """The third-order sums of each combination, with ``penalty`` added to the merit."""
        pupil = self.pupil_distances(combination, gaps_mm)
        sums = fast_trace.third_order(self.lenses, combination, gaps_mm, pupil, self.light)
        sums.merit = sums.merit + self.penalty(combination, gaps_mm, pupil)
        return sums

    def trace(self, combination: np.ndarray, gaps_mm: np.ndarray) -> tuple[Traced, np.ndarray]:
        """Real rays through each combination, and its merit: ``NOT_ALLOWED`` or more where
        light is at a rim or rays are lost, else the wavefront merit plus ``penalty``."""
        pupil = self.pupil_distances(combination, gaps_mm)
        traced = fast_trace.trace(self.lenses, combination, gaps_mm, pupil, self.light)
        merit = traced.merit + self.penalty(combination, gaps_mm, pupil)
        merit = np.where(traced.rim_use > 1.0, NOT_ALLOWED + np.minimum(merit, NOT_ALLOWED), merit)
        return traced, merit


@dataclass
class Found:
    """The best combinations of one number of lenses, best first, each set of lenses once.

    Attributes
    ----------
    combination : ndarray [m, k] of int
        Indices into ``SearchTask.lenses``, front to back.
    gaps_mm : ndarray [m, k - 1]
        Vertex gaps.
    merit : ndarray [m]
        By real rays (``fast_trace``), in waves.
    focus_mm : ndarray [m]
        The image plane behind the last vertex.
    rms_waves : ndarray [m, fields, wavelengths]
    spherical_sizes_waves : ndarray [m]
        ``fast_trace.Sums.spherical_sizes_waves`` at these gaps.
    """

    combination: np.ndarray
    gaps_mm: np.ndarray
    merit: np.ndarray
    focus_mm: np.ndarray
    rms_waves: np.ndarray
    spherical_sizes_waves: np.ndarray

    def __len__(self) -> int:
        return len(self.combination)


@dataclass
class Coverage:
    """How much of one number of lenses was searched.

    Attributes
    ----------
    lens_count : int
    lenses : int
        The lenses to choose from, each way round counted.
    combinations : int
        All there are: every choice of lenses in every orientation and order.
    looked_at : int
        Of those, how many were put through first-order optics (three lenses at each first gap
        of the grid). Fewer than ``combinations`` only if the search was stopped.
    allowed : int
        Those with the focal length, the room behind and the length (a triple once for each
        first gap at which it has them).
    summed, traced, refined : int
        How many had their third-order aberrations summed, were traced with real rays, and had
        their gaps moved with real rays.
    finished : bool
        False if the search was stopped before this number of lenses was done.
    """

    lens_count: int
    lenses: int
    combinations: int
    looked_at: int = 0
    allowed: int = 0
    summed: int = 0
    traced: int = 0
    refined: int = 0
    finished: bool = True


@dataclass
class _Candidates:
    """Combinations with their gaps and a score, gathered in parts."""

    combination: list = field(default_factory=list)
    gaps_mm: list = field(default_factory=list)
    score: list = field(default_factory=list)

    def add(self, combination: np.ndarray, gaps_mm: np.ndarray, score: np.ndarray) -> None:
        self.combination.append(combination)
        self.gaps_mm.append(gaps_mm)
        self.score.append(score)

    def best(self, count: int, lens_count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The ``count`` with the lowest score, lowest first."""
        if not self.combination:
            return np.zeros((0, lens_count), dtype=int), np.zeros((0, lens_count - 1)), np.zeros(0)
        combination = np.concatenate(self.combination)
        gaps_mm = np.concatenate(self.gaps_mm)
        score = np.concatenate(self.score)
        order = np.argsort(score, kind="stable")[:count]
        return combination[order], gaps_mm[order], score[order]

    def only_best(self, count: int) -> _Candidates:
        """These with only the ``count`` lowest scores kept."""
        lens_count = self.combination[0].shape[1]
        return _Candidates(*([part] for part in self.best(count, lens_count)))


def _never() -> bool:
    return False


def refine(
    task: SearchTask,
    combination: np.ndarray,
    gaps_mm: np.ndarray,
    rounds: int = REFINE_ROUNDS,
    stop: Stop = _never,
) -> tuple[np.ndarray, np.ndarray, Traced]:
    """Move the gaps of each combination for the best merit by real rays, at the focal length.

    A pattern search, all combinations at once, on every gap but the last, which follows from the
    focal length (with one or two lenses there is nothing to move). A step that helped grows, one
    that did not shrinks. A combination keeps a focal length that is only within the tolerance if
    no gap was found that gives the one asked for (``SearchTask.reach``).

    Returns
    -------
    merit : ndarray [n]
        ``NOT_ALLOWED`` or more where no allowed setting was found.
    gaps_mm : ndarray [n, k - 1]
    traced : Traced
        At those gaps.
    """
    count, lens_count = combination.shape

    def cost(front_gaps: np.ndarray) -> tuple[np.ndarray, np.ndarray, Traced]:
        gaps = np.concatenate([front_gaps, np.zeros((count, 1))], axis=1)
        allowed, gaps = task.complete(combination, gaps)
        traced, merit = task.trace(combination, gaps)
        off = ~task.has_focal_length(combination, gaps)
        merit = np.where(off, FOCAL_LENGTH_OFF + np.minimum(merit, NOT_ALLOWED), merit)
        return np.where(allowed, merit, NOT_ALLOWED + np.minimum(merit, NOT_ALLOWED)), gaps, traced

    if lens_count <= 2:
        traced, merit = task.trace(combination, gaps_mm)
        return merit, gaps_mm, traced
    merit, gaps, traced = cost(gaps_mm[:, :-1])

    def take(better: np.ndarray, others: tuple[np.ndarray, np.ndarray, Traced]) -> None:
        merit[better], gaps[better] = others[0][better], others[1][better]
        for name in ("rms_waves", "focus_mm", "rim_use"):
            getattr(traced, name)[better] = getattr(others[2], name)[better]

    reached = cost(task.reach(combination, gaps_mm)[:, :-1])
    take(reached[0] < merit, reached)  # not where light is at a rim there
    front_gaps = gaps[:, :-1].copy()
    steps = np.full(front_gaps.shape, FIRST_STEP_SHARE * task.focal_length_mm)
    for _ in range(rounds):
        if stop():
            break
        for column in range(front_gaps.shape[1]):
            helped = np.zeros(count, dtype=bool)
            for sign in (1.0, -1.0):
                trial = front_gaps.copy()
                trial[:, column] += sign * steps[:, column]
                tried = cost(trial)
                better = tried[0] < merit - 1e-7
                take(better, tried)
                front_gaps[better] = gaps[better, :-1]
                helped |= better
            steps[:, column] = np.where(helped, steps[:, column] * 1.3, steps[:, column] * 0.45)
    off = (merit >= FOCAL_LENGTH_OFF) & (merit < NOT_ALLOWED)
    return np.where(off, merit - FOCAL_LENGTH_OFF, merit), gaps, traced


def _all_single(task: SearchTask, coverage: Coverage) -> _Candidates:
    """Every lens on its own that has the focal length, traced."""
    combination = np.arange(len(task.lenses))[:, None]
    gaps_mm = np.zeros((len(combination), 0))
    allowed, gaps_mm = task.complete(combination, gaps_mm)
    coverage.looked_at = len(combination)
    coverage.allowed = int(allowed.sum())
    combination, gaps_mm = combination[allowed], gaps_mm[allowed]
    _, merit = task.trace(combination, gaps_mm)
    coverage.traced = len(combination)
    found = _Candidates()
    found.add(combination, gaps_mm, merit)
    return found


def _all_pairs(task: SearchTask, coverage: Coverage, progress: Progress, stop: Stop) -> _Candidates:
    """Every pair, its gap set by the focal length: the third-order sums of the allowed ones, then
    real rays through the best."""
    count = len(task.lenses)
    everyone = np.arange(count)
    by_sums = _Candidates()
    block = max(1, ROWS_AT_A_TIME // max(count, 1))
    for start in range(0, count, block):
        if stop():
            coverage.finished = False
            break
        first = np.repeat(everyone[start : start + block], count)
        combination = np.stack([first, np.tile(everyone, len(first) // count)], axis=1)
        allowed, gaps_mm = task.complete(combination, np.zeros((len(combination), 1)))
        coverage.looked_at += len(combination)
        coverage.allowed += int(allowed.sum())
        combination, gaps_mm = combination[allowed], gaps_mm[allowed]
        sums = task.sums(combination, gaps_mm)
        coverage.summed += len(combination)
        score = np.where(sums.rim_use < RIM_USE_OF_PAIRS, sums.merit, NOT_ALLOWED)
        by_sums.add(combination, gaps_mm, score)
        by_sums = by_sums.only_best(TRACED_PAIRS)
        progress(
            0.5 * min(1.0, (start + block) / count), "Two lenses: third-order sums of every pair"
        )
    progress(0.5, "Two lenses: tracing the best sums")
    combination, gaps_mm, score = by_sums.best(TRACED_PAIRS, 2)
    usable = score < NOT_ALLOWED
    combination, gaps_mm = combination[usable], gaps_mm[usable]
    _, merit = task.trace(combination, gaps_mm)
    coverage.traced = len(combination)
    found = _Candidates()
    found.add(combination, gaps_mm, merit)
    return found


def _all_triples(
    task: SearchTask, coverage: Coverage, progress: Progress, stop: Stop
) -> _Candidates:
    """Every triple, the first gap on a grid and the second set by the focal length: the
    third-order sums of all that are allowed, then real rays through the best."""
    count = len(task.lenses)
    everyone = np.arange(count)
    shares = np.asarray(task.first_gap_shares)
    grid_mm = shares * task.focal_length_mm
    by_sums = _Candidates()
    seconds_at_a_time = max(1, ROWS_AT_A_TIME // max(count * len(shares), 1))
    for first in range(count):
        if stop():
            coverage.finished = False
            break
        kept = _Candidates()
        for start in range(0, count, seconds_at_a_time):
            second, third, place = (
                values.ravel()
                for values in np.meshgrid(
                    everyone[start : start + seconds_at_a_time],
                    everyone,
                    np.arange(len(shares)),
                    indexing="ij",
                )
            )
            combination = np.stack([np.full(len(second), first), second, third], axis=1)
            closest = task.smallest_gap(combination[:, 0], second, 0)
            first_gap = np.where(shares[place] == 0.0, closest, grid_mm[place])
            # A grid value under the smallest gap would repeat the smallest gap's triple
            fits = (shares[place] == 0.0) | (first_gap > closest)
            combination, first_gap = combination[fits], first_gap[fits]
            gaps_mm = np.stack([first_gap, np.zeros(len(first_gap))], axis=1)
            allowed, gaps_mm = task.complete(combination, gaps_mm)
            coverage.allowed += int(allowed.sum())
            combination, gaps_mm = combination[allowed], gaps_mm[allowed]
            if not len(combination):
                continue
            sums = task.sums(combination, gaps_mm)
            coverage.summed += len(combination)
            score = np.where(sums.rim_use < RIM_USE_BY_SUMS, sums.merit, NOT_ALLOWED)
            kept.add(combination, gaps_mm, score)
        by_sums.add(*kept.best(TRACED_TRIPLES, 3))
        by_sums = by_sums.only_best(TRACED_TRIPLES)
        coverage.looked_at += count**2
        if first % 5 == 0:
            progress((first + 1) / count, "Three lenses: third-order sums of every triple")
    combination, gaps_mm, score = by_sums.best(TRACED_TRIPLES, 3)
    usable = score < NOT_ALLOWED
    combination, gaps_mm = combination[usable], gaps_mm[usable]
    progress(1.0, "Three lenses: tracing the best sums")
    _, merit = task.trace(combination, gaps_mm)
    coverage.traced = len(combination)
    found = _Candidates()
    found.add(combination, gaps_mm, merit)
    return found


def _each_once(
    task: SearchTask,
    combination: np.ndarray,
    gaps_mm: np.ndarray,
    merit: np.ndarray,
    traced: Traced,
) -> Found:
    """The allowed combinations, best first, each set of lenses once (it may have been reached
    from more than one first gap)."""
    order = np.argsort(merit, kind="stable")
    seen: set[tuple[int, ...]] = set()
    keep = []
    for row in order:
        if merit[row] >= NOT_ALLOWED:
            break
        key = tuple(int(lens) for lens in combination[row])
        if key not in seen:
            seen.add(key)
            keep.append(row)
    keep = np.array(keep, dtype=int)
    combination, gaps_mm = combination[keep], gaps_mm[keep]
    sizes = task.sums(combination, gaps_mm).spherical_sizes_waves if len(keep) else np.zeros(0)
    return Found(
        combination,
        gaps_mm,
        merit[keep],
        traced.focus_mm[keep],
        traced.rms_waves[keep],
        sizes,
    )


def added_coverage(coverages: list[Coverage]) -> Coverage:
    """How much was searched of one number of lenses, searched once for each gap that a space may
    be in."""
    counted = {
        name: sum(getattr(coverage, name) for coverage in coverages)
        for name in ("allowed", "summed", "traced", "refined")
    }
    return replace(
        coverages[0],
        **counted,
        looked_at=min(each.looked_at for each in coverages),
        finished=all(each.finished for each in coverages),
    )


def _merged(parts: list[tuple[Found, Coverage]]) -> tuple[Found, Coverage]:
    """The results of one search for each gap that a space may be in, as one: each combination
    once, with the gaps that are best."""
    if len(parts) == 1:
        return parts[0]
    founds, coverages = zip(*parts, strict=True)
    joined = {
        each.name: np.concatenate([getattr(found, each.name) for found in founds])
        for each in fields(Found)
    }
    order = np.argsort(joined["merit"], kind="stable")
    _, first = np.unique(joined["combination"][order], axis=0, return_index=True)
    rows = order[np.sort(first)]
    return Found(**{name: values[rows] for name, values in joined.items()}), added_coverage(
        list(coverages)
    )


def search(
    task: SearchTask,
    lens_count: int,
    progress: Progress | None = None,
    stop: Stop | None = None,
) -> tuple[Found, Coverage]:
    """The best combinations of ``lens_count`` lenses (1, 2 or 3) for a task. With a space that
    may be in either gap of three lenses, each gap is searched in turn.

    Parameters
    ----------
    task : SearchTask
        What is wanted.
    lens_count : int
        How many lenses.
    progress : callable, optional
        Called with the fraction of this number of lenses done (0 to 1) and what is being done.
    stop : callable, optional
        Asked often; once it returns True the search ends with the best of what it has looked
        at, and ``Coverage.finished`` is False.

    Raises
    ------
    ValueError
        For a number of lenses that cannot be searched.
    """
    progress = progress or (lambda fraction, text: None)
    stop = stop or _never
    tasks = each_place(task, lens_count)
    parts = []
    for number, one in enumerate(tasks):

        def tell(fraction: float, text: str, number: int = number) -> None:
            progress((number + fraction) / len(tasks), text)

        parts.append(_search(one, lens_count, tell, stop))
    return _merged(parts)


def _search(
    task: SearchTask, lens_count: int, progress: Progress, stop: Stop
) -> tuple[Found, Coverage]:
    """``search`` for a task whose free space, if any, has its one place."""
    count = len(task.lenses)
    if lens_count == 1:
        coverage = Coverage(1, count, count)
        candidates = _all_single(task, coverage)
    elif lens_count == 2:
        coverage = Coverage(2, count, count**2)
        candidates = _all_pairs(task, coverage, progress, stop)
    elif lens_count == 3:
        coverage = Coverage(3, count, count**3)
        candidates = _all_triples(task, coverage, lambda f, text: progress(0.6 * f, text), stop)
    else:
        raise ValueError("Only one, two or three lenses can be searched")
    kept = REFINED[lens_count] or count
    combination, gaps_mm, merit = candidates.best(kept, lens_count)
    if lens_count < 3 or stop():
        gaps_mm = task.reach(combination, gaps_mm)
        traced, merit = task.trace(combination, gaps_mm)
    else:
        text = "Three lenses: moving the gaps of the best"
        progress(0.6, text)
        rounds_done = [0]

        def stop_and_tell() -> bool:
            rounds_done[0] += 1
            progress(0.6 + 0.4 * rounds_done[0] / (REFINE_ROUNDS + 1), text)
            return stop()

        merit, gaps_mm, traced = refine(task, combination, gaps_mm, stop=stop_and_tell)
        coverage.refined = len(combination)
        coverage.finished = coverage.finished and not stop()
    progress(1.0, "Done")
    return _each_once(task, combination, gaps_mm, merit, traced), coverage
