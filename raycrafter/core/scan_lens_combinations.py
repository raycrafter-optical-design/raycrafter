"""The combinations of three lenses that a search for a SCAN LENS looks at (#593,
recipe C). ``lens_search`` has every pair; a scan lens needs more than that, in reasonable time:

- ``all_triples``: every triple among the lenses, on a grid of first gaps. First-order optics
  throws out most before anything is stored: a scan lens has far narrower limits than a tube
  lens (the mirror must be able to stand near the front focal point).
- ``improved_by_swaps``: a beam search. In each of the best designs, each lens in turn is
  replaced by every other; the third-order sums choose which are traced, and the best of those
  have their gaps and mirror moved. It goes on from the best until nothing new comes up.

The number of triples goes with the cube of the number of lenses, and catalogues hold many
lenses that are nearly the same (a 100 mm plano-convex of five makers and three diameters). So
the triples are formed among ``representatives`` only, and the swaps, which take every lens,
then find the best of each kind. It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core import fast_trace
from raycrafter.core.lens_search import NOT_ALLOWED, RIM_USE_BY_SUMS, Progress, Stop
from raycrafter.core.oriented_lenses import OrientedLenses
from raycrafter.core.scan_lens_task import ScanTask, polish
from raycrafter.core.work_sharing import in_order

ROWS_AT_A_TIME = 50_000  # combinations held at once, which bounds the memory
FRONTS_AT_A_TIME = 500  # of a triple, each with every last lens behind it: the same
# Where the first gap of a triple starts, as shares of the focal length (0: as close as allowed)
FIRST_GAP_SHARES = (0.0, 0.12, 0.3, 0.6)
# Two lenses count as nearly the same if nothing differs by more than this
TWIN_CURVATURE = 0.03  # of the lens's steepest curvature
TWIN_THICKNESS_MM = 1.5
TWIN_INDEX = 0.02
# Triples are formed among no more lenses than this, each way round counted, as the time goes with the
# cube. Measured by the best triples after the swaps, for 75 mm with coatings for the colours (#593):
# 374 of 585 and 472 of 761 find the same best twenty, 266 and 308 the best five to 0.0001 waves, 154
# and 169 not the best. With any coating (1319), 593 and 359 differ by 0.0004 waves
MOST_KINDS = 480
FINEST_FOR_TRIPLES = (
    3.0  # times ``TWIN_...``: lenses nearer to one another than this never count apart
)
KEPT_PER_PART = 1500
TRACED_PER_SWAP = 8  # of all lenses tried in one place of one design, those that are traced
SWAP_POLISH_ROUNDS = 8


@dataclass
class Designs:
    """Combinations of one number of lenses with their gaps, their mirror and their merit by
    real rays (``ScanTask.trace_at``), best first."""

    combination: np.ndarray  # [n, k] of int
    gaps_mm: np.ndarray  # [n, k - 1]
    mirror_mm: np.ndarray  # [n], from the mirror to the first vertex
    merit: np.ndarray  # [n]

    def __len__(self) -> int:
        return len(self.merit)

    def take(self, rows: np.ndarray) -> Designs:
        return Designs(
            self.combination[rows], self.gaps_mm[rows], self.mirror_mm[rows], self.merit[rows]
        )

    def best(self, count: int) -> Designs:
        """The ``count`` best that are allowed, each combination once."""
        order = np.argsort(self.merit, kind="stable")
        order = order[self.merit[order] < NOT_ALLOWED]
        _, first = np.unique(self.combination[order], axis=0, return_index=True)
        return self.take(order[np.sort(first)[:count]])

    def joined(self, other: Designs) -> Designs:
        return Designs(
            np.concatenate([self.combination, other.combination]),
            np.concatenate([self.gaps_mm, other.gaps_mm]),
            np.concatenate([self.mirror_mm, other.mirror_mm]),
            np.concatenate([self.merit, other.merit]),
        )


def no_designs(lens_count: int) -> Designs:
    return Designs(
        np.zeros((0, lens_count), dtype=int),
        np.zeros((0, lens_count - 1)),
        np.zeros(0),
        np.zeros(0),
    )


def twins_of(lenses: OrientedLenses, looser: float = 1.0) -> np.ndarray:
    """For each oriented lens [m], the one that stands for it: nearly the same (surfaces, glass
    and thickness within ``TWIN_...`` times ``looser``), and the widest of its kind, as that
    passes the light wherever another does."""
    count = len(lenses)
    index = lenses.indices[:, :, lenses.indices.shape[2] // 2]
    steepest = np.abs(lenses.curvatures).max(axis=1)
    left = np.ones(count, dtype=bool)
    stands_for_it = np.zeros(count, dtype=int)
    for lens in np.argsort(-lenses.outer_radius, kind="stable"):
        if not left[lens]:
            continue
        twins = left & (
            (
                np.abs(lenses.curvatures - lenses.curvatures[lens]).max(axis=1)
                <= looser * TWIN_CURVATURE * steepest[lens]
            )
            & (
                np.abs(lenses.thicknesses - lenses.thicknesses[lens]).max(axis=1)
                <= looser * TWIN_THICKNESS_MM
            )
            & (np.abs(index - index[lens]).max(axis=1) <= looser * TWIN_INDEX)
        )
        twins[lens] = True
        stands_for_it[twins] = lens
        left &= ~twins
    return stands_for_it


def representatives(lenses: OrientedLenses, looser: float = 1.0) -> np.ndarray:
    """Indices of oriented lenses such that every other is nearly the same as one of them
    (``looser``: as in ``twins_of``)."""
    return np.unique(twins_of(lenses, looser))


def few_representatives(
    lenses: OrientedLenses, looser: float = FINEST_FOR_TRIPLES, most: int = MOST_KINDS
) -> np.ndarray:
    """``representatives``, with ``looser`` raised until there are no more than ``most``."""
    pool = representatives(lenses, looser)
    while len(pool) > most:
        looser += 1.0
        pool = representatives(lenses, looser)
    return pool


def _best_sums(
    task: ScanTask, combination: np.ndarray, gaps_mm: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The allowed ones of these combinations, their gaps and their merit by the third-order
    sums (``NOT_ALLOWED`` with light at a rim)."""
    allowed, gaps_mm = task.complete(combination, gaps_mm)
    combination, gaps_mm = combination[allowed], gaps_mm[allowed]
    if not len(combination):
        return combination, gaps_mm, np.zeros(0)
    sums = task.sums(combination, gaps_mm)
    return (
        combination,
        gaps_mm,
        np.where(sums.rim_use < RIM_USE_BY_SUMS, sums.merit, NOT_ALLOWED),
    )


def pair_fronts(
    task: ScanTask, first: int, pool: np.ndarray, shares: tuple[float, ...] = FIRST_GAP_SHARES
) -> tuple[np.ndarray, np.ndarray]:
    """One lens in front with each of ``pool`` behind it, on a grid of gaps: the fronts of
    every triple that starts with it."""
    closest = task.smallest_gap(np.full(len(pool), first), pool, 0)
    fronts, gaps = [], []
    for share in shares:
        gap = closest if share == 0.0 else np.full(len(pool), share * task.focal_length_mm)
        fits = (share == 0.0) | (gap > closest)  # else it repeats the smallest gap's
        fronts.append(np.stack([np.full(int(fits.sum()), first), pool[fits]], axis=1))
        gaps.append(gap[fits, None])
    return np.concatenate(fronts), np.concatenate(gaps)


def completed_fronts(
    task: ScanTask, fronts: np.ndarray, front_gaps_mm: np.ndarray, pool: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Every front with every lens of ``pool`` behind it as the last, its gap set by the focal
    length: those that can be a scan lens to first order. All are worked out as one table, and
    only what passes becomes a combination, so this is some twenty times as fast as judging
    each combination by itself.

    Parameters
    ----------
    fronts : ndarray [m, k - 1] of int
    front_gaps_mm : ndarray [m, k - 2]
        The gaps between their lenses (at least the smallest).

    Returns
    -------
    combination : ndarray [n, k] of int, gaps_mm : ndarray [n, k - 1]
    """
    lenses, reference = task.lenses, task.light.reference
    semi, tan_field = task.light.semi_diameter_mm, np.tan(np.deg2rad(task.light.field_deg))
    nearest, furthest = task.nearest_mirror(fronts[:, 0]), task.most_mirror_distance_mm
    # The middle of the outermost beam at each lens, for the mirror at its nearest and at its
    # furthest: a lens that it misses for both, on the same side, is missed for all between
    reach = np.stack([nearest, np.maximum(nearest, furthest)])
    height, slope = reach * tan_field, np.full_like(reach, tan_field)
    passes = nearest * tan_field + semi <= lenses.clear_radius[fronts[:, 0]]
    matrix = lenses.matrices[fronts[:, 0], reference]
    for place in range(fronts.shape[1]):
        lens = fronts[:, place]
        if place:
            gap = front_gaps_mm[:, place - 1]
            height = height + gap * slope
            misses = np.abs(height).min(axis=0) + 0.5 * semi > lenses.clear_radius[lens]
            passes &= ~(misses & (height[0] * height[1] > 0.0))
            matrix = fast_trace.multiply(
                lenses.matrices[lens, reference], fast_trace.with_gap(matrix, gap)
            )
        a, b, c, d = lenses.matrices[lens, reference].T
        height, slope = a * height + b * slope, c * height + d * slope
    keep = np.where(passes)[0]
    front = matrix[keep][:, None, :]
    last = lenses.matrices[pool, reference][None]
    focal, slack = task.focal_length_mm, task.mirror_slack_mm
    with np.errstate(all="ignore"):
        last_gap = fast_trace.last_gap_for_focal_length(front, last, focal)
        # With this gap, where the image and the front focal point are
        behind = focal * (
            last[..., 0] * (front[..., 0] + last_gap * front[..., 2]) + last[..., 1] * front[..., 2]
        )
        in_front = focal * (
            last[..., 2] * (front[..., 1] + last_gap * front[..., 3]) + last[..., 3] * front[..., 3]
        )
        possible = (
            (last_gap > -4.0)  # the smallest gap may still give nearly this focal length
            & (last_gap + front_gaps_mm[keep].sum(axis=1)[:, None] < task.longest_mm)
            & (behind > task.least_room_behind_mm - 2.0)
            & (in_front + slack > nearest[keep][:, None])
            & (in_front - slack < furthest)
        )
    of_front, of_last = np.where(possible)
    rows = keep[of_front]
    return (
        np.concatenate([fronts[rows], pool[of_last][:, None]], axis=1),
        np.concatenate([front_gaps_mm[rows], last_gap[of_front, of_last][:, None]], axis=1),
    )


@dataclass
class BestSums:
    """The best combinations by the third-order sums, gathered in parts, and the counts."""

    looked_at: int = 0
    allowed: int = 0
    traced: int = 0

    def __post_init__(self) -> None:
        self._parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def add(self, task: ScanTask, fronts: np.ndarray, gaps: np.ndarray, pool: np.ndarray) -> None:
        """Complete some fronts and keep the ``KEPT_PER_PART`` best sums."""
        self.looked_at += len(fronts) * len(pool)
        parts = []
        for first in range(0, len(fronts), FRONTS_AT_A_TIME):
            some = slice(first, first + FRONTS_AT_A_TIME)
            combination, gaps_mm = completed_fronts(task, fronts[some], gaps[some], pool)
            for start in range(0, len(combination), ROWS_AT_A_TIME):
                rows = slice(start, start + ROWS_AT_A_TIME)
                parts.append(_best_sums(task, combination[rows], gaps_mm[rows]))
        if not parts:
            return
        combination, gaps_mm, score = (np.concatenate(part) for part in zip(*parts, strict=True))
        self._keep(combination, gaps_mm, score)

    def add_combinations(
        self, task: ScanTask, combination: np.ndarray, gaps_mm: np.ndarray
    ) -> None:
        """The same for whole combinations whose gaps are all set already."""
        self.looked_at += len(combination)
        rows = np.where(task.allowed(combination, gaps_mm))[0]
        if len(rows):
            combination, gaps_mm = combination[rows], gaps_mm[rows]
            sums = task.sums(combination, gaps_mm)
            score = np.where(sums.rim_use < RIM_USE_BY_SUMS, sums.merit, NOT_ALLOWED)
            self._keep(combination, gaps_mm, score)

    def _keep(self, combination: np.ndarray, gaps_mm: np.ndarray, score: np.ndarray) -> None:
        self.allowed += len(score)
        order = np.argsort(score, kind="stable")[:KEPT_PER_PART]
        self._parts.append((combination[order], gaps_mm[order], score[order]))

    def join(self, other: BestSums) -> None:
        """Take in what was gathered elsewhere, as if it had been added here."""
        self.looked_at += other.looked_at
        self.allowed += other.allowed
        self._parts += other._parts

    def through_the_best(self, task: ScanTask, count: int, lens_count: int) -> Designs:
        """Real rays through the ``count`` best."""
        if not self._parts:
            return no_designs(lens_count)
        combination, gaps_mm, score = (
            np.concatenate(part) for part in zip(*self._parts, strict=True)
        )
        mirror = task.pupil_distances(combination, gaps_mm)
        score = task.with_mounting_loss(score, combination, gaps_mm, mirror)
        order = np.argsort(score, kind="stable")[:count]
        order = order[score[order] < NOT_ALLOWED]
        self.traced += len(order)
        return traced_designs(task, combination[order], gaps_mm[order])


def _triples_from(shared: tuple[ScanTask, np.ndarray], first: int) -> BestSums:
    """The best triples with one lens in front."""
    task, pool = shared
    sums = BestSums()
    sums.add(task, *pair_fronts(task, first, pool), pool)
    return sums


def all_triples(
    task: ScanTask, pool: np.ndarray, traced: int, progress: Progress, stop: Stop
) -> tuple[Designs, BestSums]:
    """Every triple of ``pool`` (indices of oriented lenses), the first gap on a grid and the
    second set by the focal length: the third-order sums of all that can be a scan lens to
    first order, then real rays through the ``traced`` best."""
    task = with_gaps_to_move(task)
    sums = BestSums()
    results = in_order(_triples_from, (task, pool), pool.tolist())
    for number in range(len(pool)):
        if stop():
            break
        if number % 5 == 0:
            progress(number / len(pool), "third-order sums of every triple")
        sums.join(next(results))
    return sums.through_the_best(task, traced, 3), sums


def with_gaps_to_move(task: ScanTask) -> ScanTask:
    """The task for judging combinations whose gaps are still to be moved: a focal length a
    little off, on a coarse grid of gaps, is not held against them, as moving the gaps mends it.
    (Else the best triple found for 50 mm drops out, for the 0.6 % it is off on the grid.)"""
    return replace(task, focal_length_waves=0.0)


def traced_designs(task: ScanTask, combination: np.ndarray, gaps_mm: np.ndarray) -> Designs:
    """These combinations with the mirror at their front focal point, by real rays."""
    mirror = task.pupil_distances(combination, gaps_mm)
    _, merit = task.trace_at(combination, gaps_mm, mirror)
    return Designs(combination, gaps_mm, mirror, merit)


def polished(task: ScanTask, designs: Designs, rounds: int, stop: Stop) -> Designs:
    """The designs with their gaps and mirror moved for the best merit, best first."""
    if not len(designs):
        return designs
    merit, gaps_mm, mirror, _ = polish(
        task, designs.combination, designs.gaps_mm, designs.mirror_mm, rounds, stop
    )
    return Designs(designs.combination, gaps_mm, mirror, merit).best(len(designs))


def in_one_place(
    task: ScanTask,
    combination: np.ndarray,
    gaps_mm: np.ndarray,
    place: int,
    pool: np.ndarray,
    kept: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Each combination with each lens of ``pool`` in one place: the ``kept`` best of each by
    the third-order sums."""
    chosen_combination, chosen_gaps = [], []
    at_a_time = max(1, ROWS_AT_A_TIME // len(pool))
    for start in range(0, len(combination), at_a_time):
        part = combination[start : start + at_a_time]
        trial = np.repeat(part, len(pool), axis=0)
        trial[:, place] = np.tile(pool, len(part))
        trial_gaps = np.repeat(gaps_mm[start : start + at_a_time], len(pool), axis=0)
        allowed, trial_gaps = task.complete(trial, trial_gaps)
        score = np.full(len(trial), NOT_ALLOWED)
        rows = np.where(allowed)[0]
        if len(rows):
            sums = task.sums(trial[rows], trial_gaps[rows])
            mirror = task.pupil_distances(trial[rows], trial_gaps[rows])
            merit = task.with_mounting_loss(sums.merit, trial[rows], trial_gaps[rows], mirror)
            score[rows] = np.where(sums.rim_use < RIM_USE_BY_SUMS, merit, NOT_ALLOWED)
        order = np.argsort(score.reshape(len(part), -1), axis=1, kind="stable")[:, :kept]
        order = (order + np.arange(len(part))[:, None] * len(pool)).ravel()
        order = order[score[order] < NOT_ALLOWED]
        chosen_combination.append(trial[order])
        chosen_gaps.append(trial_gaps[order])
    return np.concatenate(chosen_combination), np.concatenate(chosen_gaps)


def _with_one_exchanged(shared: tuple[ScanTask, Designs, np.ndarray], place: int) -> Designs:
    """The designs with the lens in one place exchanged for each of a pool: the best, traced."""
    task, designs, pool = shared
    return traced_designs(
        task,
        *in_one_place(task, designs.combination, designs.gaps_mm, place, pool, TRACED_PER_SWAP),
    )


def improved_by_swaps(
    task: ScanTask,
    designs: Designs,
    pool: np.ndarray,
    beam: int,
    sweeps: int,
    progress: Progress,
    stop: Stop,
) -> tuple[Designs, int]:
    """A beam search from ``designs`` (module docstring): in each sweep, the ``beam`` best that
    have not been looked at yet have each lens replaced by every one of ``pool``. Returns all
    designs found, best first, and how many combinations were put through the sums."""
    every = designs.best(len(designs))
    to_move = with_gaps_to_move(task)
    expanded: set[tuple[int, ...]] = set()
    looked_at = 0
    lens_count = designs.combination.shape[1]
    for sweep in range(sweeps):
        progress(sweep / sweeps, "exchanging one lens at a time")
        rows = [
            row
            for row in range(min(beam, len(every)))
            if tuple(every.combination[row]) not in expanded
        ]
        if not rows or stop():
            break
        now = every.take(np.array(rows))
        expanded.update(tuple(row) for row in now.combination)
        new = no_designs(lens_count)
        for found in in_order(_with_one_exchanged, (to_move, now, pool), range(lens_count)):
            looked_at += len(now) * len(pool)
            new = new.joined(found)
        known = {tuple(row) for row in every.combination}
        fresh = [row for row in range(len(new)) if tuple(new.combination[row]) not in known]
        new = new.take(np.array(fresh, dtype=int)).best(2 * beam)
        every = every.joined(polished(task, new, SWAP_POLISH_ROUNDS, stop)).best(20 * beam)
    return every, looked_at
