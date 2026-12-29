"""The fast part of the search for lenses that image an object at a magnification (#618).

It works on arrays of combinations, as ``lens_search`` does for lenses with a focal length, and with the
same code. What differs is what a combination must do (``ImagingTask``): with any gap between its
lenses there is one distance of the object at which its image has the magnification, and one place of
that image, to first order. So a gap is free, and is searched:

- one lens: every lens is traced at the distance it needs;
- two lenses: every pair, either way round, with its gap at each of ``GAP_SHARES`` of the greatest length,
  has its third-order aberrations summed; the best ``TRACED`` are traced with real rays, and the gap
  of the best ``REFINED`` is then moved with real rays.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from raycrafter.core import fast_trace
from raycrafter.core.lens_search import (
    NOT_ALLOWED,
    RIM_USE_BY_SUMS,
    Coverage,
    Found,
    Progress,
    SearchTask,
    Stop,
    _all_single,
    _Candidates,
    _each_once,
    _merged,
)
from raycrafter.core.search_limits import each_place

# Where the gap starts, as shares of the greatest length (0: as close as allowed)
GAP_SHARES = (0.0, 0.04, 0.12, 0.25, 0.4)
TRACED, REFINED = 10_000, 600
REFINE_ROUNDS = 24
FIRST_STEP_SHARE = 0.03  # of the greatest length: the first step of a gap that is moved
ROWS_AT_A_TIME = 100_000


@dataclass
class ImagingTask(SearchTask):
    """What a combination of lenses must do to image an object. Of ``SearchTask``, ``longest_mm`` is
    from object to image here and ``least_room_behind_mm`` is at the image; its focal length and its
    pupil are not used.

    Attributes
    ----------
    magnification : float
        Without its sign: the image is upside down.
    least_room_object_mm : float
    """

    magnification: float = 1.0
    least_room_object_mm: float = 0.0

    def distances(
        self, combination: np.ndarray, gaps_mm: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """From the object to the first vertex and from the last to the image, to first order, and the
        power (1/mm), each [n].

        With the matrix (A, B, C, D) of the lenses the magnification -m is A + C x image distance, and
        its inverse is D + C x object distance."""
        matrix = fast_trace.whole_matrix(self.lenses, combination, gaps_mm, self.light.reference)
        front, bend, back = matrix[:, 0], matrix[:, 2], matrix[:, 3]
        with np.errstate(all="ignore"):
            object_mm = (-1.0 / self.magnification - back) / bend
            image_mm = (-self.magnification - front) / bend
        return object_mm, image_mm, -bend

    def pupil_distances(self, combination: np.ndarray, gaps_mm: np.ndarray) -> np.ndarray:
        """The object's distances: the light is a ``PointLight``."""
        return self.distances(combination, gaps_mm)[0]

    def allowed(self, combination: np.ndarray, gaps_mm: np.ndarray) -> np.ndarray:
        """True where there is room for the object and the image, no more than the greatest length, and
        what ``limits`` asks."""
        object_mm, image_mm, power = self.distances(combination, gaps_mm)
        length = object_mm + self.lenses.length[combination].sum(axis=1) + gaps_mm.sum(axis=1)
        with np.errstate(invalid="ignore"):
            allowed = (
                (power > 0.0)
                & (object_mm >= self.least_room_object_mm)
                & (image_mm >= self.least_room_behind_mm)
                & (length + image_mm <= self.longest_mm)
            )
        if self.limits is not None:
            allowed &= self.limits.allows(self.lenses, combination, gaps_mm, image_mm)
        return allowed

    def complete(
        self,
        combination: np.ndarray,
        gaps_mm: np.ndarray,
        focal_length_mm: np.ndarray | float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Which combinations are allowed, their gaps no smaller than they may be."""
        gaps_mm = np.maximum(gaps_mm, self.smallest_gaps(combination))
        return self.allowed(combination, gaps_mm), gaps_mm

    def has_focal_length(self, combination: np.ndarray, gaps_mm: np.ndarray) -> np.ndarray:
        """True: the object's distance gives the magnification itself, never one near it."""
        return np.ones(len(combination), dtype=bool)


def _all_pairs(
    task: ImagingTask, coverage: Coverage, progress: Progress, stop: Stop
) -> _Candidates:
    """Every pair at each starting gap: the third-order sums of the allowed ones, then real rays
    through the best."""
    count = len(task.lenses)
    everyone = np.arange(count)
    grid_mm = np.asarray(GAP_SHARES) * task.longest_mm
    by_sums = _Candidates()
    block = max(1, ROWS_AT_A_TIME // max(count * len(grid_mm), 1))
    for start in range(0, count, block):
        if stop():
            coverage.finished = False
            break
        first, second, gap = (
            each.ravel()
            for each in np.meshgrid(
                everyone[start : start + block], everyone, grid_mm, indexing="ij"
            )
        )
        combination = np.stack([first, second], axis=1)
        closest = task.smallest_gap(first, second, 0)
        # A gap of the grid under the smallest would repeat the smallest gap's pair
        fits = (gap == 0.0) | (gap > closest)
        combination, gap = combination[fits], gap[fits]
        allowed, gaps_mm = task.complete(combination, gap[:, None])
        coverage.looked_at += len(first) // len(grid_mm)
        pair = combination[allowed] @ np.array([count, 1])
        coverage.allowed += len(np.unique(pair))  # each pair once, whatever its gaps
        combination, gaps_mm = combination[allowed], gaps_mm[allowed]
        if len(combination):
            sums = task.sums(combination, gaps_mm)
            coverage.summed += len(combination)
            score = np.where(sums.rim_use < RIM_USE_BY_SUMS, sums.merit, NOT_ALLOWED)
            by_sums.add(combination, gaps_mm, score)
            by_sums = by_sums.only_best(TRACED)
        progress(
            0.7 * min(1.0, (start + block) / count), "Two lenses: third-order sums of every pair"
        )
    progress(0.7, "Two lenses: tracing the best sums")
    combination, gaps_mm, score = by_sums.best(TRACED, 2)
    usable = score < NOT_ALLOWED
    combination, gaps_mm = combination[usable], gaps_mm[usable]
    _, merit = task.trace(combination, gaps_mm)
    coverage.traced = len(combination)
    found = _Candidates()
    found.add(combination, gaps_mm, merit)
    return found


def refined(
    task: ImagingTask, combination: np.ndarray, gaps_mm: np.ndarray, stop: Stop
) -> np.ndarray:
    """The gap [n, 1] of each pair moved for the best merit by real rays: steps that help grow, and
    others shrink. One that is not allowed is never taken."""

    def cost(gaps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        allowed, gaps = task.complete(combination, gaps)
        merit = np.full(len(gaps), 2.0 * NOT_ALLOWED)
        if allowed.any():
            merit[allowed] = task.trace(combination[allowed], gaps[allowed])[1]
        return merit, gaps

    merit, gaps_mm = cost(gaps_mm)
    steps = np.full(gaps_mm.shape, FIRST_STEP_SHARE * task.longest_mm)
    for _round in range(REFINE_ROUNDS):
        if stop():
            break
        helped = np.zeros(len(merit), dtype=bool)
        for sign in (1.0, -1.0):
            tried, trial = cost(gaps_mm + sign * steps)
            better = tried < merit - 1e-7
            merit[better], gaps_mm[better] = tried[better], trial[better]
            helped |= better
        steps = np.where(helped[:, None], steps * 1.3, steps * 0.45)
    return gaps_mm


def search_imaging(
    task: ImagingTask, lens_count: int, progress: Progress, stop: Stop
) -> tuple[Found, Coverage]:
    """The best combinations of one or two lenses for a task, as ``lens_search.search``."""
    parts = []
    for one in each_place(task, lens_count):
        assert isinstance(one, ImagingTask)
        count = len(one.lenses)
        coverage = Coverage(lens_count, count, count**lens_count)
        if lens_count == 1:
            candidates = _all_single(one, coverage)
            combination, gaps_mm, _score = candidates.best(count, 1)
        else:
            candidates = _all_pairs(one, coverage, progress, stop)
            combination, gaps_mm, score = candidates.best(REFINED, 2)
            usable = score < NOT_ALLOWED
            combination, gaps_mm = combination[usable], gaps_mm[usable]
            progress(0.8, "Two lenses: moving the gaps of the best")
            gaps_mm = refined(one, combination, gaps_mm, stop)
            coverage.refined = len(combination)
        traced, merit = one.trace(combination, gaps_mm)
        parts.append((_each_once(one, combination, gaps_mm, merit, traced), coverage))
    progress(1.0, "Two lenses: done" if lens_count > 1 else "One lens: done")
    return _merged(parts)
