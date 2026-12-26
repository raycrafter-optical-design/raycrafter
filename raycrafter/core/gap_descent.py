"""The search downhill from one starting point, for ``gap_search`` (#593): the shortest residuals
within limits. Numbers only: it knows nothing of lenses.

What is made small is the length of the residuals (the RMS spot or angle) plus, for each group
of limits, its weight times how far the worst of the group is over 0. The weights are far above what a
limit can cost in residuals, so a search ends exactly on a limit it needs, never a little over it; and
where all the limits cannot be kept at once, it ends where the heaviest are kept and the others are as
near as can be.

Each step is a Gauss-Newton step with the limits made linear, no longer than a trust radius: the
residuals and limits are differentiated by moving one gap at a time, and the small problem that gives
is solved exactly. Where the limits can be kept by the step they are; otherwise linear programs
(SciPy's ``linprog``) say how little each group must be broken by, the heaviest group first. The rest
is least squares above given bounds (Lawson and Hanson's, on SciPy's ``nnls``). So the search slides
along a limit. Weighing limits as residuals, as was tried first, made it stop beside them:
such a sum is a steep and narrow valley.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import linprog, nnls

FIRST_RADIUS_MM = 20.0
MOST_RADIUS_MM = 200.0
MOST_STEPS = 60
SMALLEST_STEP_MM = 1e-4  # a search ends when it takes no longer steps,
SMALLEST_GAIN = 1e-8  # or gains less than this share of what is made small
DIFFERENCE_MM = 1e-3  # by which a gap is moved to differentiate
ROUNDING = 1e-3  # residuals this small (µm or µrad) are 0, which has no direction
DAMPING = 1e-5  # of the steepest slope
SLACK = 1e-6  # so that rounding leaves a step where only one is possible
GOOD_STEP, POOR_STEP = 0.7, 0.1  # shares of the gain expected
CORRECTIONS = 2  # of a step along a limit that bends


@dataclass(frozen=True)
class Limits:
    """A group of limits: ``values`` are at most 0 where they are kept. The worst of them counts
    or, with ``add_up``, the sum of those broken."""

    values: np.ndarray
    weight: float
    add_up: bool = False

    @property
    def broken_by(self) -> float:
        """How far they are over 0."""
        over = np.maximum(self.values, 0.0)
        return float(over.sum() if self.add_up else over.max(initial=0.0))


@dataclass(frozen=True)
class Place:
    """What there is at some gaps: the residuals and the limits, the most important group first
    (and always in the same order)."""

    residuals: np.ndarray
    limits: tuple[Limits, ...]

    @property
    def height(self) -> float:
        """What a search makes small."""
        over = sum(group.weight * group.broken_by for group in self.limits)
        return _length(self.residuals) + over


Look = Callable[[np.ndarray], Place | None]


def _length(residuals: np.ndarray) -> float:
    return float(np.sqrt(residuals @ residuals + ROUNDING**2))


def descend(look: Look, start: np.ndarray, shortest: np.ndarray, longest: np.ndarray) -> None:
    """Search downhill from ``start`` (within its range).

    Parameters
    ----------
    look : callable
        Gives the ``Place`` at some gaps, or None where there is nothing to be had: the search turns
        back from there. The caller keeps the best it was asked for; nothing is returned.
    start, shortest, longest : numpy.ndarray
        The starting point and its range (mm).
    """
    at, here = start, look(start)
    radius = FIRST_RADIUS_MM
    slopes = None
    for _step in range(MOST_STEPS):
        if here is None:
            return
        if slopes is None:
            slopes = _slopes(look, at, here, shortest, longest)
        low = np.maximum(shortest - at, -radius)
        high = np.minimum(longest - at, radius)
        step = _best_step(here, slopes, low, high)
        expected = here.height - _along(here, slopes, step).height
        size_mm = float(np.abs(step).max())
        if size_mm < SMALLEST_STEP_MM or expected <= SMALLEST_GAIN * here.height:
            return
        there = look(np.clip(at + step, shortest, longest))
        for _again in range(CORRECTIONS):
            if there is None or there.height < here.height:
                break
            # A limit that bends away from its slope is broken by a long step along it. The step
            # is taken again with the limits as they turned out to be at its end.
            bent = _along(here, slopes, step)
            limits = tuple(
                replace(group, values=group.values + found.values - thought.values)
                for group, found, thought in zip(
                    here.limits, there.limits, bent.limits, strict=True
                )
            )
            step = _best_step(Place(here.residuals, limits), slopes, low, high)
            there = look(np.clip(at + step, shortest, longest))
        gain = -1.0 if there is None else (here.height - there.height) / expected
        if gain < POOR_STEP:
            radius = size_mm / 4.0
        elif gain > GOOD_STEP and size_mm > 0.9 * radius:
            radius = min(2.0 * radius, MOST_RADIUS_MM)
        if gain > 0.0:
            at, here, slopes = np.clip(at + step, shortest, longest), there, None


@dataclass(frozen=True)
class _Slopes:
    """By how much the residuals, and each group of limits, change per mm of each gap."""

    residuals: np.ndarray
    limits: tuple[np.ndarray, ...]


def _slopes(look: Look, at: np.ndarray, here: Place, shortest, longest) -> _Slopes:
    residuals = np.zeros((here.residuals.size, at.size))
    limits = tuple(np.zeros((group.values.size, at.size)) for group in here.limits)
    for number in range(at.size):
        for by_mm in (DIFFERENCE_MM, -DIFFERENCE_MM):
            moved = at.copy()
            moved[number] += by_mm
            if not shortest[number] <= moved[number] <= longest[number]:
                continue
            there = look(moved)
            if there is None:
                continue
            residuals[:, number] = (there.residuals - here.residuals) / by_mm
            for slopes, after, before in zip(limits, there.limits, here.limits, strict=True):
                slopes[:, number] = (after.values - before.values) / by_mm
            break
    return _Slopes(residuals, limits)


def _along(here: Place, slopes: _Slopes, step: np.ndarray) -> Place:
    """The place a step leads to, as its slopes have it."""
    return Place(
        here.residuals + slopes.residuals @ step,
        tuple(
            replace(group, values=group.values + by_mm @ step)
            for group, by_mm in zip(here.limits, slopes.limits, strict=True)
        ),
    )


def _best_step(here: Place, slopes: _Slopes, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """The step within ``low`` to ``high`` that ``_along`` has the lowest place for.

    Where all the limits cannot be kept, the first group is kept as well as can be, then the next;
    of the steps that do this, it is the one with the shortest residuals.
    """
    count = low.size
    rows, least = [np.eye(count), -np.eye(count)], [low, -high]
    kept = np.zeros(count)  # a step that keeps the limits as well as can be
    reach = np.maximum(np.abs(low), np.abs(high))
    may_stay = True  # no step at all keeps the limits met so far
    for group, by_mm in zip(here.limits, slopes.limits, strict=True):
        values = group.values
        near = values + np.abs(by_mm) @ reach > 0.0  # no step can break the others
        if not near.any():
            continue
        over = np.zeros(1)
        may_stay &= values.max() <= 0.0
        if not may_stay:
            over, kept = _least_over(
                values[near],
                by_mm[near],
                group.add_up,
                np.vstack(rows),
                np.concatenate(least),
            )
        rows.append(-by_mm[near])
        least.append(values[near] - over)
    # A trace of damping: a gap that changes nothing stays as it is.
    damping = DAMPING * max(1.0, float(np.abs(slopes.residuals).max(initial=0.0))) * np.eye(count)
    orthogonal, triangle = np.linalg.qr(np.vstack([slopes.residuals, damping]))
    wanted = orthogonal.T @ np.concatenate([-here.residuals, np.zeros(count)])
    step = _least_squares_above(triangle, wanted, np.vstack(rows), np.concatenate(least))
    return np.clip(kept if step is None else step, low, high)


def _least_over(
    values: np.ndarray, by_mm: np.ndarray, add_up: bool, rows: np.ndarray, least: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The least that a group of limits must be over 0 (all by as much or, with ``add_up``, each by
    its own), of the steps with rows step >= least, and a step that does it."""
    count = by_mm.shape[1]
    each = np.eye(values.size) if add_up else np.ones((values.size, 1))
    slacks = each.shape[1]
    solved = linprog(
        np.concatenate([np.zeros(count), np.ones(slacks)]),
        A_ub=np.vstack(
            [
                np.column_stack([by_mm, -each]),
                np.column_stack([-rows, np.zeros((least.size, slacks))]),
            ]
        ),
        b_ub=np.concatenate([-values, -least]),
        bounds=[(None, None)] * count + [(0.0, None)] * slacks,
        method="highs-ds",
    )
    if solved.status != 0:
        return np.maximum(values, 0.0), np.zeros(count)
    over = solved.x[count:]
    return np.where(over > 0.0, over * (1.0 + SLACK) + SLACK, 0.0), solved.x[:count]


def _least_squares_above(triangle, wanted, rows, least) -> np.ndarray | None:
    """The z for which |triangle z - wanted| is least, of those with rows z >= least; None if
    there are none (Lawson and Hanson, Solving Least Squares Problems, chapter 23)."""
    in_y = np.linalg.solve(triangle.T, rows.T).T  # with y = triangle z - wanted
    above = least - in_y @ wanted
    sizes = np.maximum(np.linalg.norm(in_y, axis=1), 1e-12)
    in_y, above = in_y / sizes[:, None], above / sizes
    unit = max(1.0, float(np.abs(above).max()))
    matrix = np.vstack([in_y.T, above / unit])
    target = np.zeros(matrix.shape[0])
    target[-1] = 1.0
    try:
        shares, distance = nnls(matrix, target)
    except RuntimeError:  # it did not settle
        return None
    left = matrix @ shares - target
    if distance < 1e-9 or abs(left[-1]) < 1e-14:
        return None
    solved = np.linalg.solve(triangle, wanted - left[:-1] / left[-1] * unit)
    short = least - rows @ solved
    return None if (short > 1e-6 * (1.0 + np.abs(least))).any() else solved
