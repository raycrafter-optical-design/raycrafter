"""The combinations of two and of three lenses that a search for a beam expander looks at (#593).

Every pair is put through first-order optics, and what is allowed is judged. Triples are formed
among the lenses that truly differ (``scan_lens_combinations.representatives``); then in the best
of them each lens is exchanged for every other, so that all lenses are used. The gaps are never
searched: they follow from the task (``expander_task``). It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from raycrafter.core.expander_task import NO_RESULT, ExpanderTask
from raycrafter.core.lens_search import Coverage
from raycrafter.core.scan_lens_combinations import representatives

Progress = Callable[[float, str], None]
Stop = Callable[[], bool]

ROWS_AT_A_TIME = 150_000
TRACED = 20_000  # the best third-order sums that are traced
KEPT_PER_LENS = 1500  # the best sums of the triples with one first lens
SWAP_BEAM, SWAP_SWEEPS, KEPT_PER_SWAP = 120, 4, 6
RATIO_CORRECTIONS = 2  # each leaves about a hundredth of the error of the ratio
# With a coating asked for there are some 600 that differ; with any coating three times as many,
# and the time goes with the cube
MOST_WAYS_FOR_TRIPLES = 900
KEPT = 3000  # combinations of one number of lenses that go on


@dataclass
class Expanders:
    """Combinations with their gaps, best first.

    Attributes
    ----------
    combination : ndarray [n, k] of int
    gaps_mm : ndarray [n, k - 1]
    merit : ndarray [n]
        In waves, by real rays (``ExpanderRays.merit``) once ``traced``, else by the sums.
    ratio : ndarray [n]
        With its sign: negative if the beam is turned over. Of real rays once traced, else to
        first order.
    foci : ndarray [n] of int
    spherical_sizes_waves : ndarray [n]
    """

    combination: np.ndarray
    gaps_mm: np.ndarray
    merit: np.ndarray
    ratio: np.ndarray
    foci: np.ndarray
    spherical_sizes_waves: np.ndarray

    def __len__(self) -> int:
        return len(self.merit)

    def take(self, rows: np.ndarray) -> Expanders:
        return Expanders(*(values[rows] for values in vars(self).values()))

    def best(self, count: int) -> Expanders:
        """The ``count`` best that are allowed, each combination once for each kind (with and
        without a focus)."""
        order = np.argsort(self.merit, kind="stable")
        order = order[self.merit[order] < NO_RESULT]
        kinds = np.column_stack([self.combination[order], self.foci[order]])
        _, first = np.unique(kinds, axis=0, return_index=True)
        return self.take(order[np.sort(first)[:count]])


def no_expanders(lens_count: int) -> Expanders:
    nothing = np.zeros(0)
    return Expanders(
        np.zeros((0, lens_count), dtype=int),
        np.zeros((0, lens_count - 1)),
        nothing,
        nothing,
        nothing.astype(int),
        nothing,
    )


def joined(parts: list[Expanders], lens_count: int) -> Expanders:
    if not parts:
        return no_expanders(lens_count)
    return Expanders(
        *(np.concatenate([vars(part)[name] for part in parts]) for name in vars(parts[0]))
    )


def _summed(
    task: ExpanderTask, combination: np.ndarray, gaps_mm: np.ndarray, ratio: np.ndarray
) -> Expanders:
    """Those of these combinations that are allowed, with their third-order sums."""
    allowed = task.allowed(combination, gaps_mm, ratio)
    combination, gaps_mm, ratio = combination[allowed], gaps_mm[allowed], ratio[allowed]
    sums = task.sums(combination, gaps_mm)
    found = Expanders(
        combination, gaps_mm, sums.merit, ratio, sums.foci, sums.spherical_sizes_waves
    )
    return found.take(np.flatnonzero(found.merit < NO_RESULT))


def _traced(task: ExpanderTask, expanders: Expanders) -> Expanders:
    """These with the gaps, the ratio and the merit worked out for real rays, best first."""
    if not len(expanders):
        return expanders
    gaps_mm, sign = expanders.gaps_mm.copy(), np.sign(expanders.ratio)
    rays = task.trace(expanders.combination, gaps_mm)
    if gaps_mm.shape[1] == 2:  # three lenses: aim beside the ratio so that the edge has it
        aim = np.abs(expanders.ratio)
        for _time in range(RATIO_CORRECTIONS):
            aim = aim * task.ratio / rays.ratio
            aimed_mm, _ = task.solved(expanders.combination, sign, aim)
            usable = np.isfinite(aimed_mm).all(axis=1)
            gaps_mm = np.where(usable[:, None], aimed_mm, gaps_mm)
            rays = task.trace(expanders.combination, gaps_mm)
    gaps_mm[:, -1] += rays.gap_change_mm
    ratio = np.where(np.isfinite(rays.ratio), rays.ratio, 0.0) * sign
    allowed = task.allowed(expanders.combination, gaps_mm, ratio)
    merit = np.where(allowed, rays.merit, NO_RESULT)
    found = Expanders(
        expanders.combination,
        gaps_mm,
        merit,
        ratio,
        expanders.foci,
        expanders.spherical_sizes_waves,
    )
    return found.best(len(found))


def all_pairs(task: ExpanderTask, coverage: Coverage, progress: Progress, stop: Stop) -> Expanders:
    """Every pair, by real rays where it is allowed."""
    count = len(task.lenses)
    everyone = np.arange(count)
    parts = []
    block = max(1, ROWS_AT_A_TIME // max(count, 1))
    for start in range(0, count, block):
        if stop():
            coverage.finished = False
            break
        first = np.repeat(everyone[start : start + block], count)
        combination = np.stack([first, np.tile(everyone, len(first) // count)], axis=1)
        found = _summed(task, combination, *task.solved(combination))
        coverage.looked_at += len(combination)
        coverage.allowed += len(found)
        parts.append(found)
        progress((start + block) / count, "Two lenses: every pair")
    found = joined(parts, 2)
    coverage.summed, coverage.traced = len(found), min(len(found), TRACED)
    return _traced(task, found.best(TRACED))


def _triples_behind(
    task: ExpanderTask, first: int, pool: np.ndarray, sign: float
) -> tuple[np.ndarray, np.ndarray]:
    """Every triple of one first lens with two of ``pool`` behind it: the combinations and the
    gaps of those that can work to first order. It is worked out as one table, and only what
    passes becomes a combination, which is many times faster than one row each."""
    lenses, reference = task.lenses, task.reference
    matrices = lenses.matrices[:, reference]
    height, slope = matrices[first, 0], matrices[first, 2]
    middle, last = matrices[pool][:, None], matrices[pool][None]
    clear_mm = lenses.clear_radius[pool] / (0.5 * task.beam_in_mm * task.width_factor)
    with np.errstate(all="ignore"):
        slope_last = -sign * task.ratio * last[..., 2]
        at_middle = (slope_last - middle[..., 3] * slope) / middle[..., 2]
        behind_middle = middle[..., 0] * at_middle + middle[..., 1] * slope
        at_last = -last[..., 3] * slope_last / last[..., 2]
        first_gap = (at_middle - height) / slope
        last_gap = (at_last - behind_middle) / slope_last
        length = (
            lenses.length[first]
            + lenses.length[pool][:, None]
            + lenses.length[pool][None]
            + first_gap
            + last_gap
        )
        possible = (
            (first_gap > 0.0)
            & (last_gap > 0.0)
            & (length <= task.longest_mm)
            & (np.abs(at_middle) <= clear_mm[:, None])
            & (np.abs(behind_middle) <= clear_mm[:, None])
            & (np.abs(at_last) <= clear_mm[None])
        )
    of_middle, of_last = np.nonzero(possible)
    combination = np.stack([np.full(len(of_middle), first), pool[of_middle], pool[of_last]], axis=1)
    gaps_mm = np.stack([first_gap[possible], last_gap[possible]], axis=1)
    return combination, gaps_mm


def _pool_for_triples(task: ExpanderTask) -> np.ndarray:
    """The lenses (each way round) that triples are formed among: those that truly differ, or of
    very many ``MOST_WAYS_FOR_TRIPLES``, spread evenly over their focal lengths."""
    pool = representatives(task.lenses)
    if len(pool) <= MOST_WAYS_FOR_TRIPLES:
        return pool
    by_power = pool[np.argsort(task.lenses.power[pool, task.reference], kind="stable")]
    chosen = np.linspace(0, len(pool) - 1, MOST_WAYS_FOR_TRIPLES).round().astype(int)
    return np.sort(by_power[chosen])


def all_triples(
    task: ExpanderTask, coverage: Coverage, progress: Progress, stop: Stop
) -> tuple[Expanders, int]:
    """Every triple of the lenses that truly differ, then swaps among all. Also how many ways
    round the triples were formed among."""
    pool = _pool_for_triples(task)
    clear_mm = task.lenses.clear_radius[pool]
    parts = []
    coverage.combinations = len(pool) ** 3
    for number, first in enumerate(pool):
        if stop():
            coverage.finished = False
            break
        coverage.looked_at += len(pool) ** 2
        if clear_mm[number] < 0.5 * task.beam_in_mm * task.width_factor:
            continue  # it does not pass the beam coming in
        for sign in task.signs:
            combination, gaps_mm = _triples_behind(task, int(first), pool, sign)
            kept = []
            for start in range(0, len(combination), ROWS_AT_A_TIME):
                some = combination[start : start + ROWS_AT_A_TIME]
                ratio = np.full(len(some), sign * task.ratio)
                kept.append(_summed(task, some, gaps_mm[start : start + ROWS_AT_A_TIME], ratio))
                coverage.allowed += len(kept[-1])
            if kept:
                parts.append(joined(kept, 3).best(KEPT_PER_LENS))
        if number % 5 == 0:
            progress(0.8 * number / len(pool), "Three lenses: third-order sums of every triple")
    found = joined(parts, 3).best(TRACED)
    coverage.summed, coverage.traced = coverage.allowed, len(found)
    found = _traced(task, found)
    if len(found) and coverage.finished:
        found = _improved_by_swaps(
            task, found, lambda share, text: progress(0.8 + 0.2 * share, text), stop
        )
        coverage.finished = not stop()
    return found.best(KEPT), len(pool)


def _improved_by_swaps(
    task: ExpanderTask, found: Expanders, progress: Progress, stop: Stop
) -> Expanders:
    """In each of the best triples, each lens exchanged for every other, the gaps set anew; again
    from the best that come up, until nothing new does."""
    everyone = np.arange(len(task.lenses))
    looked_at: set[tuple[int, ...]] = set()
    for sweep in range(SWAP_SWEEPS):
        progress(sweep / SWAP_SWEEPS, "Three lenses: exchanging one lens at a time")
        keys = [
            (*(int(lens) for lens in found.combination[row]), int(np.sign(found.ratio[row])))
            for row in range(min(SWAP_BEAM, len(found)))
        ]
        rows = [row for row, key in enumerate(keys) if key not in looked_at]
        if not rows or stop():
            break
        looked_at.update(keys[row] for row in rows)
        parts = [found]
        for row in rows:
            sign = float(np.sign(found.ratio[row]))
            trials = np.repeat(found.combination[row][None], 3 * len(everyone), axis=0)
            for place in range(3):
                trials[place * len(everyone) : (place + 1) * len(everyone), place] = everyone
            parts.append(_summed(task, trials, *task.solved(trials, sign)).best(KEPT_PER_SWAP))
        found = joined([found, _traced(task, joined(parts[1:], 3))], 3).best(KEPT)
    return found
