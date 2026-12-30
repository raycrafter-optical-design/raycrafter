"""Three lenses that image an object at a magnification (#618): grown from pairs.

There are billions of triples of the catalogue's lenses, too many to try each. The best pairs of
``imaging_task`` are the beginnings here, any one lens in no more than ``PAIRS_WITH_A_LENS`` of them so
that they are not all alike:

1. every lens is added in front of each pair, between its lenses and behind them, at a few distances;
2. in the best triples each lens in turn is exchanged for every other, a few times over, which reaches
   triples whose pairs are not good by themselves;
3. the best are traced with real rays, and their gaps moved.

Steps 1 and 2 go by the third-order sums. A good triple can be missed: a test compares the result with
every triple of a small table. It has no Qt code.
"""

from __future__ import annotations

import numpy as np

from raycrafter.core.imaging_task import (
    REFINED,
    ROWS_AT_A_TIME,
    TRACED,
    ImagingTask,
    refined,
)
from raycrafter.core.lens_search import (
    NOT_ALLOWED,
    RIM_USE_BY_SUMS,
    Coverage,
    Progress,
    Stop,
    _Candidates,
)

BEGINNINGS = 500  # pairs that a third lens is added to
PAIRS_WITH_A_LENS = 6
ADDED_SHARES = (0.0, 0.04, 0.12)  # how far from the pair, of the greatest length; 0: close to it
WITHIN_SHARES = (0.0, 0.5, 1.0)  # where in the gap of the pair
EXCHANGED = 250  # triples whose lenses are exchanged, each time
EXCHANGES = 4
GAP_FACTORS = (1.0, 0.4, 2.0)  # what the gaps beside an exchanged lens are tried at


def grown_triples(
    task: ImagingTask, pairs: _Candidates, coverage: Coverage, progress: Progress, stop: Stop
) -> tuple[np.ndarray, np.ndarray]:
    """The best triples found and their gaps [n, 3] and [n, 2], their gaps moved with real rays.

    Parameters
    ----------
    task : ImagingTask
        With a space that is kept free in one gap, if at all.
    pairs : _Candidates
        The pairs to begin with, scored.
    coverage : Coverage
        Of three lenses; what is done is counted in it.
    progress, stop : callable
        As in ``lens_search.search``.
    """
    beginnings, gaps_mm = _unlike(*pairs.best(TRACED, 2), BEGINNINGS)
    best = _Candidates()
    at_a_time = max(1, ROWS_AT_A_TIME // max(9 * len(task.lenses), 1))
    for start in range(0, len(beginnings), at_a_time):
        if stop():
            coverage.finished = False
            break
        some = slice(start, start + at_a_time)
        best = _with_better(task, best, *_added(task, beginnings[some], gaps_mm[some]), coverage)
        progress(0.35 * (start + at_a_time) / len(beginnings), "Three lenses: adding a lens")

    at_a_time = max(1, ROWS_AT_A_TIME // max(len(GAP_FACTORS) * len(task.lenses), 1))
    done: set[tuple[int, ...]] = set()
    for exchange in range(EXCHANGES):
        combination, gaps_mm, score = _once(*best.best(TRACED, 3))
        new = np.array([tuple(each) not in done for each in combination.tolist()], dtype=bool)
        new &= score < NOT_ALLOWED
        combination, gaps_mm = _unlike(combination[new], gaps_mm[new], score[new], EXCHANGED)
        done.update(map(tuple, combination.tolist()))
        for start in range(0, len(combination), at_a_time):
            if stop():
                coverage.finished = False
                break
            some = slice(start, start + at_a_time)
            for place in range(3):
                tried = _exchanged(task, combination[some], gaps_mm[some], place)
                best = _with_better(task, best, *tried, coverage)
            share = (exchange + start / max(len(combination), 1)) / EXCHANGES
            progress(0.35 + 0.35 * share, "Three lenses: exchanging one lens")

    progress(0.7, "Three lenses: tracing the best sums")
    combination, gaps_mm, score = _once(*best.best(4 * TRACED, 3))
    usable = np.flatnonzero(score < NOT_ALLOWED)[:TRACED]
    combination, gaps_mm = combination[usable], gaps_mm[usable]
    if not len(combination):
        return combination, gaps_mm
    _, merit = task.trace(combination, gaps_mm)
    coverage.traced = len(combination)
    order = np.argsort(merit, kind="stable")[:REFINED]
    order = order[merit[order] < NOT_ALLOWED]
    combination, gaps_mm = combination[order], gaps_mm[order]
    coverage.refined = len(combination)
    progress(0.8, "Three lenses: moving the gaps of the best")
    return combination, refined(task, combination, gaps_mm, stop)


def _unlike(
    combination: np.ndarray, gaps_mm: np.ndarray, score: np.ndarray, most: int
) -> tuple[np.ndarray, np.ndarray]:
    """The first ``most`` combinations (best first) in which no lens is met too often."""
    met: dict[tuple[int, int], int] = {}
    kept: list[int] = []
    for row, lenses in enumerate(combination.tolist()):
        if len(kept) >= most or score[row] >= NOT_ALLOWED:
            break
        places = list(enumerate(lenses))
        if all(met.get(place, 0) < PAIRS_WITH_A_LENS for place in places):
            kept.append(row)
            for place in places:
                met[place] = met.get(place, 0) + 1
    return combination[kept], gaps_mm[kept]


def _once(
    combination: np.ndarray, gaps_mm: np.ndarray, score: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each combination (best first) once, at its best gaps."""
    _, first = np.unique(combination, axis=0, return_index=True)
    rows = np.sort(first)
    return combination[rows], gaps_mm[rows], score[rows]


def _added(
    task: ImagingTask, pairs: np.ndarray, pair_gaps_mm: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Each pair with every lens in every place."""
    count = len(task.lenses)
    row, new = (each.ravel() for each in np.indices((len(pairs), count)))
    first, second = pairs[row].T
    gap = pair_gaps_mm[row, 0]
    combinations, gaps = [], []
    for share in ADDED_SHARES:
        apart = np.full(len(row), share * task.longest_mm)
        combinations += [np.stack([new, first, second], 1), np.stack([first, second, new], 1)]
        gaps += [np.stack([apart, gap], 1), np.stack([gap, apart], 1)]
    left = np.maximum(gap - task.lenses.length[new], 0.0)  # what the new lens leaves of the gap
    for share in WITHIN_SHARES:
        combinations.append(np.stack([first, new, second], 1))
        gaps.append(np.stack([share * left, (1.0 - share) * left], 1))
    return np.concatenate(combinations), np.concatenate(gaps)


def _exchanged(
    task: ImagingTask, triples: np.ndarray, gaps_mm: np.ndarray, place: int
) -> tuple[np.ndarray, np.ndarray]:
    """Each triple with every lens at ``place`` in its place, the gaps beside it as they are and
    shorter and longer."""
    row, new = (each.ravel() for each in np.indices((len(triples), len(task.lenses))))
    combination = triples[row].copy()
    combination[:, place] = new
    beside = [gap for gap in (place - 1, place) if 0 <= gap <= 1]
    combinations, gaps = [], []
    for factor in GAP_FACTORS:
        tried = gaps_mm[row].copy()
        tried[:, beside] *= factor
        combinations.append(combination)
        gaps.append(tried)
    return np.concatenate(combinations), np.concatenate(gaps)


def _with_better(
    task: ImagingTask,
    best: _Candidates,
    combination: np.ndarray,
    gaps_mm: np.ndarray,
    coverage: Coverage,
) -> _Candidates:
    """The best so far with these triples among them, by the third-order sums."""
    allowed, gaps_mm = task.complete(combination, gaps_mm)
    coverage.looked_at += len(combination)
    coverage.allowed += int(allowed.sum())
    combination, gaps_mm = combination[allowed], gaps_mm[allowed]
    if not len(combination):
        return best
    sums = task.sums(combination, gaps_mm)
    coverage.summed += len(combination)
    best.add(
        combination, gaps_mm, np.where(sums.rim_use < RIM_USE_BY_SUMS, sums.merit, NOT_ALLOWED)
    )
    return best.only_best(4 * TRACED)  # the same triple may be there at several gaps
