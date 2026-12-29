"""The light collection search from an objective into a light guide, with no cage cube (#616): one lens,
or a short 4f pair.

- **One lens** (``_search_single``): the light scans over the guide's face. Every lens is tried, each
  way round, at every distance of the guide.
- **A 4f pair** (``CollectionScene.images_back``, ``_search_pairs_at_image``): the guide stands where
  two lenses image the objective's back, to first order, so that the light stays in place while the
  laser scans. The first lens has its place, so only the distance between the two is free. Every pair
  is looked at with a few photons at ``LOOKED_AT`` such distances, and the best tenth of each size of
  first lens with more; the best of those have that distance searched finely (``tuned_at_image``).

The guide is a round detector that takes light within its NA only
(``DetectorChoice.numerical_aperture``). It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from raycrafter.core.collection_problem import (
    SOFT_EDGE_MM,
    Prepared,
    evaluate,
    least_gaps,
    most_gaps,
    source_rays,
    true_scores,
    within_length,
)
from raycrafter.core.collection_search import (
    BOUNDS_SHARE,
    Candidate,
    Progress,
    SearchOutcome,
    Workers,
)
from raycrafter.core.collection_sizes import first_sizes
from raycrafter.core.collection_trace import Rays, scores
from raycrafter.core.face_reflection import ASSUMED

GUIDE_DISTANCES = 40  # of the guide behind a single lens, closer together near the least
SINGLES_REFINED = 3
FURTHEST_BETWEEN_MM = 250.0  # the two lenses of a pair, beyond their least
LOOKED_AT = 16  # distances between them, closer together near the least
LOOK_SEED = 99
# Every pair is looked at with the first number of photons, and the best share of each size of first lens
# again with the second. The best 1 % by 64 photons were all among the best 3.4 % by 8 (8,000 pairs)
FIRST_LOOK_RAYS, SECOND_LOOK_RAYS, LOOKED_AT_AGAIN = 8, 64, 0.1
PAIRS_AT_ONCE = 2048  # for each thread: a second or so, so that a stop is quick
SEARCHED_OF_SIZE = 400  # pairs of each size of first lens whose distance is searched
SEARCHED_AT_ONCE = 25
FIRST_SHARE, LOOK_SHARE = 0.4, 0.7  # of the progress, by the end of each look


def is_into_guide(prepared: Prepared) -> bool:
    """True for a scene that this module searches."""
    return prepared.slot_count == 1 or prepared.scene.images_back


def search_into_guide(
    outcome: SearchOutcome,
    choice: int,
    workers: Workers,
    report: Progress,
    must_stop: Callable[[], bool],
) -> None:
    """Search one lens, or a pair that images the objective's back, adding to ``outcome``."""
    if workers.prepared.slot_count == 1:
        _search_single(outcome, choice, workers, report, must_stop)
    else:
        _search_pairs_at_image(outcome, choice, workers, report, must_stop)


# ------------------------------------------------------------------------ one lens


def _search_single(outcome, choice, workers, report, must_stop) -> None:
    rows = workers.prepared.slot_rows[0]
    outcome.combinations += len(rows)
    pieces = [(piece,) for piece in workers.split(rows[:, None], 8)]
    for start in range(0, len(pieces), workers.count):
        if must_stop():
            outcome.stopped = True
            outcome.highest_bound_left = 1.0  # nothing is known of the others
            return
        now = pieces[start : start + workers.count]
        for (chosen,), found in zip(now, workers.run(_single_task, now)):
            _take_in(outcome, choice, workers.prepared, chosen, *found)
        done = min(1.0, (start + workers.count) / len(pieces))
        _tell(report, outcome, done, "lenses")


def _single_task(prepared: Prepared, chosen: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Each lens with the guide's best distance: (true scores, gaps, designs traced)."""
    least = least_gaps(prepared, chosen)
    most = most_gaps(prepared, least)
    share = np.linspace(0.0, 1.0, GUIDE_DISTANCES)[None, :, None] ** 2
    gaps = least[:, None, :] + share * (most - least)[:, None, :]
    gaps = within_length(gaps, least, prepared.longest_gap_sum_mm(chosen))
    _score, found, trials = evaluate(prepared, chosen, (gaps, least, most), SINGLES_REFINED)
    return true_scores(prepared, chosen, found), found, int(trials.sum())


# ----------------------------------------------- a pair that images the objective's back


def gaps_at_image(
    prepared: Prepared, chosen: np.ndarray, between_mm: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The gaps of pairs whose guide stands in their image of the objective's back, with the lenses
    ``between_mm`` (designs,) apart: (gaps (designs, 4), whether they can be so). To first order, at
    the light's one wavelength."""
    least = least_gaps(prepared, chosen)
    most = most_gaps(prepared, least)
    gaps = least.copy()
    gaps[:, 1] = between_mm
    first, second = prepared.matrix[chosen[:, 0]], prepared.matrix[chosen[:, 1]]
    # A ray from the middle of the objective's back, of slope 1: its height and slope on the way
    height = first[:, 0, 0] * gaps[:, 0] + first[:, 0, 1]
    slope = first[:, 1, 0] * gaps[:, 0] + first[:, 1, 1]
    height = height + slope * between_mm
    height, slope = (
        second[:, 0, 0] * height + second[:, 0, 1] * slope,
        second[:, 1, 0] * height + second[:, 1, 1] * slope,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        to_guide = -height / slope
    fits = np.isfinite(to_guide) & (to_guide >= least[:, 3]) & (to_guide <= most[:, 3])
    fits &= (between_mm >= least[:, 1]) & (between_mm <= least[:, 1] + FURTHEST_BETWEEN_MM)
    gaps[:, 3] = np.where(fits, to_guide, least[:, 3])
    fits &= gaps.sum(axis=1) <= prepared.longest_gap_sum_mm(chosen) + 1e-9
    return gaps, fits


def _scores_at_image(
    prepared: Prepared, chosen: np.ndarray, between_mm: np.ndarray, rays: Rays, soft_mm: float
) -> tuple[np.ndarray, np.ndarray]:
    """(scores, gaps) of pairs so far apart; a pair that cannot be so scores -1."""
    gaps, fits = gaps_at_image(prepared, chosen, between_mm)
    score = np.full(len(chosen), -1.0)
    if fits.any():
        score[fits] = scores(
            prepared.lenses, prepared.path, rays, chosen[fits], gaps[fits], ASSUMED, soft_mm
        )
    return score, gaps


def tuned_at_image(
    prepared: Prepared,
    chosen: np.ndarray,
    gaps: np.ndarray,
    rays: Rays,
    soft_mm: float,
    step_mm: float,
    stop_mm: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Pairs with the distance between their lenses searched from ``gaps``, by steps that are halved
    where neither way gains; the guide stays in the image: (scores, gaps, designs traced)."""
    between = gaps[:, 1].copy()
    best, found = _scores_at_image(prepared, chosen, between, rays, soft_mm)
    step = np.full(len(chosen), step_mm)
    traced = len(chosen)
    while (active := np.flatnonzero(step > stop_mm)).size:
        gained = np.zeros(len(chosen), dtype=bool)
        for way in (1.0, -1.0):
            left = active[~gained[active]]
            tried = between[left] + way * step[left]
            score, there = _scores_at_image(prepared, chosen[left], tried, rays, soft_mm)
            traced += len(left)
            better = score > best[left]
            places = left[better]
            best[places], found[places] = score[better], there[better]
            between[places], gained[places] = tried[better], True
        step[active[~gained[active]]] *= 0.5
    return np.maximum(best, 0.0), found, traced


def _look_task(
    prepared: Prepared, chosen: np.ndarray, ray_count: int
) -> tuple[np.ndarray, np.ndarray]:
    """The best score of each pair at ``LOOKED_AT`` distances between its lenses, with few photons,
    and that distance."""
    rays = source_rays(prepared.scene.source, 1, ray_count, LOOK_SEED)
    least = least_gaps(prepared, chosen)[:, 1]
    best, where = np.full(len(chosen), -1.0), least.copy()
    for share in np.linspace(0.0, 1.0, LOOKED_AT) ** 2:
        between = least + share * FURTHEST_BETWEEN_MM
        score, _gaps = _scores_at_image(prepared, chosen, between, rays, SOFT_EDGE_MM)
        better = score > best
        best[better], where[better] = score[better], between[better]
    return best, where


def _tune_task(
    prepared: Prepared, chosen: np.ndarray, between_mm: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    """Pairs searched finely from this far apart: (true scores, gaps, designs traced)."""
    gaps, _fits = gaps_at_image(prepared, chosen, between_mm)
    _score, gaps, traced = tuned_at_image(
        prepared, chosen, gaps, prepared.rays, SOFT_EDGE_MM, step_mm=4.0, stop_mm=0.1
    )
    return true_scores(prepared, chosen, gaps), gaps, traced


def _search_pairs_at_image(outcome, choice, workers, report, must_stop) -> None:
    prepared = workers.prepared
    front, back = prepared.slot_rows
    count = len(front) * len(back)
    outcome.combinations += count
    outcome.highest_bound_left = float("nan")  # none is worked out
    look, where = np.full(count, -1.0), np.zeros(count)
    penalty = (prepared.penalty[front][:, None] + prepared.penalty[back][None, :]).ravel()
    size_of_pair = np.repeat(first_sizes(prepared), len(back))
    # In a mixed order, so that a stopped search has looked at lenses of every kind
    mixed = np.random.default_rng(LOOK_SEED).permutation

    def pairs(places: np.ndarray) -> np.ndarray:
        return np.stack([front[places // len(back)], back[places % len(back)]], axis=1)

    def look_at(wanted: np.ndarray, ray_count: int, before: float, after: float) -> None:
        """Look at these pairs, or at a part of them if it is stopped."""
        at_once = PAIRS_AT_ONCE * SECOND_LOOK_RAYS // ray_count
        starts = range(0, len(wanted), at_once)
        for group in range(0, len(starts), workers.count):
            if must_stop():
                outcome.stopped = True
                return
            now = [
                wanted[start : start + at_once] for start in starts[group : group + workers.count]
            ]
            looked = workers.run(_look_task, [(pairs(each), ray_count) for each in now])
            for places, (score, between) in zip(now, looked):
                look[places], where[places] = score, between
                if ray_count == FIRST_LOOK_RAYS:
                    outcome.looked_up += len(places)
            done = min(1.0, (group + workers.count) / len(starts))
            _tell(report, outcome, before + (after - before) * done, "pairs")

    def best_of_each_size(share: float) -> np.ndarray:
        """This share of the pairs of each size of first lens, the best ones, and no fewer than are
        searched."""
        ranked = np.argsort(-(look - penalty))
        ranked = ranked[look[ranked] > 0.0]
        sizes = size_of_pair[ranked]
        kept = [ranked[sizes == size] for size in np.unique(sizes)]
        kept = [each[: max(SEARCHED_OF_SIZE, int(share * len(each)))] for each in kept]
        return np.concatenate(kept) if kept else ranked

    look_at(mixed(count), FIRST_LOOK_RAYS, 0.0, FIRST_SHARE)
    # What was looked at is searched even if it was stopped: it takes seconds, and gives a result
    if not outcome.stopped:
        again, first_look = mixed(best_of_each_size(LOOKED_AT_AGAIN)), look.copy()
        look[:] = -1.0  # by so few photons a pair cannot be compared with those looked at again
        look_at(again, SECOND_LOOK_RAYS, FIRST_SHARE, LOOK_SHARE)
        if not (look > 0.0).any():  # stopped before the first of them
            look[:] = first_look
    wanted = best_of_each_size(0.0)
    pieces = [
        (
            pairs(wanted[start : start + SEARCHED_AT_ONCE]),
            where[wanted[start : start + SEARCHED_AT_ONCE]],
        )
        for start in range(0, len(wanted), SEARCHED_AT_ONCE)
    ]
    for group in range(0, len(pieces), workers.count):
        now = pieces[group : group + workers.count]
        for (chosen, _between), found in zip(now, workers.run(_tune_task, now)):
            _take_in(outcome, choice, prepared, chosen, *found)
            outcome.looked_up -= len(chosen)
        done = min(1.0, (group + workers.count) / len(pieces))
        _tell(report, outcome, LOOK_SHARE + (1.0 - LOOK_SHARE) * done, "pairs")


# ------------------------------------------------------------------------------ both


def _take_in(
    outcome: SearchOutcome,
    choice: int,
    prepared: Prepared,
    chosen: np.ndarray,
    score: np.ndarray,
    gaps: np.ndarray,
    traced: int,
) -> None:
    """Hand designs whose gaps were searched to the outcome."""
    ranking = score - prepared.penalty[chosen].sum(axis=1)
    outcome.trials += traced
    outcome.tried += len(chosen)
    outcome.add(
        [
            Candidate(choice, tuple(rows.tolist()), tuple(gap.tolist()), float(value), float(rank))
            for rows, gap, value, rank in zip(chosen, gaps, score, ranking)
        ]
    )


def _tell(report: Progress, outcome: SearchOutcome, done: float, what: str) -> None:
    best = outcome.leaders[0].score if outcome.leaders else 0.0
    report(
        BOUNDS_SHARE + (1.0 - BOUNDS_SHARE) * min(done, 0.99),
        f"{outcome.tried + outcome.looked_up} {what} tried, best {100 * best:.1f} % in a mount",
    )
