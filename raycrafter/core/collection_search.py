"""The search for the lenses that put most of a light guide's light on a detector (#593).

``search_collection`` takes a scene (``collection_scene``) and returns about ten designs.

**Two lenses** are searched so that the result can say what was *not* found too. Every pair has
an upper bound (``collection_bounds``). Pairs are tried in the order of their bounds, the likely
ones first, each with its gaps searched (``collection_problem.evaluate``); once ten are found,
every pair whose bound is below the tenth, or hardly above it (``HARDLY_BETTER``), is dropped
untried. When none is left the search is *complete*: no untried pair can bring more than the tenth,
but for that. With no cube between the lenses the bounds rule out
too few, and most pairs are passed over after a first look at a few gaps (``LEAST_LOOK``): that is no
bound, and the result says so. Stopped earlier (``stop``, ``time_limit_s``), it says how much it
tried and the highest bound left.

**Three and four lenses** are far too many for that (10^9 triples). ``collection_triples`` sifts
three with look-up tables, in the placing the scene gives, and refines the best of what it sifted.
``collection_growth`` then builds designs up from those with fewer lenses, one lens added or
changed at a time, in every placing of the lenses among the cubes that the scene allows. Never complete.

**The score is a part of its own.** What this module needs of a task is a ``Prepared`` scene, an
upper bound for each pair and a function that scores a batch of designs. Another task (the
phantom's rays, spots instead of light) brings other ones; the order, the dropping, the
threads, the stop and the statement stay.

**Several threads.** Bounds and batches of designs go to a pool of threads: the kernels let go of
Python's lock, so these trace at the same time. (Processes would each need a copy of everything,
would run a user's script again unless it is guarded, and would be left behind when the search is
killed.) A stop is looked for between batches, about a second apart.

It has no Qt code.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from raycrafter.core import collection_bounds
from raycrafter.core.collection_problem import (
    Prepared,
    evaluate,
    first_look,
    pair_starts,
    prepare,
    true_scores,
)
from raycrafter.core.collection_scene import (
    CageCube,
    CollectionScene,
    ceiling,
    check_scene,
    cube_choices,
)
from raycrafter.core.collection_sizes import KEPT_OF_SIZE, compares_sizes, first_sizes, size_of

DESIGNS_WANTED = 10
FEWER_KEPT = 4  # the same of each smaller number of lenses
LEADERS_KEPT = 30  # handed on to be refined and ranked with many rays
# Pairs tried between two looks at the bounds and the tenth best. Not so many for each thread: what
# is dropped or passed over depends on it, and the result may not depend on the computer
BATCH = 192
WORTH_MORE_STARTS = 0.9  # of the tenth best score: such a pair is tried again from more starts
MORE_STARTS = 8
# A pair that brings this share of what its glass and coatings let through has hardly a ray left to
# win, and is not tried again. A small guide has thousands of such pairs near the tenth best
ALL_THROUGH = 0.98
# With no cube between two lenses hardly a pair's bound is low: 425,000 pairs would need their gaps
# searched, 15 minutes. After this many a pair is first looked at at a few gaps, and passed over if
# that gives less than this share of the tenth best. Not proven: in twenty scenes searched in full
# the pairs of the ten best gave 0.46 of it or more (log/collection.md)
SEARCHED_ALL, LEAST_LOOK = 20_000, 0.2
MORE_REFINED = 4
# A pair is tried only if its bound is above the tenth best by more than this, 0.2 points. Behind a
# small guide 21,000 pairs may bring the 98.01 % of the very best, and ten that bring 98.01 % are
# soon found: the search went on for minutes, for nothing
HARDLY_BETTER = 0.002
# The same for the best with each size of first lens (``collection_sizes``), which is for comparison
# only: once it has not changed for ``QUIET_OF_SIZE`` batches, its pairs count for the ten best alone
HARDLY_BETTER_OF_SIZE, QUIET_OF_SIZE = 0.01, 6
LOWEST_BOUND = 0.02  # pairs that cannot deliver this share are never tried
BOUNDS_SHARE = 0.25  # of the progress bar
TRIPLES_SHARE = 0.4  # of the rest: three lenses in the placing given, before others are grown
Progress = Callable[[float, str], None]


@dataclass
class Candidate:
    """A design the search tried.

    Attributes
    ----------
    choice : int
        Which choice of cubes (``SearchOutcome.prepared``).
    chosen : tuple of int
        The row of the lens in each slot.
    gaps : tuple of float
        As ``collection_trace`` has them.
    score : float
        ``collection_problem.true_scores``: the share delivered in a mount.
    ranking : float
        The score less the suppliers' margins: what the search orders by.
    """

    choice: int
    chosen: tuple[int, ...]
    gaps: tuple[float, ...]
    score: float
    ranking: float


@dataclass(frozen=True)
class PlacingFound:
    """The best design found in one placing of the lenses among the cubes.

    Attributes
    ----------
    scene : CollectionScene
        The placing. It may have fewer lenses than were asked for: larger designs are grown from it.
    score, ranking : float
        As ``Candidate``'s, before the last tuning.
    """

    scene: CollectionScene
    score: float
    ranking: float


@dataclass
class SearchOutcome:
    """What a search tried and found, before its leaders are refined and checked
    (``collection_results``).

    Attributes
    ----------
    scene : CollectionScene
    ceiling : float
        ``collection_scene.ceiling``.
    prepared : list of Prepared
        One for each choice of cubes that was searched, and with more than two lenses for each
        placing of them among the cubes: its ``scene`` says where each lens and cube stands.
    leaders : list of Candidate
        The best found, best first.
    combinations : int
        How many groups of lenses (each way round) the scene allows, over all choices of cubes
        and placings.
    tried : int
        How many of them had their gaps searched; with more than two lenses those of fewer
        lenses on the way are counted too, and a design met twice counts twice.
    looked_up : int
        How many were looked at, at a few gaps each, and not searched further. With two lenses
        only where no cube stands between them and there are very many (``SEARCHED_ALL``).
    trials : int
        Designs traced.
    complete : bool
        Two lenses: True if no untried pair's bound is above the tenth best (``HARDLY_BETTER``),
        whatever the size of its first lens (``by_size`` is not proven to be the best). One that was looked at
        counts as tried, though it may still be better.
    highest_bound_left : float
        The highest bound among the pairs not tried (0 if there is none); NaN for more lenses,
        which have no bound of their own.
    placings : list of PlacingFound
        More than two lenses: the best of each placing, those with fewer lenses too.
    fewer : dict
        More than two lenses: by each smaller number of lenses the ``FEWER_KEPT`` best that the
        search found on its way, each with the placing it stands in (its ``choice`` is not used).
    by_size : dict
        Behind an objective: by each size of the first lens (``collection_sizes``) the
        ``KEPT_OF_SIZE`` best designs, by their choice and lenses.
    fewer_by_size : dict
        The same of designs with fewer lenses than were asked for, each with the placing it stands in.
    orders_left_out : int
        Five lenses: orders among the cubes that were not tried, as they do much worse with four.
    stopped : bool
        True if it was stopped, or its time ran out.
    seconds : float
    """

    scene: CollectionScene
    ceiling: float
    prepared: list[Prepared] = field(default_factory=list)
    leaders: list[Candidate] = field(default_factory=list)
    combinations: int = 0
    tried: int = 0
    looked_up: int = 0
    trials: int = 0
    complete: bool = False
    highest_bound_left: float = 0.0
    stopped: bool = False
    seconds: float = 0.0
    placings: list[PlacingFound] = field(default_factory=list)
    fewer: dict[int, list[tuple[Prepared, Candidate]]] = field(default_factory=dict)
    by_size: dict[int, dict[tuple[int, tuple[int, ...]], Candidate]] = field(default_factory=dict)
    fewer_by_size: dict[int, list[tuple[Prepared, Candidate]]] = field(default_factory=dict)
    orders_left_out: int = 0

    @property
    def tenth_ranking(self) -> float:
        """The ranking a pair must beat to enter the ten best; -1 while there are fewer."""
        if len(self.leaders) < DESIGNS_WANTED:
            return -1.0
        return self.leaders[DESIGNS_WANTED - 1].ranking

    def add(self, found: Sequence[Candidate]) -> None:
        """Take in designs that were tried, keeping the best; one that delivers nothing, or is
        longer than the scene allows (``true_scores``), is none."""
        some_light = [each for each in found if each.score > 0.0]
        self.leaders = sorted([*self.leaders, *some_light], key=lambda each: -each.ranking)[
            :LEADERS_KEPT
        ]
        if self.prepared and compares_sizes(self.scene):
            for each in some_light:
                self._add_to_size(each)

    def _add_to_size(self, found: Candidate) -> None:
        """Take in a design among the best with its size of first lens."""
        first = self.prepared[found.choice].rows[found.chosen[0]]
        mine = self.by_size.setdefault(size_of(first.diameter_mm), {})
        key = found.choice, found.chosen
        if key in mine and mine[key].ranking >= found.ranking:
            return
        mine[key] = found
        if len(mine) > KEPT_OF_SIZE:
            del mine[min(mine, key=lambda each: mine[each].ranking)]

    def best_of_size(self, size: int) -> float:
        """The best ranking found with a size of first lens; -1 while there is none."""
        return max((each.ranking for each in self.by_size.get(size, {}).values()), default=-1.0)

    def add_fewer(self, prepared: Prepared, found: Sequence[Candidate]) -> None:
        """Take in designs with fewer lenses than were asked for, all of one placing."""
        known = self.fewer.setdefault(prepared.slot_count, [])
        known += [(prepared, each) for each in found if each.score > 0.0]
        known.sort(key=lambda each: -each[1].ranking)
        del known[FEWER_KEPT:]

    def add_fewer_by_size(self, prepared: Prepared, found: Sequence[Candidate]) -> None:
        """Take in the same among the best with their size of first lens, each group of lenses once."""
        for each in found:
            if each.score <= 0.0:
                continue
            size = size_of(prepared.rows[each.chosen[0]].diameter_mm)
            known = self.fewer_by_size.setdefault(size, [])
            known.append((prepared, each))
            known.sort(key=lambda one: -one[1].ranking)
            met = set()
            once = []
            for placing, one in known:
                if (id(placing), one.chosen) not in met:
                    met.add((id(placing), one.chosen))
                    once.append((placing, one))
            self.fewer_by_size[size] = once[:KEPT_OF_SIZE]

    def add_once(self, found: Sequence[Candidate]) -> None:
        """``add`` for designs that may have been met before: each is kept once, with the better
        of its gaps."""
        known = {(each.choice, each.chosen): each for each in self.leaders}
        for each in found:
            before = known.get((each.choice, each.chosen))
            if before is None or each.ranking > before.ranking:
                known[each.choice, each.chosen] = each
        self.leaders = []
        self.add(list(known.values()))


def search_collection(
    scene: CollectionScene,
    progress: Progress | None = None,
    stop: Callable[[], bool] | None = None,
    threads: int = 1,
    time_limit_s: float | None = None,
    outer_lenses: tuple[int, int] | None = None,
    on_better: Callable[[Prepared, Candidate], None] | None = None,
) -> SearchOutcome:
    """Search a scene's lens slots for the designs that deliver most light.

    Parameters
    ----------
    scene : CollectionScene
    progress : callable, optional
        Called with the fraction done (0 to 1; a guess) and what is being done.
    stop : callable, optional
        Asked between batches; once it returns True the search ends with the best so far.
    threads : int
        How many threads trace at the same time.
    time_limit_s : float, optional
        The search ends as if stopped after this long.
    outer_lenses : (int, int), optional
        Three lenses: how many first and last lenses are sifted (``collection_triples``).
    on_better : callable, optional
        Called with each design that is the best so far, and the scene it was found in.

    Raises
    ------
    ValueError
        If the scene cannot be served (``collection_scene.check_scene``, ``prepare``).
    """
    check_scene(scene)
    started = time.perf_counter()
    progress = progress or (lambda fraction, text: None)

    def must_stop() -> bool:
        late = time_limit_s is not None and time.perf_counter() - started > time_limit_s
        return late or (stop is not None and stop())

    choices = cube_choices(scene)
    outcome = SearchOutcome(scene, ceiling(scene), highest_bound_left=0.0)
    # Until it is stopped; more lenses never are, nor pairs of which most are only looked at
    outcome.complete = len(scene.slots) <= 2 and not scene.images_back
    best: list[Candidate | None] = [None]  # that ``on_better`` was last told of
    furthest = [0.0]  # the progress told last: a guess that turns out too high waits
    for number, choice in enumerate(choices):

        def report(fraction: float, text: str, number: int = number) -> None:
            cubes = [part.part for part in choices[number].parts if isinstance(part, CageCube)]
            where = f" ({', '.join(cubes)})" if len(choices) > 1 else ""
            leader = outcome.leaders[0] if outcome.leaders else None
            if on_better is not None and leader is not None and leader is not best[0]:
                best[0] = leader
                on_better(outcome.prepared[leader.choice], leader)
            furthest[0] = max(furthest[0], (number + fraction) / len(choices))
            progress(furthest[0], text + where)

        report(0.0, "Reading the lenses")
        prepared = prepare(choice)
        place = len(outcome.prepared)
        outcome.prepared.append(prepared)
        with Workers(prepared, threads) as workers:
            # imported here, as these modules use this one's workers
            from raycrafter.core import collection_growth, collection_into_guide, collection_triples

            if collection_into_guide.is_into_guide(prepared):
                collection_into_guide.search_into_guide(outcome, place, workers, report, must_stop)
            elif prepared.slot_count == 2:
                _search_pairs(outcome, place, workers, report, must_stop)
            else:
                if prepared.slot_count == 3:
                    few = outer_lenses or (
                        collection_triples.FIRST_LENSES,
                        collection_triples.LAST_LENSES,
                    )
                    collection_triples.search_triples(
                        outcome,
                        place,
                        workers,
                        _part_of_bar(report, 0.0, TRIPLES_SHARE),
                        must_stop,
                        few,
                    )
                grown_from = TRIPLES_SHARE if prepared.slot_count == 3 else 0.0
                if not outcome.stopped:
                    collection_growth.search_growing(
                        outcome, place, workers, _part_of_bar(report, grown_from, 1.0), must_stop
                    )
        if outcome.stopped:
            outcome.complete = False
            break
    outcome.seconds = time.perf_counter() - started
    return outcome


def _part_of_bar(report: Progress, start: float, end: float) -> Progress:
    """``report`` for a step of the search that takes this part of the bar behind the bounds."""

    def told(fraction: float, text: str) -> None:
        if fraction >= BOUNDS_SHARE:
            share = (fraction - BOUNDS_SHARE) / (1.0 - BOUNDS_SHARE)
            fraction = BOUNDS_SHARE + (1.0 - BOUNDS_SHARE) * (start + (end - start) * share)
        report(fraction, text)

    return told


class Workers:
    """The threads that trace for one prepared scene; no more than the computer has cores."""

    def __init__(self, prepared: Prepared, threads: int) -> None:
        self.prepared = prepared
        self.count = max(1, min(threads, os.cpu_count() or 1))
        self._pool = ThreadPoolExecutor(self.count, thread_name_prefix="collection-search")

    def __enter__(self) -> Workers:
        return self

    def __exit__(self, *error: object) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)

    def run(self, task: Callable, pieces: Sequence[tuple]) -> list:
        """``task(prepared, *piece)`` of every piece, in order."""
        futures = [self._pool.submit(task, self.prepared, *piece) for piece in pieces]
        return [future.result() for future in futures]

    def split(self, items: np.ndarray, pieces_each: int = 1) -> list[np.ndarray]:
        """An array in pieces for the threads."""
        return [piece for piece in np.array_split(items, self.count * pieces_each) if len(piece)]


def slot_bounds(workers: Workers, report: Progress, must_stop: Callable[[], bool]) -> tuple | None:
    """The bounds of the first slot's and the last slot's rows; None if stopped meanwhile."""
    slots = workers.prepared.slot_rows[0], workers.prepared.slot_rows[-1]
    done, whole = 0, sum(len(rows) for rows in slots)
    both = []
    for is_last, rows in enumerate(slots):
        report(BOUNDS_SHARE * done / whole, "Working out what each lens can do at best")
        looks = [(piece, bool(is_last)) for piece in workers.split(rows)]
        look = np.concatenate(workers.run(collection_bounds.first_look, looks))
        bounds = np.zeros(len(rows))
        places = workers.split(np.arange(len(rows)), 32)  # small, so that a stop is quick
        for start in range(0, len(places), workers.count):
            if must_stop():
                return None
            now = places[start : start + workers.count]
            pieces = [(rows[each], bool(is_last), look[each], look.max()) for each in now]
            for each, found in zip(now, workers.run(collection_bounds.slot_bounds, pieces)):
                bounds[each] = found
                done += len(each)
            report(BOUNDS_SHARE * done / whole, "Working out what each lens can do at best")
        both.append(bounds)
    return tuple(both)


def _pairs_task(
    prepared: Prepared, chosen: np.ndarray, worth: float, seed: int, least_look: float = 0.0
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Search the gaps of pairs, those near the ten best again from more starts; then their
    true scores. A pair that gives less than ``least_look`` at every start is passed over and
    scores 0. Returned: the scores, the gaps, the designs traced, the pairs passed over."""
    if least_look > 0.0:
        starts = pair_starts(prepared, chosen, 0, seed)
        look = first_look(prepared, chosen, starts[0])
        near = np.flatnonzero(look >= least_look)
        score, gaps = np.zeros(len(chosen)), starts[1].copy()
        traced = starts[0].shape[0] * starts[0].shape[1]
        if len(near):
            score[near], gaps[near], more_traced, _ = _pairs_task(
                prepared, chosen[near], worth, seed
            )
            traced += more_traced
        return score, gaps, traced, len(chosen) - len(near)
    score, gaps, trials = evaluate(prepared, chosen, pair_starts(prepared, chosen, 0, seed))
    is_near = score - prepared.penalty[chosen].sum(axis=1) >= worth
    has_more = score < ALL_THROUGH * prepared.head_on[chosen].prod(axis=1)
    again = np.flatnonzero(is_near & has_more)
    if len(again):
        more = pair_starts(prepared, chosen[again], MORE_STARTS, seed)
        score2, gaps2, trials2 = evaluate(prepared, chosen[again], more, MORE_REFINED)
        gaps[again] = np.where((score2 > score[again])[:, None], gaps2, gaps[again])
        trials = trials.copy()
        trials[again] += trials2
    return true_scores(prepared, chosen, gaps), gaps, int(trials.sum()), 0


def trial_order(prepared: Prepared, bound: np.ndarray) -> np.ndarray:
    """The pairs (as flat numbers into ``bound``) in the order they are tried: by their bound,
    rounded to a tenth, and among equals as a designer would try them: aspheres, wide lenses and
    strong ones first, with the steeper side towards the cubes. The true ten best stood among
    the first 44 to 80 pairs of this order in Job 24's tests. One batch comes before them all: the
    pairs of the very highest bounds. Behind a small guide they bring just that, and the search is
    over; in the order of liking, those with the best coatings came late."""
    lenses = prepared.lenses
    every = np.arange(len(prepared.rows))
    front_curve = np.abs(lenses.curvature_per_mm[every, 0])
    back_curve = np.abs(lenses.curvature_per_mm[every, lenses.surface_count - 1])
    is_asphere = (lenses.term_count > 0).any(axis=1) | (lenses.conic != 0.0).any(axis=1)
    focal = np.array([row.focal_length_mm for row in prepared.rows])
    diameter = np.array([row.diameter_mm for row in prepared.rows])
    base = is_asphere + diameter / diameter.max() + np.minimum(0.5 * diameter / focal, 0.8)
    same = 0.5 * (np.abs(back_curve - front_curve) < 1e-9)
    as_first = (base + (back_curve > front_curve + 1e-9) + same)[prepared.slot_rows[0]]
    as_last = (base + (front_curve > back_curve + 1e-9) + same)[prepared.slot_rows[-1]]
    liking = (as_first[:, None] + as_last[None, :]) / 10.0
    order = np.argsort(-(np.round(bound, 1) + 0.09 * liking).ravel(), kind="stable")
    order = order[bound.ravel()[order] > LOWEST_BOUND]
    highest = np.argsort(-np.round(bound.ravel()[order], 4), kind="stable")[:BATCH]
    return np.concatenate([order[highest], np.delete(order, highest)])


def _next_batch(order: np.ndarray, sizes: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """The next ``BATCH`` pairs to try, and the others: the first of ``order``, or as many of each
    size of first lens, so that the best of each is known early and its poor pairs are dropped."""
    if sizes is None:
        return order[:BATCH], order[BATCH:]
    of_each = [np.flatnonzero(sizes == size) for size in np.unique(sizes)]
    chosen = np.sort(np.concatenate([places[: BATCH // len(of_each)] for places in of_each]))
    return order[chosen], np.delete(order, chosen)


def _search_pairs(
    outcome: SearchOutcome,
    choice: int,
    workers: Workers,
    report: Progress,
    must_stop: Callable[[], bool],
) -> None:
    """Search one choice of cubes for two lenses, adding to ``outcome``."""
    prepared = workers.prepared
    front, back = prepared.slot_rows
    outcome.combinations += len(front) * len(back)
    bounds = slot_bounds(workers, report, must_stop)
    if bounds is None:
        outcome.stopped = True
        outcome.highest_bound_left = max(outcome.highest_bound_left, 1.0)
        return
    bound = collection_bounds.pair_bounds(prepared, *bounds)
    flat_bound = bound.ravel()
    order = trial_order(prepared, bound)
    at_first = max(len(order), 1)
    is_tried = np.zeros(len(flat_bound), dtype=bool)
    has_cubes = any(prepared.scene.spacers)
    sizes = first_sizes(prepared) if compares_sizes(prepared.scene) else None
    settled: dict[int, tuple[float, int]] = {}  # the best of each size, and the batch it is from
    batch = 0
    while True:
        least = np.full(len(front), outcome.tenth_ranking + HARDLY_BETTER)
        for size in [] if sizes is None else np.unique(sizes).tolist():
            # Or the best with its size of first lens, until that has not changed for a while
            now_best, before, since = outcome.best_of_size(size), *settled.get(size, (-1.0, batch))
            if now_best > before + HARDLY_BETTER:
                before, since = now_best, batch
            settled[size] = before, since
            if now_best < 0.0 or batch - since < QUIET_OF_SIZE:
                of_size = now_best + HARDLY_BETTER_OF_SIZE
                least[sizes == size] = min(outcome.tenth_ranking + HARDLY_BETTER, of_size)
        order = order[flat_bound[order] >= least[order // len(back)]]
        if not len(order):
            break
        if must_stop():
            outcome.stopped = True
            break
        now, order = _next_batch(order, None if sizes is None else sizes[order // len(back)])
        chosen = np.stack([front[now // len(back)], back[now % len(back)]], axis=1)
        worth = WORTH_MORE_STARTS * max(outcome.tenth_ranking, 0.0)
        least_look = 0.0
        if not has_cubes and outcome.tried + outcome.looked_up >= SEARCHED_ALL:
            least_look = LEAST_LOOK * max(outcome.tenth_ranking, 0.0)
        pieces = [(piece, worth, batch, least_look) for piece in workers.split(chosen)]
        found = []
        for piece, (score, gaps, trials, passed) in zip(pieces, workers.run(_pairs_task, pieces)):
            outcome.trials += trials
            outcome.looked_up += passed
            outcome.tried -= passed
            for lenses, value, gap in zip(piece[0], score, gaps):
                ranking = float(value - prepared.penalty[lenses].sum())
                found.append(
                    Candidate(
                        choice, tuple(lenses.tolist()), tuple(gap.tolist()), float(value), ranking
                    )
                )
        outcome.tried += len(now)
        is_tried[now] = True
        outcome.add(found)
        batch += 1
        best = outcome.leaders[0].score if outcome.leaders else 0.0
        done = BOUNDS_SHARE + (1.0 - BOUNDS_SHARE) * (1.0 - len(order) / at_first)
        report(
            min(done, 0.99),
            f"{outcome.tried + outcome.looked_up} pairs tried, best {100 * best:.1f} % in a mount",
        )
    if not is_tried.all():
        left = float(flat_bound[~is_tried].max())
        outcome.highest_bound_left = max(outcome.highest_bound_left, left)
