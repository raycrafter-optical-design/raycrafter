"""The search for the lenses that put most of a light guide's light on a detector (#593).

``search_collection`` takes a scene (``collection_scene``) and returns about ten designs.

**Two lenses** are searched so that the result can say what was *not* found too. Every pair has
an upper bound (``collection_bounds``). Pairs are tried in the order of their bounds, the likely
ones first, each with its gaps searched (``collection_problem.evaluate``); once ten are found,
every pair whose bound is below the tenth is dropped untried. When none is left the search is
*complete*: no untried pair can reach the ten. Stopped earlier (``stop``, ``time_limit_s``), it
says how much it tried and the highest bound left.

**Three lenses** are far too many for that (10^9 triples). ``collection_triples`` sifts them with
look-up tables and the search refines the best of what it sifted: never proven.

**The score is a part of its own.** What this module needs of a task is a ``Prepared`` scene, an
upper bound for each pair and a function that scores a batch of designs. Another task (the
phantom's rays, spots instead of light) brings other ones; the order, the dropping, the
processes, the stop and the statement stay.

**Several processes.** Bounds and batches of designs go to worker processes, each with its own
copy of the prepared scene. A stop is looked for between batches, under a second apart.

It has no Qt code.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from raycrafter.core import collection_bounds
from raycrafter.core.collection_problem import (
    Prepared,
    evaluate,
    is_too_long,
    pair_starts,
    prepare,
)
from raycrafter.core.collection_scene import (
    CageCube,
    CollectionScene,
    ceiling,
    check_scene,
    cube_choices,
)

DESIGNS_WANTED = 10
LEADERS_KEPT = 30  # handed on to be refined and ranked with many rays
BATCH = 48  # pairs tried between two looks at the bounds, for each process
WORTH_MORE_STARTS = 0.9  # of the tenth best score: such a pair is tried again from more starts
MORE_STARTS = 8
MORE_REFINED = 4
LOWEST_BOUND = 0.02  # pairs that cannot deliver this share are never tried
BOUNDS_SHARE = 0.25  # of the progress bar
Progress = Callable[[float, str], None]

_prepared: Prepared | None = None  # a worker process's own copy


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
        With the search's few rays and soft detector edge.
    ranking : float
        The score less the makers' margins: what the search orders by.
    """

    choice: int
    chosen: tuple[int, ...]
    gaps: tuple[float, ...]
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
        One for each choice of cubes that was searched.
    leaders : list of Candidate
        The best found, best first.
    combinations : int
        How many pairs or triples of lenses (each way round) the scene allows, over all choices
        of cubes.
    tried : int
        How many of them had their gaps searched.
    looked_up : int
        Three lenses: how many were sifted with the look-up tables.
    trials : int
        Designs traced.
    complete : bool
        Two lenses: True if no untried pair's bound reaches the tenth best.
    highest_bound_left : float
        The highest bound among the pairs not tried (0 if there is none); NaN for three lenses,
        which have no bound of their own.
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

    @property
    def tenth_ranking(self) -> float:
        """The ranking a pair must beat to enter the ten best; -1 while there are fewer."""
        if len(self.leaders) < DESIGNS_WANTED:
            return -1.0
        return self.leaders[DESIGNS_WANTED - 1].ranking

    def add(self, found: Sequence[Candidate]) -> None:
        """Take in designs that were tried, keeping the best."""
        self.leaders = sorted([*self.leaders, *found], key=lambda each: -each.ranking)[
            :LEADERS_KEPT
        ]


def search_collection(
    scene: CollectionScene,
    progress: Progress | None = None,
    stop: Callable[[], bool] | None = None,
    processes: int = 1,
    time_limit_s: float | None = None,
    outer_lenses: tuple[int, int] | None = None,
) -> SearchOutcome:
    """Search a scene's lens slots for the designs that deliver most light.

    Parameters
    ----------
    scene : CollectionScene
    progress : callable, optional
        Called with the fraction done (0 to 1; a guess) and what is being done.
    stop : callable, optional
        Asked between batches; once it returns True the search ends with the best so far.
    processes : int
        How many processes trace.
    time_limit_s : float, optional
        The search ends as if stopped after this long.
    outer_lenses : (int, int), optional
        Three lenses: how many first and last lenses are sifted (``collection_triples``).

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
    outcome.complete = len(scene.slots) == 2  # until it is stopped; three lenses never are
    for number, choice in enumerate(choices):

        def report(fraction: float, text: str, number: int = number) -> None:
            cubes = [part.part for part in choices[number].parts if isinstance(part, CageCube)]
            where = f" ({', '.join(cubes)})" if len(choices) > 1 else ""
            progress((number + fraction) / len(choices), text + where)

        report(0.0, "Reading the lenses")
        prepared = prepare(choice)
        outcome.prepared.append(prepared)
        with _Workers(prepared, processes) as workers:
            if prepared.slot_count == 2:
                _search_pairs(outcome, number, workers, report, must_stop)
            else:
                # imported here, as that module uses this one's workers
                from raycrafter.core import collection_triples

                few = outer_lenses or (
                    collection_triples.FIRST_LENSES,
                    collection_triples.LAST_LENSES,
                )
                collection_triples.search_triples(outcome, number, workers, report, must_stop, few)
        if outcome.stopped:
            outcome.complete = False
            break
    outcome.seconds = time.perf_counter() - started
    return outcome


class _Workers:
    """The processes that trace for one prepared scene; with one process, this one does."""

    def __init__(self, prepared: Prepared, processes: int) -> None:
        self.prepared = prepared
        self.count = max(1, processes)
        self._pool: Executor | None = None

    def __enter__(self) -> _Workers:
        _set_prepared(self.prepared)
        if self.count > 1:
            self._pool = ProcessPoolExecutor(
                self.count, initializer=_set_prepared, initargs=(self.prepared,)
            )
        return self

    def __exit__(self, *error: object) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)

    def run(self, task: Callable, pieces: Sequence[tuple]) -> list:
        """``task(*piece)`` of every piece, in order."""
        if self._pool is None:
            return [task(*piece) for piece in pieces]
        return [future.result() for future in [self._pool.submit(task, *piece) for piece in pieces]]

    def split(self, items: np.ndarray, pieces_each: int = 1) -> list[np.ndarray]:
        """An array in pieces for the processes."""
        return [piece for piece in np.array_split(items, self.count * pieces_each) if len(piece)]


def _set_prepared(prepared: Prepared) -> None:
    global _prepared
    _prepared = prepared


def prepared_here() -> Prepared:
    """The prepared scene of this process's tasks."""
    assert _prepared is not None
    return _prepared


def _first_bounds_task(rows: np.ndarray) -> np.ndarray:
    return collection_bounds.first_slot_bounds(prepared_here(), rows)


def _last_bounds_task(rows: np.ndarray) -> np.ndarray:
    return collection_bounds.last_slot_bounds(prepared_here(), rows)


def slot_bounds(workers: _Workers, report: Progress, must_stop: Callable[[], bool]) -> tuple | None:
    """The bounds of the first slot's and the last slot's rows; None if stopped meanwhile."""
    prepared = workers.prepared
    report(0.0, "Working out what each lens can do at best")
    first = np.concatenate(
        workers.run(
            _first_bounds_task, [(piece,) for piece in workers.split(prepared.slot_rows[0])]
        )
    )
    last = []
    pieces = workers.split(prepared.slot_rows[-1], 8)
    for start in range(0, len(pieces), workers.count):
        if must_stop():
            return None
        last += workers.run(
            _last_bounds_task, [(piece,) for piece in pieces[start : start + workers.count]]
        )
        report(
            BOUNDS_SHARE * (start + workers.count) / len(pieces),
            "Working out what each lens can do at best",
        )
    return first, np.concatenate(last)


def _pairs_task(chosen: np.ndarray, worth: float, seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Score pairs with their gaps found; those near the ten best again from more starts."""
    prepared = prepared_here()
    score, gaps, trials = evaluate(prepared, chosen, pair_starts(prepared, chosen, 0, seed))
    score[is_too_long(prepared, chosen)] = 0.0
    ranking = score - prepared.penalty[chosen].sum(axis=1)
    again = np.flatnonzero((ranking >= worth) & (score > 0.0))
    if len(again):
        more = pair_starts(prepared, chosen[again], MORE_STARTS, seed)
        score2, gaps2, trials2 = evaluate(prepared, chosen[again], more, MORE_REFINED)
        better = score2 > score[again]
        score[again] = np.where(better, score2, score[again])
        gaps[again] = np.where(better[:, None], gaps2, gaps[again])
        trials = trials.copy()
        trials[again] += trials2
    return score, gaps, int(trials.sum())


def trial_order(prepared: Prepared, bound: np.ndarray) -> np.ndarray:
    """The pairs (as flat numbers into ``bound``) in the order they are tried: by their bound,
    rounded to a tenth, and among equals as a designer would try them: aspheres, wide lenses and
    strong ones first, with the steeper side towards the cubes. The true ten best stood among
    the first 44 to 80 pairs of this order in Job 24's tests."""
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
    return order[bound.ravel()[order] > LOWEST_BOUND]


def _search_pairs(
    outcome: SearchOutcome,
    choice: int,
    workers: _Workers,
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
    batch = 0
    while True:
        order = order[flat_bound[order] >= outcome.tenth_ranking]
        if not len(order):
            break
        if must_stop():
            outcome.stopped = True
            break
        now, order = order[: BATCH * workers.count], order[BATCH * workers.count :]
        chosen = np.stack([front[now // len(back)], back[now % len(back)]], axis=1)
        worth = WORTH_MORE_STARTS * max(outcome.tenth_ranking, 0.0)
        pieces = [(piece, worth, batch) for piece in workers.split(chosen)]
        found = []
        for piece, (score, gaps, trials) in zip(pieces, workers.run(_pairs_task, pieces)):
            outcome.trials += trials
            for lenses, value, gap in zip(piece[0], score, gaps):
                ranking = float(value - prepared.penalty[lenses].sum())
                found.append(
                    Candidate(
                        choice, tuple(lenses.tolist()), tuple(gap.tolist()), float(value), ranking
                    )
                )
        outcome.tried += len(now)
        outcome.add(found)
        batch += 1
        best = outcome.leaders[0].score if outcome.leaders else 0.0
        done = BOUNDS_SHARE + (1.0 - BOUNDS_SHARE) * (1.0 - len(order) / at_first)
        report(min(done, 0.99), f"{outcome.tried} pairs tried, best {100 * best:.1f} %")
    left = (
        flat_bound[order[flat_bound[order] >= outcome.tenth_ranking]] if len(order) else np.empty(0)
    )
    untried_bound = (
        float(left.max()) if len(left) else _highest_untried(flat_bound, outcome.tenth_ranking)
    )
    outcome.highest_bound_left = max(outcome.highest_bound_left, untried_bound)


def _highest_untried(flat_bound: np.ndarray, tenth: float) -> float:
    """With every pair that could reach the ten tried: the highest bound of those dropped."""
    dropped = flat_bound[flat_bound < tenth]
    return float(dropped.max()) if len(dropped) and math.isfinite(tenth) else 0.0
