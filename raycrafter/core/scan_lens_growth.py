"""Four and five lenses in the search for a scan lens (#593): grown from fewer, and begun from
arrangements that growth does not lead to.

There are some 10^11 ways to fill five places, so not all can be tried. ``larger_designs`` starts from

- **the best with one lens fewer**, each with every kind of lens added in every place;
- **a diverging lens first**, close to the scanner, and converging lenses behind it: it spreads the
  beams before the others level them, which gives room and flattens the image. Such lenses are drawn
  at random, with every lens tried as the last;
- **two equal achromats side by side as the last two**, with single lenses in front, drawn at random
  too: they share the bending and are one part to buy.

The first and the other two go on **apart**: designs grown from good ones are good at once, and would
crowd out beginnings that lead further (75 mm with any coating: four lenses begun anew are better, 0.038
waves against 0.045, and five grown from both kinds of four reach 0.033 instead of 0.038).

The third-order sums choose which are traced; the best of each *pattern* (the order of converging and
diverging lenses) have their gaps and mirror moved, so that no pattern crowds out the others early.
Then one lens is exchanged at a time for every other, as with three lenses. A better design may exist.
It has no Qt code.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np

from raycrafter.core.lens_search import Progress, Stop
from raycrafter.core.scan_lens_combinations import (
    ROWS_AT_A_TIME,
    BestSums,
    Designs,
    in_one_place,
    no_designs,
    polished,
    traced_designs,
    with_gaps_to_move,
)
from raycrafter.core.scan_lens_task import ScanTask
from raycrafter.core.tube_lens_result import FoundDesign

GROWN_FROM, GROWN_OF_EACH_PATTERN = 40, 8  # designs with one lens fewer that a lens is added to
TRACED_PER_PLACE = 12  # of the lenses added in one place of one design, those that are traced
# Where the gaps in front of an added lens, and those of the lenses drawn at random, start, as shares
# of the focal length (0: as close as the lenses may stand)
ADDED_GAP_SHARES = (0.0, 0.15)
DRAWN_GAP_SHARES = (0.0, 0.0, 0.05, 0.12, 0.25, 0.45)
DIVERGING_FIRST = 60_000  # fronts drawn, each with every last lens
EQUAL_PAIRS = 1_500_000  # designs drawn
TRACED_OF_DRAWN = 12_000
POLISHED, POLISHED_OF_EACH_PATTERN = 600, 60
POLISH_ROUNDS = 12
SWAP_BEAM, SWAP_OF_EACH_PATTERN, SWAP_SWEEPS, TRACED_PER_SWAP = 60, 8, 10, 8
SWAP_POLISH_ROUNDS = 6
KEPT = 3000  # designs of one number of lenses
FRONTS_AT_ONCE = 2_000
MIRROR_NEARER = 0.5  # where the mirror starts: see ``ScanTask``
SEED = 593
# Designs of each number of lenses that are judged as built: the best on paper is often not the best
# to build, and the advice compares the best of each (75 mm at 920 nm: the third on paper of three
# lenses is .94 as built, the first .90)
BUILT_OF_EACH_COUNT = 4
EXCHANGING = "exchanging one lens at a time"


def with_enough_of_each(
    chosen: Sequence[FoundDesign], designs: Sequence[FoundDesign]
) -> list[FoundDesign]:
    """The chosen designs and the first ``BUILT_OF_EACH_COUNT`` of each number of lenses, in the
    order of ``designs``."""
    wanted = {id(design) for design in chosen}
    seen: Counter = Counter()
    for design in designs:
        seen[len(design.parts)] += 1
        if seen[len(design.parts)] <= BUILT_OF_EACH_COUNT:
            wanted.add(id(design))
    return [design for design in designs if id(design) in wanted]


def _to_move(task: ScanTask) -> ScanTask:
    """The task for judging combinations whose gaps and mirror are still to be moved."""
    return replace(with_gaps_to_move(task), mirror_nearer=MIRROR_NEARER)


def patterns_of(task: ScanTask, combination: np.ndarray) -> np.ndarray:
    """The order of converging (1) and diverging (0) lenses of each combination, as one number."""
    converges = task.lenses.power[combination, task.light.reference] > 0.0
    return (converges * 2 ** np.arange(combination.shape[1])).sum(axis=1)


def varied(task: ScanTask, designs: Designs, count: int, of_each: int) -> Designs:
    """The ``count`` best designs, and the ``of_each`` best of each pattern."""
    ordered = designs.best(len(designs))
    if not len(ordered):
        return ordered
    pattern = patterns_of(task, ordered.combination)
    chosen = np.arange(len(ordered)) < count
    for each in np.unique(pattern):
        chosen[np.where(pattern == each)[0][:of_each]] = True
    return ordered.take(np.where(chosen)[0])


def with_one_more(task: ScanTask, designs: Designs, pool: np.ndarray) -> Designs:
    """Each design with each lens of ``pool`` added in each place: the best by the third-order sums,
    traced."""
    to_move = _to_move(task)
    lens_count = designs.combination.shape[1]
    found = no_designs(lens_count + 1)
    for place in range(lens_count + 1):
        combination = np.insert(designs.combination, place, 0, axis=1)
        for share in ADDED_GAP_SHARES:
            gap = share * task.focal_length_mm
            gaps_mm = np.insert(designs.gaps_mm, max(place - 1, 0), gap, axis=1)
            chosen, chosen_gaps = in_one_place(
                to_move, combination, gaps_mm, place, pool, TRACED_PER_PLACE
            )
            found = found.joined(traced_designs(to_move, chosen, chosen_gaps))
    return found


def _diverging_first(
    task: ScanTask, lens_count: int, pool: np.ndarray, rng: np.random.Generator, stop: Stop
) -> BestSums:
    """A diverging lens, converging ones drawn at random behind it, and every last lens."""
    to_move, sums = _to_move(task), BestSums()
    power = task.lenses.power[pool, task.light.reference]
    diverging, converging = pool[power < 0.0], pool[power > 0.0]
    if not len(diverging) or not len(converging):
        return sums
    for _ in range(0, DIVERGING_FIRST, FRONTS_AT_ONCE):
        if stop():
            break
        fronts = rng.choice(converging, (FRONTS_AT_ONCE, lens_count - 1))
        fronts[:, 0] = rng.choice(diverging, FRONTS_AT_ONCE)
        gaps_mm = task.focal_length_mm * rng.choice(DRAWN_GAP_SHARES, fronts[:, 1:].shape)
        for place in range(lens_count - 2):
            least = task.smallest_gap(fronts[:, place], fronts[:, place + 1], place)
            gaps_mm[:, place] = np.maximum(gaps_mm[:, place], least)
        sums.add(to_move, fronts, gaps_mm, pool)
    return sums


def _equal_pair_last(
    task: ScanTask,
    lens_count: int,
    pool: np.ndarray,
    pairs: np.ndarray,
    rng: np.random.Generator,
    stop: Stop,
) -> BestSums:
    """Lenses drawn at random in front of an achromat and the same again, close behind it; the gap in
    front of the two is set by the focal length."""
    to_move, sums = _to_move(task), BestSums()
    if not len(pairs):
        return sums
    before = lens_count - 3  # the gap in front of the two
    for _ in range(0, EQUAL_PAIRS, ROWS_AT_A_TIME):
        if stop():
            break
        combination = rng.choice(pool, (ROWS_AT_A_TIME, lens_count))
        combination[:, -2:] = pairs[rng.integers(len(pairs), size=ROWS_AT_A_TIME)]
        least = task.smallest_gaps(combination)
        gaps_mm = task.focal_length_mm * rng.choice(DRAWN_GAP_SHARES, least.shape)
        gaps_mm = np.maximum(gaps_mm, least)
        gaps_mm[:, -1] = least[:, -1]
        gaps_mm[:, before] = task.gap_for_focal_length(combination, gaps_mm, before)
        fits = gaps_mm[:, before] >= least[:, before]
        sums.add_combinations(to_move, combination[fits], gaps_mm[fits])
    return sums


def equal_pairs(task: ScanTask, achromats: np.ndarray) -> np.ndarray:
    """Each achromat [n of bool, by oriented lens] with the same behind it, each way round."""
    lenses = task.lenses
    ways: dict[int, list[int]] = {}
    for lens in np.where(achromats)[0]:
        if lenses.power[lens, task.light.reference] > 0.0:
            ways.setdefault(int(lenses.shape_index[lens]), []).append(int(lens))
    pairs = [(one, other) for each in ways.values() for one in each for other in each]
    return np.array(pairs, dtype=int).reshape(-1, 2)


def larger_designs(
    task: ScanTask,
    smaller: Designs,
    pool: np.ndarray,
    achromats: np.ndarray,
    progress: Progress,
    stop: Stop,
) -> tuple[Designs, dict[str, int]]:
    """The best designs of one lens more than ``smaller`` have (see the module docstring).

    Parameters
    ----------
    task : ScanTask
    smaller : Designs
        The best with one lens fewer.
    pool : ndarray of int
        The lenses that are drawn from and added: one for each kind (``representatives``).
    achromats : ndarray of bool
        Which oriented lenses are achromats.
    progress, stop : callable

    Returns
    -------
    designs : Designs
    counts : dict
        ``looked_at``, ``allowed``, ``summed``, ``traced`` and ``refined`` of ``Coverage``.
    """
    lens_count = smaller.combination.shape[1] + 1
    counts = dict.fromkeys(("looked_at", "allowed", "summed", "traced", "refined"), 0)
    grown = _grown_from(task, smaller, pool, counts, lambda f, text: progress(0.4 * f, text), stop)
    begun = _begun_anew(
        task,
        lens_count,
        pool,
        achromats,
        counts,
        lambda f, text: progress(0.4 + 0.6 * f, text),
        stop,
    )
    return grown.joined(begun).best(KEPT), counts


def _grown_from(
    task: ScanTask,
    smaller: Designs,
    pool: np.ndarray,
    counts: dict[str, int],
    progress: Progress,
    stop: Stop,
) -> Designs:
    """The best designs that adding a lens to ``smaller`` leads to. ``counts`` is added to."""
    if not len(smaller) or stop():
        return no_designs(smaller.combination.shape[1] + 1)
    progress(0.0, "adding a lens to the best with fewer")
    parents = varied(task, smaller, GROWN_FROM, GROWN_OF_EACH_PATTERN)
    tried = len(parents) * len(pool) * (parents.combination.shape[1] + 1) * len(ADDED_GAP_SHARES)
    found = with_one_more(task, parents, pool)
    for what in ("looked_at", "allowed", "summed"):
        counts[what] += tried
    counts["traced"] += len(found)
    return _improved(task, found, counts, lambda f, text: progress(0.2 + 0.8 * f, text), stop)


def _begun_anew(
    task: ScanTask,
    lens_count: int,
    pool: np.ndarray,
    achromats: np.ndarray,
    counts: dict[str, int],
    progress: Progress,
    stop: Stop,
) -> Designs:
    """The best designs that the two beginnings drawn at random lead to. ``counts`` is added to."""
    rng = np.random.default_rng(SEED)
    found = no_designs(lens_count)
    drawn: list[tuple[float, str, Callable[[], BestSums]]] = [
        (
            0.0,
            "a diverging lens first",
            lambda: _diverging_first(task, lens_count, pool, rng, stop),
        ),
        (
            0.25,
            "two equal achromats last",
            lambda: _equal_pair_last(
                task, lens_count, pool, equal_pairs(task, achromats), rng, stop
            ),
        ),
    ]
    for share, words, draw in drawn:
        progress(share, words)
        sums = draw()
        found = found.joined(sums.through_the_best(_to_move(task), TRACED_OF_DRAWN, lens_count))
        counts["looked_at"] += sums.looked_at
        counts["allowed"] += sums.allowed
        counts["summed"] += sums.allowed
        counts["traced"] += sums.traced
    return _improved(task, found, counts, lambda f, text: progress(0.4 + 0.6 * f, text), stop)


def _improved(
    task: ScanTask, found: Designs, counts: dict[str, int], progress: Progress, stop: Stop
) -> Designs:
    """The best of these, and of each pattern, with their gaps and mirror moved and then each lens
    exchanged for every other."""
    progress(0.0, "moving the gaps and the mirror of the best")
    found = varied(task, found, POLISHED, POLISHED_OF_EACH_PATTERN)
    counts["refined"] += len(found)
    found = polished(task, found, POLISH_ROUNDS, stop)
    return _exchanged(task, found, lambda share: progress(0.2 + 0.8 * share, EXCHANGING), stop)


def _exchanged(
    task: ScanTask, designs: Designs, progress: Callable[[float], None], stop: Stop
) -> Designs:
    """As ``scan_lens_combinations.improved_by_swaps``, with the best of each pattern kept."""
    to_move, everyone = _to_move(task), np.arange(len(task.lenses))
    every = designs.best(len(designs))
    lens_count = designs.combination.shape[1]
    expanded: set[tuple[int, ...]] = set()
    for sweep in range(SWAP_SWEEPS):
        progress(sweep / SWAP_SWEEPS)
        now = varied(task, every, SWAP_BEAM, SWAP_OF_EACH_PATTERN if sweep < 3 else 0)
        rows = [row for row in range(len(now)) if tuple(now.combination[row]) not in expanded]
        if not rows or stop():
            break
        now = now.take(np.array(rows))
        expanded.update(tuple(row) for row in now.combination)
        new = no_designs(lens_count)
        for place in range(lens_count):
            chosen, gaps_mm = in_one_place(
                to_move, now.combination, now.gaps_mm, place, everyone, TRACED_PER_SWAP
            )
            new = new.joined(traced_designs(to_move, chosen, gaps_mm))
        known = {tuple(row) for row in every.combination}
        fresh = [row for row in range(len(new)) if tuple(new.combination[row]) not in known]
        new = new.take(np.array(fresh, dtype=int))
        new = varied(task, new, 3 * SWAP_BEAM, 2 * SWAP_OF_EACH_PATTERN)
        every = every.joined(polished(task, new, SWAP_POLISH_ROUNDS, stop)).best(KEPT)
    return every
