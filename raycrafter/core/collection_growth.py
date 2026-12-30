"""Three to five lenses in the light collection search (#593): grown one lens at a time.

A lens takes only a little of the bending that a small detector asks for, so two lenses together
at the guide or at the detector can do what one cannot: behind a DFM1/M cube, no catalogue lens
alone brings more than 65 % of a 5 mm guide's light onto a PDA45. With four lenses there are some
10^12 ways to fill the slots, in each of several *placings* among the cubes
(``collection_scene.placings``). So designs are built up from those with fewer lenses:

1. **A pool for each placing** (``_Pool``) holds the designs tried in it, with their gaps and
   true scores. The first pools have two lenses, one before the cubes and one behind them.
2. **One lens is changed at a time** (``_look_up``): every catalogue lens, either way round, is
   put in one slot of a good design, at some gaps before and behind it and some distances of the
   detector. The best of them have all their gaps searched (``_refined``). A pool is *settled*
   when no such change of any of its best designs is left to try.
3. **A lens is added** (``_grow_into``) to the best designs that have one lens fewer, wherever
   the placing allows it, in the same way; then that pool is settled in turn. Three lenses with
   cubes between each two also begin from the look-up tables of ``collection_triples``, and five
   with a lens between the cubes from the front and back halves of the best with four
   (``_join_halves``).

Designs are judged with each ray's own losses in glass and coatings. **A better design may
exist**: one that no single change leads to is not found, and the result says so. It has no Qt
code.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import numba
import numpy as np

from raycrafter.core.collection_problem import (
    SOFT_EDGE_MM,
    Prepared,
    first_reach_mm,
    least_gaps,
    most_gaps,
    placed,
    source_rays,
    true_scores,
    within_length,
)
from raycrafter.core.collection_scene import CollectionScene, placings, with_one_less
from raycrafter.core.collection_search import (
    BOUNDS_SHARE,
    FEWER_KEPT,
    Candidate,
    PlacingFound,
    Progress,
    SearchOutcome,
    Workers,
)
from raycrafter.core.collection_sizes import compares_sizes, first_sizes, size_of
from raycrafter.core.collection_trace import (
    Rays,
    _on_detector,
    _through_lens,
    _through_spacer,
    gap_moves,
    refine,
)
from raycrafter.core.collection_triples import search_triples
from raycrafter.core.face_reflection import ASSUMED

LOOK_RAYS, LOOK_SEED = 128, 99  # with which the lenses of a slot are looked up, for each colour
# The gaps before and behind a lens that is looked up: as in the design it is put in, and this
# far beyond their least
FURTHER_MM = (0.0, 6.0, 15.0)
DETECTOR_DISTANCES, DETECTOR_REACH_MM = 10, 30.0
# A lens is added with the first lens at its distance from the guide, and nearer: the shares of
# what that distance is beyond its least
NEARER = (1.0, 0.5, 0.15)
LOOKED_UP_AT_ONCE = 200  # lenses, for each thread: a second or less, so that a stop is quick
REFINED_AT_ONCE = 4
# Of the lenses looked up in one slot the best ``ROUGHLY`` have their gaps searched with those
# few rays, for some trials, and the best ``REFINED`` of these then in full
ROUGHLY, ROUGH_TRIALS = 32, 100
REFINED, MOST_TRIALS = 12, 350
# A placing is left early if its best design, grown from the best ones with fewer lenses and
# settled, is this much worse than the best design of as many lenses in another placing
HOPELESS = 0.10
HOPELESS_OF_FIVE = 0.05  # each placing takes minutes, and nearly all of that is spent after this
FIRST_PAIRS = 12  # lenses of evenly spread focal lengths, to start the pools of two lenses from
WIDTH = 6  # designs of a pool that are grown from, and settled
NO_FIFTH = 0.07  # an order of four lenses this far behind the best is given no fifth
WIDTH_OF_FIVE = 3  # the same for five lenses
# Five lenses also begin from this many different first pairs with as many last pairs, taken from the
# best designs with four lenses of each placing
HALVES, HALVES_LOOKED_AT = 4, 30
# Which end; the space between its two lenses; its lenses and its gaps in a design with four
HALVES_OF = (
    (0, 0, slice(0, 2), slice(0, 3)),
    (1, -1, slice(2, 4), slice(5, 8)),
)
SIZES_FROM = 3  # designs of any size of first lens, from which the best of each size is searched
PASSED_AT_LEAST = 0.02  # a lens that brings less than this is not refined
SIFT_OF_POOL = 0.5  # of a pool's progress, where it begins with the table sift
USUAL_CHANGES = 24  # about how many it takes to settle a pool, for the progress bar


@numba.njit(cache=True, error_model="numpy", nogil=True)
def _look_up_kernel(
    lenses, path, rays, variant, soft_mm, chosen, gaps_in_front, slot, tried, gaps, to_detector_mm,
    best, where,
):  # fmt: skip
    """``best[each]``: the most light on the detector with the lens ``tried[each]`` in ``slot`` of
    the design ``chosen``, over its choices of gaps ``gaps[each, choice]`` and the detector's
    distances ``to_detector_mm[each, choice]``; ``where`` says which of both gave it. In front of the slot
    the design's lenses stand at ``gaps_in_front`` for every choice."""
    slots, count = len(chosen), rays.start.shape[1]
    start = np.zeros((6, count))  # the rays that reach the slot, behind the lens in front of it
    colour = np.zeros(count, dtype=np.int64)
    through, light = 0, 0.0
    for ray in range(count):
        x, y = rays.start[0, ray], rays.start[1, ray]
        L, M, N = rays.start[2, ray], rays.start[3, ray], rays.start[4, ray]  # noqa: N806
        weight = rays.weight[ray]
        going, distance = True, gaps_in_front[0]
        for k in range(slot):
            going, x, y, L, M, N, weight = _through_lens(  # noqa: N806
                lenses, chosen[k], rays.colour[ray], variant, distance, x, y, L, M, N, weight
            )
            if going and k < slot - 1:
                gap = gaps_in_front[2 * k + 1]
                going = _through_spacer(path, k, gap, x, y, L, M, N)
                distance = gap + path.spacer_length_mm[k] + gaps_in_front[2 * k + 2]
            if not going:
                break
        if going:
            start[0, through], start[1, through], start[2, through] = x, y, L
            start[3, through], start[4, through], start[5, through] = M, N, weight
            colour[through] = rays.colour[ray]
            through += 1
            light += weight
    landed = np.zeros(to_detector_mm.shape[2])
    for each in range(len(tried)):
        for choice in range(gaps.shape[1]):
            gap = gaps[each, choice]
            landed[:] = 0.0
            lost = 0.0
            for ray in range(through):
                if light - lost <= best[each]:
                    break  # what is still on its way cannot make this the best
                x, y, L = start[0, ray], start[1, ray], start[2, ray]  # noqa: N806
                M, N, weight = start[3, ray], start[4, ray], start[5, ray]  # noqa: N806
                before = weight
                going, distance = True, gap[0]
                if slot > 0:
                    going = _through_spacer(path, slot - 1, gap[2 * slot - 1], x, y, L, M, N)
                    distance = gap[2 * slot - 1] + path.spacer_length_mm[slot - 1] + gap[2 * slot]
                for k in range(slot, slots):
                    if not going:
                        break
                    lens = tried[each] if k == slot else chosen[k]
                    going, x, y, L, M, N, weight = _through_lens(  # noqa: N806
                        lenses, lens, colour[ray], variant, distance, x, y, L, M, N, weight
                    )
                    if going and k < slots - 1:
                        going = _through_spacer(path, k, gap[2 * k + 1], x, y, L, M, N)
                        distance = gap[2 * k + 1] + path.spacer_length_mm[k] + gap[2 * k + 2]
                if not going:
                    lost += before
                    continue
                lost += before - weight
                for z in range(len(landed)):
                    reach = to_detector_mm[each, choice, z]
                    landed[z] += weight * _on_detector(
                        path.detector,
                        variant,
                        soft_mm,
                        x + L / N * reach,
                        y + M / N * reach,
                        L / N,
                        M / N,
                    )
            z = np.argmax(landed)
            if landed[z] > best[each]:
                best[each] = landed[z]
                where[each, 0], where[each, 1] = choice, z


@dataclass
class _Pool:
    """The designs tried in one placing.

    Attributes
    ----------
    prepared : Prepared
        Of the placing.
    found : dict
        For the rows of a design's lenses: (ranking, true score, gaps).
    changed : set
        The changes tried: a design's lenses with one slot left open.
    first_rows : numpy.ndarray, optional
        The lenses to try in the first slot, if not all of the placing's.
    """

    prepared: Prepared
    found: dict[tuple[int, ...], tuple[float, float, np.ndarray]] = field(default_factory=dict)
    changed: set[tuple[int, ...]] = field(default_factory=set)
    first_rows: np.ndarray | None = None

    def rows_of(self, slot: int) -> np.ndarray:
        """The lenses to try in a slot."""
        if slot == 0 and self.first_rows is not None:
            return self.first_rows
        return self.prepared.slot_rows[slot]

    def add(self, chosen: np.ndarray, gaps: np.ndarray, score: np.ndarray) -> None:
        """Take in designs, each with the best gaps known for it."""
        ranking = score - self.prepared.penalty[chosen].sum(axis=1)
        for lenses, gap, value, rank in zip(chosen, gaps, score, ranking):
            key = tuple(lenses.tolist())
            if value > 0.0 and (key not in self.found or rank > self.found[key][0]):
                self.found[key] = (float(rank), float(value), gap)

    def best(self, count: int) -> list[tuple[int, ...]]:
        """The lenses of the best designs, best first."""
        return sorted(self.found, key=lambda lenses: -self.found[lenses][0])[:count]

    def best_that_differ(self, count: int) -> list[tuple[int, ...]]:
        """The best designs of which no two share all lenses but one: those would lead to the
        same designs."""
        picked: list[tuple[int, ...]] = []
        for lenses in self.best(len(self.found)):
            if all(sum(a != b for a, b in zip(lenses, other)) > 1 for other in picked):
                picked.append(lenses)
                if len(picked) == count:
                    break
        return picked


def _choices_of_gaps(
    prepared: Prepared, chosen: np.ndarray, gaps: np.ndarray, slot: int
) -> tuple[np.ndarray, np.ndarray]:
    """The gaps at which each design of ``chosen`` is looked at, where ``slot`` holds a lens that is
    new to the design with the gaps ``gaps``: (gaps (designs, choices, gaps), the detector's
    distances (designs, choices, distances)). The gaps in front of the slot stay as they are."""
    slots = chosen.shape[1]
    least = least_gaps(prepared, chosen)
    present = np.clip(gaps[None, :], least, most_gaps(prepared, least))
    first_open = max(2 * slot - 1, 0)  # the first gap that may change
    before = 2 * slot
    if slot > 0 and not prepared.scene.spacers[slot - 1]:
        before = 2 * slot - 1  # two lenses with no cube between them have one gap
    behind = 2 * slot + 1
    choices = []
    is_exact = slot == 0 and first_reach_mm(prepared.scene) == 0.0
    for in_front_mm in (None,) if is_exact else (None, *FURTHER_MM):
        for behind_mm in (None, *FURTHER_MM) if slot < slots - 1 else (None,):
            choice = present.copy()
            if in_front_mm is not None:
                choice[:, before] = least[:, before] + in_front_mm
            if behind_mm is not None:
                choice[:, behind] = least[:, behind] + behind_mm
            choices.append(choice)
    tried = np.stack(choices, axis=1)
    tried[:, :, -1] = least[:, None, -1]
    room = prepared.longest_gap_sum_mm(chosen) - present[:, :first_open].sum(axis=1)
    tried[:, :, first_open:] = within_length(tried[:, :, first_open:], least[:, first_open:], room)
    steps = np.linspace(0.0, 1.0, DETECTOR_DISTANCES) ** 1.5 * DETECTOR_REACH_MM
    to_detector = np.empty((*tried.shape[:2], DETECTOR_DISTANCES + 1))
    to_detector[:, :, :-1] = least[:, None, -1:] + steps
    to_detector[:, :, -1] = present[:, None, -1]
    left = room[:, None] - tried[:, :, first_open:-1].sum(axis=2)
    to_detector = np.maximum(np.minimum(to_detector, left[:, :, None]), least[:, None, -1:])
    return tried, to_detector


def _look_up(
    prepared: Prepared,
    rays: Rays,
    design: np.ndarray,
    gaps: np.ndarray,
    slot: int,
    rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Put each lens of ``rows`` in ``slot`` of a design: (the most light it brings at the gaps
    tried, those gaps)."""
    chosen = np.repeat(design[None, :], len(rows), axis=0)
    chosen[:, slot] = rows
    tried, to_detector = _choices_of_gaps(prepared, chosen, gaps, slot)
    best, where = np.zeros(len(rows)), np.zeros((len(rows), 2), dtype=np.int64)
    _look_up_kernel(
        prepared.lenses, prepared.path, rays, ASSUMED, SOFT_EDGE_MM, design, gaps, slot, rows,
        np.ascontiguousarray(tried), np.ascontiguousarray(to_detector), best, where,
    )  # fmt: skip
    each = np.arange(len(rows))
    found = tried[each, where[:, 0]]
    found[:, -1] = to_detector[each, where[:, 0], where[:, 1]]
    return best, found


def _refined(
    prepared: Prepared, rays: Rays, trials: int, chosen: np.ndarray, gaps: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    """Search all the gaps of designs from where they are: (scores with these rays, gaps, designs
    traced)."""
    least = least_gaps(prepared, chosen)
    most = most_gaps(prepared, least)
    longest = prepared.longest_gap_sum_mm(chosen)
    gaps = within_length(np.clip(gaps, least, most)[:, None, :], least, longest)[:, 0, :]
    score, gaps, traced = refine(
        prepared.lenses, prepared.path, rays, chosen, gaps, least, most,
        gap_moves(chosen.shape[1]), longest_sum_mm=longest, variant=ASSUMED, soft_mm=SOFT_EDGE_MM,
        step_mm=2.5, stop_mm=0.1, most_trials=trials,
    )  # fmt: skip
    return score, gaps, int(traced.sum())


class _Stopped(Exception):
    """The search is to end now."""


class _Growth:
    """The search of one choice of cubes, in all its placings (see the module docstring)."""

    def __init__(
        self,
        outcome: SearchOutcome,
        workers: Workers,
        report: Progress,
        must_stop: Callable[[], bool],
    ) -> None:
        self.outcome, self.workers = outcome, workers
        self.report, self.must_stop = report, must_stop
        scene = workers.prepared.scene
        colours = len(scene.wavelengths_nm)
        self.rays = source_rays(scene.source, colours, _look_rays(colours), LOOK_SEED)
        self.pools: dict[CollectionScene, _Pool] = {}
        self.choice_of: dict[CollectionScene, int] = {}  # the placings asked for
        self.size_pools: list[
            _Pool
        ] = []  # one for each size of first lens, of each number of lenses
        self.pools_in_all = 1
        self.pools_done = 0

    def search(self, wanted: Sequence[CollectionScene], choice: int) -> None:
        """Search every placing of ``wanted``; the first of them is ``outcome.prepared[choice]``."""
        self.pools_in_all = len(_with_parents(wanted))
        if compares_sizes(wanted[0]):
            self.pools_in_all += len(np.unique(first_sizes(self.workers.prepared)))
        for number, scene in enumerate(wanted):
            if number:
                self.outcome.prepared.append(placed(self.workers.prepared, scene))
                self.choice_of[scene] = len(self.outcome.prepared) - 1
            else:
                self.choice_of[scene] = choice
        try:
            for scene in self._most_promising_first(wanted):
                self._pool_of(scene)
            if compares_sizes(wanted[0]):
                self._search_sizes()
        except _Stopped:
            self.outcome.stopped = True
        for scene, pool in self.pools.items():
            if pool.found:
                best = pool.found[pool.best(1)[0]]
                self.outcome.placings.append(PlacingFound(scene, best[1], best[0]))
                self._keep_if_fewer(scene, pool)
        for pool in self.size_pools:
            self._keep_if_fewer(pool.prepared.scene, pool)

    def _search_sizes(self) -> None:
        """Search the best placing again for each size of the first lens (``collection_sizes``) that
        its best design does not have."""
        pools = [self.pools[scene] for scene in self.choice_of if scene in self.pools]
        pools = [pool for pool in pools if pool.found]
        if not pools:
            return
        pool = max(pools, key=lambda each: each.found[each.best(1)[0]][0])
        best = pool.best(1)[0]
        settled = size_of(pool.prepared.rows[best[0]].diameter_mm)
        for size in np.unique(first_sizes(pool.prepared)):
            if size != settled:
                self._pool_of_size(pool, size)
                self.pools_done += 1

    def _pool_of_size(self, pool: _Pool, size: int) -> _Pool:
        """The designs of a placing with one size of first lens: from the best with any size, and
        grown from the best of that size with one lens fewer, which are searched in the same way."""
        rows = pool.prepared.slot_rows[0]
        mine = rows[first_sizes(pool.prepared) == size]
        of_size = _Pool(pool.prepared, first_rows=mine)
        self.size_pools.append(of_size)
        for lenses in [each for each in pool.found if each[0] in mine]:
            of_size.found[lenses] = pool.found[lenses]
        if not len(mine):
            return of_size
        for lenses in pool.best_that_differ(SIZES_FROM):
            self._change(of_size, np.array(lenses), pool.found[lenses][2], 0, True)
        parents = [
            (self.pools[less], slot)
            for less, slot in with_one_less(pool.prepared.scene)
            if slot > 0 and less in self.pools and self.pools[less].found
        ]
        if parents:
            parent, slot = max(parents, key=lambda each: each[0].found[each[0].best(1)[0]][0])
            self._grow_into(of_size, self._pool_of_size(parent, size), slot, 0)
        self._settle(of_size, 1)
        return of_size

    def _most_promising_first(self, wanted: Sequence[CollectionScene]) -> list[CollectionScene]:
        """Placings of five lenses in the order of the best with one fewer that each can be grown
        from. Those whose best is ``NO_FIFTH`` behind the others' are left out: in three scenes a
        fifth lens brought at most 5 points."""
        if len(wanted[0].slots) < 5:
            return list(wanted)

        def promise(scene: CollectionScene) -> float:
            parents = [self._pool_of(less) for less, _slot in with_one_less(scene)]
            return max(
                (pool.found[pool.best(1)[0]][0] for pool in parents if pool.found), default=0.0
            )

        hopes = {scene: promise(scene) for scene in wanted}
        least = max(hopes.values()) - NO_FIFTH
        kept = [scene for scene in wanted if hopes[scene] >= least]
        self.outcome.orders_left_out += len(wanted) - len(kept)
        self.pools_in_all -= len(wanted) - len(kept)
        return sorted(kept, key=lambda scene: -hopes[scene])

    def _keep_if_fewer(self, scene: CollectionScene, pool: _Pool) -> None:
        """Hand on the best of a placing with fewer lenses than were asked for, unless a lens that
        the user keeps is the one that is missing."""
        asked = self.outcome.scene
        kept = [sum(slot.part_number is not None for slot in each.slots) for each in (scene, asked)]
        if len(scene.slots) == len(asked.slots) or kept[0] < kept[1]:
            return

        def candidates(chosen: Iterable[tuple[int, ...]]) -> list[Candidate]:
            found = [(lenses, *pool.found[lenses]) for lenses in chosen]
            return [
                Candidate(0, lenses, tuple(gaps.tolist()), score, ranking)
                for lenses, ranking, score, gaps in found
            ]

        if pool.first_rows is None:
            self.outcome.add_fewer(pool.prepared, candidates(pool.best(FEWER_KEPT)))
        if compares_sizes(asked):
            self.outcome.add_fewer_by_size(pool.prepared, candidates(pool.found))

    def _pool_of(self, scene: CollectionScene) -> _Pool:
        """The settled pool of a placing, with fewer lenses or all of them."""
        if scene in self.pools:
            return self.pools[scene]
        parents = [(self._pool_of(less), slot) for less, slot in with_one_less(scene)]
        choice = self.choice_of.get(scene)
        prepared = (
            placed(self.workers.prepared, scene)
            if choice is None
            else self.outcome.prepared[choice]
        )
        pool = self.pools[scene] = _Pool(prepared)
        if choice is not None:  # those that another way of searching has found
            for each in self.outcome.leaders:
                if each.choice == choice:
                    pool.add(np.array([each.chosen]), np.array([each.gaps]), np.array([each.score]))
        if not parents:
            self._start(pool)
        elif prepared.slot_count == 3 and all(scene.spacers) and not pool.found:
            self._sift_into(pool)
        width = WIDTH_OF_FIVE if prepared.slot_count == 5 else WIDTH
        for number in range(width if parents else 1):
            for parent, slot in parents:
                self._grow_into(pool, parent, slot, number)
            if number == 0 and prepared.slot_count == 5:
                self._join_halves(pool)
            if number == 0:
                self._settle(pool, 1)
                if self._is_hopeless(pool):
                    break
        else:
            self._settle(pool, width)
        self.pools_done += 1
        return pool

    def _start(self, pool: _Pool) -> None:
        """The first designs of two lenses: every last lens behind some first lenses."""
        first = pool.prepared.slot_rows[0]
        focal = np.array([pool.prepared.rows[row].focal_length_mm for row in first])
        spread = np.linspace(0, len(first) - 1, min(FIRST_PAIRS, len(first))).astype(int)
        for row in first[np.argsort(focal, kind="stable")[spread]]:
            design = np.array([row, pool.prepared.slot_rows[1][0]])
            self._change(pool, design, least_gaps(pool.prepared, design[None, :])[0], 1, True)

    def _sift_into(self, pool: _Pool) -> None:
        """Begin three lenses with cubes between each two from the table sift: a lens between
        cubes does much more with other lenses at the ends than those that do best without it."""
        sifted = SearchOutcome(pool.prepared.scene, math.nan)
        done = self.pools_done

        def told(fraction: float, text: str) -> None:
            self._report_share(done + SIFT_OF_POOL * fraction)

        with Workers(pool.prepared, self.workers.count) as workers:
            search_triples(sifted, 0, workers, told, self.must_stop)
        self.outcome.tried += sifted.tried
        self.outcome.looked_up += sifted.looked_up
        self.outcome.trials += sifted.trials
        if sifted.stopped:
            raise _Stopped
        for each in sifted.leaders:
            pool.add(np.array([each.chosen]), np.array([each.gaps]), np.array([each.score]))

    def _is_hopeless(self, pool: _Pool) -> bool:
        """True if another placing of as many lenses, with these cubes or others, has a design that
        is better by ``HOPELESS`` (five lenses: ``HOPELESS_OF_FIVE``)."""
        slots = pool.prepared.slot_count
        best = [
            each.found[each.best(1)[0]][0]
            for each in self.pools.values()
            if each.found and each.prepared.slot_count == slots
        ]
        if pool.prepared.scene in self.choice_of and self.outcome.leaders:
            best.append(self.outcome.leaders[0].ranking)
        mine = pool.found[pool.best(1)[0]][0] if pool.found else 0.0
        behind = HOPELESS_OF_FIVE if slots == 5 else HOPELESS
        return bool(best) and mine < max(best) - behind

    def _grow_into(self, pool: _Pool, parent: _Pool, slot: int, number: int) -> None:
        """Add a lens in ``slot`` to a pool's design ``number`` (from its best) with one lens fewer."""
        designs = parent.best_that_differ(number + 1)
        if number >= len(designs):
            return
        lenses = designs[number]
        gaps = parent.found[lenses][2]
        design = np.insert(np.array(lenses), slot, pool.prepared.slot_rows[slot][0])
        wider = _gaps_with_one_more(pool.prepared, gaps, slot)
        least_mm = least_gaps(parent.prepared, np.array([lenses]))[0, 0]
        is_exact = first_reach_mm(pool.prepared.scene) == 0.0
        for share in NEARER if slot and not is_exact else NEARER[:1]:
            wider[0] = least_mm + share * (gaps[0] - least_mm) if slot else 0.0
            self._change(pool, design, wider.copy(), slot, True)

    def _join_halves(self, pool: _Pool) -> None:
        """Begin five lenses from their two ends: the first two lenses of one good design with four
        and the last two of another, with every lens tried between them. A lens added to one design
        never leads there."""
        spacers = pool.prepared.scene.spacers
        halves: list[list[tuple[tuple[int, ...], np.ndarray]]] = [[], []]
        for ends, beside, lenses_of, gaps_of in HALVES_OF:
            known = []
            for each in self.pools.values():
                if (
                    each.prepared.slot_count == 4
                    and each.prepared.scene.spacers[beside] == (spacers[beside])
                ):
                    known += [
                        (each.found[lenses][0], lenses[lenses_of], each.found[lenses][2][gaps_of])
                        for lenses in each.best(HALVES_LOOKED_AT)
                    ]
            known.sort(key=lambda each: -each[0])
            for _rank, lenses, gaps in known:
                if all(lenses != other for other, _gaps in halves[ends]):
                    halves[ends].append((lenses, gaps))
        for first, first_gaps in halves[0][:HALVES]:
            for last, last_gaps in halves[1][:HALVES]:
                middle = pool.prepared.slot_rows[2][0]
                design = np.array([*first, middle, *last])
                gaps = np.concatenate([first_gaps, np.zeros(4), last_gaps])
                self._change(pool, design, gaps, 2, True)

    def _settle(self, pool: _Pool, width: int) -> None:
        """Change one lens of the best designs, the best design first, until no change of any of
        the ``width`` best is left to try."""
        slots = pool.prepared.slot_count
        while True:
            untried = (
                (lenses, slot)
                for lenses in pool.best(width)
                for slot in range(slots)
                if _with_open_slot(lenses, slot) not in pool.changed
            )
            lenses, slot = next(untried, (None, 0))
            if lenses is None:
                return
            pool.changed.add(_with_open_slot(lenses, slot))
            self._change(pool, np.array(lenses), pool.found[lenses][2], slot)

    def _change(
        self, pool: _Pool, design: np.ndarray, gaps: np.ndarray, slot: int, grows: bool = False
    ) -> None:
        """Try every lens in one slot of a design, and take the best into the pool. A design the
        pool has already is not refined again, unless it ``grows``: from other gaps then."""
        prepared, workers = pool.prepared, self.workers
        rows = pool.rows_of(slot)
        light, found = [], []
        pieces = np.array_split(rows, max(1, int(np.ceil(len(rows) / LOOKED_UP_AT_ONCE))))
        for start in range(0, len(pieces), workers.count):
            self._look_for_a_stop()
            now = [
                (prepared, self.rays, design, gaps, slot, piece)
                for piece in pieces[start : start + workers.count]
            ]
            for best, where in workers.run(_look_up_task, now):
                light.append(best)
                found.append(where)
        self.outcome.looked_up += len(rows)
        light, found = np.concatenate(light), np.concatenate(found)
        worth = light - prepared.penalty[rows]
        order = np.argsort(-worth, kind="stable")[:ROUGHLY]
        order = order[light[order] > PASSED_AT_LEAST]
        if not grows:
            known = [
                (*design[:slot], row, *design[slot + 1 :]) in pool.found for row in rows[order]
            ]
            order = order[~np.array(known, dtype=bool)]
        if not len(order):
            return
        chosen = np.repeat(design[None, :], len(order), axis=0)
        chosen[:, slot] = rows[order]
        score, gaps = self._refine(prepared, self.rays, ROUGH_TRIALS, chosen, found[order])
        ranking = score - prepared.penalty[chosen].sum(axis=1)
        best = np.argsort(-ranking, kind="stable")[:REFINED]
        chosen = chosen[best]
        _score, gaps = self._refine(prepared, prepared.rays, MOST_TRIALS, chosen, gaps[best])
        score = true_scores(prepared, chosen, gaps)
        self.outcome.tried += len(chosen)
        pool.add(chosen, gaps, score)
        self._tell_of(pool, chosen, gaps, score)
        self._report(pool)

    def _refine(
        self, prepared: Prepared, rays: Rays, trials: int, chosen: np.ndarray, gaps: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """``_refined`` by all the threads: (scores, gaps)."""
        places = np.arange(len(chosen))
        pieces = np.array_split(places, math.ceil(len(places) / REFINED_AT_ONCE))
        scores, tuned = [], []
        for start in range(0, len(pieces), self.workers.count):
            self._look_for_a_stop()
            now = [
                (prepared, rays, trials, chosen[piece], gaps[piece])
                for piece in pieces[start : start + self.workers.count]
            ]
            for score, gap, traced in self.workers.run(_refined_task, now):
                scores.append(score)
                tuned.append(gap)
                self.outcome.trials += traced
        return np.concatenate(scores), np.concatenate(tuned)

    def _tell_of(
        self, pool: _Pool, chosen: np.ndarray, gaps: np.ndarray, score: np.ndarray
    ) -> None:
        """Hand the designs of a placing that was asked for to the outcome."""
        choice = self.choice_of.get(pool.prepared.scene)
        if choice is None:
            return
        ranking = score - pool.prepared.penalty[chosen].sum(axis=1)
        self.outcome.add_once(
            [
                Candidate(
                    choice, tuple(rows.tolist()), tuple(gap.tolist()), float(value), float(rank)
                )
                for rows, gap, value, rank in zip(chosen, gaps, score, ranking)
            ]
        )

    def _look_for_a_stop(self) -> None:
        if self.must_stop():
            raise _Stopped

    def _report(self, pool: _Pool) -> None:
        self._report_share(
            self.pools_done + len(pool.changed) / (len(pool.changed) + USUAL_CHANGES)
        )

    def _report_share(self, pools: float) -> None:
        """Tell the progress: ``pools`` of all are settled."""
        found = [pool.found[pool.best(1)[0]][1] for pool in self.pools.values() if pool.found]
        best = max([*found, *(each.score for each in self.outcome.leaders[:1])], default=0.0)
        self.report(
            BOUNDS_SHARE + (1.0 - BOUNDS_SHARE) * min(pools / self.pools_in_all, 0.99),
            f"{self.outcome.tried} groups tried, best {100 * best:.1f} % in a mount",
        )


def _look_up_task(_prepared: Prepared, *piece) -> tuple[np.ndarray, np.ndarray]:
    return _look_up(*piece)


def _refined_task(_prepared: Prepared, *piece) -> tuple[np.ndarray, np.ndarray, int]:
    return _refined(*piece)


def _look_rays(colours: int) -> int:
    """``LOOK_RAYS`` for each colour, up to four times as many: a power of two."""
    return LOOK_RAYS * {1: 1, 2: 2}.get(colours, 4)


def _with_open_slot(lenses: tuple[int, ...], slot: int) -> tuple[int, ...]:
    """A design's lenses with one slot open: the name of a change. (The rows are 0 or more.)"""
    return (*lenses[:slot], -1, *lenses[slot + 1 :])


def _with_parents(wanted: Sequence[CollectionScene]) -> set[CollectionScene]:
    """These placings, and all those with fewer lenses that they are grown from."""
    every: set[CollectionScene] = set()
    waiting = list(wanted)
    while waiting:
        scene = waiting.pop()
        if scene not in every:
            every.add(scene)
            waiting += [less for less, _slot in with_one_less(scene)]
    return every


def _gaps_with_one_more(prepared: Prepared, gaps: np.ndarray, slot: int) -> np.ndarray:
    """The gaps of a design with a lens more, in ``slot``: those beside it as wide as the gap it
    stands in now where a cube is on that side, else 0 (``_choices_of_gaps`` raises them to
    their least)."""
    wider = np.zeros(2 * prepared.slot_count)
    if slot == 0:
        wider[2:] = gaps
        return wider
    if slot == prepared.slot_count - 1:
        wider[: 2 * slot] = gaps[: 2 * slot]
        wider[2 * slot - 1] = 0.0
        wider[-1] = gaps[-1]
        return wider
    old = 2 * slot - 1  # the gap behind the lens in front of the new one
    wider[:old], wider[old + 4 :] = gaps[:old], gaps[old + 2 :]
    if prepared.scene.spacers[slot - 1]:
        wider[old] = gaps[old]
    if prepared.scene.spacers[slot]:
        wider[old + 3] = gaps[old + 1]
        if not prepared.scene.spacers[slot - 1]:
            wider[old + 2] = gaps[old]
    return wider


def search_growing(
    outcome: SearchOutcome,
    choice: int,
    workers: Workers,
    report: Progress,
    must_stop: Callable[[], bool],
) -> None:
    """Search one choice of cubes for three to five lenses in every placing the scene allows,
    adding to ``outcome``. ``outcome.prepared[choice]`` is the placing that the scene gives; the
    designs already found in it are grown from too."""
    wanted = placings(workers.prepared.scene)
    outcome.highest_bound_left = float("nan")
    groups = math.prod(len(rows) for rows in workers.prepared.slot_rows)
    sifted = workers.prepared.slot_count == 3  # ``collection_triples`` has counted the first
    outcome.combinations += groups * (len(wanted) - sifted)
    _Growth(outcome, workers, report, must_stop).search(wanted, choice)
