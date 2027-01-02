"""The fast part of the search for a scan lens and a tube lens together (#593): from the lenses to
the most promising relays, and what the best two found apart would make.

``searched_relays`` works at a few focal lengths of the scan lens (``focal_grid``). At each it makes
the lists of scan lenses (every pair, and of all triples the best by themselves) and of tube lenses
(every single lens and pair, and triples in the same way), joins them by adding their wavefront
errors, with the mirror at several places, and traces the best whole (``relay_combinations``). The
best, and the best of each order of positive and negative lenses, have everything that is free
moved, and each lens exchanged for every other. More tube lenses of three are made from the best
relays with two by adding a lens.

``found_apart`` is the comparison that says what all this gains: the best scan lenses and the best
tube lenses, each chosen by itself, put together. For relays that keep the beam's width the best that
are the same lenses twice are found apart from the others (``relay_symmetric``).

Where one wavelength is used at a time, the relays that are best with a focus for each are not those
that are best with one focus for all (#636). Both are found in one run (``each_focused``): the lists,
which take most of the time, are the same, and only what is made of them is done twice. It has no Qt
code.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from raycrafter.core import scan_lens_request, tube_lens_request
from raycrafter.core.relay_combinations import (
    Group,
    Judged,
    Pools,
    as_relays,
    improved_by_swaps,
    joined_groups,
    judged,
    made_group,
    middle_power,
    pairs,
    seen_from_image,
    singles,
    with_one_more,
)
from raycrafter.core.relay_symmetric import mirror_pairs
from raycrafter.core.relay_task import Relays, RelayTask, polish
from raycrafter.core.scan_lens_combinations import (
    Designs,
    all_triples,
    few_representatives,
    polished,
    representatives,
)
from raycrafter.core.scan_lens_combinations import (
    improved_by_swaps as scan_improved_by_swaps,
)
from raycrafter.core.scan_lens_task import ScanTask
from raycrafter.core.work_sharing import in_order

Progress = Callable[[float, str], None]
Stop = Callable[[], bool]

GRID_STEP = 1.12  # between two focal lengths of the scan lens: ``polish`` goes on from there
MOST_FOCAL_LENGTHS = 4
# Where the mirror is tried, from the scan lens's front focal point, in its focal lengths
MIRROR_SHIFTS = (-0.15, -0.07, 0.0, 0.07, 0.15, 0.22, 0.3)
# Triples are tried among fewer lenses, each standing for all that differ from it by this many times
# what is held to be the same (``scan_lens_combinations.twins_of``): the first at the longest focal
# length, which mostly has the best relays, the second at the others. Measured for a scan lens of
# 50 mm (#593): 374 ways round (3 times) find the best that ``find_scan_lens`` finds, 305 (4 times)
# and 221 (6 times) only the next, in a quarter of the time
FINER_FOR_TRIPLES = 3.0
LOOSER_FOR_TRIPLES = 6.0
# Pairs are each traced with the mirror at every place, so that their number tells as well. With coatings
# for the colours there are fewer kinds than this; with any coating the swaps, among all kinds, find
# what a coarser choice misses
MOST_IN_PAIRS = 600
MOST_ELSEWHERE = 300  # at the others, no more than this with any coating
TRIPLES_TRACED = 20_000
LIST_LENGTH = 8000  # of tube lenses that are joined
RELAYS_TRACED = 4000  # whole, of those that two lists make with the mirror at one place
KEPT = 600  # relays of one number of lenses that are polished, and these of each order of positive
KEPT_OF_EACH_KIND = 30  # and negative lenses
POLISH_ROUNDS = 10
SWAP_BEAM, SWAP_SWEEPS, SWAP_ROUNDS = 40, 8, 8
GROWN_FROM = 60  # relays that a lens is added to
GROWN_KEPT = 20
ALONE_KEPT = 600  # of the best by themselves, how many have their gaps moved
# Found apart: how many of the best scan lenses, and tube lenses, of each number of lenses are tried
APART_OF_EACH = 5
APART_WANDER = 0.05  # over the scan, as a share of the back aperture
# Lenses are not exchanged at a focal length whose best relay is this many times worse than another's
CLEARLY_BEHIND = 1.12
BEST_LENGTH = 2000  # relays of one number of lenses that are returned
# The objective stands about a focal length behind a tube lens; for the lists it may go further
FURTHEST_OBJECTIVE_SHARE = 2.0
# The limits that a scan lens is chosen by when it is chosen alone: those of ``ScanLensRequest``
APART_TELECENTRIC_DEG, APART_SCAN_ERROR_PERCENT = 1.0, 3.0
LIST_TELECENTRIC_DEG, LIST_SCAN_ERROR_PERCENT = 5.0, 8.0  # and for the lists: the relay decides


@dataclass
class RelayCoverage:
    """How much the fast part looked at, over all focal lengths.

    Attributes
    ----------
    focal_mm : list of float
        Of the scan lens, that were gone through.
    ways, ways_in_pairs, ways_for_triples, ways_elsewhere : int
        Different lenses, each way round, of all, in pairs, in triples at the longest focal length, and in
        triples at the others.
    triples, tube_triples : int
        Triples with the focal length and the room, as scan lens and as tube lens.
    scan_lenses, tube_lenses : int
        That were traced by themselves.
    added : int
        Relays whose errors were added up.
    traced : int
        Relays traced whole of those.
    finished : bool
    """

    focal_mm: list[float] = field(default_factory=list)
    ways: int = 0
    ways_in_pairs: int = 0
    ways_for_triples: int = 0
    ways_elsewhere: int = 0
    triples: int = 0
    tube_triples: int = 0
    scan_lenses: int = 0
    tube_lenses: int = 0
    added: int = 0
    traced: int = 0
    finished: bool = True


@dataclass
class SearchedRelays:
    """``searched_relays``'s result: the relays by the numbers of lenses of their two parts, best
    first; for each focal length the best two found apart (none where there is none); and the mirror
    pairs, where they were asked for, a ``Relays`` for each focal length and number of lenses.
    ``each_focused``: the relays that are best with a focus for each wavelength, if they were asked
    for."""

    relays: dict[tuple[int, int], Relays]
    apart: list[Relays]
    coverage: RelayCoverage
    symmetric: list[Relays] = field(default_factory=list)
    each_focused: dict[tuple[int, int], Relays] = field(default_factory=dict)


def focal_grid(low_mm: float, high_mm: float) -> list[float]:
    """The scan lens's focal lengths that are gone through."""
    steps = math.ceil(math.log(high_mm / low_mm) / math.log(GRID_STEP) - 1e-6)
    count = min(max(steps, 0) + 1, MOST_FOCAL_LENGTHS)
    return [float(each) for each in np.geomspace(low_mm, high_mm, count)]


def part_task(task: RelayTask, focal_mm: float, is_tube: bool, alone: bool) -> ScanTask:
    """The scan lens by itself, or the tube lens as the light from the objective would meet it: as
    each is chosen when it is found apart (``alone``: with the room and the lengths that
    ``ScanLensRequest`` and ``TubeLensRequest`` start with), or with wide limits, for the lists.
    ``focal_mm`` is the scan lens's."""
    nearest, furthest = task.objective_range_mm if is_tube else task.mirror_range_mm
    longest_mm, behind_mm = task.longest_mm, task.least_image_room_mm
    if is_tube:
        focal_mm *= task.magnification
        furthest = min(furthest, FURTHEST_OBJECTIVE_SHARE * focal_mm)
    if alone and is_tube:
        longest_mm = min(longest_mm, tube_lens_request.LONGEST_SHARE * focal_mm)
        behind_mm = tube_lens_request.ROOM_BEHIND_SHARE * focal_mm
    elif alone:
        longest_mm = min(longest_mm, scan_lens_request.LONGEST_SHARE * focal_mm)
        behind_mm = max(
            scan_lens_request.LEAST_ROOM_BEHIND_MM, scan_lens_request.ROOM_BEHIND_SHARE * focal_mm
        )
        furthest = min(furthest, scan_lens_request.MOST_MIRROR_DISTANCE_SHARE * focal_mm)
    return ScanTask(
        lenses=task.lenses,
        light=task.tube_light if is_tube else task.light,
        focal_length_mm=focal_mm,
        focal_tolerance=0.01,
        pupil_distance_mm=nearest,
        longest_mm=longest_mm,
        least_room_behind_mm=behind_mm,
        clearance_mm=task.clearance_mm,
        least_mirror_room_mm=nearest,
        most_mirror_distance_mm=max(nearest, furthest),
        telecentric_limit_deg=APART_TELECENTRIC_DEG if alone else LIST_TELECENTRIC_DEG,
        scan_error_limit_percent=APART_SCAN_ERROR_PERCENT if alone else LIST_SCAN_ERROR_PERCENT,
        mounting_loss_weight=task.mounting_loss_weight,
        mount=task.mount,
    )


def _wide_enough(task: RelayTask, pool: np.ndarray) -> np.ndarray:
    """The lenses that pass the beam as it is at the back aperture."""
    return pool[task.lenses.clear_radius[pool] >= task.tube_light.semi_diameter_mm]


def _best_judged(task: RelayTask, group: Group, is_tube: bool, shift_mm: float) -> Judged:
    each = judged(task, group, is_tube, shift_mm)
    return each.take(np.argsort(each.alone(task.mounting_loss_weight), kind="stable")[:LIST_LENGTH])


def _joined_with_mirror_at(
    shared: tuple[RelayTask, list[Group], list[Group], float], share: float
) -> tuple[list[Relays], dict[str, int]]:
    """The best relays of each two lists with the mirror at one of ``MIRROR_SHIFTS``, and what was
    looked at, by its name in ``RelayCoverage``."""
    task, scans, tubes, focal_mm = shared
    power = middle_power(task)
    shift_mm = share * focal_mm
    seen = [judged(task, group, False, shift_mm) for group in scans]
    behind = [_best_judged(task, group, True, shift_mm) for group in tubes]
    counted = {
        "scan_lenses": sum(map(len, seen)),
        "tube_lenses": sum(map(len, behind)),
        "added": 0,
        "traced": 0,
    }
    found = []
    for scan in seen:
        for tube in behind:
            if not len(scan) or not len(tube):
                continue
            rows = joined_groups(task, scan, tube, shift_mm, RELAYS_TRACED)[:2]
            relays = as_relays(task, scan, tube, rows, shift_mm, focal_mm)
            counted["added"] += len(scan) * len(tube)
            counted["traced"] += len(relays)
            found.append(relays.varied(KEPT, power, KEPT_OF_EACH_KIND))
    return found, counted


def _joined_at(
    task: RelayTask,
    scans: list[Group],
    tubes: list[Group],
    focal_mm: float,
    coverage: RelayCoverage,
    tell: Progress,
    stop: Stop,
) -> dict[tuple[int, int], Relays]:
    """The best relays of the lists at one focal length, by number of lenses."""
    found: dict[tuple[int, int], Relays] = {}
    power = middle_power(task)
    results = in_order(_joined_with_mirror_at, (task, scans, tubes, focal_mm), MIRROR_SHIFTS)
    for number in range(len(MIRROR_SHIFTS)):
        if stop():
            break
        tell(number / len(MIRROR_SHIFTS), "adding the errors of scan lenses and tube lenses")
        here, counted = next(results)
        for name, count in counted.items():
            setattr(coverage, name, getattr(coverage, name) + count)
        for relays in here:
            key = (relays.scan_count, relays.tube_count)
            found[key] = found[key].joined(relays) if key in found else relays
    return {key: relays.varied(KEPT, power, KEPT_OF_EACH_KIND) for key, relays in found.items()}


def _with_one_more_at(shared: tuple[RelayTask, Relays, np.ndarray], place: int) -> Relays:
    task, relays, pool = shared
    return with_one_more(task, relays, place, False, pool, GROWN_KEPT)


def _with_more_in_tube(
    task: RelayTask, relays: Relays, pool: np.ndarray, stop: Stop
) -> Relays | None:
    """The best relays with a lens more in the tube lens."""
    now = relays.take(np.arange(min(GROWN_FROM, len(relays))))
    grown: Relays | None = None
    places = range(now.scan_count, now.combination.shape[1] + 1)
    for more in in_order(_with_one_more_at, (task, now, pool), places):
        grown = more if grown is None else grown.joined(more)
        if stop():
            break
    return None if grown is None else polish(task, grown.best(KEPT), SWAP_ROUNDS, stop)


@dataclass
class PartLists:
    """The scan lenses, or the tube lenses, of one focal length that relays are made from.

    Attributes
    ----------
    groups : list of Group
        One for each number of lenses.
    alone : list of Group
        For two and for three lenses: the few that would be chosen by themselves
        (``APART_OF_EACH``).
    triples : int
        Triples with the focal length and the room.
    """

    groups: list[Group]
    alone: list[Group]
    triples: int = 0


def _improved_alone(shared: tuple[Designs, np.ndarray], limits: ScanTask) -> Designs:
    """Designs by themselves with their gaps moved and each lens exchanged for every other."""
    designs, pool = shared
    better = polished(limits, designs, 16, _never)
    if not len(better):
        return better
    return scan_improved_by_swaps(
        limits, better, pool, SWAP_BEAM, SWAP_SWEEPS, lambda *_: None, _never
    )[0]


def _never() -> bool:
    """For work that is given up between its items only."""
    return False


def part_lists(
    task: RelayTask,
    focal_mm: float,
    is_tube: bool,
    counts: set[int],
    pools: tuple[np.ndarray, np.ndarray, np.ndarray],
    progress: Progress,
    stop: Stop,
) -> PartLists:
    """Lists of scan lenses or tube lenses with each of ``counts`` lenses: every one of one or two,
    and of three the best by themselves. To these come the best by themselves with their gaps
    moved and each lens exchanged for every other: a triple that is only good at gaps between
    those that were tried is found like this. ``pools``: the lenses for one and for exchanging, for
    two, and for three."""
    pool, of_pairs, of_triples = pools
    wide_limits = part_task(task, focal_mm, is_tube, alone=False)
    own_limits = part_task(task, focal_mm, is_tube, alone=True)
    lists = PartLists([], [])

    def as_group(designs: Designs) -> Group:
        # Designs are as light from the pupil meets them: a tube lens the other way round
        combination, gaps_mm = seen_from_image(task, designs.combination, designs.gaps_mm, is_tube)
        return made_group(task, combination, gaps_mm, is_tube, focal_mm, tolerance=0.011)

    for count in sorted(counts):
        if stop():
            break
        if count == 1:
            lists.groups.append(singles(task, pool, is_tube, focal_mm))
            continue
        if count == 2:
            group = pairs(task, of_pairs, is_tube, focal_mm)
            designs = _pairs_alone(task, wide_limits, group, is_tube)
        else:
            designs, sums = all_triples(wide_limits, of_triples, TRIPLES_TRACED, progress, stop)
            lists.triples = sums.allowed
            # Of tube lenses only so many are joined
            group = as_group(designs.best(LIST_LENGTH if is_tube else TRIPLES_TRACED))
        by_limits = (wide_limits, own_limits)
        improved = in_order(_improved_alone, (designs.best(ALONE_KEPT), pool), by_limits, stop)
        # Fewer once it is stopped
        for limits, better in zip(by_limits, improved, strict=False):
            if not len(better):
                continue
            group = group.joined(as_group(better.best(ALONE_KEPT)))
            if limits is own_limits:
                few = as_group(better.take(_unlike_rows(better.combination, APART_OF_EACH)))
                if len(few):
                    lists.alone.append(few)
        lists.groups.append(group)
    return lists


def _unlike_rows(combination: np.ndarray, count: int) -> np.ndarray:
    """The first ``count`` rows that share at most one lens with each one taken before."""
    taken: list[int] = []
    for row in range(len(combination)):
        lenses = set(combination[row])
        if all(len(lenses & set(combination[other])) <= 1 for other in taken):
            taken.append(row)
        if len(taken) == count:
            break
    return np.array(taken, dtype=int)


def found_apart(
    task: RelayTask, scans: list[Group], tubes: list[Group], focal_mm: float
) -> Relays | None:
    """The best scan lenses and the best tube lenses of a focal length, each found by itself, put
    together as a user would: the distance between them set for parallel light, and the mirror and
    the objective where the beam wanders least and the image is best. Every pair of the few best
    is tried, and the best relay is returned: which is best alone is too close to call. Nothing in
    either search keeps the beam still, so here it may wander up to ``APART_WANDER``."""
    loose = replace(task, wander_limit=max(task.wander_limit, APART_WANDER))
    best = None
    for scan in scans:
        for tube in tubes:
            first, second = np.divmod(np.arange(len(scan) * len(tube)), len(tube))
            relays = as_relays(
                loose,
                Judged(scan, np.zeros((len(scan), 0), dtype=np.float32), np.zeros(len(scan))),
                Judged(tube, np.zeros((len(tube), 0), dtype=np.float32), np.zeros(len(tube))),
                (first, second),
                0.0,
                focal_mm,
            )
            relays = polish(loose, relays, 24, only_mirror=True).best(1)
            if len(relays) and (best is None or relays.merit[0] < best.merit[0]):
                best = relays
    return best


def _pairs_alone(task: RelayTask, limits: ScanTask, group: Group, is_tube: bool) -> Designs:
    """Pairs by themselves, traced with the mirror (or the objective) at their focal point."""
    combination, gaps_mm = seen_from_image(task, group.combination, group.gaps_mm, is_tube)
    mirror = limits.pupil_distances(combination, gaps_mm)
    _, merit = limits.trace_at(combination, gaps_mm, mirror)
    return Designs(combination, gaps_mm, mirror, merit)


def _with_gaps_moved(task: RelayTask, relays: Relays) -> Relays:
    return polish(task, relays, POLISH_ROUNDS)


def _gone_on_from(
    task: RelayTask,
    found: dict[tuple[int, int], Relays],
    counts: list[tuple[int, int]],
    pools: Pools,
    to_beat: dict[tuple[int, int], float],
    progress: Progress,
    stop: Stop,
) -> dict[tuple[int, int], Relays]:
    """The best relays of the lists with everything that is free moved, a third lens put in the tube
    lenses of two, and each lens exchanged for every other. The last is left out where the relays are
    ``CLEARLY_BEHIND``: ``to_beat`` has the best merit before it at the focal lengths so far, and is
    brought up to date."""
    results: dict[tuple[int, int], Relays] = {}
    needed = sorted({*counts, *((scan, 2) for scan, tube in counts if tube == 3)})
    with_any = [key for key in needed if key in found]
    moved = in_order(_with_gaps_moved, task, [found[key] for key in with_any], stop)
    for number, key in enumerate(needed):
        scan_count, tube_count = key
        words = f"{scan_count} + {tube_count} lenses"
        progress(number / len(needed), f"{words}: moving the gaps of the best")
        relays = next(moved, None) if key in with_any else None
        smaller = results.get((scan_count, 2))
        if tube_count == 3 and smaller is not None and len(smaller):
            grown = _with_more_in_tube(task, smaller, pools[1], stop)
            if grown is not None:
                relays = grown if relays is None else relays.joined(grown)
        if relays is None or not len(relays):
            continue
        merit = float(relays.merit.min())
        if merit > CLEARLY_BEHIND * to_beat.get(key, np.inf):
            results[key] = relays.best(BEST_LENGTH)
            continue
        to_beat[key] = min(merit, to_beat.get(key, np.inf))

        def swapping(fraction: float, text: str, done: int = number, words: str = words) -> None:
            progress((done + fraction) / len(needed), f"{words}: {text}")

        results[key] = improved_by_swaps(
            task, relays, pools, SWAP_BEAM, SWAP_SWEEPS, SWAP_ROUNDS, swapping, stop
        )
    return results


def searched_relays(
    task: RelayTask,
    counts: list[tuple[int, int]],
    progress: Progress,
    stop: Stop,
    on_found: Callable[[Relays], None] | None = None,
    symmetric: bool = False,
    each_focused: bool = False,
) -> SearchedRelays:
    """The best relays with each of ``counts``: (lenses in the scan lens, in the tube lens)
    (module docstring). ``on_found`` is called with those of each step that may be the best so
    far. ``symmetric``: the best mirror pairs of these numbers of lenses are looked for too, which
    changes nothing in the others. ``each_focused``: those that are best with a focus for each
    wavelength are looked for too, which changes nothing in the others either."""
    pool = representatives(task.lenses)
    of_pairs = few_representatives(task.lenses, 1.0, MOST_IN_PAIRS)
    finer = few_representatives(task.lenses, FINER_FOR_TRIPLES)
    looser = few_representatives(task.lenses, LOOSER_FOR_TRIPLES, MOST_ELSEWHERE)
    wide = _wide_enough(task, pool)
    coverage = RelayCoverage(
        ways=len(pool),
        ways_in_pairs=len(of_pairs),
        ways_for_triples=len(finer),
        ways_elsewhere=len(looser),
    )
    focals = focal_grid(*task.scan_focal_mm)[::-1]  # the longest is mostly the best
    scan_counts = {scan for scan, _ in counts}
    tube_counts = {tube for _, tube in counts}
    if 3 in tube_counts:  # some are made from those of two
        tube_counts.add(2)
    results: dict[tuple[int, int], Relays] = {}
    apart: list[Relays] = []
    mirrored: list[Relays] = []
    to_beat: dict[tuple[int, int], float] = {}
    own_task = replace(task, light=replace(task.light, own_focus=True))
    own_results: dict[tuple[int, int], Relays] = {}
    own_to_beat: dict[tuple[int, int], float] = {}
    # Where in the time of one focal length each step ends: the last two are done twice
    joined_at, gone_on_at = (0.45, 0.7) if each_focused else (0.6, 1.0)
    for number, focal_mm in enumerate(focals):
        if stop() or not len(wide):
            break

        def tell(low: float, high: float, done: int = number, f: float = focal_mm) -> Progress:
            return lambda fraction, text: progress(
                (done + low + (high - low) * fraction) / len(focals),
                f"Scan lens of {f:.0f} mm: {text}",
            )

        of_triples = finer if number == 0 else looser
        scans = part_lists(
            task, focal_mm, False, scan_counts, (pool, of_pairs, of_triples), tell(0.0, 0.2), stop
        )
        tubes = part_lists(
            task,
            focal_mm,
            True,
            tube_counts,
            (wide, _wide_enough(task, of_pairs), _wide_enough(task, of_triples)),
            tell(0.2, 0.3),
            stop,
        )
        coverage.triples += scans.triples
        coverage.tube_triples += tubes.triples
        if symmetric:
            tell(0.3, 0.3)(0.0, "the same lenses in both halves")
            halves = [each for each in scans.groups if (each.lens_count, each.lens_count) in counts]
            same_width = replace(task, magnification=1.0)
            mirrored += mirror_pairs(same_width, halves, pool, focal_mm, stop)
        together = found_apart(task, scans.alone, tubes.alone, focal_mm)
        if together is not None and on_found is not None:
            on_found(together)  # minutes before the first of those chosen together
        found = _joined_at(
            task, scans.groups, tubes.groups, focal_mm, coverage, tell(0.3, joined_at), stop
        )
        if together is not None:  # so that nothing found apart can be better
            apart.append(together)
            key = (together.scan_count, together.tube_count)
            together = polish(task, together, POLISH_ROUNDS, stop)  # by the limits that hold
            found[key] = found[key].joined(together) if key in found else together
        if on_found is not None:
            for relays in found.values():
                on_found(relays)
        # Each focal length by itself: together, the best of one crowd out what would become better
        here = _gone_on_from(
            task, found, counts, (pool, wide), to_beat, tell(joined_at, gone_on_at), stop
        )
        for key, relays in here.items():
            results[key] = results[key].joined(relays) if key in results else relays
            if on_found is not None:
                on_found(relays)
        if each_focused:
            own_found = _joined_at(
                own_task, scans.groups, tubes.groups, focal_mm, coverage, tell(0.7, 0.8), stop
            )
            own_here = _gone_on_from(
                own_task, own_found, counts, (pool, wide), own_to_beat, tell(0.8, 1.0), stop
            )
            for key, relays in own_here.items():
                own_results[key] = own_results[key].joined(relays) if key in own_results else relays
        coverage.focal_mm.append(focal_mm)
    coverage.finished = not stop()
    best = {key: results[key].best(BEST_LENGTH) for key in sorted(counts) if key in results}
    own_best = {
        key: own_results[key].best(BEST_LENGTH) for key in sorted(counts) if key in own_results
    }
    return SearchedRelays(best, apart, coverage, mirrored, own_best)
