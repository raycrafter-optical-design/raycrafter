"""The relays that a search for a scan lens and a tube lens together looks at (#593).

There are far too many relays to try each one: 100,000 scan lenses of two lenses and as many tube
lenses make ten thousand million, for one focal length. But what a scan lens and a tube lens do
wrong very nearly ADDS: the wavefront error of the relay is that of the one plus that of the other,
seen at the same angle and the same place in the beam. So each is traced once by itself
(``Group``), for one focal length and one place of the mirror, and its wavefront error, over all
angles and colours, is written as a row of a few numbers (``joined_groups``). The error of any
relay is then the length of the sum of two rows, and all relays of two lists are compared at some
hundred million a second.

- ``singles`` and ``pairs`` make the lists: every lens and every pair (triples: ``relay_lists``).
- ``joined_groups`` finds the best relays of two lists. How well this ranks was measured: see
  ``agent_docs/log/catalog.md``.
- ``improved_by_swaps`` goes on from the best relays, traced whole: each lens in turn is exchanged
  for every other.

It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from raycrafter.core import fast_trace
from raycrafter.core.fast_trace import Light
from raycrafter.core.lens_search import NOT_ALLOWED
from raycrafter.core.mounting_loss import mounting_loss_waves
from raycrafter.core.relay_task import Relays, RelayTask, polish
from raycrafter.core.search_limits import reach_behind, reach_in_front
from raycrafter.core.search_pupil import WEIGHTED_RAYS
from raycrafter.core.work_sharing import in_order

NUMBERS_KEPT = 14  # of the row that stands for a wavefront: more change nothing
ROWS_AT_A_TIME = 60_000
OF_EACH_KIND = 5  # relays of each order of positive and negative lenses that are gone on from
TRACED_PER_SWAP = 8  # of all lenses tried in one place of one relay, those that go on


@dataclass
class Group:
    """Scan lenses, or tube lenses, of one number of lenses and one focal length.

    Attributes
    ----------
    combination : ndarray [n, k] of int
        From the mirror to the objective, for tube lenses too.
    gaps_mm : ndarray [n, k - 1]
    pupil_mm : ndarray [n]
        For a scan lens: from the mirror to the first vertex, with the light at the image square to
        it. For a tube lens: the same from the back aperture to its last vertex.
    length_mm : ndarray [n]
        From the first vertex to the last, and on to the image between the two.
    """

    combination: np.ndarray
    gaps_mm: np.ndarray
    pupil_mm: np.ndarray
    length_mm: np.ndarray

    def __len__(self) -> int:
        return len(self.pupil_mm)

    @property
    def lens_count(self) -> int:
        return self.combination.shape[1]

    def take(self, rows: np.ndarray) -> Group:
        return Group(
            self.combination[rows], self.gaps_mm[rows], self.pupil_mm[rows], self.length_mm[rows]
        )

    def joined(self, other: Group) -> Group:
        """With another of the same number of lenses."""
        return Group(
            np.concatenate([self.combination, other.combination]),
            np.concatenate([self.gaps_mm, other.gaps_mm]),
            np.concatenate([self.pupil_mm, other.pupil_mm]),
            np.concatenate([self.length_mm, other.length_mm]),
        )


@dataclass
class Judged:
    """A ``Group`` traced with its pupil at one place: its wavefront errors, and more.

    Attributes
    ----------
    group : Group
    waves : ndarray [n, m] of float32
        The wavefront error at every angle, colour and ray, in waves, each times the root of its
        weight: the sum of the squares is the mean square error. The tilt of each angle and one
        common focus are taken out.
    loss : ndarray [n]
        What errors of mounting should add (``mounting_loss``), in waves RMS.
    """

    group: Group
    waves: np.ndarray
    loss: np.ndarray

    def __len__(self) -> int:
        return len(self.loss)

    def take(self, rows: np.ndarray) -> Judged:
        return Judged(self.group.take(rows), self.waves[rows], self.loss[rows])

    def alone(self, weight: float) -> np.ndarray:
        """The merit of each by itself, as built."""
        return np.sqrt((self.waves**2).sum(axis=1) + (weight * self.loss) ** 2)


def turned(task: RelayTask) -> np.ndarray:
    """For each oriented lens, the same lens turned round (itself if it is the same both ways)."""
    lenses = task.lenses
    partner = np.arange(len(lenses))
    where = {
        (int(shape), bool(way)): number
        for number, (shape, way) in enumerate(zip(lenses.shape_index, lenses.reversed, strict=True))
    }
    for number, (shape, way) in enumerate(zip(lenses.shape_index, lenses.reversed, strict=True)):
        partner[number] = where.get((int(shape), not way), number)
    return partner


def middle_power(task: RelayTask) -> np.ndarray:
    """1 / focal length of each lens at the middle wavelength."""
    return task.lenses.power[:, task.lenses.power.shape[1] // 2]


def seen_from_image(
    task: RelayTask, combination: np.ndarray, gaps_mm: np.ndarray, is_tube: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Lenses as light from their pupil meets them: a tube lens is taken from the objective's side,
    in the other order and each lens turned round. (Its own inverse.)"""
    if not is_tube:
        return combination, gaps_mm
    return turned(task)[combination[:, ::-1]], gaps_mm[:, ::-1]


def made_group(
    task: RelayTask,
    combination: np.ndarray,
    gaps_mm: np.ndarray,
    is_tube: bool,
    focal_mm: float,
    tolerance: float = 0.004,
) -> Group:
    """Those of the lenses that can have a focal length (of the scan lens; a tube lens's is
    ``magnification`` times that) and the room between them and the image, their last gap set."""
    if is_tube:
        focal = task.magnification * focal_mm
        gaps_mm = task.with_tube_focal_length(
            combination, gaps_mm, np.full(len(combination), focal)
        )
    else:
        focal = focal_mm
        gaps_mm = task.with_scan_focal_length(
            combination, gaps_mm, np.full(len(combination), focal)
        )
    matrix = task.matrix(combination, gaps_mm)
    lenses = task.lenses
    with np.errstate(all="ignore"):
        behind = -matrix[:, 0] / matrix[:, 2]
        in_front = -matrix[:, 3] / matrix[:, 2]
        to_image = in_front if is_tube else behind
        pupil = behind if is_tube else in_front
        rim = (
            reach_in_front(lenses, combination[:, 0])
            if is_tube
            else reach_behind(lenses, combination[:, -1])
        )
        length = lenses.length[combination].sum(axis=1) + gaps_mm.sum(axis=1) + to_image
        good = (
            (np.abs(-1.0 / matrix[:, 2] / focal - 1.0) <= tolerance)
            & (to_image - rim >= task.least_image_room_mm)
            & (length <= task.longest_mm)
        )
    return Group(combination, gaps_mm, pupil, length).take(np.flatnonzero(good))


def singles(task: RelayTask, pool: np.ndarray, is_tube: bool, focal_mm: float) -> Group:
    """Every single lens near the focal length."""
    return made_group(task, pool[:, None], np.zeros((len(pool), 0)), is_tube, focal_mm, 0.03)


def pairs(task: RelayTask, pool: np.ndarray, is_tube: bool, focal_mm: float) -> Group:
    """Every pair of ``pool`` whose gap can give it the focal length."""
    parts = []
    at_a_time = max(1, ROWS_AT_A_TIME // len(pool))
    for start in range(0, len(pool), at_a_time):
        first = np.repeat(pool[start : start + at_a_time], len(pool))
        combination = np.stack([first, np.tile(pool, len(first) // len(pool))], axis=1)
        parts.append(made_group(task, combination, np.zeros((len(first), 1)), is_tube, focal_mm))
    return joined(parts)


def joined(parts: list[Group]) -> Group:
    return Group(
        *(
            np.concatenate([getattr(each, name) for each in parts])
            for name in ("combination", "gaps_mm", "pupil_mm", "length_mm")
        )
    )


def _pupil_light(task: RelayTask, is_tube: bool) -> Light:
    return task.tube_light if is_tube else task.light


def pupil_bounds(task: RelayTask, group: Group, is_tube: bool) -> tuple[np.ndarray, np.ndarray]:
    """How near and how far the mirror, or the back aperture, may be from the vertex next to it."""
    lenses = task.lenses
    if is_tube:
        low, high = task.objective_range_mm
        rim = reach_behind(lenses, group.combination[:, -1])
    else:
        low, high = task.mirror_range_mm
        rim = reach_in_front(lenses, group.combination[:, 0])
    return low + rim, np.maximum(low + rim, high)


def judged(task: RelayTask, group: Group, is_tube: bool, mirror_shift_mm: float) -> Judged:
    """Trace a group with the mirror ``mirror_shift_mm`` further from the scan lens than its front
    focal point; the back aperture is then nearer to the tube lens by the square of the
    magnification as much. Those that have no room for that, or lose light, are left out."""
    shift = -(task.magnification**2) * mirror_shift_mm if is_tube else mirror_shift_mm
    pupil = group.pupil_mm + shift
    low, high = pupil_bounds(task, group, is_tube)
    room = (pupil >= low) & (pupil <= high)
    group, pupil = group.take(np.flatnonzero(room)), pupil[room]
    combination, gaps_mm = seen_from_image(task, group.combination, group.gaps_mm, is_tube)
    light = _pupil_light(task, is_tube)
    waves, passes = [], []
    for start in range(0, len(group), 1200):
        part = slice(start, start + 1200)
        rays = fast_trace.rays_through(
            task.lenses, combination[part], gaps_mm[part], pupil[part], light
        )
        waves.append(_waves(rays, light, is_tube))
        passes.append(rays.rim_use <= 1.0)
    count = len(light.relative_fields) * len(light.wavelengths_nm) * WEIGHTED_RAYS
    every = np.concatenate(waves) if waves else np.zeros((0, count), dtype=np.float32)
    good = np.concatenate(passes) if passes else np.zeros(0, dtype=bool)
    good &= np.isfinite(every).all(axis=1)
    rows = np.flatnonzero(good)
    loss = mounting_loss_waves(
        task.lenses, combination[rows], gaps_mm[rows], pupil[rows], light, task.mount
    )
    return Judged(group.take(rows), every[rows], loss)


def _waves(rays: fast_trace.Rays, light: Light, is_tube: bool) -> np.ndarray:
    """``Judged.waves`` of traced rays."""
    with np.errstate(all="ignore"):
        left = fast_trace.left_at_common_focus(
            rays.eikonal, rays.direction_y, rays.direction_z, light
        )[..., :WEIGHTED_RAYS]
    if is_tube:
        # The image turns the beam over: what is at the top of the beam at the mirror is at the
        # bottom of that at the back aperture. The rays of a ring are symmetric about the middle
        shape = left.shape
        left = left.reshape(*shape[:-1], 3, 4)[..., ::-1].reshape(shape)
    share = light.pupil.weights[:WEIGHTED_RAYS] / (left.shape[1] * left.shape[2])
    return (left * np.sqrt(share)).reshape(len(left), -1).astype(np.float32)


def joined_groups(
    task: RelayTask, scan: Judged, tube: Judged, mirror_shift_mm: float, kept: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The ``kept`` best relays of two lists, by adding their wavefront errors: the rows of
    ``scan``, of ``tube``, and the merit."""
    if not len(scan) or not len(tube):
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int), np.zeros(0)
    # The few directions in which the wavefronts differ most say all there is
    both = np.concatenate([scan.waves[:4000], tube.waves[:4000]]).astype(float)
    _, axes = np.linalg.eigh(both.T @ both)
    axes = axes[:, -NUMBERS_KEPT:].astype(np.float32)
    first, second = scan.waves @ axes, tube.waves @ axes
    weight = task.mounting_loss_weight
    own_first = ((first**2).sum(axis=1) + (weight * scan.loss) ** 2).astype(np.float32)
    own_second = ((second**2).sum(axis=1) + (weight * tube.loss) ** 2).astype(np.float32)
    # Its pupil distances are part of the length: the mirror's shift, and what follows from it
    shift = mirror_shift_mm * (1.0 - task.magnification**2)
    long_first = scan.group.length_mm + scan.group.pupil_mm + shift
    long_second = tube.group.length_mm + tube.group.pupil_mm
    gdd = [np.zeros(len(each), dtype=np.float32) for each in (scan, tube)]
    if task.gdd_fs2 is not None:
        gdd = [
            task.gdd_fs2[each.group.combination].sum(axis=1).astype(np.float32)
            for each in (scan, tube)
        ]
    found: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    limit = np.inf
    at_a_time = max(1, 12_000_000 // len(tube))
    for start in range(0, len(scan), at_a_time):
        part = slice(start, start + at_a_time)
        square = (first[part] @ second.T) * 2.0
        square += own_first[part][:, None]
        square += own_second[None]
        square[long_first[part][:, None] + long_second[None] > task.longest_mm] = np.inf
        if task.gdd_fs2 is not None:
            total = np.abs(gdd[0][part][:, None] + gdd[1][None])
            square[~(total <= task.largest_gdd_fs2)] = np.inf
        flat = square.ravel()
        rows = np.flatnonzero(flat < limit)
        if len(rows) > kept:
            rows = rows[np.argpartition(flat[rows], kept)[:kept]]
        found.append((rows // len(tube) + start, rows % len(tube), flat[rows]))
        merged = np.concatenate([each[2] for each in found])
        if len(merged) > kept:
            limit = float(np.partition(merged, kept)[kept])
    of_scan, of_tube, square = (np.concatenate(each) for each in zip(*found, strict=True))
    order = np.argsort(square)[:kept]
    order = order[np.isfinite(square[order])]
    return of_scan[order], of_tube[order], np.sqrt(np.maximum(square[order], 0.0))


def as_relays(
    task: RelayTask,
    scan: Judged,
    tube: Judged,
    rows: tuple[np.ndarray, np.ndarray],
    mirror_shift_mm: float,
    focal_mm: float,
) -> Relays:
    """Pairs of the two lists as relays, traced whole."""
    first, second = scan.group.take(rows[0]), tube.group.take(rows[1])
    combination = np.concatenate([first.combination, second.combination], axis=1)
    gaps_mm = np.concatenate([first.gaps_mm, np.zeros((len(first), 1)), second.gaps_mm], axis=1)
    scan_count = first.combination.shape[1]
    settled = task.complete(combination, gaps_mm, scan_count, np.full(len(first), focal_mm))
    mirror = np.clip(first.pupil_mm + mirror_shift_mm, settled.nearest_mm, settled.furthest_mm)
    return traced_relays(task, combination, scan_count, settled.gaps_mm, mirror, settled.allowed)


def traced_relays(
    task: RelayTask,
    combination: np.ndarray,
    scan_count: int,
    gaps_mm: np.ndarray,
    mirror_mm: np.ndarray,
    allowed: np.ndarray,
) -> Relays:
    """Relays with their merit by real rays."""
    _, objective, _, merit = task.trace_at(combination, gaps_mm, mirror_mm)
    merit = np.where(allowed, merit, NOT_ALLOWED + np.minimum(merit, NOT_ALLOWED))
    return Relays(combination, scan_count, gaps_mm, mirror_mm, objective, merit)


def _tried(
    task: RelayTask,
    combination: np.ndarray,
    scan_count: int,
    gaps_mm: np.ndarray,
    focal_mm: np.ndarray,
    mirror_mm: np.ndarray,
    each: int,
    kept: int,
) -> Relays:
    """Trace relays that come in runs of ``each``, and keep the ``kept`` best of every run."""
    parts = []
    runs = max(1, ROWS_AT_A_TIME // each)
    for start in range(0, len(combination), runs * each):
        rows = slice(start, start + runs * each)
        settled = task.complete(combination[rows], gaps_mm[rows], scan_count, focal_mm[rows])
        mirror = np.clip(mirror_mm[rows], settled.nearest_mm, settled.furthest_mm)
        good = np.flatnonzero(settled.allowed)
        relays = traced_relays(
            task,
            combination[rows][good],
            scan_count,
            settled.gaps_mm[good],
            mirror[good],
            np.ones(len(good), dtype=bool),
        )
        merit = np.full(len(settled.allowed), np.inf)
        merit[good] = relays.merit
        place = np.zeros(len(merit), dtype=int)
        place[good] = np.arange(len(good))
        best = np.argsort(merit.reshape(-1, each), axis=1)[:, :kept]
        best = (best + np.arange(len(best))[:, None] * each).ravel()
        parts.append(relays.take(place[best[merit[best] < NOT_ALLOWED]]))
    result = parts[0]
    for part in parts[1:]:
        result = result.joined(part)
    return result


def _focal(task: RelayTask, relays: Relays) -> np.ndarray:
    count = relays.scan_count
    return task.focal_length(relays.combination[:, :count], relays.gaps_mm[:, : count - 1])


def with_one_exchanged(
    task: RelayTask, relays: Relays, place: int, pool: np.ndarray, kept: int
) -> Relays:
    """Each relay with each lens of ``pool`` in one place: the ``kept`` best of each."""
    count = len(pool)
    combination = np.repeat(relays.combination, count, axis=0)
    combination[:, place] = np.tile(pool, len(relays))
    return _tried(
        task,
        combination,
        relays.scan_count,
        np.repeat(relays.gaps_mm, count, axis=0),
        np.repeat(_focal(task, relays), count),
        np.repeat(relays.mirror_mm, count),
        count,
        kept,
    )


def with_one_more(
    task: RelayTask, relays: Relays, place: int, in_scan: bool, pool: np.ndarray, kept: int
) -> Relays:
    """Each relay with each lens of ``pool`` added in front of the lens at ``place`` (behind the
    last if there is none), as part of the scan lens or of the tube lens: the ``kept`` best."""
    count = len(pool)
    combination = np.insert(np.repeat(relays.combination, count, axis=0), place, 0, axis=1)
    combination[:, place] = np.tile(pool, len(relays))
    # The new gap starts as small as it can be; ``complete`` sees to that
    gaps_mm = np.insert(np.repeat(relays.gaps_mm, count, axis=0), max(place - 1, 0), 0.0, axis=1)
    return _tried(
        task,
        combination,
        relays.scan_count + int(in_scan),
        gaps_mm,
        np.repeat(_focal(task, relays), count),
        np.repeat(relays.mirror_mm, count),
        count,
        kept,
    )


Pools = tuple[np.ndarray, np.ndarray]  # the lenses for the scan lens and for the tube lens


def _exchanged_at(shared: tuple[RelayTask, Relays, Pools], place: int) -> Relays:
    task, relays, pools = shared
    pool = pools[0] if place < relays.scan_count else pools[1]
    return with_one_exchanged(task, relays, place, pool, TRACED_PER_SWAP)


def improved_by_swaps(
    task: RelayTask,
    relays: Relays,
    pools: Pools,
    beam: int,
    sweeps: int,
    rounds: int,
    progress: Callable[[float, str], None],
    stop: Callable[[], bool],
) -> Relays:
    """A beam search: in each sweep, the ``beam`` best, and the best ``OF_EACH_KIND`` of each order of
    positive and negative lenses (``Relays.varied``), have each lens exchanged for every other where
    that was not done yet, and the best of those have what is free moved (``polish``)."""
    power = middle_power(task)
    every = relays.best(len(relays))
    expanded: set[tuple[int, ...]] = set()
    for sweep in range(sweeps):
        progress(sweep / sweeps, "exchanging one lens at a time")
        now = every.varied(beam, power, OF_EACH_KIND)
        rows = [row for row in range(len(now)) if tuple(now.combination[row]) not in expanded]
        if not rows or stop():
            break
        now = now.take(np.array(rows))
        expanded.update(tuple(row) for row in now.combination)
        new: Relays | None = None
        for part in in_order(_exchanged_at, (task, now, pools), range(relays.combination.shape[1])):
            new = part if new is None else new.joined(part)
            if stop():
                break
        if new is None or not len(new):
            continue
        known = {tuple(row) for row in every.combination}
        fresh = [row for row in range(len(new)) if tuple(new.combination[row]) not in known]
        new = new.take(np.array(fresh, dtype=int))
        new = new.varied(3 * beam, power, 3 * OF_EACH_KIND)
        every = every.joined(polish(task, new, rounds, stop))
        every = every.varied(20 * beam, power, 10 * OF_EACH_KIND)
    return every
