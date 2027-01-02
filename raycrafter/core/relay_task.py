"""What a scan lens and a tube lens must do TOGETHER, for the search over catalogue lenses (#593):
``RelayTask``, and real rays through whole relays.

A relay takes the beam from the scan mirror to the back aperture of the objective: parallel in,
parallel out, wider by the magnification, and turned by an angle that is smaller by as much. The
scan lens makes an image between the two, and the tube lens makes the light parallel again. Only
the light that arrives at the back aperture counts, so what one lens does wrong the other may undo.

**What is set, and what is free** (``RelayTask.complete``). A relay is a row of lenses, the first
``scan_count`` of them the scan lens. Its gaps follow from what it is for:

- one gap inside the scan lens gives it its focal length, which may be anything in a range;
- one gap inside the tube lens gives that ``magnification`` times this focal length;
- the gap between the two lenses makes the light leave parallel;
- where the mirror is imaged is where the back aperture goes, and that follows from the distance
  between the mirror and the scan lens (``mirror_range``).

So the scan lens's focal length, the mirror's distance and the other gaps are free (``polish``).

**How it is judged** (``trace_at``). The objective is taken as perfect: the light at its back
aperture is compared with parallel light, tilt taken out for each angle (and for each colour, unless
the colours are used together) and ONE focus for all angles and colours, the one that is best for
the worst of them. What errors of mounting should add (``mounting_loss``) and a beam that wanders
on the back aperture count too.

This is a ranking tool; ``relay_search`` has the best checked by RayCrafter. It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core import fast_trace
from raycrafter.core.fast_trace import Light, Traced
from raycrafter.core.lens_search import NOT_ALLOWED
from raycrafter.core.mount_presets import DEFAULT_MOUNT, MountPreset
from raycrafter.core.mounting_loss import mounting_loss_waves
from raycrafter.core.oriented_lenses import OrientedLenses
from raycrafter.core.scan_lens_task import even_focus, even_merit, light_for_bow, over_bow_waves
from raycrafter.core.search_limits import reach_behind, reach_in_front

WAVES_PER_PERCENT_WANDER = 0.05  # added to the merit for each per cent of wander over the limit
CHUNK = 1200  # relays traced at a time, which bounds the memory
ROUNDING = 1e-6

Stop = Callable[[], bool]


@dataclass
class Relays:
    """Relays with one number of lenses in each of their two parts, as arrays.

    Attributes
    ----------
    combination : ndarray [n, k] of int
        The lenses, from the mirror to the objective.
    scan_count : int
        How many of them are the scan lens.
    gaps_mm : ndarray [n, k - 1]
        Between them, vertex to vertex.
    mirror_mm : ndarray [n]
        From the mirror to the first vertex.
    objective_mm : ndarray [n]
        From the last vertex to the back aperture.
    merit : ndarray [n]
        In waves (``RelayTask.trace_at``); ``NOT_ALLOWED`` or more for one that breaks a limit.
    """

    combination: np.ndarray
    scan_count: int
    gaps_mm: np.ndarray
    mirror_mm: np.ndarray
    objective_mm: np.ndarray
    merit: np.ndarray

    def __len__(self) -> int:
        return len(self.merit)

    @property
    def tube_count(self) -> int:
        return self.combination.shape[1] - self.scan_count

    def take(self, rows: np.ndarray) -> Relays:
        return Relays(
            self.combination[rows],
            self.scan_count,
            self.gaps_mm[rows],
            self.mirror_mm[rows],
            self.objective_mm[rows],
            self.merit[rows],
        )

    def best(self, count: int) -> Relays:
        """The ``count`` best that are allowed, each set of lenses once."""
        order = np.argsort(self.merit, kind="stable")
        order = order[self.merit[order] < NOT_ALLOWED]
        _, first = np.unique(self.combination[order], axis=0, return_index=True)
        return self.take(order[np.sort(first)[:count]])

    def varied(self, count: int, lens_power: np.ndarray, of_each: int) -> Relays:
        """The ``count`` best as in ``best``, and the ``of_each`` best of each order of positive and
        negative lenses. Exchanging one lens at a time hardly ever leads from one such order to
        another, so a search that goes on from the best alone stays among relays like them."""
        every = self.best(len(self))
        signs = lens_power[every.combination] > 0.0
        kind = signs @ (1 << np.arange(signs.shape[1]))
        place = np.zeros(len(every), dtype=int)  # among those of its kind
        for each in np.unique(kind):
            rows = np.flatnonzero(kind == each)
            place[rows] = np.arange(len(rows))
        return every.take(np.flatnonzero((np.arange(len(every)) < count) | (place < of_each)))

    def joined(self, other: Relays) -> Relays:
        assert self.scan_count == other.scan_count
        return Relays(
            np.concatenate([self.combination, other.combination]),
            self.scan_count,
            np.concatenate([self.gaps_mm, other.gaps_mm]),
            np.concatenate([self.mirror_mm, other.mirror_mm]),
            np.concatenate([self.objective_mm, other.objective_mm]),
            np.concatenate([self.merit, other.merit]),
        )


def no_relays(scan_count: int, tube_count: int) -> Relays:
    count = scan_count + tube_count
    nothing = np.zeros(0)
    return Relays(
        np.zeros((0, count), dtype=int),
        scan_count,
        np.zeros((0, count - 1)),
        nothing,
        nothing,
        nothing,
    )


@dataclass
class Settled:
    """Relays whose gaps have been set (``RelayTask.complete``).

    Attributes
    ----------
    allowed : ndarray [n] of bool
        Those that keep every limit to first order.
    gaps_mm : ndarray [n, k - 1]
    focal_mm : ndarray [n]
        Of the scan lens.
    nearest_mm, furthest_mm : ndarray [n]
        Between which the mirror may stand in front of the first vertex, so that it has its room
        and its image is where the back aperture may be.
    image_from_mirror : ndarray [n, 2]
        ``constant - slope * mirror distance`` is where the mirror's image is behind the last
        vertex.
    """

    allowed: np.ndarray
    gaps_mm: np.ndarray
    focal_mm: np.ndarray
    nearest_mm: np.ndarray
    furthest_mm: np.ndarray
    image_from_mirror: np.ndarray


@dataclass
class RelayTask:
    """What a relay must do, and how it is judged (module docstring).

    Attributes
    ----------
    lenses : OrientedLenses
        The lenses to choose from.
    light : Light
        The beam at the scan mirror, its largest angle and the wavelengths.
    magnification : float
        The beam at the back aperture over that at the mirror: the tube lens's focal length over
        the scan lens's.
    magnification_tolerance : float
        How far from it a relay may be where no gap gives it, as a share.
    scan_focal_mm : (float, float)
        The range of the scan lens's focal length.
    mirror_range_mm : (float, float)
        The least distance from the mirror to the nearest glass, and the greatest to the first
        vertex.
    objective_range_mm : (float, float)
        The same between the last glass and the back aperture: the least is what stays free for a
        dichroic, a cube and the mounts.
    longest_mm : float
        From the mirror to the back aperture.
    least_image_room_mm : float
        The least distance from the image between the two lenses to glass on either side: dust
        and scratches on a face near it would be seen, and a strong pulse could harm it.
    clearance_mm : float
        The least air between two lenses.
    wander_limit : float
        How far the middle of the beam may move on the back aperture over the scan, as a share of
        the back aperture's diameter.
    back_aperture_mm : float
        Its diameter, which the beam need not fill.
    mounting_loss_weight : float
        As ``ScanTask.mounting_loss_weight``.
    mount : MountPreset
        As ``ScanTask.mount``.
    gdd_fs2 : ndarray or None
        Of each lens, where there is a limit.
    largest_gdd_fs2 : float
    largest_bow_per_mm : float
        How much the curvature of the wavefronts at the back aperture may differ over the scan.
    """

    lenses: OrientedLenses
    light: Light
    magnification: float
    scan_focal_mm: tuple[float, float]
    mirror_range_mm: tuple[float, float]
    objective_range_mm: tuple[float, float]
    longest_mm: float
    back_aperture_mm: float
    magnification_tolerance: float = 0.01
    least_image_room_mm: float = 5.0
    clearance_mm: float = 1.0
    wander_limit: float = 0.03
    mounting_loss_weight: float = 0.0
    mount: MountPreset = DEFAULT_MOUNT
    gdd_fs2: np.ndarray | None = None
    largest_gdd_fs2: float = np.inf
    largest_bow_per_mm: float = np.inf

    @property
    def tube_light(self) -> Light:
        """The light as the tube lens has it, seen from the objective: the wide beam at the
        small angle."""
        angle = np.arctan(np.tan(np.deg2rad(self.light.field_deg)) / self.magnification)
        return replace(
            self.light,
            semi_diameter_mm=self.magnification * self.light.semi_diameter_mm,
            field_deg=float(np.rad2deg(angle)),
        )

    def _smallest(self, combination: np.ndarray, place: int) -> np.ndarray:
        return fast_trace.smallest_gaps(
            self.lenses, combination[:, place], combination[:, place + 1], self.clearance_mm
        )

    def matrix(self, combination: np.ndarray, gaps_mm: np.ndarray) -> np.ndarray:
        """The paraxial matrix [n, 4] of a row of lenses at the middle wavelength."""
        return fast_trace.whole_matrix(self.lenses, combination, gaps_mm, self.light.reference)

    def focal_length(self, combination: np.ndarray, gaps_mm: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            return -1.0 / self.matrix(combination, gaps_mm)[:, 2]

    def with_scan_focal_length(
        self, combination: np.ndarray, gaps_mm: np.ndarray, focal_mm: np.ndarray
    ) -> np.ndarray:
        """The gaps of scan lenses [n, k] with the last one set for a focal length, or at its
        smallest where that would be less."""
        if combination.shape[1] == 1:
            return gaps_mm
        front = self.matrix(combination[:, :-1], gaps_mm[:, :-1])
        last = self.lenses.matrices[combination[:, -1], self.light.reference]
        gap = fast_trace.last_gap_for_focal_length(front, last, focal_mm)
        return self._with_gap(combination, gaps_mm, combination.shape[1] - 2, gap)

    def with_tube_focal_length(
        self, combination: np.ndarray, gaps_mm: np.ndarray, focal_mm: np.ndarray
    ) -> np.ndarray:
        """The same of tube lenses, with their first gap."""
        if combination.shape[1] == 1:
            return gaps_mm
        first = self.lenses.matrices[combination[:, 0], self.light.reference]
        rest = self.matrix(combination[:, 1:], gaps_mm[:, 1:])
        gap = fast_trace.last_gap_for_focal_length(first, rest, focal_mm)
        return self._with_gap(combination, gaps_mm, 0, gap)

    def _with_gap(
        self, combination: np.ndarray, gaps_mm: np.ndarray, place: int, gap: np.ndarray
    ) -> np.ndarray:
        gaps_mm = gaps_mm.copy()
        gap = np.where(np.isfinite(gap), gap, -1.0)
        gaps_mm[:, place] = np.maximum(gap, self._smallest(combination, place))
        return gaps_mm

    def complete(
        self,
        combination: np.ndarray,
        gaps_mm: np.ndarray,
        scan_count: int,
        focal_mm: np.ndarray,
    ) -> Settled:
        """Set the gaps that follow from the others and from the scan lens's focal length, and say
        which relays are then allowed (module docstring)."""
        gaps_mm = np.array(gaps_mm, dtype=float)
        for place in range(gaps_mm.shape[1]):
            if place != scan_count - 1:
                gaps_mm[:, place] = np.maximum(
                    gaps_mm[:, place], self._smallest(combination, place)
                )
        scan, tube = combination[:, :scan_count], combination[:, scan_count:]
        in_scan, in_tube = gaps_mm[:, : scan_count - 1], gaps_mm[:, scan_count:]
        if tube.shape[1] == 1:  # its focal length is what it is, so the scan lens follows it
            focal_mm = self.focal_length(tube, in_tube) / self.magnification
        in_scan = self.with_scan_focal_length(scan, in_scan, focal_mm)
        focal_mm = self.focal_length(scan, in_scan)  # not always the one asked for
        in_tube = self.with_tube_focal_length(tube, in_tube, self.magnification * focal_mm)
        return self.settled(combination, in_scan, in_tube)

    def settled(self, combination: np.ndarray, in_scan: np.ndarray, in_tube: np.ndarray) -> Settled:
        """Relays whose gaps inside the scan lens and inside the tube lens are what they are: the
        distance between the two set for parallel light, and which relays are allowed."""
        scan_count = in_scan.shape[1] + 1
        scan, tube = combination[:, :scan_count], combination[:, scan_count:]
        focal_mm = self.focal_length(scan, in_scan)
        first, second = self.matrix(scan, in_scan), self.matrix(tube, in_tube)
        with np.errstate(all="ignore"):
            behind_scan = -first[:, 0] / first[:, 2]  # from each lens to the image between them
            before_tube = -second[:, 3] / second[:, 2]
            ratio = first[:, 2] / second[:, 2] / self.magnification
        gaps_mm = np.concatenate([in_scan, (behind_scan + before_tube)[:, None], in_tube], axis=1)
        whole = fast_trace.multiply(second, fast_trace.with_gap(first, behind_scan + before_tube))
        with np.errstate(all="ignore"):
            constant, slope = -whole[:, 1] / whole[:, 3], whole[:, 0] / whole[:, 3]
        lenses = self.lenses
        least = self.mirror_range_mm[0] + reach_in_front(lenses, combination[:, 0])
        most = np.maximum(least, self.mirror_range_mm[1])
        behind = reach_behind(lenses, combination[:, -1])
        with np.errstate(all="ignore"):
            nearest = np.maximum(least, (constant - self.objective_range_mm[1]) / slope)
            furthest = np.minimum(most, (constant - self.objective_range_mm[0] - behind) / slope)
            length = lenses.length[combination].sum(axis=1) + gaps_mm.sum(axis=1) + constant
            # The whole length falls as the mirror moves back, as its image comes nearer by the
            # square of the magnification (which is 1 or more)
            falls = np.maximum(slope - 1.0, 1e-3)
            nearest = np.maximum(nearest, (length - self.longest_mm) / falls)
            room = self.least_image_room_mm
            allowed = (
                (focal_mm >= self.scan_focal_mm[0] * (1.0 - ROUNDING))
                & (focal_mm <= self.scan_focal_mm[1] * (1.0 + ROUNDING))
                & (np.abs(ratio - 1.0) <= self.magnification_tolerance)
                & (behind_scan - reach_behind(lenses, scan[:, -1]) >= room)
                & (before_tube - reach_in_front(lenses, tube[:, 0]) >= room)
                & (nearest <= furthest)
            )
        if self.gdd_fs2 is not None:
            gdd = np.abs(self.gdd_fs2[combination].sum(axis=1))
            allowed &= gdd <= self.largest_gdd_fs2
        return Settled(
            allowed, gaps_mm, focal_mm, nearest, furthest, np.stack([constant, slope], axis=1)
        )

    def trace_at(
        self, combination: np.ndarray, gaps_mm: np.ndarray, mirror_mm: np.ndarray
    ) -> tuple[Traced, np.ndarray, np.ndarray, np.ndarray]:
        """Real rays through whole relays.

        Returns
        -------
        traced : Traced
            ``rms_waves`` against parallel light; ``focus_mm`` is the common curvature (1/mm) taken
            out, ``height_mm`` where the middle of each beam is on the back aperture.
        objective_mm : ndarray [n]
            Where the back aperture is best, behind the last vertex: where the beam wanders least.
        wander : ndarray [n]
            How far the middle of the beam is from the axis there at most, over the aperture's
            diameter.
        merit : ndarray [n]
        """
        parts, planes, wanders = [], [], []
        light = light_for_bow(self.light, self.largest_bow_per_mm)
        reach = reach_behind(self.lenses, combination[:, -1])
        for start in range(0, len(combination), CHUNK):
            part = slice(start, start + CHUNK)
            rays = fast_trace.rays_through(
                self.lenses, combination[part], gaps_mm[part], mirror_mm[part], light
            )
            with np.errstate(all="ignore"):
                traced, plane_mm, wander = against_parallel_light(
                    rays,
                    light,
                    self.objective_range_mm[0] + reach[part],
                    self.objective_range_mm[1],
                )
            parts.append(traced)
            planes.append(plane_mm)
            wanders.append(wander / self.back_aperture_mm)
        if not parts:
            nothing = np.zeros((0, len(light.relative_fields), len(light.wavelengths_nm)))
            none = np.zeros(0)
            empty = Traced(nothing, none, none, nothing, nothing, nothing, nothing)
            return empty, none, none, none
        joined = Traced(
            *(
                np.concatenate([getattr(each, name) for each in parts])
                for name in (
                    "rms_waves",
                    "focus_mm",
                    "rim_use",
                    "height_mm",
                    "slope",
                    "focus_linear",
                    "focus_square",
                )
            )
        )
        bow_cost = over_bow_waves(joined, light, self.largest_bow_per_mm)
        even_focus(joined, self.light.own_focus, self.light.flat_field)
        wander = np.concatenate(wanders)
        merit = even_merit(joined.rms_waves)
        if self.mounting_loss_weight:
            loss = mounting_loss_waves(
                self.lenses, combination, gaps_mm, mirror_mm, light, self.mount
            )
            merit = np.hypot(merit, self.mounting_loss_weight * loss)
        over = np.where(np.isfinite(wander), 100.0 * (wander - self.wander_limit), 100.0)
        merit = merit + WAVES_PER_PERCENT_WANDER * np.maximum(0.0, over) + bow_cost
        merit = np.where(joined.rim_use > 1.0, NOT_ALLOWED + np.minimum(merit, NOT_ALLOWED), merit)
        return joined, np.concatenate(planes), wander, merit


def against_parallel_light(
    rays: fast_trace.Rays, light: Light, least_mm: np.ndarray, most_mm: float
) -> tuple[Traced, np.ndarray, np.ndarray]:
    """The wavefront of the light that leaves relays, on the plane between ``least_mm`` and
    ``most_mm`` behind the last vertex where the middle of the beam wanders least: ``Traced``, that
    plane, and how far (mm) the middle of the beam is from the axis there at most."""
    chief = fast_trace.CHIEF
    slope = rays.direction_y[..., chief] / rays.direction_z[..., chief]
    at_vertex = rays.y[..., chief] - rays.z[..., chief] * slope
    plane_mm = -(at_vertex * slope).sum(axis=(1, 2)) / (slope**2).sum(axis=(1, 2))
    plane_mm = np.clip(plane_mm, least_mm, np.maximum(least_mm, most_mm))
    to_plane = (plane_mm[:, None, None, None] - rays.z) / rays.direction_z
    x = rays.x + to_plane * rays.direction_x
    y = rays.y + to_plane * rays.direction_y
    middle = y[..., chief].copy()
    # Less the plane wave in the direction of the beam's middle
    path = rays.path + to_plane - y * rays.direction_y[..., chief, None]
    curved = (x**2 + (y - middle[..., None]) ** 2) / 2.0
    rms, curvature, linear, square = fast_trace.rms_at_common_focus(path, y, curved, light)
    traced = Traced(
        np.where(np.isfinite(rms), rms, fast_trace.NO_RESULT),
        curvature,
        rays.rim_use,
        middle,
        np.zeros_like(middle),
        linear,
        square,
    )
    return traced, plane_mm, np.abs(middle).max(axis=(1, 2))


def polish(
    task: RelayTask,
    relays: Relays,
    rounds: int,
    stop: Stop | None = None,
    only_mirror: bool = False,
    mirrored: bool = False,
) -> Relays:
    """Move all that is free in each relay (the scan lens's focal length, the mirror, and the gaps
    that do not follow from these) for the best merit by real rays, best first: a pattern search
    over all of them at once, as ``lens_search.refine``. ``only_mirror``: the scan lens and the
    tube lens stay as they are, and only where the mirror and the back aperture stand moves.
    ``mirrored``: the tube lens is the scan lens turned round, and each of its gaps moves with the
    same one there (``relay_symmetric``)."""
    count, scan_count = len(relays), relays.scan_count
    if not count:
        return relays
    combination = relays.combination
    lens_count = combination.shape[1]
    follow = {scan_count - 2, scan_count - 1, scan_count}  # gaps set by ``complete``
    free = [place for place in range(lens_count - 1) if place not in follow]
    if mirrored:
        free = [place for place in free if place < scan_count]

    def cost(parameters: np.ndarray) -> tuple[np.ndarray, ...]:
        gaps = np.zeros((count, lens_count - 1))
        gaps[:, free] = parameters[:, 2:]
        if mirrored:
            gaps[:, [lens_count - 2 - place for place in free]] = parameters[:, 2:]
        settled = task.complete(combination, gaps, scan_count, parameters[:, 0])
        mirror = np.clip(parameters[:, 1], settled.nearest_mm, settled.furthest_mm)
        mirror = np.where(np.isfinite(mirror), mirror, task.mirror_range_mm[0])
        _, objective, _, merit = task.trace_at(combination, settled.gaps_mm, mirror)
        merit = np.where(settled.allowed, merit, NOT_ALLOWED + np.minimum(merit, NOT_ALLOWED))
        return merit, settled.gaps_mm, mirror, objective

    focal = task.focal_length(combination[:, :scan_count], relays.gaps_mm[:, : scan_count - 1])
    parameters = np.concatenate(
        [focal[:, None], relays.mirror_mm[:, None], relays.gaps_mm[:, free]], axis=1
    )
    best = [np.array(each) for each in cost(parameters)]
    steps = np.full(parameters.shape, 0.03) * focal[:, None]
    steps[:, 1] *= 2.0
    for _ in range(rounds):
        if stop is not None and stop():
            break
        for column in [1] if only_mirror else range(parameters.shape[1]):
            helped = np.zeros(count, dtype=bool)
            for sign in (1.0, -1.0):
                trial = parameters.copy()
                trial[:, column] += sign * steps[:, column]
                if column == 0:
                    trial[:, 0] = np.clip(trial[:, 0], *task.scan_focal_mm)
                tried = cost(trial)
                better = tried[0] < best[0] - 1e-7
                parameters[better] = trial[better]
                for kept, new in zip(best, tried, strict=True):
                    kept[better] = new[better]
                helped |= better
            steps[:, column] = np.where(helped, steps[:, column] * 1.3, steps[:, column] * 0.45)
    merit, gaps_mm, mirror, objective = best
    return Relays(combination, scan_count, gaps_mm, mirror, objective, merit).best(count)
