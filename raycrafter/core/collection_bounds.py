"""Upper bounds for the light collection search (#593): what a lens in the first or the last
slot can deliver at best, whatever stands in the other slots.

- **The first lens** (``slot_bounds``): no design delivers more than the light that is
  left behind its first lens and the cubes after it, wherever they stand.
- **The last lens** (``is_last``): size x NA is kept, so the detector receives no more
  than it could send back out, through its housing, the last lens and the cubes in front of it,
  as a share of the guide's size x NA. The same trace, backwards. The light of a phantom behind an
  objective is not even over its size x NA: there it is the most light that any part of that size
  holds (``collection_phantom.most_light_in``).

Both count each ray's own losses in that lens (``collection_trace``), so they bound the score that
designs are ranked by: the share *in a mount*, as ``Prepared.lenses`` pass light only inside their
clear apertures, which are round rims like the glass's own, only narrower. A pair's bound takes the
other lens at the most it can pass (``Prepared.most_passed``): ``pair_bounds``.

**What the bounds rest on.**

- *Every distance is covered*, not only those tried (``collection_trace.most_light_past`` says
  how), but for rays that just graze a rim, and as far as a lens acts to first order.
- *The integrals are sums over rays*, so each bound gets ``RAY_ERROR``, for their sampling error:
  measured against 16 times as many rays forwards and 4 times backwards, on every twelfth lens of
  two scenes, no bound fell below the larger sum (with 4096 rays backwards, one did, by 0.006).

So they are not a proof in the mathematical sense, and the user is told so
(``collection_words.statement``). What they bound is the share with *many* rays and the
detector's true edge (``collection_problem.true_scores``). The few rays with which gaps are
searched say 1 to 5 points too much, as the gaps are fitted to those very rays; an earlier version
compared the two, and needed margins of 1 and 3 points for it (evaluation#318, Job 27). It has
no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from raycrafter.core.collection_phantom import (
    PhantomSource,
    etendue_of_light,
    most_light_in,
)
from raycrafter.core.collection_problem import (
    FURTHEST_MM,
    FURTHEST_TO_DETECTOR_MM,
    Prepared,
    first_reach_mm,
    least_from_source_mm,
    source_rays,
)
from raycrafter.core.collection_scene import detector_samples, source_etendue_mm2
from raycrafter.core.collection_trace import (
    PathData,
    Rays,
    colours_in_turn,
    light_past,
    most_light_past,
)
from raycrafter.core.face_reflection import ASSUMED

RAY_ERROR = 0.005
PHOTON_ERROR = 0.015  # the same for photons of a phantom, which are random
FORWARD_RAYS, BACKWARD_RAYS = 1024, 16384
FORWARD_SEED = 11
LOOK_RAYS = 256
DISTANCES = 40  # of the first look, closer together near the least distance
# How far a bound may lie above the best place found: this much for the best lenses of a slot,
# and this share more of what a lens falls short of them, which saves time where it matters little
TOLERANCE, LOOSER = 0.003, 0.15
LEAST_WITHIN = 0.003  # of the rays from the detector, for a phantom's light


@dataclass(frozen=True)
class _Way:
    """The light on its way through the lenses of the first or the last slot: rays from the
    guide forwards, or from the detector backwards."""

    path: PathData
    rays: Rays
    share: float  # what all the rays stand for, of the guide's light
    lens: np.ndarray  # as the rays meet them
    least_mm: np.ndarray  # from the rays' plane to each lens
    reach_mm: float
    to_spacer_mm: np.ndarray
    # For the light of a phantom, met from the detector: ``share`` is then a size x NA in mm^2
    packed: PhantomSource | None = None

    def _light(self, share: np.ndarray) -> np.ndarray:
        """These shares of all the rays, as shares of the source's light."""
        if self.packed is None:
            return self.share * share
        return most_light_in(self.packed, self.share * share)

    def look(self, prepared: Prepared) -> tuple[np.ndarray, np.ndarray]:
        """At ``DISTANCES`` distances of each lens, with the cubes at their nearest: (the
        distances in mm, the share of the guide's light left behind it)."""
        steps = np.linspace(0.0, 1.0, DISTANCES) ** 2 * self.reach_mm
        distance = self.least_mm[:, None] + steps[None, :]
        light = light_past(
            prepared.lenses, self.path, self.rays, 0, np.repeat(self.lens, DISTANCES),
            distance.ravel(), np.repeat(self.to_spacer_mm, DISTANCES), ASSUMED,
        )  # fmt: skip
        return distance, self._light(light.reshape(distance.shape))

    def bounds(self, prepared: Prepared, tolerance: np.ndarray, look: np.ndarray) -> np.ndarray:
        """The most of the source's light left behind each lens, wherever it and the cubes stand,
        to within about the ``tolerance`` above ``look``."""
        if self.packed is None:
            within, everything = tolerance / self.share, 1.0 / self.share
        else:
            # Where the light is thin, a little more of it takes much more size x NA
            sizes = etendue_of_light(self.packed, np.array([look, look + tolerance]))
            within = np.maximum(sizes[1] - sizes[0], LEAST_WITHIN * self.share) / self.share
            everything = float(etendue_of_light(self.packed, 1.0)) / self.share
        return self._light(
            most_light_past(
                prepared.lenses, self.path, self.rays, 0, self.lens, self.least_mm,
                self.reach_mm, self.to_spacer_mm, FURTHEST_MM, within, everything, ASSUMED,
            )
        )  # fmt: skip


def _forwards(prepared: Prepared, rows: np.ndarray, ray_count: int) -> _Way:
    scene = prepared.scene
    clearance_mm = scene.clearance_mm
    return _Way(
        prepared.path,
        source_rays(scene.source, len(scene.wavelengths_nm), ray_count, FORWARD_SEED),
        1.0,
        rows,
        least_from_source_mm(prepared, rows),
        first_reach_mm(scene),
        prepared.back_mm[rows] + clearance_mm,
    )


def _backwards(prepared: Prepared, rows: np.ndarray, ray_count: int) -> _Way:
    scene = prepared.scene
    clearance_mm = scene.clearance_mm
    start, etendue = detector_samples(prepared.path.detector, ray_count)
    count = start.shape[1]
    packed = None
    if isinstance(scene.source, PhantomSource):
        packed = scene.source
    else:
        etendue /= source_etendue_mm2(scene.source)
    return _Way(
        prepared.back_path,
        Rays(start, np.full(count, 1.0 / count), colours_in_turn(count, len(scene.wavelengths_nm))),
        etendue,
        prepared.opposite[rows],
        prepared.back_mm[rows] + prepared.detector_depth_mm + clearance_mm,
        FURTHEST_TO_DETECTOR_MM,
        prepared.front_mm[rows] + (clearance_mm if scene.spacers[-1] else 0.0),
        packed,
    )


def first_look(prepared: Prepared, rows: np.ndarray, is_last: bool) -> np.ndarray:
    """About the most each of these rows can deliver in the first or the last slot: a few rays,
    at some distances. ``slot_bounds`` needs to know the best."""
    way = (_backwards if is_last else _forwards)(prepared, rows, LOOK_RAYS)
    return way.look(prepared)[1].max(axis=1)


def slot_bounds(
    prepared: Prepared, rows: np.ndarray, is_last: bool, look: np.ndarray, best: float
) -> np.ndarray:
    """For each of these rows in the first or the last slot: the most of the guide's light that
    any design with it there can deliver, without ``RAY_ERROR`` (from the detector's side it may
    exceed 1). ``look`` is ``first_look`` of the rows, and ``best`` the best of the slot."""
    way = (_backwards if is_last else _forwards)(
        prepared, rows, BACKWARD_RAYS if is_last else FORWARD_RAYS
    )
    tolerance = TOLERANCE + LOOSER * np.maximum(min(best, 1.0) - look, 0.0)
    return way.bounds(prepared, tolerance, look)


def first_slot_light(prepared: Prepared, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each of these rows in the first slot, at ``DISTANCES`` distances from the guide:
    (the distances in mm, the share of the light left behind it and the first spacer)."""
    return _forwards(prepared, rows, LOOK_RAYS).look(prepared)


def pair_bounds(prepared: Prepared, first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """(first slot's rows, last slot's rows): no design with that first and that last lens
    scores more, in the ranking (the suppliers' margins taken off), than this. ``first`` and
    ``last`` are the ``slot_bounds`` of ``prepared.slot_rows[0]`` and ``[-1]``. A lens between
    them is taken to pass everything."""
    front, back = prepared.slot_rows[0], prepared.slot_rows[-1]
    most_front, most_back = (
        prepared.most_passed[front][:, None],
        prepared.most_passed[back][None, :],
    )
    error = PHOTON_ERROR if prepared.scene.from_objective else RAY_ERROR
    by_first = np.minimum(first + error, 1.0)[:, None] * most_back
    by_last = np.minimum(last + error, 1.0)[None, :] * most_front
    bound = np.minimum(np.minimum(by_first, by_last), most_front * most_back)
    return bound - prepared.penalty[front][:, None] - prepared.penalty[back][None, :]
