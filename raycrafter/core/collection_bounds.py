"""Upper bounds for the light collection search (#593): what a lens in the first or the last
slot can deliver at best, whatever stands in the other slots.

- **The first lens** (``first_slot_bounds``): no design delivers more than the light that is
  left behind its first lens and the cubes after it. That light is traced for a row of distances
  from the guide, with the cubes as near as the clearance allows, and the best is taken.
- **The last lens** (``last_slot_bounds``): size x NA is kept, so the detector receives no more
  than it could send back out, through its housing, the last lens and the cubes in front of it,
  as a share of the guide's size x NA. The same trace, backwards.

Both count each ray's own losses in that lens (``collection_trace``), so they bound the score
that designs are ranked by. A pair's bound takes the other lens at the most it can pass
(``Prepared.most_passed``): ``pair_bounds``.

**What is not proven.** The distances are sampled (40 steps, then twice refined about the best)
and the cubes are taken at their nearest, so each bound gets a margin (``FIRST_MARGIN``,
``LAST_MARGIN``), which also covers the noise of a few hundred rays. An earlier version without
the refinement was broken twice in 128,000 pairs (two cubes, by 0.002), this one never: a test
repeats that check (``test_collection_bounds``). It has no Qt code.
"""

from __future__ import annotations

import numpy as np

from raycrafter.core.collection_problem import (
    FURTHEST_MM,
    FURTHEST_TO_DETECTOR_MM,
    SOFT_EDGE_MM,
    Prepared,
)
from raycrafter.core.collection_scene import detector_samples, source_etendue_mm2
from raycrafter.core.collection_trace import PathData, Rays, light_past
from raycrafter.core.face_reflection import ASSUMED

FIRST_MARGIN = 0.01
LAST_MARGIN = 0.03
DISTANCES = 40  # coarse steps, closer together near the least distance
CLOSER_STEPS = 13  # between the neighbours of the best, in each of
CLOSER_ROUNDS = 2
BACKWARD_RAYS = 8192


def first_slot_bounds(
    prepared: Prepared, rows: np.ndarray, closer_rounds: int = CLOSER_ROUNDS
) -> np.ndarray:
    """For each of these rows in the first slot: the largest share of the guide's light left
    behind it and the first spacer, without the margin."""
    least_mm = prepared.front_mm[rows] + prepared.scene.clearance_mm
    to_spacer_mm = prepared.back_mm[rows] + prepared.scene.clearance_mm
    return _best_over_distance(
        prepared,
        prepared.path,
        prepared.rays,
        rows,
        least_mm,
        FURTHEST_MM,
        to_spacer_mm,
        closer_rounds,
    )[0]


def first_slot_light(prepared: Prepared, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each of these rows in the first slot, at ``DISTANCES`` distances from the guide:
    (the distances in mm, the share of the light left behind it and the first spacer)."""
    least_mm = prepared.front_mm[rows] + prepared.scene.clearance_mm
    to_spacer_mm = prepared.back_mm[rows] + prepared.scene.clearance_mm
    return _best_over_distance(
        prepared, prepared.path, prepared.rays, rows, least_mm, FURTHEST_MM, to_spacer_mm, 0
    )[1:]


def last_slot_bounds(
    prepared: Prepared, rows: np.ndarray, closer_rounds: int = CLOSER_ROUNDS
) -> np.ndarray:
    """For each of these rows in the last slot: the largest share of the guide's light that the
    detector can take through it and the last spacer, without the margin (it may exceed 1)."""
    scene = prepared.scene
    start, weight, etendue = detector_samples(prepared.path.detector, SOFT_EDGE_MM, BACKWARD_RAYS)
    colours = np.arange(len(weight)) % len(scene.wavelengths_nm)
    least_mm = prepared.back_mm[rows] + prepared.detector_depth_mm + scene.clearance_mm
    to_spacer_mm = prepared.front_mm[rows] + (scene.clearance_mm if scene.spacers[-1] else 0.0)
    passed = _best_over_distance(
        prepared, prepared.back_path, Rays(start, weight, colours), prepared.opposite[rows],
        least_mm, FURTHEST_TO_DETECTOR_MM, to_spacer_mm, closer_rounds,
    )  # fmt: skip
    return passed[0] * etendue / source_etendue_mm2(scene.source)


def _best_over_distance(
    prepared: Prepared,
    path: PathData,
    rays: Rays,
    rows: np.ndarray,
    least_mm: np.ndarray,
    reach_mm: float,
    to_spacer_mm: np.ndarray,
    closer_rounds: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The most light left behind each lens and the first spacer of ``path``, over the lens's
    distance from the rays' plane; then the coarse distances tried and the light at each."""
    count = len(rows)
    each = np.arange(count)

    def passed(distance_mm: np.ndarray) -> np.ndarray:
        steps = distance_mm.shape[1]
        return light_past(
            prepared.lenses, path, rays, 0, np.repeat(rows, steps),
            distance_mm.ravel(), np.repeat(to_spacer_mm, steps), ASSUMED,
        ).reshape(count, steps)  # fmt: skip

    distance = least_mm[:, None] + np.linspace(0.0, 1.0, DISTANCES)[None, :] ** 2 * reach_mm
    light = passed(distance)
    coarse = distance, light
    top = light.argmax(axis=1)
    best = light.max(axis=1)
    low = distance[each, np.maximum(top - 1, 0)]
    high = distance[each, np.minimum(top + 1, DISTANCES - 1)]
    # The best distance lies between two of the coarse ones: look closer there
    for _ in range(closer_rounds):
        distance = (
            low[:, None] + np.linspace(0.0, 1.0, CLOSER_STEPS)[None, :] * (high - low)[:, None]
        )
        light = passed(distance)
        top = light.argmax(axis=1)
        best = np.maximum(best, light.max(axis=1))
        low = distance[each, np.maximum(top - 1, 0)]
        high = distance[each, np.minimum(top + 1, CLOSER_STEPS - 1)]
    return best, *coarse


def pair_bounds(prepared: Prepared, first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """(first slot's rows, last slot's rows): no design with that first and that last lens
    scores more, in the ranking (the makers' margins taken off), than this. ``first`` and
    ``last`` are ``first_slot_bounds`` and ``last_slot_bounds`` of ``prepared.slot_rows[0]``
    and ``[-1]``. A lens between them is taken to pass everything."""
    front, back = prepared.slot_rows[0], prepared.slot_rows[-1]
    most_front, most_back = (
        prepared.most_passed[front][:, None],
        prepared.most_passed[back][None, :],
    )
    by_first = np.minimum(first + FIRST_MARGIN, 1.0)[:, None] * most_back
    by_last = np.minimum(last + LAST_MARGIN, 1.0)[None, :] * most_front
    bound = np.minimum(np.minimum(by_first, by_last), most_front * most_back)
    return bound - prepared.penalty[front][:, None] - prepared.penalty[back][None, :]
