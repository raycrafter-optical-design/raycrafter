"""Three lenses in the light collection search (#593): sifted with look-up tables, never complete.

Three slots hold some 10^9 triples of lenses, each with six gaps: far too many to trace, and the
bounds of ``collection_bounds`` say too little of a middle lens to drop any. So:

1. **The outer lenses are chosen by their bounds:** the ``FIRST_LENSES`` best for the first slot
   and the ``LAST_LENSES`` best for the last (``search_collection(outer_lenses=...)`` takes more).
2. **Each last lens becomes a table** (``_last_lens_tables``): where it sends any ray that
   reaches the plane in front of it. A round system needs three numbers for a ray there, not
   four: its distance from the axis and its slope along and across that radius.
3. **Every triple is looked up** (``_sift``): each first lens, at a few distances from the guide
   and from the cubes, sends its rays through every middle lens (at two distances on each side);
   what arrives is looked up in every last lens's table, for twenty distances of the detector.
   This uses the light on the detector without losses, times what the three lenses pass head-on.
4. **The best looked up have their gaps searched** with the true score (each ray's own losses),
   in the order of the sift, until the ten best have not changed for ``QUIET_TRIPLES``.

In Job 26's tests the tables were good to 0.005 (0.023 at worst), and refining the best 200 found
all of the true ten of a small catalogue. **A better triple may exist**, and the result says
so. It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numba
import numpy as np

from raycrafter.core import collection_bounds
from raycrafter.core.collection_problem import (
    SOFT_EDGE_MM,
    Prepared,
    first_reach_mm,
    least_gaps,
    most_gaps,
    true_scores,
    within_length,
)
from raycrafter.core.collection_search import (
    BOUNDS_SHARE,
    Candidate,
    Progress,
    SearchOutcome,
    Workers,
    slot_bounds,
    trial_order,
)
from raycrafter.core.collection_trace import (
    NO_LOSSES,
    _on_detector,
    _through_lens,
    _through_spacer,
    gap_moves,
    refine,
)
from raycrafter.core.face_reflection import ASSUMED

FIRST_LENSES, LAST_LENSES = 12, 16
RADIUS_STEPS, ALONG_STEPS, ACROSS_STEPS = 64, 96, 32  # of a last lens's table
LARGEST_ALONG, LARGEST_ACROSS = 0.55, 0.45  # slopes the table reaches
FIRST_DISTANCES = 8  # of each first lens from the guide
WORTH_SHARE = 0.7  # of its best: the distances at which a first lens is tried
APART_MM = (0.0, 10.0)  # beyond the least, for each gap at the cubes
DETECTOR_DISTANCES, DETECTOR_REACH_MM = 20, 30.0
NEEDED_SHARE = 0.5  # a bundle that has lost more than this on the way is not looked up
USABLE_GLASS = 0.9  # a middle lens must pass this head-on
SIFTED_AT_ONCE = 15  # middle lenses, for each thread: a second or less, so that a stop is quick
BATCH = 40
QUIET_TRIPLES = 800
MOST_TRIALS = 700
SIFT_SHARE = 0.6  # of the progress bar


@numba.njit(cache=True, error_model="numpy", nogil=True)
def _last_lens_tables(lenses, rows, to_lens_mm, largest_radius_mm, out):
    """``out[lens, wavelength, radius, along, across]`` = x, y and the two slopes behind each last
    lens of a ray that starts ``to_lens_mm`` in front of it, on the x axis; NaN if the lens stops
    it."""
    for place in range(len(rows) * out.shape[1]):
        number, colour = place // out.shape[1], place % out.shape[1]
        for i in range(RADIUS_STEPS):
            radius = (i + 0.5) * largest_radius_mm / RADIUS_STEPS
            for j in range(ALONG_STEPS):
                along = -LARGEST_ALONG + (j + 0.5) * 2.0 * LARGEST_ALONG / ALONG_STEPS
                for m in range(ACROSS_STEPS):
                    across = (m + 0.5) * LARGEST_ACROSS / ACROSS_STEPS
                    N = 1.0 / math.sqrt(1.0 + along * along + across * across)  # noqa: N806
                    going, x, y, L, M, N, _weight = _through_lens(  # noqa: N806
                        lenses, rows[number], colour, NO_LOSSES, to_lens_mm[number],
                        radius, 0.0, along * N, across * N, N, 1.0,
                    )  # fmt: skip
                    if going:
                        out[number, colour, i, j, m, 0] = x
                        out[number, colour, i, j, m, 1] = y
                        out[number, colour, i, j, m, 2] = L / N
                        out[number, colour, i, j, m, 3] = M / N
                    else:
                        out[number, colour, i, j, m, 0] = np.nan


@numba.njit(cache=True, error_model="numpy", nogil=True)
def _sift(
    lenses, path, rays, soft_mm, first, first_number, to_first_mm, first_to_spacer_mm,
    middle, spacer_to_middle_mm, middle_to_spacer_mm, tables, largest_radius_mm,
    to_detector_mm, needed, best, where,
):  # fmt: skip
    """``best[first lens, middle lens, last lens]``: the most light on the detector, without
    losses, over the states of the first lens, the distances either side of the middle lens and
    the detector's distances; ``where`` says which of each gave it."""
    count = rays.start.shape[1]
    kept = np.zeros((5, count))
    kept_colour = np.zeros(count, dtype=np.int64)
    cell = np.zeros((count, 4), dtype=np.int64)
    turn = np.zeros((count, 4))
    landed = np.zeros(to_detector_mm.shape[1])
    spacer_mm = path.spacer_length_mm
    for state in range(len(first)):
        through = 0
        for ray in range(count):
            going, x, y, L, M, N, _weight = _through_lens(  # noqa: N806
                lenses, first[state], rays.colour[ray], NO_LOSSES, to_first_mm[state],
                rays.start[0, ray], rays.start[1, ray],
                rays.start[2, ray], rays.start[3, ray], rays.start[4, ray], 1.0,
            )  # fmt: skip
            if going and _through_spacer(path, 0, first_to_spacer_mm[state], x, y, L, M, N):
                along = (first_to_spacer_mm[state] + spacer_mm[0]) / N
                kept[0, through] = x + L * along
                kept[1, through] = y + M * along
                kept[2, through] = L
                kept[3, through] = M
                kept[4, through] = N
                kept_colour[through] = rays.colour[ray]
                through += 1
        if through < needed * count:
            continue
        for second in range(len(middle)):
            for before in range(spacer_to_middle_mm.shape[1]):
                for behind in range(middle_to_spacer_mm.shape[1]):
                    arrived = 0
                    for ray in range(through):
                        going, x, y, L, M, N, _weight = _through_lens(  # noqa: N806
                            lenses, middle[second], kept_colour[ray], NO_LOSSES,
                            spacer_to_middle_mm[second, before],
                            kept[0, ray], kept[1, ray], kept[2, ray], kept[3, ray], kept[4, ray], 1.0,
                        )  # fmt: skip
                        gap = middle_to_spacer_mm[second, behind]
                        if not going or not _through_spacer(path, 1, gap, x, y, L, M, N):
                            continue
                        along = (gap + spacer_mm[1]) / N
                        x += L * along
                        y += M * along
                        radius = math.sqrt(x * x + y * y) + 1e-12
                        slope_x, slope_y = L / N, M / N
                        across = slope_y * x - slope_x * y
                        i = int(radius / largest_radius_mm * RADIUS_STEPS)
                        j = int(
                            ((slope_x * x + slope_y * y) / radius + LARGEST_ALONG)
                            / (2.0 * LARGEST_ALONG)
                            * ALONG_STEPS
                        )
                        m = int(abs(across) / radius / LARGEST_ACROSS * ACROSS_STEPS)
                        if i < RADIUS_STEPS and 0 <= j < ALONG_STEPS and m < ACROSS_STEPS:
                            cell[arrived, 0], cell[arrived, 1], cell[arrived, 2] = i, j, m
                            cell[arrived, 3] = kept_colour[ray]
                            side = 1.0 if across >= 0.0 else -1.0
                            # the table's axes turned to where this ray is
                            turn[arrived, 0], turn[arrived, 1] = x / radius, y / radius
                            turn[arrived, 2], turn[arrived, 3] = (
                                -side * y / radius,
                                side * x / radius,
                            )
                            arrived += 1
                    if arrived < needed * count:
                        continue
                    for last in range(tables.shape[0]):
                        landed[:] = 0.0
                        for ray in range(arrived):
                            entry = tables[
                                last, cell[ray, 3], cell[ray, 0], cell[ray, 1], cell[ray, 2]
                            ]
                            if entry[0] != entry[0]:
                                continue
                            x = entry[0] * turn[ray, 0] + entry[1] * turn[ray, 2]
                            y = entry[0] * turn[ray, 1] + entry[1] * turn[ray, 3]
                            slope_x = entry[2] * turn[ray, 0] + entry[3] * turn[ray, 2]
                            slope_y = entry[2] * turn[ray, 1] + entry[3] * turn[ray, 3]
                            for z in range(len(landed)):
                                reach = to_detector_mm[last, z]
                                landed[z] += _on_detector(
                                    path.detector,
                                    -1,  # the lenses' losses are left out here too
                                    soft_mm,
                                    x + slope_x * reach,
                                    y + slope_y * reach,
                                    slope_x,
                                    slope_y,
                                )
                        z = np.argmax(landed)
                        share = landed[z] / count
                        if share > best[first_number[state], second, last]:
                            best[first_number[state], second, last] = share
                            where[first_number[state], second, last, 0] = state
                            where[first_number[state], second, last, 1] = before
                            where[first_number[state], second, last, 2] = behind
                            where[first_number[state], second, last, 3] = z


class _Plan:
    """What the sift of one prepared scene tries: the outer lenses, the first lens's states, the
    distances of everything else, and the last lenses' tables."""

    def __init__(
        self, prepared: Prepared, first: np.ndarray, last: np.ndarray, light: tuple
    ) -> None:
        self.prepared = prepared
        scene = prepared.scene
        has_cubes = [bool(cubes) for cubes in scene.spacers]
        self.first, self.last = first, last
        middle = prepared.slot_rows[1]
        self.middle = middle[prepared.head_on[middle] > USABLE_GLASS]
        apart = np.array(APART_MM)
        distance, passed = light
        self.state_lens, self.state_number, self.to_first_mm, self.first_to_spacer_mm = (
            [],
            [],
            [],
            [],
        )
        for number, row in enumerate(first):
            worth = np.flatnonzero(passed[number] >= WORTH_SHARE * passed[number].max())
            if first_reach_mm(scene) == 0.0:
                worth = worth[:1]  # they are all the same distance
            picked = worth[
                np.linspace(0, len(worth) - 1, min(FIRST_DISTANCES, len(worth))).astype(int)
            ]
            for step in picked:
                for further_mm in APART_MM:
                    self.state_lens.append(row)
                    self.state_number.append(number)
                    self.to_first_mm.append(distance[number, step])
                    self.first_to_spacer_mm.append(
                        prepared.back_mm[row] + scene.air_behind_mm(0) + further_mm
                    )
        # A gap with no cube in it is one gap: its second half is the next lens's own front
        front_mm, back_mm = prepared.front_mm[self.middle], prepared.back_mm[self.middle]
        self.spacer_to_middle_mm = (
            (front_mm + scene.air_in_front_mm(0))[:, None] + apart
            if has_cubes[0]
            else front_mm[:, None]
        )
        self.middle_to_spacer_mm = (back_mm + scene.air_behind_mm(1))[:, None] + apart
        self.spacer_to_last_mm = prepared.front_mm[last] + scene.air_in_front_mm(1)
        least_mm = prepared.back_mm[last] + prepared.detector_depth_mm + scene.air_to_detector_mm
        steps = np.linspace(0.0, 1.0, DETECTOR_DISTANCES) ** 1.5 * DETECTOR_REACH_MM
        self.to_detector_mm = least_mm[:, None] + steps[None, :]
        widest = prepared.lenses.semi_diameter_mm[last]
        self.largest_radius_mm = 1.05 * float(widest[widest < 1e8].max())
        size = len(last), len(scene.wavelengths_nm), RADIUS_STEPS, ALONG_STEPS, ACROSS_STEPS, 4
        self.tables = np.zeros(size, dtype=np.float32)

    def gaps_of(self, state: int, middle: int, last: int, where: np.ndarray) -> list[float]:
        """The six gaps of a looked-up triple."""
        return [
            self.to_first_mm[state],
            self.first_to_spacer_mm[state],
            self.spacer_to_middle_mm[middle, where[1]],
            self.middle_to_spacer_mm[middle, where[2]],
            self.spacer_to_last_mm[last],
            self.to_detector_mm[last, where[3]],
        ]


def _tables_task(prepared: Prepared, plan: _Plan, lenses: np.ndarray) -> None:
    """Fill in the tables of the last lenses ``lenses`` (places in ``plan.last``)."""
    tables = plan.tables[lenses]
    _last_lens_tables(
        prepared.lenses, plan.last[lenses], plan.spacer_to_last_mm[lenses], plan.largest_radius_mm,
        tables,
    )  # fmt: skip
    plan.tables[lenses] = tables


def _sift_task(
    prepared: Prepared, plan: _Plan, number: int, between: slice = slice(None)
) -> tuple[np.ndarray, np.ndarray]:
    """Sift the first lens ``number`` (its place in ``plan.first``) against the middle lenses
    ``between`` (places in ``plan.middle``) and every last one: ``_sift``'s (best, where) for it."""
    mine = np.flatnonzero(np.array(plan.state_number) == number)
    middle = plan.middle[between]
    best = np.zeros((1, len(middle), len(plan.last)), dtype=np.float32)
    where = np.zeros((*best.shape, 4), dtype=np.int32)
    _sift(
        prepared.lenses, prepared.path, prepared.rays, SOFT_EDGE_MM,
        np.array(plan.state_lens, dtype=np.int64)[mine], np.zeros(len(mine), dtype=np.int64),
        np.array(plan.to_first_mm)[mine], np.array(plan.first_to_spacer_mm)[mine],
        middle, plan.spacer_to_middle_mm[between], plan.middle_to_spacer_mm[between], plan.tables,
        plan.largest_radius_mm, plan.to_detector_mm, NEEDED_SHARE, best, where,
    )  # fmt: skip
    where[..., 0] = mine[where[..., 0]] if len(mine) else 0
    return best[0], where[0]


def _refine_task(
    prepared: Prepared, chosen: np.ndarray, gaps: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    """Search the gaps of triples from where the sift found them, and their true scores."""
    least = least_gaps(prepared, chosen)
    most = most_gaps(prepared, least)
    longest = prepared.longest_gap_sum_mm(chosen)
    gaps = within_length(np.clip(gaps, least, most)[:, None, :], least, longest)[:, 0, :]
    _score, gaps, trials = refine(
        prepared.lenses, prepared.path, prepared.rays, chosen, gaps, least, most, gap_moves(3),
        longest_sum_mm=longest, variant=ASSUMED, soft_mm=SOFT_EDGE_MM, step_mm=2.5, stop_mm=0.1,
        most_trials=MOST_TRIALS,
    )  # fmt: skip
    return true_scores(prepared, chosen, gaps), gaps, int(trials.sum())


def search_triples(
    outcome: SearchOutcome,
    choice: int,
    workers: Workers,
    report: Progress,
    must_stop: Callable[[], bool],
    outer_lenses: tuple[int, int] = (FIRST_LENSES, LAST_LENSES),
) -> None:
    """Search one choice of cubes for three lenses, adding to ``outcome`` (module docstring)."""
    prepared = workers.prepared
    front, middle_rows, back = prepared.slot_rows
    outcome.combinations += len(front) * len(middle_rows) * len(back)
    outcome.highest_bound_left = float("nan")
    bounds = slot_bounds(workers, report, must_stop)
    if bounds is None:
        outcome.stopped = True
        return
    # The outer lenses: the best by their own bounds, a designer's liking among equals
    pair = collection_bounds.pair_bounds(prepared, *bounds)
    order = trial_order(prepared, pair)
    first = front[_first_few(order // len(back), outer_lenses[0])]
    last = back[_first_few(order % len(back), outer_lenses[1])]
    light = collection_bounds.first_slot_light(prepared, first)
    plan = _Plan(prepared, first, last, light)
    report(BOUNDS_SHARE, "Looking up every middle lens")
    tables = workers.split(np.arange(len(last)), 6)
    for start in range(0, len(tables), workers.count):
        if must_stop():
            outcome.stopped = True
            return
        workers.run(
            _tables_task, [(plan, piece) for piece in tables[start : start + workers.count]]
        )
    best = np.zeros((len(first), len(plan.middle), len(last)), dtype=np.float32)
    where = np.zeros((*best.shape, 4), dtype=np.int32)
    pieces = [
        (plan, number, slice(start, start + SIFTED_AT_ONCE))
        for number in range(len(first))
        for start in range(0, len(plan.middle), SIFTED_AT_ONCE)
    ]
    for start in range(0, len(pieces), workers.count):
        if must_stop():
            outcome.stopped = True
            break
        now = pieces[start : start + workers.count]
        for (_plan, number, between), found in zip(now, workers.run(_sift_task, now)):
            best[number, between], where[number, between] = found
            outcome.looked_up += len(plan.middle[between]) * len(last)
        report(
            BOUNDS_SHARE
            + (SIFT_SHARE - BOUNDS_SHARE) * min((start + workers.count) / len(pieces), 1.0),
            "Looking up every middle lens",
        )
    head_on = prepared.head_on
    sifted = (
        best
        * head_on[first][:, None, None]
        * head_on[plan.middle][None, :, None]
        * head_on[last][None, None, :]
    )
    sifted = sifted - (
        prepared.penalty[first][:, None, None]
        + prepared.penalty[plan.middle][None, :, None]
        + prepared.penalty[last][None, None, :]
    )
    ranked = np.argsort(-sifted.ravel(), kind="stable")
    ranked = ranked[sifted.ravel()[ranked] > 0.0]
    last_change = 0
    step = BATCH * workers.count
    for start in range(0, len(ranked), step):
        if start - last_change > QUIET_TRIPLES:
            break
        if must_stop():
            outcome.stopped = True
            break
        places = np.array(np.unravel_index(ranked[start : start + step], sifted.shape)).T
        chosen = np.array([[first[a], plan.middle[b], last[c]] for a, b, c in places])
        gaps = np.array(
            [plan.gaps_of(where[a, b, c, 0], b, c, where[a, b, c]) for a, b, c in places]
        )
        gaps = _as_scene_gaps(prepared, gaps)
        batches = list(zip(workers.split(chosen, 4), workers.split(gaps, 4)))
        done_with = []
        for batch in range(0, len(batches), workers.count):
            if batch and must_stop():
                outcome.stopped = True
                break
            done_with += workers.run(_refine_task, batches[batch : batch + workers.count])
        before = outcome.tenth_ranking
        tried = []
        for (lenses, _gaps), (score, tuned, trials) in zip(batches, done_with):
            outcome.trials += trials
            for rows, value, gap in zip(lenses, score, tuned):
                ranking = float(value - prepared.penalty[rows].sum())
                tried.append(
                    Candidate(
                        choice, tuple(rows.tolist()), tuple(gap.tolist()), float(value), ranking
                    )
                )
        outcome.tried += len(tried)
        outcome.add(tried)
        if outcome.stopped:
            break
        if outcome.tenth_ranking > before + 0.0005:
            last_change = start
        best = outcome.leaders[0].score if outcome.leaders else 0.0
        done = SIFT_SHARE + (1.0 - SIFT_SHARE) * min(1.0, (start - last_change) / QUIET_TRIPLES)
        report(
            min(done, 0.99),
            f"{outcome.tried} triples tried, best {100 * best:.1f} % in a mount",
        )


def _first_few(numbers: np.ndarray, count: int) -> np.ndarray:
    """The first ``count`` different numbers, in the order they come."""
    _values, places = np.unique(numbers, return_index=True)
    return numbers[np.sort(places)[:count]]


def _as_scene_gaps(prepared: Prepared, gaps: np.ndarray) -> np.ndarray:
    """Gaps as the trace has them: where two lenses have no cube between them, the two halves
    of their gap are one, and the second is 0."""
    gaps = gaps.copy()
    for spacer, cubes in enumerate(prepared.scene.spacers):
        if not cubes:
            gaps[:, 2 * spacer + 1] += gaps[:, 2 * spacer + 2]
            gaps[:, 2 * spacer + 2] = 0.0
    return gaps
