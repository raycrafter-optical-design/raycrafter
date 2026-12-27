"""Gaps that do a task to first order, as starting points for ``gap_search`` (#593).

For rays close to the axis, where they go is a polynomial in the gaps: with the lenses fixed, each
gap comes in once for every time the light goes through it. So a few traces of two rays each, with
every gap at one of a few lengths, give the whole of the first-order optics of a bench, whatever is
on it (thick lenses, black boxes, media, a tilted plate, a return pass). ``first_order_gaps`` then
solves for gaps that focus or collimate the light, and that also have the magnification asked
for: exactly to first order, and in no time, from thousands of starting points at once. It has no
Qt code.
"""

from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core.design_check import field_nearest_axis
from raycrafter.core.field_launch import launch_beam, launch_from_point
from raycrafter.core.gap_optimisation import FOCUS, set_air_thicknesses
from raycrafter.core.gap_trials import GapTrials, set_gaps
from raycrafter.core.grid_trace import apertures_seen_through
from raycrafter.core.ray_launch import trace_rays
from raycrafter.core.state import BeamField, ObjectPoint, OpticalState

MOST_TRACES = 300  # more gaps than this allows are left to the other starting points
RAY_HEIGHT_MM = 1e-3  # of the ray of a beam, and
RAY_NA = 1e-4  # of that of an object point: both close to the axis
GUESSES = 2000
STEPS = 40  # of Newton's method; it takes about 5 from a near start
LONGEST_STEP_MM = 50.0
SOLVED = 1e-4  # of the width of the light, and of the magnification
COLLIMATED_OVER_MM = 100.0  # over which collimated light is to keep its width


@dataclass(frozen=True)
class _FirstOrder:
    """A ray close to the axis as polynomials in the gaps: where it is on the image plane and
    where it leaves the last lens (both over where, or at what angle, it started), and its slope.

    ``nodes_mm`` has the lengths each gap was traced with, and ``values`` what was found there: by the
    lengths of the first gap, of the second, ..., and then the three.
    """

    nodes_mm: tuple[np.ndarray, ...]
    values: np.ndarray

    def at(self, gaps_mm: np.ndarray) -> np.ndarray:
        """The three, for each row of gaps."""
        found = np.broadcast_to(self.values, (len(gaps_mm), *self.values.shape))
        for nodes, lengths in zip(self.nodes_mm, gaps_mm.T, strict=True):
            shares = np.ones((len(gaps_mm), nodes.size))
            for number, node in enumerate(nodes):
                for other in np.delete(nodes, number):
                    shares[:, number] *= (lengths - other) / (node - other)
            found = np.einsum("ri,ri...->r...", shares, found)
        return found


def _traced(trials: GapTrials, shortest: np.ndarray, longest: np.ndarray) -> _FirstOrder | None:
    """Trace the rays that give the polynomials; None if there are too many gaps, or the light does
    not get through."""
    count = shortest.size
    degree = 1 + bool(trials.state.return_passes)
    if trials.request.goal == FOCUS and not trials.request.moves_image_gap(trials.state):
        degree += 1  # every gap then changes the last one too
    if (degree + 1) ** count > MOST_TRACES:
        return None
    # Together the gaps then take up no more than the room there is.
    lengths = np.arange(degree + 1) / degree / count
    nodes = tuple(low + lengths * (high - low) for low, high in zip(shortest, longest))
    values = []
    for gaps_mm in itertools.product(*nodes):
        found = _trace(trials, np.array(gaps_mm))
        if found is None or not np.isfinite(found).all():
            return None
        values.append(found)
    return _FirstOrder(nodes, np.array(values).reshape(*(node.size for node in nodes), 3))


def _trace(trials: GapTrials, gaps_mm: np.ndarray) -> np.ndarray | None:
    """The three values of ``_FirstOrder`` at some gaps."""
    trial: OpticalState = copy.deepcopy(trials.state)
    try:
        set_gaps(trial, trials.request, gaps_mm)
    except ValueError:
        return None
    set_air_thicknesses(trials.optic, trial)
    light = trial.fields[field_nearest_axis(trial)]
    pupil = np.zeros(2), np.array([0.0, 1.0])  # the central ray, and one beside it
    if isinstance(light, ObjectPoint):
        point = replace(light, height_x_mm=0.0, height_y_mm=0.0, numerical_aperture=RAY_NA)
        rays, start = launch_from_point(trial, point, trials.optic, *pupil), RAY_NA
    else:
        beam = BeamField(
            diameter_mm=2.0 * RAY_HEIGHT_MM,
            vergence_dioptres=light.vergence_dioptres,
            wavelength_nm=light.wavelength_nm,
        )
        rays, start = launch_beam(trial, beam, trials.optic, *pupil), RAY_HEIGHT_MM
    with apertures_seen_through(trials.optic):
        trace_rays(trials.optic, rays)
    y, slope = np.asarray(rays.y, dtype=float), np.asarray(rays.M / rays.N, dtype=float)
    at_image, turned = (y[1] - y[0]) / start, (slope[1] - slope[0]) / start
    back_mm = trial.last_back_z_ignoring_mirrors() - trial.image_z
    return np.array([at_image, at_image + back_mm * turned, turned])


def first_order_gaps(
    trials: GapTrials,
    shortest: np.ndarray,
    longest: np.ndarray,
    count: int,
    generator: np.random.Generator,
) -> list[np.ndarray]:
    """Gaps within their ranges that do the task to first order and have the magnification asked for,
    or only do the task if there are none: at most ``count``, as unlike each other as they come.

    Parameters
    ----------
    trials : GapTrials
        The bench and what is asked of it. The two are read, and its system is used.
    shortest, longest : numpy.ndarray
        The range of each gap (mm).
    count : int
        How many to give at most.
    generator : numpy.random.Generator
        For the guesses that Newton's method starts from.
    """
    optics = _traced(trials, shortest, longest)
    if optics is None:
        return []
    from_mm = np.minimum(np.maximum(shortest, 1.0), longest)
    places = generator.random((GUESSES, shortest.size))
    guesses = np.where(
        np.arange(GUESSES)[:, None] % 2,
        from_mm * (longest / from_mm) ** places,
        shortest + places * (longest - shortest),
    )
    wanted = trials.request.magnification
    ranges = shortest, longest
    chosen: list[np.ndarray] = []
    if wanted is not None:
        chosen = _unlike(_solve(optics, trials, guesses, ranges, wanted), count)
    return chosen or _unlike(_solve(optics, trials, guesses, ranges, None), count)


def _unlike(solved: np.ndarray, count: int) -> list[np.ndarray]:
    """At most ``count`` of the rows: each time the one furthest from those taken before, short gaps
    counting as further apart than long ones."""
    if not len(solved):
        return []
    spread = np.log(solved + 10.0)
    apart = np.full(len(solved), np.inf)
    chosen = [0]
    while len(chosen) < min(count, len(solved)):
        apart = np.minimum(apart, np.abs(spread - spread[chosen[-1]]).max(axis=1))
        if apart.max() < 0.01:  # the rest are the same again
            break
        chosen.append(int(apart.argmax()))
    return [solved[number] for number in chosen]


def _solve(
    optics: _FirstOrder,
    trials: GapTrials,
    guesses: np.ndarray,
    ranges: tuple[np.ndarray, np.ndarray],
    magnification: float | None,
) -> np.ndarray:
    """The guesses that Newton's method brings to gaps, within their ranges, that do the task and, if
    one is given, have the magnification. Of the many changes that would do, each step takes
    the smallest."""
    gaps_mm = guesses
    difference_mm = 1e-4
    with np.errstate(all="ignore"):  # a guess that leads nowhere is dropped at the end
        for _step in range(STEPS):
            misses = _misses(optics, trials, gaps_mm, magnification)
            slopes = np.empty((*misses.shape, gaps_mm.shape[1]))
            for number in range(gaps_mm.shape[1]):
                moved = gaps_mm.copy()
                moved[:, number] += difference_mm
                there = _misses(optics, trials, moved, magnification)
                slopes[:, :, number] = (there - misses) / difference_mm
            usable = np.isfinite(slopes).all(axis=(1, 2)) & np.isfinite(misses).all(axis=1)
            steps = np.zeros_like(gaps_mm)
            inverse = np.linalg.pinv(slopes[usable])
            steps[usable] = -np.einsum("rgm,rm->rg", inverse, misses[usable])
            too_long = np.maximum(1.0, np.abs(steps).max(axis=1) / LONGEST_STEP_MM)
            gaps_mm = np.clip(gaps_mm + steps / too_long[:, None], *ranges)
        misses = _misses(optics, trials, gaps_mm, magnification)
        return gaps_mm[(np.abs(misses) < SOLVED).all(axis=1)]


def _misses(
    optics: _FirstOrder, trials: GapTrials, gaps_mm: np.ndarray, magnification: float | None
) -> np.ndarray:
    """What is to be 0, for each row of gaps: how far the light is from a focus on the image plane, or
    from being collimated, and the logarithm of the magnification over that wanted."""
    at_image, at_last_lens, slope = optics.at(gaps_mm).T
    if trials.request.goal == FOCUS:
        task, magnified = at_image / at_last_lens, 1.0 / slope
    else:
        task, magnified = slope * COLLIMATED_OVER_MM / at_last_lens, at_last_lens
    if magnification is None:
        return task[:, None]
    return np.column_stack([task, np.log(np.abs(magnified) / magnification)])
