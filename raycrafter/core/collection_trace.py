"""The fast trace of the light collection search (#593): many designs, a few hundred rays each.

A design here is a chain on one straight axis: the source's rays, then lens slots with a
*spacer* between each two (the openings of the cage cubes standing there, unfolded as the bench
unfolds them; it may be empty), then the detector with the openings of its housing. A design is
given by one lens for each slot (a row of ``LensData``) and its *gaps*, all measured between
vertices and faces along the axis:

``[source to lens 1, lens 1 to spacer 1, spacer 1 to lens 2, ..., last lens to the detector]``

so two lenses have four gaps and three have six. Every ray carries a weight: what is left of its
light. A face takes what it reflects at the ray's own angle (a table over the cosine of the
angle of incidence, made with ``face_reflection.face_reflectance``, for each of its three
variants) and the glass what it absorbs along the ray's own path, as ``ray_losses`` does. The
*score* of a design is the weight that lands on the detector's active area, as a share of all
the source's light.

The kernels are compiled by numba the first time they run (some seconds; kept on disk after
that). They trace one ray at a time and drop it at its first loss. It has no Qt code.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numba
import numpy as np

NO_LOSSES = -1  # in place of a variant of ``face_reflection``: only rims and openings count
COSINE_STEPS = 64  # the reflectance tables have this many steps in the cosine, from 0 to 1
OUTLINE_ANGLES = 360  # an opening's outline has a radius at each degree about the axis
ASPHERE_ITERATIONS = 12
ASPHERE_TOLERANCE_MM = 1e-7
RIM_TOLERANCE_MM2 = 1e-9


class LensData(NamedTuple):
    """Lenses as arrays: L lenses (each way round is one), S surfaces, W wavelengths.

    Attributes
    ----------
    surface_count : (L,) int
    curvature_per_mm, conic, semi_diameter_mm : (L, S)
    aspheric_terms : (L, S, T)
        The sag's terms in h^2, h^4, ... (``lens_shape_arrays.SurfaceArrays``).
    term_count : (L, S) int
        How many of them are in use; 0 for a sphere or a plain conic.
    thickness_mm : (L, S)
        From each vertex to the next; 0 behind the last.
    index : (L, S + 1, W)
        In front of each surface, and behind the last.
    absorption_per_mm : (L, S + 1, W)
        Of what is in front of each surface.
    reflectance : (L, S, W, variants, COSINE_STEPS + 1)
        What each face reflects, by the cosine of the angle of incidence on the side the light
        comes from.
    """

    surface_count: np.ndarray
    curvature_per_mm: np.ndarray
    conic: np.ndarray
    semi_diameter_mm: np.ndarray
    aspheric_terms: np.ndarray
    term_count: np.ndarray
    thickness_mm: np.ndarray
    index: np.ndarray
    absorption_per_mm: np.ndarray
    reflectance: np.ndarray


class PathData(NamedTuple):
    """What stands between the lenses, and the detector, as arrays.

    Attributes
    ----------
    plane_depth_mm : (P,)
        Each opening's depth behind the front of its spacer; those of one spacer are together.
    plane_radius_mm : (P, OUTLINE_ANGLES)
        Its outline: the radius at each degree about the axis.
    first_plane : (spacers + 1,) int
        Spacer k has the planes ``first_plane[k]`` up to ``first_plane[k + 1]``.
    spacer_length_mm : (spacers,)
    detector : (4 + 2 H,)
        Half the width and half the height of the active area (for a round one both are its
        radius), 1.0 if it is rectangular, an unused 0, then for each of the H rims of the
        housing its distance in front of the active area and its radius.
    """

    plane_depth_mm: np.ndarray
    plane_radius_mm: np.ndarray
    first_plane: np.ndarray
    spacer_length_mm: np.ndarray
    detector: np.ndarray


class Rays(NamedTuple):
    """The source's rays, on its plane.

    Attributes
    ----------
    start : (5, R)
        x, y in mm and the direction cosines L, M, N.
    weight : (R,)
        Each ray's share of the light; they add up to 1.
    colour : (R,) int
        Which of the wavelengths the ray has.
    """

    start: np.ndarray
    weight: np.ndarray
    colour: np.ndarray


@numba.njit(cache=True, error_model="numpy")
def _through_lens(lenses, lens, colour, variant, distance_mm, x, y, L, M, N, weight):  # noqa: N803
    """One ray through one lens: from a plane ``distance_mm`` in front of its first vertex to
    the plane of its last vertex. Returns (still going, x, y, L, M, N, weight)."""
    back = 0.0  # from where the ray met the last surface to that surface's vertex plane
    for j in range(lenses.surface_count[lens]):
        along = distance_mm / N
        x += L * along
        y += M * along
        c = lenses.curvature_per_mm[lens, j]
        k = lenses.conic[lens, j]
        terms = lenses.term_count[lens, j]
        # Where the ray meets the conic, from the vertex plane
        r2 = x * x + y * y
        a = c * (1.0 + k * N * N)
        b = N - c * (x * L + y * M)
        e = c * r2
        discriminant = b * b - a * e
        if not discriminant >= 0.0:
            return False, x, y, L, M, N, weight
        t = e / (b + math.sqrt(discriminant))
        if terms:  # an asphere: Newton's method from the conic's answer
            for _ in range(ASPHERE_ITERATIONS):
                x1 = x + L * t
                y1 = y + M * t
                r2 = x1 * x1 + y1 * y1
                root2 = 1.0 - (1.0 + k) * c * c * r2
                if not root2 > 0.0:
                    return False, x, y, L, M, N, weight
                root = math.sqrt(root2)
                series = 0.0
                slope_series = 0.0
                for p in range(terms - 1, -1, -1):
                    series = series * r2 + lenses.aspheric_terms[lens, j, p]
                    slope_series = slope_series * r2 + (p + 1) * lenses.aspheric_terms[lens, j, p]
                miss = N * t - (c * r2 / (1.0 + root) + series * r2)
                slope = c / root + 2.0 * slope_series  # the sag's slope over the height
                step = miss / (N - slope * (x1 * L + y1 * M))
                t -= step
                if abs(step) < ASPHERE_TOLERANCE_MM:
                    break
        x += L * t
        y += M * t
        sag = N * t
        r2 = x * x + y * y
        semi = lenses.semi_diameter_mm[lens, j]
        if not r2 <= semi * semi + RIM_TOLERANCE_MM2:
            return False, x, y, L, M, N, weight
        if variant >= 0:
            absorption = lenses.absorption_per_mm[lens, j, colour]
            if absorption > 0.0:
                weight *= math.exp(-absorption * (back + along + t))
        if terms:
            root = math.sqrt(1.0 - (1.0 + k) * c * c * r2)
            slope_series = 0.0
            for p in range(terms - 1, -1, -1):
                slope_series = slope_series * r2 + (p + 1) * lenses.aspheric_terms[lens, j, p]
            slope = c / root + 2.0 * slope_series
        else:
            slope = c / (1.0 - c * (1.0 + k) * sag)
        scale = 1.0 / math.sqrt(1.0 + slope * slope * r2)
        normal_x = -slope * x * scale
        normal_y = -slope * y * scale
        ratio = lenses.index[lens, j, colour] / lenses.index[lens, j + 1, colour]
        cosine = L * normal_x + M * normal_y + N * scale
        under_root = 1.0 - ratio * ratio * (1.0 - cosine * cosine)
        if not under_root >= 0.0:  # totally reflected
            return False, x, y, L, M, N, weight
        if variant >= 0:
            place = min(abs(cosine), 1.0) * COSINE_STEPS
            low = min(int(place), COSINE_STEPS - 1)
            part = place - low
            table = lenses.reflectance[lens, j, colour, variant]
            weight *= 1.0 - ((1.0 - part) * table[low] + part * table[low + 1])
        bend = math.sqrt(under_root) - ratio * cosine
        L = ratio * L + bend * normal_x
        M = ratio * M + bend * normal_y
        N = ratio * N + bend * scale
        if not N > 0.0:
            return False, x, y, L, M, N, weight
        back = -sag / N
        x += L * back
        y += M * back
        distance_mm = lenses.thickness_mm[lens, j]
    return True, x, y, L, M, N, weight


@numba.njit(cache=True, error_model="numpy")
def _through_spacer(path, spacer, distance_mm, x, y, L, M, N):  # noqa: N803
    """True if a ray, on a plane ``distance_mm`` in front of a spacer, clears all its openings."""
    for plane in range(path.first_plane[spacer], path.first_plane[spacer + 1]):
        along = (distance_mm + path.plane_depth_mm[plane]) / N
        px = x + L * along
        py = y + M * along
        angle = math.atan2(py, px) * (OUTLINE_ANGLES / (2.0 * math.pi))
        if angle < 0.0:
            angle += OUTLINE_ANGLES
        low = int(angle)
        part = angle - low
        low %= OUTLINE_ANGLES
        radius = (1.0 - part) * path.plane_radius_mm[plane, low] + part * path.plane_radius_mm[
            plane, (low + 1) % OUTLINE_ANGLES
        ]
        if px * px + py * py > radius * radius:
            return False
    return True


@numba.njit(cache=True, error_model="numpy")
def _on_detector(detector, soft_mm, x, y, slope_x, slope_y):
    """What a ray counts that meets the detector's plane at x, y: 1 on the active area and 0
    beside it or where the housing stops it. With ``soft_mm`` the area's edge is a ramp that
    wide either side, which gives a search something to climb."""
    for rim in range(4, len(detector), 2):
        rim_x = x - slope_x * detector[rim]
        rim_y = y - slope_y * detector[rim]
        if rim_x * rim_x + rim_y * rim_y > detector[rim + 1] * detector[rim + 1]:
            return 0.0
    if detector[2] > 0.0:
        outside = max(abs(x) - detector[0], abs(y) - detector[1])
    else:
        outside = math.sqrt(x * x + y * y) - detector[0]
    if soft_mm > 0.0:
        return min(1.0, max(0.0, 0.5 - outside / (2.0 * soft_mm)))
    return 1.0 if outside <= 0.0 else 0.0


@numba.njit(cache=True, error_model="numpy")
def _design_score(lenses, path, rays, variant, soft_mm, chosen, gaps):
    """The score of one design: ``chosen`` has a lens for each slot, ``gaps`` its gaps."""
    slots = len(chosen)
    total = 0.0
    for ray in range(rays.start.shape[1]):
        x, y = rays.start[0, ray], rays.start[1, ray]
        L, M, N = rays.start[2, ray], rays.start[3, ray], rays.start[4, ray]  # noqa: N806
        weight = rays.weight[ray]
        colour = rays.colour[ray]
        distance = gaps[0]
        going = True
        for slot in range(slots):
            going, x, y, L, M, N, weight = _through_lens(  # noqa: N806
                lenses, chosen[slot], colour, variant, distance, x, y, L, M, N, weight
            )
            if not going or slot == slots - 1:
                break
            if not _through_spacer(path, slot, gaps[2 * slot + 1], x, y, L, M, N):
                going = False
                break
            distance = gaps[2 * slot + 1] + path.spacer_length_mm[slot] + gaps[2 * slot + 2]
        if going:
            along = gaps[2 * slots - 1] / N
            x += L * along
            y += M * along
            total += weight * _on_detector(path.detector, soft_mm, x, y, L / N, M / N)
    return total


@numba.njit(cache=True, error_model="numpy")
def _scores(lenses, path, rays, variant, soft_mm, chosen, gaps, out):
    for design in range(len(chosen)):
        out[design] = _design_score(
            lenses, path, rays, variant, soft_mm, chosen[design], gaps[design]
        )


@numba.njit(cache=True, error_model="numpy")
def _refine(
    lenses, path, rays, variant, soft_mm, chosen, gaps, least, most, longest_sum_mm,
    moves, step_mm, stop_mm, most_trials, out, trials,
):  # fmt: skip
    """A compass search on each design's gaps, changed in place: every move is tried both ways,
    the first that gains is taken, and the step is halved when none does."""
    count = gaps.shape[1]
    trial = np.zeros(count)
    for design in range(len(chosen)):
        best = _design_score(lenses, path, rays, variant, soft_mm, chosen[design], gaps[design])
        used = 1
        size = 1.0
        while size * step_mm > stop_mm and used < most_trials:
            gained = False
            for move in range(len(moves)):
                for way in (1.0, -1.0):
                    moved = False
                    total = 0.0
                    for gap in range(count):
                        value = gaps[design, gap] + way * size * step_mm * moves[move, gap]
                        value = min(most[design, gap], max(least[design, gap], value))
                        trial[gap] = value
                        total += value
                        moved |= value != gaps[design, gap]
                    if not moved or total > longest_sum_mm[design]:
                        continue
                    used += 1
                    score = _design_score(
                        lenses, path, rays, variant, soft_mm, chosen[design], trial
                    )
                    if score > best:
                        best = score
                        gaps[design] = trial
                        gained = True
                        break
            if not gained:
                size *= 0.5
        out[design] = best
        trials[design] = used


@numba.njit(cache=True, error_model="numpy")
def _past_first_spacer(lenses, path, rays, variant, spacer, lens, to_lens_mm, to_spacer_mm):
    """The light of ``rays`` that is left behind one lens and the spacer after it."""
    total = 0.0
    for ray in range(rays.start.shape[1]):
        going, x, y, L, M, N, weight = _through_lens(  # noqa: N806
            lenses, lens, rays.colour[ray], variant, to_lens_mm,
            rays.start[0, ray], rays.start[1, ray],
            rays.start[2, ray], rays.start[3, ray], rays.start[4, ray], rays.weight[ray],
        )  # fmt: skip
        if going and _through_spacer(path, spacer, to_spacer_mm, x, y, L, M, N):
            total += weight
    return total


@numba.njit(cache=True, error_model="numpy")
def _light_past(lenses, path, rays, variant, spacer, lens, to_lens_mm, to_spacer_mm, out):
    for each in range(len(lens)):
        out[each] = _past_first_spacer(
            lenses, path, rays, variant, spacer, lens[each], to_lens_mm[each], to_spacer_mm[each]
        )


def scores(
    lenses: LensData,
    path: PathData,
    rays: Rays,
    chosen: np.ndarray,
    gaps: np.ndarray,
    variant: int = 0,
    soft_mm: float = 0.0,
) -> np.ndarray:
    """The score of each design: the share of the rays' light that lands on the detector.

    Parameters
    ----------
    chosen : (designs, slots) int
        The lens in each slot, as a row of ``lenses``.
    gaps : (designs, 2 x slots)
        See the module docstring.
    variant : int
        Which reflectance of the coated faces (``face_reflection.ASSUMED``, ``LEAST`` or
        ``MOST``), or ``NO_LOSSES``.
    soft_mm : float
        Half the width of the ramp at the detector's edge; 0 for the true, sharp edge.
    """
    chosen = np.ascontiguousarray(chosen, dtype=np.int64)
    out = np.zeros(len(chosen))
    _scores(lenses, path, rays, variant, soft_mm, chosen, np.ascontiguousarray(gaps, float), out)
    return out


def refine(
    lenses: LensData,
    path: PathData,
    rays: Rays,
    chosen: np.ndarray,
    gaps: np.ndarray,
    least: np.ndarray,
    most: np.ndarray,
    moves: np.ndarray,
    *,
    longest_sum_mm: np.ndarray | None = None,
    variant: int = 0,
    soft_mm: float = 0.3,
    step_mm: float = 2.0,
    stop_mm: float = 0.1,
    most_trials: int = 400,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Better gaps for each design, by a compass search from ``gaps``.

    Parameters
    ----------
    least, most : (designs, gaps)
        The limits of each gap.
    moves : (moves, gaps)
        The directions tried, as multiples of the step for each gap (``gap_moves``).
    longest_sum_mm : (designs,), optional
        The most all the gaps of a design may add up to.
    step_mm, stop_mm : float
        The first step, and the step below which the search ends.

    Returns
    -------
    (scores, gaps, trials) : the best found, its gaps, and how many designs were traced.
    """
    chosen = np.ascontiguousarray(chosen, dtype=np.int64)
    gaps = np.clip(np.array(gaps, dtype=float), least, most)
    if longest_sum_mm is None:
        longest_sum_mm = np.full(len(chosen), np.inf)
    out, trials = np.zeros(len(chosen)), np.zeros(len(chosen), dtype=np.int64)
    _refine(
        lenses, path, rays, variant, soft_mm, chosen, gaps,
        np.ascontiguousarray(least, float), np.ascontiguousarray(most, float),
        np.ascontiguousarray(longest_sum_mm, float), np.ascontiguousarray(moves, float),
        step_mm, stop_mm, most_trials, out, trials,
    )  # fmt: skip
    return out, gaps, trials


def light_past(
    lenses: LensData,
    path: PathData,
    rays: Rays,
    spacer: int,
    lens: np.ndarray,
    to_lens_mm: np.ndarray,
    to_spacer_mm: np.ndarray,
    variant: int = 0,
) -> np.ndarray:
    """For each entry, the share of the rays' light left behind one lens and one spacer: the
    lens stands ``to_lens_mm`` behind the rays' plane and ``to_spacer_mm`` in front of the spacer."""
    lens = np.ascontiguousarray(lens, dtype=np.int64)
    out = np.zeros(len(lens))
    _light_past(
        lenses, path, rays, variant, spacer, lens,
        np.ascontiguousarray(to_lens_mm, float), np.ascontiguousarray(to_spacer_mm, float), out,
    )  # fmt: skip
    return out


def gap_moves(slot_count: int) -> np.ndarray:
    """The directions a gap search tries, for a chain of this many lens slots.

    Each gap alone; the two gaps either side of a spacer together, which moves the lenses apart
    and leaves the cubes between them where they are (one at a time undersold some pairs by 7
    points, Job 24); those with the source's or the detector's gap, as the focus then moves;
    with two spacers, both pairs together and against each other; and one gap at a spacer
    against the other.
    """
    count = 2 * slot_count
    moves = [np.eye(count)[0], np.eye(count)[-1]]
    pairs = []
    for spacer in range(slot_count - 1):
        pair = np.zeros(count)
        pair[2 * spacer + 1 : 2 * spacer + 3] = 1.0
        pairs.append(pair)
    moves += pairs
    if len(pairs) > 1:
        moves.append(np.sum(pairs, axis=0))
    moves += [np.eye(count)[gap] for gap in range(1, count - 1)]
    if pairs:
        moves.append(2.0 * pairs[0] + 0.25 * np.eye(count)[0])
        moves.append(2.0 * pairs[-1] - 0.5 * np.eye(count)[-1])
    moves += [first - second for first, second in zip(pairs[:-1], pairs[1:])]
    for spacer in range(slot_count - 1):  # the cubes slide between two lenses that stay
        slide = np.zeros(count)
        slide[2 * spacer + 1], slide[2 * spacer + 2] = 1.0, -1.0
        moves.append(slide)
    return np.array(moves)
