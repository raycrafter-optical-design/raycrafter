"""First-order optics of a bench with many different lenses in one place (#593), for ``lens_swap``.

To swap a lens for a better one, thousands of lenses, each either way round, are looked at
first by the optics of rays close to the axis. ``BenchFirstOrder.solve`` finds, for all of them at
once, gaps that focus or collimate the light and have the magnification asked for: the starting
points of the searches that follow. It also says how near to that magnification each lens
can come, and how much of its width the light needs there; a lens far from either is left out.

Each element is a 2 x 2 matrix from a ray's height and slope in front of it to those behind it. For
the elements that stay it is measured, with two rays traced through the bench as it is, so that
it holds for black boxes, ideal lenses and media too. ``FirstOrderUnavailable`` is raised where the
trace is not that of a row of elements along one axis; the lenses must then be tried without this.

It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from optiland.rays import RealRays

from raycrafter.core import gaps
from raycrafter.core.cylinders import is_shaped
from raycrafter.core.design_check import field_nearest_axis
from raycrafter.core.design_request import DesignRequest
from raycrafter.core.field_launch import local_z, rays_through_reference
from raycrafter.core.gap_optimisation import FOCUS, MAX_GAP_MM, current_gap_mm
from raycrafter.core.gap_search import unlike
from raycrafter.core.glass_path import refractive_index
from raycrafter.core.grid_trace import apertures_seen_through
from raycrafter.core.lens_shape_arrays import SurfaceArrays
from raycrafter.core.media import image_index, medium_index
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.placement import shortest_source_gap_mm
from raycrafter.core.prescription import LensSurface
from raycrafter.core.ray_launch import launch_fields, trace_rays
from raycrafter.core.state import ObjectPoint, OpticalState, PlacedLens

RAY_HEIGHT_MM = 1e-3  # of the rays that measure the elements, and
RAY_SLOPE = 1e-5  # their slope: both close to the axis
AGREES = 1e-3  # how well the rays must go straight on between the elements, of their own size
GUESSES = 120  # for each lens, to start Newton's method from
STEPS = 25
AT_ONCE = 250  # lenses worked out together: more take too much memory
SHORTEST_GAP_MM = 0.5  # that a guess may have; the search that follows knows the true limits
LONGEST_STEP_MM = 50.0
SOLVED = 1e-4
ALIKE_MM = 0.5  # solutions nearer to each other than about this count as one
COLLIMATED_OVER_MM = 100.0  # over which collimated light is to keep its width
MOST_STARTS = 8  # starting points given for each lens
SEED = 593  # the same question always gets the same answer


class FirstOrderUnavailable(Exception):
    """The bench is not a row of elements along one axis to first order."""


@dataclass(frozen=True)
class FirstOrderFit:
    """How one lens, one way round, suits the bench to first order.

    Attributes
    ----------
    magnification_miss : float
        How far the magnification must be from the one asked for, as the logarithm of the ratio; 0
        if none is asked for, inf if no gaps do the task.
    share_of_lens : float
        The least share of the lens's own radius that the light needs, with any of those gaps.
    starts : tuple of numpy.ndarray
        Gaps to search from, the most promising first, for each of the request's gaps.
    promise : float
        What the lenses are put in order by; the smaller, the more promising.
    solutions : numpy.ndarray
        Every different set of gaps that was found, one a row, the most promising first.
    misses : numpy.ndarray
        For each of them, how far its magnification is from the one asked for (as a logarithm).
    """

    magnification_miss: float
    share_of_lens: float
    starts: tuple[np.ndarray, ...]
    promise: float
    solutions: np.ndarray
    misses: np.ndarray


def matrices_of_shapes(
    arrays: SurfaceArrays, colour: int, index_in_front: float, index_behind: float
) -> np.ndarray:
    """(lenses, 2, 2): the matrix of each lens of ``surface_arrays``, from its first vertex to its
    last, at one of its wavelengths, between two media."""
    count, surfaces = arrays.curvature_per_mm.shape
    matrix = np.broadcast_to(np.eye(2), (count, 2, 2)).copy()
    before = np.full(count, index_in_front)
    last = arrays.surface_count - 1
    for number in range(surfaces):
        after = np.where(number >= last, index_behind, arrays.index_after[:, number, colour])
        bends = -(after - before) * arrays.curvature_per_mm[:, number] / after
        matrix[:, 1] = bends[:, None] * matrix[:, 0] + (before / after)[:, None] * matrix[:, 1]
        if number + 1 < surfaces:
            length = arrays.position_mm[:, number + 1] - arrays.position_mm[:, number]
            matrix[:, 0] += length[:, None] * matrix[:, 1]
        before = after
    return matrix


def matrix_of_surfaces(
    surfaces: Sequence[LensSurface],
    wavelength_nm: float,
    index_in_front: float,
    index_behind: float,
) -> np.ndarray:
    """The same of one lens, given its surfaces."""
    matrix, before = np.eye(2), index_in_front
    for number, surface in enumerate(surfaces):
        is_last = number == len(surfaces) - 1
        after = index_behind if is_last else index_of(surface.material_after, wavelength_nm)
        curvature = 0.0 if math.isinf(surface.radius) else 1.0 / surface.radius
        if surface.aspheric_coefficients:
            curvature += 2.0 * surface.aspheric_coefficients[0]
        matrix = (
            np.array([[1, 0], [-(after - before) * curvature / after, before / after]]) @ matrix
        )
        if not is_last:
            matrix = np.array([[1, surface.thickness_after], [0, 1]]) @ matrix
        before = after
    return matrix


def index_of(material: str, wavelength_nm: float) -> float:
    """A material's refractive index at one wavelength."""
    return float(refractive_index(material, np.array([wavelength_nm]))[0])


class BenchFirstOrder:
    """A bench to first order, with the place of one lens left open.

    Parameters
    ----------
    state : OpticalState
        The bench, with the present lens.
    request : DesignRequest
        What it is to do; a checked one.
    element_index : int
        The lens to be swapped.

    Raises
    ------
    FirstOrderUnavailable
        If the bench is not a row of elements along one axis, or too little light gets through.
    """

    def __init__(self, state: OpticalState, request: DesignRequest, element_index: int) -> None:
        if any(isinstance(each, PlacedLens) and is_shaped(each) for each in state.elements):
            raise FirstOrderUnavailable(
                "A cylindrical lens has another matrix along x than along y"
            )
        self.state, self.request, self.element_index = state, request, element_index
        self.light = state.fields[field_nearest_axis(state)]
        self.wavelength_nm = self.light.wavelength_nm
        self.free = request.gap_indices
        self.last = len(state.elements) - 1
        self.image_stays = request.goal == FOCUS and self.last not in self.free
        self.thickness_mm = [element.back_z - element.z for element in state.elements]
        self.semi_diameter_mm = [
            float(getattr(element, "semi_aperture", math.inf)) for element in state.elements
        ]
        # The gaps in their order, the first from the source plane to the first element of any kind.
        self.gap_mm = [state.elements[0].z - state.source_z] + [
            current_gap_mm(state, index) for index in range(len(state.elements))
        ]
        self.column = {self._place(gap): number for number, gap in enumerate(self.free)}
        self.optic = build_optic(state)
        self.matrices = self._measured_matrices()
        self.start = self._start()
        self.rim_rays = self._rim_rays()

    def _place(self, gap_index: int) -> int:
        """Where a gap of the request is in ``gap_mm``. The one from the source plane goes to the
        first lens: what stands in front of it (an aperture) keeps its place, so that it is the gap
        just in front of the lens that changes."""
        if gap_index != gaps.SOURCE_GAP_INDEX:
            return gap_index + 1
        first_lens = self.state.elements.index(self.state.focusing_elements[0])
        if first_lens > 0:
            raise FirstOrderUnavailable("Something stands in the gap from the source plane")
        return 0

    def _measured_matrices(self) -> list[np.ndarray]:
        """The matrix of every element, from a central ray and two beside it."""
        state = self.state
        rays = rays_through_reference(
            state,
            self.optic,
            np.zeros(3),
            np.array([0.0, RAY_HEIGHT_MM, 0.0]),
            np.zeros(3),
            np.array([0.0, 0.0, RAY_SLOPE]),
            np.full(3, self.wavelength_nm * 1e-3),
        )
        with apertures_seen_through(self.optic):
            trace_rays(self.optic, rays)
        surfaces = self.optic.surfaces
        heights = np.asarray(surfaces.y, dtype=float)
        slopes = np.asarray(surfaces.M, dtype=float) / np.asarray(surfaces.N, dtype=float)
        heights, slopes = heights[:, 1:] - heights[:, :1], slopes[:, 1:] - slopes[:, :1]
        at = np.array([[RAY_HEIGHT_MM, 0.0], [0.0, RAY_SLOPE]])  # rows: height, slope; by ray
        matrices = []
        for index in range(len(state.elements)):
            at = np.array([at[0] + self.gap_mm[index] * at[1], at[1]])
            first, last = state.surface_range(index)
            if last < first:  # an open aperture
                matrices.append(np.array([[1.0, self.thickness_mm[index]], [0.0, 1.0]]))
            else:
                off = np.abs(heights[first] - at[0])
                if not (off <= AGREES * (np.abs(at[0]).max() + RAY_HEIGHT_MM)).all():
                    raise FirstOrderUnavailable("The rays do not go straight between the elements")
                behind = np.array([heights[last], slopes[last]])
                matrices.append(behind @ np.linalg.inv(at))
            at = matrices[-1] @ at
        if not np.isfinite(np.array(matrices)).all():
            raise FirstOrderUnavailable("The rays beside the axis do not get through")
        return matrices

    def _start(self) -> tuple[float, float]:
        """Height and slope, at the source plane, of a ray at the edge of the light nearest the axis."""
        if isinstance(self.light, ObjectPoint):
            return self._looks_below_source_mm(), 1.0
        launched = self._launched(np.zeros(2), np.array([0.0, 1.0]))
        centre, edge = launched[field_nearest_axis(self.state), 1].T
        height, slope = edge - centre
        if not height:
            raise FirstOrderUnavailable("The beam has no width at the source plane")
        return 1.0, float(slope / height)

    def _looks_below_source_mm(self) -> float:
        """How far in front of the source plane an object point looks to be: 0 but for the points of
        a tissue phantom's emitter, which are inside the tissue."""
        if not isinstance(self.light, ObjectPoint) or self.light.in_tissue is None:
            return 0.0
        index_above = medium_index(self.state.medium_at_source(), self.wavelength_nm)
        return self.light.in_tissue.apparent_depth_mm(index_above)

    def _launched(self, pupil_x: np.ndarray, pupil_y: np.ndarray) -> np.ndarray:
        """Each field's rays at these places in the pupil, as ``at_source_plane`` has them."""
        state = self.state
        return self.at_source_plane(
            launch_fields(state, state.fields, self.optic, pupil_x, pupil_y)
        )

    def at_source_plane(self, launched: Sequence[RealRays]) -> np.ndarray:
        """The fields' rays where they cross the source plane, by field, axis (x, y), then height
        and slope, and ray."""
        source_z = local_z(self.state, self.optic, self.state.source_z)
        found = []
        for rays in launched:
            values = {name: np.asarray(getattr(rays, name), dtype=float) for name in "xyzLMN"}
            far_mm = source_z - values["z"]
            along_x, along_y = values["L"] / values["N"], values["M"] / values["N"]
            found.append(
                [
                    [values["x"] + far_mm * along_x, along_x],
                    [values["y"] + far_mm * along_y, along_y],
                ]
            )
        return np.array(found)

    def _rim_rays(self) -> np.ndarray:
        """(ray, 4): x, slope along x, y and slope along y of rays round the edge of every field."""
        edge = np.array([0.0, 0.0, 1.0, -1.0]), np.array([1.0, -1.0, 0.0, 0.0])
        launched = np.moveaxis(self._launched(*edge), 3, 1).reshape(-1, 4)
        launched = launched[np.isfinite(launched).all(axis=1)]
        return np.unique(np.round(launched, 9), axis=0)

    def turned_by(self, height_mm: Any, first_gap_mm: Any) -> Any:
        """By how much the slope of rays from an object point at this height changes with the gap from
        the source plane: each point's cone is aimed at the middle of the first lens
        (``field_launch.launch_from_point``), unless a light guide or an objective's cone about
        the axis (``PointInTissue``) sends it out."""
        is_aimed = self.state.has_finite_object and self.state.light_guide is None
        if isinstance(self.light, ObjectPoint) and self.light.in_tissue is not None:
            is_aimed = is_aimed and not self.light.in_tissue.cone_about_axis
        if not is_aimed or gaps.SOURCE_GAP_INDEX not in self.free:
            return 0.0
        below_mm = self._looks_below_source_mm()
        return height_mm * (1.0 / (self.gap_mm[0] + below_mm) - 1.0 / (first_gap_mm + below_mm))

    # ---------------------------------------------------------------- the light through it

    def lengths(self, free_mm: np.ndarray, lens_thickness_mm: np.ndarray) -> list[np.ndarray]:
        """Every gap, in order, from those of the request in the last axis."""
        lengths = [
            free_mm[..., self.column[place]]
            if place in self.column
            else np.full(free_mm.shape[:-1], length_mm)
            for place, length_mm in enumerate(self.gap_mm)
        ]
        if self.image_stays:
            others = sum(self.thickness_mm) - self.thickness_mm[self.element_index]
            whole = self.state.image_z - self.state.source_z
            lengths[-1] = whole - sum(lengths[:-1]) - others - lens_thickness_mm
        return lengths

    def total_length_mm(self, lengths_mm: Sequence[np.ndarray], lens_thickness_mm: Any) -> Any:
        """The length that ``DesignRequest.longest_mm`` limits, from every gap in order."""
        total = sum(lengths_mm[1:-1]) + sum(self.thickness_mm)
        total = total - self.thickness_mm[self.element_index] + lens_thickness_mm
        if self.request.goal == FOCUS:
            total = total + lengths_mm[-1]
        if self.state.has_finite_object:
            total = total + lengths_mm[0]
        return total

    def _through(
        self,
        height: Any,
        slope: Any,
        lengths: list[np.ndarray],
        lens: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """A ray's height on the image plane and behind the last element, its slope there, and
        its greatest height in each element (the first axis)."""
        height = height + lengths[0] * slope
        behind = height
        greatest = []
        for index, matrix in enumerate(self.matrices):
            (a, b), (c, d) = lens if index == self.element_index else matrix
            in_front = height
            height, slope = a * height + b * slope, c * height + d * slope
            greatest.append(np.maximum(np.abs(in_front), np.abs(height)))
            behind = height
            height = height + lengths[index + 1] * slope
        return height, behind, slope, np.array(greatest)

    def _misses(
        self, free_mm: np.ndarray, lens: np.ndarray, lens_thickness_mm: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """How far the light is from doing the task, and the logarithm of the magnification over
        the one asked for (0 without one)."""
        lengths = self.lengths(free_mm, lens_thickness_mm)
        at_image, behind, slope, _greatest = self._through(*self.start, lengths, lens)
        with np.errstate(all="ignore"):
            if self.request.goal == FOCUS:
                task = at_image / behind
                index = index_of(self.state.source_medium, self.wavelength_nm)
                magnified = index / (image_index(self.state, self.wavelength_nm) * slope)
            else:
                task, magnified = slope * COLLIMATED_OVER_MM / behind, behind
            if self.request.magnification is None:
                return task, np.zeros_like(task)
            return task, np.log(np.abs(magnified) / self.request.magnification)

    def _newton(
        self,
        free_mm: np.ndarray,
        lens: np.ndarray,
        lens_thickness_mm: np.ndarray,
        ranges: tuple[np.ndarray, np.ndarray],
        with_magnification: bool,
    ) -> np.ndarray:
        """Bring the guesses to gaps that do the task and, if asked, have the magnification."""
        equations = 2 if with_magnification else 1
        difference_mm = 1e-4
        for _step in range(STEPS):
            here = np.stack(self._misses(free_mm, lens, lens_thickness_mm)[:equations], -1)
            slopes = np.empty((*here.shape, free_mm.shape[-1]))
            for number in range(free_mm.shape[-1]):
                moved = free_mm.copy()
                moved[..., number] += difference_mm
                there = np.stack(self._misses(moved, lens, lens_thickness_mm)[:equations], -1)
                slopes[..., number] = (there - here) / difference_mm
            turned = np.swapaxes(slopes, -1, -2)
            with np.errstate(all="ignore"):
                square = slopes @ turned + 1e-12 * np.eye(equations)
            usable = np.isfinite(square).all((-1, -2)) & np.isfinite(here).all(-1)
            square[~usable], here[~usable], turned[~usable] = np.eye(equations), 0.0, 0.0
            step = -(turned @ np.linalg.solve(square, here[..., None]))[..., 0]
            step /= np.maximum(1.0, np.abs(step).max(-1) / LONGEST_STEP_MM)[..., None]
            free_mm = np.clip(free_mm + step, *ranges)
        return free_mm

    def solve(
        self,
        matrices: np.ndarray,
        thicknesses_mm: np.ndarray,
        semi_diameters_mm: np.ndarray,
        shortest_mm: np.ndarray | None = None,
    ) -> list[FirstOrderFit]:
        """How each of many lenses suits the bench.

        Parameters
        ----------
        matrices : numpy.ndarray
            (lenses, 2, 2), as ``matrices_of_shapes`` gives them; a lens turned round is another.
        thicknesses_mm, semi_diameters_mm : numpy.ndarray
            Of each lens, from vertex to vertex, and half its clear diameter.
        shortest_mm : numpy.ndarray, optional
            (lenses, the request's gaps): the shortest each gap may be with each lens, where a space
            is to stay free in it.
        """
        generator = np.random.default_rng(SEED)
        fits: list[FirstOrderFit] = []
        for first in range(0, len(matrices), AT_ONCE):
            some = slice(first, first + AT_ONCE)
            fits += self._solve_some(
                matrices[some],
                thicknesses_mm[some],
                semi_diameters_mm[some],
                generator,
                None if shortest_mm is None else shortest_mm[some],
            )
        return fits

    def _solve_some(
        self,
        matrices: np.ndarray,
        thicknesses_mm: np.ndarray,
        semi_diameters_mm: np.ndarray,
        generator: np.random.Generator,
        shortest_mm: np.ndarray | None,
    ) -> list[FirstOrderFit]:
        count, free_count = len(matrices), len(self.free)
        lens = np.moveaxis(matrices, 0, -1)[..., None]  # (2, 2, lenses, 1)
        thickness = np.asarray(thicknesses_mm)[:, None]
        low = np.full(free_count, SHORTEST_GAP_MM)
        if gaps.SOURCE_GAP_INDEX in self.free:
            low[self.free.index(gaps.SOURCE_GAP_INDEX)] = shortest_source_gap_mm(self.state)
        if shortest_mm is not None:
            low = np.maximum(low, shortest_mm)[:, None, :]  # by lens, guess and gap
        whole = self.state.image_z - self.state.source_z if self.image_stays else MAX_GAP_MM
        high = np.maximum(np.full(free_count, whole), low + 1.0)
        now = np.array([current_gap_mm(self.state, gap) for gap in self.free])

        places = generator.random((GUESSES, free_count))
        from_mm = np.maximum(low, 1.0)
        guesses = np.where(
            np.arange(GUESSES)[:, None] % 2,
            from_mm * (high / from_mm) ** places,
            low + places * (high - low),
        )
        guesses = np.broadcast_to(guesses, (count, GUESSES, free_count)).copy()
        guesses[:, 0] = (
            np.clip(now, low, high)[..., 0, :] if low.ndim > 1 else np.clip(now, low, high)
        )
        both = self.request.magnification is not None and free_count >= 2
        found = guesses
        if both:
            found = self._newton(guesses, lens, thickness, (low, high), True)
            task, _miss = self._misses(found, lens, thickness)
            failed = ~(np.abs(task) < SOLVED)
        if not both or failed.any():
            task_alone = self._newton(found, lens, thickness, (low, high), False)
            found = np.where(failed[..., None], task_alone, found) if both else task_alone
        task, miss = self._misses(found, lens, thickness)
        lengths = self.lengths(found, thickness)
        solved = (np.abs(task) < SOLVED) & np.isfinite(miss) & (np.array(lengths).min(0) > -1e-6)

        needs_mm = np.zeros((len(self.matrices), count, GUESSES))
        with np.errstate(all="ignore"):
            for x, slope_x, y, slope_y in self.rim_rays:
                slope_x = slope_x + self.turned_by(x, lengths[0])
                slope_y = slope_y + self.turned_by(y, lengths[0])
                across = self._through(y, slope_y, lengths, lens)[3]
                if x or np.any(slope_x):
                    across = np.hypot(across, self._through(x, slope_x, lengths, lens)[3])
                needs_mm = np.maximum(needs_mm, across)
        return [
            self._fit(number, found, solved, miss, needs_mm, lengths, float(thicknesses_mm[number]),
                      float(semi_diameters_mm[number]))
            for number in range(count)
        ]  # fmt: skip

    def _fit(
        self,
        number: int,
        found: np.ndarray,
        solved: np.ndarray,
        miss: np.ndarray,
        needs_mm: np.ndarray,
        lengths: list[np.ndarray],
        thickness_mm: float,
        semi_diameter_mm: float,
    ) -> FirstOrderFit:
        """One lens's fit: its starting points, by how near they come to all that is asked."""
        ends = np.flatnonzero(solved[number])
        if not ends.size:
            none = np.empty((0, len(self.free)))
            return FirstOrderFit(math.inf, math.inf, (), math.inf, none, np.empty(0))
        semi = np.array(self.semi_diameter_mm)
        semi[self.element_index] = semi_diameter_mm
        shares = needs_mm[:, number, ends] / semi[:, None]
        misses = np.abs(miss[number, ends])
        too_long = np.zeros(ends.size)
        longest = self.request.longest_mm
        if longest is not None:
            total = self.total_length_mm([each[number, ends] for each in lengths], thickness_mm)
            too_long = np.maximum(0.0, total / longest - 1.0)
        badness = (
            np.round(100.0 * misses)  # equal within a tolerance of 1 %
            + 100.0 * too_long
            + 20.0 * np.maximum(0.0, shares.max(axis=0) - 1.0)
        )
        starts: list[np.ndarray] = []
        in_order = np.argsort(badness, kind="stable")
        for end in in_order:
            gaps_mm = found[number, ends[end]]
            if all(unlike(gaps_mm, other) for other in starts):
                starts.append(gaps_mm)
            if len(starts) == MOST_STARTS:
                break
        # Without those within ``ALIKE_MM`` of an earlier one.
        solutions = found[number, ends[in_order]]
        _values, first = np.unique(np.round(solutions / ALIKE_MM), axis=0, return_index=True)
        different = np.sort(first)
        return FirstOrderFit(
            magnification_miss=float(misses.min()),
            share_of_lens=float(shares[self.element_index].min()),
            starts=tuple(starts),
            promise=float(badness[in_order[0]]),
            solutions=solutions[different],
            misses=misses[in_order][different],
        )
