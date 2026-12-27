"""A quick judgement of thousands of lenses in one place of a bench (#593), for ``lens_swap``.

First-order optics says with which gaps a lens does the task and has the magnification asked for,
but not how sharp the light is then. ``QuickTrace`` traces real rays through the bench with every
lens at every such set of gaps, as arrays: some thousand designs a second, where one trial of the
search (``gap_trials``) takes a hundredth of a second. ``judge`` gives each lens the light it has with
the best of its gaps and puts those gaps in order, so that only the leaders need be searched,
each from good starting points.

It measures as the search does: the RMS over the fields of their RMS spot or angle. Unlike the
search it takes out what moving the image plane, or collimating anew, would take out, as the gaps
of first-order optics are not quite the best ones for real rays.

It knows lenses of revolution on one axis, and what stands between them without bending the light.
Whether that is all there is, it finds out itself: it must trace the bench as it is to where
RayCrafter's own trace does, or ``QuickTraceUnavailable`` is raised and every lens is searched. It
is a sieve only: whatever is listed was searched and checked by RayCrafter's own trace. It has no Qt
code.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from raycrafter.core.analysis import transmitted
from raycrafter.core.design_check import GLASS_FOCUS_FRACTION
from raycrafter.core.gap_optimisation import COLLIMATE
from raycrafter.core.gap_search import unlike
from raycrafter.core.lens_shape_arrays import SurfaceArrays
from raycrafter.core.lens_swap_first_order import (
    MOST_STARTS,
    BenchFirstOrder,
    FirstOrderFit,
    index_of,
)
from raycrafter.core.lens_swap_limits import SpaceKept
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import join_rays, launch_fields, trace_rays
from raycrafter.core.state import OpticalState, PlacedLens
from raycrafter.core.stop import filled_stop

RINGS = 3  # of the pupil, at Gauss-Legendre radii, and
SPOKES = 8  # rays round each; four more at the rim say only how wide the light gets
TRACES_ALIKE_MM = 1e-5  # how near the bench's own rays must come to RayCrafter's
AT_ONCE = 300  # designs traced together: more no longer fit in the processor's cache
MOST_GAPS = 40  # sets of gaps traced for each lens
OVER_RIM = 0.02  # of a lens's radius that light may reach over its rim: a search brings it back
TOO_LONG = 0.02  # of the longest length that a design may be over it
BREAKS_A_LIMIT = 10.0  # a design that does counts as so many times worse
OFF_MAGNIFICATION = 30.0  # and one whose magnification is 1 % beyond the tolerance, 30 % worse
NEWTON_STEPS = 5  # to where a ray meets an asphere


class QuickTraceUnavailable(Exception):
    """The bench is not one that the quick trace can trace."""


@dataclass(frozen=True, eq=False)
class _Faces:
    """The faces of one element for each of some designs (or one row for them all).

    ``curvature``, ``conic``, ``thickness_mm`` (to the next face; 0 behind the last) and
    ``semi_diameter_mm`` are by design and face, ``terms`` (those of ``prescription``) have the term as
    a third axis, and ``index_after`` the field.
    """

    curvature: np.ndarray
    conic: np.ndarray
    terms: np.ndarray
    thickness_mm: np.ndarray
    semi_diameter_mm: np.ndarray
    index_after: np.ndarray

    def of(self, designs: np.ndarray) -> _Faces:
        """Those of some designs, in this order."""
        return _Faces(*(getattr(self, name)[designs] for name in self.__dataclass_fields__))


@dataclass(frozen=True)
class QuickFit:
    """How one lens does by the quick trace.

    Attributes
    ----------
    quality : float
        The RMS spot (µm) or angle (µrad) with the best of its gaps, made larger if they break a limit
        (``BREAKS_A_LIMIT``); inf if no light gets through.
    starts : tuple of numpy.ndarray
        Gaps to search from, the best first.
    """

    quality: float
    starts: tuple[np.ndarray, ...]


class QuickTrace:
    """A bench with the place of one lens left open, traced for many lenses and gaps at once.

    Parameters
    ----------
    bench : BenchFirstOrder
        The same bench to first order.
    allowed_glass_foci : frozenset of int
        The elements that may have a focus inside their glass, as they have one now.
    space : SpaceKept, optional
        A space that is to stay free. A design that is clearly short of it breaks a limit.

    Raises
    ------
    QuickTraceUnavailable
        If this trace does not lead the bench's rays to where RayCrafter's own does.
    """

    def __init__(
        self,
        bench: BenchFirstOrder,
        allowed_glass_foci: frozenset[int],
        space: SpaceKept | None = None,
    ) -> None:
        self.bench, self.allowed_glass_foci, self.space = bench, allowed_glass_foci, space
        state = self.state = bench.state
        if filled_stop(state) is not None:
            raise QuickTraceUnavailable("The stop sets the light, so it changes with the lenses")
        self.tolerance = bench.request.magnification_tolerance_percent / 100.0
        self.wavelengths_nm = [light.wavelength_nm for light in state.fields]
        self.source_index = self._indices(state.source_medium)
        self.faces = [self._faces_of(index) for index in range(len(state.elements))]
        self._launch(state)
        self.over_now = self._over_rims_now()

    def _indices(self, material: str) -> np.ndarray:
        """A material's refractive index for each field."""
        return np.array([index_of(material, each) for each in self.wavelengths_nm])

    def _faces_of(self, index: int) -> _Faces | None:
        """An element's faces; None for one that bends nothing."""
        lens = self.state.elements[index]
        if not isinstance(lens, PlacedLens):
            return None
        if lens.is_paraxial or lens.is_black_box or lens.is_objective:
            raise QuickTraceUnavailable("An ideal lens or a black box has no faces to trace")
        surfaces = lens.surfaces_in_use()
        terms = np.zeros((1, len(surfaces), 8))
        for number, surface in enumerate(surfaces):
            coefficients = surface.aspheric_coefficients
            terms[0, number, : len(coefficients)] = coefficients
        materials = [surface.material_after for surface in surfaces[:-1]] + [lens.medium_after]
        return _Faces(
            curvature=np.array([[1.0 / each.radius for each in surfaces]]),
            conic=np.array([[each.conic for each in surfaces]]),
            terms=terms,
            thickness_mm=np.array([[each.thickness_after for each in surfaces[:-1]] + [0.0]]),
            semi_diameter_mm=np.array([lens.surface_semi_apertures_mm()]),
            index_after=np.array([[self._indices(each) for each in materials]]),
        )

    def _launch(self, state: OpticalState) -> None:
        """The fields' rays at the source plane, and the light each stands for."""
        nodes, weights = np.polynomial.legendre.leggauss(RINGS)
        radii = np.sqrt((nodes + 1.0) / 2.0)
        angles = 2.0 * np.pi * (np.arange(SPOKES) + 0.5) / SPOKES
        pupil_x = np.append(np.outer(radii, np.cos(angles)), [0.0, 0.0, 1.0, -1.0])
        pupil_y = np.append(np.outer(radii, np.sin(angles)), [1.0, -1.0, 0.0, 0.0])
        self.optic = build_optic(state)
        self.rays = launch_fields(state, state.fields, self.optic, pupil_x, pupil_y)
        shape = (len(state.fields), pupil_x.size)
        found = self.bench.at_source_plane(self.rays)  # by field, axis, height or slope, and ray
        slope_x, slope_y = found[:, 0, 1], found[:, 1, 1]
        self.start = found[:, 0, 0], found[:, 1, 0], slope_x, slope_y  # by field and ray
        share = np.append(np.repeat(weights / 2.0 / SPOKES, SPOKES), np.zeros(4))
        self.weights = np.broadcast_to(share, shape).copy()

    def _over_rims_now(self) -> np.ndarray:
        """How far each field reaches over each element's rim on the bench as it is, 0 where it does
        not. Rays that do not get through now do not count from here on.

        Raises QuickTraceUnavailable if the bench is traced otherwise than RayCrafter does it."""
        own = trace_rays(self.optic, join_rays(self.rays))
        shape = self.weights.shape
        through = transmitted(own).reshape(shape)
        with np.errstate(all="ignore"):
            traced = self._trace(self.faces, [np.array([each]) for each in self.bench.gap_mm])
        for name, found in (("x", traced.rays.x), ("y", traced.rays.y)):
            off_mm = np.abs(found[0] - np.asarray(getattr(own, name), dtype=float).reshape(shape))
            if not (off_mm[through] < TRACES_ALIKE_MM).all():
                raise QuickTraceUnavailable("There is more than lenses of revolution on one axis")
        self.weights *= through
        if not (self.weights.sum(axis=1) > 0.0).all():
            raise QuickTraceUnavailable("Too little of a field's light gets through now")
        over = np.maximum(traced.over_rims[:, 0], 0.0)
        return np.where(np.isfinite(over), over, math.inf)

    # ------------------------------------------------------------------------ the trace

    def _trace(
        self, elements: Sequence[_Faces | None], lengths_mm: Sequence[np.ndarray]
    ) -> _Traced:
        """Trace every field through each of some designs.

        Parameters
        ----------
        elements : sequence of _Faces or None
            Each element's faces, by design (or one row for all of them).
        lengths_mm : sequence of numpy.ndarray
            Each gap, from the source plane to the image plane, by design.
        """
        x, y, slope_x, slope_y = self.start
        first_gap_mm = lengths_mm[0][:, None, None]
        slope_x = slope_x + self.bench.turned_by(x, first_gap_mm)
        slope_y = slope_y + self.bench.turned_by(y, first_gap_mm)
        along_z = 1.0 / np.sqrt(1.0 + slope_x**2 + slope_y**2)
        rays = _Rays(x, y, slope_x * along_z, slope_y * along_z, along_z)
        ahead_mm = lengths_mm[0]  # from the plane the rays are at to the next vertex
        before = self.source_index[None]
        over_rims: list[np.ndarray] = []
        squares: list[np.ndarray] = []
        pieces: list[np.ndarray] = []
        for number, faces in enumerate(elements):
            over = np.full((lengths_mm[0].size, len(self.wavelengths_nm)), -1.0)
            if faces is None:
                ahead_mm = ahead_mm + self.bench.thickness_mm[number]
            else:
                in_front: tuple[np.ndarray, np.ndarray] | None = None
                count = faces.curvature.shape[1]
                for face in range(count):
                    rays, bend, depth_mm = _meet(
                        rays.moved(ahead_mm[:, None, None] / rays.along_z), faces, face
                    )
                    height_mm = np.hypot(rays.x, rays.y)
                    share = height_mm.max(axis=-1) / faces.semi_diameter_mm[:, face, None]
                    over = np.maximum(over, share - 1.0)
                    after = faces.index_after[:, face]
                    rays = _refracted(rays, bend, (before / after)[..., None])
                    here = self._from_middle(rays.x), self._from_middle(rays.y)
                    square = self._mean(here[0] ** 2 + here[1] ** 2)
                    if in_front is not None:
                        shared = self._mean(in_front[0] * here[0] + in_front[1] * here[1])
                        pieces.append((number, face, count, squares[-1], square, shared))
                    squares.append(square)
                    in_front, before = here, after
                    rays = rays.moved(-depth_mm / rays.along_z)  # back to the plane of the vertex
                    ahead_mm = faces.thickness_mm[:, face]
            over_rims.append(over)
            ahead_mm = ahead_mm + lengths_mm[number + 1]
        rays = rays.moved(ahead_mm[:, None, None] / rays.along_z)
        return _Traced(rays, np.array(over_rims), self._focus_in_glass(squares, pieces))

    def _mean(self, values: np.ndarray) -> np.ndarray:
        """The mean over each field's rays, by the light they stand for."""
        return (values * self.weights).sum(axis=-1) / self.weights.sum(axis=-1)

    def _from_middle(self, values: np.ndarray) -> np.ndarray:
        return values - self._mean(values)[..., None]

    def _focus_in_glass(self, squares: list[np.ndarray], pieces: list[_Piece]) -> np.ndarray:
        """Which designs have a focus inside a lens that may have none, by the rule of
        ``design_check.depths_of_foci_in_glass``."""
        widest = np.max(squares, axis=0) if squares else np.zeros(1)
        found = np.zeros(widest.shape[0], dtype=bool)
        for number, face, count, before, after, shared in pieces:
            if number in self.allowed_glass_foci:
                continue
            bend = np.maximum(before + after - 2.0 * shared, 1e-30)
            place = (before - shared) / bend
            narrowest = np.maximum(0.0, before - place * (before - shared))
            inside = (place > 0.0) & (place < 1.0)
            found |= (inside & (narrowest < GLASS_FOCUS_FRACTION**2 * widest)).any(axis=1)
        return found

    # ------------------------------------------------------------------------ the lenses

    def judge(
        self,
        arrays: SurfaceArrays,
        fits: Sequence[FirstOrderFit],
        stop_if_asked: Callable[[], None] = lambda: None,
        reaches_mm: np.ndarray | None = None,
    ) -> list[QuickFit]:
        """How each of many lenses does with the best of its gaps.

        Parameters
        ----------
        arrays : SurfaceArrays
            The lenses, each the way round it is to stand, at ``wavelengths_nm``.
        fits : sequence of FirstOrderFit
            What first-order optics says of each lens: the gaps to try are its ``solutions``.
        stop_if_asked : callable, optional
            Called now and then; it may raise to end the work.
        reaches_mm : numpy.ndarray, optional
            (lenses, 2): how far each reaches in front of it and behind it
            (``lens_swap_limits.lens_reach_mm``); needed with a space to keep free.
        """
        faces = self._faces_of_lenses(arrays)
        rows = [each.solutions[:MOST_GAPS] for each in fits]
        lens_of = np.repeat(np.arange(len(rows)), [len(each) for each in rows])
        gaps_mm = np.concatenate(rows) if lens_of.size else np.empty((0, len(self.bench.free)))
        qualities, moves_mm = np.empty(lens_of.size), np.empty(lens_of.size)
        for first in range(0, lens_of.size, AT_ONCE):
            stop_if_asked()
            some = slice(first, first + AT_ONCE)
            qualities[some], moves_mm[some] = self._judge_some(
                faces.of(lens_of[some]),
                arrays.position_mm[lens_of[some], -1],
                gaps_mm[some],
                None if reaches_mm is None else reaches_mm[lens_of[some]],
            )
        if lens_of.size:
            misses = np.concatenate([each.misses[:MOST_GAPS] for each in fits])
            qualities *= 1.0 + OFF_MAGNIFICATION * np.maximum(0.0, misses - self.tolerance)
        last = (
            self.bench.free.index(self.bench.last) if self.bench.last in self.bench.free else None
        )
        if last is not None:
            gaps_mm = gaps_mm.copy()
            gaps_mm[:, last] = np.maximum(gaps_mm[:, last] + moves_mm, 0.0)
        found = []
        for lens in range(len(rows)):
            own = np.flatnonzero(lens_of == lens)
            starts: list[np.ndarray] = []
            for place in own[np.argsort(qualities[own], kind="stable")]:
                if len(starts) == MOST_STARTS or not math.isfinite(qualities[place]):
                    break
                if all(unlike(gaps_mm[place], other) for other in starts):
                    starts.append(gaps_mm[place])
            found.append(QuickFit(float(qualities[own].min(initial=math.inf)), tuple(starts)))
        return found

    def _faces_of_lenses(self, arrays: SurfaceArrays) -> _Faces:
        """The lenses in the open place, in the media there."""
        lens = self.state.elements[self.bench.element_index]
        behind = self._indices(lens.medium_after)
        faces = np.arange(arrays.curvature_per_mm.shape[1])
        is_glass = faces < arrays.surface_count[:, None] - 1
        return _Faces(
            curvature=arrays.curvature_per_mm,
            conic=arrays.conic,
            terms=arrays.aspheric_terms,
            thickness_mm=np.diff(arrays.position_mm, axis=1, append=arrays.position_mm[:, -1:]),
            semi_diameter_mm=arrays.semi_diameter_mm,
            index_after=np.where(is_glass[..., None], arrays.index_after, behind),
        )

    def _judge_some(
        self,
        faces: _Faces,
        lens_thickness_mm: np.ndarray,
        gaps_mm: np.ndarray,
        reaches_mm: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The quality of some designs (``QuickFit.quality``), and how far the image plane would
        have to move for it."""
        elements = list(self.faces)
        elements[self.bench.element_index] = faces
        lengths_mm = self.bench.lengths(gaps_mm, lens_thickness_mm)
        with np.errstate(all="ignore"):
            traced = self._trace(elements, lengths_mm)
            rays = traced.rays
            if self.bench.request.goal == COLLIMATE:
                across, rates, unit = (rays.along_x, rays.along_y), (rays.x, rays.y), 1e6
            else:
                slopes = rays.along_x / rays.along_z, rays.along_y / rays.along_z
                across, rates, unit = (rays.x, rays.y), slopes, 1e3
            spread = tilt = slope = np.zeros(1)
            for value, rate in zip(across, rates, strict=True):
                off, turn = self._from_middle(value), self._from_middle(rate)
                spread = spread + self._mean(off**2).mean(axis=1)
                tilt = tilt + self._mean(off * turn).mean(axis=1)
                slope = slope + self._mean(turn**2).mean(axis=1)
            move_mm = -tilt / slope
            quality = unit * np.sqrt(np.maximum(0.0, spread + tilt * move_mm))
            broken = traced.focus_in_glass
            for over, now in zip(traced.over_rims, self.over_now, strict=True):
                broken = broken | (over > now + OVER_RIM).any(axis=1)
            longest = self.bench.request.longest_mm
            if longest is not None:
                length_mm = self.bench.total_length_mm(lengths_mm, lens_thickness_mm)
                broken = broken | (length_mm > longest * (1.0 + TOO_LONG))
            if self.space is not None and reaches_mm is not None:
                free_mm = self.space.longest_mm(lengths_mm, *reaches_mm.T)
                broken = broken | (free_mm < self.space.nearly_mm)
        quality = np.where(broken, BREAKS_A_LIMIT * quality, quality)
        is_known = np.isfinite(quality) & np.isfinite(move_mm)
        return np.where(is_known, quality, math.inf), np.where(is_known, move_mm, 0.0)


# ---------------------------------------------------------------------------- rays and faces


@dataclass(frozen=True, eq=False)
class _Rays:
    """Rays by design, field and place in the pupil: where they are, and their direction cosines."""

    x: np.ndarray
    y: np.ndarray
    along_x: np.ndarray
    along_y: np.ndarray
    along_z: np.ndarray

    def moved(self, step_mm: np.ndarray) -> _Rays:
        """The rays so far (mm) along their way."""
        x, y = self.x + step_mm * self.along_x, self.y + step_mm * self.along_y
        return _Rays(x, y, self.along_x, self.along_y, self.along_z)


# A piece of glass between two faces: its element, the number of the face behind it and of all of the
# element's faces, and the mean squares of the light at both faces and of the two together.
_Piece = tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True, eq=False)
class _Traced:
    """Some designs traced: the rays on the image plane, how far each field reaches over each
    element's rim (a share of its radius, by element, design and field; below 0 inside it), and which
    designs have a focus inside glass that may have none."""

    rays: _Rays
    over_rims: np.ndarray
    focus_in_glass: np.ndarray


def _meet(rays: _Rays, faces: _Faces, face: int) -> tuple[_Rays, np.ndarray, np.ndarray]:
    """Take rays from the plane of a face's vertex to the face.

    Returns the rays there, the face's slope over the height (which gives its normal), and how far
    behind the vertex they are (mm).
    """
    curvature = faces.curvature[:, face, None, None]
    shape = 1.0 + faces.conic[:, face, None, None]
    x, y, along_x, along_y, along_z = (
        rays.x, rays.y, rays.along_x, rays.along_y, rays.along_z,
    )  # fmt: skip
    second = curvature * (along_x**2 + along_y**2 + shape * along_z**2)
    first = along_z - curvature * (x * along_x + y * along_y)
    none = curvature * (x**2 + y**2)
    step = none / (first + np.sqrt(first**2 - second * none))
    terms = faces.terms[:, face]
    is_asphere = bool(terms.any())
    for _again in range(NEWTON_STEPS if is_asphere else 0):
        sag_mm, bend = _sag(x + step * along_x, y + step * along_y, curvature, shape, terms)
        way = (x + step * along_x) * along_x + (y + step * along_y) * along_y
        step = step - (step * along_z - sag_mm) / (along_z - bend * way)
    met = rays.moved(step)
    _sag_mm, bend = _sag(met.x, met.y, curvature, shape, terms if is_asphere else None)
    return met, bend, step * along_z


def _sag(
    x: np.ndarray, y: np.ndarray, curvature: np.ndarray, shape: np.ndarray, terms: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """A face's sag at some points (mm), and its slope over the height there."""
    square = x**2 + y**2
    root = np.sqrt(1.0 - shape * curvature**2 * square)
    sag_mm, bend = curvature * square / (1.0 + root), curvature / root
    if terms is not None:
        power = np.ones_like(square)
        for number in range(terms.shape[1]):
            each = terms[:, number, None, None]
            bend = bend + 2.0 * (number + 1) * each * power
            power = power * square
            sag_mm = sag_mm + each * power
    return sag_mm, bend


def _refracted(rays: _Rays, bend: np.ndarray, ratio: np.ndarray) -> _Rays:
    """Rays behind a face, given the refractive index in front of it over that behind."""
    length = np.sqrt(1.0 + bend**2 * (rays.x**2 + rays.y**2))
    across_x, across_y, across_z = -bend * rays.x / length, -bend * rays.y / length, 1.0 / length
    in_front = across_x * rays.along_x + across_y * rays.along_y + across_z * rays.along_z
    behind = np.sqrt(1.0 - ratio**2 * (1.0 - in_front**2))
    turn = behind - ratio * in_front
    return _Rays(
        rays.x,
        rays.y,
        ratio * rays.along_x + turn * across_x,
        ratio * rays.along_y + turn * across_y,
        ratio * rays.along_z + turn * across_z,
    )
