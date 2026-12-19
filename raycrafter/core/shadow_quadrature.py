"""A spot's measuring rays laid out over the part of the pupil that rims and obstructions leave
lit (#410, #412).

A spot's numbers (centroid, RMS radius, focus) are sums over the Gauss-Legendre rings of
``spot_pupil``, which are exact for a whole round pupil. Where something cuts the light, the
edge of the light falls between two of those rings, and a ring counts whole or not at all: on
the Newtonian telescope (200 mm F/5, obstructed 23 %) the innermost ring fell in the shadow
and the RMS spot at 0.25 degrees read 0.8 % low (#410). A beam cut at a rim was refitted
instead (``pupil_fit``), whose ellipse about the light is placed to about 0.5 % of its
radius: the RMS spot of a parabolic mirror whose rim clips a sliver of the beam read 0.7 %
low, and that of a beam cut by a fold mirror's edge 1.2 % high (#412).

So the measuring rays are laid out over the lit part of the pupil itself (``shadow_rays``):

- A fixed grid of rays (``grid_pupil``: ``GRID_RINGS`` Gauss-Legendre rings in r^2 on each of
  ``SPOKES`` spokes) is traced with every rim and obstruction seen through
  (``apertures_seen_through``), and where each ray crosses each of them is kept
  (``GridTrace``). Where a grid ray cannot be traced (it misses a lens surface beyond the
  lens's rim), the grid is traced again over the disc of the pupil that it can be
  (``complete_grids``); the light must then lie inside that disc.
- Where a ray from any other point of the pupil crosses them is interpolated through the
  grid: along each diameter (a spoke and the one opposite) by the polynomial through its grid
  rays in the signed radius, then round the pupil by the trigonometric polynomial through the
  spokes. Rays are smooth in the pupil, so both are close. Along a spoke, which is searched
  for edges at many points, that is done only at ``ALONG_NODES`` Chebyshev points, and from
  those to the others by the polynomial through them: it is cheaper, and as close.
- Spokes are drawn from the middle of the light. Along each, the edges of the light (each rim,
  the body of each obstruction, the pupil's own rim) are found by bisection, and each lit
  stretch gets ``RINGS`` Gauss-Legendre points in the square of the distance: exact, as on a
  whole pupil, for an integrand smooth in the light.
- Round the middle, the integral over the spokes is smooth in the angle except where the edge
  that ends a stretch changes from one rim to another (a corner of the light) or a stretch
  appears. Those angles are found by bisection, and between them the spokes are at
  Gauss-Legendre angles; with no corner, at ``SPOKES`` equal steps (exact for a smooth
  periodic integrand).
- Those points are then traced, with every rim and obstruction seen through (they lie in the
  light, or in a vane's shadow): where their rays meet the image, and their slopes there, are
  not interpolated. Rays beyond a rim can go far astray (past the edge of a strong asphere,
  say), and a polynomial through grid rays that do is far off inside the light too: on a
  beam a lens rim cut by 9 %, up to 1.2 mm on a spot of 0.32 mm RMS, which read 25 % large
  (#430). Where the edges are, only the crossings tell, and the rims are met before rays can
  go astray.
- Spider vanes are thin strips, which the spokes would hit or miss by chance, or cross
  slantwise between two of their points (#414). So the stretches leave them in, and each vane
  is integrated on its own, along lines down its length, with points whose shares are negative:
  they take its shadow off (``_Light.vane_points``).

The traced spot's drawn rays check this: as many must get through as the interpolation says,
give or take those near an edge. Where they do not (something stops light that is not a rim
or an obstruction, such as total internal reflection), or the grid cannot be traced over the
light, there are no such rays, and the spot is measured by the pattern fitted to the light, as
before #412 (``analysis.refit_sparse_spots``; ``SpotResult.measured_by`` says which).

It has no Qt code.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from optiland.optic import Optic
from optiland.physical_apertures import BaseAperture
from optiland.rays import RealRays

from raycrafter.core import obstructions
from raycrafter.core.beam_profile import ray_weights, root_of_mean_square, weighted_mean
from raycrafter.core.optic_builder import RIM_TOLERANCE_MM, ObstructionAperture
from raycrafter.core.pupil_grid_map import (
    ALONG_NODES,
    GRID_RINGS,
    SPOKES,
    chebyshev_basis,
    chebyshev_nodes,
    spoke_angles,
    unit_nodes,
    values_along_spokes,
    values_at,
    values_on_spokes,
)
from raycrafter.core.ray_launch import (
    AimMemory,
    join_rays,
    launch_fields_reporting,
    transmitted,
)
from raycrafter.core.state import AnyField, OpticalState, PlacedObstruction

if TYPE_CHECKING:  # ``analysis`` imports this module
    from raycrafter.core.analysis import SpotResult

RINGS = 6  # Gauss-Legendre points (in r^2) along each lit stretch of a spoke
EDGE_SAMPLES = 65  # points along each spoke at which the edges of the light are looked for
EDGE_HALVINGS = 10  # bisections that then place each edge (to 1.5e-5 of the spoke's length)
CORNER_HALVINGS = 8  # bisections that place each corner (to 0.04 degrees)
CORNER_SPOKES = 3  # the fewest Gauss-Legendre spokes between two corners
VANE_LINES = 4  # Gauss-Legendre lines across each vane's width (``_Light.vane_points``)
NEWTON_STEPS = 8  # at most, to find the pupil point whose ray meets a point of a vane
NEWTON_TOLERANCE = 1e-10  # the last Newton step must be shorter than this (grid radii)
FINITE_STEP = 1e-6  # grid radii: the step for the slopes of where rays cross a surface
DISC_OUTLINE = 4 * SPOKES  # points round the grid's disc, carried onto each vaned surface
# A drawn ray this near an edge of the light (in pupil radii) may fall either side of it.
# Not 0.01: a drawn ray of the wide-bar designs (#423) lies 0.0101 from an edge, so the check
# flipped with the last digits of the arithmetic (it failed on Linux, #441).
NEAR_EDGE = 0.02
# The spokes start at the middle of the light, not of the pupil, if those are this far apart
# (in pupil radii).
OFF_MIDDLE = 0.05
LIT_PUPIL = "lit pupil"  # ``SpotResult.measured_by`` of a spot measured by these rays
# ``_moments_are_light``: how far below zero the smallest eigenvalue of the rays' weighted
# covariance of position and slope may fall, each scaled by its spread over |weights|, and
# below which spreads are rounding (mm for positions; slopes are tangents).
MOMENT_TOLERANCE = 1e-6
ROUNDING_POSITION_MM, ROUNDING_SLOPE = 1e-9, 1e-12

# What stops the light at a point (``_Light.stopper``): the number of a crossing, or these.
_LIT = -1  # nothing
_DISC = -2  # the rim of the disc the grid covers (the pupil's own, unless it is smaller)
_MIDDLE = -3  # not an edge: a stretch that starts at the middle of the spokes


@dataclass(frozen=True)
class Crossing:
    """Where each ray of a trace crossed one rim or obstruction: x and y (mm) in the
    surface's own coordinates, as its ``aperture`` tests them."""

    aperture: BaseAperture
    x: np.ndarray
    y: np.ndarray

    @property
    def is_obstruction(self) -> bool:
        """True for an obstruction (#374), False for a rim (an opening)."""
        return isinstance(self.aperture, ObstructionAperture)


@dataclass(frozen=True)
class GridTrace:
    """One field's grid rays (``grid_pupil``, times ``radius``), traced with every rim and
    obstruction seen through: where each crosses each rim and obstruction (``crossings``, in
    the order of the trace). ``through`` marks those that got through: another may have
    missed a surface, or been stopped by something else."""

    crossings: tuple[Crossing, ...]
    through: np.ndarray
    radius: float = 1.0  # of the disc of the pupil the grid covers

    @property
    def complete(self) -> bool:
        """True if every grid ray got through."""
        return bool(self.through.all())


@dataclass(frozen=True)
class ShadowRays:
    """The measuring rays of one field over the lit part of its pupil: their normalised pupil
    coordinates, the share of the pupil's area each stands for (adding up to the lit share;
    negative for those that take the vanes' shadows off), and where each meets the image (mm)
    and its slopes (dx/dz, dy/dz) there.
    ``cut_by_rims`` is True if a rim cuts the light, not only obstructions."""

    pupil_x: np.ndarray
    pupil_y: np.ndarray
    share: np.ndarray
    position_x: np.ndarray
    position_y: np.ndarray
    slope_x: np.ndarray
    slope_y: np.ndarray
    cut_by_rims: bool


@lru_cache(maxsize=1)
def grid_pupil() -> tuple[np.ndarray, np.ndarray]:
    """The traced grid's normalised pupil points: spoke by spoke, ``GRID_RINGS`` from the
    middle out on each. Spoke s + SPOKES / 2 is opposite spoke s."""
    radius = np.sqrt(unit_nodes(GRID_RINGS))
    angle = spoke_angles()
    x = (np.cos(angle)[:, None] * radius[None, :]).ravel()
    y = (np.sin(angle)[:, None] * radius[None, :]).ravel()
    x.flags.writeable = False
    y.flags.writeable = False
    return x, y


@contextlib.contextmanager
def apertures_seen_through(optic: Optic) -> Iterator[list[Crossing]]:
    """Within this block no rim or obstruction of ``optic`` stops a ray; each instead keeps
    where the rays of every trace crossed it (the list given, in the order they were met).

    Optiland stops a ray by its surface's ``aperture.clip``, once the ray has met the surface,
    in the surface's own coordinates; that method is replaced on each aperture for the block.
    The aperture itself stays on its surface, so that the meeting points are those of an
    ordinary trace (Optiland prefers a root of the surface's equation inside the aperture).
    """
    crossings: list[Crossing] = []
    apertures = {
        id(surface.aperture): surface.aperture
        for surface in optic.surfaces.surfaces
        if surface.aperture is not None
    }

    def recorder(aperture: BaseAperture) -> Callable[[RealRays], None]:
        def record(rays: RealRays) -> None:
            x, y = np.array(rays.x, dtype=float), np.array(rays.y, dtype=float)
            crossings.append(Crossing(aperture, x, y))

        return record

    for aperture in apertures.values():
        aperture.clip = recorder(aperture)  # on the instance, over the class's method
    try:
        yield crossings
    finally:
        for aperture in apertures.values():
            del aperture.clip


def grid_traces(
    rays: RealRays, crossings: list[Crossing], first: int, count: int, radius: float = 1.0
) -> list[GridTrace]:
    """The ``GridTrace`` of each of ``count`` fields from a trace within
    ``apertures_seen_through`` (its ``rays`` and ``crossings``) whose rays from ``first`` on
    are the fields' grids (times ``radius``), one after the other."""
    size = grid_pupil()[0].size
    through = transmitted(rays)
    traces = []
    for number in range(count):
        grid = slice(first + number * size, first + (number + 1) * size)
        crossed = tuple(
            Crossing(crossing.aperture, crossing.x[grid], crossing.y[grid])
            for crossing in crossings
        )
        traces.append(GridTrace(crossed, through[grid], radius))
    return traces


def stopped_by_rims(crossings: list[Crossing], count: int) -> np.ndarray:
    """For each of the first ``count`` rays of a trace within ``apertures_seen_through``,
    whether a rim would have stopped it, as Optiland's own ``clip`` would have found.
    Obstructions, which reference rays see through, are left out."""
    stopped = np.zeros(count, dtype=bool)
    for crossing in crossings:
        if not crossing.is_obstruction:
            inside = crossing.aperture.contains(crossing.x[:count], crossing.y[:count])
            stopped |= ~np.asarray(inside, dtype=bool)
    return stopped


def trace_grids(
    state: OpticalState,
    optic: Optic,
    lights: list[AnyField],
    radius: float = 1.0,
    memory: AimMemory | None = None,
) -> list[GridTrace]:
    """The ``GridTrace`` of each light, over the disc of ``radius`` of its pupil, from one
    trace of all their grids. It overwrites what ``optic`` holds of its last trace.
    ``memory`` speeds up aiming the fields at the stop (``ray_launch.AimMemory``)."""
    grid_x, grid_y = grid_pupil()
    bundles, _unaimable = launch_fields_reporting(
        state, lights, optic, radius * grid_x, radius * grid_y, memory
    )
    rays = join_rays(bundles)
    with apertures_seen_through(optic) as crossings:
        optic.surfaces.trace(rays)
    return grid_traces(rays, crossings, 0, len(lights), radius)


def complete_grids(
    state: OpticalState,
    optic: Optic,
    lights: list[AnyField],
    grids: Sequence[GridTrace | None],
    memory: AimMemory | None = None,
) -> list[GridTrace | None]:
    """The ``grids``, each one with a ray that did not get through traced again over the
    disc of the pupil inside its rings that all did (``GridTrace.radius``); None for one with
    a ray of its innermost ring that did not. It overwrites what ``optic`` holds of its last
    trace. ``memory``: as for ``trace_grids``."""
    ring_radii = np.sqrt(unit_nodes(GRID_RINGS))
    completed = list(grids)
    for number, (light, grid) in enumerate(zip(lights, grids, strict=True)):
        if grid is None or grid.complete:
            continue
        rings_through = grid.through.reshape(SPOKES, GRID_RINGS).all(axis=0)
        whole_rings = int(np.argmin(rings_through))  # the rings from the middle that all did
        if whole_rings == 0:
            completed[number] = None
            continue
        radius = grid.radius * float(ring_radii[whole_rings - 1])
        completed[number] = trace_grids(state, optic, [light], radius, memory)[0]
    return completed


def shadow_rays(
    state: OpticalState,
    optic: Optic,
    light_field: AnyField,
    grid: GridTrace,
    drawn_x: np.ndarray,
    drawn_y: np.ndarray,
    drawn_through: int,
    memory: AimMemory | None = None,
) -> ShadowRays | None:
    """The ``ShadowRays`` of ``light_field`` (module docstring), laid out from its ``grid`` and
    then traced. ``drawn_x`` and ``drawn_y`` are the pupil points of its spot's drawn rays, of
    which ``drawn_through`` got through. It overwrites what ``optic`` holds of its last trace;
    ``memory`` speeds up aiming the field at the stop (``ray_launch.AimMemory``).

    None if they cannot be laid out: a grid ray did not get through, the light reaches the
    rim of a grid smaller than the pupil, no light was found, the drawn rays disagree, or one
    of the rays laid out misses a surface.
    """
    if not grid.complete:
        return None
    light = _Light(grid)
    # First along the grid's own spokes from the middle of the pupil: which rims and
    # obstructions cut the light, and where its middle is. The measuring spokes start at the
    # middle of the pupil, unless that is far from the middle of the light (it may then be
    # close to an edge, or dark).
    first, grid_spokes = light.stretches_on_grid_spokes()
    if first is None:
        return None
    x, y, share = _stretch_points(np.zeros(2), spoke_angles(), _equal_steps(SPOKES), first)
    centre = np.array([weighted_mean(x, share), weighted_mean(y, share)])
    if np.hypot(*centre) < OFF_MIDDLE:
        centre = np.zeros(2)
        angles, angle_weights, stretches = light.spokes_round(centre, grid_spokes)
    else:
        angles, angle_weights, stretches = light.spokes_round(centre)
    if stretches is None:
        return None
    if grid.radius < 1.0 and (stretches.end_by == _DISC).any():
        return None  # the light goes on beyond the disc that the grid covers
    x, y, share = _stretch_points(centre, angles, angle_weights, stretches)
    vanes = light.vane_points()
    if vanes is None:
        return None
    x, y, share = (np.concatenate(pair) for pair in zip((x, y, share), vanes, strict=True))
    if not light.agrees_with_drawn(drawn_x / grid.radius, drawn_y / grid.radius, drawn_through):
        return None
    pupil_x, pupil_y = grid.radius * x, grid.radius * y
    traced = _traced_at(state, optic, light_field, pupil_x, pupil_y, _without_solutions(memory))
    if traced is None:
        return None
    image_x, image_y, direction_x, direction_y, direction_z = traced
    return ShadowRays(
        pupil_x=pupil_x,
        pupil_y=pupil_y,
        share=grid.radius**2 * share,
        position_x=image_x,
        position_y=image_y,
        slope_x=direction_x / direction_z,
        slope_y=direction_y / direction_z,
        cut_by_rims=grid.radius < 1.0
        or any(not crossing.is_obstruction for crossing in light.cutting),
    )


def _traced_at(
    state: OpticalState,
    optic: Optic,
    light_field: AnyField,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    memory: AimMemory | None,
) -> np.ndarray | None:
    """Where the rays of ``light_field`` from these pupil points meet the image (x and y in mm),
    and their direction cosines L, M and N there, by rows; traced with every rim and obstruction
    seen through, as they lie in the light or in a vane's shadow. None if one misses a
    surface."""
    bundles, _unaimable = launch_fields_reporting(
        state, [light_field], optic, pupil_x, pupil_y, memory
    )
    rays = join_rays(bundles)
    with apertures_seen_through(optic):
        optic.surfaces.trace(rays)
    if not transmitted(rays).all():
        return None
    return np.array([np.asarray(getattr(rays, name), dtype=float) for name in "xyLMN"])


def _without_solutions(memory: AimMemory | None) -> AimMemory | None:
    """``memory``'s aiming maps and chief rays, without its last solutions: the rays laid out
    differ from one redraw to the next, so a solution kept for them would never be used again,
    and keyed by their number it could push out one that would (#434 review)."""
    if memory is None:
        return None
    borrowed = AimMemory()
    borrowed.maps = memory.maps
    borrowed.chief_rays = memory.chief_rays
    return borrowed


def measured_spot(
    state: OpticalState, light: AnyField, spot: SpotResult, shadow: ShadowRays
) -> SpotResult | None:
    """The ``light``'s spot with its measuring rays replaced by those of ``shadow``, each
    counting by its brightness times its share (as ``spot_pupil.SpotPupil.weights``); its drawn
    rays stay. None if they carry no light, the spot has none, or their weighted moments are
    not those of any light (``_moments_are_light``): the caller then measures it as with no
    shadow rays."""
    weights = ray_weights(state, light, shadow.pupil_x, shadow.pupil_y) * shadow.share
    if not weights.any() or not spot.has_light:
        return None
    moments = (shadow.position_x, shadow.position_y, shadow.slope_x, shadow.slope_y)
    if not _moments_are_light(*moments, weights):
        return None
    drawn_count = int(spot.drawn.sum())
    position_x = np.concatenate([spot.drawn_position_x, shadow.position_x])
    position_y = np.concatenate([spot.drawn_position_y, shadow.position_y])
    all_weights = np.concatenate([np.zeros(drawn_count), weights])
    centroid_x = weighted_mean(position_x, all_weights)
    centroid_y = weighted_mean(position_y, all_weights)
    squared = (position_x - centroid_x) ** 2 + (position_y - centroid_y) ** 2
    return replace(
        spot,
        x=spot.drawn_position_x - centroid_x,
        y=spot.drawn_position_y - centroid_y,
        rms_radius=float(root_of_mean_square(weighted_mean(squared, all_weights))),
        centroid_y=float(centroid_y),
        position_x=position_x,
        position_y=position_y,
        slope_x=np.concatenate([spot.slope_x[spot.drawn], shadow.slope_x]),
        slope_y=np.concatenate([spot.slope_y[spot.drawn], shadow.slope_y]),
        weight=all_weights,
        drawn=np.arange(position_x.size) < drawn_count,
        measured_by=LIT_PUPIL,
    )


def _moments_are_light(
    position_x: np.ndarray,
    position_y: np.ndarray,
    slope_x: np.ndarray,
    slope_y: np.ndarray,
    weights: np.ndarray,
) -> bool:
    """True if the rays' weighted moments could be those of light: a positive total, and for
    x and for y a covariance of position and slope with no negative eigenvalue (beyond
    rounding, ``MOMENT_TOLERANCE``).

    The vanes are taken off with negative weights (#414), so a wrong share can make a mean
    square negative. Wide vanes do that (a bar leaving a cap of the pupil open: the shares
    summed to 0.0553 of the pupil for 0.0599 lit, and mean squares down to -216 mm^2), and
    the RMS was NaN or raised (#423 review). A covariance with no negative eigenvalue makes
    every mean square after it non-negative: the RMS at any plane along a flat image
    (position + slope t), and across wavelengths (``polychromatic``). Each entry is scaled by
    the spreads over |weights| (with a floor at rounding), so the test does not depend on units;
    for a point spot those spreads are rounding, and the floor keeps its noise from failing it.
    """
    if not np.sum(weights) > 0.0:
        return False
    floors = np.array([ROUNDING_POSITION_MM, ROUNDING_SLOPE]) ** 2
    for position, slope in ((position_x, slope_x), (position_y, slope_y)):
        values = np.vstack([position, slope])
        signed = _weighted_covariance(values, weights)
        spread = np.sqrt(np.diag(_weighted_covariance(values, np.abs(weights))) + floors)
        scaled = signed / np.outer(spread, spread)
        if not np.all(np.isfinite(scaled)):
            return False
        if np.linalg.eigvalsh(scaled)[0] < -MOMENT_TOLERANCE:
            return False
    return True


def _weighted_covariance(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """The covariance of ``values`` (rows: quantities, columns: rays) with each ray counted
    by its weight, about the weighted means."""
    share = weights / np.sum(weights)
    from_mean = values - (values @ share)[:, None]
    return (from_mean * share) @ from_mean.T


# ------------------------------------------------------------------------ finding the light


@dataclass(frozen=True)
class _Stretches:
    """Lit stretches of spokes: the spoke of each (an index into the spokes' angles), its
    start and end (distances from the spokes' middle, in grid radii), and what stops the light
    before its start and after its end (``_Light.stopper``'s numbers, or ``_MIDDLE``)."""

    spoke: np.ndarray
    start: np.ndarray
    end: np.ndarray
    start_by: np.ndarray
    end_by: np.ndarray


@dataclass(frozen=True)
class _Spokes:
    """Spokes from ``centre`` at ``angles`` to the grid's rim (``length`` away), sampled at
    ``EDGE_SAMPLES`` points: ``stopper`` at each, (spokes, samples). ``nodes``: where points
    along them cross each rim and obstruction of ``_Light.cutting`` at the Chebyshev points
    of ``_Light._sampled``, (2 x crossings, spokes, points); None for the grid's own spokes."""

    centre: np.ndarray
    angles: np.ndarray
    length: np.ndarray
    stopper: np.ndarray
    nodes: np.ndarray | None


class _Light:
    """Where the light of one field gets through, from its ``GridTrace``. Points are in grid
    radii: pupil coordinates over ``GridTrace.radius``."""

    def __init__(self, grid: GridTrace) -> None:
        self.grid = grid
        # Only the rims and obstruction bodies that stop some point of the grid's spokes are
        # tested after the first look along them (``stretches_on_grid_spokes``).
        self.cutting = grid.crossings

    def stopper(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """What stops the light at each point: ``_LIT`` for nothing, ``_DISC`` outside the
        grid's disc, else the number (in ``cutting``) of the first rim or obstruction body
        that does."""
        positions = values_at(_crossing_values(self.cutting), x, y)
        return self._first_stopper(positions, np.hypot(x, y) > 1.0 + 1e-12)

    def _first_stopper(self, positions: np.ndarray, outside: np.ndarray | bool) -> np.ndarray:
        """``stopper`` from the points' ``positions`` at every crossing of ``cutting`` (the
        x and y of each in turn, by rows) and whether each is ``outside`` the disc."""
        stopper = np.where(outside, _DISC, np.full(positions.shape[1:], _LIT))
        for number in reversed(range(len(self.cutting))):  # the first one that stops it wins
            x, y = positions[2 * number], positions[2 * number + 1]
            stopped = ~_lets_through(self.cutting[number], x, y, with_vanes=False)
            stopper = np.where(stopped & (stopper != _DISC), number, stopper)
        return stopper

    def stretches_on_grid_spokes(self) -> tuple[_Stretches | None, _Spokes]:
        """The lit stretches of the grid's spokes from the middle of the pupil (None if none
        is lit), and those spokes as sampled. Here every rim and obstruction is tested, and
        those that stop no point are left out of ``cutting`` from now on."""
        radii = np.linspace(0.0, 1.0, EDGE_SAMPLES)
        positions = values_on_spokes(_crossing_values(self.cutting), radii)
        stops = [
            ~_lets_through(crossing, positions[2 * n], positions[2 * n + 1], with_vanes=False)
            for n, crossing in enumerate(self.cutting)
        ]
        kept = [number for number, stopped in enumerate(stops) if stopped.any()]
        self.cutting = tuple(self.cutting[number] for number in kept)
        stopper = np.full((SPOKES, EDGE_SAMPLES), _LIT)
        for new_number, number in reversed(list(enumerate(kept))):
            stopper = np.where(stops[number], new_number, stopper)
        spokes = _Spokes(np.zeros(2), spoke_angles(), np.ones(SPOKES), stopper, None)
        return self._stretches(spokes), spokes

    def spokes_round(
        self, centre: np.ndarray, spokes: _Spokes | None = None
    ) -> tuple[np.ndarray, np.ndarray, _Stretches | None]:
        """Spokes round ``centre``: their angles and weights (adding up to 2 pi) and their lit
        stretches (None if none is lit). ``SPOKES`` equal steps at ``spoke_angles``, or with
        corners of the light (module docstring) Gauss-Legendre angles between them.
        ``spokes``: those equal steps as sampled, if they have been."""
        if spokes is None:
            spokes = self._sampled(centre, spoke_angles())
        corners = self._corners(spokes)
        if corners.size == 0:
            return spokes.angles, _equal_steps(SPOKES), self._stretches(spokes)
        # Between each corner and the next (round the circle), Gauss-Legendre angles.
        spans = np.append(corners[1:], corners[0] + 2.0 * np.pi) - corners
        all_angles, all_weights = [], []
        for start, span in zip(corners, spans, strict=True):
            count = max(CORNER_SPOKES, int(np.ceil(SPOKES * span / (2.0 * np.pi))))
            nodes, weights = np.polynomial.legendre.leggauss(count)
            all_angles.append(start + span * (nodes + 1.0) / 2.0)
            all_weights.append(span * weights / 2.0)
        angles, weights = np.concatenate(all_angles), np.concatenate(all_weights)
        return angles, weights, self._stretches(self._sampled(centre, angles))

    def _corners(self, spokes: _Spokes) -> np.ndarray:
        """The angles, sorted, at which what bounds the light along the spokes changes (a corner
        of the light, or a stretch that appears): one between each two neighbouring ``spokes``
        where it does, placed by bisection."""
        angles = spokes.angles
        signatures = _signatures(spokes.stopper)
        after = np.roll(np.arange(angles.size), -1)
        changes = np.flatnonzero(~_same_rows(signatures, signatures[after]))
        if changes.size == 0:
            return np.empty(0)
        low = angles[changes]
        high = np.where(after[changes] == 0, angles[0] + 2.0 * np.pi, angles[after[changes]])
        low_signatures = signatures[changes]
        for _ in range(CORNER_HALVINGS):
            middle = 0.5 * (low + high)
            same = _same_rows(
                _signatures(self._sampled(spokes.centre, middle).stopper), low_signatures
            )
            low, high = np.where(same, middle, low), np.where(same, high, middle)
        return np.sort(np.mod(0.5 * (low + high), 2.0 * np.pi))

    def _sampled(self, centre: np.ndarray, angles: np.ndarray) -> _Spokes:
        """Spokes from ``centre`` at ``angles`` to the grid's rim, sampled.

        Where each crosses the rims and obstructions is interpolated through the grid only at
        ``ALONG_NODES`` Chebyshev points along it, and from those to every other point along
        it (``_Spokes.positions``): along a line through the pupil it is that smooth."""
        length = _spoke_lengths(centre, angles)
        distance = length[:, None] * chebyshev_nodes()[None, :]
        x = centre[0] + distance * np.cos(angles)[:, None]
        y = centre[1] + distance * np.sin(angles)[:, None]
        nodes = values_at(_crossing_values(self.cutting), x.ravel(), y.ravel())
        nodes = nodes.reshape(-1, angles.size, ALONG_NODES)
        samples = nodes @ chebyshev_basis(np.linspace(0.0, 1.0, EDGE_SAMPLES)).T
        return _Spokes(centre, angles, length, self._first_stopper(samples, False), nodes)

    def _stopper_along(self, spokes: _Spokes, spoke: np.ndarray, distance: np.ndarray):
        """``stopper`` at ``distance`` along each ``spoke`` (index) of ``spokes``."""
        if spokes.nodes is None:  # the grid's own spokes: along the diameter alone
            positions = values_along_spokes(_crossing_values(self.cutting), spoke, distance)
            return self._first_stopper(positions, distance > 1.0 + 1e-12)
        basis = chebyshev_basis(distance / spokes.length[spoke])
        positions = np.einsum("pm,qpm->qp", basis, spokes.nodes[:, spoke, :])
        return self._first_stopper(positions, False)

    def _stretches(self, spokes: _Spokes) -> _Stretches | None:
        """The lit stretches of the sampled ``spokes``; None if none is lit. Each edge between
        two samples is placed by ``EDGE_HALVINGS`` bisections."""
        stopper, length = spokes.stopper, spokes.length
        lit = stopper == _LIT
        if not lit.any():
            return None
        steps = _sample_steps(length)
        spoke, index = np.nonzero(lit[:, :-1] != lit[:, 1:])
        starts_lit = lit[spoke, index]
        lit_side = np.where(starts_lit, steps[spoke, index], steps[spoke, index + 1])
        dark_side = np.where(starts_lit, steps[spoke, index + 1], steps[spoke, index])
        for _ in range(EDGE_HALVINGS):
            middle = 0.5 * (lit_side + dark_side)
            middle_lit = self._stopper_along(spokes, spoke, middle) == _LIT
            lit_side = np.where(middle_lit, middle, lit_side)
            dark_side = np.where(middle_lit, dark_side, middle)
        # What stops the light beyond each edge: as at the sample on its dark side.
        edge_by = np.where(starts_lit, stopper[spoke, index + 1], stopper[spoke, index])

        # Sorted along each spoke, its edges (with its start and end where lit) pair into
        # stretches.
        starting, ending = np.flatnonzero(lit[:, 0]), np.flatnonzero(lit[:, -1])
        edge_spoke = np.concatenate([starting, spoke, ending])
        edge_at = np.concatenate(
            [np.zeros(starting.size), 0.5 * (lit_side + dark_side), length[ending]]
        )
        edge_by = np.concatenate(
            [np.full(starting.size, _MIDDLE), edge_by, np.full(ending.size, _DISC)]
        )
        order = np.lexsort((edge_at, edge_spoke))
        edge_spoke, edge_at, edge_by = edge_spoke[order], edge_at[order], edge_by[order]
        return _Stretches(
            spoke=edge_spoke[::2],
            start=edge_at[::2],
            end=edge_at[1::2],
            start_by=edge_by[::2],
            end_by=edge_by[1::2],
        )

    def vane_points(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Points that take the spider vanes' shadows off the light: their x and y (grid radii)
        and their shares, which are negative. None if the pupil points whose rays meet a vane
        cannot be found (``_pupil_points``).

        A vane is a thin strip on its obstruction's surface, which spokes would cross slantwise
        or run along by chance (#414). So it is integrated in its own coordinates: along it (s,
        from its body's centre) and across it (q). Each of ``VANE_LINES`` Gauss-Legendre lines
        across its width is followed from where it enters the grid's disc to where it leaves
        it (``_vane_line_ends``). Where on the pupil the rays that meet it come from is found at
        ``ALONG_NODES`` Chebyshev points along it (``_pupil_points``), and between those by the
        polynomial through them. Along each line, the stretches that would be lit but for the
        vane are found as on the spokes (samples, then bisection): inside the disc, let through
        by every rim and body, and on no vane counted before it (where vanes overlap, their
        shadow is taken off once). Each such stretch gets ``RINGS`` Gauss-Legendre points, each
        standing for the area ds dq over the determinant of the map from pupil to surface."""
        vaned = tuple(
            crossing
            for crossing in self.grid.crossings
            if crossing.is_obstruction and crossing.aperture.obstruction.has_vanes
        )
        if not vaned:
            return np.empty(0), np.empty(0), np.empty(0)
        maps = _crossing_values(vaned)
        lines = _VaneLines.of_vanes(vaned)
        start, end = _vane_line_ends(lines, maps)
        in_disc = end > start
        if not in_disc.any():
            return np.empty(0), np.empty(0), np.empty(0)
        lines, start, end = lines.subset(in_disc), start[in_disc], end[in_disc]

        # The pupil points at the Chebyshev points along each line: (2, lines, nodes).
        along = start[:, None] + (end - start)[:, None] * chebyshev_nodes()[None, :]
        target_x, target_y = lines.point(along)
        found = _pupil_points(maps, np.repeat(lines.crossing, ALONG_NODES), target_x, target_y)
        if found is None:
            return None
        nodes = np.stack(found).reshape(2, lines.crossing.size, ALONG_NODES)
        # Where those cross every rim and obstruction, and between them by the polynomial
        # through them, as along a spoke (``_sampled``).
        rows = np.vstack([_crossing_values(self.cutting), maps])
        node_values = values_at(rows, *found).reshape(-1, lines.crossing.size, ALONG_NODES)

        def lit(line: np.ndarray, at: np.ndarray) -> np.ndarray:
            """Whether the light would get through at ``at`` (0 to 1 from start to end) along
            each ``line`` (index) but for this vane."""
            basis = chebyshev_basis(at)
            x, y = np.einsum("pk,cpk->cp", basis, nodes[:, line, :])
            values = np.einsum("pk,cpk->cp", basis, node_values[:, line, :])
            return self._lit_beside_vanes(vaned, lines.vane[line], x, y, values)

        steps = np.linspace(0.0, 1.0, EDGE_SAMPLES)
        count = lines.crossing.size
        sampled = lit(np.repeat(np.arange(count), EDGE_SAMPLES), np.tile(steps, count))
        sampled = sampled.reshape(count, EDGE_SAMPLES)
        line, index = np.nonzero(sampled[:, :-1] != sampled[:, 1:])
        starts_lit = sampled[line, index]
        lit_side = np.where(starts_lit, steps[index], steps[index + 1])
        dark_side = np.where(starts_lit, steps[index + 1], steps[index])
        for _ in range(EDGE_HALVINGS):
            middle = 0.5 * (lit_side + dark_side)
            middle_lit = lit(line, middle)
            lit_side = np.where(middle_lit, middle, lit_side)
            dark_side = np.where(middle_lit, dark_side, middle)
        # Sorted along each line, its edges (with its start and end where lit) pair up.
        starting, ending = np.flatnonzero(sampled[:, 0]), np.flatnonzero(sampled[:, -1])
        edge_line = np.concatenate([starting, line, ending])
        edge_at = np.concatenate(
            [np.zeros(starting.size), 0.5 * (lit_side + dark_side), np.ones(ending.size)]
        )
        order = np.lexsort((edge_at, edge_line))
        edge_line, edge_at = edge_line[order], edge_at[order]
        stretch_line, low, high = edge_line[::2], edge_at[::2], edge_at[1::2]

        # Gauss-Legendre along each stretch, in s (mm) times q's weight (mm), over the map's
        # determinant (mm^2 per grid radius^2): an area in grid radii^2, a share of pi.
        gauss_nodes, gauss_weights = np.polynomial.legendre.leggauss(RINGS)
        at = (low[:, None] + (high - low)[:, None] * (gauss_nodes[None, :] + 1.0) / 2.0).ravel()
        point_line = np.repeat(stretch_line, RINGS)
        x, y = np.einsum("pk,cpk->cp", chebyshev_basis(at), nodes[:, point_line, :])
        length_mm = (end - start)[point_line] * np.repeat(high - low, RINGS)
        area = length_mm * np.tile(gauss_weights, low.size) / 2.0 * lines.weight[point_line]
        determinant = _map_slopes(maps, lines.crossing[point_line], x, y)[2]
        return x, y, -area / np.abs(determinant) / np.pi

    def _lit_beside_vanes(
        self,
        vaned: tuple[Crossing, ...],
        vane: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        values: np.ndarray,
    ) -> np.ndarray:
        """Whether light at each point (x, y, grid radii) on vane number ``vane`` (counted over
        every vane of ``vaned`` in turn, as ``_VaneLines``) would get through but for that
        vane: inside the disc, let through by every rim and body of ``cutting``, and on no vane
        numbered before it. ``values``: where the points cross each of ``cutting``, then each
        of ``vaned`` (the x and y of each in turn, by rows)."""
        cut_rows = 2 * len(self.cutting)
        lit = self._first_stopper(values[:cut_rows], np.hypot(x, y) > 1.0 + 1e-12) == _LIT
        earlier = 0
        for number, crossing in enumerate(vaned):
            obstruction = crossing.aperture.obstruction
            half_width = _vane_half_width_mm(obstruction)
            x_from_centre = values[cut_rows + 2 * number] - obstruction.centre_x_mm
            y_from_centre = values[cut_rows + 2 * number + 1] - obstruction.centre_y_mm
            for angle in np.radians(obstructions.vane_angles_deg(obstruction)):
                along = x_from_centre * np.cos(angle) + y_from_centre * np.sin(angle)
                across = -x_from_centre * np.sin(angle) + y_from_centre * np.cos(angle)
                on_it = (along >= 0.0) & (np.abs(across) <= half_width)
                lit &= ~(on_it & (vane > earlier))
                earlier += 1
        return lit

    def agrees_with_drawn(self, drawn_x: np.ndarray, drawn_y: np.ndarray, through: int) -> bool:
        """Whether as many of the spot's drawn rays (at ``drawn_x``, ``drawn_y``, in grid
        radii) got through (``through``) as the interpolation says, give or take those within
        ``NEAR_EDGE`` of an edge of the light (a ray whose four neighbours that far off do not
        all agree with it). Something else that stops light, or a rim the spokes missed,
        makes them disagree."""
        offsets = np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        step = NEAR_EDGE / self.grid.radius
        x = (drawn_x[None, :] + step * offsets[:, 0, None]).ravel()
        y = (drawn_y[None, :] + step * offsets[:, 1, None]).ravel()
        checked = self.cutting + tuple(
            crossing
            for crossing in self.grid.crossings
            if crossing.is_obstruction and all(crossing is not cut for cut in self.cutting)
        )
        positions = values_at(_crossing_values(checked), x, y)
        lit = np.hypot(x, y) <= 1.0 + 1e-12
        for number, crossing in enumerate(checked):
            where_x, where_y = positions[2 * number], positions[2 * number + 1]
            lit &= _lets_through(crossing, where_x, where_y, with_vanes=True)
        # A neighbour outside the pupil says nothing: it counts as the drawn ray itself.
        beyond_pupil = np.hypot(x, y) * self.grid.radius > 1.0 + 1e-12
        lit = np.where(beyond_pupil, np.tile(lit[: drawn_x.size], len(offsets)), lit)
        lit = lit.reshape(len(offsets), drawn_x.size)
        return int(lit.all(axis=0).sum()) <= through <= int(lit.any(axis=0).sum())


def _lets_through(crossing: Crossing, x: np.ndarray, y: np.ndarray, with_vanes: bool) -> np.ndarray:
    """Whether light at (x, y) on a rim's or obstruction's surface gets past it: inside the
    rim, or outside the obstruction's body (and its vanes, ``with_vanes``)."""
    if crossing.is_obstruction and not with_vanes:
        obstruction = crossing.aperture.obstruction
        return ~obstructions.in_body(obstruction, x, y, shrink_mm=RIM_TOLERANCE_MM)
    return np.asarray(crossing.aperture.contains(x, y), dtype=bool)


@dataclass(frozen=True)
class _VaneLines:
    """Lines along the vanes, ``VANE_LINES`` Gauss-Legendre ones across each: the number of
    the vane (over every vane of the vaned crossings in turn) and of its crossing, the vane's
    start (its body's centre, mm) and direction (a unit vector), how far across it the line is
    (q, mm) and its Gauss-Legendre weight across (mm)."""

    vane: np.ndarray
    crossing: np.ndarray
    start_x: np.ndarray
    start_y: np.ndarray
    cos: np.ndarray
    sin: np.ndarray
    across: np.ndarray
    weight: np.ndarray

    @classmethod
    def of_vanes(cls, vaned: tuple[Crossing, ...]) -> _VaneLines:
        """The lines along every vane of the ``vaned`` crossings."""
        nodes, weights = np.polynomial.legendre.leggauss(VANE_LINES)
        rows: list[tuple[float, ...]] = []
        for number, crossing in enumerate(vaned):
            obstruction = crossing.aperture.obstruction
            half_width = _vane_half_width_mm(obstruction)
            centre = (obstruction.centre_x_mm, obstruction.centre_y_mm)
            for angle in np.radians(obstructions.vane_angles_deg(obstruction)):
                direction = (np.cos(angle), np.sin(angle))
                for node, weight in zip(half_width * nodes, half_width * weights, strict=True):
                    rows.append(
                        (len(rows) // VANE_LINES, number, *centre, *direction, node, weight)
                    )
        columns = np.array(rows).T
        return cls(columns[0].astype(int), columns[1].astype(int), *columns[2:])

    def subset(self, keep: np.ndarray) -> _VaneLines:
        """The lines that ``keep`` marks."""
        return _VaneLines(*(getattr(self, name)[keep] for name in self.__dataclass_fields__))

    def point(self, along_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The x and y (mm, on the vane's surface) of the points ``along_mm`` along each line
        (a row for each line)."""
        x = (self.start_x - self.across * self.sin)[:, None] + along_mm * self.cos[:, None]
        y = (self.start_y + self.across * self.cos)[:, None] + along_mm * self.sin[:, None]
        return x, y


def _vane_half_width_mm(obstruction: PlacedObstruction) -> float:
    """Half the width of an obstruction's vanes, as they stop rays (``RIM_TOLERANCE_MM`` in)."""
    return 0.5 * obstruction.vane_width_mm - RIM_TOLERANCE_MM


def _vane_line_ends(lines: _VaneLines, maps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How far along each line (mm) it enters and leaves the grid's disc, as seen on its
    vane's surface (the disc's rim carried there at ``DISC_OUTLINE`` points), a little
    further out each way, and never before the vane's start. A line that misses the disc
    starts after it ends."""
    turn = 2.0 * np.pi * np.arange(DISC_OUTLINE) / DISC_OUTLINE
    outline = values_at(maps, np.cos(turn), np.sin(turn))  # (rows, points)
    x = outline[2 * lines.crossing] - lines.start_x[:, None]
    y = outline[2 * lines.crossing + 1] - lines.start_y[:, None]
    along = x * lines.cos[:, None] + y * lines.sin[:, None]
    off_line = -x * lines.sin[:, None] + y * lines.cos[:, None] - lines.across[:, None]
    next_along, next_off = np.roll(along, -1, axis=1), np.roll(off_line, -1, axis=1)
    crosses = (off_line > 0.0) != (next_off > 0.0)
    gap = np.where(crosses, off_line - next_off, 1.0)
    at = along + (next_along - along) * off_line / gap
    entering = np.where(crosses, at, np.inf).min(axis=1)
    leaving = np.where(crosses, at, -np.inf).max(axis=1)
    margin = 0.01 * np.hypot(np.ptp(x, axis=1), np.ptp(y, axis=1))
    return np.maximum(entering - margin, 0.0), leaving + margin


def _map_slopes(
    maps: np.ndarray, which: np.ndarray, x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Where the ray from each pupil point (x, y, grid radii) crosses crossing ``which`` of
    ``maps`` (``_crossing_values``): its x and y there (mm), the determinant of the map's
    slopes (mm^2 per grid radius^2), and those slopes (d/dx then d/dy of the crossing's x and
    y, by rows), from steps of ``FINITE_STEP``."""
    count = x.size
    shifted_x = np.concatenate([x, x + FINITE_STEP, x])
    values = values_at(maps, shifted_x, np.concatenate([y, y, y + FINITE_STEP]))
    columns = np.arange(count)[None, :] + count * np.arange(3)[:, None]  # unshifted, x, y
    on_x, on_y = values[2 * which[None, :], columns], values[2 * which[None, :] + 1, columns]
    slopes = np.array([on_x[1:] - on_x[0], on_y[1:] - on_y[0]]).reshape(4, count) / FINITE_STEP
    determinant = slopes[0] * slopes[3] - slopes[1] * slopes[2]
    return on_x[0], on_y[0], determinant, slopes


def _pupil_points(
    maps: np.ndarray, which: np.ndarray, target_x: np.ndarray, target_y: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """The pupil points (grid radii) whose rays cross crossing ``which`` of ``maps`` at each
    (target_x, target_y) (mm): Newton's method through the grid's interpolation, from the
    affine map that best fits the grid's rays. None if it does not settle within
    ``NEWTON_STEPS``."""
    target_x, target_y = target_x.ravel(), target_y.ravel()
    grid_x, grid_y = grid_pupil()
    x, y = np.empty(target_x.size), np.empty(target_x.size)
    for number in np.unique(which):
        on_surface = np.column_stack([maps[2 * number], maps[2 * number + 1], np.ones(grid_x.size)])
        fit = np.linalg.lstsq(on_surface, np.column_stack([grid_x, grid_y]), rcond=None)[0]
        chosen = which == number
        start = np.column_stack([target_x[chosen], target_y[chosen], np.ones(chosen.sum())])
        x[chosen], y[chosen] = (start @ fit).T
    with np.errstate(divide="ignore", invalid="ignore"):
        for _ in range(NEWTON_STEPS):
            on_x, on_y, determinant, slopes = _map_slopes(maps, which, x, y)
            miss_x, miss_y = on_x - target_x, on_y - target_y
            step_x = (miss_x * slopes[3] - slopes[1] * miss_y) / determinant
            step_y = (slopes[0] * miss_y - miss_x * slopes[2]) / determinant
            x, y = x - step_x, y - step_y
            largest = np.max(np.abs(np.concatenate([step_x, step_y])))
            if not np.isfinite(largest):
                return None
            if largest < NEWTON_TOLERANCE:
                return x, y
    return None


def _signatures(stopper: np.ndarray) -> np.ndarray:
    """For each spoke (row) of ``stopper`` at its samples, what bounds its lit stretches in
    turn, as a row: whether it starts lit, what stops the light beyond each edge (as at the
    sample on its dark side), padded with ``_LIT``, then whether it ends lit. Two spokes
    whose rows are the same are bounded by the same edges."""
    lit = stopper == _LIT
    spoke, index = np.nonzero(lit[:, :-1] != lit[:, 1:])
    edge_by = np.where(lit[spoke, index], stopper[spoke, index + 1], stopper[spoke, index])
    counts = np.bincount(spoke, minlength=stopper.shape[0])
    edges = np.full((stopper.shape[0], max(int(counts.max(initial=0)), 1)), _LIT)
    place = np.arange(spoke.size) - np.repeat(np.cumsum(counts) - counts, counts)
    edges[spoke, place] = edge_by
    return np.column_stack([lit[:, 0], edges, lit[:, -1]])


def _same_rows(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Whether each row of ``first`` equals that of ``second``, the shorter padded with
    ``_LIT`` before its last column."""
    width = max(first.shape[1], second.shape[1])

    def padded(rows: np.ndarray) -> np.ndarray:
        middle = np.full((rows.shape[0], width - 2), _LIT)
        middle[:, : rows.shape[1] - 2] = rows[:, 1:-1]
        return np.column_stack([rows[:, 0], middle, rows[:, -1]])

    return (padded(first) == padded(second)).all(axis=1)


def _spoke_lengths(centre: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """How far each spoke at ``angles`` runs from ``centre`` (inside the unit disc) to its
    rim: the root t of |centre + t (cos, sin)| = 1."""
    along = centre[0] * np.cos(angles) + centre[1] * np.sin(angles)
    return -along + np.sqrt(np.maximum(along**2 + 1.0 - centre @ centre, 0.0))


def _sample_steps(length: np.ndarray) -> np.ndarray:
    """The distances of ``EDGE_SAMPLES`` samples along spokes of ``length``: (spokes, samples)."""
    return np.linspace(0.0, 1.0, EDGE_SAMPLES)[None, :] * length[:, None]


def _stretch_distances(stretches: _Stretches) -> np.ndarray:
    """The Gauss-Legendre distances in the square of the distance from the middle along each
    stretch, ``RINGS`` per stretch."""
    nodes, _weights = _ring_nodes()
    low, high = stretches.start[:, None] ** 2, stretches.end[:, None] ** 2
    return np.sqrt(low + (high - low) * nodes[None, :]).ravel()


def _stretch_points(
    centre: np.ndarray, angles: np.ndarray, angle_weights: np.ndarray, stretches: _Stretches
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The Gauss-Legendre points of the lit stretches of spokes from ``centre`` at ``angles``,
    whose weights in angle are ``angle_weights``: their x and y and share of the area of the
    unit disc."""
    # Gauss-Legendre in u = t^2 from start^2 to end^2 on each stretch: the area between those
    # distances over an angle w is w (end^2 - start^2) / 2; the disc's is pi.
    _nodes, node_weights = _ring_nodes()
    low, high = stretches.start[:, None] ** 2, stretches.end[:, None] ** 2
    angle_weight = angle_weights[stretches.spoke][:, None]
    share = (angle_weight * (high - low) / 2.0 * node_weights[None, :] / 2.0 / np.pi).ravel()
    angle = angles[np.repeat(stretches.spoke, RINGS)]
    distance = _stretch_distances(stretches)
    return centre[0] + distance * np.cos(angle), centre[1] + distance * np.sin(angle), share


def _crossing_values(crossings: tuple[Crossing, ...]) -> np.ndarray:
    """The grid rays' x and y at each crossing in turn, by rows."""
    rows = [values for crossing in crossings for values in (crossing.x, crossing.y)]
    return np.array(rows).reshape(len(rows), grid_pupil()[0].size)


# --------------------------------------------------------------------------------- helpers


@lru_cache(maxsize=1)
def _ring_nodes() -> tuple[np.ndarray, np.ndarray]:
    """The ``RINGS`` Gauss-Legendre nodes on 0..1 and their weights (adding up to 2)."""
    return unit_nodes(RINGS), np.polynomial.legendre.leggauss(RINGS)[1]


def _equal_steps(count: int) -> np.ndarray:
    """The weights in angle of ``count`` spokes at equal steps round the circle."""
    return np.full(count, 2.0 * np.pi / count)
