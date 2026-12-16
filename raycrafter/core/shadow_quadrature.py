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
- Those points are not traced: where their rays meet the image, and their slopes there, are
  interpolated through the grid's rays as above.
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
from raycrafter.core.beam_profile import ray_weights, weighted_mean
from raycrafter.core.optic_builder import RIM_TOLERANCE_MM, ObstructionAperture
from raycrafter.core.ray_launch import (
    AimMemory,
    join_rays,
    launch_fields_reporting,
    transmitted,
)
from raycrafter.core.state import AnyField, OpticalState, PlacedObstruction

if TYPE_CHECKING:  # ``analysis`` imports this module
    from raycrafter.core.analysis import SpotResult

SPOKES = 36  # equal steps of angle round the pupil; even, so that spokes pair into diameters
GRID_RINGS = 6  # Gauss-Legendre rings (in r^2) of the traced grid
RINGS = 6  # Gauss-Legendre points (in r^2) along each lit stretch of a spoke
EDGE_SAMPLES = 65  # points along each spoke at which the edges of the light are looked for
EDGE_HALVINGS = 10  # bisections that then place each edge (to 1.5e-5 of the spoke's length)
CORNER_HALVINGS = 8  # bisections that place each corner (to 0.04 degrees)
ALONG_NODES = 17  # points along a spoke at which the grid is interpolated (``_Light._sampled``)
CORNER_SPOKES = 3  # the fewest Gauss-Legendre spokes between two corners
VANE_LINES = 4  # Gauss-Legendre lines across each vane's width (``_Light.vane_points``)
NEWTON_STEPS = 8  # at most, to find the pupil point whose ray meets a point of a vane
NEWTON_TOLERANCE = 1e-10  # the last Newton step must be shorter than this (grid radii)
FINITE_STEP = 1e-6  # grid radii: the step for the slopes of where rays cross a surface
DISC_OUTLINE = 4 * SPOKES  # points round the grid's disc, carried onto each vaned surface
# A drawn ray this near an edge of the light (in pupil radii) may fall either side of it.
NEAR_EDGE = 0.01
# The spokes start at the middle of the light, not of the pupil, if those are this far apart
# (in pupil radii).
OFF_MIDDLE = 0.05
LIT_PUPIL = "lit pupil"  # ``SpotResult.measured_by`` of a spot measured by these rays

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
    obstruction seen through: where each meets the image (``image``: x and y in mm, then the
    direction cosines L, M and N, by rows) and crosses each rim and obstruction
    (``crossings``, in the order of the trace). ``through`` marks those that got through:
    another may have missed a surface, or been stopped by something else."""

    image: np.ndarray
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
    radius = np.sqrt(_unit_nodes(GRID_RINGS))
    angle = _spoke_angles()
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
    image = np.array([np.asarray(getattr(rays, name), dtype=float) for name in "xyLMN"])
    traces = []
    for number in range(count):
        grid = slice(first + number * size, first + (number + 1) * size)
        crossed = tuple(
            Crossing(crossing.aperture, crossing.x[grid], crossing.y[grid])
            for crossing in crossings
        )
        traces.append(GridTrace(image[:, grid], crossed, through[grid], radius))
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
    ring_radii = np.sqrt(_unit_nodes(GRID_RINGS))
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
    grid: GridTrace, drawn_x: np.ndarray, drawn_y: np.ndarray, drawn_through: int
) -> ShadowRays | None:
    """One field's ``ShadowRays`` (module docstring), from its ``grid``. ``drawn_x`` and
    ``drawn_y`` are the pupil points of its spot's drawn rays, of which ``drawn_through`` got
    through.

    None if they cannot be laid out: a grid ray did not get through, the light reaches the
    rim of a grid smaller than the pupil, no light was found, or the drawn rays disagree.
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
    x, y, share = _stretch_points(np.zeros(2), _spoke_angles(), _equal_steps(SPOKES), first)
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
    image_x, image_y, direction_x, direction_y, direction_z = _values_at(grid.image, x, y)
    return ShadowRays(
        pupil_x=grid.radius * x,
        pupil_y=grid.radius * y,
        share=grid.radius**2 * share,
        position_x=image_x,
        position_y=image_y,
        slope_x=direction_x / direction_z,
        slope_y=direction_y / direction_z,
        cut_by_rims=grid.radius < 1.0
        or any(not crossing.is_obstruction for crossing in light.cutting),
    )


def measured_spot(
    state: OpticalState, light: AnyField, spot: SpotResult, shadow: ShadowRays
) -> SpotResult:
    """The ``light``'s spot with its measuring rays replaced by those of ``shadow``, each
    counting by its brightness times its share (as ``spot_pupil.SpotPupil.weights``); its drawn
    rays stay. The spot as it was if they carry no light, or it has none."""
    weights = ray_weights(state, light, shadow.pupil_x, shadow.pupil_y) * shadow.share
    if not weights.any() or not spot.has_light:
        return spot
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
        rms_radius=float(np.sqrt(weighted_mean(squared, all_weights))),
        centroid_y=float(centroid_y),
        position_x=position_x,
        position_y=position_y,
        slope_x=np.concatenate([spot.slope_x[spot.drawn], shadow.slope_x]),
        slope_y=np.concatenate([spot.slope_y[spot.drawn], shadow.slope_y]),
        weight=all_weights,
        drawn=np.arange(position_x.size) < drawn_count,
        measured_by=LIT_PUPIL,
    )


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
        positions = _values_at(_crossing_values(self.cutting), x, y)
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
        positions = _values_on_spokes(_crossing_values(self.cutting), radii)
        stops = [
            ~_lets_through(crossing, positions[2 * n], positions[2 * n + 1], with_vanes=False)
            for n, crossing in enumerate(self.cutting)
        ]
        kept = [number for number, stopped in enumerate(stops) if stopped.any()]
        self.cutting = tuple(self.cutting[number] for number in kept)
        stopper = np.full((SPOKES, EDGE_SAMPLES), _LIT)
        for new_number, number in reversed(list(enumerate(kept))):
            stopper = np.where(stops[number], new_number, stopper)
        spokes = _Spokes(np.zeros(2), _spoke_angles(), np.ones(SPOKES), stopper, None)
        return self._stretches(spokes), spokes

    def spokes_round(
        self, centre: np.ndarray, spokes: _Spokes | None = None
    ) -> tuple[np.ndarray, np.ndarray, _Stretches | None]:
        """Spokes round ``centre``: their angles and weights (adding up to 2 pi) and their lit
        stretches (None if none is lit). ``SPOKES`` equal steps at ``_spoke_angles``, or with
        corners of the light (module docstring) Gauss-Legendre angles between them.
        ``spokes``: those equal steps as sampled, if they have been."""
        if spokes is None:
            spokes = self._sampled(centre, _spoke_angles())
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
        distance = length[:, None] * _chebyshev_nodes()[None, :]
        x = centre[0] + distance * np.cos(angles)[:, None]
        y = centre[1] + distance * np.sin(angles)[:, None]
        nodes = _values_at(_crossing_values(self.cutting), x.ravel(), y.ravel())
        nodes = nodes.reshape(-1, angles.size, ALONG_NODES)
        samples = nodes @ _chebyshev_basis(np.linspace(0.0, 1.0, EDGE_SAMPLES)).T
        return _Spokes(centre, angles, length, self._first_stopper(samples, False), nodes)

    def _stopper_along(self, spokes: _Spokes, spoke: np.ndarray, distance: np.ndarray):
        """``stopper`` at ``distance`` along each ``spoke`` (index) of ``spokes``."""
        if spokes.nodes is None:  # the grid's own spokes: along the diameter alone
            positions = _values_along_spokes(_crossing_values(self.cutting), spoke, distance)
            return self._first_stopper(positions, distance > 1.0 + 1e-12)
        basis = _chebyshev_basis(distance / spokes.length[spoke])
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
        along = start[:, None] + (end - start)[:, None] * _chebyshev_nodes()[None, :]
        target_x, target_y = lines.point(along)
        found = _pupil_points(maps, np.repeat(lines.crossing, ALONG_NODES), target_x, target_y)
        if found is None:
            return None
        nodes = np.stack(found).reshape(2, lines.crossing.size, ALONG_NODES)
        # Where those cross every rim and obstruction, and between them by the polynomial
        # through them, as along a spoke (``_sampled``).
        rows = np.vstack([_crossing_values(self.cutting), maps])
        node_values = _values_at(rows, *found).reshape(-1, lines.crossing.size, ALONG_NODES)

        def lit(line: np.ndarray, at: np.ndarray) -> np.ndarray:
            """Whether the light would get through at ``at`` (0 to 1 from start to end) along
            each ``line`` (index) but for this vane."""
            basis = _chebyshev_basis(at)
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
        x, y = np.einsum("pk,cpk->cp", _chebyshev_basis(at), nodes[:, point_line, :])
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
        positions = _values_at(_crossing_values(checked), x, y)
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
    outline = _values_at(maps, np.cos(turn), np.sin(turn))  # (rows, points)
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
    values = _values_at(maps, shifted_x, np.concatenate([y, y, y + FINITE_STEP]))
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


@lru_cache(maxsize=1)
def _chebyshev_nodes() -> np.ndarray:
    """``ALONG_NODES`` Chebyshev points (of the second kind) on 0..1, ends included."""
    return (1.0 - np.cos(np.pi * np.arange(ALONG_NODES) / (ALONG_NODES - 1))) / 2.0


def _chebyshev_basis(points: np.ndarray) -> np.ndarray:
    """For each of ``points`` on 0..1, the weights that interpolate values at
    ``_chebyshev_nodes`` there (the polynomial through them, in barycentric form)."""
    nodes = _chebyshev_nodes()
    weights = (-1.0) ** np.arange(ALONG_NODES)
    weights[[0, -1]] *= 0.5
    differences = np.asarray(points, dtype=float)[:, None] - nodes[None, :]
    on_node = differences == 0.0
    terms = weights[None, :] / np.where(on_node, 1.0, differences)
    basis = terms / terms.sum(axis=1, keepdims=True)
    hit = on_node.any(axis=1)
    basis[hit] = on_node[hit].astype(float)
    return basis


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


# -------------------------------------------------------------------------- interpolation


def _values_on_spokes(values: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """``values`` of the grid rays (rows, each in ``grid_pupil``'s order) interpolated at
    ``radii`` along every spoke from the middle of the pupil: (rows, spokes, radii)."""
    basis = _interpolation_basis(np.asarray(radii, dtype=float))  # (radii, rays on a diameter)
    diameters = _on_diameters(values)  # (rows, diameters, rays on a diameter)
    outward = diameters @ basis.T  # spokes 0 to SPOKES / 2 - 1
    # On the spoke opposite, the signed radius is -r, and the Lagrange polynomial of node j
    # at -r is that of the mirrored node at r: the nodes are symmetric about 0.
    opposite = diameters @ basis[:, ::-1].T
    return np.concatenate([outward, opposite], axis=1)


def _values_along_spokes(values: np.ndarray, spoke: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """``values`` of the grid rays (rows, each in ``grid_pupil``'s order) interpolated at
    points ``radius`` along the grid's ``spoke`` (one each): (rows, points)."""
    half = SPOKES // 2
    signed = np.where(spoke < half, radius, -radius)  # along the diameter of spoke % half
    diameters = _on_diameters(values)[:, spoke % half, :]  # (rows, points, rays on a diameter)
    return np.einsum("pk,qpk->qp", _interpolation_basis(signed), diameters)


def _values_at(values: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``values`` of the grid rays (rows, each in ``grid_pupil``'s order) interpolated at each
    point (x, y): along every spoke at the point's radius, then round the pupil at its angle
    (``_angle_basis``). (rows, points)."""
    on_spokes = _values_on_spokes(values, np.hypot(x, y))  # (rows, spokes, points)
    return np.einsum("qsp,ps->qp", on_spokes, _angle_basis(np.arctan2(y, x)))


def _on_diameters(values: np.ndarray) -> np.ndarray:
    """``values`` of the grid rays (rows) as (rows, diameter, signed radius from -1 to 1):
    diameter d is spoke d + SPOKES / 2 (inwards) then spoke d (outwards)."""
    per_spoke = values.reshape(values.shape[0], SPOKES, GRID_RINGS)
    half = SPOKES // 2
    return np.concatenate([per_spoke[:, half:, ::-1], per_spoke[:, :half]], axis=2)


def _angle_basis(angles: np.ndarray) -> np.ndarray:
    """For each angle (radians), the weights that interpolate values on the spokes
    (``_spoke_angles``) there: the trigonometric polynomial through them, (angles, spokes).

    For an even number N of equally spaced spokes it is sin(N h) cos(h) / (N sin(h)), h half
    the angle from each spoke: 1 on its own spoke and 0 on every other. Spoke k is at
    (k + 1/2) 2 pi / N, so sin(N h) is -(-1)^k cos(N a) (a half the angle), and the sine and
    cosine of h follow from those of a and of the spokes' half angles, with no more sines."""
    half_angle = 0.5 * np.asarray(angles, dtype=float)[:, None]
    sin_a, cos_a = np.sin(half_angle), np.cos(half_angle)
    spoke_half = 0.5 * _spoke_angles()[None, :]
    sin_b, cos_b = np.sin(spoke_half), np.cos(spoke_half)
    sin_h = sin_a * cos_b - cos_a * sin_b
    cos_h = cos_a * cos_b + sin_a * sin_b
    alternating = np.where(np.arange(SPOKES) % 2 == 0, -1.0, 1.0)[None, :]
    sin_n_h = alternating * np.cos(SPOKES * half_angle)
    on_spoke = np.abs(sin_h) < 1e-12
    weights = sin_n_h * cos_h / (SPOKES * np.where(on_spoke, 1.0, sin_h))
    return np.where(on_spoke, 1.0, weights)


@lru_cache(maxsize=1)
def _diameter_nodes() -> tuple[np.ndarray, np.ndarray]:
    """The signed radii of the grid's rays along a diameter, from -1 to 1, and their
    barycentric weights for interpolation."""
    radius = np.sqrt(_unit_nodes(GRID_RINGS))
    nodes = np.concatenate([-radius[::-1], radius])
    differences = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(differences, 1.0)
    return nodes, 1.0 / differences.prod(axis=1)


def _interpolation_basis(points: np.ndarray) -> np.ndarray:
    """For each of ``points`` (signed radii), the weights that interpolate values on a
    diameter's grid rays (``_diameter_nodes``) there: the Lagrange polynomials through them,
    in barycentric form."""
    nodes, weights = _diameter_nodes()
    differences = points[:, None] - nodes[None, :]
    on_node = differences == 0.0
    differences[on_node] = 1.0
    terms = weights[None, :] / differences
    basis = terms / terms.sum(axis=1, keepdims=True)
    hit = on_node.any(axis=1)
    basis[hit] = on_node[hit].astype(float)
    return basis


# --------------------------------------------------------------------------------- helpers


def _unit_nodes(count: int) -> np.ndarray:
    """Gauss-Legendre nodes moved from -1..1 onto 0..1."""
    return (np.polynomial.legendre.leggauss(count)[0] + 1.0) / 2.0


@lru_cache(maxsize=1)
def _ring_nodes() -> tuple[np.ndarray, np.ndarray]:
    """The ``RINGS`` Gauss-Legendre nodes on 0..1 and their weights (adding up to 2)."""
    return _unit_nodes(RINGS), np.polynomial.legendre.leggauss(RINGS)[1]


def _spoke_angles() -> np.ndarray:
    """The spokes' angles (radians), half a step off the x axis."""
    return (np.arange(SPOKES) + 0.5) * (2.0 * np.pi / SPOKES)


def _equal_steps(count: int) -> np.ndarray:
    """The weights in angle of ``count`` spokes at equal steps round the circle."""
    return np.full(count, 2.0 * np.pi / count)
