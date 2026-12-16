"""A spot's measuring rays laid out over the part of the pupil an obstruction leaves lit (#410).

A spot's numbers (centroid, RMS radius, focus) are sums over the Gauss-Legendre rings of
``spot_pupil``, which are exact for a whole round pupil. An obstruction's shadow has an edge
that falls between two of those rings, and a ring counts whole or not at all: on the Newtonian
telescope (200 mm F/5, obstructed 23 %) the innermost ring fell in the shadow and the RMS spot
at 0.25 degrees read 0.8 % low. More rays of the same kind converge only slowly and
erratically (a few thousand were still 0.4 % out), as the edge still falls between rings.

So for a field whose light only obstructions cut, the measuring rays are laid out over the lit
part itself (``shadow_rays``):

- A fixed grid of rays (``grid_pupil``: ``GRID_RINGS`` Gauss-Legendre rings in r^2 on each of
  ``SPOKES`` spokes) is traced with the obstructions seen through, so that every one of its
  rays gets through.
- Where a ray from any point of the pupil crosses each obstruction is fitted to the grid's
  rays as a polynomial of its pupil coordinates (``fit_shadow_map``).
- Along each spoke the edge of every obstruction's body is found from that fit, and each lit
  stretch of the spoke gets ``RINGS`` Gauss-Legendre points in r^2: exact, as on a whole pupil,
  for an integrand smooth in the light. Round the spokes, equal steps of angle.
- Those points are not traced: where their rays meet the image, and their slopes there, are
  interpolated along the spoke's diameter (a spoke and the one opposite) through the grid's
  rays on it, a polynomial in the signed radius, as a smooth aberration is.
- Spider vanes are thin strips along the radius, which the spokes would hit or miss by chance.
  Each point instead loses the share of its step of angle that a vane covers.

So nothing more is traced than the grid, whose launch is the same on every redraw (aiming at the
stop remembers it, ``ray_launch.AimMemory``). On the Newtonian at 0.25 and 0.5 degrees and the
decentred obstruction behind a fold of the ``evaluation`` repo, the RMS spot is within 0.05 %
of a dense trace of 170 000 rays.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from optiland.optic import Optic
from optiland.rays import RealRays

from raycrafter.core import obstructions
from raycrafter.core.beam_profile import ray_weights, weighted_mean
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields_reporting,
    trace_reference_rays,
    transmitted,
)
from raycrafter.core.state import AnyField, ObstructionShape, OpticalState, PlacedObstruction

if TYPE_CHECKING:  # ``analysis`` imports this module
    from raycrafter.core.analysis import SpotResult

SPOKES = 36  # equal steps of angle round the pupil; even, so that spokes pair into diameters
GRID_RINGS = 6  # Gauss-Legendre rings (in r^2) of the traced grid
RINGS = 6  # Gauss-Legendre points (in r^2) along each lit stretch of a spoke
EDGE_SAMPLES = 65  # points along each spoke at which the shadow's edge is looked for
VANE_SAMPLES = 16  # points across each ray's step of angle at which the vanes are looked for
MAP_DEGREE = 3  # of the polynomial from pupil coordinates to where a ray crosses an obstruction
# The fit is used only if it puts every grid ray within this share of the body's smaller
# half-size (a vane's half-width, if it has no body) of where the ray crossed.
MAP_TOLERANCE = 0.01


@dataclass(frozen=True)
class ShadowMap:
    """Where the rays of one field cross each obstruction, as polynomials of their normalised
    pupil coordinates (``_monomials``); x and y in mm across the axis, as the obstruction's
    own outline."""

    obstructions: tuple[PlacedObstruction, ...]
    coefficients_x: tuple[np.ndarray, ...]
    coefficients_y: tuple[np.ndarray, ...]

    def crossing(
        self, number: int, pupil_x: np.ndarray, pupil_y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Where rays from (``pupil_x``, ``pupil_y``) cross the ``number``-th obstruction."""
        terms = _monomials(pupil_x, pupil_y)
        return terms @ self.coefficients_x[number], terms @ self.coefficients_y[number]


@dataclass(frozen=True)
class ShadowRays:
    """The measuring rays of one field over the lit part of its pupil: their normalised pupil
    coordinates, the share of the pupil's area each stands for (adding up to the lit share,
    vanes taken off), and where each meets the image (mm) and its slopes (dx/dz, dy/dz) there."""

    pupil_x: np.ndarray
    pupil_y: np.ndarray
    share: np.ndarray
    position_x: np.ndarray
    position_y: np.ndarray
    slope_x: np.ndarray
    slope_y: np.ndarray


_NO_RAYS = ShadowRays(*(np.empty(0) for _ in range(7)))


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


def shadow_rays(
    state: OpticalState, optic: Optic, rays: RealRays, grid: slice
) -> ShadowRays | None:
    """One field's ``ShadowRays``, from the most recent trace of ``optic``: that of ``rays``,
    with the obstructions seen through (``ray_launch.trace_reference_rays``). ``grid`` picks
    the field's grid rays (``grid_pupil``, in order) out of ``rays``.

    None if a grid ray does not get through: something else cuts the light, and the spot is
    measured as before. No rays (empty arrays) if the fit of where the rays cross the
    obstructions is poor (``fit_shadow_map``) or no light gets past them: the spot is then left
    as ``spot_pupil``'s rays measure it.
    """
    if not transmitted(rays)[grid].all():
        return None
    shadow_map = fit_shadow_map(state, optic, grid)
    if shadow_map is None:
        return _NO_RAYS
    pupil_x, pupil_y, share, spoke, signed_radius = _lit_points(shadow_map)
    if share.size == 0:
        return _NO_RAYS

    # Along each diameter the image positions and slopes are smooth in the signed radius;
    # interpolate them there through the grid rays of the diameter.
    def on_diameters(values: np.ndarray) -> np.ndarray:
        """``values`` of the grid rays, as (diameter, signed radius from -1 to 1)."""
        per_spoke = values.reshape(SPOKES, GRID_RINGS)
        half = SPOKES // 2
        return np.concatenate([per_spoke[half:, ::-1], per_spoke[:half]], axis=1)

    diameter = spoke % (SPOKES // 2)
    signed_radius = np.where(spoke < SPOKES // 2, signed_radius, -signed_radius)
    basis = _interpolation_basis(signed_radius)  # (points, grid rays on a diameter)

    def interpolated(name: str) -> np.ndarray:
        values = on_diameters(np.asarray(getattr(rays, name), dtype=float)[grid])
        return np.einsum("pk,pk->p", basis, values[diameter])

    direction_z = interpolated("N")
    return ShadowRays(
        pupil_x=pupil_x,
        pupil_y=pupil_y,
        share=share,
        position_x=interpolated("x"),
        position_y=interpolated("y"),
        slope_x=interpolated("L") / direction_z,
        slope_y=interpolated("M") / direction_z,
    )


def trace_shadow_rays(
    state: OpticalState, optic: Optic, lights: list[AnyField]
) -> list[ShadowRays | None]:
    """For each light, its ``shadow_rays``, from one trace of every light's grid; None for
    every light of a design with no obstruction (``obstructions.has_obstructions``)."""
    if not obstructions.has_obstructions(state):
        return [None] * len(lights)
    grid_x, grid_y = grid_pupil()
    bundles, _unaimable = launch_fields_reporting(state, lights, optic, grid_x, grid_y)
    rays = trace_reference_rays(optic, join_rays(bundles))
    return [
        shadow_rays(state, optic, rays, slice(number * grid_x.size, (number + 1) * grid_x.size))
        for number in range(len(lights))
    ]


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
    )


def fit_shadow_map(state: OpticalState, optic: Optic, grid: slice) -> ShadowMap | None:
    """The ``ShadowMap`` of one field from the most recent trace of ``optic``, in which
    ``grid`` picks out its grid rays (``grid_pupil``). None if the fit is poor
    (``MAP_TOLERANCE``) or no obstruction blocks light."""
    terms = _monomials(*grid_pupil())
    found = []
    for surface, obstruction in _obstruction_surfaces(state):
        # Optiland keeps each surface's ray positions of the most recent trace.
        x = np.asarray(optic.surfaces.x[surface, grid], dtype=float)
        y = np.asarray(optic.surfaces.y[surface, grid], dtype=float)
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            return None
        coefficients_x = np.linalg.lstsq(terms, x, rcond=None)[0]
        coefficients_y = np.linalg.lstsq(terms, y, rcond=None)[0]
        miss_mm = np.hypot(terms @ coefficients_x - x, terms @ coefficients_y - y)
        if obstruction.has_body:
            size_mm = min(obstruction.half_width_mm, obstruction.half_height_mm)
        else:
            size_mm = 0.5 * obstruction.vane_width_mm
        if miss_mm.max() > MAP_TOLERANCE * size_mm:
            return None
        found.append((obstruction, coefficients_x, coefficients_y))
    if not found:
        return None
    return ShadowMap(*(tuple(column) for column in zip(*found, strict=True)))


# --------------------------------------------------------------------------------- helpers


def _unit_nodes(count: int) -> np.ndarray:
    """Gauss-Legendre nodes moved from -1..1 onto 0..1."""
    return (np.polynomial.legendre.leggauss(count)[0] + 1.0) / 2.0


@lru_cache(maxsize=1)
def _ring_nodes() -> tuple[np.ndarray, np.ndarray]:
    """The ``RINGS`` Gauss-Legendre nodes on 0..1 and their weights (adding up to 2)."""
    return _unit_nodes(RINGS), np.polynomial.legendre.leggauss(RINGS)[1]


@lru_cache(maxsize=1)
def _edge_samples() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The radii along a spoke at which the shadow's edge is looked for, and those points'
    pupil x and y on every spoke (spoke by spoke)."""
    radii = np.linspace(0.0, 1.0, EDGE_SAMPLES)
    angles = _spoke_angles()
    return radii, np.outer(np.cos(angles), radii), np.outer(np.sin(angles), radii)


def _spoke_angles() -> np.ndarray:
    """The spokes' angles (radians), half a step off the x axis."""
    return (np.arange(SPOKES) + 0.5) * (2.0 * np.pi / SPOKES)


def _obstruction_surfaces(state: OpticalState) -> list[tuple[int, PlacedObstruction]]:
    """The surface number and the obstruction of every obstruction that blocks light."""
    return [
        (state.surface_range(index)[0], element)
        for index, element in enumerate(state.elements)
        if isinstance(element, PlacedObstruction) and element.surface_count
    ]


def _monomials(pupil_x: np.ndarray, pupil_y: np.ndarray) -> np.ndarray:
    """The terms x^i y^j (i + j <= ``MAP_DEGREE``) of the polynomial map, along a last axis."""
    powers_x = [np.ones(np.shape(pupil_x))]
    powers_y = [np.ones(np.shape(pupil_y))]
    for _ in range(MAP_DEGREE):
        powers_x.append(powers_x[-1] * pupil_x)
        powers_y.append(powers_y[-1] * pupil_y)
    return np.stack(
        [
            powers_x[power_x] * powers_y[degree - power_x]
            for degree in range(MAP_DEGREE + 1)
            for power_x in range(degree + 1)
        ],
        axis=-1,
    )


def _lit_points(
    shadow_map: ShadowMap,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The Gauss-Legendre points of the lit stretches of every spoke: their pupil x and y,
    share of the area (vanes taken off), spoke and radius."""
    angles = _spoke_angles()
    radii, along_x, along_y = _edge_samples()
    # Positive where no body blocks the light: the smallest of each body's ``_outside``.
    clearance = np.full(along_x.shape, np.inf)
    for number, obstruction in enumerate(shadow_map.obstructions):
        where_x, where_y = shadow_map.crossing(number, along_x, along_y)
        clearance = np.minimum(clearance, _outside(obstruction, where_x, where_y))
    spoke_of, start, end = _lit_stretches(radii, clearance)
    if spoke_of.size == 0:
        empty = np.empty(0)
        return empty, empty, empty, np.empty(0, dtype=int), empty

    # Gauss-Legendre in u = r^2 from start^2 to end^2 on each stretch (rows): the share of the
    # pupil's area between those radii in one step of angle is (end^2 - start^2) / SPOKES, so a
    # whole spoke's shares add up to 1 / SPOKES.
    nodes, node_weights = _ring_nodes()
    low, high = start[:, None] ** 2, end[:, None] ** 2
    radius = np.sqrt(low + (high - low) * nodes[None, :]).ravel()
    share = ((high - low) / 2.0 * node_weights[None, :] / SPOKES).ravel()
    spoke_of = np.repeat(spoke_of, RINGS)
    x, y = radius * np.cos(angles[spoke_of]), radius * np.sin(angles[spoke_of])
    share = share * (1.0 - _vane_cover(shadow_map, x, y))
    return x, y, share, spoke_of, radius


def _outside(obstruction: PlacedObstruction, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """A smooth measure of how far (x, y) (mm) is outside the body, 0 on its edge and negative
    inside it, so that the edge between two samples is found by interpolation."""
    if not obstruction.has_body:
        return np.full(np.shape(x), np.inf)
    across = (x - obstruction.centre_x_mm) / obstruction.half_width_mm
    up = (y - obstruction.centre_y_mm) / obstruction.half_height_mm
    if obstruction.shape == ObstructionShape.RECTANGLE:
        return np.maximum(np.abs(across), np.abs(up)) - 1.0
    return np.hypot(across, up) - 1.0


def _lit_stretches(
    radii: np.ndarray, clearance: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The stretches of the spokes where ``clearance`` (spoke by spoke, sampled at ``radii``)
    is positive: the spoke of each, and its start and end radius, each edge placed by linear
    interpolation between its samples."""
    lit = clearance > 0.0
    # Every edge as (spoke, radius): where a spoke starts lit, the lit and unlit samples' sign
    # changes, and where it ends lit. Sorted, each spoke's edges pair into stretches.
    spoke, index = np.nonzero(lit[:, :-1] != lit[:, 1:])
    before, after = clearance[spoke, index], clearance[spoke, index + 1]
    crossing = radii[index] + before / (before - after) * (radii[index + 1] - radii[index])
    starting, ending = np.flatnonzero(lit[:, 0]), np.flatnonzero(lit[:, -1])
    edge_spoke = np.concatenate([starting, spoke, ending])
    edge_radius = np.concatenate(
        [np.full(starting.size, radii[0]), crossing, np.full(ending.size, radii[-1])]
    )
    order = np.lexsort((edge_radius, edge_spoke))
    edge_spoke, edge_radius = edge_spoke[order], edge_radius[order]
    return edge_spoke[::2], edge_radius[::2], edge_radius[1::2]


def _vane_cover(shadow_map: ShadowMap, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """For each point, the share of its step of angle round the pupil (at its radius) that a
    spider vane covers (0 to 1), from ``VANE_SAMPLES`` points across the step."""
    numbers = [
        number
        for number, obstruction in enumerate(shadow_map.obstructions)
        if obstruction.has_vanes
    ]
    if not numbers:
        return np.zeros(x.size)
    step = 2.0 * np.pi / SPOKES
    offsets = ((np.arange(VANE_SAMPLES) + 0.5) / VANE_SAMPLES - 0.5) * step
    radius, angle = np.hypot(x, y), np.arctan2(y, x)
    across_x = radius[:, None] * np.cos(angle[:, None] + offsets[None, :])
    across_y = radius[:, None] * np.sin(angle[:, None] + offsets[None, :])
    covered = np.zeros(across_x.shape, dtype=bool)
    for number in numbers:
        where_x, where_y = shadow_map.crossing(number, across_x, across_y)
        covered |= obstructions.on_vane(shadow_map.obstructions[number], where_x, where_y)
    return covered.mean(axis=1)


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
