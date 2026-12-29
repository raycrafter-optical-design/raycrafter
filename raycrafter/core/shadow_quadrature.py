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
  they take its shadow off (``Light.vane_points``).

The traced spot's drawn rays check this: as many must get through as the interpolation says,
give or take those near an edge. Where they do not (something stops light that is not a rim
or an obstruction, such as total internal reflection), or the grid cannot be traced over the
light, there are no such rays, and the spot is measured by the pattern fitted to the light, as
before #412 (``spots.refit_sparse_spots``; ``SpotResult.measured_by`` says which).

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from optiland.optic import Optic

from raycrafter.core.aim_memory import AimMemory
from raycrafter.core.beam_profile import ray_weights, root_of_mean_square, weighted_mean
from raycrafter.core.compiled_trace import trace_through
from raycrafter.core.field_launch import transmitted
from raycrafter.core.grid_trace import GridTrace, apertures_seen_through
from raycrafter.core.pupil_grid_map import SPOKES, spoke_angles
from raycrafter.core.pupil_light import DISC, Light, equal_steps, stretch_points
from raycrafter.core.ray_launch import join_rays, launch_fields_reporting
from raycrafter.core.state import AnyField, OpticalState

if TYPE_CHECKING:  # ``analysis`` imports this module
    from raycrafter.core.spots import SpotResult


# The spokes start at the middle of the light, not of the pupil, if those are this far apart
# (in pupil radii).
OFF_MIDDLE = 0.05
LIT_PUPIL = "lit pupil"  # ``SpotResult.measured_by`` of a spot measured by these rays
# ``_moments_are_light``: how far below zero the smallest eigenvalue of the rays' weighted
# covariance of position and slope may fall, each scaled by its spread over |weights|, and
# below which spreads are rounding (mm for positions; slopes are tangents).
MOMENT_TOLERANCE = 1e-6
ROUNDING_POSITION_MM, ROUNDING_SLOPE = 1e-9, 1e-12


@dataclass(frozen=True)
class ShadowRays:
    """The measuring rays of one field over the lit part of its pupil: their normalised pupil
    coordinates, the share of the pupil's area each stands for (adding up to the lit share;
    negative for those that take the vanes' shadows off), and where each meets the image (mm)
    and its slopes (dx/dz, dy/dz) there.
    ``cut_by_rims`` is True if a rim cuts the light, not only obstructions. ``light_extent``
    is the box of the light in the pupil (low x, high x, low y, high y): of the far ends of the
    lit stretches of the spokes, at its edges (#546); None where not known."""

    pupil_x: np.ndarray
    pupil_y: np.ndarray
    share: np.ndarray
    position_x: np.ndarray
    position_y: np.ndarray
    slope_x: np.ndarray
    slope_y: np.ndarray
    cut_by_rims: bool
    light_extent: tuple[float, float, float, float] | None = None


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
    ``memory`` speeds up aiming the field at the stop (``aim_memory.AimMemory``).

    None if they cannot be laid out: a grid ray did not get through, the light reaches the
    rim of a grid smaller than the pupil, no light was found, the drawn rays disagree, or one
    of the rays laid out misses a surface.
    """
    if not grid.complete:
        return None
    light = Light(grid)
    # First along the grid's own spokes from the middle of the pupil: which rims and
    # obstructions cut the light, and where its middle is. The measuring spokes start at the
    # middle of the pupil, unless that is far from the middle of the light (it may then be
    # close to an edge, or dark).
    first, grid_spokes = light.stretches_on_grid_spokes()
    if first is None:
        return None
    x, y, share = stretch_points(np.zeros(2), spoke_angles(), equal_steps(SPOKES), first)
    centre = np.array([weighted_mean(x, share), weighted_mean(y, share)])
    if np.hypot(*centre) < OFF_MIDDLE:
        centre = np.zeros(2)
        angles, angle_weights, stretches = light.spokes_round(centre, grid_spokes)
    else:
        angles, angle_weights, stretches = light.spokes_round(centre)
    if stretches is None:
        return None
    if grid.radius < 1.0 and (stretches.end_by == DISC).any():
        return None  # the light goes on beyond the disc that the grid covers
    x, y, share = stretch_points(centre, angles, angle_weights, stretches)
    end_angle = angles[stretches.spoke]
    end_x = grid.radius * (centre[0] + stretches.end * np.cos(end_angle))
    end_y = grid.radius * (centre[1] + stretches.end * np.sin(end_angle))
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
        light_extent=(
            float(end_x.min()),
            float(end_x.max()),
            float(end_y.min()),
            float(end_y.max()),
        ),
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
        trace_through(optic, rays)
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
