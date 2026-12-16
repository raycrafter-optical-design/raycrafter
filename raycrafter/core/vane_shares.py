"""The share of each grid ray's cell of the pupil that obstructions leave open (#413, #395).

The PSF, the MTF and encircled energy sum a grid of rays across the pupil (``wavefront``), each
ray standing for a square cell of it. Spider vanes (``obstructions``, #374) are often far
narrower than a cell: on the 200 mm f/5 Newtonian a vane of 1 mm meets a grid of 65 rays
across, 3.1 mm apart. Stopping the rays that hit a vane, as a trace does, then takes out a
whole cell or nothing, by chance, and the vanes' light and their diffraction spikes are lost.
An obstruction's body has the same fault at its edge, on a smaller scale: each cell its edge
cuts is kept whole or lost whole, a staircase that put the annular pupil's MTF about 0.003
off its closed form (#395).

So the rays of those grids are traced with the obstructions blocking nothing, and where each
crosses each obstruction is kept (``obstructions_recorded``). Each ray's cell is mapped onto
the obstruction's plane by the local slope of that crossing over the grid (rows and columns,
by finite differences), and the share of the cell the body and the vanes leave open is
counted at ``SUBSAMPLES`` x ``SUBSAMPLES`` points over it (``open_shares``). A ray's wave in
the pupil sums is then weighted by that share (``PupilWave.open_share``): the integral of the
pupil over its cell; a cell left no share is a hole. Only cells near a vane or the body's edge
are counted; the others are wholly open (1) or, inside the body, closed (0).

The PSF near its core and the MTF are then those of a fine grid (see ``test_vane_shares``), at
any grid size and at little cost. What this blurs is an outline over a cell: light diffracted
far out (beyond the grid's window without aliasing) and the MTF along a vane's length, where a
vane is laid over itself, are a little off.

It has no Qt code.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from optiland.optic import Optic
from optiland.rays import RealRays

from raycrafter.core import obstructions
from raycrafter.core.optic_builder import ObstructionAperture
from raycrafter.core.pupil_density import grid_derivative
from raycrafter.core.state import ObstructionShape, PlacedObstruction

SUBSAMPLES = 16  # points along each side of a cell, where the vanes' share of it is counted


@dataclass
class VaneCrossing:
    """Where the rays of a trace crossed an obstruction (x, y in mm, in its own plane, about
    the axis as ``obstructions.blocked`` takes them), in the order launched."""

    obstruction: PlacedObstruction
    x: np.ndarray
    y: np.ndarray


def has_obstruction_surfaces(optic: Optic) -> bool:
    """True if the system has an obstruction that blocks light (its body or vanes)."""
    return any(_obstruction_apertures(optic))


@contextlib.contextmanager
def obstructions_recorded(optic: Optic) -> Iterator[list[VaneCrossing]]:
    """Within this block the obstructions stop no ray, and each keeps where every trace's
    rays crossed it: the list given, one ``VaneCrossing`` for each obstruction met in each
    trace (none for one seen through, ``optic_builder.obstructions_seen_through``, which then
    weighs nothing either).

    Optiland stops a ray by its surface's ``aperture.clip`` (``optic_builder``
    ``ObstructionAperture``); that method is replaced on each obstruction's aperture for the
    block.
    """
    crossings: list[VaneCrossing] = []

    def recorder(aperture: ObstructionAperture):
        def clip(rays: RealRays) -> None:
            if aperture.seen_through:  # ``optic_builder.obstructions_seen_through``: not there
                return
            x, y = np.array(rays.x, dtype=float), np.array(rays.y, dtype=float)
            crossings.append(VaneCrossing(aperture.obstruction, x, y))

        return clip

    apertures = list(_obstruction_apertures(optic))
    for aperture in apertures:
        aperture.clip = recorder(aperture)  # on the instance, over the class's method
    try:
        yield crossings
    finally:
        for aperture in apertures:
            del aperture.clip


def _obstruction_apertures(optic: Optic) -> Iterator[ObstructionAperture]:
    """The system's obstructions (each has a surface only if it blocks something)."""
    for surface in optic.surfaces.surfaces:
        if isinstance(surface.aperture, ObstructionAperture):
            yield surface.aperture


def open_shares(
    crossings: list[VaneCrossing], rays: slice, row: np.ndarray, column: np.ndarray
) -> np.ndarray:
    """The share of each grid ray's cell that the obstructions leave open (0 to 1), the product
    over the obstructions crossed (see the module docstring).

    Parameters
    ----------
    crossings : list of VaneCrossing
        From a trace within ``obstructions_recorded``.
    rays : slice
        Which of the trace's rays are the grid's, in the order of ``row`` and ``column``.
    row, column : numpy.ndarray
        Each ray's place in the grid (a grid of the pupil, even in both directions).
    """
    shares = np.ones(row.size)
    for crossing in crossings:
        x, y = crossing.x[rays], crossing.y[rays]
        shares *= _open_share(crossing.obstruction, x, y, row, column)
    return shares


def _open_share(
    obstruction: PlacedObstruction,
    x: np.ndarray,
    y: np.ndarray,
    row: np.ndarray,
    column: np.ndarray,
) -> np.ndarray:
    """The share of each ray's cell that one obstruction (its body and vanes) leaves open: the
    cell is a parallelogram on its plane, the ray's crossing (x, y) plus the slopes of the
    crossings along the grid's rows and columns times offsets of up to half a step."""
    shape = (int(row.max()) + 1, int(column.max()) + 1)
    slopes = []  # d(x, y) / d(column), then d(x, y) / d(row): mm per step, one for each ray
    for axis in (1, 0):
        for values in (x, y):
            grid = np.full(shape, np.nan)
            grid[row, column] = values
            slopes.append(grid_derivative(grid, axis, 1.0)[row, column])
    x_by_column, y_by_column, x_by_row, y_by_row = (np.nan_to_num(each) for each in slopes)

    # Only cells within reach of a vane or the body's edge are counted: the cell reaches half
    # its two sides from the ray, at most. Those wholly inside the body are closed.
    reach = 0.5 * (np.hypot(x_by_column, y_by_column) + np.hypot(x_by_row, y_by_row))
    near = np.zeros(row.size, dtype=bool)
    from_centre_x, from_centre_y = x - obstruction.centre_x_mm, y - obstruction.centre_y_mm
    for angle in np.radians(obstructions.vane_angles_deg(obstruction)):
        along = from_centre_x * np.cos(angle) + from_centre_y * np.sin(angle)
        across = -from_centre_x * np.sin(angle) + from_centre_y * np.cos(angle)
        near |= (along >= -reach) & (np.abs(across) <= 0.5 * obstruction.vane_width_mm + reach)
    # Every point of a cell is within ``reach`` of its ray, so a cell meets the body's edge only
    # if its ray is within ``reach`` of it. For a disc or a rectangle, growing and shrinking its
    # half widths by the reach marks that band exactly; an ellipse's band is wider than that
    # where it is most curved (its sides do not move out evenly), so it takes twice the reach.
    band = reach if obstruction.half_width_mm == obstruction.half_height_mm else 2.0 * reach
    if obstruction.shape == ObstructionShape.RECTANGLE:
        band = reach
    inside = obstructions.in_body(obstruction, x, y, shrink_mm=band)
    if obstruction.has_body:
        near |= obstructions.in_body(obstruction, x, y, shrink_mm=-band) & ~inside
    finite = np.isfinite(x) & np.isfinite(y)
    near &= finite

    shares = np.where(inside & finite, 0.0, 1.0)
    if not near.any():
        return shares
    # The points over each cell, at the middles of SUBSAMPLES x SUBSAMPLES equal parts of it.
    offsets = (np.arange(SUBSAMPLES) + 0.5) / SUBSAMPLES - 0.5
    by_column, by_row = (each.ravel() for each in np.meshgrid(offsets, offsets))
    points_x = x[near, None] + x_by_column[near, None] * by_column + x_by_row[near, None] * by_row
    points_y = y[near, None] + y_by_column[near, None] * by_column + y_by_row[near, None] * by_row
    shadow = obstructions.blocked(obstruction, points_x, points_y)
    shares[near] = 1.0 - shadow.mean(axis=1)
    return shares
