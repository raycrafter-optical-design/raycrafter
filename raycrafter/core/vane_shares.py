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
from raycrafter.core.optic_apertures import ObstructionAperture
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
    trace (none for one seen through, ``optic_apertures.obstructions_seen_through``, which then
    weighs nothing either).

    Optiland stops a ray by its surface's ``aperture.clip`` (``optic_builder``
    ``ObstructionAperture``); that method is replaced on each obstruction's aperture for the
    block.
    """
    crossings: list[VaneCrossing] = []

    def recorder(aperture: ObstructionAperture):
        def clip(rays: RealRays) -> None:
            if aperture.seen_through:  # ``optic_apertures.obstructions_seen_through``: not there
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
    cell = _CellMap.of(x, y, row, column)
    near, inside = _near_edge(obstruction, cell)

    shares = np.where(inside, 0.0, 1.0)
    if not near.any():
        return shares
    # The points over each cell, at the middles of SUBSAMPLES x SUBSAMPLES equal parts of it.
    offsets = (np.arange(SUBSAMPLES) + 0.5) / SUBSAMPLES - 0.5
    by_column, by_row = (each.ravel() for each in np.meshgrid(offsets, offsets))
    points_x, points_y = cell.points(near, by_column, by_row)
    shadow = obstructions.blocked(obstruction, points_x, points_y)
    shares[near] = 1.0 - shadow.mean(axis=1)
    return shares


@dataclass(frozen=True)
class _CellMap:
    """Each grid ray's cell on an obstruction's plane: where the ray crossed it (x, y in mm)
    and how that moves for a step along the grid's columns and rows (mm per step)."""

    x: np.ndarray
    y: np.ndarray
    x_by_column: np.ndarray
    y_by_column: np.ndarray
    x_by_row: np.ndarray
    y_by_row: np.ndarray

    @classmethod
    def of(cls, x: np.ndarray, y: np.ndarray, row: np.ndarray, column: np.ndarray) -> _CellMap:
        """The map from the crossings (one for each ray, at its ``row`` and ``column``), by
        finite differences over the grid."""
        shape = (int(row.max()) + 1, int(column.max()) + 1)
        slopes = []  # d(x, y) / d(column), then d(x, y) / d(row)
        for axis in (1, 0):
            for values in (x, y):
                grid = np.full(shape, np.nan)
                grid[row, column] = values
                slope = _filled_from_neighbours(grid_derivative(grid, axis, 1.0))
                slopes.append(np.nan_to_num(slope[row, column]))
        return cls(x, y, *slopes)

    @property
    def reach(self) -> np.ndarray:
        """How far each cell reaches from its ray, at most: half its two sides (mm)."""
        return 0.5 * (
            np.hypot(self.x_by_column, self.y_by_column) + np.hypot(self.x_by_row, self.y_by_row)
        )

    def points(
        self, rays: np.ndarray, by_column: np.ndarray, by_row: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """x and y (mm) of points in the cells of the ``rays`` picked (rows), at offsets
        ``by_column`` and ``by_row`` from the ray in grid steps (one for each point, or one
        row of them for each ray)."""
        x = self.x[rays, None] + self.x_by_column[rays, None] * by_column
        y = self.y[rays, None] + self.y_by_column[rays, None] * by_column
        return x + self.x_by_row[rays, None] * by_row, y + self.y_by_row[rays, None] * by_row


def _filled_from_neighbours(slope: np.ndarray, rounds: int = 2) -> np.ndarray:
    """A grid of slopes with each one missing (NaN: a ray with no neighbour along that axis,
    at the pupil's rim) set to the mean of its eight neighbours' that are there, repeated
    ``rounds`` times. Left at zero, such a cell was a line on the obstruction's plane: where a
    vane ends at the rim, wholly on the vane or off it (#424)."""
    slope = slope.copy()
    offsets = [(by_row, by_column) for by_row in (-1, 0, 1) for by_column in (-1, 0, 1)]
    for _round in range(rounds):
        missing = np.isnan(slope)
        if not missing.any():
            break
        padded = np.pad(slope, 1, constant_values=np.nan)
        rows, columns = slope.shape
        around = np.stack(
            [
                padded[1 + by_row : 1 + by_row + rows, 1 + by_column : 1 + by_column + columns]
                for by_row, by_column in offsets
            ]
        )
        count = np.isfinite(around).sum(axis=0)
        total = np.where(np.isfinite(around), around, 0.0).sum(axis=0)
        fill = missing & (count > 0)
        slope[fill] = total[fill] / count[fill]
    return slope


def _near_edge(obstruction: PlacedObstruction, cell: _CellMap) -> tuple[np.ndarray, np.ndarray]:
    """Which rays' cells may meet a vane or the body's edge (``near``) and which lie wholly
    inside the body (``inside``), one boolean for each ray."""
    x, y = cell.x, cell.y
    # Only cells within reach of a vane or the body's edge are counted: the cell reaches half
    # its two sides from the ray, at most. Those wholly inside the body are closed.
    reach = cell.reach
    near = np.zeros(x.size, dtype=bool)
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
    return near & finite, inside & finite


# ------------------------------------------------------------------- the light let through


def lit_share(
    crossings: list[VaneCrossing],
    rays: slice,
    row: np.ndarray,
    column: np.ndarray,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    brightness: np.ndarray,
) -> float:
    """The share of the light over the whole pupil (the unit disc) that the obstructions leave
    open (0 to 1), each point of it blocked or not once, whatever covers it (#424).

    For a grid over the whole pupil (``wavefront.pupil_grid``) whose rays all got through
    (obstructions aside). The grid's cells make a staircase at the pupil's rim, which the
    PSF's sums keep (as without obstructions) but the light let through must not: a vane's end
    there, or a cell kept or lost whole, was 0.1 % of the light at 65 rays across. So here each
    cell counts only its part inside the disc, and the cells whose middles lie just outside it
    (no ray) are taken by an inside neighbour, mapped onto the obstructions' planes by its
    slopes (``_CellMap``). The cells at the rim, and those near a vane or a body's edge, are
    counted at the points of a Fibonacci lattice (``LIT_SHARE_POINTS``), whose rows and columns
    are all different: a straight edge along the grid, such as a vane at 0 deg, then falls
    within 1 / ``LIT_SHARE_POINTS`` of a cell, where ``SUBSAMPLES`` would put it a 32nd out in
    every cell along the vane.

    Parameters
    ----------
    crossings : list of VaneCrossing
        From a trace within ``obstructions_recorded``.
    rays : slice
        Which of the trace's rays are the grid's, in the order of ``row`` and ``column``.
    row, column : numpy.ndarray
        Each ray's place in the grid.
    pupil_x, pupil_y : numpy.ndarray
        Each ray's place in the unit pupil.
    brightness : numpy.ndarray
        The light each ray's cell carries (``beam_profile.ray_weights``); a cell taken over
        from outside the disc carries its neighbour's.
    """
    cells = [
        (crossing.obstruction, _CellMap.of(crossing.x[rays], crossing.y[rays], row, column))
        for crossing in crossings
    ]
    step = float(np.ptp(pupil_x) / np.ptp(column))
    owner, adopted_row, adopted_column = _rim_cells(row, column, pupil_x, pupil_y, step)

    # A cell is counted point by point if it reaches past the rim or may meet an obstruction's
    # edge; else it is open whole, or closed if inside a body.
    corner = np.hypot(np.abs(pupil_x) + 0.5 * step, np.abs(pupil_y) + 0.5 * step)
    counted = corner > 1.0
    closed = np.zeros(row.size, dtype=bool)
    for obstruction, cell in cells:
        near, inside = _near_edge(obstruction, cell)
        counted |= near
        closed |= inside
    whole = ~counted
    lit = float(np.sum(brightness[whole & ~closed]))
    total = float(np.sum(brightness[whole]))

    # Every cell counted point by point: its own ray's (no offset), then those taken over.
    ray = np.concatenate([np.nonzero(counted)[0], owner])
    offset_row = np.concatenate([np.zeros(int(counted.sum())), adopted_row])
    offset_column = np.concatenate([np.zeros(int(counted.sum())), adopted_column])
    by_column, by_row = _fibonacci_lattice()
    by_column = offset_column[:, None] + by_column
    by_row = offset_row[:, None] + by_row
    in_disc = (
        np.hypot(pupil_x[ray, None] + step * by_column, pupil_y[ray, None] + step * by_row) <= 1.0
    )
    open_points = in_disc.copy()
    for obstruction, cell in cells:
        points_x, points_y = cell.points(ray, by_column, by_row)
        open_points &= ~obstructions.blocked(obstruction, points_x, points_y)
    lit += float(np.sum(brightness[ray] * open_points.mean(axis=1)))
    total += float(np.sum(brightness[ray] * in_disc.mean(axis=1)))
    return lit / total if total > 0.0 else 0.0


LIT_SHARE_POINTS = 610  # points over each cell counted by ``lit_share``: a Fibonacci number
_LIT_SHARE_GENERATOR = 377  # the Fibonacci number before it


def _fibonacci_lattice() -> tuple[np.ndarray, np.ndarray]:
    """Offsets (in grid steps, -0.5 to 0.5) of ``LIT_SHARE_POINTS`` points over a cell, along
    its columns and its rows: a Fibonacci lattice, which spreads them evenly in every direction
    and puts each at a row and a column of its own."""
    number = np.arange(LIT_SHARE_POINTS)
    along_columns = (number + 0.5) / LIT_SHARE_POINTS
    along_rows = np.mod(number * _LIT_SHARE_GENERATOR + 0.5, LIT_SHARE_POINTS) / LIT_SHARE_POINTS
    return along_columns - 0.5, along_rows - 0.5


def _rim_cells(
    row: np.ndarray, column: np.ndarray, pupil_x: np.ndarray, pupil_y: np.ndarray, step: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The grid's cells with no ray (their middles outside the unit disc) that reach into it,
    each taken over by the neighbouring ray (of eight) nearest the pupil's middle: that ray's
    number, and the cell's offset from it in rows and columns."""
    rows, columns = int(row.max()) + 1, int(column.max()) + 1
    number = np.full((rows + 2, columns + 2), -1)  # a ring of cells round the grid, with no ray
    number[row + 1, column + 1] = np.arange(row.size)
    origin_x = float(np.mean(pupil_x - step * column))
    origin_y = float(np.mean(pupil_y - step * row))
    empty_row, empty_column = np.nonzero(number < 0)
    empty_row, empty_column = empty_row - 1, empty_column - 1  # in the grid's own numbering
    middle_x = origin_x + step * empty_column
    middle_y = origin_y + step * empty_row
    nearest = np.hypot(
        np.maximum(np.abs(middle_x) - 0.5 * step, 0.0),
        np.maximum(np.abs(middle_y) - 0.5 * step, 0.0),
    )
    reaching = nearest < 1.0
    empty_row, empty_column = empty_row[reaching], empty_column[reaching]

    owner = np.full(empty_row.size, -1)
    owner_distance = np.full(empty_row.size, np.inf)
    for by_row in (-1, 0, 1):
        for by_column in (-1, 0, 1):
            neighbour_row, neighbour_column = empty_row + by_row, empty_column + by_column
            on_grid = (
                (neighbour_row >= 0)
                & (neighbour_row < rows)
                & (neighbour_column >= 0)
                & (neighbour_column < columns)
            )
            neighbour = np.full(empty_row.size, -1)
            neighbour[on_grid] = number[neighbour_row[on_grid] + 1, neighbour_column[on_grid] + 1]
            distance = np.where(
                neighbour >= 0, np.hypot(pupil_x[neighbour], pupil_y[neighbour]), np.inf
            )
            closer = distance < owner_distance
            owner[closer], owner_distance[closer] = neighbour[closer], distance[closer]
    taken = owner >= 0  # a cell with no ray beside it (none on a fine grid) is left out
    owner = owner[taken]
    return (
        owner,
        (empty_row[taken] - row[owner]).astype(float),
        (empty_column[taken] - column[owner]).astype(float),
    )
