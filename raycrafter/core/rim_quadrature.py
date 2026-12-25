"""The lit part of a lattice of samples cut by a rim, as triangles (#261).

A wavefront's RMS is an integral over the part of the pupil that gets light. Summed over an
even grid of rays with every ray standing for a whole cell, the cells the edge of the light cuts
are counted whole or not at all, and the edge is only placed to a cell. Where a rim stops the
rays the wavefront is steepest, so that staircase moved the RMS by a share of a cell of the
rim: 0.6 to 1.6 % at 65 rays across, and not steadily towards the true value as the grid was
refined.

Here every square of the lattice is cut into two triangles. A triangle with all three corners
lit is whole. Where it has an unlit corner, the edge of the light crosses the sides that join a
lit corner to an unlit one; the crossing is found on that side (``locate``, a bisection with
rays in ``pupil_fit.edge_locator``), and a ray traced there is a sample on the edge itself. The
part of the triangle that is lit is then known (a straight cut between the two crossings). It
is cut into triangles too, and the integral over the lit area is a sum over those triangles of
their area times the wavefront at the centre of each, taken from the mean of its corners
(``pupil_wave.PupilWave.nodes``): second order in the grid step, with the edge in its place.

It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass
class LitTriangles:
    """The lit part of a lattice as triangles, and the extra samples on the edge of the light."""

    # The extra samples, one for each lattice side that joins a lit point to an unlit one: the
    # side's ends (lattice row and column) and the fraction of the way along it where the light
    # ends.
    edge_from: np.ndarray  # (m, 2) the lit end
    edge_to: np.ndarray  # (m, 2) the unlit end
    edge_fraction: np.ndarray  # (m,)
    # The triangles: their corners (the lattice's points numbered along its rows, then the edge
    # samples after them) and their areas in cells (a lattice square is 1).
    triangles: np.ndarray  # (t, 3)
    areas: np.ndarray  # (t,)


# What ``locate`` is given: lit lattice points ``a`` and unlit ones ``b`` (each (m, 2) of row,
# column), side by side; it returns for each side the fraction t of the way from a to b at which
# the light ends (0 <= t <= 1).
Locate = Callable[[np.ndarray, np.ndarray], np.ndarray]


def lit_triangles(lit: np.ndarray, locate: Locate) -> LitTriangles:
    """The lit part of a lattice (``lit`` marks the points that have light) cut into triangles,
    as the module docstring describes."""
    rows, columns = lit.shape
    size = lit.size
    corners = _triangle_corners(rows, columns)
    corner_lit = lit.ravel()[corners]
    count = corner_lit.sum(axis=1)
    corners, corner_lit, count = corners[count > 0], corner_lit[count > 0], count[count > 0]
    # Put each triangle's lit corners first (a, b, then the unlit one), so each case is one form.
    corners = np.take_along_axis(corners, np.argsort(~corner_lit, axis=1, kind="stable"), axis=1)
    whole, one, two = (corners[count == lit_corners] for lit_corners in (3, 1, 2))

    # The sides that cross the edge of the light, lit corner first.
    sides = np.concatenate([one[:, [0, 1]], one[:, [0, 2]], two[:, [0, 2]], two[:, [1, 2]]])
    keys = np.unique(sides[:, 0] * size + sides[:, 1])
    side_from, side_to = keys // size, keys % size
    fractions = locate(_row_column(side_from, columns), _row_column(side_to, columns))

    def crossing(lit_corner: np.ndarray, unlit_corner: np.ndarray) -> np.ndarray:
        """The number (after the lattice's) of the sample on the side between two corners."""
        return size + np.searchsorted(keys, lit_corner * size + unlit_corner)

    def fraction(lit_corner: np.ndarray, unlit_corner: np.ndarray) -> np.ndarray:
        return fractions[crossing(lit_corner, unlit_corner) - size]

    # The lit part of every triangle, as triangles (corners numbered as the lattice's points, then
    # the crossings) and their areas in cells (a lattice square is 1).
    pieces: list[tuple[np.ndarray, np.ndarray]] = [(whole, np.full(len(whole), 0.5))]
    # One lit corner, a: the small triangle a, X_ab, X_ac.
    a, b, c = one.T
    small = np.column_stack([a, crossing(a, b), crossing(a, c)])
    pieces.append((small, 0.5 * fraction(a, b) * fraction(a, c)))
    # Two lit corners, a and b, c unlit: the quad a, b, X_bc, X_ac. Cut along either diagonal,
    # and the two cuts count half each.
    a, b, c = two.T
    t, s = fraction(a, c), fraction(b, c)  # along the sides a-c and b-c
    quad = 0.5 * (1.0 - (1.0 - t) * (1.0 - s))
    x_ac, x_bc = crossing(a, c), crossing(b, c)
    for first, second, first_area in (
        (np.column_stack([a, b, x_bc]), np.column_stack([a, x_bc, x_ac]), 0.5 * s),
        (np.column_stack([a, b, x_ac]), np.column_stack([b, x_bc, x_ac]), 0.5 * t),
    ):
        pieces.append((first, 0.5 * first_area))
        pieces.append((second, 0.5 * (quad - first_area)))

    start, end = _row_column(side_from, columns), _row_column(side_to, columns)
    return LitTriangles(
        start,
        end,
        fractions,
        np.concatenate([nodes for nodes, _ in pieces]),
        np.concatenate([area for _, area in pieces]),
    )


def _row_column(flat: np.ndarray, columns: int) -> np.ndarray:
    """Row and column (m, 2, as floats) of lattice points numbered along the rows."""
    return np.column_stack([flat // columns, flat % columns]).astype(float)


def _triangle_corners(rows: int, columns: int) -> np.ndarray:
    """The corners (as numbers along the rows) of the two triangles of every lattice square,
    cut along its diagonal from the first row and column to the last: (t, 3)."""
    row, column = np.meshgrid(np.arange(rows - 1), np.arange(columns - 1), indexing="ij")
    top_left = (row * columns + column).ravel()
    top_right, bottom_left = top_left + 1, top_left + columns
    bottom_right = bottom_left + 1
    return np.concatenate(
        [
            np.column_stack([top_left, top_right, bottom_right]),
            np.column_stack([top_left, bottom_left, bottom_right]),
        ]
    )
