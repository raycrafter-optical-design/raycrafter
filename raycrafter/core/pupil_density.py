"""How the light spreads over direction cosine: the pupil amplitude that conserves energy (#236).

The rays of a wave start on an even grid across the entrance pupil, each carrying the light of
its own cell (times the beam's profile). Behind the lenses the cells spread over direction
cosine (l, m) by the Jacobian J = |d(l, m) / d(px, py)|: the same light falls on an area J of
(l, m), so the intensity there is 1 / J. A system that obeys the sine condition has J constant;
a paraxial (ideal) lens follows the tangent law, and at NA 0.64 its J varies 2.7 times across
the pupil.

(l, m) are the cosines the pupil is laid out in, and J is always theirs: on the reference sphere
(the PSF, and the MTF where it is laid out there) those of the sphere's points, not of the rays,
which differ by the transverse aberration over the pupil distance (#580).

Energy conservation fixes the amplitude per unit area of (l, m) as ``J^-1/2`` times a power
of the obliquity N (the cosine along the axis, ``sqrt(n'^2 - l^2 - m^2)``): ``(J N^e)^-1/2``,
and for the ray of one cell, whose area in (l, m) is J times the cell's, ``sqrt(J / N^e)``.
The scalar Debye integral has e = 1 (the power through a plane is |A|^2 N per unit (l, m)); a
thin phase screen has e = 0. ``OBLIQUITY_EXPONENT`` is that e, 0: the two Zemax MTFs both
leave the obliquity out, and e = 1 moves the fast aspheres on axis 0.01 away from both
(asphere_Edmund67248: 0.001 to 0.011). e = 1 is exact for a scalar wave, but light is a vector
wave: at the focus only (1 + N) / 2 of each ray's field adds up, which nearly cancels the
N^-1/2. So e = 0 is nearer the Strehl ratio of real light (within 0.0003 on five designs of NA
0.14 to 0.60), and nearer the light through a circle (#583). Two weights follow:

- ``psf_weight_factor``: the factor on each ray's wave in the PSF sum (``PupilWave.intensity``).
- ``cosine_amplitude_factor``: the amplitude of the pupil on an even grid of (l, m), whose
  autocorrelation is the MTF (``mtf``).

They are the same pupil, so the MTF is the Fourier transform of the PSF. Giving every ray the
same amplitude, as the PSF did before, is an amplitude of 1 / J in (l, m): Zemax's Huygens
PSF and MTF do that. Giving (l, m) an even brightness, as the MTF did, is Zemax's FFT MTF.
Neither conserves energy. Where J is nearly constant (low NA, or the sine condition) the
weights are alike and nothing changes but the obliquity N^-1/2.

It has no Qt code.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

# The power of the obliquity N in the weights (see the module docstring): 0 is a thin screen's
# J^-1/2 amplitude, 1 the scalar Debye integral's (J N)^-1/2. On the SMOD axis at 100 cycles/mm
# the MTF is 0.871 and 0.859 (0.914 and 0.828 for Zemax's FFT and Huygens MTFs).
OBLIQUITY_EXPONENT = 0.0

# J is not allowed below this fraction of its median, where the map from the pupil to (l, m)
# folds over (a caustic) and the amplitude 1 / sqrt(J) would blow up.
SMALLEST_JACOBIAN_FRACTION = 0.05


def cosine_jacobian(
    row: np.ndarray,
    column: np.ndarray,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    cosine_l: np.ndarray,
    cosine_m: np.ndarray,
) -> np.ndarray:
    """J = |d(l, m) / d(px, py)| at each ray of the grid it stands in, by finite differences.

    ``row`` and ``column`` give each ray's place in the grid (``pupil_x`` is constant down a
    column, ``pupil_y`` along a row, as ``wavefront.pupil_grid`` and ``_box_grid`` make them).
    Rays that were blocked are holes: each derivative uses central differences where both
    neighbours are there, else second order one-sided ones, else first order. A ray with no
    neighbour along an axis gets the J of the nearest ray that has one. Without the pupil
    coordinates the grid steps are taken as 1 (only the ratios between rays matter to the
    weights). The result is not below ``SMALLEST_JACOBIAN_FRACTION`` of its median.
    """
    count = cosine_l.size
    if count == 0:
        return np.empty(0)
    if row.size != count or column.size != count:
        return np.ones(count)
    shape = (int(row.max()) + 1, int(column.max()) + 1)
    step_x = _grid_step(column, pupil_x, shape[1])
    step_y = _grid_step(row, pupil_y, shape[0])
    grids = []
    for values in (cosine_l, cosine_m):
        grid = np.full(shape, np.nan)
        grid[row, column] = values
        grids.append(grid)
    dl_dx, dm_dx = (grid_derivative(grid, 1, step_x) for grid in grids)
    dl_dy, dm_dy = (grid_derivative(grid, 0, step_y) for grid in grids)
    jacobian = np.abs(dl_dx * dm_dy - dl_dy * dm_dx)[row, column]
    known = np.isfinite(jacobian) & (jacobian > 0.0)
    if not known.any():
        return np.ones(count)
    if not known.all():  # a ray with no neighbour along an axis: its nearest ray's J
        places = np.column_stack([row, column])
        nearest = cKDTree(places[known]).query(places[~known])[1]
        jacobian[~known] = jacobian[known][nearest]
    return np.maximum(jacobian, SMALLEST_JACOBIAN_FRACTION * float(np.median(jacobian)))


def side_shares(
    row: np.ndarray,
    column: np.ndarray,
    samples_across: int,
    beyond: tuple[float, float] | np.ndarray = (0.0, 0.0),
) -> np.ndarray:
    """The share of its cell each ray of a grid over the light's box counts for, given that the
    grid's outer lines lie on the light's edge, not at random among it (#591): 1 inside, less on
    the outer rows and columns, and the product of the two at a corner.

    Each ray stands for a cell reaching half a step beyond it. At an edge that falls anywhere among
    the rays that is right on average, but half the cells of a line on a *straight* edge are dark.
    Counted whole they made a rectangle one step too wide: 1.1 % too narrow a PSF at 65 rays.
    A round rim touches the box at a point: its outer line is short, and whole cells there make up
    for what the next lines, longer by a fraction of a step each, lose.

    Between the two the share follows the widths n0 and n1 of the outer line and the next. A
    rim's width squared grows evenly with depth (a conic), n^2 = n0^2 + (n1^2 - n0^2) t, and by
    Euler and Maclaurin's formula the trapezium rule's half, corrected by a twelfth of the width's
    slope, gives 1/2 + ((n1 / n0)^2 - 1) / 24: half on a straight side, and 1 (its cap) on a round
    rim, where the box's margin makes n0 a quarter of n1 (the exact sum there: 0.95).

    ``beyond`` is how far the edge is outside the outer lines along x and y, in steps: that strip
    counts too."""
    share = np.ones(row.size)
    for index, outside in ((column, beyond[0]), (row, beyond[1])):
        count = np.bincount(index, minlength=samples_across)
        last = samples_across - 1
        for outer, inner in ((0, 1), (last, last - 1)):
            if count[outer]:
                growth = max((count[inner] / count[outer]) ** 2 - 1.0, 0.0)
                share[index == outer] *= min(1.0, 0.5 + outside + growth / 24.0)
    return share


def pupil_cell_area(
    row: np.ndarray, column: np.ndarray, pupil_x: np.ndarray, pupil_y: np.ndarray
) -> float:
    """The area of the cell each ray stands for in the unit pupil: the grid's two steps
    multiplied (1 if the grid is not known)."""
    if not row.size or row.size != column.size:
        return 1.0
    return _grid_step(column, pupil_x, int(column.max()) + 1) * _grid_step(
        row, pupil_y, int(row.max()) + 1
    )


def _grid_step(index: np.ndarray, coordinate: np.ndarray, lines: int) -> float:
    """The spacing of the grid's lines (in pupil units) along one axis; 1 if it is not known."""
    if coordinate.size != index.size or lines < 2:
        return 1.0
    first, last = coordinate[index.argmin()], coordinate[index.argmax()]
    step = abs(float(last - first)) / (lines - 1)
    return step if step > 0.0 else 1.0


def grid_derivative(grid: np.ndarray, axis: int, step: float) -> np.ndarray:
    """The derivative of a grid with NaN holes along an axis (``step`` apart): central
    differences where both neighbours are there, else second order one-sided ones, else first
    order; NaN where a place has no neighbour along the axis."""
    values = np.moveaxis(grid, axis, 0)
    padded = np.pad(values, ((2, 2),) + ((0, 0),) * (values.ndim - 1), constant_values=np.nan)
    behind2, behind1, here, ahead1, ahead2 = (
        padded[offset : offset + values.shape[0]] for offset in range(5)
    )
    central = (ahead1 - behind1) / (2.0 * step)
    forward2 = (-3.0 * here + 4.0 * ahead1 - ahead2) / (2.0 * step)
    backward2 = (3.0 * here - 4.0 * behind1 + behind2) / (2.0 * step)
    forward1 = (ahead1 - here) / step
    backward1 = (here - behind1) / step
    result = np.full(values.shape, np.nan)
    # Last choice first, so that the better one overwrites it where it is there.
    for candidate in (backward1, forward1, backward2, forward2, central):
        result = np.where(np.isfinite(candidate), candidate, result)
    return np.moveaxis(result, 0, axis)


def cosine_along_axis(index: float, cosine_l: np.ndarray, cosine_m: np.ndarray) -> np.ndarray:
    """N = sqrt(n'^2 - l^2 - m^2): the optical cosine along the axis, from optical l and m."""
    return np.sqrt(np.maximum(index**2 - cosine_l**2 - cosine_m**2, 1e-12))


def psf_weight_factor(jacobian: np.ndarray, cosine_n: np.ndarray) -> np.ndarray:
    """sqrt(J / N): the factor on a ray's wave in the PSF sum, for its cell of the pupil."""
    return np.sqrt(jacobian / cosine_n**OBLIQUITY_EXPONENT)


def cosine_amplitude_factor(jacobian: np.ndarray, cosine_n: np.ndarray) -> np.ndarray:
    """(J N)^-1/2: the factor on the amplitude of the pupil per unit area of (l, m)."""
    return 1.0 / np.sqrt(jacobian * cosine_n**OBLIQUITY_EXPONENT)


def grid_holes(row: np.ndarray, column: np.ndarray) -> np.ndarray:
    """Boolean over a wave's grid (rows x columns), given the places of the rays that get
    through: True for a place whose ray does not, but has rays that do on both sides of it
    along its row or its column. Those are holes in the light (an obstruction's body or a vane,
    #374). The edge of a convex pupil has none.

    Anything that fills the space between the rays (an interpolation over their convex hull)
    must leave these out (``mtf``)."""
    lit = np.zeros((int(row.max()) + 1, int(column.max()) + 1), dtype=bool)
    lit[row, column] = True

    def between_lit(grid: np.ndarray) -> np.ndarray:
        """Along each row of ``grid``: True where a lit place is on either side."""
        before = np.maximum.accumulate(grid, axis=1)
        after = np.maximum.accumulate(grid[:, ::-1], axis=1)[:, ::-1]
        return before & after

    return ~lit & (between_lit(lit) | between_lit(lit.T).T)
