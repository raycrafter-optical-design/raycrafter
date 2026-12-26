"""The pupil the diffraction MTF is summed over (``mtf``): interpolated between a wave's rays, laid
out in the cells of an even grid of direction cosines, and the sums of it laid over itself.

``PupilSurface`` is the pupil between the rays, ``PupilGrid`` its cells, some rows at a time
(``PupilSamples``), ``resampled_pupil`` all of them at once, ``smooth_pupil`` those for light far
from focus (``shifted_pupil``), and ``strip_products`` the sums of two
pupils a shift apart. A cell the pupil's edge cuts counts for the share of it inside.

It has no Qt code.
"""

from __future__ import annotations

import math
from functools import cached_property
from typing import NamedTuple

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import ConvexHull, cKDTree

from raycrafter.core import shifted_pupil
from raycrafter.core.cylinder_wavefront import QuadraticPart
from raycrafter.core.pupil_density import grid_holes
from raycrafter.core.pupil_wave import PupilWave

# With a cylindrical lens the pupil seen from the image may be far narrower one way than the
# other (near a telecentric section, ``cylinder_wavefront``): the resampled grid is then made finer
# along the narrow way, to at least this many samples across it (``resampled_pupil``).
FEWEST_SAMPLES_ACROSS = 32
# The pupil is resampled this many times more finely than the step between frequencies.
PUPIL_OVERSAMPLING = 2
# Where across a cell the pupil's edge cuts its share inside is sampled (``_share_inside``).
SHARE_COLUMNS = 16


class PupilSamples(NamedTuple):
    """A pupil in the cells of some rows of an even grid of direction cosines, rows along m and
    columns along l (``PupilGrid.rows``). Without the phase those that need it are None."""

    amplitude: np.ndarray  # 0 outside the pupil
    # The share of each cell inside the pupil's edge: 1 for a whole cell, less where the edge
    # cuts it, 0 outside. Holes and vanes are not in it.
    share: np.ndarray
    cut: tuple[np.ndarray, np.ndarray]  # rows and columns of the cells the edge cuts
    phasor: np.ndarray | None = None
    phase_waves: np.ndarray | None = None  # the phase the phasor has, in waves; 0 outside
    inside: np.ndarray | None = None  # True inside the pupil, and in the cells its edge cuts


class ResampledPupil(NamedTuple):
    """A wave's pupil on an even grid of direction cosines (``resampled_pupil``)."""

    samples: PupilSamples  # over the whole grid
    # The light through it, summed over the grid, for the transfer at zero frequency: each cell's
    # amplitude^2 times its ``share``, or where spider vanes are weighed into the cells (#413)
    # the light through them.
    power: float
    # How many cells wide the outline is along the rows (m) and the columns (l): a shift of as
    # many or more leaves nothing over itself.
    width: tuple[float, float]
    # Where the outline's two sides lie along the rows (m) and along the columns (l), for the
    # cells opposite sides cut (``_transfer``): ``_outline_sides``, each in cells of its axis.
    sides: tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
    # Samples per PUPIL_OVERSAMPLING along the rows (m) and the columns (l): 1, or more where
    # the grid is made finer across a narrow pupil (``FEWEST_SAMPLES_ACROSS``).
    finer: tuple[int, int]
    grid: PupilGrid


class _Triangles(NamedTuple):
    """The triangles between the rays, with what the pupil's quantities are in each: a plane."""

    # Each one's corners from the lowest m to the highest, and how much l changes per m along the
    # sides from the lowest to the middle, the middle to the highest, the lowest to the highest.
    corner_l: np.ndarray  # triangles x 3
    corner_m: np.ndarray
    slope: np.ndarray
    # Quantities x triangles: at the lowest corner (NaN for a triangle too flat to give them), and
    # their change per l and per m.
    value: np.ndarray
    per_l: np.ndarray
    per_m: np.ndarray


class PupilSurface:
    """A wave's pupil interpolated between its rays, with the wave's phase at ``common_point``;
    ``grid`` lays it out in cells (see ``resampled_pupil``)."""

    def __init__(
        self,
        wave: PupilWave,
        common_point: tuple[float, float],
        obstructed: bool = False,
        with_quadratic: bool = False,
    ) -> None:
        self.wavelength_mm = wave.wavelength_mm
        self.has_cylinder = wave.has_cylinder
        # A plane wave's phase at another point of the image plane differs by
        # (offset) . direction.
        shift_x = common_point[0] - wave.chief_point_mm[0]
        shift_y = common_point[1] - wave.chief_point_mm[1]
        if wave.tangent is not None:  # the cosines are along the tangent plane's axes (#570)
            shift_x, shift_y = wave.tangent.offsets(shift_x, shift_y)
        # The rays whose cells an obstruction covers whole go in with no light (#395): across the
        # cells at a body's edge the pupil falls from each ray's open share to nothing, so its
        # integral is the open area, not a staircase of whole cells.
        shaded = wave.shaded if wave.shaded is not None else PupilWave(wave.wavelength_nm)
        edge, edge_amplitude, edge_row, edge_column = _edge_samples(wave)
        cosine_l, cosine_m = (
            np.concatenate(each)
            for each in zip(wave.mtf_cosines, shaded.mtf_cosines, edge.mtf_cosines, strict=True)
        )
        phase_mm = np.concatenate(
            [wave.summed_phase_mm, shaded.summed_phase_mm, edge.summed_phase_mm]
        )
        row = np.concatenate([wave.row, shaded.row, edge_row])
        column = np.concatenate([wave.column, shaded.column, edge_column])
        phase_mm = phase_mm + shift_x * cosine_l + shift_y * cosine_m
        # With a cylindrical lens, or far from focus (``with_quadratic``, #440), the phase's
        # quadratic part, many waves of defocus or astigmatism, is put back exactly; only the
        # rest is interpolated.
        self.quadratic = QuadraticPart(
            cosine_l, cosine_m, phase_mm, wave.has_cylinder or with_quadratic
        )
        amplitude = np.concatenate(
            [wave.cosine_amplitude, np.zeros(shaded.phase_mm.size), edge_amplitude]
        )
        self.points = np.column_stack([cosine_l, cosine_m])
        without_quadratic = phase_mm - self.quadratic(cosine_l, cosine_m)
        # Far from focus the rest bends too: its smooth part is not interpolated either.
        self.smooth_part = None
        if with_quadratic:
            self.smooth_part = shifted_pupil.SmoothPart(cosine_l, cosine_m, without_quadratic)
            without_quadratic = without_quadratic - self.smooth_part.at_rays
        self.interpolate = LinearNDInterpolator(
            self.points, np.column_stack([without_quadratic, amplitude, row, column])
        )
        # The interpolation spans the rays' convex hull, so it would fill a hole in the light (an
        # obstruction's shadow, #374): a place whose nearest ray of the grid is in one is outside.
        # Only with an obstruction: rays lost inside the pupil for another reason (total internal
        # reflection, a cut that is not convex) are filled in, as before #374.
        self.holes = grid_holes(row, column) if obstructed else np.zeros((1, 1), dtype=bool)
        # The rays' light over what their weighed amplitudes squared make of it: the vanes are
        # spread over the cells, so |phasor|^2 counts a cell they cover in part by the square
        # of its share left open, where its light is the share itself.
        self.vane_shortfall = 1.0
        if wave.open_share.size:
            light = wave.amplitude**2
            self.vane_shortfall = float(
                np.sum(light * wave.open_share) / np.sum(light * wave.open_share**2)
            )

    @cached_property
    def triangles(self) -> _Triangles:
        """The interpolation's triangles, for the grids that go through them one by one."""
        corners = self.interpolate.tri.simplices
        order = np.argsort(self.points[corners, 1], axis=1, kind="stable")
        corners = np.take_along_axis(corners, order, axis=1)
        corner_l, corner_m = self.points[corners, 0], self.points[corners, 1]
        values = np.moveaxis(self.interpolate.values[corners], 2, 0)  # quantity, triangle, corner
        with np.errstate(divide="ignore", invalid="ignore"):  # a side along l: never asked for
            slope = np.column_stack(
                [
                    (corner_l[:, to] - corner_l[:, start]) / (corner_m[:, to] - corner_m[:, start])
                    for start, to in ((0, 1), (1, 2), (0, 2))
                ]
            )
            l1, l2 = (corner_l[:, corner] - corner_l[:, 0] for corner in (1, 2))
            m1, m2 = (corner_m[:, corner] - corner_m[:, 0] for corner in (1, 2))
            area = l1 * m2 - l2 * m1
            v1, v2 = (values[..., corner] - values[..., 0] for corner in (1, 2))
            per_l, per_m = (v1 * m2 - v2 * m1) / area, (l1 * v2 - l2 * v1) / area
        flat = np.abs(area) <= 1e-9 * (
            np.ptp(corner_l, axis=1) ** 2 + np.ptp(corner_m, axis=1) ** 2
        )
        value = np.where(flat, np.nan, values[..., 0])
        return _Triangles(corner_l, corner_m, slope, value, per_l, per_m)

    def light(self, samples: PupilSamples) -> float:
        """The light through the pupil, given its samples over a whole grid: the transfer at zero
        frequency."""
        return float(np.sum(samples.share * samples.amplitude**2)) * self.vane_shortfall

    def grid(self, frequency_step: float) -> PupilGrid:
        """The grid for a step in frequency, over the whole pupil."""
        spacing = self.wavelength_mm * frequency_step / PUPIL_OVERSAMPLING
        cosine_l, cosine_m = self.points.T
        finer_l, finer_m = (
            _finer(np.ptp(cosines), spacing) if self.has_cylinder else 1
            for cosines in (cosine_l, cosine_m)
        )
        along_l, along_m = (
            np.arange(cosines.min(), cosines.max() + 0.5 * spacing / finer, spacing / finer)
            for cosines, finer in ((cosine_l, finer_l), (cosine_m, finer_m))
        )
        return PupilGrid(self, along_l, along_m, spacing, (finer_m, finer_l))


class PupilGrid:
    """A wave's pupil in the cells of an even grid about the places ``along_l`` (its columns) and
    ``along_m`` (its rows), worked out some rows at a time (``rows``)."""

    def __init__(
        self,
        surface: PupilSurface,
        along_l: np.ndarray,
        along_m: np.ndarray,
        spacing: float,
        finer: tuple[int, int],
    ) -> None:
        self.surface, self.along_l, self.along_m = surface, along_l, along_m
        self.spacing, self.finer = spacing, finer
        finer_m, finer_l = finer
        self.width_l, self.width_m = spacing / finer_l, spacing / finer_m
        points = surface.points
        # ``ResampledPupil.width`` and ``ResampledPupil.sides``.
        self.width = (
            np.ptp(points[:, 1]) * finer_m / spacing,
            np.ptp(points[:, 0]) * finer_l / spacing,
        )
        self.sides = (
            _outline_sides(points, along_l, along_m, self.width_l, self.width_m),
            _outline_sides(points[:, ::-1], along_m, along_l, self.width_m, self.width_l),
        )

    def moved(self, axis: int, cells: float) -> PupilGrid:
        """This grid with every cell moved by ``cells`` of them along ``axis`` (0: m, 1: l)."""
        along_l, along_m = self.along_l, self.along_m
        if axis == 0:
            along_m = along_m + cells * self.width_m
        else:
            along_l = along_l + cells * self.width_l
        return PupilGrid(self.surface, along_l, along_m, self.spacing, self.finer)

    def rows(self, first: int, last: int, limit_only: bool = False) -> PupilSamples:
        """The pupil in the rows from ``first`` up to ``last`` (or the grid's end), without its
        phase if ``limit_only``."""
        surface = self.surface
        last = min(last, self.along_m.size)
        # Two rows more each way: a cell outside is continued from the two next to it.
        above, below = min(first, 2), min(self.along_m.size - last, 2)
        along_m = self.along_m[first - above : last + below]
        share, cut = _share_of_cells(*self.sides[0], first - above, last + below)
        # Of the interpolated phase, amplitude, row and column, those needed.
        needed = [1] if limit_only else [0, 1]
        if surface.holes.any():
            needed += [2, 3]
        values = self._by_triangles(along_m, needed)
        # Whether a place on the outline itself is inside is the interpolator's to say, as are the
        # values in a triangle too flat for its plane.
        lost = np.nonzero(np.isnan(values[0]) & (share == 1.0))
        row, column = (np.concatenate(each) for each in zip(cut, lost))
        if surface.smooth_part is None or limit_only:
            exact = surface.interpolate(self.along_l[column], along_m[row])
            for each, quantity in zip(values, needed):
                each[row, column] = exact[:, quantity]
            _continue_outward(values, *cut)
        else:
            # Far from focus those few are continued from the cells next to them too: asked for
            # the first time, the interpolator takes 0.3 s to get ready, half the MTF's time.
            _continue_outward(values, row, column)
        own = slice(above, above + last - first)
        by_quantity = {quantity: each[own] for quantity, each in zip(needed, values)}
        share = share[own]
        inside = None
        if surface.holes.any() or not limit_only:
            inside = np.isfinite(by_quantity[1]) & (share > 0.0)
        if surface.holes.any():
            row, column = (
                np.clip(np.rint(np.nan_to_num(by_quantity[quantity])).astype(int), 0, most - 1)
                for quantity, most in zip((2, 3), surface.holes.shape)
            )
            inside &= ~surface.holes[row, column]
        # Continued past the edge, the amplitude may cross 0; NaN, outside, gives 0 too.
        amplitude = np.fmax(by_quantity[1], 0.0, out=by_quantity[1])
        if inside is not None:
            amplitude, share = np.where(inside, amplitude, 0.0), np.where(inside, share, 0.0)
        kept = (cut[0] >= above) & (cut[0] < above + last - first)
        row, column = cut[0][kept] - above, cut[1][kept]
        kept = (share[row, column] > 0.0) & (share[row, column] < 1.0)
        cut = (row[kept], column[kept])
        if limit_only:
            return PupilSamples(amplitude, share, cut)
        grid_l, grid_m = np.meshgrid(self.along_l, self.along_m[first:last])
        phase = by_quantity[0] + surface.quadratic(grid_l, grid_m)
        if surface.smooth_part is not None:
            phase += surface.smooth_part.on_grid(self.along_l, self.along_m[first:last])
        phase = np.where(inside, phase, 0.0)
        phasor = amplitude * np.exp(2j * np.pi * phase / surface.wavelength_mm)
        return PupilSamples(amplitude, share, cut, phasor, phase / surface.wavelength_mm, inside)

    def _by_triangles(self, along_m: np.ndarray, quantities: list[int]) -> list[np.ndarray]:
        """The interpolated ``quantities`` in the rows at ``along_m``, NaN outside the rays: in
        each row a triangle covers one run of cells, along which a quantity changes evenly. That is
        many times faster than finding each place's triangle."""
        triangles, columns = self.surface.triangles, self.along_l.size
        size = along_m.size * columns
        # Every pair of a triangle and a row it crosses.
        begin, end = (np.searchsorted(along_m, triangles.corner_m[:, corner]) for corner in (0, 2))
        crossed = np.flatnonzero(end > begin)
        count = end[crossed] - begin[crossed]
        triangle = np.repeat(crossed, count)
        row = np.arange(triangle.size) + np.repeat(begin[crossed] - np.cumsum(count) + count, count)
        height = along_m[row]

        def side(corner: int, slope: int) -> np.ndarray:
            """The first cell at or past the side from ``corner`` up. The two triangles of a side
            work it out alike to the last bit, so no cell between them is lost."""
            up = height - triangles.corner_m[triangle, corner]
            place = triangles.corner_l[triangle, corner] + up * triangles.slope[triangle, slope]
            return np.ceil((place - self.along_l[0]) / self.width_l)

        with np.errstate(invalid="ignore"):  # a side along l, which no row crosses
            short = np.where(height < triangles.corner_m[triangle, 1], side(0, 0), side(1, 1))
            sides = np.clip([short, side(0, 2)], 0, columns).astype(int) + row * columns
        begin, end = sides.min(axis=0), sides.max(axis=0)
        order = np.flatnonzero(end > begin)
        order = order[np.argsort(begin[order], kind="stable")]
        begin, end, triangle, row, height = (
            each[order] for each in (begin, end, triangle, row, height)
        )
        # The runs one after another, with a gap (perhaps of no cells) before each and at the end.
        reached = np.concatenate([[0], np.maximum.accumulate(end)])
        begin = np.minimum(np.maximum(begin, reached[:-1]), reached[1:])
        lengths = np.empty(2 * begin.size + 1, dtype=int)
        lengths[0::2] = np.concatenate([begin, [size]]) - reached
        lengths[1::2] = reached[1:] - begin
        found = []
        for quantity in quantities:
            per_l = triangles.per_l[quantity, triangle]
            at_start, per_cell = np.full(lengths.size, np.nan), np.zeros(lengths.size)
            at_start[1::2] = (
                triangles.value[quantity, triangle]
                + per_l * (self.along_l[0] - triangles.corner_l[triangle, 0])
                + triangles.per_m[quantity, triangle] * (height - triangles.corner_m[triangle, 0])
            )
            per_cell[1::2] = per_l * self.width_l
            values = np.repeat(per_cell, lengths).reshape(along_m.size, columns)
            values *= np.arange(columns)
            values += np.repeat(at_start, lengths).reshape(along_m.size, columns)
            found.append(values)
        return found


def resampled_pupil(
    surface: PupilSurface, frequency_step: float, limit_only: bool = False
) -> ResampledPupil:
    """The pupil on an even grid of direction cosines (rows along m, columns along l): a
    phasor of the wave's amplitude, and of its phase at the ``surface``'s point, inside the pupil,
    and 0 outside (with ``limit_only``, without the phase). A cell that spider vanes cover in part
    has the share they leave open (``PupilWave.open_share``, #413).

    A cell the pupil's edge cuts (the convex outline of the rays) has the whole amplitude, and
    apart from it the share of it inside (``PupilSamples.share``, ``_transfer``). Where its
    centre is outside the edge, its values are continued from inside (``_continue_outward``).

    The grid's spacing is wavelength x ``frequency_step`` / PUPIL_OVERSAMPLING, so a shift of
    PUPIL_OVERSAMPLING samples is one step in frequency at this wavelength. With a cylindrical
    lens it is a whole number of times finer along a way the pupil is narrow, so that it has at
    least ``FEWEST_SAMPLES_ACROSS`` samples across (``ResampledPupil.finer``): a shift along it is
    then that many times as many samples. The MTF along the wide way sums over the narrow one,
    which a few samples would get wrong (#400).

    Vanes weighed into the cells are spread over a cell or two, so the phasor's |phasor|^2
    summed falls short of the light through them; ``power`` is then that light (the whole
    cells' |amplitude|^2 times the share left open). Laid over itself shifted by more than a vane's
    width, the spread vanes overlap as the sharp ones do: a strip crossing another, its
    integral times the other's.
    """
    grid = surface.grid(frequency_step)
    pupil = grid.rows(0, grid.along_m.size, limit_only)
    return ResampledPupil(pupil, surface.light(pupil), grid.width, grid.sides, grid.finer, grid)


def smooth_pupil(
    surface: PupilSurface, default_step: float, finer: int
) -> shifted_pupil.SmoothPupil:
    """The pupil on a grid ``finer`` times finer than the default one, its phase in three parts."""
    smooth_part = surface.smooth_part
    assert smooth_part is not None  # made ``with_quadratic``
    grid = surface.grid(default_step / finer)
    samples = grid.rows(0, grid.along_m.size)
    grid_l, grid_m = np.meshgrid(grid.along_l, grid.along_m)
    fitted_mm = surface.quadratic(grid_l, grid_m)
    fitted_mm += smooth_part.on_grid(grid.along_l, grid.along_m)
    rest_waves = samples.phase_waves - fitted_mm / surface.wavelength_mm
    return shifted_pupil.SmoothPupil(
        samples.amplitude,
        np.where(samples.inside, rest_waves, 0.0),
        samples.inside,
        grid.along_l,
        grid.along_m,
        surface.quadratic,
        smooth_part,
        surface.wavelength_mm,
        surface.light(samples),
        grid.sides,
    )


def _share_inside(
    points: np.ndarray, along_l: np.ndarray, along_m: np.ndarray, width_l: float, width_m: float
) -> np.ndarray:
    """The share of each cell of a grid (``width_l`` by ``width_m`` about each place of
    ``along_l`` and ``along_m``; rows along m) inside the convex outline of ``points``
    (n x 2: l, m). Exact along m, and sampled at ``SHARE_COLUMNS`` places across the cell in l."""
    sides = _outline_sides(points, along_l, along_m, width_l, width_m)
    return _share_of_cells(*sides, 0, along_m.size)[0]


def _share_of_cells(
    low: np.ndarray, high: np.ndarray, first: int, last: int
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """``_share_inside`` for the rows from ``first`` up to ``last``, given the outline's two sides
    in each column (``_outline_sides``); and the rows (from ``first``) and columns of the cells a
    side may cut. Only those are sampled: the others are whole or empty."""
    place = np.arange(first, last)[:, None]
    whole = (place - 0.5 >= low.max(axis=1)) & (place + 0.5 <= high.min(axis=1))
    empty = (place - 0.5 >= high.max(axis=1)) | (place + 0.5 <= low.min(axis=1))
    share = whole.astype(float)
    row, column = np.nonzero(~(whole | empty))
    middle = (row + first)[:, None]
    inside = np.minimum(high[column], middle + 0.5) - np.maximum(low[column], middle - 0.5)
    part = np.clip(inside, 0.0, None).mean(axis=1)
    part[part > 1.0 - 1e-9] = 1.0  # whole cells, exactly
    share[row, column] = part
    return share, (row[part > 0.0], column[part > 0.0])


def _outline_sides(
    points: np.ndarray,
    across: np.ndarray,
    along: np.ndarray,
    width_across: float,
    width_along: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The two sides of the convex outline of ``points`` (n x 2: across, along) at SHARE_COLUMNS
    places across each cell of ``across`` (``width_across`` wide): the lowest and the highest place
    along the other axis there, in cells of ``along`` (``width_along``) from its first. Beyond the
    outline's ends the highest is minus infinity: nothing is inside."""
    corners = points[ConvexHull(points).vertices]  # anticlockwise
    corners = np.roll(corners, -int(np.argmin(corners[:, 0])), axis=0)
    rightmost = int(np.argmax(corners[:, 0]))
    lower = corners[: rightmost + 1]  # the outline's two sides, each from left to right
    upper = np.vstack([corners[rightmost:], corners[:1]])[::-1]
    places = (np.arange(SHARE_COLUMNS) + 0.5) / SHARE_COLUMNS - 0.5
    at = across[:, None] + places * width_across
    low, high = (
        (np.interp(at, side[:, 0], side[:, 1]) - along[0]) / width_along for side in (lower, upper)
    )
    high[(at < corners[0, 0]) | (at > corners[rightmost, 0])] = -np.inf
    return low, high


def _continue_outward(values: list[np.ndarray], rows: np.ndarray, columns: np.ndarray) -> None:
    """Give each of ``values`` (one quantity's rows x columns each, all NaN at the same places
    outside the rays) at those of the cells ``rows``, ``columns`` that are outside: continued in a
    straight line from the two places next to it in any of the eight directions (their mean, where
    several have two), or failing that the mean of the places beside it. A place with none beside
    it stays NaN."""
    outside = ~np.isfinite(values[0][rows, columns])
    rows, columns = rows[outside], columns[outside]
    steps = [(down, right) for down in (-1, 0, 1) for right in (-1, 0, 1) if down or right]

    def beside(each: np.ndarray, distance: int) -> np.ndarray:
        """The values ``distance`` cells away in the eight directions; NaN off the grid."""
        row, column = (
            place + distance * np.array(step)[:, None]
            for place, step in zip((rows, columns), zip(*steps))
        )
        on_grid = (row >= 0) & (row < each.shape[0]) & (column >= 0) & (column < each.shape[1])
        there = each[np.where(on_grid, row, 0), np.where(on_grid, column, 0)]
        return np.where(on_grid, there, np.nan)

    for each in values:
        flat = beside(each, 1)
        straight = 2.0 * flat - beside(each, 2)
        straight_count, flat_count = (np.isfinite(one).sum(axis=0) for one in (straight, flat))
        with np.errstate(invalid="ignore"):  # 0 / 0: nothing to continue from
            each[rows, columns] = np.where(
                straight_count > 0,
                np.nansum(straight, axis=0) / np.maximum(straight_count, 1),
                np.nansum(flat, axis=0) / flat_count,
            )


def _edge_samples(wave: PupilWave) -> tuple[PupilWave, np.ndarray, np.ndarray, np.ndarray]:
    """The rays on the pupil's edge (``PupilWave.edge``; none if not traced), each with the
    amplitude the MTF's pupil has there and the grid place of the nearest ray of the grid.
    The amplitude is the edge ray's own times what the nearest ray's is multiplied by
    (``PupilWave.cosine_amplitude``: how its rays spread in (l, m), and the share of its cell
    the vanes leave open), as neither can be worked out from rays round the edge alone."""
    edge = wave.edge
    if edge is None or not wave.cosine_l.size:
        empty = np.empty(0, dtype=int)
        return PupilWave(wave.wavelength_nm), np.empty(0), empty, empty
    grid = cKDTree(np.column_stack(wave.mtf_cosines))
    _, nearest = grid.query(np.column_stack(edge.mtf_cosines))
    factor = np.divide(
        wave.cosine_amplitude,
        wave.amplitude,
        out=np.zeros(wave.amplitude.size),
        where=wave.amplitude > 0.0,
    )
    return edge, edge.amplitude * factor[nearest], wave.row[nearest], wave.column[nearest]


def _finer(width: float, spacing: float) -> int:
    """How many times finer than ``spacing`` a grid must be to have ``FEWEST_SAMPLES_ACROSS``
    samples across ``width`` (1 if it has them already)."""
    return max(1, math.ceil(FEWEST_SAMPLES_ACROSS * spacing / width)) if width > 0.0 else 1


def laid_over(
    ahead: np.ndarray, behind: np.ndarray, by: tuple[int, int], row_count: int
) -> tuple[np.ndarray, np.ndarray]:
    """The first ``row_count`` rows of ``behind`` (or as many as there are), and the cells of
    ``ahead`` that lie on them when it is ``by`` (rows, columns) further on (views)."""
    rows = max(min(row_count, ahead.shape[0] - by[0], behind.shape[0]), 0)
    columns = behind.shape[1] - by[1]
    return ahead[by[0] : by[0] + rows, by[1] : by[1] + columns], behind[:rows, :columns]


def strip_products(
    ahead: PupilSamples,
    behind: PupilSamples,
    by: tuple[int, int],
    row_count: int,
    axis: int,
    shift: float,
    sides: tuple[np.ndarray, np.ndarray],
    first: int = 0,
    with_limit: bool = True,
) -> tuple[float, complex]:
    """The sums over a strip's ``row_count`` rows of ``ahead`` times ``behind``, ``by`` cells
    apart, each product for the light in both cells (``_share_in_both``): of the amplitudes (the
    diffraction limit; NaN without ``with_limit``) and of the phasors (NaN without them). ``first``
    is the grid's row of the strip's first. Most cells are whole in both, so all are summed as
    whole, and what is missing from the few the outline cuts is taken off."""
    amplitudes = laid_over(ahead.amplitude, behind.amplitude, by, row_count)
    phasors = None
    if ahead.phasor is not None and behind.phasor is not None:
        phasors = laid_over(ahead.phasor, behind.phasor, by, row_count)
    rows, columns = amplitudes[1].shape
    # The cells of ``behind`` where either pupil is cut, each once.
    row, column = behind.cut
    on = (row < rows) & (column < columns)
    row, column = row[on], column[on]
    other_row, other_column = ahead.cut[0] - by[0], ahead.cut[1] - by[1]
    on = (other_row >= 0) & (other_row < rows) & (other_column >= 0) & (other_column < columns)
    other_row, other_column = other_row[on], other_column[on]
    share = behind.share[other_row, other_column]
    only_ahead = (share == 0.0) | (share == 1.0)
    row = np.concatenate([row, other_row[only_ahead]])
    column = np.concatenate([column, other_column[only_ahead]])
    there, here = ahead.share[row + by[0], column + by[1]], behind.share[row, column]
    place, across = (row + first, column) if axis == 0 else (column, row + first)
    missing = 1.0 - _share_in_both(there, here, shift, *sides, place, across)
    limit = np.nan
    if with_limit:
        limit = np.einsum("ij,ij->", *amplitudes)
        limit -= np.sum(amplitudes[0][row, column] * amplitudes[1][row, column] * missing)
    if phasors is None:
        return float(limit), complex(np.nan)
    transfer = np.einsum("ij,ij->", phasors[0], np.conj(phasors[1]))
    transfer -= np.sum(phasors[0][row, column] * np.conj(phasors[1][row, column]) * missing)
    return float(limit), complex(transfer)


def _share_in_both(
    share_ahead: np.ndarray,
    share_behind: np.ndarray,
    shift: float,
    low: np.ndarray,
    high: np.ndarray,
    place: np.ndarray,
    across: np.ndarray,
) -> np.ndarray:
    """How much of each of some cells is inside both the pupil and the pupil shifted by ``shift``
    cells along an axis, given the shares of the cells laid over each other
    (``PupilSamples.share``), the outline's two sides (``ResampledPupil.sides``) and where the
    cells of ``share_behind`` are: at ``place`` along the shift and ``across`` it.

    Where the edge cuts at most one of the two cells, that is the smaller of their shares inside
    the edge. Where it cuts both, it is the part of the cell inside both the outline and the
    outline shifted: the smaller share where one side cuts both, but less where opposite sides
    do, as at the ends of the overlap and all along a narrow pupil turned to the shift."""
    both = np.minimum(share_ahead, share_behind)
    cut_ahead, cut_behind = ((share > 0.0) & (share < 1.0) for share in (share_ahead, share_behind))
    cut = np.flatnonzero(cut_ahead & cut_behind)
    place, across = place[cut][:, None], across[cut]
    bottom = np.maximum(low[across], place - 0.5)
    top = np.minimum(high[across] - shift, place + 0.5)
    both[cut] = np.minimum(both[cut], np.clip(top - bottom, 0.0, None).mean(axis=1))
    return both
