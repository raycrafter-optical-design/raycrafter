"""The diffraction MTF of light far from focus, worked out frequency by frequency (#440).

Where a wavefront changes by more than ``pupil_wave.LARGEST_PHASE_STEP_WAVES`` from ray to ray,
the pupil on a grid has the wrong phase between the rays, and the MTF's usual sum (``mtf``) cannot
be trusted. Two things put that right, as for a cylindrical lens (``cylinder_wavefront``):

- **The phase in three parts.** Most of it is defocus and astigmatism: a quadratic, fitted and put
  back exactly (``QuadraticPart``). So is a polynomial through what that leaves
  (``SmoothPart``). Only the rest, a fraction of a wave, is interpolated.
- **The check is of the product.** At frequency f the pupil is laid over itself shifted by
  wavelength x f, and what is summed has the *difference* of the two phases, which changes
  slowly for a small shift. Each frequency is checked on its own.

Far from focus the MTF has faded within a step or two of the usual frequencies, so it is worked
out at others, up to where the geometric MTF fades (``geometric_mtf.frequencies``). A grid of which
such small shifts are a whole number of samples would have 10^7 of them. Here the pupil is
sampled on the usual grid, and the shifted one looked up between the samples: the fitted
parts' differences under a shift are known exactly (the quadratic's is a plane), and the rest and
the amplitude are read off in a straight line. Where that grid does not resolve the product, one twice as fine may.

It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import NamedTuple

import numpy as np
from numpy.polynomial.legendre import legvander, legvander2d
from scipy.interpolate import CubicSpline

from raycrafter.core.cylinder_wavefront import QuadraticPart
from raycrafter.core.pupil_wave import LARGEST_PHASE_STEP_WAVES

# The grids tried, as how many times finer than the usual one. ``ideal_lens_behind_aberrated_singlet``
# (evaluation) needs the second for the upper half of its curves.
GRIDS = (1, 2)
# The frequencies the curves are worked out at (``worked_out``). Between them the complex OTF is
# smooth, also through the sharp nulls the MTF has far from focus, which a straight line
# between two points would cut off. Against 800 frequencies this many put the curves of six
# designs within 0.0015. They lie closer together near 0, where a few rays that land far out make
# a curve fall steeply: evenly spaced, as many were 0.014 off there.
WORKED_OUT_FREQUENCIES = 51
CLOSER_NEAR_ZERO = 1.5
DRAWN_FREQUENCIES = 801  # of the curves read off between them
# Of the frequencies of ``worked_out`` the phase's steps are looked at for every CHECK_EVERY-th, and
# for those between only before the first that fails: they grow smoothly with the shift. Not so for
# frequencies a caller gives, which may lie anywhere: past the cutoff there is no light left, so
# nothing fails there. Each of those is looked at.
CHECK_EVERY = 5
REACH_CHECKS = 4  # ``FarFromFocus.resolves_up_to``
# The degree of ``SmoothPart``, fitted to every SMOOTH_PART_EVERY-th ray.
SMOOTH_PART_DEGREE = 8
SMOOTH_PART_EVERY = 4


class SmoothPupil(NamedTuple):
    """A wave's pupil on an even grid of direction cosines, rows along m and columns along l, with
    its phase in three parts."""

    amplitude: np.ndarray  # whole in the cells the pupil's edge cuts; 0 outside
    rest_waves: np.ndarray  # the phase less the two parts below (waves; 0 outside)
    inside: np.ndarray  # True inside the pupil, and in the cells its edge cuts
    along_l: np.ndarray
    along_m: np.ndarray
    quadratic: QuadraticPart  # in mm
    smooth_part: SmoothPart  # in mm
    wavelength_mm: float
    power: float  # the light through it: the sum the transfer is 1 at
    # The outline's two sides along the rows and along the columns (``mtf_pupil.ResampledPupil.sides``).
    sides: tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


class SmoothPart:
    """A polynomial in the pupil's cosines (l, m) through what the quadratic leaves of a wave's
    phases: its coma, spherical aberration and so on. It is taken out before the phase is
    interpolated, between the rays and between the samples of the grid, and put back exactly. A
    straight line between two places cuts across a phase that bends by d waves by up to d / 8,
    always to the same side: with d = 0.4 between the rays
    (``ideal_lens_behind_aberrated_singlet``) that put an MTF 0.0065 off."""

    def __init__(self, cosine_l: np.ndarray, cosine_m: np.ndarray, phase_mm: np.ndarray) -> None:
        self._middle = [0.5 * (each.min() + each.max()) for each in (cosine_l, cosine_m)]
        self._half = [max(0.5 * np.ptp(each), 1e-300) for each in (cosine_l, cosine_m)]
        degree = SMOOTH_PART_DEGREE
        kept = np.add.outer(np.arange(degree + 1), np.arange(degree + 1)) <= degree
        basis = legvander2d(*self._scaled(cosine_l, cosine_m), [degree, degree])[:, kept.ravel()]
        self._coefficients = np.zeros(kept.shape)
        fitted = slice(None, None, SMOOTH_PART_EVERY)
        if phase_mm[fitted].size >= 4 * basis.shape[1]:  # else too few rays: nothing taken out
            self._coefficients[kept] = np.linalg.lstsq(basis[fitted], phase_mm[fitted], rcond=None)[
                0
            ]
        self.at_rays = basis @ self._coefficients[kept]

    def _scaled(self, *cosines: np.ndarray) -> list[np.ndarray]:
        """The cosines l and m with the pupil from -1 to 1."""
        return [
            (each - middle) / half for each, middle, half in zip(cosines, self._middle, self._half)
        ]

    def on_grid(self, along_l: np.ndarray, along_m: np.ndarray) -> np.ndarray:
        """Its values on a grid, rows along m and columns along l (mm)."""
        along_l, along_m = self._scaled(along_l, along_m)
        degree = SMOOTH_PART_DEGREE
        return legvander(along_m, degree) @ self._coefficients.T @ legvander(along_l, degree).T

    def changes(
        self, along_l: np.ndarray, along_m: np.ndarray, axis: int
    ) -> Callable[[float, int], np.ndarray]:
        """A function of a shift along m (``axis`` 0) or l (1): how much it changes under it (mm),
        for the grid's first so many places along the shift (columns) and all across it (rows)."""
        scaled = self._scaled(along_l, along_m)
        coefficients = self._coefficients if axis == 0 else self._coefficients.T
        along, half = scaled[1 - axis], self._half[1 - axis]
        across = legvander(scaled[axis], SMOOTH_PART_DEGREE) @ coefficients
        here = legvander(along, SMOOTH_PART_DEGREE)

        def change(shift: float, count: int) -> np.ndarray:
            there = legvander(along[:count] + shift / half, SMOOTH_PART_DEGREE)
            return across @ (there - here[:count]).T

        return change


def worked_out(highest: float) -> np.ndarray:
    """The frequencies (cycles/mm) from 0 to ``highest`` the OTF is worked out at."""
    return highest * np.linspace(0.0, 1.0, WORKED_OUT_FREQUENCIES) ** CLOSER_NEAR_ZERO


def modulation_between(
    frequency: np.ndarray, transfer: np.ndarray, drawn: np.ndarray
) -> np.ndarray:
    """The size of the OTF at the ``drawn`` frequencies, by a spline through its complex values
    ``transfer`` at ``frequency``; NaN beyond the last of those."""
    modulation = np.full(drawn.size, np.nan)
    if frequency.size < 2:
        return modulation
    # Turned so that its phase starts flat, as if the image lay about its middle: smoother.
    turn = np.angle(transfer[1] / transfer[0]) / frequency[1]
    spline = CubicSpline(frequency, transfer * np.exp(-1j * turn * frequency))
    within = drawn <= frequency[-1]
    modulation[within] = np.abs(spline(drawn[within]))
    return modulation


class FarFromFocus:
    """One wave's OTF at any frequencies its pupil resolves. ``pupil_on_grid`` gives the pupil
    on a grid a number of times finer than the usual one; it is asked only for those needed."""

    def __init__(self, pupil_on_grid: Callable[[int], SmoothPupil]) -> None:
        pupil_on_grid = cache(pupil_on_grid)
        self._shifted = cache(lambda finer, axis: _ShiftedPupil(pupil_on_grid(finer), axis))

    def resolves_up_to(self, highest: float, axis: int) -> bool:
        """True if the GRIDS resolve the product at frequencies up to ``highest`` (cycles/mm), looked
        at in REACH_CHECKS even steps. Not at the highest alone: the further the pupil is shifted,
        the less of it is laid over itself, so a high frequency may be resolved and one below it
        not."""
        return all(
            any(self._shifted(finer, axis).resolves(frequency) for finer in GRIDS)
            for frequency in highest * np.arange(REACH_CHECKS, 0, -1) / REACH_CHECKS
        )

    def transfers(
        self, frequency: np.ndarray, axis: int, check_every: int = 1
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """The OTF along one pupil axis (0: rows, tangential; 1: columns, sagittal) at each
        frequency (cycles/mm, increasing); the same with no phase, for the diffraction limit; and
        how many of the frequencies, from the first, are resolved. The OTF is 0 from there on.
        ``check_every``: CHECK_EVERY for frequencies as close together as ``worked_out``'s."""
        transfer, limit = np.zeros(frequency.size, complex), np.zeros(frequency.size)
        done = 0
        for finer in GRIDS:
            shifted = self._shifted(finer, axis)
            resolved = shifted.resolved_count(frequency, done, check_every)
            for index in range(done, resolved):
                transfer[index], limit[index] = shifted.sums(frequency[index])
            done = resolved
            if done == frequency.size:
                break
        coarsest = self._shifted(GRIDS[0], axis)
        for index in range(done, frequency.size):
            limit[index] = coarsest.sums(frequency[index], with_phase=False)[1]
        return transfer, limit, done


class _ShiftedPupil:
    """A pupil and itself shifted along one axis, looked up between the samples."""

    def __init__(self, pupil: SmoothPupil, axis: int) -> None:
        # Laid out with the shift along the columns, so that a shifted row is contiguous. Single
        # precision is some 1e-7 of a sum, and twice as fast.
        turn = (lambda values: values.T.copy()) if axis == 0 else (lambda values: values)
        inside, own = turn(pupil.inside), turn(pupil.amplitude)
        self.low, self.high = pupil.sides[axis]  # rows x places across each
        self.column = np.arange(inside.shape[1], dtype=np.int16)  # quick to compare
        # In each row, the lowest and the highest place of either side of the outline.
        self.low_ends, self.high_ends = (
            (side.min(axis=1)[:, None], side.max(axis=1)[:, None]) for side in (self.low, self.high)
        )
        self.amplitude = own.astype(np.float32)
        # The amplitude to look up between the last sample inside and the next, which may be
        # outside. Past the outline only: into an obstruction's shadow it falls to 0 as it is.
        beyond = self._share_in_both(0.0) == 0.0
        # Those looked up have a column more than the grid, for a straight side in its last one.
        beyond, inside, own_further, rest = (
            np.pad(each, ((0, 0), (0, 1)), constant_values=outside)
            for each, outside in (
                (beyond, True),
                (inside, False),
                (own, 0.0),
                (turn(pupil.rest_waves), 0.0),
            )
        )
        carried = np.maximum(_one_sample_further(own_further, inside), 0.0)
        self.amplitude_further = np.where(beyond, carried, own_further).astype(np.float32)
        self.rest = _one_sample_further(rest, inside).astype(np.float32)
        self.along, self.across = (
            (pupil.along_m, pupil.along_l) if axis == 0 else (pupil.along_l, pupil.along_m)
        )
        _, slope_l, slope_m, bend_l, self.cross, bend_m = (
            pupil.quadratic.coefficients / pupil.wavelength_mm
        )
        self.slope, self.bend = (slope_m, bend_m) if axis == 0 else (slope_l, bend_l)
        self.smooth_change_mm = pupil.smooth_part.changes(pupil.along_l, pupil.along_m, axis)
        self.wavelength_mm, self.power = pupil.wavelength_mm, pupil.power
        self.spacing = self.along[1] - self.along[0]
        self.spacing_across = self.across[1] - self.across[0]

    def _ahead(self, values: np.ndarray, shift: float) -> np.ndarray:
        """``values`` a ``shift`` (in cosine) further along each row, for as many columns as
        have them."""
        whole = int(shift // self.spacing)
        part = np.float32(shift / self.spacing - whole)
        kept = max(self.along.size - whole, 0)
        near, far = values[:, whole : whole + kept], values[:, whole + 1 : whole + 1 + kept]
        return (1 - part) * near + part * far

    def _product(self, shift: float) -> tuple[np.ndarray, np.ndarray]:
        """The product's amplitude, and the change of the rest of its phase (waves)."""
        amplitude = self._ahead(self.amplitude_further, shift)
        kept = amplitude.shape[1]
        change = self._ahead(self.rest, shift) - self.rest[:, :kept]
        change += (self.smooth_change_mm(shift, kept) / self.wavelength_mm).astype(np.float32)
        in_both = self._share_in_both(shift / self.spacing)[:, :kept]
        return amplitude * self.amplitude[:, :kept] * in_both, change

    def _share_in_both(self, shift_samples: float) -> np.ndarray:
        """The share of each cell inside both the pupil's outline and the outline shifted: exact
        along the shift, which need not be a whole number of samples as in ``mtf``."""
        lowest_high, highest_high = (each - shift_samples for each in self.high_ends)

        def between(first: np.ndarray, last: np.ndarray) -> np.ndarray:
            """True for each row's columns from ``first`` to ``last`` (whole numbers)."""
            first, last = (
                np.clip(each, -1, self.column.size).astype(np.int16) for each in (first, last)
            )
            return (self.column >= first) & (self.column <= last)

        # Each row's columns the outline's sides leave whole, and those they reach at all.
        whole = between(np.ceil(self.low_ends[1] + 0.5), np.floor(lowest_high - 0.5))
        reached = between(np.floor(self.low_ends[0] + 0.5), np.ceil(highest_high - 0.5))
        share = whole.astype(np.float32)
        rows, columns = np.nonzero(reached & ~whole)
        place = columns[:, None]
        far_side = self.high[rows] - shift_samples
        both = np.minimum(far_side, place + 0.5) - np.maximum(self.low[rows], place - 0.5)
        share[rows, columns] = np.clip(both, 0.0, None).mean(axis=1)
        return share

    def resolves(self, frequency: float) -> bool:
        """True if the product's phase changes by no more than ``LARGEST_PHASE_STEP_WAVES``
        between neighbouring samples with light."""
        shift = frequency * self.wavelength_mm
        product, change = self._product(shift)
        lit = product > 0.0
        # The quadratic part's change is a plane: a constant step along each way.
        plane_steps = (
            self.cross * shift * self.spacing_across,
            2.0 * self.bend * shift * self.spacing,
        )
        for grid_axis, plane_step in enumerate(plane_steps):
            both = lit[1:] & lit[:-1] if grid_axis == 0 else lit[:, 1:] & lit[:, :-1]
            steps = np.abs(np.diff(change, axis=grid_axis) + plane_step)
            if steps.max(initial=0.0, where=both) > LARGEST_PHASE_STEP_WAVES:
                return False
        return True

    def resolved_count(self, frequency: np.ndarray, start: int, check_every: int) -> int:
        """How many of the frequencies are resolved, from the first; those before ``start`` are
        taken to be. Every ``check_every``-th is looked at (CHECK_EVERY)."""
        for following in range(start, frequency.size + check_every - 1, check_every):
            following = min(following, frequency.size - 1)
            if not self.resolves(frequency[following]):
                between = range(max(following - check_every + 1, start), following)
                return next((n for n in between if not self.resolves(frequency[n])), following)
        return frequency.size

    def sums(self, frequency: float, with_phase: bool = True) -> tuple[complex, float]:
        """The sum of the product (0 without ``with_phase``), and of its amplitude alone, over
        the pupil's light."""
        if frequency == 0.0:
            return 1.0 + 0j, 1.0  # the light itself (``mtf._transfer``)
        shift = frequency * self.wavelength_mm
        product, change = self._product(shift)
        amplitude_sum = float(product.sum(dtype=float)) / self.power
        if not with_phase:
            return 0j, amplitude_sum
        plane_along = np.exp(4j * np.pi * self.bend * shift * self.along[: product.shape[1]])
        plane_across = np.exp(2j * np.pi * self.cross * shift * self.across)
        piston = np.exp(2j * np.pi * (self.slope * shift + self.bend * shift**2))
        angle = np.float32(2.0 * np.pi) * change
        real = (product * np.cos(angle)) @ plane_along
        imaginary = (product * np.sin(angle)) @ plane_along
        total = piston * (plane_across @ (real + 1j * imaginary))
        return complex(total) / self.power, amplitude_sum


def _one_sample_further(values: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """``values`` carried on in a straight line one sample past each end of the light along the
    columns, so that they can be looked up between the last sample inside and the first outside."""
    carried = values.copy()
    ends = inside[:, 1:-1] & inside[:, :-2] & ~inside[:, 2:]
    rows, columns = np.nonzero(ends)
    carried[rows, columns + 2] = 2.0 * values[rows, columns + 1] - values[rows, columns]
    starts = inside[:, 1:-1] & inside[:, 2:] & ~inside[:, :-2]
    rows, columns = np.nonzero(starts)
    carried[rows, columns] = 2.0 * values[rows, columns + 1] - values[rows, columns + 2]
    return carried
