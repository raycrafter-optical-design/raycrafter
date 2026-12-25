"""The MTF of light far from focus, worked out frequency by frequency (#440).

Where a wavefront changes by more than ``wavefront.LARGEST_PHASE_STEP_WAVES`` from ray to ray, the
diffraction MTF's whole curve (``mtf``) cannot be trusted, but its low frequencies can: at
frequency f the pupil is laid over itself shifted by wavelength x f, and the phase of the
product is the *difference* of the two wavefronts, which changes slowly for a small shift. Far
from focus the MTF has faded within a step or two of the default frequencies, so it is worked out at the
geometric MTF's (``geometric_mtf.frequencies``), many to a default step.

The pupil is sampled once, on the default grid, and the shifted one looked up between the
samples: a grid that has every such shift as a whole number of samples would have 10^7 or more.
The wavefront is a fitted quadratic (``cylinder_wavefront.QuadraticPart``), whose difference
under a shift is exact and a plane, plus the rest, a small smooth part that is interpolated.

It has no Qt code.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from raycrafter.core.cylinder_wavefront import QuadraticPart


class PupilSamples(NamedTuple):
    """A wave's pupil on an even grid of direction cosines, rows along m, columns along l."""

    amplitude: np.ndarray  # whole in the cells the pupil's edge cuts; 0 outside
    rest_waves: np.ndarray  # the phase less its quadratic part (waves; 0 outside)
    inside: np.ndarray  # True inside the pupil, and in the cells its edge cuts
    along_l: np.ndarray
    along_m: np.ndarray
    quadratic: QuadraticPart  # in mm
    wavelength_mm: float
    power: float  # what the transfer is 1 at (``mtf.ResampledPupil.power``)
    # The outline's two sides (``mtf.ResampledPupil.sides``).
    sides: tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


# The phase's steps are looked at for every CHECK_EVERY-th frequency, and for those between only
# before the first that fails: they grow smoothly with the shift.
CHECK_EVERY = 5


def transfers(
    pupil: PupilSamples, frequency: np.ndarray, axis: int, largest_step_waves: float
) -> tuple[np.ndarray, np.ndarray, int]:
    """The OTF along one pupil axis (0: rows, tangential; 1: columns, sagittal) at each frequency
    (cycles/mm, increasing); the same with no phase, for the diffraction limit; and how many of
    the frequencies, from the first, are resolved: the product's phase changes by no more than
    ``largest_step_waves`` between neighbouring samples. The OTF is 0 from there on."""
    shifted = _ShiftedPupil(pupil, axis)
    count = frequency.size
    transfer, limit = np.zeros(count, complex), np.zeros(count)
    resolved, checked = count, -1
    while checked < count - 1:
        following = min(checked + CHECK_EVERY, count - 1)
        if shifted.largest_step_waves(frequency[following]) > largest_step_waves:
            resolved = next(
                index
                for index in range(checked + 1, following + 1)
                if shifted.largest_step_waves(frequency[index]) > largest_step_waves
            )
            break
        checked = following
    for index, value in enumerate(frequency):
        transfer[index], limit[index] = shifted.sums(value, with_phase=index < resolved)
    return transfer / pupil.power, limit / pupil.power, resolved


class _ShiftedPupil:
    """A pupil and itself shifted along one axis, looked up between the samples."""

    def __init__(self, pupil: PupilSamples, axis: int) -> None:
        # Laid out with the shift along the columns, so that a shifted row is contiguous.
        turn = (lambda values: values.T.copy()) if axis == 0 else (lambda values: values)
        inside = turn(pupil.inside)
        self.low, self.high = pupil.sides[axis]  # rows x places across each
        self.column = np.arange(inside.shape[1])
        own = turn(pupil.amplitude)
        self.amplitude = own.astype(np.float32)
        # To look up between the last sample inside and the next, which may be outside. Past the
        # outline only: into an obstruction's shadow the amplitude falls to 0 as it is.
        beyond = self._overlap(0.0) == 0.0
        carried = np.maximum(_one_sample_further(own, inside), 0.0)
        self.amplitude_further = np.where(beyond, carried, own).astype(np.float32)
        self.rest = _one_sample_further(turn(pupil.rest_waves), inside).astype(np.float32)
        self.along, self.across = (
            (pupil.along_m, pupil.along_l) if axis == 0 else (pupil.along_l, pupil.along_m)
        )
        _, slope_l, slope_m, bend_l, cross, bend_m = (
            pupil.quadratic.coefficients / pupil.wavelength_mm
        )
        self.slope, self.bend = (slope_m, bend_m) if axis == 0 else (slope_l, bend_l)
        self.cross = cross
        self.wavelength_mm = pupil.wavelength_mm
        self.spacing = self.along[1] - self.along[0]
        self.spacing_across = self.across[1] - self.across[0]

    def _between(self, values: np.ndarray, shift: float) -> np.ndarray | None:
        """``values`` a ``shift`` further along each row; None if shifted clean off."""
        whole = int(shift // self.spacing)
        part = np.float32(shift / self.spacing - whole)
        kept = self.along.size - whole - 1
        if kept < 1:
            return None
        near, far = values[:, whole : whole + kept], values[:, whole + 1 : whole + 1 + kept]
        return (1 - part) * near + part * far

    def _product(self, shift: float) -> tuple[np.ndarray, np.ndarray] | None:
        """The product's amplitude, and the change of the rest of its phase (waves)."""
        amplitude = self._between(self.amplitude_further, shift)
        if amplitude is None:
            return None
        kept = amplitude.shape[1]
        change = self._between(self.rest, shift) - self.rest[:, :kept]
        overlap = self._overlap(shift / self.spacing)[:, :kept]
        return amplitude * self.amplitude[:, :kept] * overlap, change

    def _overlap(self, shift_samples: float) -> np.ndarray:
        """The share of each cell inside both the pupil's outline and the outline shifted, exact
        along the shift (as ``mtf._transfer``, for a shift that need not be whole)."""
        low, high = self.low, self.high - shift_samples
        column = self.column
        # Each row's columns the outline's sides leave whole, and those they reach at all.
        whole = (column >= low.max(axis=1)[:, None] + 0.5) & (
            column <= high.min(axis=1)[:, None] - 0.5
        )
        reached = (column > low.min(axis=1)[:, None] - 0.5) & (
            column < high.max(axis=1)[:, None] + 0.5
        )
        overlap = whole.astype(np.float32)
        rows, columns = np.nonzero(reached & ~whole)
        place = columns[:, None]
        both = np.minimum(high[rows], place + 0.5) - np.maximum(low[rows], place - 0.5)
        overlap[rows, columns] = np.clip(both, 0.0, None).mean(axis=1)
        return overlap

    def largest_step_waves(self, frequency: float) -> float:
        """The largest change of the product's phase between neighbouring samples with light."""
        shift = frequency * self.wavelength_mm
        found = self._product(shift)
        if found is None:
            return 0.0
        product, change = found
        lit = product > 0.0
        # The quadratic part's change is a plane: a constant step along each way.
        plane_steps = (
            self.cross * shift * self.spacing_across,
            2.0 * self.bend * shift * self.spacing,
        )
        largest = 0.0
        for grid_axis, plane_step in enumerate(plane_steps):
            both = lit[1:] & lit[:-1] if grid_axis == 0 else lit[:, 1:] & lit[:, :-1]
            steps = np.abs(np.diff(change, axis=grid_axis)[both] + plane_step)
            largest = max(largest, float(steps.max(initial=0.0)))
        return largest

    def sums(self, frequency: float, with_phase: bool = True) -> tuple[complex, float]:
        """The sum of the product (0 without ``with_phase``), and of its amplitude alone."""
        shift = frequency * self.wavelength_mm
        found = self._product(shift)
        if found is None:
            return 0j, 0.0
        product, change = found
        amplitude_sum = float(product.sum(dtype=float))
        if not with_phase:
            return 0j, amplitude_sum
        along = self.along[: product.shape[1]]
        plane_along = np.exp(4j * np.pi * self.bend * shift * along)
        plane_across = np.exp(2j * np.pi * self.cross * shift * self.across)
        piston = np.exp(2j * np.pi * (self.slope * shift + self.bend * shift**2))
        angle = np.float32(2.0 * np.pi) * change
        real = (product * np.cos(angle)) @ plane_along
        imaginary = (product * np.sin(angle)) @ plane_along
        return complex(piston * (plane_across @ (real + 1j * imaginary))), amplitude_sum


def _one_sample_further(rest: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """``rest`` (or the amplitude) carried on in a straight line one sample past each end of the light along the
    columns, so that it can be looked up between the last sample inside and the first outside."""
    carried = rest.copy()
    ends = inside[:, 1:-1] & inside[:, :-2] & ~inside[:, 2:]
    rows, columns = np.nonzero(ends)
    carried[rows, columns + 2] = 2.0 * rest[rows, columns + 1] - rest[rows, columns]
    starts = inside[:, 1:-1] & inside[:, 2:] & ~inside[:, :-2]
    rows, columns = np.nonzero(starts)
    carried[rows, columns] = 2.0 * rest[rows, columns + 1] - rest[rows, columns + 2]
    return carried
