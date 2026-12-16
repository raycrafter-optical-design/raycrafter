"""The wavefront, PSF and MTF of a design with a cylindrical lens (#400).

**The reference** is Zemax's, as for every design (``wavefront``): a sphere centred on the chief
ray's point on the image plane, its radius the distance from the exit pupil to the image plane.
The exit pupil is that of the y-z section, as Zemax's paraxial data are (its paraxial trace is in
the y-z plane), so the sphere is the same in both sections even where the x-z section's own
pupil is elsewhere (#404). An astigmatic design just shows its astigmatism: a cylinder focusing
in y, with the image plane on its line focus, has the whole defocus of the x section, x^2 / 2R
over the beam (Zemax's RMS 64.0146 waves on ``cylinder_pcx`` of the evaluation, RayCrafter's
the same to 1e-4).

**The pupil on the sphere.** Elsewhere the pupil is laid out in the rays' own direction cosines
(``PupilWave.cosine_l``, ``cosine_m``). Across a section that does not focus on the image plane
they are no measure of the pupil: behind a lone cylinder every ray has the same cosine along x,
so the pupil has no width there. With a cylindrical lens the pupil is laid out instead on the
reference sphere, in the cosines of the lines from each ray's point on it to the sphere's centre
(``PupilWave.wavelet_l``, the PSF's own): its phases are measured on that sphere, as Zemax's
pupil function is. So the tilt taken out is that of the sphere's centre moved sideways, the
defocus of ``PupilWave.focus_parabola`` is that of the plane moved with the sphere's radius,
and the MTF's pupil keeps its width in both sections. Where the two sections focus together
the two sets of cosines differ by the transverse aberration over the pupil distance only.

**An image.** A line focus is an image: the light has narrowed across it to less than
``wavefront.FOCUS_SHRINK`` of its width leaving the last element (``narrowest_ratio``), though
its RMS radius has shrunk only to 1/sqrt(2).

**Sampling.** The other section's defocus is many waves (255 at the rim of ``cylinder_pcx``),
more than any grid of rays can follow: Zemax warns "Sampling too low" for its FFT MTF and
wavefront map. Such a wavefront is still smooth, so its phase is interpolated between rays to
within a few hundredths of a wave (``largest_phase_curvature_waves``); what needs fine sampling is
the sum over the pupil. The MTF along one direction sums the pupil times itself shifted along
it, whose phase is the difference of the two: the defocus across that direction cancels in it.
So the MTF is worked out frequency by frequency, and stops (NaN) at the first frequency whose
product's phase changes by more than ``wavefront.LARGEST_PHASE_STEP_WAVES`` between neighbouring
samples (``resolved_shift_count``). Across a line focus that is near zero frequency; along it,
nowhere below the cutoff. The PSF and Strehl ratio sum the whole wavefront, so they still need
it resolved by the rays (``PupilWave.is_resolved``); far from it the Strehl ratio is far below
the diffraction limit (Zemax's Huygens PSF: 0.005 on ``cylinder_pcx``).

It has no Qt code.
"""

from __future__ import annotations

import numpy as np

# The most the wavefront may bend between neighbouring rays (waves, its second difference) for
# its phase to be interpolated between them: linear interpolation is then within a sixteenth of
# it, 0.03 waves.
LARGEST_PHASE_CURVATURE_WAVES = 0.5


def narrowest_ratio(on_image: np.ndarray, at_last: np.ndarray) -> float:
    """How narrow the light is on the image plane, across the direction in which it is
    narrowest there, over its width across the same direction at the last element (RMS about
    the middle, from the 2 x 2 covariance of the rays' positions, n x 2 in mm): small at a line
    focus, where the RMS radius is not (``focusing._narrows_to_a_line`` asks the same)."""
    on_image_spread = np.cov(on_image, rowvar=False, bias=True)
    at_last_spread = np.cov(at_last, rowvar=False, bias=True)
    if not (np.all(np.isfinite(on_image_spread)) and np.all(np.isfinite(at_last_spread))):
        return float("nan")
    variances, directions = np.linalg.eigh(on_image_spread)  # ascending: the narrowest first
    narrowest = directions[:, 0]
    width_at_last_sq = float(narrowest @ at_last_spread @ narrowest)
    return float(np.sqrt(max(variances[0], 0.0) / max(width_at_last_sq, 1e-24)))


class QuadraticPart:
    """The least-squares quadratic in the pupil's cosines (l, m) through a wave's phases: its
    defocus and astigmatism, with piston and tilt (see the module docstring). Called with
    cosines, it gives its values there; with ``used`` False it is nothing (0 everywhere), so
    that a pupil not on the sphere is interpolated as it always was."""

    def __init__(
        self, cosine_l: np.ndarray, cosine_m: np.ndarray, phase_mm: np.ndarray, used: bool = True
    ) -> None:
        self.cosine_l, self.cosine_m, self.phase_mm = cosine_l, cosine_m, phase_mm
        self.coefficients = np.zeros(6)
        if used and phase_mm.size >= 6:
            self.coefficients = np.linalg.lstsq(
                _quadratic_basis(cosine_l, cosine_m), phase_mm, rcond=None
            )[0]

    def __call__(self, cosine_l: np.ndarray, cosine_m: np.ndarray) -> np.ndarray:
        """Its values at the cosines (any shape, the same for both)."""
        basis = _quadratic_basis(np.ravel(cosine_l), np.ravel(cosine_m))
        return (basis @ self.coefficients).reshape(np.shape(cosine_l))

    def residual(self) -> np.ndarray:
        """The phases it was fitted to, less it (mm)."""
        return self.phase_mm - self(self.cosine_l, self.cosine_m)


def _quadratic_basis(cosine_l: np.ndarray, cosine_m: np.ndarray) -> np.ndarray:
    """The columns 1, l, m, l^2, l m, m^2."""
    return np.column_stack(
        [np.ones_like(cosine_l), cosine_l, cosine_m, cosine_l**2, cosine_l * cosine_m, cosine_m**2]
    )


def largest_phase_curvature_waves(
    error_waves: np.ndarray, row: np.ndarray, column: np.ndarray
) -> float:
    """The largest second difference of a wavefront (waves, one value for each ray at its
    ``row`` and ``column`` of the grid) along the grid's rows or columns: how far linear
    interpolation between rays can be off, times about 8."""
    grid = np.full((row.max() + 3, column.max() + 3), np.nan)
    grid[row + 1, column + 1] = error_waves
    bends = np.concatenate([np.abs(np.diff(grid, n=2, axis=axis)).ravel() for axis in (0, 1)])
    bends = bends[np.isfinite(bends)]
    return float(bends.max(initial=0.0))


def resolved_shift_count(
    phase_waves: np.ndarray,
    inside: np.ndarray,
    shifts: np.ndarray,
    axis: int,
    largest_step_waves: float,
) -> int:
    """How many of ``shifts`` (samples along ``axis``, increasing) lay a pupil on itself with
    the product's phase resolved: changing by no more than ``largest_step_waves`` between
    neighbouring samples where both are lit (see the module docstring). ``phase_waves`` is the
    pupil's phase on an even grid (waves), ``inside`` where it has light."""
    along_phase = np.moveaxis(phase_waves, axis, 0)
    along_inside = np.moveaxis(inside, axis, 0)
    size = along_phase.shape[0]
    for count, shift in enumerate(shifts):
        if shift >= size:
            return len(shifts)  # shifted clean off: nothing more to sum
        difference = along_phase[shift:] - along_phase[: size - shift]
        lit = along_inside[shift:] & along_inside[: size - shift]
        difference = np.where(lit, difference, np.nan)
        for step_axis in (0, 1):
            steps = np.nan_to_num(np.abs(np.diff(difference, axis=step_axis)), nan=0.0)
            if steps.max(initial=0.0) > largest_step_waves:
                return count
    return len(shifts)
