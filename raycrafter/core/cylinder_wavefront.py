"""The wavefront, PSF and MTF of a design with a cylindrical lens (#400).

**The reference** is Zemax's, as for every design (``wavefront``): a sphere centred on the chief
ray's point on the image plane, its radius the distance from the exit pupil to the image plane.
The exit pupil is that of the y-z section, as Zemax's paraxial data are (its paraxial trace is in
the y-z plane), so the sphere is the same in both sections even where the x-z section's own
pupil is elsewhere (#404). An astigmatic design just shows its astigmatism: a cylinder focusing
in y, with the image plane on its line focus, has the whole defocus of the x section, x^2 / 2R
over the beam (Zemax's RMS 64.0146 waves on ``cylinder_pcx`` of the evaluation, RayCrafter's
the same to 1e-4).

**The pupil on the sphere.** Elsewhere the wavefront's pupil is laid out in the rays' own direction
cosines (``PupilWave.cosine_l``, ``cosine_m``; the MTF's on the sphere where it can be,
``PupilWave.mtf_cosines``, #558). Across a section that does not focus on the image plane
they are no measure of the pupil: behind a lone cylinder every ray has the same cosine along x,
so the pupil has no width there. With a cylindrical lens the pupil is laid out instead on the
reference sphere, in the cosines of the lines from each ray's point on it to the sphere's centre
(``PupilWave.wavelet_l``, the PSF's own): its phases are measured on that sphere, as Zemax's
pupil function is. So the tilt taken out is that of the sphere's centre moved sideways, the
defocus of ``PupilWave.focus_parabola`` is that of the plane moved with the sphere's radius,
and the MTF's pupil keeps its width in both sections. Where the two sections focus together
the two sets of cosines differ by the transverse aberration over the pupil distance only.

Where the sphere cannot be used, the pupil is laid out in the rays' own directions, all alike
(``meets_sphere``): its radius is infinite (the y-z section's exit pupil at infinity, telecentric
in y) or 0, or some ray misses it.

**Where diffraction is worked out.** The PSF, MTF and Strehl ratio sum the pupil function as
light converging on the image (Debye's integral). That holds across a section only where its
Fresnel number seen from the image, a theta / lambda for the light's half-width a and half-angle
theta, is large (``fresnel_number``). A section whose light reaches the image nearly parallel
(a lone cylinder's unfocused section, with the y-z section's exit pupil far away, so that the
sphere's curvature, which is all that gives it width on the sphere, is slight) has a small one:
the sum would make a diffraction-limited focus of it, many times narrower than the light really
is. Below ``MIN_FRESNEL_NUMBER`` (10) the PSF, MTF and Strehl ratio are refused
(``NOT_FOCUSED_REASON``) and the encircled energy is geometric only; the RMS wavefront, its map
and fans are given. On ``cylinder_pcx`` (exit pupil 83 mm) the number is 510; moving the lens
until its y section is telecentric (the stop at its front focus) brings it to 0, and it is
refused within 0.5 mm of that. The light's profile across a line focus, a light sheet's, is
``light_sheet``'s (#439).

**An image.** A line focus is an image: the light has narrowed across it to less than
``pupil_wave.FOCUS_SHRINK`` of its width leaving the last element (``narrowest_ratio``), though
its RMS radius has shrunk only to 1/sqrt(2).

**Sampling.** The other section's defocus is many waves (255 at the rim of ``cylinder_pcx``),
more than any grid of rays can follow: Zemax warns "Sampling too low" for its FFT MTF and
wavefront map. Such a wavefront is still smooth, so its phase is interpolated between rays to
within a few hundredths of a wave (``largest_phase_curvature_waves``); what needs fine sampling is
the sum over the pupil. The MTF along one direction sums the pupil times itself shifted along
it, whose phase is the difference of the two: the defocus across that direction cancels in it.
So the MTF is worked out frequency by frequency, and stops (NaN) at the first frequency whose
product's phase changes by more than ``pupil_wave.LARGEST_PHASE_STEP_WAVES`` between neighbouring
samples (``resolved_shift_count``). Across a line focus that is near zero frequency; along it,
nowhere below the cutoff. Near a telecentric section the pupil seen from the image is far
narrower one way than the other (1.2 mrad in x against 0.1 in y on ``cylinder_pcx`` 0.6 mm
from it): the MTF's even grid is then made finer across it (``mtf_pupil.FEWEST_SAMPLES_ACROSS``), since
the MTF along the wide way sums over the narrow one. (Without a cylinder the check is made only
where the rays do not resolve the whole wavefront, far from focus, and otherwise than here:
``shifted_pupil``, #440.) The PSF and Strehl ratio sum the whole wavefront, so they still need
it resolved by the rays (``PupilWave.is_resolved``); at a line focus it is not, and the Strehl
ratio is far below the diffraction limit anyway (Zemax's Huygens PSF: 0.005 on
``cylinder_pcx``). The profile across a line focus is ``light_sheet``'s (#439).

It has no Qt code.
"""

from __future__ import annotations

import numpy as np

# The Debye sum over the pupil (the PSF, MTF and Strehl ratio) holds where each section's Fresnel
# number seen from the image is large (``fresnel_number``); below this it is refused.
MIN_FRESNEL_NUMBER = 10.0
NOT_FOCUSED_REASON = (
    "No diffraction image: across one section the light reaches the image too nearly parallel "
    "for the sum over the pupil (Fresnel number below 10), e.g. a line focus with its exit pupil "
    "at infinity. The RMS wavefront error is given; the spot diagram is the better guide"
)
# The most the wavefront may bend between neighbouring rays (waves, its second difference along a
# row, a column or a diagonal of the grid) for its phase to be interpolated between them. Linear
# interpolation along a step whose second difference is d is off by at most d / 8 in its middle,
# so within 0.06 waves here. The diagonals are checked as well as the rows and columns since the
# interpolation is over triangles (``mtf_pupil.resampled_pupil``), whose long sides may run
# diagonally: their second difference includes the cross term (astigmatism at 45 deg).
LARGEST_PHASE_CURVATURE_WAVES = 0.5


def meets_sphere(
    point: np.ndarray, positions: np.ndarray, directions: np.ndarray, radius_mm: float
) -> bool:
    """True if every ray (positions and unit directions, n x 3, where they end) meets the
    reference sphere centred on ``point`` with ``radius_mm``: one that is finite and not 0, so
    that the pupil can be laid out on it (``reference_sphere.directions_from_sphere``)."""
    if not np.isfinite(radius_mm) or radius_mm == 0.0:
        return False
    offset = point - positions
    along = np.sum(offset * directions, axis=1)
    sideways_squared = np.sum(offset**2, axis=1) - along**2
    return bool(np.all(sideways_squared < radius_mm**2))


def fresnel_number(wave, radius_mm: float, at_last: np.ndarray) -> float:
    """The smaller of the Fresnel numbers of the two sections, x and y, seen from the image:
    how many Fresnel zones the light's half-width a spans for its half-angle theta, a theta /
    lambda (lambda in the image's medium). The sum over the pupil (Debye's integral) holds
    only where it is large: it treats the light as converging on the image, which light that
    reaches it nearly parallel across a section does not (its width there stays that of the
    beam). On the reference sphere of radius R, a = theta R, so it is theta^2 R / lambda; on
    a plane (an exit pupil at infinity, ``radius_mm`` infinite) a is the half-width of the
    light at the last element, ``at_last`` (n x 2, mm), and theta that of the rays' own
    directions. ``wave`` is the ``pupil_wave.PupilWave`` whose cosines lay out its pupil.

    Behind a lone cylinder whose y section's exit pupil is at infinity, theta along x is 0 and
    so is the number; with the pupil 83 mm away (``cylinder_pcx``) it is 510 along x."""
    wavelength_mm = wave.wavelength_mm / wave.image_index
    numbers = []
    for axis, cosines in enumerate((wave.cosine_l, wave.cosine_m)):
        half_angle = 0.5 * float(np.ptp(cosines)) / wave.image_index
        if np.isfinite(radius_mm):
            numbers.append(half_angle**2 * abs(radius_mm) / wavelength_mm)
        else:
            half_width = 0.5 * float(np.ptp(at_last[:, axis]))
            numbers.append(half_width * half_angle / wavelength_mm)
    return min(numbers)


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
    ``row`` and ``column`` of the grid) along the grid's rows, columns or diagonals: 8 times
    as much as linear interpolation between rays can be off."""
    grid = np.full((row.max() + 3, column.max() + 3), np.nan)
    grid[row + 1, column + 1] = error_waves
    middle = grid[1:-1, 1:-1]
    bends = [
        grid[2:, 1:-1] - 2.0 * middle + grid[:-2, 1:-1],  # along the columns
        grid[1:-1, 2:] - 2.0 * middle + grid[1:-1, :-2],  # along the rows
        grid[2:, 2:] - 2.0 * middle + grid[:-2, :-2],  # the two diagonals
        grid[2:, :-2] - 2.0 * middle + grid[:-2, 2:],
    ]
    values = np.abs(np.concatenate([bend.ravel() for bend in bends]))
    return float(values[np.isfinite(values)].max(initial=0.0))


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
        if not is_product_resolved(difference, lit, largest_step_waves):
            return count
    return len(shifts)


def is_product_resolved(
    difference_waves: np.ndarray, lit: np.ndarray, largest_step_waves: float
) -> bool:
    """True if the phase of a pupil times its shifted self, ``difference_waves`` on an even
    grid, changes by no more than ``largest_step_waves`` between neighbouring samples where
    both pupils are lit (``lit``)."""
    difference = np.where(lit, difference_waves, np.nan)
    for step_axis in (0, 1):
        steps = np.nan_to_num(np.abs(np.diff(difference, axis=step_axis)), nan=0.0)
        if steps.max(initial=0.0) > largest_step_waves:
            return False
    return True
