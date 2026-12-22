"""Atmospheric seeing for the eyepiece view (#417): the Pickering scale and turbulent phase screens.

**The Pickering scale** (1 to 10) is how amateur astronomers grade seeing. W. H. Pickering
defined it by how a star looks in a 5 inch (127 mm) refractor: at 1 the image is about twice
the width of the third diffraction ring, at 3 about as wide as that ring, at 5 the Airy disc is
always seen and arcs of the rings often, at 8 the rings are long arcs or whole circles, in
motion, and at 10 the whole pattern stands still. ``PICKERING_SEEING_ARCSEC`` gives each grade
the seeing (the long-exposure FWHM of a star in a large telescope, at ``SEEING_WAVELENGTH_NM``)
that makes a 127 mm aperture look as Pickering described. It began as a reading of his
descriptions (at 3 a blur of 3.5", the third ring's width), which Rob, from the eyepiece, found
a grade too harsh: at 10 the view should stand all but still. So each grade took the seeing of
the one below, the worst was dropped, and 10 is half of 9's (0.175"). From 6 up the Fried
parameter r0 is about the aperture or more, so the Airy pattern holds together and only moves.
The grade is a guide to what a night is like, not a number to two places.

**Fried's parameter** r0 is the width of a patch of the atmosphere across which the wavefront
error is about one radian RMS; it grows as lambda^(6/5). With Kolmogorov's turbulence, long
exposures in a telescope much wider than r0 have a FWHM of 0.98 lambda / r0. Real turbulence
has an outer scale L0 (``OUTER_SCALE_M``) beyond which it stops growing (von Kármán's), which
narrows the blur: by Tokovinin's fit (PASP 114, 1156, 2002), the FWHM is 0.98 lambda / r0 times
sqrt(1 - 2.183 (r0 / L0)^0.356). ``fried_parameter_mm`` solves that for the r0 that gives the
grade's seeing, so the seeing of the screens below is the grade's (checked in the tests).

**Phase screens.** The turbulence is a few thin layers, each a random map of optical path
(``PhaseScreen``), made by the Fourier method: white noise filtered to the von Kármán power
spectrum of the phase, 0.023 r0^(-5/3) (f^2 + 1/L0^2)^(-11/6) (f in cycles per metre, L0 the
outer scale), so that its structure function is Kolmogorov's 6.88 (r / r0)^(5/3) for r well
below L0 (its structure function is checked against the spectrum's in the tests). A screen made
this way repeats across its width and lacks the scales wider than itself, so it is made about
as wide as L0 (``SCREEN_SAMPLES`` points), with points ``POINTS_PER_R0`` to r0 (or
``POINTS_ACROSS_APERTURE`` across the telescope, if closer), and read between its points by
bilinear interpolation.

**Layers and wind** (``Seeing``): ``LAYERS`` (a low and a high one) share the turbulence
(their r0^(-5/3) add up to the whole's) and are blown across the telescope by different winds,
so that the pattern changes as it moves (frozen flow), and does not repeat for a long time
although each screen does. A high layer is seen by stars a few arcseconds apart through
different parts of it (``LAYERS`` heights), so the two stars of a wide pair move apart a
little, as they do at the eyepiece.

**The eye.** Speckles change in a few milliseconds (0.31 r0 / wind: 3 ms for r0 = 10 cm in a
10 m/s wind), much faster than the eye can follow; it sums the light of about a twentieth of a
second (``EYE_INTEGRATION_S``) in bright light. A frame of the view is the mean of
``SUB_EXPOSURES`` instants across that time, and the animation shows a frame each
``EYE_INTEGRATION_S``, in real time: a large telescope's speckles boil, a small one's image
dances.

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

ARCSEC_PER_RADIAN = 180.0 / math.pi * 3600.0
SEEING_WAVELENGTH_NM = 550.0
# The seeing (FWHM, arcsec at SEEING_WAVELENGTH_NM) for Pickering grades 1 to 10 (see the module
# docstring for how they were chosen).
PICKERING_SEEING_ARCSEC = {
    1: 5.0,
    2: 3.5,
    3: 2.5,
    4: 1.8,
    5: 1.3,
    6: 0.95,
    7: 0.7,
    8: 0.5,
    9: 0.35,
    10: 0.175,
}
DEFAULT_PICKERING = 6
FWHM_PER_LAMBDA_OVER_R0 = 0.98  # the long-exposure FWHM of a star, in lambda / r0
OUTER_SCALE_M = 25.0  # L0, a typical value at a good site
SCREEN_SAMPLES = (256, 2048)  # points along a side, at least and at most (powers of 2)
POINTS_PER_R0 = 4.0
POINTS_ACROSS_APERTURE = 16.0


@dataclass(frozen=True)
class Layer:
    """One turbulent layer: its share of the turbulence, height and wind."""

    share: float  # of the turbulence (of r0^(-5/3))
    height_m: float
    wind_m_per_s: float
    wind_direction_deg: float  # anticlockwise from the picture's +x (east is to the left)


# A ground layer that holds most of the turbulence and a high, faster one (typical of a night at
# an ordinary site).
LAYERS = (
    Layer(share=0.6, height_m=0.0, wind_m_per_s=3.0, wind_direction_deg=0.0),
    Layer(share=0.4, height_m=8000.0, wind_m_per_s=20.0, wind_direction_deg=120.0),
)
EYE_INTEGRATION_S = 0.05
SUB_EXPOSURES = 6  # instants summed in a frame


def seeing_arcsec(pickering: int) -> float:
    """The seeing (FWHM, arcsec at ``SEEING_WAVELENGTH_NM``) of a Pickering grade.

    Raises
    ------
    ValueError
        If the grade is not a whole number from 1 to 10.
    """
    if pickering not in PICKERING_SEEING_ARCSEC:
        raise ValueError("The Pickering scale runs from 1 (worst) to 10 (perfect)")
    return PICKERING_SEEING_ARCSEC[pickering]


def seeing_fwhm_arcsec(r0_mm: float) -> float:
    """The long-exposure FWHM (arcsec) that r0 (mm, at ``SEEING_WAVELENGTH_NM``) gives with the
    outer scale ``OUTER_SCALE_M``: Tokovinin's fit (see the module docstring)."""
    kolmogorov_rad = FWHM_PER_LAMBDA_OVER_R0 * SEEING_WAVELENGTH_NM * 1e-6 / r0_mm
    shrink = 1.0 - 2.183 * (r0_mm * 1e-3 / OUTER_SCALE_M) ** 0.356
    return kolmogorov_rad * math.sqrt(shrink) * ARCSEC_PER_RADIAN


def fried_parameter_mm(pickering: int, wavelength_nm: float = SEEING_WAVELENGTH_NM) -> float:
    """Fried's parameter r0 (mm) of a Pickering grade at a wavelength: the r0 whose seeing
    (``seeing_fwhm_arcsec``) is the grade's at ``SEEING_WAVELENGTH_NM``, grown as
    lambda^(6/5)."""
    target = seeing_arcsec(pickering)
    # The FWHM falls as r0 grows (over this range): halve the interval of log r0.
    low, high = math.log(1.0), math.log(2000.0)
    for _ in range(60):
        middle = 0.5 * (low + high)
        if seeing_fwhm_arcsec(math.exp(middle)) > target:
            low = middle
        else:
            high = middle
    r0_mm = math.exp(0.5 * (low + high))
    return r0_mm * (wavelength_nm / SEEING_WAVELENGTH_NM) ** 1.2


class PhaseScreen:
    """A square map of the extra optical path a turbulent layer adds, repeating at its edges.

    Parameters
    ----------
    samples : int
        Points along each side (a power of 2 is fastest).
    spacing_mm : float
        Between neighbouring points.
    r0_mm : float
        Fried's parameter of this layer at ``SEEING_WAVELENGTH_NM``.
    rng : numpy.random.Generator
        Where the noise comes from.
    """

    def __init__(
        self, samples: int, spacing_mm: float, r0_mm: float, rng: np.random.Generator
    ) -> None:
        self.samples = samples
        self.spacing_mm = spacing_mm
        self.path_nm = _von_karman_screen(samples, spacing_mm, r0_mm, rng)

    def patch_nm(
        self, x_mm: np.ndarray, y_mm: np.ndarray, shift_mm: tuple[float, float]
    ) -> np.ndarray:
        """The path (nm) at the points of the grid ``y_mm`` (rows) by ``x_mm`` (columns), with
        the screen moved by ``shift_mm``: interpolated between its points, the screen repeating
        beyond its edges."""
        column_at = (x_mm - shift_mm[0]) / self.spacing_mm
        row_at = (y_mm - shift_mm[1]) / self.spacing_mm
        column, row = np.floor(column_at).astype(int), np.floor(row_at).astype(int)
        across, down = (column_at - column)[None, :], (row_at - row)[:, None]
        left, right = column % self.samples, (column + 1) % self.samples
        top, bottom = row % self.samples, (row + 1) % self.samples
        path = self.path_nm
        upper = (1.0 - across) * path[np.ix_(top, left)] + across * path[np.ix_(top, right)]
        lower = (1.0 - across) * path[np.ix_(bottom, left)] + across * path[np.ix_(bottom, right)]
        return (1.0 - down) * upper + down * lower


def _von_karman_screen(
    samples: int, spacing_mm: float, r0_mm: float, rng: np.random.Generator
) -> np.ndarray:
    """A screen of optical path (nm) with the von Kármán phase spectrum of r0 at
    ``SEEING_WAVELENGTH_NM`` (see the module docstring)."""
    spacing_m = spacing_mm * 1e-3
    frequency_step = 1.0 / (samples * spacing_m)  # cycles per metre
    frequencies = np.fft.fftfreq(samples, d=spacing_m)
    fx, fy = np.meshgrid(frequencies, frequencies)
    spectrum = (
        0.023
        * (r0_mm * 1e-3) ** (-5.0 / 3.0)
        * (fx**2 + fy**2 + OUTER_SCALE_M**-2) ** (-11.0 / 6.0)
    )
    spectrum[0, 0] = 0.0  # no piston
    noise = rng.standard_normal((samples, samples)) + 1j * rng.standard_normal((samples, samples))
    # The inverse transform of noise times the square root of the spectrum: numpy's ifft2
    # divides by samples^2, which the product undoes.
    phase_rad = np.real(np.fft.ifft2(noise * np.sqrt(spectrum) * frequency_step)) * samples**2
    return phase_rad * SEEING_WAVELENGTH_NM / (2.0 * math.pi)


class Seeing:
    """The turbulence over a telescope: ``LAYERS``, blown by their winds (see the module
    docstring).

    Parameters
    ----------
    pickering : int
        The grade, 1 to 10.
    aperture_mm : float
        The telescope's width, which sets how wide the screens are.
    seed : int
        Of the noise: the same seed gives the same night.
    """

    def __init__(self, pickering: int, aperture_mm: float, seed: int = 417) -> None:
        self.pickering = pickering
        self.r0_mm = fried_parameter_mm(pickering)
        spacing_mm = min(self.r0_mm / POINTS_PER_R0, aperture_mm / POINTS_ACROSS_APERTURE)
        fewest, most = SCREEN_SAMPLES
        wanted = 1e3 * OUTER_SCALE_M / spacing_mm
        samples = int(min(most, max(fewest, 2 ** math.ceil(math.log2(wanted)))))
        rng = np.random.default_rng(seed)
        self.screens = [
            PhaseScreen(samples, spacing_mm, self.r0_mm * layer.share ** (-3.0 / 5.0), rng)
            for layer in LAYERS
        ]

    def path_nm(
        self, x_mm: np.ndarray, y_mm: np.ndarray, time_s: float, angle_arcsec=(0.0, 0.0)
    ) -> np.ndarray:
        """The path (nm) all the layers add over the pupil grid ``y_mm`` by ``x_mm`` at a time,
        for a star at ``angle_arcsec`` (x, y) from the middle of the view."""
        total = np.zeros((y_mm.size, x_mm.size))
        for layer, screen in zip(LAYERS, self.screens):
            direction = math.radians(layer.wind_direction_deg)
            along_mm = 1e3 * layer.wind_m_per_s * time_s
            # A star off the middle looks through the layer a little to one side.
            off_x_mm = 1e3 * layer.height_m * angle_arcsec[0] / ARCSEC_PER_RADIAN
            off_y_mm = 1e3 * layer.height_m * angle_arcsec[1] / ARCSEC_PER_RADIAN
            shift = (
                along_mm * math.cos(direction) - off_x_mm,
                along_mm * math.sin(direction) - off_y_mm,
            )
            total += screen.patch_nm(x_mm, y_mm, shift)
        return total


def sub_exposure_times_s(frame: int) -> np.ndarray:
    """The instants summed in a frame of the animation (``SUB_EXPOSURES`` across
    ``EYE_INTEGRATION_S``), frame 0 starting at 0."""
    step = EYE_INTEGRATION_S / SUB_EXPOSURES
    return frame * EYE_INTEGRATION_S + step * np.arange(SUB_EXPOSURES)
