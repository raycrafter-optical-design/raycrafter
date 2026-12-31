"""The beam profile: how bright each ray of a field is (#133).

A design's beams are uniform (the default) or Gaussian (``OpticalState.beam_profile``). The
profile moves no ray: it says how bright each one is, and the analyses weigh the rays by it
(spot sizes, best focus, and the shares of light on the detector, on the back
aperture and through the system). In the diffraction results (MTF, PSF, Strehl ratio,
wavefront error) it is the brightness across the pupil: each ray's wave has an amplitude of
the square root of its weight, and the "diffraction limit" is that of a perfect system lit
this way.

A Gaussian beam is cut off at its edge. How much of it the edge lets through is the design's
fill factor F (``OpticalState.gaussian_fill_factor``, #141): the beam's 1/e^2 diameter over the
edge's diameter. Its brightness at r times the edge's radius is exp(-2 r^2 / F^2), and
1 - exp(-2 / F^2) of the light of the uncut beam is inside the edge. At F = 1 (the default) the
edge is the 1/e^2 radius and lets through 86.5%; above 1 the edge is overfilled, so the light
across it is more even and more is lost; below 1 it is underfilled. The edge is:

- the beam's own width, about its own centre wherever it is offset;
- the stop, while the fields fill it (or the part of its radius they fill,
  ``OpticalState.stop_fill_fraction``).

Object points are uniform, unless they are a light guide's (``raycrafter.core.light_guide``):
their cones are then Gaussian across the entrance pupil, the edge being the cone of the guide's
NA. Light from a scene is uniform too: relative illumination and image
simulation. The Airy radius is that of an evenly lit pupil. Where the beams are Gaussian a
pupil cut from one gives a wider core with fainter rings, so what shows the diffraction size
shows the *equivalent Airy radius* instead (``airy_scale``, ``airy_name``): the Airy radius
of an evenly lit pupil whose spot is as wide (FWHM) as that of the Gaussian pupil (#139).
That pupil is the light that gets through, whatever cuts it (``light_fill_factor``, #506): each
spot and wavefront knows its own from the rays traced (``gaussian_radii``).

It has no Qt code.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import erf, j0

from raycrafter.core import scanners
from raycrafter.core.state import AnyField, BeamField, BeamProfile, OpticalState

DEFAULT_FILL_FACTOR = 1.0  # the 1/e^2 diameter is the edge's
# The fill factors allowed: from an edge at 10 times the 1/e^2 radius (all the light, sharply
# peaked) to one at a tenth of it (very nearly even, 2% of the light through).
FILL_FACTOR_RANGE = (0.1, 10.0)
LIMIT_NODES = 64  # of the integral of the Gaussian diffraction limit


def set_beam_profile(state: OpticalState, profile: str) -> None:
    """Make the design's beams uniform or Gaussian.

    It has no effect on object points, which stay uniform.

    Raises
    ------
    ValueError
        If there is no such profile.
    """
    if profile not in list(BeamProfile):
        allowed = ", ".join(repr(str(known)) for known in BeamProfile)
        raise ValueError(f"The beam profile must be one of {allowed}, not {profile!r}")
    state.beam_profile = BeamProfile(profile)


def set_fill_factor(state: OpticalState, fill_factor: float) -> None:
    """Set how much Gaussian beams overfill the edge that cuts them: their 1/e^2 diameter over
    the edge's diameter (1 cuts them at the 1/e^2 radius). It has no effect on uniform light.

    Raises
    ------
    ValueError
        If the fill factor is outside FILL_FACTOR_RANGE.
    """
    low, high = FILL_FACTOR_RANGE
    if not low <= fill_factor <= high:
        raise ValueError(f"The fill factor must be from {low:g} to {high:g}, not {fill_factor:g}")
    state.gaussian_fill_factor = float(fill_factor)


def set_profile_and_fill_factor(
    state: OpticalState, profile: str | None, fill_factor: float | None
) -> None:
    """Set the beam profile and the Gaussian fill factor together (None: leave it): both or,
    if either is refused (``set_beam_profile``, ``set_fill_factor``), neither.

    Raises
    ------
    ValueError
        If either is refused; nothing is changed then.
    """
    before = (state.beam_profile, state.gaussian_fill_factor)
    try:
        if profile is not None:
            set_beam_profile(state, profile)
        if fill_factor is not None:
            set_fill_factor(state, fill_factor)
    except ValueError:
        state.beam_profile, state.gaussian_fill_factor = before
        raise


def is_gaussian(state: OpticalState) -> bool:
    """Whether the design's light is Gaussian: its profile is, and its fields are beams or a
    light guide's points (``raycrafter.core.light_guide``); other object points are uniform."""
    if state.beam_profile != BeamProfile.GAUSSIAN:
        return False
    return not state.has_finite_object or state.light_guide is not None


def fill_factor_applies(state: OpticalState) -> bool:
    """False where a scanner sets how far the selected beam's rays go (``scanners.launch_window``):
    its width is then its own 1/e^2 diameter, and the fill factor does nothing."""
    return scanners.launch_window(state, state.selected_field) is None


def airy_scale(light_fill_factor: float | None) -> float:
    """What the Airy radius of some light is multiplied by to give the radius shown: 1 for
    uniform light (None), else ``equivalent_airy_ratio`` of the fill factor of what gets
    through (``light_fill_factor``, which spots and wavefronts carry)."""
    return 1.0 if light_fill_factor is None else equivalent_airy_ratio(light_fill_factor)


def light_fill_factor(light_radius: float) -> float | None:
    """The fill factor of the light that gets through (#506): a Gaussian beam's 1/e^2 radius over
    the radius of that light, given as ``light_radius`` in 1/e^2 radii (``gaussian_radii``).

    It is the design's fill factor only where nothing but the beam's own edge cuts it: an
    aperture at 0.4 of the 1/e^2 radius leaves light of fill factor 2.5. An opening off the
    beam's middle counts by its own radius, as if it were in the middle. That is an estimate:
    half a 1/e^2 radius off, the image is really 1 to 6 % wider along the offset. None for light
    with no width.
    """
    return 1.0 / light_radius if light_radius > 0.0 else None


def airy_note(state: OpticalState) -> str:
    """What must be said of the diffraction radius of this design: "equivalent" where its
    beams are Gaussian (the radius is then ``equivalent_airy_ratio`` times the Airy radius);
    otherwise ""."""
    return "equivalent" if is_gaussian(state) else ""


def airy_name(note: str) -> str:
    """ "Airy radius", or "Equivalent Airy radius" for an ``airy_note``."""
    return "Equivalent Airy radius" if note else "Airy radius"


def equivalent_airy_ratio(fill_factor: float) -> float:
    """The FWHM of the diffraction spot of a Gaussian pupil over that of an evenly lit one.

    Both pupils are circular and aberration free; the Gaussian one is cut from a beam of fill
    factor ``fill_factor`` (see the module docstring), its amplitude across the pupil being
    exp(-r^2 / F^2) at r pupil radii. Multiplying the Airy radius 0.61 lambda / NA by this
    gives the *equivalent Airy radius*. About 1.02 at F = 2, 1.10 at 1, 1.23 at 0.7, 1.50 at
    0.5, and 1 for large F.
    """
    return _equivalent_airy_ratio(round(float(fill_factor), 4))


# The first half-maximum of the intensity of an evenly lit circular pupil, 2 J1(x) / x, in
# x = 2 pi NA d / lambda (d the distance from the peak): 1.6163, so its FWHM is twice that.
UNIFORM_HALF_MAXIMUM_X = 1.6163458
_RADIAL_NODES, _RADIAL_WEIGHTS = np.polynomial.legendre.leggauss(96)


@lru_cache(maxsize=256)
def _equivalent_airy_ratio(fill_factor: float) -> float:
    """``equivalent_airy_ratio`` for a rounded fill factor, remembered (it may be asked on every
    drag event; the first call takes about a millisecond)."""
    radius = 0.5 * (_RADIAL_NODES + 1.0)  # Gauss-Legendre nodes on 0..1
    weight = 0.5 * _RADIAL_WEIGHTS * radius * np.exp(-(radius**2) / fill_factor**2)
    peak = weight.sum()

    def intensity_less_half(x: float) -> float:
        amplitude = (weight * j0(x * radius)).sum() / peak
        return amplitude**2 - 0.5

    # The pattern falls below half before the first dark ring of the uniform one (x = 3.83),
    # or, with a narrow Gaussian (the pattern is then a Gaussian of width about 1 / F), by 4 / F.
    half_maximum_x = brentq(intensity_less_half, 1e-6, max(3.8317, 4.0 / fill_factor))
    return float(half_maximum_x / UNIFORM_HALF_MAXIMUM_X)


def gaussian_intensity(radius_squared: np.ndarray, fill_factor: float) -> np.ndarray:
    """The brightness of a Gaussian beam against the square of the distance from its centre,
    in radii of its edge, where its 1/e^2 radius is ``fill_factor`` of those; 1 at the centre."""
    return np.exp(-2.0 * np.asarray(radius_squared, dtype=float) / fill_factor**2)


def ray_weights(
    state: OpticalState, light: AnyField, pupil_x: np.ndarray, pupil_y: np.ndarray
) -> np.ndarray:
    """How bright each ray of a field is, relative to the centre of its beam.

    Parameters
    ----------
    state : OpticalState
        The bench.
    light : BeamField or ObjectPoint
        The field the rays are of; it need not be one of the bench.
    pupil_x, pupil_y : numpy.ndarray
        The normalised pupil coordinates the rays were launched with (see
        ``ray_launch.launch_fields``).

    Returns
    -------
    numpy.ndarray
        One weight per ray: all 1 for uniform light; 0 for a ray launched beside a scanner's face
        with corners (``scanners.on_first_face``).
    """
    pupil_x, pupil_y = np.asarray(pupil_x, dtype=float), np.asarray(pupil_y, dtype=float)
    brightness = np.ones(pupil_x.size)
    if has_gaussian_profile(state, light):
        brightness = np.exp(-2.0 * np.sum(gaussian_radii(state, light, pupil_x, pupil_y) ** 2, 0))
    # Rays launched beside a scanner's face with corners are no part of the beam (#507).
    on_face = scanners.on_first_face(state, light, pupil_x, pupil_y)
    return brightness if on_face is None else np.where(on_face, brightness, 0.0)


def has_gaussian_profile(state: OpticalState, light: AnyField) -> bool:
    """Whether this field, which need not be one of the bench, is Gaussian (``is_gaussian``)."""
    return is_gaussian(state) and (isinstance(light, BeamField) or state.light_guide is not None)


def gaussian_radii(
    state: OpticalState, light: AnyField, pupil_x: np.ndarray, pupil_y: np.ndarray
) -> np.ndarray:
    """Where pupil points lie in a Gaussian beam: their places from its centre (2 x n), in its
    1/e^2 radii, so that the brightness is exp(-2 r^2)."""
    # A scanned beam (``scanners.launch_window``): the rays start across the first face or out
    # to 1.5 radii, and the beam's width is the Gaussian's own 1/e^2 diameter, with no edge.
    if isinstance(light, BeamField) and scanners.launch_window(state, light) is not None:
        return np.array(scanners.windowed_pupil(state, light, pupil_x, pupil_y))
    # Else the pupil's rim is the beam's edge (a light guide's point: that of its cone).
    return np.array([pupil_x, pupil_y]) / state.gaussian_fill_factor


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    """The mean of the rays' ``values``, each counted by its weight; NaN with no rays."""
    if np.size(values) == 0:
        return float("nan")
    return float(np.average(values, weights=weights))


# A weighted mean square below zero by no more than this (mm^2, a spread of 1 pm) is rounding.
ROUNDING_MEAN_SQUARE_MM2 = 1e-18


def root_of_mean_square(mean_square_mm2: float | np.ndarray) -> float | np.ndarray:
    """The RMS (mm) from a weighted mean square of distances (mm^2, one or many), taken about
    the weighted centroid.

    A mean square cannot be negative, but the measuring rays of a spot may carry negative
    weights (``shadow_quadrature`` takes vanes' shadows off that way, #414). For a spot that is
    nearly a point (an ideal lens, off the axis) the squares are then rounding, 1e-26 mm^2, and
    their weighted mean can come out just below zero: its root was NaN (#423). Such a value is
    taken as 0. One further below zero than ``ROUNDING_MEAN_SQUARE_MM2`` is not rounding but
    weights that are wrong; ``shadow_quadrature.measured_spot`` does not keep such rays, so it
    should not happen, and gives NaN, as no RMS is known.
    """
    mean_square = np.asarray(mean_square_mm2, dtype=float)
    rounding = (mean_square < 0.0) & (mean_square >= -ROUNDING_MEAN_SQUARE_MM2)
    with np.errstate(invalid="ignore"):  # below zero beyond rounding: NaN, with no warning
        root = np.sqrt(np.where(rounding, 0.0, mean_square))  # NaN (no rays) stays NaN
    return float(root) if root.ndim == 0 else root


def share(chosen: np.ndarray, weights: np.ndarray) -> float:
    """The share of the light (0 to 1) of the rays ``chosen`` picks out of all those
    ``weights`` is of."""
    return float(np.sum(weights[chosen]) / np.sum(weights))


def gaussian_diffraction_limit(
    frequency_over_cutoff: np.ndarray, pupil_over_edge: float = 1.0
) -> np.ndarray:
    """The MTF of an aberration-free circular pupil lit by a Gaussian beam, at frequencies
    given as fractions (0 to 1) of the cutoff.

    ``pupil_over_edge`` is the pupil's radius over that of the beam's edge: 1 where the edge
    is the pupil's rim, less where something cuts the beam inside its edge; towards 0 the
    pupil is evenly lit.

    It is the autocorrelation of the amplitude exp(-(k r)^2) over the unit pupil. For a shift s
    the product of the two copies is exp(-k^2 s^2 / 2) exp(-2 k^2 (x^2 + y^2)), about the
    middle of their overlap; its integral over y is an error function, and that over x is
    taken by Gauss-Legendre quadrature.
    """
    shifts = 2.0 * np.clip(np.asarray(frequency_over_cutoff, dtype=float), 0.0, 1.0)
    shifts = np.concatenate([[0.0], np.atleast_1d(shifts)])[:, None]  # in pupil radii
    k = pupil_over_edge
    nodes, node_weights = np.polynomial.legendre.leggauss(LIMIT_NODES)
    # Half the overlap of two unit discs runs from x = 0 to 1 - s/2. Substituting
    # x + s/2 = cos(angle) takes the square root out of its height, sin(angle).
    widest = np.arccos(shifts / 2.0)
    angle = widest * (nodes + 1.0) / 2.0
    x = np.cos(angle) - shifts / 2.0
    across = erf(np.sqrt(2.0) * k * np.sin(angle))  # the integral over y, but for a factor
    integrand = np.exp(-2.0 * (k * x) ** 2) * across * np.sin(angle)
    overlap = np.sum(integrand * node_weights, axis=1) * widest[:, 0] / 2.0
    values = np.exp(-((k * shifts[:, 0]) ** 2) / 2.0) * overlap
    return values[1:] / values[0]
