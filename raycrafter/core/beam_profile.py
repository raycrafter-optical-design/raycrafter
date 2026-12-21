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
  ``OpticalState.stop_fill_fraction``);
- under a scan mirror, the mirror at rest. The laser then stands still in front of the mirror,
  its 1/e^2 radius F times half the minor axis, and a ray is as bright as the part of the laser it was
  reflected from. So as the mirror turns, the power coming off it changes
  (``mirror_power_shares``). A converging or diverging laser is taken to be as wide at the
  mirror as a collimated one. An underfilled laser (``ScanMirror.underfilled``) is the edge
  itself: its own diameter, and the mirror only clips it (also ``mirror_power_shares``).

Object points are uniform, unless they are a light guide's (``raycrafter.core.light_guide``):
their cones are then Gaussian across the entrance pupil, the edge being the cone of the guide's
NA. Light from a scene is uniform too: relative illumination and image
simulation. The Airy radius is always that of an evenly lit pupil (a Gaussian one gives a
slightly wider core with fainter rings); where the beams are Gaussian, what shows it says so
(``airy_note``, ``airy_name``).

It has no Qt code.
"""

from __future__ import annotations

import numpy as np
from scipy.special import erf

from raycrafter.core import scan_mirror, scanners
from raycrafter.core.state import AnyField, BeamField, BeamProfile, OpticalState
from raycrafter.core.stop import aimed_stop

DEFAULT_FILL_FACTOR = 1.0  # the 1/e^2 diameter is the edge's
# The fill factors allowed: from an edge at 10 times the 1/e^2 radius (all the light, sharply
# peaked) to one at a tenth of it (very nearly even, 2% of the light through).
FILL_FACTOR_RANGE = (0.1, 10.0)
# Points of the integral over the mirror's outline: rings of equal area, and places round each.
POWER_RINGS = 16
POWER_SPOKES = 48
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


def is_gaussian(state: OpticalState) -> bool:
    """Whether the design's light is Gaussian: its profile is, and its fields are beams or a
    light guide's points (``raycrafter.core.light_guide``); other object points are uniform."""
    if state.beam_profile != BeamProfile.GAUSSIAN:
        return False
    return not state.has_finite_object or state.light_guide is not None


def airy_note(state: OpticalState) -> str:
    """What must be said of the Airy radius of this design: "uniform pupil" where its beams
    are Gaussian, as the radius is still that of an evenly lit pupil; otherwise ""."""
    return "uniform pupil" if is_gaussian(state) else ""


def airy_name(note: str) -> str:
    """ "Airy radius", with an ``airy_note`` after it in brackets."""
    return f"Airy radius ({note})" if note else "Airy radius"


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
        One weight per ray: all 1 for uniform light.
    """
    pupil_x, pupil_y = np.asarray(pupil_x, dtype=float), np.asarray(pupil_y, dtype=float)
    if not is_gaussian(state) or (not isinstance(light, BeamField) and state.light_guide is None):
        return np.ones(pupil_x.size)
    if not isinstance(light, BeamField):
        # A light guide's point: the edge is that of its cone, the edge of the pupil.
        return gaussian_intensity(pupil_x**2 + pupil_y**2, state.gaussian_fill_factor)
    # A scanner shapes its laser's beam (``scanners.face_window``): the rays start across its
    # face, and the beam's width is the Gaussian's own 1/e^2 diameter, with no edge of its own.
    if scanners.face_window(state, light) is not None:
        across, along = scanners.windowed_pupil(state, light, pupil_x, pupil_y)
        return gaussian_intensity(across**2 + along**2, 1.0)
    across, along = pupil_x, pupil_y
    # An underfilled laser's pupil is its own section, whose edge is the Gaussian's.
    overfilled_mirror = state.scan_mirror.enabled and not state.scan_mirror.underfilled
    if overfilled_mirror and aimed_stop(state) is None:
        across, along = scan_mirror.laser_coordinates(
            state, pupil_x, pupil_y, light.angle_deg, light.angle_x_deg
        )
    return gaussian_intensity(across**2 + along**2, state.gaussian_fill_factor)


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


def mirror_power_shares(state: OpticalState, angles_deg: np.ndarray) -> np.ndarray:
    """The share (0 to 1) of the whole laser's power that comes off the scan mirror, for a
    beam at each angle.

    Empty where there is no answer: without a mirror, for uniform light (whose laser has no
    known width), or while the fields fill the stop.
    """
    if not (state.scan_mirror.enabled and is_gaussian(state)) or aimed_stop(state) is not None:
        return np.empty(0)
    # Points over the unit pupil, with the weights of their mean: Gauss-Legendre in the
    # square of the radius (equal areas), even steps round.
    nodes, node_weights = np.polynomial.legendre.leggauss(POWER_RINGS)
    radius = np.sqrt((nodes + 1.0) / 2.0)[:, None]
    spoke = 2.0 * np.pi * np.arange(POWER_SPOKES)[None, :] / POWER_SPOKES
    pupil_x, pupil_y = (radius * np.cos(spoke)).ravel(), (radius * np.sin(spoke)).ravel()
    mean_weights = np.repeat(node_weights / 2.0, POWER_SPOKES) / POWER_SPOKES

    fill_factor = state.gaussian_fill_factor
    if state.scan_mirror.underfilled:
        return _underfilled_power_shares(state, angles_deg, pupil_x, pupil_y, mean_weights)
    # The laser's whole power, its brightness 1 at its centre, in units of half the minor axis
    # (its 1/e^2 radius is ``fill_factor`` of those): the integral of exp(-2 r^2 / F^2).
    whole_power = np.pi * fill_factor**2 / 2.0
    shares = []
    for angle_deg in np.asarray(angles_deg, dtype=float):
        across, along = scan_mirror.laser_coordinates(state, pupil_x, pupil_y, angle_deg)
        mean = np.sum(mean_weights * gaussian_intensity(across**2 + along**2, fill_factor))
        area = np.pi * scan_mirror.outline_width_along(state, angle_deg)  # of the outline
        shares.append(float(mean) * area / whole_power)
    return np.array(shares)


def _underfilled_power_shares(
    state: OpticalState,
    angles_deg: np.ndarray,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    mean_weights: np.ndarray,
) -> np.ndarray:
    """``mirror_power_shares`` for an underfilled laser: the share of its (edge-cut) Gaussian
    power that falls on the face, from where its rays meet the turned face."""
    brightness = gaussian_intensity(pupil_x**2 + pupil_y**2, state.gaussian_fill_factor)
    shares = []
    for angle_deg in np.asarray(angles_deg, dtype=float):
        hits = scan_mirror.mirror_rays(state, pupil_x, pupil_y, angle_deg).hits_face
        shares.append(
            float(np.sum(mean_weights * brightness * hits) / np.sum(mean_weights * brightness))
        )
    return np.array(shares)
