"""The beam profile: how bright each ray of a field is (#133).

A design's beams are uniform (the default) or Gaussian (``OpticalState.beam_profile``). The
profile moves no ray: it says how bright each one is, and the analyses weigh the rays by it
(spot sizes, best focus, and the shares of light on the detector, on the back
aperture and through the system). In the diffraction results (MTF, PSF, Strehl ratio,
wavefront error) it is the brightness across the pupil: each ray's wave has an amplitude of
the square root of its weight, and the "diffraction limit" is that of a perfect system lit
this way.

A Gaussian beam is cut off at its edge, GAUSSIAN_EDGE_SD standard deviations of the intensity
from its centre, which is its 1/e^2 radius. Its brightness at r times that radius is
exp(-2 r^2), so 1 - exp(-2) = 86.5% of the light of the uncut beam is inside the edge. The edge
is:

- the beam's own width, about its own centre wherever it is offset;
- the stop, while the fields fill it;
- under a scan mirror, the mirror at rest. The laser then stands still in front of the mirror,
  its 1/e^2 radius half the minor axis, and a ray is as bright as the part of the laser it was
  reflected from. So as the mirror turns, the power coming off it changes
  (``mirror_power_shares``). A converging or diverging laser is taken to be as wide at the
  mirror as a collimated one.

Object points are uniform, and so is light from a scene: relative illumination and image
simulation. The Airy radius is always that of an evenly lit pupil (a Gaussian one gives a
slightly wider core with fainter rings); where the beams are Gaussian, what shows it says so
(``airy_note``, ``airy_name``).

It has no Qt code.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.special import erf

from raycrafter.core import scan_mirror
from raycrafter.core.state import AnyField, BeamField, BeamProfile, OpticalState
from raycrafter.core.stop import filled_stop

GAUSSIAN_EDGE_SD = 2.0
# Points of the integral over the mirror's outline: rings of equal area, and places round each.
POWER_RINGS = 16
POWER_SPOKES = 48
EXACT_POWER = 3  # ``ring_weights`` averages r^(2 k) exactly for k up to this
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


def is_gaussian(state: OpticalState) -> bool:
    """Whether the design's light is Gaussian: its profile is, and its fields are beams."""
    return state.beam_profile == BeamProfile.GAUSSIAN and not state.has_finite_object


def airy_note(state: OpticalState) -> str:
    """What must be said of the Airy radius of this design: "uniform pupil" where its beams
    are Gaussian, as the radius is still that of an evenly lit pupil; otherwise ""."""
    return "uniform pupil" if is_gaussian(state) else ""


def airy_name(note: str) -> str:
    """ "Airy radius", with an ``airy_note`` after it in brackets."""
    return f"Airy radius ({note})" if note else "Airy radius"


def gaussian_intensity(radius_squared: np.ndarray) -> np.ndarray:
    """The brightness of a Gaussian beam against the square of the distance from its centre,
    in radii of its edge; 1 at the centre."""
    return np.exp(-0.5 * GAUSSIAN_EDGE_SD**2 * np.asarray(radius_squared, dtype=float))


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
    if state.beam_profile != BeamProfile.GAUSSIAN or not isinstance(light, BeamField):
        return np.ones(pupil_x.size)
    across, along = pupil_x, pupil_y
    if state.scan_mirror.enabled and filled_stop(state) is None:
        angle_x_deg = getattr(light, "angle_x_deg", 0.0)  # of a ``ray_launch.TiltedBeam``
        across, along = scan_mirror.laser_coordinates(
            state, pupil_x, pupil_y, light.angle_deg, angle_x_deg
        )
    return gaussian_intensity(across**2 + along**2)


@lru_cache(maxsize=16)
def ring_weights(ray_count: int) -> np.ndarray:
    """The relative area of the pupil each ray of a hexapolar pattern stands for.

    The pattern is a central ray, then n rings at radii 1/n to 1, the i-th of 6 i rays. The
    rays are spread evenly, but those on the rim have area on one side of them only. Counting
    all alike made defocused spots 8% too wide, and put the best focus of a lens with
    spherical aberration 0.77 of the way to its marginal focus, not 2/3.

    The weights are the nearest to those areas (each ring that of the pupil nearest to it)
    that give the averages over the pupil of 1, r^2, r^4 and r^6 exactly, and so the RMS spot
    of any mix of defocus and primary spherical aberration. With fewer than four rings, where
    those weights would not all be positive, fewer powers are exact.

    Where something cuts the beam, the rays along the cut are still counted in full.

    Raises
    ------
    ValueError
        If no hexapolar pattern has this many rays.
    """
    rings = round((-3.0 + np.sqrt(12.0 * ray_count - 3.0)) / 6.0) if ray_count > 0 else -1
    if rings < 0 or 1 + 3 * rings * (rings + 1) != ray_count:
        raise ValueError(f"No hexapolar pattern has {ray_count} rays")
    rays_in_ring = np.array([1, *(6 * np.arange(1, rings + 1))])
    if rings == 0:
        return _read_only(np.ones(1))
    of_ring = np.ones(rings + 1)
    of_ring[[0, -1]] = 0.5
    area = of_ring * rays_in_ring / np.sum(of_ring * rays_in_ring)

    # The smallest change, relative to the areas, that makes the averages exact: the average
    # of r^(2 k) over the unit disc is 1 / (k + 1).
    powers = np.arange(min(EXACT_POWER, rings - 1) + 1)
    values = (np.arange(rings + 1) / rings) ** (2 * powers[:, None])
    missing = 1.0 / (powers + 1.0) - values @ area
    area += area * (values.T @ np.linalg.solve((values * area) @ values.T, missing))
    return _read_only(np.repeat(area / rays_in_ring * ray_count, rays_in_ring))


def _read_only(values: np.ndarray) -> np.ndarray:
    """The array, marked so that a shared (cached) one cannot be changed."""
    values.flags.writeable = False
    return values


def spot_weights(
    state: OpticalState, light: AnyField, pupil_x: np.ndarray, pupil_y: np.ndarray
) -> np.ndarray:
    """The light each ray of a hexapolar spot stands for: its brightness (``ray_weights``)
    times the area of the pupil it stands for (``ring_weights``)."""
    return ray_weights(state, light, pupil_x, pupil_y) * ring_weights(np.size(pupil_x))


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    """The mean of the rays' ``values``, each counted by its weight; NaN with no rays."""
    if np.size(values) == 0:
        return float("nan")
    return float(np.average(values, weights=weights))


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
    if not (state.scan_mirror.enabled and is_gaussian(state)) or filled_stop(state) is not None:
        return np.empty(0)
    # Points over the unit pupil, with the weights of their mean: Gauss-Legendre in the
    # square of the radius (equal areas), even steps round.
    nodes, node_weights = np.polynomial.legendre.leggauss(POWER_RINGS)
    radius = np.sqrt((nodes + 1.0) / 2.0)[:, None]
    spoke = 2.0 * np.pi * np.arange(POWER_SPOKES)[None, :] / POWER_SPOKES
    pupil_x, pupil_y = (radius * np.cos(spoke)).ravel(), (radius * np.sin(spoke)).ravel()
    mean_weights = np.repeat(node_weights / 2.0, POWER_SPOKES) / POWER_SPOKES

    shares = []
    for angle_deg in np.asarray(angles_deg, dtype=float):
        across, along = scan_mirror.laser_coordinates(state, pupil_x, pupil_y, angle_deg)
        mean = np.sum(mean_weights * gaussian_intensity(across**2 + along**2))
        # The outline's area against the laser's whole power, whose intensity is
        # (2 / pi) exp(-2 r^2) in units of its 1/e^2 radius.
        area = np.pi * scan_mirror.outline_width_along(state, angle_deg)
        shares.append(float(mean) * area * 2.0 / np.pi)
    return np.array(shares)
