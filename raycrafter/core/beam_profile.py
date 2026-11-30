"""The beam profile: how bright each ray of a field is (#133).

A design's beams are uniform (the default) or Gaussian (``OpticalState.beam_profile``). The
profile moves no ray: it says how much light each one stands for, and the analyses weigh the
rays by it (spot sizes, best focus, and the shares of light on the detector, on the back
aperture and through the system).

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
simulation. The diffraction results (MTF, PSF, Strehl ratio, wavefront error) do not use the
profile yet, and say so (``diffraction_note``). Neither does the Airy radius, which is that of
an evenly lit pupil, wherever it is shown.

It has no Qt code.
"""

from __future__ import annotations

import numpy as np

from raycrafter.core import scan_mirror
from raycrafter.core.state import AnyField, BeamField, BeamProfile, OpticalState
from raycrafter.core.stop import filled_stop

GAUSSIAN_EDGE_SD = 2.0
# Points of the integral over the mirror's outline: rings of equal area, and places round each.
POWER_RINGS = 16
POWER_SPOKES = 48
DIFFRACTION_NOTE = "Computed for uniform light: the Gaussian beam profile is not used here yet"
UNIFORM_SUFFIX = " (uniform light)"  # added to the title of a plot that needs the note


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


def diffraction_note(state: OpticalState) -> str:
    """What a diffraction result of this design must say about the profile ("" if nothing)."""
    return DIFFRACTION_NOTE if is_gaussian(state) else ""


def title_suffix(notes: list[str]) -> str:
    """What a plot's title adds for a result with these notes ("" if nothing)."""
    return UNIFORM_SUFFIX if DIFFRACTION_NOTE in notes else ""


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


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    """The mean of the rays' ``values``, each counted by its weight; NaN with no rays."""
    if np.size(values) == 0:
        return float("nan")
    return float(np.average(values, weights=weights))


def share(chosen: np.ndarray, weights: np.ndarray) -> float:
    """The share of the light (0 to 1) of the rays ``chosen`` picks out of all those
    ``weights`` is of."""
    return float(np.sum(weights[chosen]) / np.sum(weights))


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
