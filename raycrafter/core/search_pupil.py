"""How the light of a lens search lies across its pupil (#632): evenly, or as a Gaussian beam.

A laser beam has no edge: outside its 1/e^2 width it still has 13.5 % of its power, where the
aberrations are largest. A search judges it out to where something cuts it (``lit_width_mm``):
the first thing that is narrower, such as the face of the scan mirror, else
``scanners.GAUSSIAN_CUTOFF_RADII`` times its width, as far as the bench traces such a beam
(98.9 % of its power).

What counts for the Strehl ratio is the RMS wavefront error weighted by the light's AMPLITUDE, the
square root of its brightness, so that is the weight here: exp(-rho^2 / F^2) at the share ``rho``
of the lit radius, where F is the 1/e^2 width over the lit width
(``OpticalState.gaussian_fill_factor``). The rays are the points of a Gauss quadrature in rho^2 for
that weight: exact for as high an order of aberration as the same number of rays is in even light.
It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from raycrafter.core.scanners import GAUSSIAN_CUTOFF_RADII
from raycrafter.core.state import BeamProfile

GAUSSIAN, EVEN = str(BeamProfile.GAUSSIAN), str(BeamProfile.UNIFORM)
LARGEST_FILL = 10.0  # the bench takes no wider Gaussian beam over its lit width
_FINE_POINTS = 64  # of the rule that the few-point rules are made from


def checked_profile(profile: str) -> str:
    """The beam profile of a request.

    Raises
    ------
    ValueError
        If there is no such profile.
    """
    if str(profile) not in (GAUSSIAN, EVEN):
        raise ValueError(f"The beam profile must be {GAUSSIAN!r} or {EVEN!r}, not {profile!r}")
    return str(profile)


def lit_width_mm(beam_mm: float, profile: str, cut_mm: Iterable[float | None] = ()) -> float:
    """How wide the light is that a search judges (module docstring).

    Parameters
    ----------
    beam_mm : float
        The beam's diameter: a Gaussian one's at 1/e^2 of its middle's brightness.
    profile : str
        ``GAUSSIAN`` or ``EVEN``. Even light has an edge, and is judged as wide as it is.
    cut_mm : iterable of (float or None)
        The clear widths of what stands in the way of a Gaussian beam; None for no limit.

    Raises
    ------
    ValueError
        If hardly any of a Gaussian beam gets past them.
    """
    if profile == EVEN:
        return float(beam_mm)
    widths = [float(each) for each in cut_mm if each is not None]
    lit_mm = min([GAUSSIAN_CUTOFF_RADII * float(beam_mm), *widths])
    if beam_mm > LARGEST_FILL * lit_mm:
        raise ValueError(
            f"A beam of {beam_mm:g} mm is far wider than the {lit_mm:.1f} mm that it must pass: "
            "nearly all its light is lost"
        )
    return lit_mm


def fill_factor(beam_mm: float, profile: str, lit_mm: float) -> float | None:
    """The 1/e^2 width of a Gaussian beam over its lit width; None for even light."""
    return None if profile == EVEN else float(beam_mm) / float(lit_mm)


def light_sentence(beam_mm: float, profile: str, lit_mm: float) -> str:
    """What light the designs were judged in."""
    if profile == EVEN:
        return f"Judged in even light with a sharp edge, {beam_mm:g} mm wide."
    return (
        f"Judged with a Gaussian beam, {beam_mm:g} mm wide at 1/e^2 of its brightness, out to "
        f"{lit_mm:.1f} mm."
    )


@lru_cache(maxsize=64)
def radial_rule(points: int, fill: float | None) -> tuple[np.ndarray, np.ndarray]:
    """The squares of the relative radii and the weights (which add up to 1) of a Gauss
    quadrature over the pupil, weighted by the light's amplitude. ``fill`` as ``fill_factor``
    gives it."""
    nodes, weights = np.polynomial.legendre.leggauss(points)
    if fill is None:
        return (nodes + 1.0) / 2.0, weights / 2.0
    fine, share = np.polynomial.legendre.leggauss(_FINE_POINTS)
    square = (fine + 1.0) / 2.0
    share = share * np.exp(-square / fill**2)
    share /= share.sum()
    # The polynomials orthogonal under this weight, by their recurrence; the points are the
    # eigenvalues of its matrix (Golub and Welsch, 1969)
    diagonal, beside = np.zeros(points), np.zeros(points)
    before, current = np.zeros_like(square), np.ones_like(square)
    size = 1.0
    for order in range(points):
        diagonal[order] = (share * square * current**2).sum() / size
        after = (square - diagonal[order]) * current - beside[order] * before
        before, current = current, after
        new_size = float((share * current**2).sum())
        if order + 1 < points:
            beside[order + 1] = new_size / size
        size = new_size
    off = np.sqrt(beside[1:])
    places, vectors = np.linalg.eigh(np.diag(diagonal) + np.diag(off, 1) + np.diag(off, -1))
    return places, vectors[0] ** 2


def radial_moments(fill: float | None, highest: int) -> np.ndarray:
    """The means of rho^2, rho^4, ... rho^(2 highest) over the pupil, weighted by amplitude; the
    first is that of rho^0, 1."""
    square, weights = radial_rule(highest // 2 + 1, fill)
    return np.array([float((weights * square**power).sum()) for power in range(highest + 1)])


@dataclass(frozen=True, eq=False)
class SearchPupil:
    """The few rays that a wavefront is judged by in ``fast_trace``: 3 rings by 4 azimuths over half
    the pupil (the light is symmetric about the plane of the field), which gives the variance of
    any third-order wavefront exactly; then, of no weight, three rays at the rim, that only say how
    wide the light gets, and the chief ray.

    Attributes
    ----------
    x, y : ndarray
        Places in the pupil, over its lit radius.
    weights : ndarray
        They add up to 1.
    shape_covariance : ndarray [5, 5]
        Over the pupil, of the five third-order shapes of a wavefront: rho^4, rho^3 cos,
        rho^2 cos^2, rho^2, rho cos (piston taken out).
    coma_variance, oblique_astigmatism_variance : float
        Of rho^3 cos with its tilt taken out, and of rho^2 sin cos.
    """

    x: np.ndarray
    y: np.ndarray
    weights: np.ndarray
    shape_covariance: np.ndarray
    coma_variance: float
    oblique_astigmatism_variance: float


WEIGHTED_RAYS = 12  # the rays of ``SearchPupil`` that have a weight
_AZIMUTHS = np.deg2rad([22.5, 67.5, 112.5, 157.5])


@lru_cache(maxsize=64)
def search_pupil(fill: float | None) -> SearchPupil:
    """The rays for even light (None) or a Gaussian beam of this fill factor."""
    square, ring_weights = radial_rule(3, fill)
    radii = np.sqrt(square)
    x = np.r_[np.outer(radii, np.sin(_AZIMUTHS)).ravel(), 0.0, 0.0, 1.0, 0.0]
    y = np.r_[np.outer(radii, np.cos(_AZIMUTHS)).ravel(), 1.0, -1.0, 0.0, 0.0]
    weights = np.r_[np.repeat(ring_weights / 4.0, 4), 0.0, 0.0, 0.0, 0.0]
    radius_squared = x**2 + y**2
    shapes = np.stack([radius_squared**2, radius_squared * y, y**2, radius_squared, y])
    shapes, counted = shapes[:, :WEIGHTED_RAYS], weights[:WEIGHTED_RAYS]
    shapes = shapes - (shapes * counted).sum(axis=1, keepdims=True)
    _, second, fourth, sixth = radial_moments(fill, 3)
    return SearchPupil(
        x,
        y,
        weights,
        (shapes * counted) @ shapes.T,
        float(sixth - fourth**2 / second) / 2.0,
        float(fourth) / 8.0,
    )
