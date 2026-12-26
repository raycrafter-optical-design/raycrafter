"""Where to trace rays to integrate over a whole circular pupil: polar Gauss-Legendre points.

The RMS wavefront is an integral over the pupil, not a picture of it. Summed over the square
grid the PSF needs (33 or 65 rays across), it is short of converged by 1 % at 33 across and 0.15 %
at 129, falling as one over the square of the rays across (#271): the grid's staircase round the
circle, plus the trapezoid rule's error. Zemax's own RMS wavefront operand is a Gaussian
quadrature over rings and arms.

An uncut circular pupil needs no staircase, and a smooth wavefront has an integral that this
quadrature gets very nearly exactly from a few hundred rays:

- Round each ring the wavefront is periodic, so equal steps of angle (``spokes`` of them, offset
  half a step so that no ray lies on the axis) give its integral exactly up to the harmonic
  ``spokes - 1`` of the integrand.
- Across rings the area is r dr = du / 2 with u = r^2, and what is left of the integrand after
  the angles are averaged is a polynomial in u (a smooth wavefront's even powers of r), so
  Gauss-Legendre in u with ``rings`` points is exact to degree ``2 rings - 1`` in u, that is r to
  the ``4 rings - 2``.

``polar_nodes`` gives the points and the share of the pupil's area each stands for. It is for
the RMS wavefront (``pupil_wave.PupilWave.nodes``) over an uncut pupil; the PSF and MTF need the
grid and keep it. A pupil cut by a rim has points of its own (``cut_pupil_quadrature``, the sweep
over field angle, the wavefront autofocus and tolerancing) or the grid and its edge rays (``rim_quadrature``).

The Strehl ratio, the peak of the PSF, is an integral over the pupil too (#571), and the sweep and
tolerancing take it from these points (``PupilWave.strehl``): the PSF's sum needs the density of the
rays in direction cosine, J, which ``polar_jacobian`` gets from the points themselves. For the
points of a cut pupil, whose rows end at the edge of the light, ``fitted_jacobian`` takes it from a
polynomial fitted through them (evaluation #275).

It has no Qt code.
"""

from __future__ import annotations

import numpy as np

QUADRATURE_RINGS = 12  # Gauss-Legendre points across the pupil's radius (in r squared)
QUADRATURE_SPOKES = 36  # equal steps of angle round each ring
JACOBIAN_FIT_DEGREE = 8  # of the polynomial in x and y that ``fitted_jacobian`` fits


def polar_nodes(
    rings: int = QUADRATURE_RINGS, spokes: int = QUADRATURE_SPOKES
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points of the unit pupil (x, y) and the share of its area each stands for (they add up
    to 1), ``rings`` of them in radius times ``spokes`` round each ring, ring by ring."""
    points, weights = np.polynomial.legendre.leggauss(rings)
    squared_radius = 0.5 * (points + 1.0)  # u from 0 to 1
    ring_share = 0.5 * weights  # of the area, which is du / 2 over 2 pi: u in 0..1 sums to 1
    radius = np.sqrt(squared_radius)
    angle = (np.arange(spokes) + 0.5) * (2.0 * np.pi / spokes)
    x = (radius[:, None] * np.cos(angle)[None, :]).ravel()
    y = (radius[:, None] * np.sin(angle)[None, :]).ravel()
    share = np.repeat(ring_share / spokes, spokes)
    return x, y, share


def polar_jacobian(
    x: np.ndarray, y: np.ndarray, first: np.ndarray, second: np.ndarray, spokes: int
) -> np.ndarray:
    """J = |d(first, second) / d(x, y)| at the points of ``polar_nodes`` (ring by ring, ``spokes``
    to a ring, an even number): where the pupil's cells spread to in (first, second), the direction
    cosines.

    The derivatives come from the points alone and are as good as the integrals over them: round
    each ring from its Fourier series (exact up to the harmonic ``spokes / 2 - 1``), along each
    diameter from the polynomial through its ``2 rings`` points (a spoke and the one opposite it,
    at the radii r and -r: spread like Chebyshev points, so that a polynomial of that degree
    amplifies the rays' rounding by hundreds, not the hundred thousand it does through the rings
    on one side of the centre). With r and the angle as the coordinates,
    J = |f_r g_angle - f_angle g_r| / r.
    """
    if spokes % 2:
        raise ValueError("polar_jacobian needs an even number of spokes")
    rings = x.size // spokes
    radius = np.hypot(x, y).reshape(rings, spokes)[:, 0]
    around = np.fft.fftfreq(spokes, d=1.0 / spokes)
    around[spokes // 2] = 0.0  # the highest harmonic has no derivative that is real
    along = _derivative_matrix(np.concatenate([-radius[::-1], radius]))

    def derivatives(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows = values.reshape(rings, spokes)
        # ``around`` counts whole turns: the derivative with the angle in radians
        d_angle = np.fft.ifft(1j * around * np.fft.fft(rows, axis=1), axis=1).real
        # A diameter: the opposite spoke is at -r, taken from the far side inwards
        diameters = np.concatenate([np.roll(rows, spokes // 2, axis=1)[::-1], rows])
        return (along @ diameters)[rings:], d_angle

    first_r, first_angle = derivatives(first)
    second_r, second_angle = derivatives(second)
    jacobian = np.abs(first_r * second_angle - first_angle * second_r) / radius[:, None]
    return jacobian.ravel()


def fitted_jacobian(
    x: np.ndarray, y: np.ndarray, first: np.ndarray, second: np.ndarray
) -> np.ndarray:
    """J = |d(first, second) / d(x, y)|, up to a constant factor, at points of the pupil laid out in
    any way: from the polynomial of degree ``JACOBIAN_FIT_DEGREE`` in x and y fitted through them
    by least squares. A factor is all the same to weights that are divided by their sum."""
    # x and y each from -1 to 1 over the points, so that the powers stay well apart
    across, up = (
        (values - 0.5 * (values.max() + values.min())) / max(0.5 * float(np.ptp(values)), 1e-12)
        for values in (x, y)
    )
    powers = [
        (i, j) for i in range(JACOBIAN_FIT_DEGREE + 1) for j in range(JACOBIAN_FIT_DEGREE + 1 - i)
    ]
    across_powers, up_powers = (
        np.vander(values, JACOBIAN_FIT_DEGREE + 1, increasing=True) for values in (across, up)
    )
    terms = np.column_stack([across_powers[:, i] * up_powers[:, j] for i, j in powers])
    d_across = np.column_stack(
        [i * across_powers[:, max(i - 1, 0)] * up_powers[:, j] for i, j in powers]
    )
    d_up = np.column_stack(
        [j * across_powers[:, i] * up_powers[:, max(j - 1, 0)] for i, j in powers]
    )
    # The normal equations: 45 by 45, not one row for each of some 1700 points, so a fraction of
    # the time. They lose half the digits, which leaves far more than the weights need.
    fitted = np.linalg.lstsq(
        terms.T @ terms, terms.T @ np.column_stack([first, second]), rcond=None
    )[0]
    (first_x, second_x), (first_y, second_y) = (d_across @ fitted).T, (d_up @ fitted).T
    return np.abs(first_x * second_y - first_y * second_x)


def largest_step_between_stretches(
    values: np.ndarray, x: np.ndarray, y: np.ndarray, place: np.ndarray, per_stretch: int
) -> float:
    """The most ``values`` change between neighbouring points of ``cut_pupil_quadrature.lit_nodes``:
    along each lit stretch of a spoke (``per_stretch`` points), and from it to the next one round.

    ``place`` is each point's number among those laid out: rays that did not arrive leave gaps.
    Points of two stretches in a row are neighbours if they are no further apart than the widest
    gap along a stretch (the stretches on either side of an obstruction are not)."""
    shape = (int(place.max()) // per_stretch + 1, per_stretch)
    laid_out = np.full((3, *shape), np.nan)
    laid_out[:, place // per_stretch, place % per_stretch] = values, x, y
    along, round_about = np.diff(laid_out, axis=2), laid_out - np.roll(laid_out, -1, axis=1)
    gaps = np.hypot(along[1], along[2])
    widest = gaps[np.isfinite(gaps)].max(initial=0.0)
    near = np.hypot(round_about[1], round_about[2]) <= widest  # False where a point is missing
    steps = np.abs(np.concatenate([along[0].ravel(), round_about[0][near]]))
    return float(steps[np.isfinite(steps)].max(initial=0.0))


def _derivative_matrix(points: np.ndarray) -> np.ndarray:
    """D with D @ f = f' at ``points``, for the polynomial through f at all of them (barycentric)."""
    count = points.size
    difference = points[:, None] - points[None, :]
    np.fill_diagonal(difference, 1.0)
    weight = 1.0 / np.prod(difference, axis=1)
    np.fill_diagonal(difference, np.inf)
    matrix = (weight[None, :] / weight[:, None]) / difference
    matrix[np.arange(count), np.arange(count)] = -matrix.sum(axis=1)
    return matrix
