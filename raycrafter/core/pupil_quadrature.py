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
the RMS wavefront (``wavefront.PupilWave.nodes``) over an uncut pupil; the PSF and MTF need the
grid and keep it. A pupil cut by a rim has points of its own (``cut_pupil_quadrature``, the sweep
over field angle, the wavefront autofocus and tolerancing) or the grid and its edge rays (``rim_quadrature``).

It has no Qt code.
"""

from __future__ import annotations

import numpy as np

QUADRATURE_RINGS = 12  # Gauss-Legendre points across the pupil's radius (in r squared)
QUADRATURE_SPOKES = 36  # equal steps of angle round each ring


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
