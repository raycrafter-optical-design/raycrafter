"""Where a spot's rays cross the pupil, and the share of the pupil each stands for (#170).

A spot is drawn with a hexapolar pattern (rings evenly spaced in radius, a centre ray and a
rim ray, as in Zemax's spot diagram), but its numbers come from other rays. The RMS radius,
the centroid and the best focus are averages over the pupil, and evenly spaced rings sum
those badly where the aberrations rise steeply towards the rim: the RMS spot of a strongly
aspheric lens at its best focus came out up to 32% too big, even with each ring weighed by
its area. Gauss-Legendre rings in the square of the radius (the sampling of Zemax's RMS
operand) sum them almost exactly: within 0.01% of a sum over 30 x 64 points on every design
of the ``evaluation`` repo whose beam nothing cuts.

So a spot traces both (``spot_pupil``): the drawn rays, which count for nothing in the
averages, and the quadrature rays, which are not drawn. Whatever only measures, and draws no
spot (foci, collimation, centroids, gap optimisation), traces the quadrature rays alone
(``quadrature_pupil``).

Where something cuts the beam, the rays along the cut would still count in full, so the
numbers of a cut beam come from rays laid out over the lit part of the pupil instead
(``spots.refit_sparse_spots``, ``shadow_quadrature``, #410, #412).

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from raycrafter.core.beam_profile import gaussian_radii, has_gaussian_profile, ray_weights
from raycrafter.core.field_launch import (
    pupil_points,
)
from raycrafter.core.state import AnyField, OpticalState

SPOT_RINGS = 6  # hexapolar rings of the drawn spot (127 rays)
# Gauss-Legendre rings of the quadrature, the i-th (from the middle) of 6 i rays (126 rays).
# With 6 rings, the mean over the pupil of any polynomial in r^2 up to r^22 is exact.
QUADRATURE_RINGS = 6


@dataclass(frozen=True)
class SpotPupil:
    """Points over the unit pupil and what each one is for.

    ``x`` and ``y`` are normalised pupil coordinates (see ``ray_launch.launch_fields``).
    ``area`` is the share of the pupil's area each point stands for: the shares add up to 1,
    and a drawn point's is 0. ``drawn`` marks the points of the spot diagram.
    """

    x: np.ndarray
    y: np.ndarray
    area: np.ndarray
    drawn: np.ndarray

    @property
    def size(self) -> int:
        """The number of points."""
        return int(self.x.size)

    def weights(
        self,
        state: OpticalState,
        light: AnyField,
        pupil_x: np.ndarray | None = None,
        pupil_y: np.ndarray | None = None,
    ) -> np.ndarray:
        """The light each ray stands for: its brightness (``beam_profile.ray_weights``) times
        its share of the pupil.

        ``pupil_x`` and ``pupil_y`` are where the rays were launched, if not at this pattern's
        own points: a pattern squeezed into the part of the pupil whose light gets through
        (``pupil_fit``) keeps the shares of the points it was made from.
        """
        x = self.x if pupil_x is None else pupil_x
        y = self.y if pupil_y is None else pupil_y
        return ray_weights(state, light, x, y) * self.area

    def gaussian_radii(
        self,
        state: OpticalState,
        light: AnyField,
        pupil_x: np.ndarray | None = None,
        pupil_y: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Where the rays lie in a Gaussian beam (``beam_profile.gaussian_radii``), or None for
        uniform light. ``pupil_x`` and ``pupil_y``: as for ``weights``."""
        if not has_gaussian_profile(state, light):
            return None
        x = self.x if pupil_x is None else pupil_x
        y = self.y if pupil_y is None else pupil_y
        return gaussian_radii(state, light, x, y)


@lru_cache(maxsize=4)
def spot_pupil(rings: int = SPOT_RINGS) -> SpotPupil:
    """The rays of a spot: the drawn hexapolar ones (``rings`` of them) first, then the
    quadrature ones, which do not depend on ``rings``."""
    drawn_x, drawn_y = pupil_points("hexapolar", rings)
    quadrature = quadrature_pupil()
    return SpotPupil(
        x=_read_only(np.concatenate([drawn_x, quadrature.x])),
        y=_read_only(np.concatenate([drawn_y, quadrature.y])),
        area=_read_only(np.concatenate([np.zeros(drawn_x.size), quadrature.area])),
        drawn=_read_only(np.arange(drawn_x.size + quadrature.size) < drawn_x.size),
    )


@lru_cache(maxsize=1)
def quadrature_pupil() -> SpotPupil:
    """Gauss-Legendre rings in the square of the pupil radius, evenly stepped round, none
    of them drawn.

    The i-th ring from the middle has 6 i points, half a step off the x axis, so the pattern
    is symmetric about both axes.
    """
    nodes, node_weights = np.polynomial.legendre.leggauss(QUADRATURE_RINGS)
    xs, ys, areas = [], [], []
    for ring, (node, node_weight) in enumerate(zip(nodes, node_weights), start=1):
        # r^2 = (node + 1) / 2 maps the nodes on -1 to 1 onto the pupil; the ring's share of
        # the area is half its node weight, split evenly between its points.
        radius = np.sqrt((node + 1.0) / 2.0)
        count = 6 * ring
        angle = 2.0 * np.pi * (np.arange(count) + 0.5) / count
        xs.append(radius * np.cos(angle))
        ys.append(radius * np.sin(angle))
        areas.append(np.full(count, node_weight / 2.0 / count))
    x = np.concatenate(xs)
    return SpotPupil(
        x=_read_only(x),
        y=_read_only(np.concatenate(ys)),
        area=_read_only(np.concatenate(areas)),
        drawn=_read_only(np.zeros(x.size, dtype=bool)),
    )


def _read_only(values: np.ndarray) -> np.ndarray:
    """The array, marked so that a shared (cached) one cannot be changed."""
    values.flags.writeable = False
    return values
