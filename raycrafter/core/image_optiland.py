"""Optiland's curved image surface, met where each ray crosses it nearest its vertex plane.

Workaround for Optiland 0.7.0 (see ``optiland_fix.md``, "A steep ray meets a curved image at its
rim"; evaluation#87). A ray crosses a sphere twice. Optiland takes the first crossing on the half
that holds the vertex. On an image curved towards the lens that is the wrong one for a ray more
than 45 degrees from the axis: aimed at the vertex, it first crosses the half sphere close to its
equator, one radius from the axis, and was counted there. A lens surface is spared by its clear
aperture, which Optiland prefers a crossing inside of; the image has none (``optic_builder.
_add_image_surface``). Zemax meets a surface nearest its vertex plane, and so do the results that
move the image along the rays (``image_surface.on_shifted_image``).

It has no Qt code.
"""

from __future__ import annotations

import numpy as np
from optiland.geometries import EvenAsphere, StandardGeometry, ToroidalGeometry
from optiland.optic import Optic

from raycrafter.core.image_surface import ImageShape, from_vertex_plane

NEARER_MM = 1e-6  # by less than this both answers are the same crossing, and Optiland's is kept


class _NearestVertexPlane:
    """For a geometry of Optiland's: the crossing nearest the vertex plane."""

    image: ImageShape

    def distance(self, rays, aperture=None):
        """How far each ray travels to the surface; NaN for a ray that misses it."""
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            distance = np.asarray(super().distance(rays, aperture=aperture), dtype=float)
            x, y, z, L, M, N = (np.asarray(getattr(rays, name), dtype=float) for name in "xyzLMN")
            to_plane = -z / N
            height = from_vertex_plane(self.image, x + to_plane * L, y + to_plane * M, L / N, M / N)
            # Written so that a ray Optiland finds no crossing for (NaN) takes the one there is
            keep = ~(np.abs(height) < np.abs(z + distance * N) - NEARER_MM)
            keep &= np.isfinite(distance) | ~np.isfinite(height)
        return np.where(keep, distance, to_plane + height / N)


class _ImageConic(_NearestVertexPlane, StandardGeometry):
    """A sphere or conic."""


class _ImageAsphere(_NearestVertexPlane, EvenAsphere):
    """An even asphere."""


class _ImageToroid(_NearestVertexPlane, ToroidalGeometry):
    """A toroid."""


def give_image_shape(optic: Optic, surface_index: int, shape: ImageShape) -> None:
    """Give the image surface of the system, just added in this curved shape, the rule above."""
    surface = optic.surfaces.surfaces[surface_index]
    old = surface.geometry
    if isinstance(old, ToroidalGeometry):
        new = _ImageToroid(
            old.cs, old.R_rot, old.R_yz, old.k_yz, old.coeffs_poly_y, old.tol, old.max_iter
        )
    elif isinstance(old, EvenAsphere):
        new = _ImageAsphere(old.cs, old.radius, old.k, old.tol, old.max_iter, old.coefficients)
    else:
        new = _ImageConic(old.cs, old.radius, old.k)
    new.image = shape
    surface.geometry = new
