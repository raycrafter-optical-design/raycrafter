"""Optiland's toroid as a cylindrical lens face (#365): two workarounds for Optiland 0.6.3.

``optic_builder`` makes each cylindrical surface Optiland's toroid with a flat x-z section, and
then calls ``give_cylinder_face``, which does two things (each recorded in ``optiland_fix.md``):

**The paraxial section.** Optiland's paraxial trace is of the y-z section only, and reads a
surface's ``geometry.radius`` alone, ignoring a toroid's x-z radius and the surface's turn about
the axis (``rz``). A cylinder turned by 90 degrees would still have its power in y. So the
``radius`` of each cylinder's geometry is set to that of its section along y: its own radius
unturned, flat turned by 90 degrees (``cylinders``). Every paraxial result (focal lengths, focal
points, pupils, f-number) is then that of the y-z section, the one the side view shows. The x-z
section's paraxial values come from a system with every lens turned a further 90 degrees
(``cylinder_focus``). Not an Optiland bug: its paraxial trace is meant for systems of
revolution. Keep this while Optiland has no paraxial trace of two sections.

**Where a ray meets the face.** Optiland finds it by Newton's method, started where the ray meets
the sphere of ``geometry.radius``. A ray that misses that sphere, more than ``|radius|`` from the
axis though within the face's height, starts from NaN and is lost: at the corners of a steep
rectangular cylinder (LJ1075L1-A, R = 12.9 mm, 22 x 20 mm) about 4 % of a beam that fills it.
Such rays are started again from the plane of the vertex (``_SeededToroid``), as Optiland's
``master`` does since its PR #935 (https://github.com/optiland/optiland/pull/935), not yet
released. Remove this when a release has it (see ``optiland_fix.md``).

It has no Qt code.
"""

from __future__ import annotations

import math

import numpy as np
from optiland.geometries import ToroidalGeometry
from optiland.optic import Optic

from raycrafter.core.prescription import LensSurface


class _SeededToroid(ToroidalGeometry):
    """Optiland's toroid, with a ray that misses the sphere its iteration starts on started
    again from the plane of the vertex (see the module docstring)."""

    def distance(self, rays, aperture=None):
        """How far each ray travels to the surface; NaN if it does not meet it."""
        travelled = super().distance(rays, aperture=aperture)
        missed = ~np.isfinite(np.asarray(travelled))
        if not missed.any() or not math.isfinite(float(self.radius)):
            return travelled  # a flat seed already: nothing more to try
        sphere_radius = self.radius
        self.radius = math.inf  # the seed is the plane z = 0 (the paraxial trace reads it too)
        try:
            from_plane = super().distance(rays, aperture=aperture)
        finally:
            self.radius = sphere_radius
        # As Optiland's own fix: a root behind the ray is no meeting point.
        from_plane = np.where(np.asarray(from_plane) > 0.0, from_plane, np.nan)
        return np.where(missed, from_plane, travelled)


def give_cylinder_face(
    optic: Optic, surface_index: int, surface: LensSurface, quarter_turned: bool
) -> None:
    """Make one cylindrical surface of the system, just added as Optiland's toroid, right for
    the real and paraxial traces (see the module docstring)."""
    optic_surface = optic.surfaces.surfaces[surface_index]
    toroid = optic_surface.geometry
    seeded = _SeededToroid(
        toroid.cs,
        toroid.R_rot,
        toroid.R_yz,
        conic=toroid.k_yz,
        coeffs_poly_y=list(np.asarray(toroid.coeffs_poly_y)),
        tol=toroid.tol,
        max_iter=toroid.max_iter,
    )
    seeded.radius = math.inf if quarter_turned else surface.radius
    optic_surface.geometry = seeded
