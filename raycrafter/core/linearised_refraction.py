"""Linearised refraction, a teaching switch (#343).

Snell's law, n1 sin(i1) = n2 sin(i2), is what makes a real lens bend rays non-linearly and so
produce coma and astigmatism. With the switch on, every refracting surface obeys the linear
law n1 i1 = n2 i2 instead (angles in radians, measured from the surface normal), so the
aberrations that come from the sine go away while the lenses stay real, thick, curved lenses.
What the switch does not touch: the surface sag (a sphere still reaches a ray earlier or later
than a plane would, so some spherical aberration remains) and the tangent that turns a ray's
angle into a height. Reflection, coatings and black boxes are unchanged.

The switch belongs to the session, not to a design: it is not saved in project files, not part
of undo, and ``build_optic`` reads it on every build. A tolerance analysis running in another
process does not see it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from optiland.interactions.refractive_reflective_model import RefractiveReflectiveModel
from optiland.rays import RealRays

_enabled = False


def is_enabled() -> bool:
    """Whether refraction is linearised in every build from now on."""
    return _enabled


def set_enabled(enabled: bool) -> None:
    """Switch linearised refraction on or off for the session."""
    global _enabled
    _enabled = bool(enabled)


def linearised_direction(
    incident: np.ndarray, normal: np.ndarray, index_ratio: np.ndarray | float
) -> np.ndarray:
    """The direction after refraction under n1 i1 = n2 i2.

    Parameters
    ----------
    incident : ndarray, shape (3, N)
        Unit direction cosines of the incoming rays.
    normal : ndarray, shape (3, N)
        Unit surface normals, each turned to face along its ray (incident . normal >= 0).
    index_ratio : float or ndarray
        n1 / n2.

    Returns
    -------
    ndarray, shape (3, N)
        Unit directions; NaN where the bent angle would pass 90 degrees (the linear law's
        stand-in for total internal reflection, as Optiland does for Snell's law).
    """
    cos_incidence = np.clip(np.sum(incident * normal, axis=0), 0.0, 1.0)
    incidence = np.arccos(cos_incidence)  # radians
    bent = index_ratio * incidence
    # The part of the ray across the normal: length sin(i). The new one has length sin(bent).
    across = incident - cos_incidence * normal
    sin_incidence = np.sin(incidence)
    # sin(bent)/sin(i) tends to the index ratio as i tends to 0 (and across is 0 there).
    small = sin_incidence < 1e-9
    scale = np.where(small, index_ratio, np.sin(bent) / np.where(small, 1.0, sin_incidence))
    direction = np.cos(bent) * normal + scale * across
    return np.where(bent > np.pi / 2, np.nan, direction)


class LinearisedRefractionModel(RefractiveReflectiveModel):
    """Refraction by n1 i1 = n2 i2; otherwise the plain refractive surface."""

    interaction_type = "linearised_refraction"

    def interact_real_rays(self, rays: RealRays) -> RealRays:
        """Refract (linearly) or reflect the rays, then apply coating and BSDF."""
        if self.is_reflective:
            return super().interact_real_rays(rays)
        normal_x, normal_y, normal_z = self.geometry.surface_normal(rays)
        rays.L0, rays.M0, rays.N0 = (np.copy(rays.L), np.copy(rays.M), np.copy(rays.N))
        # Face the normal along the ray, as Optiland does for its own refraction.
        sign = np.sign(rays.L0 * normal_x + rays.M0 * normal_y + rays.N0 * normal_z)
        normal = np.stack([normal_x, normal_y, normal_z]) * sign
        incident = np.stack([rays.L0, rays.M0, rays.N0])
        ratio = self.material_pre.n(rays.w) / self.material_post.n(rays.w)
        rays.L, rays.M, rays.N = linearised_direction(incident, normal, ratio)
        return self._apply_coating_and_bsdf(rays, normal_x, normal_y, normal_z)


def linearise(optic: Any) -> None:
    """Make every plain refracting surface of ``optic`` refract linearly, if the switch is on."""
    if not _enabled:
        return
    for surface in optic.surfaces.surfaces:
        model = surface.interaction_model
        if type(model) is RefractiveReflectiveModel and not model.is_reflective:
            surface.interaction_model = LinearisedRefractionModel(
                surface, False, model.coating, model.bsdf
            )
