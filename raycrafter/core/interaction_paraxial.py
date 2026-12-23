"""Optiland workaround: its paraxial trace ignores interaction models (#266, #363, evaluation#119).

Optiland's paraxial trace (``ParaxialRayTracer.trace_generic``) and its ray-transfer matrices
(``Paraxial._interaction_matrix``) treat a surface as plain refraction by its radius and indices,
or as an ideal lens for an Optiland "paraxial" surface: they never ask a surface's interaction
model. That is wrong for two of ours, whose models therefore give their own 2x2 matrix
(``paraxial_matrix(wavelength_um)``, on the slopes dy/dz either side of the surface):

- A black box (``black_box.BlackBoxInteraction``) is a flat surface in air, so without this its
  focal length, focal points, pupils, f-number and Seidel sums are those of no lens at all, and
  the wavefront's reference sphere (centred on the paraxial exit pupil) is in the wrong place.
- A datasheet objective (``objective_optiland.AplanaticInteractionModel``) maps real rays with
  the datasheet's object index, whatever the index of the medium in front of it is at the
  wavelength. Optiland's ideal lens uses the medium's, so paraxial results were 0.3 to 0.5 %
  off the rays near the axis.

``use_interaction_paraxial`` gives a system that holds such a surface its own ``Paraxial``, which
does what Optiland does everywhere but there. Other systems keep Optiland's own.
``trace_generic`` here is a copy of Optiland 0.7.1's with one branch added (and without its
branch for Abbe lenses, which RayCrafter does not use); keep it in step with the pinned version.
See ``optiland_fix.md``.

Remove when: a release makes the paraxial trace use a surface's interaction model
(``interact_paraxial_rays``); ``test_black_box.py`` checks that it still does not.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import optiland.backend as be
from optiland.optic import Optic
from optiland.paraxial import Paraxial
from optiland.raytrace.paraxial_ray_tracer import ParaxialRayTracer
from optiland.surfaces import ObjectSurface


def has_own_matrix(surface: Any) -> bool:
    """Whether an Optiland surface's interaction model gives its own paraxial matrix."""
    return hasattr(getattr(surface, "interaction_model", None), "paraxial_matrix")


def own_matrix_step(
    surface: Any, height: Any, slope: Any, wavelength_um: float, reverse: bool
) -> tuple[Any, Any]:
    """A paraxial ray (``height``, ``slope``) through a surface with a matrix of its own.

    Forwards: the matrix ``[[a, b], [c, d]]``. Backwards, Optiland's slopes are those of a ray
    travelling the other way (their sign flipped), and the inverse matrix is, in those slopes,
    ``[[d, b], [c, a]]`` over the determinant.
    """
    (a, b), (c, d) = surface.interaction_model.paraxial_matrix(wavelength_um)
    if reverse:
        determinant = a * d - b * c
        a, b, c, d = d / determinant, b / determinant, c / determinant, a / determinant
    return a * height + b * slope, c * height + d * slope


class InteractionParaxialRayTracer(ParaxialRayTracer):
    """Optiland's paraxial ray tracer, using surfaces' own matrices (see the module's docstring)."""

    def trace_generic(
        self,
        y: Any,
        u: Any,
        z: Any,
        wavelength: float,
        reverse: bool = False,
        skip: int = 0,
        path: Any = None,
    ) -> tuple[Any, Any]:
        """Optiland 0.7.1's ``ParaxialRayTracer.trace_generic``, with a branch for own matrices."""
        y_ = self._process_input(y)
        u_ = self._process_input(u)
        z_ = self._process_input(z)

        sequence = self.prepare_scalar_sequence(
            wavelength, path=path, reverse=reverse, operation="paraxial ray tracing"
        )
        R = sequence.radii
        n = sequence.refractive_indices
        pos = sequence.positions
        surfs = sequence.surfaces
        f_signs = sequence.focal_signs

        power = be.diff(n, prepend=be.array([n[0]])) / R

        heights = []
        slopes = []

        for k in range(skip, len(R)):
            if isinstance(surfs[k], ObjectSurface):
                heights.append(be.copy(y_))
                slopes.append(be.copy(u_))
                continue

            # propagate to surface through the medium before it
            t = pos[k] - z_
            z_ = pos[k]
            medium = surfs[k].material_post if reverse else surfs[k].material_pre
            y_, u_ = medium.propagation_model.paraxial_transfer(y_, u_, t)

            # The only change from Optiland's: a surface with a matrix of its own uses it
            if has_own_matrix(surfs[k]):
                y_, u_ = own_matrix_step(surfs[k], y_, u_, wavelength, reverse)
            # reflect or refract
            elif surfs[k].interaction_model.is_reflective:
                if surfs[k].surface_type == "paraxial":
                    f = f_signs[k] * surfs[k].interaction_model.f
                    f = -f if reverse else f
                    u_ = -u_ - y_ / f
                else:
                    u_ = -u_ - 2 * y_ / R[k]
            else:
                if surfs[k].surface_type == "paraxial":
                    f = f_signs[k] * surfs[k].interaction_model.f
                    u_ = (n[k - 1] * u_ - y_ / f) / n[k]
                else:
                    u_ = (n[k - 1] * u_ - y_ * power[k]) / n[k]

            heights.append(be.copy(y_))
            slopes.append(be.copy(u_))

        heights = be.array(heights).reshape(-1, 1)
        slopes = be.array(slopes).reshape(-1, 1)

        return heights, slopes


class InteractionParaxial(Paraxial):
    """Optiland's ``Paraxial``, using surfaces' own matrices (see the module's docstring)."""

    def __init__(self, optic: Optic) -> None:
        super().__init__(optic)
        self._ray_tracer = InteractionParaxialRayTracer(optic)
        self._matrix_wavelength_um: float | None = None

    def ray_transfer_matrix(
        self, start: int, end: int, wavelength: float | None = None, path: Any = None
    ) -> Any:
        """Optiland's, noting the wavelength for the surfaces' own matrices."""
        self._matrix_wavelength_um = (
            self.optic.primary_wavelength if wavelength is None else wavelength
        )
        return super().ray_transfer_matrix(start, end, wavelength=wavelength, path=path)

    def _interaction_matrix(
        self, k: int, R: Any, n: Any, surface: Any, focal_sign: float = 1.0
    ) -> Any:
        """Optiland's, but the surface's own matrix where it has one."""
        if has_own_matrix(surface):
            wavelength_um = self._matrix_wavelength_um or self.optic.primary_wavelength
            matrix = surface.interaction_model.paraxial_matrix(float(wavelength_um))
            return be.array(np.asarray(matrix, dtype=float))
        return super()._interaction_matrix(k, R, n, surface, focal_sign)

    def magnification(self) -> Any:
        """Optiland's transverse magnification, corrected for the surfaces' own matrices.

        Optiland finds it from the marginal ray's slopes by the Lagrange invariant, which holds
        where every surface's matrix has the determinant n / n' (the indices either side). One
        with another determinant (an objective in a medium that is not quite its datasheet's)
        scales the invariant by determinant * n' / n.
        """
        magnification = super().magnification()
        wavelength_um = float(self.optic.primary_wavelength)
        for surface in self.optic.surfaces.surfaces:
            if has_own_matrix(surface):
                matrix = surface.interaction_model.paraxial_matrix(wavelength_um)
                index_before = surface.material_pre.n(wavelength_um)
                index_after = surface.material_post.n(wavelength_um)
                scale = np.linalg.det(matrix) * index_after / index_before
                magnification = magnification * float(np.ravel(be.to_numpy(scale))[0])
        return magnification


def use_interaction_paraxial(optic: Optic) -> None:
    """Give ``optic`` the paraxial calculations that use surfaces' own matrices, if any has
    one."""
    if any(has_own_matrix(surface) for surface in optic.surfaces.surfaces):
        optic.paraxial = InteractionParaxial(optic)
