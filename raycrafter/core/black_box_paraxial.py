"""Optiland workaround: its paraxial trace ignores a black box (#266, evaluation#119).

Optiland's paraxial trace (``ParaxialRayTracer.trace_generic``) and its ray-transfer matrices
(``Paraxial._interaction_matrix``) treat a surface as plain refraction by its radius and indices,
unless it is an Optiland "paraxial" surface: they never ask a surface's interaction model. A
black box (``black_box.BlackBoxInteraction``) is a flat surface in air, so without this its
focal length, focal points, pupils, f-number and Seidel sums are those of no lens at all, and
the wavefront's reference sphere (centred on the paraxial exit pupil) is in the wrong place.

``use_black_box_paraxial`` gives a system that holds a black box its own ``Paraxial``, which
does what Optiland does everywhere but at a black box, where it uses the box's 2x2 matrix
(``BlackBoxInteraction.paraxial_matrix``). Systems without a black box keep Optiland's own.
``trace_generic`` here is a copy of Optiland 0.7.0's with one branch added; keep it in step
with the pinned version. See ``optiland_fix.md``.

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

from raycrafter.core.black_box import BlackBoxInteraction


def is_black_box(surface: Any) -> bool:
    """Whether an Optiland surface is a black box."""
    return isinstance(getattr(surface, "interaction_model", None), BlackBoxInteraction)


def black_box_step(
    surface: Any, height: Any, slope: Any, wavelength_um: float, reverse: bool
) -> tuple[Any, Any]:
    """A paraxial ray (``height``, ``slope``) through a black box's surface.

    Forwards: the box's matrix ``[[a, b], [c, d]]``. Backwards, Optiland's slopes are those of a
    ray travelling the other way (their sign flipped), and the box's inverse matrix, which in
    those slopes is ``[[d, b], [c, a]]`` (the matrix has determinant 1, in air on both sides).
    """
    (a, b), (c, d) = surface.interaction_model.paraxial_matrix(wavelength_um)
    if reverse:
        a, d = d, a
    return a * height + b * slope, c * height + d * slope


class BlackBoxParaxialRayTracer(ParaxialRayTracer):
    """Optiland's paraxial ray tracer, with black boxes (see the module's docstring)."""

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
        """Optiland 0.7.0's ``ParaxialRayTracer.trace_generic``, with a branch for black boxes."""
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

            # The only change from Optiland's: a black box bends rays by its own matrix
            if is_black_box(surfs[k]):
                y_, u_ = black_box_step(surfs[k], y_, u_, wavelength, reverse)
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


class BlackBoxParaxial(Paraxial):
    """Optiland's ``Paraxial``, with black boxes (see the module's docstring)."""

    def __init__(self, optic: Optic) -> None:
        super().__init__(optic)
        self._ray_tracer = BlackBoxParaxialRayTracer(optic)
        self._matrix_wavelength_um: float | None = None

    def ray_transfer_matrix(
        self, start: int, end: int, wavelength: float | None = None, path: Any = None
    ) -> Any:
        """Optiland's, noting the wavelength for the black boxes' matrices."""
        self._matrix_wavelength_um = (
            self.optic.primary_wavelength if wavelength is None else wavelength
        )
        return super().ray_transfer_matrix(start, end, wavelength=wavelength, path=path)

    def _interaction_matrix(
        self, k: int, R: Any, n: Any, surface: Any, focal_sign: float = 1.0
    ) -> Any:
        """Optiland's, but a black box's own matrix at a black box."""
        if is_black_box(surface):
            wavelength_um = self._matrix_wavelength_um or self.optic.primary_wavelength
            matrix = surface.interaction_model.paraxial_matrix(float(wavelength_um))
            return be.array(np.asarray(matrix, dtype=float))
        return super()._interaction_matrix(k, R, n, surface, focal_sign)


def use_black_box_paraxial(optic: Optic) -> None:
    """Give ``optic`` the paraxial calculations that see black boxes, if it holds one."""
    if any(is_black_box(surface) for surface in optic.surfaces.surfaces):
        optic.paraxial = BlackBoxParaxial(optic)
