"""A curved mirror traced unfolded, as an Optiland interaction model (#373).

RayCrafter keeps one straight path (``fold_path``): z is the distance along the light. A curved
mirror (``PlacedMirror`` with a radius) is therefore an ordinary conic surface **in air** whose
interaction model does what the mirror does, unfolded:

1. Optiland moves each ray to the real face (the conic of radius ``-radius_mm`` as the incoming
   light sees it: a concave mirror curves back towards the light) and adds the optical path of
   the way there, as for any surface; the face's outline clips it there.
2. The model reflects the ray at that point, about the face's normal (exact, not paraxial).
3. It then mirrors the ray, point and direction, through the vertex plane (local z -> -z,
   N -> -N): the plane a flat fold mirror at normal incidence would be.

Mirroring is an isometry, so every ray position and optical path after the mirror equals that
of the real folded system, mirrored; the light goes on along +z. Stage 0 of #373 checked this
against Optiland's own (folded) mirror: ray points, direction cosines and optical paths equal to
the last bit. A flat mirror would be the case of infinite radius, where the two steps undo each
other. Optiland records each ray after the model, so the recorded points lie on the mirror image
of the face (``fold_mirrors.face_sag_mm``), which is where the side view draws it.

Paraxially the mirror is a thin element of focal length ``radius_mm / 2`` (u' = u - y / f).
Optiland's first-order tools (focal lengths, pupils, ray aiming) read that from the surface type
"paraxial" and the model's ``f``, as for the datasheet objective (``objective_optiland``); they
never call ``interact_paraxial_rays``. The conic geometry still decides where real rays meet the
face. That is right for a mirror in air on both sides; in a medium the paraxial ``f`` would need
dividing by its index (not done: a curved mirror in a medium is a known problem of #373).

It has no Qt code.
"""

from __future__ import annotations

from typing import Any

import optiland.backend as be
from optiland.interactions.base import BaseInteractionModel


class UnfoldedMirrorModel(BaseInteractionModel):
    """Reflect at the real face, then mirror through the vertex plane (module docstring).

    Parameters
    ----------
    parent_surface
        The Optiland surface: a sphere or conic of radius ``-radius_mm`` in air.
    focal_length_mm : float
        The mirror's focal length, ``radius_mm / 2`` (+ concave), for the paraxial trace.
    """

    interaction_type = "raycrafter_unfolded_mirror"

    def __init__(
        self,
        parent_surface: Any,
        focal_length_mm: float,
        is_reflective: bool = False,
        coating: Any = None,
        bsdf: Any = None,
    ) -> None:
        # Not "reflective" to Optiland: unfolded, the light goes on along +z.
        super().__init__(
            parent_surface=parent_surface, is_reflective=False, coating=coating, bsdf=bsdf
        )
        self.focal_length_mm = float(focal_length_mm)
        # Optiland's paraxial tracer reads the focal length of a "paraxial" surface from here.
        self.f = be.array(self.focal_length_mm)

    def to_dict(self) -> dict:
        """Dictionary form (with the focal length)."""
        data = super().to_dict()
        data["focal_length_mm"] = self.focal_length_mm
        return data

    def flip(self) -> None:
        """Not supported: the mirror faces the light that comes along +z."""
        raise NotImplementedError("An unfolded mirror cannot be turned round")

    def interact_real_rays(self, rays: Any) -> Any:
        """Reflect each ray at the face (local frame, vertex at the origin), then mirror it
        through the vertex plane."""
        normal_x, normal_y, normal_z = self.geometry.surface_normal(rays)
        rays.reflect(normal_x, normal_y, normal_z)
        rays.z = -rays.z
        rays.N = -rays.N
        return rays

    def interact_paraxial_rays(self, rays: Any) -> Any:
        """A thin element of focal length f: u' = u - y / f (not called by Optiland's own
        first-order tools, which read ``f``; here for completeness)."""
        rays.u = rays.u - rays.y / self.focal_length_mm
        return rays

    @classmethod
    def _deserialize_init_data(cls, data: dict) -> dict:
        init_data = super()._deserialize_init_data(data)
        init_data["focal_length_mm"] = data["focal_length_mm"]
        return init_data


def give_curved_mirror(surface: Any, focal_length_mm: float) -> None:
    """Make an Optiland surface a curved mirror traced unfolded: ``surface`` must be a conic of
    radius ``-radius_mm`` (as the incoming light sees the face) in air on both sides."""
    surface.interaction_model = UnfoldedMirrorModel(surface, focal_length_mm)
    # Optiland's first-order tools treat only surfaces of this type as ideal thin elements;
    # the conic geometry still decides where real rays meet the face.
    surface.surface_type = "paraxial"
