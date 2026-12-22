"""The aplanatic objective as an Optiland interaction model (#355).

Optiland lets a surface carry its own ``BaseInteractionModel``: after the surface has moved a
ray to its own geometry (and added the optical path of the way there, ``n * distance``) the
model changes the ray's direction, and may change its position and intensity. This model sits
on a **sphere of radius -n f about the object focus** (``give_objective`` makes the surface):
the object-side reference sphere of ``raycrafter.core.objective``. Optiland finds where each ray
meets it, and so adds the optical path to it; the model adds what the Debye path needs on top
(``AplanaticObjective.plane_path_correction_mm``), then re-launches the ray from the principal
plane in the direction of the collimated beam of its field point, by the same function that
``AplanaticObjective.trace`` uses (``AplanaticObjective.limits``): there is one implementation
of the physics. Re-launching adds no path. Rays that fail the NA, the back aperture or the
field limit get intensity 0, as Optiland's own aperture clipping does.

The surface has no clear aperture of its own (a ray meets the sphere up to its field point's
height beyond the aperture's rim); the back aperture and the field limit do the clipping.

Optiland's own thin-lens path (its ideal lens) is not used: that one depends only on where a ray
crosses the lens, which is right only for rays from the point one focal length away, and gives
the near-linear growth of wavefront error with field that the sine condition does not (the
coma of ``test_objective``'s control).

Paraxially the surface is an ideal lens of focal length f: n' u' = n u - y / f, with the object
focus at the front focal point and n the datasheet's object index, as for the real rays, whatever
the index of the medium in front is (``paraxial_matrix``, #363). Optiland's own paraxial trace
would use the medium's index; ``interaction_paraxial`` makes it use the matrix. The model cannot be
turned round.

It has no Qt code.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import optiland.backend as be
from optiland.interactions.base import BaseInteractionModel

from raycrafter.core.objective import AplanaticObjective


class AplanaticInteractionModel(BaseInteractionModel):
    """Interaction model of the aplanatic objective (see the module docstring)."""

    interaction_type = "aplanatic"

    def __init__(
        self,
        parent_surface: Any,
        objective: AplanaticObjective | dict,
        is_reflective: bool = False,
        coating: Any = None,
        bsdf: Any = None,
    ) -> None:
        super().__init__(
            parent_surface=parent_surface, is_reflective=is_reflective, coating=coating, bsdf=bsdf
        )
        if is_reflective:
            raise ValueError("The aplanatic interaction model is refractive only")
        self.objective = (
            objective
            if isinstance(objective, AplanaticObjective)
            else AplanaticObjective.from_dict(objective)
        )
        # Optiland's paraxial tracer (EFL, ray aiming) reads the focal length of a surface of
        # type "paraxial" from its interaction model's ``f``.
        self.f = be.array(self.objective.focal_length_mm)

    def to_dict(self) -> dict:
        """Dictionary form (the objective's parameters included)."""
        data = super().to_dict()
        data["objective"] = self.objective.to_dict()
        return data

    def flip(self) -> None:
        """Not supported: the model has a direction (object side to image side)."""
        raise NotImplementedError("An objective cannot be turned round")

    def interact_real_rays(self, rays: Any) -> Any:
        """Re-launch each ray from the principal plane, as the collimated beam of its field
        point and at the sine-condition height; stop the rays the limits stop.

        The rays arrive on the object sphere (the surface geometry); this surface's local frame
        has its origin at the sphere's vertex, the object focus ``radius`` behind it.
        """
        radius = self.objective.object_sphere_radius_mm
        hit = np.stack(
            [be.to_numpy(rays.x), be.to_numpy(rays.y), be.to_numpy(rays.z) + radius], axis=1
        )
        incoming = np.stack([be.to_numpy(c) for c in (rays.L, rays.M, rays.N)], axis=1)
        reached = np.all(np.isfinite(hit), axis=1) & (incoming[:, 2] > 0)
        # What the path to the sphere lacks for the Debye path.
        rays.opd = rays.opd + be.array(
            np.where(
                reached,
                self.objective.plane_path_correction_mm(
                    np.where(reached[:, None], hit, 0.0), incoming
                ),
                0.0,
            )
        )
        image_index = np.asarray(be.to_numpy(self.material_post.n(rays.w)), dtype=float)
        exit_positions, exit_directions, _, inside_na, inside_pupil, inside_field = (
            self.objective.limits(hit, incoming, reached, image_index)
        )
        accepted = inside_na & inside_pupil & inside_field
        rays.x = be.array(exit_positions[:, 0])
        rays.y = be.array(exit_positions[:, 1])
        rays.z = be.array(exit_positions[:, 2] - radius)
        rays.L = be.array(exit_directions[:, 0])
        rays.M = be.array(exit_directions[:, 1])
        rays.N = be.array(exit_directions[:, 2])
        rays.i = rays.i * be.array(accepted.astype(float))
        rays.update()
        return rays

    def interact_paraxial_rays(self, rays: Any) -> Any:
        """The paraxial rays see an ideal lens of focal length f: n' u' = n u - y / f, with n
        the datasheet's object index (``paraxial_matrix``)."""
        image_index = self.material_post.n(rays.w)
        rays.u = (
            self.objective.object_index * rays.u - rays.y / self.objective.focal_length_mm
        ) / image_index
        return rays

    def paraxial_matrix(self, wavelength_um: float) -> np.ndarray:
        """The 2x2 matrix ``(y, u)`` -> ``(y, u)`` of the objective at its principal plane: the
        real mapping (``AplanaticObjective.leave``) near the axis, ``n' u' = n u - y / f`` with n
        the datasheet's object index and n' that of the medium behind."""
        image_index = float(np.ravel(be.to_numpy(self.material_post.n(wavelength_um)))[0])
        focal_length_mm = self.objective.focal_length_mm
        return np.array(
            [
                [1.0, 0.0],
                [
                    -1.0 / (image_index * focal_length_mm),
                    self.objective.object_index / image_index,
                ],
            ]
        )

    @classmethod
    def _deserialize_init_data(cls, data: dict) -> dict:
        init_data = super()._deserialize_init_data(data)
        init_data["objective"] = AplanaticObjective.from_dict(data["objective"])
        return init_data


def give_objective(surface: Any, objective: AplanaticObjective) -> None:
    """Make an Optiland surface the objective's: ``surface`` must be a sphere of radius
    ``-objective.object_sphere_radius_mm`` (its centre, the focus, in front of it), with the
    object medium in front and the medium behind the objective behind it. It gets the
    aplanatic interaction model, and is an ideal lens to Optiland's first-order tools (which
    ``interaction_paraxial`` gives the objective's own matrix)."""
    surface.interaction_model = AplanaticInteractionModel(surface, objective)
    # Optiland's first-order tools (focal lengths, ray aiming) treat only surfaces of this type
    # as ideal lenses; the sphere geometry still decides where real rays meet the surface.
    surface.surface_type = "paraxial"
