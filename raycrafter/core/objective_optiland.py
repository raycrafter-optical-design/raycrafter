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
would use the medium's index; ``interaction_paraxial`` makes it use the matrix.

**Turned round** (``ObjectiveToSample``, #648), for light on its way to the sample, the objective is the
ideal lens that obeys the sine condition (``sine_lens.SineThinLens``, on a flat surface at the principal
plane), which adds no wavefront error of its own, with the objective's limits
(``AplanaticObjective.accepts_to_sample``). Its focus is n f behind the principal plane, with the
gap's own n where that is the medium the objective is made for.

**In another medium** (a water objective in air) the focus moves, but stays outside the objective: what is
inside the housing does not change. The light goes as it is meant to up to the flat front face, the working
distance from the focus, and is bent there into the medium of the gap. Near the axis the focus is then
WD n' / n from the front, for the steeper rays less in air: the spherical aberration of a wrong immersion.

It has no Qt code.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import optiland.backend as be
from optiland.interactions.base import BaseInteractionModel

from raycrafter.core.objective import AplanaticObjective
from raycrafter.core.sine_lens import SineThinLens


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
        """Not supported: a turned objective has a model of its own (``ObjectiveToSample``)."""
        raise NotImplementedError("Turn the objective round on the bench (PlacedLens.flipped)")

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


class ObjectiveToSample(SineThinLens):
    """The objective turned round: light goes to the sample (see the module docstring)."""

    def __init__(
        self, parent_surface: Any, objective: AplanaticObjective, wrong_medium: bool = False
    ) -> None:
        super().__init__(parent_surface, objective.focal_length_mm, is_reflective=False)
        self.objective = objective
        self.wrong_medium = wrong_medium
        self.turned_at: np.ndarray | None = None  # (3, rays) of the last trace, in a wrong medium

    def interact_real_rays(self, rays: Any) -> Any:
        """Send each ray to its point in the sample; stop those the objective's limits stop. With
        another medium at the front than the objective is made for, each is bent there again, and
        goes on from the front face (``turned_at`` keeps where the objective turned it)."""
        index_before = np.asarray(self.material_pre.n(rays.w), dtype=float)
        index_outside = np.asarray(self.material_post.n(rays.w), dtype=float)
        index_behind = np.asarray(self.index_inside(index_outside), dtype=float)
        positions = np.column_stack([np.array(rays.x, dtype=float), np.array(rays.y, dtype=float)])
        arriving = np.column_stack([np.array(getattr(rays, name), dtype=float) for name in "LMN"])
        rays = self.send_to_focus(rays, index_behind)
        self.turned_at = None
        leaving = np.column_stack([np.asarray(getattr(rays, name), dtype=float) for name in "LM"])
        count = len(positions)
        accepted = self.objective.accepts_to_sample(
            positions,
            arriving,
            self.objective.focal_length_mm
            * np.broadcast_to(index_before, count)[:, None]
            * arriving[:, :2],
            np.broadcast_to(index_behind, count)[:, None] * leaving,
            np.broadcast_to(index_behind, count),
        )
        rays.i = np.where(accepted, rays.i, 0.0)
        if self.wrong_medium:
            self._leave_by_the_front(rays, index_behind, index_outside)
        return rays

    def index_inside(self, index_outside: Any) -> Any:
        """The index the light is in up to the front face: the datasheet's, or that of the medium
        in the gap where it is the one the datasheet means."""
        return self.objective.object_index if self.wrong_medium else index_outside

    def _leave_by_the_front(self, rays: Any, inside: np.ndarray, outside: np.ndarray) -> None:
        """Take the rays on to the flat front face, and bend them there into the medium outside."""
        self.turned_at = np.array([rays.x, rays.y, rays.z], dtype=float)
        path_mm = (self.objective.front_behind_plane_mm - rays.z) / rays.N
        rays.x, rays.y = rays.x + path_mm * rays.L, rays.y + path_mm * rays.M
        rays.z = np.full_like(rays.z, self.objective.front_behind_plane_mm)
        rays.opd = rays.opd + inside * path_mm
        ratio = inside / outside
        cos_x, cos_y = ratio * rays.L, ratio * rays.M
        cos_z_squared = 1.0 - cos_x**2 - cos_y**2
        reflected = ~(cos_z_squared > 0.0)  # all of it, back into the objective
        rays.L, rays.M = np.where(reflected, 0.0, cos_x), np.where(reflected, 0.0, cos_y)
        rays.N = np.sqrt(np.where(reflected, 1.0, cos_z_squared))
        rays.i = np.where(reflected, 0.0, rays.i)

    def paraxial_matrix(self, wavelength_um: float) -> np.ndarray:
        """The 2x2 matrix ``(y, u)`` -> ``(y, u)`` at the principal plane. With another medium at the
        front the rays are those outside, carried back to this plane: the focus is then
        ``AplanaticObjective.focus_behind_plane_mm`` behind it."""
        before, outside = (
            float(np.ravel(np.asarray(material.n(wavelength_um), dtype=float))[0])
            for material in (self.material_pre, self.material_post)
        )
        power = 1.0 / self.objective.focal_length_mm
        shift_mm = 0.0  # of the height, for each unit of n u behind the lens
        if self.wrong_medium:
            inside = float(self.index_inside(outside))
            shift_mm = self.objective.front_behind_plane_mm * (1.0 / inside - 1.0 / outside)
        return np.array(
            [
                [1.0 - shift_mm * power, shift_mm * before],
                [-power / outside, before / outside],
            ]
        )

    def interact_paraxial_rays(self, rays: Any) -> Any:
        """Paraxial rays by ``paraxial_matrix``."""
        (a, b), (c, d) = self.paraxial_matrix(float(np.ravel(np.asarray(rays.w, dtype=float))[0]))
        rays.y, rays.u = a * rays.y + b * rays.u, c * rays.y + d * rays.u
        return rays


def give_objective_to_sample(
    surface: Any, objective: AplanaticObjective, wrong_medium: bool = False
) -> None:
    """Make an Optiland paraxial surface of the objective's focal length, at its principal plane, the
    objective turned round, for light that goes to the sample. ``wrong_medium``: the gap behind it
    does not hold the medium it is made for (``immersion.objective_medium_is_wrong``)."""
    surface.interaction_model = ObjectiveToSample(surface, objective, wrong_medium)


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
