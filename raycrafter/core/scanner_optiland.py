"""A scanning mirror part way along the path, traced unfolded, as an Optiland interaction model
(#375).

RayCrafter keeps one straight path (``fold_path``). A flat fold mirror at rest is a tilted
plane in air that the light goes straight through (``optic_builder``): unfolded, it changes
nothing but the light its outline blocks. A scanning mirror (``PlacedMirror.scan``) is that
plane turned, for each ray, by the angle its field gives the mirror
(``BeamField.scan_angles_deg``). The model does what the turned mirror does, literally:

1. Optiland moves each ray to the face at rest (the plane z = 0 in the face's own axes: x
   across the tilt, y along it, z the normal on the side the unfolded light goes on to) and
   adds the optical path of the way there.
2. The model moves it on along its direction, by s, to the turned face, and adds n s to its
   optical path. The turned face is the face at rest turned by phi (half the optical angle)
   about the line along x through the pivot, ``pivot_depth_mm`` behind the face (+z). Its
   outline blocks the ray there.
3. It reflects the ray at the turned face, then mirrors it, point and direction, through the
   face at rest (z -> -z): the unfolding a fold mirror at rest makes.

The two reflections together are a rigid motion (a rotation by 2 phi about the line where the
two planes meet), so every point and optical path of a ray after the mirror is that of the real
folded system, mirrored back onto the straight path: no correction of the optical path is
needed. The shift of the light that a pivot behind the face gives (the face moves as it turns)
comes out by itself. At rest (phi = 0) the two steps undo each other and the ray is as a fold
mirror leaves it. Optiland records each ray after the model, so the recorded points lie on the
mirror image of the turned face; for drawing, that is the face at rest, a scan angle away.

Each ray's angle comes from its launch: ``ray_launch`` gives the launched rays a
``scan_angles_deg`` attribute (``SCAN_ANGLES_ATTRIBUTE``: the mirror's ``element_id`` -> one
optical angle per ray, ``scanners.ray_angles_by_mirror``), which ``ray_launch.join_rays``
keeps, so fields at different angles are still traced together. Rays without it (probes of
the system) see the mirror at rest, as the paraxial trace does: pupils, focal lengths and
f-numbers are those of the scanners at rest.

In a build whose scanner is off its place (``mirror_optiland.displace_mirror``, #613) the face at
rest, its pivot and its scan are all moved with it, and step 3 mirrors the rays through the plane
where the design has the face at rest (``plane_normal``, ``plane_point``).

It has no Qt code.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from optiland.interactions.base import BaseInteractionModel

# The attribute of Optiland's rays that carries each ray's scan angles (see the docstring).
SCAN_ANGLES_ATTRIBUTE = "scan_angles_deg"


def ray_scan_angles_deg(rays: Any, element_id: str) -> np.ndarray | None:
    """The optical angle (degrees) of one scanning mirror for each ray, or None if the rays
    carry none for it (the mirror is then at rest for them)."""
    angles = getattr(rays, SCAN_ANGLES_ATTRIBUTE, None)
    if not angles:
        return None
    return angles.get(element_id)


def unfold_through_plane(rays: Any, normal: np.ndarray, point: np.ndarray) -> None:
    """Mirror each ray, point and direction, through the plane with this unit ``normal`` through
    ``point`` (mm; both in the surface's own axes, as the rays are)."""
    a, b, c = normal
    across = (rays.x - point[0]) * a + (rays.y - point[1]) * b + (rays.z - point[2]) * c
    rays.x, rays.y, rays.z = (
        rays.x - 2 * across * a,
        rays.y - 2 * across * b,
        rays.z - 2 * across * c,
    )
    turning = rays.L * a + rays.M * b + rays.N * c
    rays.L, rays.M, rays.N = (
        rays.L - 2 * turning * a,
        rays.M - 2 * turning * b,
        rays.N - 2 * turning * c,
    )


class ScanningMirrorModel(BaseInteractionModel):
    """The turned face of a scanning mirror, reflected and then unfolded (module docstring).

    Parameters
    ----------
    parent_surface
        The Optiland surface: the fold mirror's tilted flat face in air, as ``optic_builder``
        makes it, with no aperture of its own (the model clips at the turned face).
    element_id : str
        The mirror's ``element_id``, which the rays' angles are keyed by.
    pivot_depth_mm : float
        How far behind the face the mirror turns.
    outline
        Optiland's aperture of the face, in its own axes (``optic_apertures.face_outline``).
    """

    interaction_type = "raycrafter_scanning_mirror"

    def __init__(
        self,
        parent_surface: Any,
        element_id: str = "",
        pivot_depth_mm: float = 0.0,
        outline: Any = None,
        is_reflective: bool = False,
        coating: Any = None,
        bsdf: Any = None,
    ) -> None:
        # Not "reflective" to Optiland: unfolded, the light goes on along +z.
        super().__init__(
            parent_surface=parent_surface, is_reflective=False, coating=coating, bsdf=bsdf
        )
        self.element_id = element_id
        self.pivot_depth_mm = float(pivot_depth_mm)
        self.outline = outline
        # The plane the rays are mirrored through: the face at rest, unless the mirror is off its
        # place (``mirror_optiland.displace_mirror``); None for the face at rest.
        self.plane_normal: np.ndarray | None = None
        self.plane_point = np.zeros(3)

    def flip(self) -> None:
        """Not supported: the mirror faces the light that comes along +z."""
        raise NotImplementedError("An unfolded scanning mirror cannot be turned round")

    def interact_real_rays(self, rays: Any) -> Any:
        """Reflect each ray at the face turned by its own angle, then unfold it (local frame)."""
        angles_deg = ray_scan_angles_deg(rays, self.element_id)
        if angles_deg is None or not np.any(angles_deg):
            # At rest the mirror is a fold mirror: only its outline acts, unless it is off its
            # place, when it turns the light as any mirror does.
            self._clip(rays, rays.x, rays.y)
            if self.plane_normal is not None:
                rays.N = -rays.N  # reflected at the face, z = 0
                unfold_through_plane(rays, self.plane_normal, self.plane_point)
            return rays
        # The face turns by half the optical angle, about its own +x (across the tilt). With
        # this sign a positive angle turns the light towards the mirror's turn direction
        # (checked against a vector reflection, ``test_scanning_mirror``).
        phi = np.radians(np.asarray(angles_deg, dtype=float)) * 0.5
        sin_phi, cos_phi = np.sin(phi), np.cos(phi)
        depth = self.pivot_depth_mm
        x, y, z = (np.asarray(getattr(rays, name), dtype=float) for name in "xyz")
        L, M, N = (np.asarray(getattr(rays, name), dtype=float) for name in "LMN")
        # The turned face: normal R_x(phi) e_z, through the pivot (0, 0, depth) turned.
        normal_y, normal_z = -sin_phi, cos_phi
        on_face_y, on_face_z = depth * sin_phi, depth - depth * cos_phi
        towards_face = M * normal_y + N * normal_z
        with np.errstate(divide="ignore", invalid="ignore"):
            step = ((on_face_y - y) * normal_y + (on_face_z - z) * normal_z) / towards_face
        meets_front = towards_face > 0.0
        step = np.where(meets_front, step, 0.0)
        hit_x, hit_y, hit_z = x + step * L, y + step * M, z + step * N
        rays.opd = rays.opd + step * self.parent_surface.material_pre.n(rays.w)
        # Reflect at the turned face, then mirror through the face at rest (z -> -z).
        twice_along_normal = 2.0 * towards_face
        rays.L = L
        rays.M = M - twice_along_normal * normal_y
        if self.plane_normal is None:
            rays.x, rays.y, rays.z = hit_x, hit_y, -hit_z
            rays.N = -(N - twice_along_normal * normal_z)
        else:
            rays.x, rays.y, rays.z = hit_x, hit_y, hit_z
            rays.N = N - twice_along_normal * normal_z
            unfold_through_plane(rays, self.plane_normal, self.plane_point)
        # Where the ray met the turned face, in that face's own axes (its outline's).
        across_face = hit_x
        along_face = hit_y * cos_phi + (hit_z - depth) * sin_phi
        self._clip(rays, across_face, along_face)
        rays.i = np.where(meets_front, rays.i, 0.0)  # it would meet the back of the face
        return rays

    def _clip(self, rays: Any, across_face: Any, along_face: Any) -> None:
        """Block the rays that meet the face outside its outline."""
        if self.outline is None:
            return
        inside = np.asarray(self.outline.contains(across_face, along_face), dtype=bool)
        rays.i = np.where(inside, rays.i, 0.0)

    def interact_paraxial_rays(self, rays: Any) -> Any:
        """The scanner at rest: a fold mirror, unfolded, changes no paraxial ray."""
        return rays

    def to_dict(self) -> dict:
        """Dictionary form (with the mirror's id and pivot depth)."""
        data = super().to_dict()
        data["element_id"] = self.element_id
        data["pivot_depth_mm"] = self.pivot_depth_mm
        return data

    @classmethod
    def _deserialize_init_data(cls, data: dict) -> dict:
        init_data = super()._deserialize_init_data(data)
        init_data["element_id"] = data.get("element_id", "")
        init_data["pivot_depth_mm"] = data.get("pivot_depth_mm", 0.0)
        return init_data


def give_scanning_mirror(surface: Any, element_id: str, pivot_depth_mm: float) -> None:
    """Make an Optiland fold-mirror face a scanning mirror: the model takes over its outline,
    so that it clips at the turned face."""
    outline = surface.aperture
    surface.aperture = None
    surface.interaction_model = ScanningMirrorModel(surface, element_id, pivot_depth_mm, outline)
