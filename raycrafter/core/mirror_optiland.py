"""A curved mirror traced unfolded, as an Optiland interaction model (#373).

RayCrafter keeps one straight path (``fold_path``): z is the distance along the light. A curved
mirror (``PlacedMirror`` with a radius) is therefore an ordinary conic surface, with the same
medium on both sides, whose interaction model does what the mirror does, unfolded:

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

Paraxially the mirror is a thin element of focal length ``radius_mm / 2`` (u' = u - y / f, in
any medium: reflection does not depend on the index). Optiland's first-order tools (focal
lengths, pupils, ray aiming) read that from the surface type "paraxial" and the model's ``f``,
as for the datasheet objective (``objective_optiland``); they never call
``interact_paraxial_rays``. The conic geometry still decides where real rays meet the face.
Optiland's paraxial surface bends a ray by u' = (n u - y / f) / n', its ``f`` being a power in
air, so in a medium of index n on both sides (a mirror sends the light back into the medium in
front of it, ``media``) the model's ``f`` is the focal length divided by n (#382). The index is
taken at one wavelength, the build's (the selected field's): at the design's other wavelengths
Optiland's paraxial focus of a mirror in a dispersing medium is off by the ratio of the
indices (0.4 % across the visible in water); real rays do not depend on it.

An off-axis parabola (#376, ``off_axis_parabola``) is traced the same way, with two changes:
its parent paraboloid is decentred (and, used the other way round, tilted) from the path's
axis (``OffAxisParabolaGeometry``), and the rays are mirrored through the face's tangent plane
where the path's axis meets it (``UnfoldedOffAxisModel``), so the path's axis carries straight
on, as at a fold mirror. Paraxially it is a thin element of its reflected focal length: about
the path's axis an OAP focuses at that distance in both sections, for any conjugates (stage 0
of #376 checked that, the chief ray heights, and the trace against Optiland's own folded trace
of Thorlabs' Zemax files to 1e-13 mm).

It has no Qt code.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import optiland.backend as be
from optiland.geometries import StandardGeometry
from optiland.interactions.base import BaseInteractionModel
from optiland.physical_apertures.base import BaseAperture

from raycrafter.core import off_axis_parabola
from raycrafter.core.off_axis_parabola import ParentFrame


class UnfoldedMirrorModel(BaseInteractionModel):
    """Reflect at the real face, then mirror through the vertex plane (module docstring).

    Parameters
    ----------
    parent_surface
        The Optiland surface: a sphere or conic of radius ``-radius_mm`` in air.
    focal_length_mm : float
        The mirror's focal length, ``radius_mm / 2`` (+ concave), for the paraxial trace.
    medium_index : float
        The index of the medium the mirror is in (on both sides), 1 in air.
    """

    interaction_type = "raycrafter_unfolded_mirror"

    def __init__(
        self,
        parent_surface: Any,
        focal_length_mm: float,
        medium_index: float = 1.0,
        is_reflective: bool = False,
        coating: Any = None,
        bsdf: Any = None,
    ) -> None:
        # Not "reflective" to Optiland: unfolded, the light goes on along +z.
        super().__init__(
            parent_surface=parent_surface, is_reflective=False, coating=coating, bsdf=bsdf
        )
        self.focal_length_mm = float(focal_length_mm)
        self.medium_index = float(medium_index)
        # Optiland's paraxial tracer reads the focal length of a "paraxial" surface from here,
        # as a power in air: in a medium of index n it bends rays by y / (f n) (module docstring).
        self.f = be.array(self.focal_length_mm / self.medium_index)

    def to_dict(self) -> dict:
        """Dictionary form (with the focal length and the medium's index)."""
        data = super().to_dict()
        data["focal_length_mm"] = self.focal_length_mm
        data["medium_index"] = self.medium_index
        return data

    def flip(self) -> None:
        """Not supported: the mirror faces the light that comes along +z (an assembly holding
        a curved mirror is never turned round, ``assemblies``)."""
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
        init_data["medium_index"] = data.get("medium_index", 1.0)
        return init_data


def give_curved_mirror(surface: Any, focal_length_mm: float, medium_index: float = 1.0) -> None:
    """Make an Optiland surface a curved mirror traced unfolded: ``surface`` must be a conic of
    radius ``-radius_mm`` (as the incoming light sees the face) with the same medium, of index
    ``medium_index``, on both sides."""
    surface.interaction_model = UnfoldedMirrorModel(surface, focal_length_mm, medium_index)
    # Optiland's first-order tools treat only surfaces of this type as ideal thin elements;
    # the conic geometry still decides where real rays meet the face.
    surface.surface_type = "paraxial"


class OffAxisParabolaGeometry(StandardGeometry):
    """The face of an off-axis parabola (``off_axis_parabola``): the parent paraboloid placed
    by a ``ParentFrame`` in the surface's own axes, whose origin is where the path's axis meets
    the face.

    Optiland's own conic is centred on the surface's axes; this one works in the parent's
    axes and chooses, of a ray's two crossings, the first ahead of it inside the rim
    (``off_axis_parabola.line_crossing``; ``rim_radius_mm`` as the outline's). ``radius`` and
    ``k`` are the parent's (-2 f_p and -1), for code that reads them.
    """

    def __init__(
        self, coordinate_system: Any, frame: ParentFrame, rim_radius_mm: float = np.inf
    ) -> None:
        super().__init__(coordinate_system, -2.0 * frame.focal_length_mm, -1.0)
        self.frame = frame
        self.rim_radius_mm = rim_radius_mm

    def __str__(self) -> str:
        return "Off-axis parabola"

    def sag(self, x: Any = 0, y: Any = 0) -> Any:
        """The face's z (mm) on the line through (x, y) along the surface's z axis."""
        return off_axis_parabola.face_z_mm(self.frame, x, y)

    def distance(self, rays: Any, aperture: Any = None) -> Any:
        """How far each ray travels to the face (NaN if it misses it)."""
        start = np.column_stack([np.ravel(rays.x), np.ravel(rays.y), np.ravel(rays.z)])
        direction = np.column_stack([np.ravel(rays.L), np.ravel(rays.M), np.ravel(rays.N)])
        return off_axis_parabola.line_crossing(self.frame, start, direction, self.rim_radius_mm)

    def surface_normal(self, rays: Any) -> tuple[Any, Any, Any]:
        """The face's unit normal at each ray's point."""
        points = np.column_stack([np.ravel(rays.x), np.ravel(rays.y), np.ravel(rays.z)])
        normal = off_axis_parabola.surface_normal(self.frame, points)
        return normal[:, 0], normal[:, 1], normal[:, 2]

    def flip(self) -> None:
        """Not supported: the face looks towards the light that comes along +z."""
        raise NotImplementedError("An off-axis parabola cannot be turned round")


class OffAxisOutline(BaseAperture):
    """The outline of an off-axis parabola: a round cylinder of radius ``r_max`` about the
    line through the axis point parallel to the parent's axis (``off_axis_parabola``),
    widened by ``tolerance_mm`` so that a ray exactly on the rim passes (#390).

    Optiland tests a ray by its x and y on the surface; the face's z there is the geometry's.
    """

    def __init__(self, frame: ParentFrame, radius_mm: float, tolerance_mm: float) -> None:
        self.frame = frame
        self.r_max = radius_mm
        self.tolerance_mm = tolerance_mm

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """A box (mm) round the outline as seen along the surface's z axis (a bound)."""
        reach = self.r_max / max(abs(float(self.frame.axes[2, 2])), 1e-3)
        return -reach, reach, -reach, reach

    def contains(self, x: Any, y: Any) -> Any:
        """True for each point of the face (x, y in the surface's axes) inside the outline."""
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        z = off_axis_parabola.face_z_mm(self.frame, x, y)
        points = self.frame.to_parent(np.column_stack([x.ravel(), y.ravel(), z.ravel()]))
        centre = self.frame.hit_point
        distance = np.hypot(points[:, 0] - centre[0], points[:, 1] - centre[1])
        return (distance <= self.r_max + self.tolerance_mm).reshape(x.shape)

    def scale(self, scale_factor: float) -> None:
        """Not used: RayCrafter rebuilds the system rather than scaling it."""
        raise NotImplementedError("An off-axis parabola's outline is not scaled")


class UnfoldedOffAxisModel(UnfoldedMirrorModel):
    """Reflect at the real face, then mirror through the face's tangent plane where the path's
    axis meets it (module docstring).

    Parameters
    ----------
    parent_surface
        The Optiland surface, with an ``OffAxisParabolaGeometry``.
    focal_length_mm : float
        The reflected focal length, for the paraxial trace.
    tangent_normal : numpy.ndarray
        The unit normal of the tangent plane (surface axes, ``off_axis_parabola``).
    medium_index : float
        The index of the medium the mirror is in, 1 in air.
    """

    interaction_type = "raycrafter_unfolded_off_axis_mirror"

    def __init__(
        self,
        parent_surface: Any,
        focal_length_mm: float,
        tangent_normal: Any = (0.0, 0.0, -1.0),
        medium_index: float = 1.0,
        is_reflective: bool = False,
        coating: Any = None,
        bsdf: Any = None,
    ) -> None:
        super().__init__(parent_surface, focal_length_mm, medium_index, coating=coating, bsdf=bsdf)
        self.tangent_normal = np.asarray(tangent_normal, dtype=float)

    def to_dict(self) -> dict:
        """Dictionary form (with the focal length and the tangent plane's normal)."""
        data = super().to_dict()
        data["tangent_normal"] = [float(value) for value in self.tangent_normal]
        return data

    def interact_real_rays(self, rays: Any) -> Any:
        """Reflect each ray at the face, then mirror it through the tangent plane at the
        surface's origin."""
        normal_x, normal_y, normal_z = self.geometry.surface_normal(rays)
        rays.reflect(normal_x, normal_y, normal_z)
        a, b, c = self.tangent_normal
        across = rays.x * a + rays.y * b + rays.z * c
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
        return rays

    @classmethod
    def _deserialize_init_data(cls, data: dict) -> dict:
        init_data = super()._deserialize_init_data(data)
        init_data["tangent_normal"] = data["tangent_normal"]
        return init_data


def give_tilted_mirror(surface: Any) -> None:
    """Make an Optiland surface turn the light as a tilted flat mirror does that sends it back (#588).

    The surface's own axes say how far it is turned from square to the axis: the mirror's own
    ``tilt_deg``, a build error (``perturbation``), or both. The light reflects at the tilted face,
    and is then mirrored through the plane square to the axis, as the way back is drawn unfolded.
    So it turns by twice the tilt, and everything behind stays where it is.
    """
    axis_in_face = surface.geometry.cs.get_rotation_matrix().T @ np.array([0.0, 0.0, 1.0])
    surface.interaction_model = UnfoldedOffAxisModel(surface, np.inf, axis_in_face)


def give_off_axis_parabola(
    surface: Any, mirror: Any, rim_tolerance_mm: float, medium_index: float = 1.0
) -> None:
    """Make an Optiland surface, whose axes have their origin where the path's axis meets the
    face, the off-axis parabola ``mirror`` (a ``PlacedMirror``), traced unfolded, with its
    outline, in a medium of index ``medium_index`` on both sides."""
    frame = off_axis_parabola.parent_frame(mirror)
    rim_radius_mm = mirror.half_width_mm + rim_tolerance_mm
    surface.geometry = OffAxisParabolaGeometry(surface.geometry.cs, frame, rim_radius_mm)
    surface.aperture = OffAxisOutline(frame, mirror.half_width_mm, rim_tolerance_mm)
    surface.interaction_model = UnfoldedOffAxisModel(
        surface, mirror.focal_length_mm, off_axis_parabola.tangent_normal(mirror), medium_index
    )
    # As for an on-axis mirror: a thin element of the reflected focal length, paraxially.
    surface.surface_type = "paraxial"
