"""An independent trace of a double pass with a tilted mirror, as it stands in space (#588).

Nothing here is unfolded: the light goes through the lenses along +z, is reflected by a mirror that
is really tilted, and comes back through the same lenses along -z. Written from Snell's law and the
law of reflection, to check RayCrafter's unfolded trace.
"""

from __future__ import annotations

import math

import numpy as np

from raycrafter.control.tools import DesignTools
from raycrafter.core.optic_builder import build_optic, glass
from raycrafter.core.state import OpticalState
from tests.return_pass_benches import tools_for_empty_bench

WAVELENGTH_UM = 0.85
Traced = tuple[np.ndarray, np.ndarray, np.ndarray]


def lens_with_the_mirror_in_its_focus() -> DesignTools:
    """An AC254-100-A, a flat mirror in its focus, and back through it."""
    tools = tools_for_empty_bench()
    tools.add_lens("AC254-100-A")
    tools.set_field(0, diameter_mm=4.0, wavelength_nm=1000.0 * WAVELENGTH_UM)
    tools.autofocus()
    focus_mm = tools.model.state.image_z - tools.model.state.elements[0].back_z
    tools.add_mirror(incidence_deg=0.0)
    tools.set_gap(0, focus_mm)
    tools.send_light_back(0 + 1)
    return tools


def telescope_of_the_guide() -> DesignTools:
    """The guide's telescope, met twice, and a lens that focuses what comes back."""
    tools = tools_for_empty_bench()
    tools.add_lens("AC254-100-A")
    tools.add_lens("AC254-050-A")
    tools.flip_lens(1)
    tools.set_gap(0, 140.5)
    tools.add_mirror(incidence_deg=0.0)
    tools.set_gap(1, 40.0)
    tools.send_light_back(2)
    tools.add_lens("AC254-150-A")
    tools.set_gap(4, 50.0)
    tools.set_field(0, diameter_mm=4.0, wavelength_nm=1000.0 * WAVELENGTH_UM)
    tools.autofocus()
    return tools


def skew_rays(count: int = 24, reach_mm: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Points on the plane z = 0 in space and directions, all different and most of them skew."""
    random = np.random.default_rng(588)
    points = np.column_stack([random.uniform(-reach_mm, reach_mm, (count, 2)), np.zeros(count)])
    slopes = random.uniform(-0.003, 0.003, (count, 2))
    points[0], slopes[0] = 0.0, 0.0  # along the axis
    return points, np.column_stack([slopes, np.sqrt(1.0 - np.sum(slopes**2, axis=1))])


def traced_unfolded(state: OpticalState) -> Traced:
    """``skew_rays`` through RayCrafter's own system: points on the image plane, directions there
    (z along the light) and optical paths. No rim: only the geometry is compared."""
    from optiland.rays import RealRays

    points, directions = skew_rays()
    optic = build_optic(state)
    for surface in optic.surfaces:
        surface.aperture = None
    ones = np.ones(len(points))
    start_z = float(list(optic.surfaces)[-1].geometry.cs.z) - state.image_z
    rays = RealRays(
        points[:, 0], points[:, 1], start_z * ones, *directions.T.copy(), ones, WAVELENGTH_UM * ones
    )
    optic.surfaces.trace(rays)
    landed = np.column_stack([rays.x, rays.y])
    return landed, np.column_stack([rays.L, rays.M, rays.N]), np.asarray(rays.opd)


def traced_in_space(
    state: OpticalState, mirror_index: int, met_again: int, tilt_deg: float, turn_deg: float
) -> Traced:
    """The same with the mirror tilted by ``tilt_deg`` so that the light goes towards ``turn_deg``.

    Only the elements up to the mirror are read from the design; the ``met_again`` in front of the
    mirror are met again as they stand, and what is behind the way back is placed by its distances.
    """
    mirror_z = state.elements[mirror_index].z
    on_the_way = [face for lens in state.elements[:mirror_index] for face in _faces(lens, 1.0)]
    again = [
        face
        for lens in state.elements[mirror_index - met_again : mirror_index]
        for face in _faces(lens, 1.0)
    ]
    # Behind the way back the light goes along -z: the place of z on the path is 2 zm - z in space
    behind = []
    for lens in state.elements[mirror_index + met_again + 1 :]:
        for vertex_z, radius, before, after in _faces(lens, 1.0):
            behind.append((2.0 * mirror_z - vertex_z, -radius, before, after))

    point, direction = skew_rays()
    path = np.zeros(len(point))
    for vertex_z, radius, before, after in on_the_way:
        point, direction, path = _refracted(point, direction, path, vertex_z, radius, before, after)

    tilt, turn = math.radians(tilt_deg), math.radians(turn_deg)
    normal = np.array(
        [math.sin(tilt) * math.cos(turn), math.sin(tilt) * math.sin(turn), -math.cos(tilt)]
    )
    point, path = _on_plane(point, direction, path, mirror_z, normal)
    direction = direction - 2.0 * (direction @ normal)[:, None] * normal

    for vertex_z, radius, before, after in reversed(again):  # met from behind: into ``before``
        point, direction, path = _refracted(point, direction, path, vertex_z, radius, after, before)
    for vertex_z, radius, before, after in behind:
        point, direction, path = _refracted(point, direction, path, vertex_z, radius, before, after)
    image_z = 2.0 * mirror_z - state.image_z
    point, path = _on_plane(point, direction, path, image_z, np.array([0.0, 0.0, 1.0]))
    return point[:, :2], direction * np.array([1.0, 1.0, -1.0]), path


def _faces(lens, index_in_front: float) -> list[tuple[float, float, float, float]]:
    """Each face of a lens: its vertex z, radius, and the index in front of and behind it."""
    faces, z = [], lens.z
    for surface in lens.surfaces_in_use():
        name = surface.material_after
        behind = 1.0 if name == "air" else float(np.ravel(glass(name).n(WAVELENGTH_UM))[0])
        faces.append((z, surface.radius, index_in_front, behind))
        z, index_in_front = z + surface.thickness_after, behind
    return faces


def _on_plane(point, direction, path, plane_z: float, normal: np.ndarray):
    """The rays carried on, in air, to the plane through the axis at ``plane_z``."""
    distance = (plane_z * normal[2] - point @ normal) / (direction @ normal)
    return point + distance[:, None] * direction, path + distance


def _refracted(point, direction, path, vertex_z, radius, before, after) -> Traced:
    """The rays carried on to a sphere and bent there by Snell's law."""
    if math.isinf(radius):
        distance = (vertex_z - point[:, 2]) / direction[:, 2]
        point = point + distance[:, None] * direction
        normal = np.broadcast_to([0.0, 0.0, 1.0], point.shape).copy()
    else:
        centre = np.array([0.0, 0.0, vertex_z + radius])
        along = np.sum((point - centre) * direction, axis=1)
        root = np.sqrt(along**2 - np.sum((point - centre) ** 2, axis=1) + radius**2)
        both = np.stack([-along - root, -along + root])
        from_vertex = np.abs(point[:, 2] + both * direction[:, 2] - vertex_z)
        distance = np.where(from_vertex[0] < from_vertex[1], both[0], both[1])
        point = point + distance[:, None] * direction
        normal = (point - centre) / radius
    normal = normal * np.sign(np.sum(normal * direction, axis=1))[:, None]
    cosine = np.sum(normal * direction, axis=1)
    ratio = before / after
    bent = np.sqrt(1.0 - ratio**2 * (1.0 - cosine**2)) - ratio * cosine
    return point, ratio * direction + bent[:, None] * normal, path + before * distance


def traced_as_zemax(text: str, first_lens_z: float) -> tuple[np.ndarray, np.ndarray]:
    """``skew_rays`` through a ZMX file's own surfaces, by Zemax's rules: each surface at the end of
    the last one's thickness along the local z, a coordinate break turning the axes about x, y and z
    (z, y and x with ``PARM 6`` set). Points on the image surface and optical paths."""
    surfaces: list[dict] = []
    for line in text.splitlines():
        words = line.split()
        if line.startswith("SURF "):
            surfaces.append({"parm": {}, "curv": 0.0, "disz": 0.0, "glas": None})
        elif not surfaces or not words:
            continue
        elif words[0] == "PARM":
            surfaces[-1]["parm"][int(words[1])] = float(words[2])
        elif words[0] in ("CURV", "DISZ"):
            value = math.inf if words[1].upper().startswith("INF") else float(words[1])
            surfaces[-1][words[0].lower()] = value
        elif words[0] in ("GLAS", "TYPE"):
            surfaces[-1][words[0].lower()] = words[1]
    surfaces = surfaces[1:]  # the object is at infinity
    in_front_mm = 0.0
    for surface in surfaces:
        if surface["glas"]:
            break
        in_front_mm += surface["disz"]
    origin, axes = np.array([0.0, 0.0, first_lens_z - in_front_mm]), np.eye(3)
    point, direction = skew_rays()
    path, index_now = np.zeros(len(point)), 1.0
    for surface in surfaces:
        if surface["type"] == "COORDBRK":
            parm = surface["parm"]
            assert parm.get(1, 0.0) == parm.get(2, 0.0) == 0.0
            turns = [_turned_about(number, parm.get(number + 3, 0.0)) for number in range(3)]
            for turn in reversed(turns) if parm.get(6, 0.0) else turns:
                axes = axes @ turn
        else:
            local, heading = (point - origin) @ axes, direction @ axes
            is_mirror = surface["glas"] == "MIRROR"
            after = index_now
            if not is_mirror:
                name = surface["glas"]
                after = 1.0 if name is None else float(np.ravel(glass(name).n(WAVELENGTH_UM))[0])
            radius = math.inf if surface["curv"] == 0.0 else 1.0 / surface["curv"]
            local, bent, path = _refracted(local, heading, path, 0.0, radius, index_now, after)
            if is_mirror:
                assert math.isinf(radius)
                bent = heading * np.array([1.0, 1.0, -1.0])
            point, direction = origin + local @ axes.T, bent @ axes.T
            index_now = after
            last = local
        origin = origin + surface["disz"] * axes[:, 2]
    return last[:, :2], path


def _turned_about(axis: int, angle_deg: float) -> np.ndarray:
    """The rotation about x, y or z (0, 1, 2) by the right-hand rule."""
    cosine, sine = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    first, second = (axis + 1) % 3, (axis + 2) % 3
    turn = np.eye(3)
    turn[first, first] = turn[second, second] = cosine
    turn[second, first], turn[first, second] = sine, -sine
    return turn
