"""An independent trace of light through a beam splitter cube as it stands in space (#592).

Nothing here is unfolded, and only numbers (places, radii, indices) are read from the design: the
light is refracted at the cube's real outer faces, reflected at its real diagonal inside the glass,
goes to the mirror along whichever way the cube sends it, comes back, and leaves by whichever face
it leaves by. Written from Snell's law and the law of reflection in plain numpy, to check
RayCrafter's unfolded trace, and where it puts the folded path in space.
"""

from __future__ import annotations

import math

import numpy as np

from raycrafter.control.tools import DesignTools
from raycrafter.core import fold_path
from raycrafter.core.optic_builder import build_optic, glass
from raycrafter.core.state import OpticalState
from tests.return_pass_benches import tools_for_empty_bench

WAVELENGTH_UM = 0.85
Traced = tuple[np.ndarray, np.ndarray, np.ndarray]
Z_AXIS = np.array([0.0, 0.0, 1.0])


def cube_bench(
    side_deg: float = 90.0,
    turns: bool = False,
    turns_back: bool = True,
    tilt_deg: float = 0.0,
    turn_deg: float = 90.0,
    glass_name: str = "N-BK7",
) -> DesignTools:
    """A lens, the cube, a lens, a flat mirror and back through both, and a lens behind."""
    tools = tools_for_empty_bench()
    tools.add_lens("AC254-150-A")
    tools.add_beam_splitter_cube(
        size_mm=20.0, material=glass_name, side_deg=side_deg, turns=turns, turns_back=turns_back
    )
    tools.add_lens("AC254-100-A")
    tools.add_mirror(incidence_deg=0.0, tilt_deg=tilt_deg, turn_deg=turn_deg)
    for gap, length_mm in enumerate((15.0, 25.0, 30.0)):
        tools.set_gap(gap, length_mm)
    tools.send_light_back(3, 1)
    tools.add_lens("AC254-050-A")
    tools.set_gap(5, 40.0)
    tools.set_image_z(tools.model.state.elements[-1].back_z + 35.0)
    tools.set_field(0, diameter_mm=4.0, wavelength_nm=1000.0 * WAVELENGTH_UM)
    return tools


def launched_rays(slope_y: float = 0.0, focus_mm: float = math.inf) -> tuple:
    """Points on the plane z = 0 and directions: a beam leaning by ``slope_y``, converging on a
    point ``focus_mm`` away (infinite: collimated), each ray also a little askew."""
    random = np.random.default_rng(592)
    points = np.column_stack([random.uniform(-2.0, 2.0, (24, 2)), np.zeros(24)])
    slopes = random.uniform(-0.003, 0.003, (24, 2)) - points[:, :2] / focus_mm + [0.0, slope_y]
    points[0], slopes[0] = 0.0, [0.0, slope_y]
    lengths = np.sqrt(1.0 + np.sum(slopes**2, axis=1))
    return points, np.column_stack([slopes, np.ones(24)]) / lengths[:, None]


def traced_by_raycrafter(state: OpticalState, points: np.ndarray, directions: np.ndarray) -> Traced:
    """The rays through RayCrafter's own system: where they meet the image plane and which way
    they go there, both put in space by ``fold_path``, and their optical paths. No rims."""
    from optiland.rays import RealRays

    optic = build_optic(state)
    for surface in optic.surfaces:
        surface.aperture = None
    ones = np.ones(len(points))
    start_z = float(list(optic.surfaces)[-1].geometry.cs.z) - state.image_z
    rays = RealRays(
        points[:, 0], points[:, 1], start_z * ones, *directions.T.copy(), ones, WAVELENGTH_UM * ones
    )
    optic.surfaces.trace(rays)
    legs = fold_path.legs(state)
    x, y = np.asarray(rays.x), np.asarray(rays.y)
    landed = fold_path.to_space(legs, x, y, state.image_z, leg=len(legs) - 1)
    heading = fold_path.directions_to_space(legs, rays.L, rays.M, rays.N, len(legs) - 1)
    return np.column_stack(landed), np.column_stack(heading), np.asarray(rays.opd)


def traced_in_space(
    state: OpticalState,
    points: np.ndarray,
    directions: np.ndarray,
    side_deg: float,
    turns: bool,
    turns_back: bool,
    tilt_deg: float = 0.0,
    turn_deg: float = 90.0,
) -> Traced:
    """The same rays through the parts of ``cube_bench`` as they stand in space."""
    front_lens, cube, lens, mirror = state.elements[:4]
    behind = state.elements[6]
    n_glass = float(np.ravel(glass(cube.surfaces[0].material_after).n(WAVELENGTH_UM))[0])
    half = 0.5 * (cube.back_z - cube.z)
    centre_z = 0.5 * (cube.back_z + cube.z)
    centre = centre_z * Z_AXIS

    side = np.array([math.cos(math.radians(side_deg)), math.sin(math.radians(side_deg)), 0.0])
    # The diagonal faces the light it turns out of ``side``: that going along +z, or that coming
    # back along -z.
    diagonal = (side - Z_AXIS if turns else side + Z_AXIS) / math.sqrt(2.0)

    def turned(vector: np.ndarray) -> np.ndarray:
        return vector - 2.0 * np.outer(vector @ diagonal, diagonal).reshape(vector.shape)

    rays: Traced = (points, directions, np.zeros(len(points)))
    rays = _through_lens(rays, front_lens, np.zeros(3), Z_AXIS, 0.0)
    # In at the front face, perhaps turned, out at the face the light then goes to
    rays = _refracted(rays, centre - half * Z_AXIS, Z_AXIS, math.inf, 1.0, n_glass)
    to_mirror, x_axis, y_axis = Z_AXIS, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    if turns:
        rays = _reflected(rays, centre, diagonal, n_glass)
        to_mirror, x_axis, y_axis = turned(to_mirror), turned(x_axis), turned(y_axis)
    rays = _refracted(rays, centre + half * to_mirror, to_mirror, math.inf, n_glass, 1.0)

    rays = _through_lens(rays, lens, centre, to_mirror, centre_z)
    tilt, turn = math.radians(tilt_deg), math.radians(turn_deg)
    towards = math.cos(turn) * x_axis + math.sin(turn) * y_axis
    mirror_normal = math.sin(tilt) * towards - math.cos(tilt) * to_mirror
    rays = _reflected(rays, centre + (mirror.z - centre_z) * to_mirror, mirror_normal, 1.0)
    rays = _through_lens(rays, lens, centre, to_mirror, centre_z, from_behind=True)

    rays = _refracted(rays, centre + half * to_mirror, -to_mirror, math.inf, 1.0, n_glass)
    way_out = -to_mirror
    if turns_back:
        rays = _reflected(rays, centre, diagonal, n_glass)
        way_out = turned(way_out)
    rays = _refracted(rays, centre + half * way_out, way_out, math.inf, n_glass, 1.0)

    # Behind the cube, distances are measured from its middle, met for the second time
    met_again_z = 2.0 * mirror.z - centre_z
    rays = _through_lens(rays, behind, centre, way_out, met_again_z)
    point, path = _on_plane(rays, centre + (state.image_z - met_again_z) * way_out, way_out, 1.0)
    return point, rays[1], path


def _through_lens(
    rays: Traced, lens, origin, axis, origin_z: float, from_behind: bool = False
) -> Traced:
    """The rays through a lens whose axis is ``axis`` through ``origin``, which stands for the path
    z ``origin_z``."""
    faces = []
    vertex_z, before = lens.z, 1.0
    for surface in lens.surfaces_in_use():
        material = surface.material_after
        after = 1.0
        if material != "air":
            after = float(np.ravel(glass(material).n(WAVELENGTH_UM))[0])
        faces.append((vertex_z, surface.radius, before, after))
        vertex_z, before = vertex_z + surface.thickness_after, after
    if from_behind:
        faces = [(z, radius, after, before) for z, radius, before, after in reversed(faces)]
    for z, radius, before, after in faces:
        rays = _refracted(rays, origin + (z - origin_z) * axis, axis, radius, before, after)
    return rays


def _on_plane(rays: Traced, place: np.ndarray, normal: np.ndarray, index: float) -> tuple:
    point, direction, path = rays
    distance = ((place - point) @ normal) / (direction @ normal)
    return point + distance[:, None] * direction, path + index * distance


def _reflected(rays: Traced, place: np.ndarray, normal: np.ndarray, index: float) -> Traced:
    """The rays carried on to a flat mirror and sent on by the law of reflection."""
    point, path = _on_plane(rays, place, normal, index)
    direction = rays[1]
    return point, direction - 2.0 * (direction @ normal)[:, None] * normal, path


def _refracted(rays: Traced, vertex, axis, radius: float, before: float, after: float) -> Traced:
    """The rays carried on to a sphere (or plane) with its vertex at ``vertex`` and its centre of
    curvature ``radius`` along ``axis``, and bent there by Snell's law."""
    point, direction, path = rays
    if math.isinf(radius):
        point, path = _on_plane(rays, vertex, axis, before)
        normal = np.broadcast_to(axis, point.shape)
    else:
        centre = vertex + radius * axis
        along = np.sum((point - centre) * direction, axis=1)
        root = np.sqrt(along**2 - np.sum((point - centre) ** 2, axis=1) + radius**2)
        both = np.stack([-along - root, -along + root])  # of the two, the one near the vertex
        nearest = np.argmin(
            [np.linalg.norm(point + d[:, None] * direction - vertex, axis=1) for d in both], axis=0
        )
        distance = both[nearest, np.arange(len(point))]
        point, path = point + distance[:, None] * direction, path + before * distance
        normal = (point - centre) / radius
    cosine = np.sum(normal * direction, axis=1)
    normal = normal * np.sign(cosine)[:, None]
    cosine = np.abs(cosine)
    ratio = before / after
    bent = np.sqrt(1.0 - ratio**2 * (1.0 - cosine**2)) - ratio * cosine
    return point, ratio * direction + bent[:, None] * normal, path


def through_the_box(
    point: np.ndarray,
    direction: np.ndarray,
    centre: np.ndarray,
    half_mm: float,
    index: float,
    side: np.ndarray,
    turns: bool,
) -> tuple[np.ndarray, np.ndarray] | None:
    """One ray, met going along +z, through a cube of six real faces with a diagonal inside.

    Where it leaves and which way it goes; None if it misses the cube, enters or leaves by another
    face than it should, or misses the diagonal.
    """

    def next_face(start: np.ndarray, heading: np.ndarray) -> tuple[float, np.ndarray]:
        """How far from inside the cube to the face a ray leaves by, and that face's normal."""
        away = [
            ((math.copysign(half_mm, heading[i]) - start[i]) / heading[i], i)
            for i in range(3)
            if heading[i] != 0.0
        ]
        distance, axis = min(away)
        normal = np.zeros(3)
        normal[axis] = math.copysign(1.0, heading[axis])
        return distance, normal

    def bent(heading: np.ndarray, normal: np.ndarray, ratio: float) -> np.ndarray:
        cosine = float(heading @ normal)
        return ratio * heading + (
            math.sqrt(1.0 - ratio**2 * (1.0 - cosine**2)) - ratio * cosine
        ) * (normal)

    here = point - centre
    here = here + (-half_mm - here[2]) / direction[2] * direction
    if max(abs(here[0]), abs(here[1])) > half_mm:
        return None  # past the front face
    heading = bent(direction, Z_AXIS, 1.0 / index)
    diagonal = (side - Z_AXIS if turns else side + Z_AXIS) / math.sqrt(2.0)
    to_diagonal = -(here @ diagonal) / (heading @ diagonal)
    if not 0.0 <= to_diagonal <= next_face(here, heading)[0]:
        return None
    here = here + to_diagonal * heading
    if turns:
        heading = heading - 2.0 * (heading @ diagonal) * diagonal
    distance, normal = next_face(here, heading)
    if not np.allclose(normal, side if turns else Z_AXIS):
        return None
    return centre + here + distance * heading, bent(heading, normal, index)
