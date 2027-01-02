"""The bench as 3D geometry, shared by the app's 3D view and the HTML report (#52, #51).

``build_scene`` turns an ``OpticalState`` into a list of ``SceneObject``: one for each lens,
aperture and mirror, one for each field's rays, the source plane, the image plane and the optical axis. Each object is
nothing but triangle meshes and polylines with a colour, so a viewer only has to draw those
and knows no optics. It has no Qt code.

Coordinates are the bench's, in mm: z along the optical axis (the way the light goes), y up
in the side view and x away from its viewer, a right-handed system. Each viewer
turns these into its own idea of "up". With fold mirrors (#155) the scene is in space, not
along the straight path the design is kept as: every mesh and line is put where
``raycrafter.core.fold_path`` says its leg of the path is. An object belongs to a leg by its
place in the order of the bench's elements (the number of mirrors before it), never by its z;
the image plane and detector are on the last leg. A ray bends at a point on each mirror's face
and the axis at each mirror's axis point. A mesh on a left-handed leg has its triangles turned
round, so that its normals still point outwards.

The data format
---------------
``scene_to_dict`` gives the scene as plain JSON-ready data, which the report embeds and its
viewer (``raycrafter/report/assets/viewer3d.js``) reads::

    {
        "format": "raycrafter-scene",
        "version": 1,
        "units": "mm",
        "objects": [
            {
                "name": "ACT508-200-A",
                "kind": "lens",
                "colour": "#3b7dd8",
                "opacity": 0.18,
                "meshes": [{"vertices": [x, y, z, ...], "faces": [i, j, k, ...]}],
                "lines": [[x, y, z, ...], ...],
            },
            ...,
        ],
    }

``kind`` is "lens", "aperture", "mirror", "detector", "rays", "plane" or "axis"; ``opacity`` is
that of the meshes (lines are drawn solid); a face is three vertex numbers, counted from 0
within its mesh. Change SCENE_VERSION if this layout changes in a way an older viewer cannot
read.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, replace

import numpy as np

from raycrafter import palette
from raycrafter.core import (
    cage_cube_drawing,
    fold_path,
    obstructions,
    off_axis_parabola,
    scanners,
)
from raycrafter.core.analysis import RayPaths, trace_fast, trace_ray_bundles
from raycrafter.core.back_aperture import has_no_size
from raycrafter.core.beam_splitter_cube import diagonal_corners_mm
from raycrafter.core.cube_ways import aside_in_space, dashes, strength
from raycrafter.core.detector_parts import DetectorPart, housing_profile_mm, part_of
from raycrafter.core.element_drawing import aperture_blade_mm, aperture_radius_mm, objective_shape
from raycrafter.core.field_colours import field_colours
from raycrafter.core.field_names import field_name
from raycrafter.core.fold_mirrors import (
    face_axes,
    face_sag_mm,
    hole_radius_mm,
    is_mirror_hole,
    rim_points,
    turned_face,
)
from raycrafter.core.image_surface import (
    FLAT_IMAGE,
    ImageShape,
    drawn_limit_mm,
    image_sag_mm,
    image_shape,
)
from raycrafter.core.plate_tilt import rotation_xy
from raycrafter.core.plot_geometry import (
    NO_SIZE_PLANE_HALF_HEIGHT_MM,
    detector_outline,
    source_caption,
)
from raycrafter.core.prescription import (
    LensSurface,
    glass_elements,
    surface_sag,
    surface_sag_xy,
    surfaces_in_air,
)
from raycrafter.core.return_pass import return_of
from raycrafter.core.state import (
    AXIS_START_Z,
    Detector,
    DetectorShape,
    OpticalState,
    PlacedAperture,
    PlacedCubeSection,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)

SCENE_FORMAT = "raycrafter-scene"
SCENE_VERSION = 1

LENS = "lens"
RAYS = "rays"
PLANE = "plane"
AXIS = "axis"
APERTURE = "aperture"
DETECTOR = "detector"
MIRROR = "mirror"
OBSTRUCTION = "obstruction"
MOUNT = "mount"  # a cage cube's body (#450)

AROUND_STEPS = 64  # a circle about the axis is drawn as this many straight pieces
_AROUND = np.linspace(0.0, 2.0 * np.pi, AROUND_STEPS, endpoint=False)
COS_AROUND, SIN_AROUND = np.cos(_AROUND), np.sin(_AROUND)
RADIAL_STEPS = 12  # rings of triangles from the middle of a lens surface to its rim
SIDE_STEPS = 16  # each side of a rectangular lens is drawn as this many straight pieces
RAY_RINGS = 3  # each field shows its central ray and this many rings of rays about it
LENS_OPACITY = 0.18  # surfaces overlap on screen, so a lens looks several times as dense
PLANE_OPACITY = 0.12
APERTURE_OPACITY = 0.35
DETECTOR_OPACITY = 0.5
HOUSING_OPACITY = 0.2  # a named detector's housing: faint, so the light shows through
MIRROR_OPACITY = 0.6
OBSTRUCTION_OPACITY = 0.7
MOUNT_OPACITY = 0.1  # a cube's many overlapping faces add up: faint, so the light shows through
MIRROR_THICKNESS_MM = 3.0  # of the plate that stands for a fold mirror, behind its face
ARROW_LENGTH_MM, ARROW_RADIUS_MM = 3.0, 1.0  # at the end of the light leaving a cube
MINIMUM_PLANE_RADIUS_MM = 12.7  # the source and image planes are at least this big
DECIMALS = 3  # coordinates in the data format are rounded to 1 um

# The viewers' standard views, as the camera's (azimuth, elevation) in degrees. The camera
# looks at the middle of the scene; azimuth is measured in the horizontal plane from the
# direction the light travels, and -90 is the side the main window's side view is seen from.
STANDARD_VIEWS = {
    "3D": (-115.0, 20.0),
    "Side": (-90.0, 0.0),
    "Top": (-90.0, 90.0),
    "End": (180.0, 0.0),  # along the axis, from the source's end
}


@dataclass(frozen=True)
class Mesh:
    """A surface made of triangles.

    Attributes
    ----------
    vertices : numpy.ndarray
        Shape (n_vertices, 3): x, y, z in mm.
    faces : numpy.ndarray
        Shape (n_faces, 3): the three vertex numbers of each triangle, ordered
        anticlockwise seen from outside, so that the normals point outwards.
    """

    vertices: np.ndarray
    faces: np.ndarray


@dataclass(frozen=True)
class SceneObject:
    """One thing in the scene: what it is called, how it looks, and its geometry.

    Attributes
    ----------
    name : str
        E.g. a part number, "Field 0" or "image".
    kind : str
        LENS, APERTURE, MIRROR, OBSTRUCTION, MOUNT, DETECTOR, RAYS, PLANE or AXIS.
    colour : str
        Hex colour of its meshes and lines.
    opacity : float
        Opacity (0 to 1) of its meshes; lines are drawn solid.
    meshes : tuple of Mesh
        Its surfaces, e.g. one closed solid for each glass element of a lens.
    lines : tuple of numpy.ndarray
        Polylines, each of shape (n_points, 3): a lens's rims, or a field's rays.
    """

    name: str
    kind: str
    colour: str
    opacity: float = 1.0
    meshes: tuple[Mesh, ...] = ()
    lines: tuple[np.ndarray, ...] = ()


@dataclass(frozen=True)
class Scene:
    """Everything the 3D views draw."""

    objects: tuple[SceneObject, ...]

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """The smallest and largest x, y, z (mm) of anything in the scene."""
        points = [mesh.vertices for item in self.objects for mesh in item.meshes]
        points += [line for item in self.objects for line in item.lines if len(line)]
        everything = np.concatenate(points)
        return everything.min(axis=0), everything.max(axis=0)


# ------------------------------------------------------------------------- shapes


CAP_STEPS = 12  # rings of the mesh of a curved image


def circle(radius_mm: float, z_mm: float) -> np.ndarray:
    """A closed circle about the axis at ``z_mm``: AROUND_STEPS + 1 points (x, y, z)."""
    angles = np.linspace(0.0, 2.0 * np.pi, AROUND_STEPS + 1)
    return np.column_stack(
        [radius_mm * np.cos(angles), radius_mm * np.sin(angles), np.full(angles.size, z_mm)]
    )


def _revolve(profile_radius: np.ndarray, profile_z: np.ndarray) -> Mesh:
    """The surface swept out by turning a profile of (radius, z) points about the axis.

    The normals point outwards for a profile that goes from the middle of a front surface,
    out to the rim, across to the back surface and in to its middle: that is, towards -z
    where the profile moves away from the axis.
    """
    # One ring of AROUND_STEPS vertices for each point of the profile. A point on the axis
    # gives a ring of coincident vertices, which draws as the middle of a fan.
    x = np.outer(profile_radius, COS_AROUND)
    y = np.outer(profile_radius, SIN_AROUND)
    z = np.repeat(profile_z[:, np.newaxis], AROUND_STEPS, axis=1)
    vertices = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    return Mesh(vertices, _faces_between_rings(tuple((profile_radius > 0.0).tolist())))


@functools.lru_cache(maxsize=64)
def _faces_between_rings(off_axis: tuple[bool, ...]) -> np.ndarray:
    """The triangles of ``_revolve``, which are the same for every profile of as many points;
    ``off_axis`` says which points are not on the axis. Read-only, as many meshes share them."""
    numbers = np.arange(len(off_axis) * AROUND_STEPS).reshape(-1, AROUND_STEPS)
    next_around = np.roll(numbers, -1, axis=1)
    faces = []
    for ring in range(len(off_axis) - 1):
        here, here_next = numbers[ring], next_around[ring]
        there, there_next = numbers[ring + 1], next_around[ring + 1]
        # The quadrilateral between two rings as two triangles; on the axis one of the two
        # has no area and is left out.
        if off_axis[ring]:
            faces.append(np.column_stack([here, here_next, there_next]))
        if off_axis[ring + 1]:
            faces.append(np.column_stack([here, there_next, there]))
    joined = np.concatenate(faces)
    joined.flags.writeable = False
    return joined


def disc(radius_mm: float, z_mm: float) -> Mesh:
    """A flat disc across the axis at ``z_mm``."""
    radii = np.linspace(0.0, radius_mm, 2)
    return _revolve(radii, np.full(radii.size, z_mm))


def ring(inner_radius_mm: float, outer_radius_mm: float, z_mm: float) -> Mesh:
    """A flat ring across the axis at ``z_mm``, between two radii."""
    radii = np.array([inner_radius_mm, outer_radius_mm])
    return _revolve(radii, np.full(radii.size, z_mm))


def element_meshes(lens: PlacedLens) -> list[Mesh]:
    """A catalogue lens as solids, one for each of its glass elements.

    Each solid is bounded by its two surfaces, each out to its clear aperture (and flat from
    there to the wider one's), and the cylinder joining their rims. The cemented face of a
    doublet therefore belongs to both solids.
    """
    meshes = []
    for element in glass_elements(lens.surfaces_in_use(), lens.semi_aperture):
        outer_mm = element.outer_radius_mm
        front = _face_parts(
            element.front, lens.z + element.front_z, element.front_semi_aperture_mm, outer_mm
        )
        back = _face_parts(
            element.back, lens.z + element.back_z, element.back_semi_aperture_mm, outer_mm
        )
        edge_z = np.array([front[-1][1][-1], back[-1][1][-1]])
        # The parts are meshed separately, so the rims stay sharp when shaded.
        parts = [_revolve(radii, z) for radii, z in front]
        parts.append(_revolve(np.full(2, outer_mm), edge_z))
        parts += [_revolve(radii[::-1], z[::-1]) for radii, z in reversed(back)]
        meshes.append(join_meshes(parts))
    return meshes


def _face_parts(
    surface: LensSurface, vertex_z: float, semi_aperture_mm: float, outer_mm: float
) -> list[tuple[np.ndarray, np.ndarray]]:
    """One face of a glass element as (radius, z) profiles from the axis outwards: its
    surface out to its own clear radius, then any flat ring out to the element's."""
    radii = np.linspace(0.0, semi_aperture_mm, RADIAL_STEPS + 1)
    parts = [(radii, vertex_z + surface_sag(surface, radii))]
    if semi_aperture_mm < outer_mm:
        rim_z = parts[0][1][-1]
        parts.append((np.array([semi_aperture_mm, outer_mm]), np.full(2, rim_z)))
    return parts


def join_meshes(meshes: list[Mesh]) -> Mesh:
    """Several meshes as one."""
    offsets = np.cumsum([0] + [len(mesh.vertices) for mesh in meshes[:-1]])
    return Mesh(
        np.concatenate([mesh.vertices for mesh in meshes]),
        np.concatenate([mesh.faces + offset for mesh, offset in zip(meshes, offsets)]),
    )


def lens_object(lens: PlacedLens) -> SceneObject:
    """One lens: its glass elements and the rim of every surface.

    A paraxial (ideal thin) lens has no thickness: it is drawn as a flat disc. A datasheet
    objective is drawn as its snout and barrel, and a glass lens at its outside size (#145).
    """
    lens = lens.whole_glass()
    colour = palette.LENS if lens.assembly_id is None else palette.ASSEMBLY
    if lens.is_ideal_thin_lens:
        meshes = [disc(lens.semi_aperture, lens.z)]
        lines = [circle(lens.semi_aperture, lens.z)]
    elif lens.is_objective:
        # A snout and a barrel, turned about the axis (as the side view draws it)
        shape = objective_shape(lens)
        radii = np.array([0.0, shape.front_radius, shape.barrel_radius, shape.barrel_radius, 0.0])
        ends_z = np.array(
            [shape.front_z, shape.front_z, shape.shoulder_z, shape.back_z, shape.back_z]
        )
        # From the smaller z on, so that the normals point out whichever way round it is
        order = slice(None, None, -1 if lens.flipped else 1)
        meshes = [_revolve(radii[order], ends_z[order])]
        lines = [
            circle(shape.front_radius, shape.front_z),
            circle(shape.barrel_radius, shape.shoulder_z),
            circle(shape.barrel_radius, shape.back_z),
        ]
    elif lens.is_cylindrical or lens.rectangle_mm is not None:
        meshes, lines = _shaped_lens_parts(lens)
        if lens.cube is not None:  # (#592)
            corners = diagonal_corners_mm(lens)
            lines = [*lines, np.vstack([corners, corners[:1]])]
    else:
        meshes = element_meshes(lens)
        lines = _rim_circles(lens)
        opening_meshes, opening_lines = _openings_in_air(lens)
        meshes += opening_meshes
        lines += opening_lines
    if lens.is_tilted:  # a flat plate (#425), turned about its centre
        meshes, lines = _tilted(lens, meshes, lines)
    return SceneObject(
        name=lens.part_number,
        kind=LENS,
        colour=colour,
        opacity=LENS_OPACITY,
        meshes=tuple(meshes),
        lines=tuple(lines),
    )


def _tilted(
    lens: PlacedLens, meshes: list[Mesh], lines: list[np.ndarray]
) -> tuple[list[Mesh], list[np.ndarray]]:
    """A tilted plate's meshes and rims turned about its centre by its tilt alone: a
    rectangle's are already turned about the axis (``_shaped_lens_parts``)."""
    turn = rotation_xy(lens.tilt_x_deg, lens.tilt_y_deg)
    centre = np.array([0.0, 0.0, lens.z + 0.5 * lens.thickness])

    def turned(points: np.ndarray) -> np.ndarray:
        return (points - centre) @ turn.T + centre

    return (
        [Mesh(turned(mesh.vertices), mesh.faces) for mesh in meshes],
        [turned(line) for line in lines],
    )


def _own_outline(lens: PlacedLens) -> np.ndarray:
    """The rim of a lens in its own axes, anticlockwise from +x towards +y: (n, 2) points, not
    closed. Its rectangle (``rectangle_mm``), or a circle."""
    if lens.rectangle_mm is None:
        angles = np.linspace(0.0, 2.0 * np.pi, AROUND_STEPS, endpoint=False)
        return lens.semi_aperture * np.column_stack([np.cos(angles), np.sin(angles)])
    half_width, half_height = (size / 2.0 for size in lens.rectangle_mm)
    return _rectangle_outline(half_width, half_height)


def _rectangle_outline(half_width: float, half_height: float) -> np.ndarray:
    """A rectangle about the axis, anticlockwise from its lower right corner: (n, 2) points,
    SIDE_STEPS to a side, not closed."""
    corners = np.array(
        [
            [half_width, -half_height],
            [half_width, half_height],
            [-half_width, half_height],
            [-half_width, -half_height],
        ]
    )
    steps = np.linspace(0.0, 1.0, SIDE_STEPS, endpoint=False)[:, np.newaxis]
    sides = [start + steps * (end - start) for start, end in zip(corners, np.roll(corners, -1, 0))]
    return np.concatenate(sides)


def _rings_mesh(rings: list[np.ndarray]) -> Mesh:
    """The surface through rings of points, each (n, 3), the same n and the same sense of
    going round, from one to the next (as ``_revolve`` joins its rings). A ring of points all
    on the axis draws as the middle of a fan."""
    vertices = np.concatenate(rings)
    count = len(rings[0])
    numbers = np.arange(len(vertices)).reshape(len(rings), count)
    next_around = np.roll(numbers, -1, axis=1)
    faces = []
    for ring in range(len(rings) - 1):
        here, here_next = numbers[ring], next_around[ring]
        there, there_next = numbers[ring + 1], next_around[ring + 1]
        if np.any(rings[ring][:, :2] != 0.0):
            faces.append(np.column_stack([here, here_next, there_next]))
        if np.any(rings[ring + 1][:, :2] != 0.0):
            faces.append(np.column_stack([here, there_next, there]))
    return Mesh(vertices, np.concatenate(faces))


def _shaped_lens_parts(lens: PlacedLens) -> tuple[list[Mesh], list[np.ndarray]]:
    """A lens that is not of revolution or not round (#365): a cylindrical or rectangular one.
    Each glass element is a solid bounded by its two faces over the lens's outline and the
    wall joining their rims; the lines are the rims. Built in the lens's own axes, then turned
    about the axis by ``rotation_deg``."""
    outline = _own_outline(lens)
    turn = np.radians(lens.rotation_deg)
    cosine, sine = np.cos(turn), np.sin(turn)

    def ring(scale: float, surface: LensSurface, vertex_z: float) -> np.ndarray:
        x, y = scale * outline[:, 0], scale * outline[:, 1]
        z = vertex_z + surface_sag_xy(surface, x, y)
        return np.column_stack([x * cosine - y * sine, x * sine + y * cosine, z])

    scales = np.linspace(0.0, 1.0, RADIAL_STEPS + 1)
    meshes, lines = [], []
    for element in glass_elements(lens.surfaces_in_use(), lens.semi_aperture):
        front_z, back_z = lens.z + element.front_z, lens.z + element.back_z
        front = [ring(scale, element.front, front_z) for scale in scales]
        back = [ring(scale, element.back, back_z) for scale in scales[::-1]]
        # Separate parts, so that the rims stay sharp when shaded.
        meshes.append(
            join_meshes([_rings_mesh(front), _rings_mesh([front[-1], back[0]]), _rings_mesh(back)])
        )
        lines += [np.vstack([rim, rim[:1]]) for rim in (front[-1], back[0])]
    return meshes, lines


def _rim_circles(lens: PlacedLens) -> list[np.ndarray]:
    """The rim of every surface, and the edge of each flat ring beyond a narrower face."""
    surfaces = lens.surfaces_in_use()
    lines = []
    rim_zs = []
    vertex_z = lens.z
    for surface, semi_aperture_mm in zip(surfaces, lens.surface_semi_apertures_mm()):
        rim_zs.append(vertex_z + float(surface_sag(surface, np.array(semi_aperture_mm))))
        lines.append(circle(semi_aperture_mm, rim_zs[-1]))
        vertex_z += surface.thickness_after
    for element in glass_elements(surfaces, lens.semi_aperture):
        for face_z, semi_aperture_mm, face in (
            (element.front_z, element.front_semi_aperture_mm, element.front),
            (element.back_z, element.back_semi_aperture_mm, element.back),
        ):
            if semi_aperture_mm < element.outer_radius_mm:
                rim_sag = float(surface_sag(face, np.array(semi_aperture_mm)))
                lines.append(circle(element.outer_radius_mm, lens.z + face_z + rim_sag))
    return lines


def _openings_in_air(lens: PlacedLens) -> tuple[list[Mesh], list[np.ndarray]]:
    """A flat ring, and its outer edge, about each opening in air narrower than the lens
    (the stop inside a complete design)."""
    surfaces = lens.surfaces_in_use()
    semi_apertures_mm = lens.surface_semi_apertures_mm()
    meshes, lines = [], []
    for number, vertex_z in surfaces_in_air(surfaces):
        opening_mm = semi_apertures_mm[number]
        if opening_mm < lens.semi_aperture:
            rim_sag = float(surface_sag(surfaces[number], np.array(opening_mm)))
            z_mm = lens.z + vertex_z + rim_sag
            meshes.append(ring(opening_mm, lens.semi_aperture, z_mm))
            lines.append(circle(lens.semi_aperture, z_mm))
    return meshes, lines


def aperture_object(aperture: PlacedAperture, open_diameter_mm: float) -> SceneObject:
    """An aperture: a flat ring around its opening, or a frame around a rectangular one, paler
    while it is open. A back aperture with no size is a faint disc of fixed size."""
    if has_no_size(aperture):
        reach = NO_SIZE_PLANE_HALF_HEIGHT_MM
        return SceneObject(
            name=aperture.name,
            kind=APERTURE,
            colour=palette.BACK_APERTURE,
            opacity=PLANE_OPACITY,
            meshes=(disc(reach, aperture.z),),
            lines=(circle(reach, aperture.z),),
        )
    if aperture.rectangle_mm is not None:
        mesh, lines = _rectangular_frame(aperture.rectangle_mm, aperture.z)
        return SceneObject(
            name=aperture.name,
            kind=APERTURE,
            colour=palette.APERTURE,
            opacity=APERTURE_OPACITY,
            meshes=(mesh,),
            lines=lines,
        )
    opening_mm = aperture_radius_mm(aperture, open_diameter_mm)
    inner_mm, outer_mm = aperture_blade_mm(opening_mm)
    return SceneObject(
        name=aperture.name,
        kind=APERTURE,
        colour=palette.APERTURE_OPEN if aperture.is_open else palette.APERTURE,
        opacity=APERTURE_OPACITY,
        meshes=(ring(inner_mm, outer_mm, aperture.z),),
        lines=(circle(inner_mm, aperture.z), circle(outer_mm, aperture.z)),
    )


def _rectangular_frame(
    rectangle_mm: tuple[float, float], z_mm: float
) -> tuple[Mesh, tuple[np.ndarray, ...]]:
    """A flat frame across the axis about a rectangular opening of this width and height, and
    its inner and outer edges. It is as wide all round as the side view's blade
    (``aperture_blade_mm`` of half the height)."""
    half_width, half_height = (size / 2.0 for size in rectangle_mm)
    inner_mm, outer_mm = aperture_blade_mm(half_height)
    frame_mm = outer_mm - inner_mm
    edges = []
    for margin_mm in (0.0, frame_mm):
        outline = _rectangle_outline(half_width + margin_mm, half_height + margin_mm)
        edges.append(np.column_stack([outline, np.full(len(outline), z_mm)]))
    closed = tuple(np.vstack([edge, edge[:1]]) for edge in edges)
    return _rings_mesh(edges), closed


def obstruction_object(obstruction: PlacedObstruction, reach_mm: float) -> SceneObject:
    """An obstruction (#374): its body and vanes as flat shapes across the axis, the vanes
    drawn out to ``reach_mm`` from the axis (``obstructions.drawn_reach_mm``)."""
    outlines = list(obstructions.vane_outlines_mm(obstruction, reach_mm))
    if obstruction.has_body:
        outlines.insert(0, obstructions.body_outline_mm(obstruction))
    meshes, lines = [], []
    for x, y in outlines:
        points = np.column_stack([x, y, np.full(x.size, obstruction.z)])
        meshes.append(_flat_shape(points[:-1]))  # the outline is closed: drop the repeat
        lines.append(points)
    return SceneObject(
        name=obstruction.name,
        kind=OBSTRUCTION,
        colour=palette.OBSTRUCTION,
        opacity=OBSTRUCTION_OPACITY,
        meshes=tuple(meshes),
        lines=tuple(lines),
    )


def cube_object(state: OpticalState, section: PlacedCubeSection) -> SceneObject:
    """A cage cube's body (#450), whole, faint, with its sharp edges inked, in the path
    coordinates of the leg its light enters on (``in_space`` puts it in space: it is rigid,
    so its exit bore then lies where the folded light leaves)."""
    vertices, triangles, edges = cage_cube_drawing.placed_body(section)
    return SceneObject(
        name=state.assembly_names.get(section.assembly_id, section.name)
        if section.assembly_id is not None
        else section.name,
        kind=MOUNT,
        colour=palette.TOOL_HATCH,
        opacity=MOUNT_OPACITY,
        meshes=(Mesh(vertices, triangles),),
        lines=edges,
    )


def _flat_shape(outline: np.ndarray) -> Mesh:
    """A flat convex outline (points not closed) as a fan of triangles about its middle, seen
    from both sides."""
    count = len(outline)
    vertices = np.vstack([outline, outline.mean(axis=0)])
    middle = count
    faces = []
    for index in range(count):
        following = (index + 1) % count
        faces += [[middle, index, following], [middle, following, index]]
    return Mesh(vertices, np.array(faces))


def mirror_object(mirror: PlacedMirror, hole_mm: float = 0.0) -> SceneObject:
    """A mirror: a plate of MIRROR_THICKNESS_MM, its reflecting face towards the light.

    In the path's own coordinates, on the leg in front of the mirror. The face is the outline
    of ``rim_points``; the plate lies on its far side, the way the light goes on unfolded
    (the third axis of ``face_axes``), the side away from the incoming and the outgoing light.
    A curved mirror's front is its real face (the mirror image of the unfolded one), its back
    flat.
    """
    if mirror.is_off_axis:
        return _off_axis_mirror_object(mirror)
    if mirror.is_curved:
        return _curved_mirror_object(mirror, hole_mm)
    front = rim_points(mirror)[:-1]  # the outline, closed: drop the repeated first point
    back_step = MIRROR_THICKNESS_MM * face_axes(mirror)[:, 2]
    mesh, lines = _plate(front, np.array([0.0, 0.0, mirror.z]), back_step)
    return SceneObject(
        name=mirror.name,
        kind=MIRROR,
        colour=palette.MIRROR,
        opacity=MIRROR_OPACITY,
        meshes=(mesh,),
        lines=lines,
    )


def swing_objects(mirror: PlacedMirror) -> list[SceneObject]:
    """A scanning mirror's plate turned to each end of its scan, faint, as the side view draws
    its face there (``fold_mirrors.turned_face``). Empty for a mirror that does not scan."""
    if mirror.scan is None:
        return []
    angles = scanners.scan_angles(mirror.scan)
    if angles.size < 2:
        return []
    rim = rim_points(mirror)[:-1]  # the outline, closed: drop the repeated first point
    objects = []
    for angle_deg in (angles[0], angles[-1]):
        rotation, pivot = turned_face(mirror, float(angle_deg))
        front = (rim - pivot) @ rotation.T + pivot
        centre = rotation @ (np.array([0.0, 0.0, mirror.z]) - pivot) + pivot
        back_step = MIRROR_THICKNESS_MM * (rotation @ face_axes(mirror)[:, 2])
        mesh, _lines = _plate(front, centre, back_step)
        objects.append(
            SceneObject(
                name=f"{mirror.name} at {angle_deg:+g} deg",
                kind=MIRROR,
                colour=palette.MIRROR,
                opacity=palette.FAINT_MIRROR_ALPHA * MIRROR_OPACITY,
                meshes=(mesh,),
                lines=(),  # lines are always drawn solid
            )
        )
    return objects


def _curved_mirror_object(mirror: PlacedMirror, hole_mm: float = 0.0) -> SceneObject:
    """A curved mirror (#373) as a solid of revolution, on the leg in front of it: the real
    face (towards the light, the mirror image of ``fold_mirrors.face_sag_mm``), a round edge
    and a flat back MIRROR_THICKNESS_MM behind its furthest point. The three are meshed
    separately, as a lens's faces are, so that the rims stay sharp when shaded (#385). With a
    central hole (``hole_mm``, its radius) the face and back are rings, and it has a wall."""
    radius = mirror.half_width_mm
    radii = np.linspace(hole_mm, radius, RADIAL_STEPS + 1)
    face_z = mirror.z - np.asarray(face_sag_mm(mirror, radii))
    back_z = max(float(face_z.max()), mirror.z) + MIRROR_THICKNESS_MM
    parts = [
        _revolve(radii, face_z),
        _revolve(np.full(2, radius), np.array([face_z[-1], back_z])),
        _revolve(radii[::-1], np.full(radii.size, back_z)),
    ]
    lines = [circle(radius, float(face_z[-1])), circle(radius, back_z)]
    if hole_mm > 0.0:
        parts.append(_revolve(np.full(2, hole_mm), np.array([back_z, face_z[0]])))
        lines += [circle(hole_mm, float(face_z[0])), circle(hole_mm, back_z)]
    mesh = join_meshes(parts)
    return SceneObject(
        name=mirror.name,
        kind=MIRROR,
        colour=palette.MIRROR,
        opacity=MIRROR_OPACITY,
        meshes=(mesh,),
        lines=tuple(lines),
    )


def _off_axis_mirror_object(mirror: PlacedMirror) -> SceneObject:
    """An off-axis parabola (#376) as its true cut-out, on the leg in front of it: the real
    face (``off_axis_parabola.face_grid_local``), a round cylinder along the parent's axis and
    a flat back across that axis, MIRROR_THICKNESS_MM behind the face's nearest point to the
    parent's vertex (``off_axis_parabola.face_depth_range_mm``), as vendors make them. The face,
    the wall and the back are meshed separately, so that the rims stay sharp when shaded
    (#385)."""
    frame = off_axis_parabola.parent_frame(mirror)
    face = off_axis_parabola.face_grid_local(mirror, count=AROUND_STEPS)  # (rings, around, 3)
    in_parent = frame.to_parent(face.reshape(-1, 3)).reshape(face.shape)
    back_z = off_axis_parabola.face_depth_range_mm(mirror)[1] + MIRROR_THICKNESS_MM
    rim_back = in_parent[-1].copy()
    rim_back[:, 2] = back_z
    centre_back = np.repeat(frame.hit_point[None, :], AROUND_STEPS, axis=0)
    centre_back[:, 2] = back_z
    back = frame.from_parent(np.stack([rim_back, centre_back]).reshape(-1, 3)).reshape(2, -1, 3)
    shift = np.array([0.0, 0.0, mirror.z])
    face, back = face + shift, back + shift
    # Rings in order face (from P out to the rim), wall, back (from the rim in): each part's
    # triangles turn the same way, as one mesh of all the rings would.
    mesh = join_meshes(
        [
            _ring_mesh(face, degenerate=(0,)),
            _ring_mesh(np.stack([face[-1], back[0]]), degenerate=()),
            _ring_mesh(back, degenerate=(1,)),
        ]
    )
    # Outwards at the face is towards the parent's focus side (the light), parent -z.
    first = mesh.vertices[mesh.faces[0]]
    outward = np.cross(first[1] - first[0], first[2] - first[0])
    if outward @ frame.axes[2] > 0.0:
        mesh = Mesh(mesh.vertices, mesh.faces[:, ::-1])
    around_and_back = [*range(AROUND_STEPS), 0]  # each outline closed
    lines = (face[-1][around_and_back], back[0][around_and_back])  # the face's rim and the back's
    return SceneObject(
        name=mirror.name,
        kind=MIRROR,
        colour=palette.MIRROR,
        opacity=MIRROR_OPACITY,
        meshes=(mesh,),
        lines=lines,
    )


def _ring_mesh(rings: np.ndarray, degenerate: tuple[int, ...]) -> Mesh:
    """Triangles joining each ring of points (rings x around x 3) to the next, as
    ``_revolve`` does; the rings listed in ``degenerate`` are single points repeated (the
    middle of a fan)."""
    count, around = rings.shape[0], rings.shape[1]
    numbers = np.arange(count * around).reshape(count, around)
    next_around = np.roll(numbers, -1, axis=1)
    faces = []
    for ring in range(count - 1):
        here, here_next = numbers[ring], next_around[ring]
        there, there_next = numbers[ring + 1], next_around[ring + 1]
        if ring not in degenerate:
            faces.append(np.column_stack([here, here_next, there_next]))
        if ring + 1 not in degenerate:
            faces.append(np.column_stack([here, there_next, there]))
    return Mesh(rings.reshape(-1, 3), np.concatenate(faces))


def _plate(
    front: np.ndarray, centre: np.ndarray, back_step: np.ndarray
) -> tuple[Mesh, tuple[np.ndarray, np.ndarray]]:
    """A flat mirror as a solid plate, and the outlines of its two faces.

    ``front`` is the face's outline, not closed, anticlockwise seen from the back; ``centre``
    a point in the middle of the face; ``back_step`` leads from the face to the back.
    """
    back = front + back_step
    count = len(front)
    vertices = np.vstack([front, back, centre, centre + back_step])
    front_middle, back_middle = 2 * count, 2 * count + 1
    faces = []
    for index in range(count):
        following = (index + 1) % count
        # The outline runs anticlockwise seen from the back, so the back face is a fan in that
        # order, the front face in the other, and each side two triangles.
        faces.append([back_middle, count + index, count + following])
        faces.append([front_middle, following, index])
        faces.append([index, following, count + following])
        faces.append([index, count + following, count + index])
    lines = (np.vstack([front, front[:1]]), np.vstack([back, back[:1]]))
    return Mesh(vertices, np.array(faces)), lines


def in_space(item: SceneObject, legs_list: list[fold_path.Leg], leg: int) -> SceneObject:
    """An object made in path coordinates, put where the given leg of the path is in space.

    A leg whose axes are left-handed (after an odd number of mirrors) turns a mesh inside out;
    its triangles are turned round to put that right.
    """
    if len(legs_list) == 1:
        return item

    def moved(points: np.ndarray) -> np.ndarray:
        return np.column_stack(
            fold_path.to_space(legs_list, points[:, 0], points[:, 1], points[:, 2], leg=leg)
        )

    mirror_image = np.linalg.det(legs_list[leg].frame) < 0.0
    meshes = tuple(
        Mesh(moved(mesh.vertices), mesh.faces[:, ::-1] if mirror_image else mesh.faces)
        for mesh in item.meshes
    )
    return replace(item, meshes=meshes, lines=tuple(moved(line) for line in item.lines))


def rays_in_space(state: OpticalState, legs_list: list[fold_path.Leg], paths: RayPaths) -> RayPaths:
    """A field's rays (``RayPaths``, in path coordinates) as points in space.

    Row 0, the start of the axis, is on the first leg: beams are traced from there, in front of
    every mirror, whatever ``source_z`` is. Row k is on the leg after the mirrors with a lower
    surface number. The row of a mirror's
    own surface is the point on its face, which is on the leg in front of it and the one
    behind it alike. Which leg a row is on comes from its surface, never from its z: a face
    point of a tilted mirror, or the start of a ray, may be beyond a neighbouring vertex.

    A cube that turns the light (#592) has no surface at its diagonal, which changes nothing of
    the unfolded path, so a row is added there: the rows returned are then more than those given.
    """
    if len(legs_list) == 1:
        return paths
    fold_rows = []
    turning_rows = []  # those of the mirrors described below
    rows_added = 0
    for fold in fold_path.folds(state):
        element = state.elements[fold.element_index]
        row = state.surface_range(fold.element_index)[0] + rows_added
        if isinstance(element, PlacedMirror):
            if element.is_curved or element.is_tilted:
                turning_rows.append(row)
        else:
            row += 1  # between its front face and its back
            paths = _with_diagonal_row(paths, row, fold)
            rows_added += 1
        fold_rows.append(row)
    rows = np.arange(paths.z.shape[0])
    leg_of_row = np.searchsorted(fold_rows, rows, side="left")
    # The rows of a curved mirror, and of a flat one that sends the light back tilted (#588), are
    # recorded unfolded, on the mirror image of the face: seen from the leg after the mirror they
    # are on the real face.
    leg_of_row = leg_of_row + np.isin(rows, turning_rows)
    X, Y, Z = fold_path.to_space(legs_list, paths.x, paths.y, paths.z, leg=leg_of_row[:, None])
    return RayPaths(z=Z, y=Y, x=X)


def _with_diagonal_row(paths: RayPaths, row: int, fold: fold_path.Fold) -> RayPaths:
    """The rays with a row added at ``row``: where each crosses the diagonal of a cube, on the
    straight line between the cube's two faces (the rows either side)."""
    front = np.stack([paths.x[row - 1], paths.y[row - 1], paths.z[row - 1]])
    back = np.stack([paths.x[row], paths.y[row], paths.z[row]])
    front_short_mm = fold_path.mirror_face_point_z(fold, front[0], front[1]) - front[2]
    back_past_mm = back[2] - fold_path.mirror_face_point_z(fold, back[0], back[1])
    x, y, z = front + (back - front) * front_short_mm / (front_short_mm + back_past_mm)
    return RayPaths(
        z=np.insert(paths.z, row, z, axis=0),
        y=np.insert(paths.y, row, y, axis=0),
        x=np.insert(paths.x, row, x, axis=0),
    )


def ray_lines(paths: RayPaths) -> tuple[np.ndarray, ...]:
    """Each ray of one field as a polyline, ending where the ray is blocked."""
    lines = []
    for ray_index in range(paths.z.shape[1]):
        points = np.column_stack(
            [paths.x[:, ray_index], paths.y[:, ray_index], paths.z[:, ray_index]]
        )
        blocked_from = np.flatnonzero(~np.isfinite(points).all(axis=1))
        if blocked_from.size:
            points = points[: blocked_from[0]]
        if len(points) > 1:
            lines.append(points)
    return tuple(lines)


def detector_object(detector: Detector, z_mm: float, shape: ImageShape = FLAT_IMAGE) -> SceneObject:
    """The detector's active area, round or rectangular: a flat plate in the image plane, or
    bent to a curved image surface (``image_surface``)."""
    outline_x, outline_y = detector_outline(detector, AROUND_STEPS + 1)
    corners = np.column_stack([outline_x, outline_y])
    if not shape.is_flat and detector.shape == DetectorShape.RECTANGLE:
        corners = _subdivided(corners, AROUND_STEPS // 4)  # so that its sides can bend
    around = corners[:-1]  # the outline is closed: its last point repeats the first
    distances = np.hypot(*around.T)
    reach_mm = (1.0 - 1e-9) * drawn_limit_mm(shape, distances.max())  # as far as the surface goes
    around = around * np.minimum(1.0, reach_mm / distances)[:, np.newaxis]

    # Rings from the middle out to the outline: one will do for a flat plate.
    scales = np.linspace(0.0, 1.0, 2 if shape.is_flat else CAP_STEPS)[1:]
    across = np.vstack([np.zeros((1, 2)), *(scale * around for scale in scales)])
    vertices = np.column_stack([across, z_mm + image_sag_mm(shape, *across.T)])

    count = len(around)
    here = np.arange(count)
    after = np.roll(here, -1)
    faces = [np.column_stack([np.zeros(count, dtype=int), 1 + after, 1 + here])]  # the middle
    for ring in range(len(scales) - 1):
        inner, outer = 1 + ring * count, 1 + (ring + 1) * count
        faces.append(np.column_stack([inner + here, inner + after, outer + after]))
        faces.append(np.column_stack([inner + here, outer + after, outer + here]))
    outline = vertices[-count:]
    return SceneObject(
        name="detector",
        kind=DETECTOR,
        colour=palette.DETECTOR,
        opacity=DETECTOR_OPACITY,
        meshes=(Mesh(vertices, np.concatenate(faces)),),
        lines=(np.vstack([outline, outline[:1]]),),
    )


def housing_object(part: DetectorPart, z_mm: float) -> SceneObject:
    """The housing of a named detector (``detector_parts``) with its active area at ``z_mm``: the
    face of its front and the walls of its openings, turned about the axis."""
    offsets, heights = housing_profile_mm(part)
    angles = np.linspace(0.0, 2.0 * np.pi, AROUND_STEPS, endpoint=False)
    rings = [
        np.column_stack(
            [height * np.cos(angles), height * np.sin(angles), np.full(AROUND_STEPS, z_mm + offset)]
        )
        for offset, height in zip(offsets, heights)
    ]
    here = np.arange(AROUND_STEPS)
    after = np.roll(here, -1)
    faces = []
    for number in range(len(rings) - 1):
        one, next_one = number * AROUND_STEPS, (number + 1) * AROUND_STEPS
        faces.append(np.column_stack([one + here, one + after, next_one + after]))
        faces.append(np.column_stack([one + here, next_one + after, next_one + here]))
    return SceneObject(
        name="detector housing",
        kind=DETECTOR,
        colour=palette.DETECTOR_HOUSING,
        opacity=HOUSING_OPACITY,
        meshes=(Mesh(np.concatenate(rings), np.concatenate(faces)),),
        lines=tuple(np.vstack([ring, ring[:1]]) for ring in rings[:2]),
    )


def _subdivided(points: np.ndarray, pieces: int) -> np.ndarray:
    """The polyline through ``points`` (one per row) with each side cut into ``pieces``."""
    fractions = np.linspace(0.0, 1.0, pieces, endpoint=False)[:, np.newaxis]
    sides = [start + fractions * (end - start) for start, end in zip(points, points[1:])]
    return np.vstack([*sides, points[-1:]])


def _plane_object(
    name: str, colour: str, z_mm: float, radius_mm: float, shape: ImageShape = FLAT_IMAGE
) -> SceneObject:
    """The source or image plane, as a faint disc with a rim; a curved image as its surface
    (``image_surface``) over that disc, or as far as it goes (``drawn_limit_mm``)."""
    # Just short of its end, so that rounding takes no point off the surface.
    reach_mm = (1.0 - 1e-9) * drawn_limit_mm(shape, radius_mm)
    radius_mm = min(radius_mm, reach_mm)
    radii = np.linspace(0.0, radius_mm, 2 if shape.is_flat else CAP_STEPS)
    flat = _revolve(radii, np.full(radii.size, z_mm))
    rim = circle(radius_mm, z_mm)
    for points in (flat.vertices, rim):  # bent to the surface
        points[:, 2] += image_sag_mm(shape, points[:, 0], points[:, 1])
    return SceneObject(
        name=name,
        kind=PLANE,
        colour=colour,
        opacity=PLANE_OPACITY,
        meshes=(flat,),
        lines=(rim,),
    )


# ------------------------------------------------------------------------- the scene


def _arrow_head(tip: np.ndarray, direction: np.ndarray) -> Mesh:
    """A small four-sided cone from ``tip`` along ``direction``."""
    across = np.cross(direction, [0.0, 1.0, 0.0] if abs(direction[1]) < 0.9 else [1.0, 0.0, 0.0])
    across /= np.linalg.norm(across)
    other = np.cross(direction, across)
    ring = [tip + ARROW_RADIUS_MM * each for each in (across, other, -across, -other)]
    vertices = np.array([*ring, tip + ARROW_LENGTH_MM * direction])
    faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [2, 1, 0], [3, 2, 0]])
    return Mesh(vertices, faces)


def cube_way_objects(
    state: OpticalState, legs_list: list[fold_path.Leg], field_paths: list[RayPaths]
) -> list[SceneObject]:
    """The first of the light that leaves beam splitter cubes the other way (``cube_ways``, #592):
    dashed, in the fields' colours, paler the less of it there is, with an arrow."""
    colours = field_colours(state)
    objects = []
    for each in aside_in_space(state, legs_list, field_paths):
        strong = strength(each.share)
        objects.append(
            SceneObject(
                name=f"{field_name(each.field_index)}, leaving {each.cube_name}",
                kind=RAYS,
                colour=palette.blended(colours[each.field_index], palette.PAPER, strong),
                opacity=strong,
                meshes=(_arrow_head(each.tip, each.direction),),
                lines=tuple(piece for ray in each.rays for piece in dashes(ray)),
            )
        )
    return objects


def build_scene(state: OpticalState, show_cube_ways: bool = True) -> Scene:
    """Trace the bench and return everything the 3D views draw. The state is not changed.
    ``show_cube_ways``: with the light that leaves beam splitter cubes the other way.

    With fold mirrors the objects are put where the folded path is in space (see the module
    docstring); without, the numbers are those of the straight path.
    """
    legs_list = fold_path.legs(state)
    last_leg = len(legs_list) - 1
    lens_radius_mm = max(
        (lens.outside_semi_diameter_mm for lens in state.lenses),
        default=MINIMUM_PLANE_RADIUS_MM,
    )
    plane_radius_mm = max(lens_radius_mm, MINIMUM_PLANE_RADIUS_MM)
    # How wide an open aperture is comes from the light: a trace that nothing else here needs.
    has_apertures = any(isinstance(element, PlacedAperture) for element in state.elements)
    open_diameters_mm = trace_fast(state).aperture_open_diameters_mm if has_apertures else {}
    objects = []
    mirrors_before = 0  # an element is on the leg after the mirrors in front of it in the order
    for index, element in enumerate(state.elements):
        if return_of(state, index) is not None:  # a part met again (#588) is one part: drawn once
            mirrors_before += fold_path.folds_path(element)
            continue
        if isinstance(element, PlacedMirror):
            # The face, which both legs of the mirror agree on, is drawn on the leg in front.
            hole_mm = hole_radius_mm(state, element)
            objects.append(in_space(mirror_object(element, hole_mm), legs_list, mirrors_before))
            objects += [
                in_space(each, legs_list, mirrors_before) for each in swing_objects(element)
            ]
            mirrors_before += 1
            continue
        if isinstance(element, PlacedCubeSection):
            if element.from_mm == 0.0:  # the whole cube, once, with its front section
                objects.append(in_space(cube_object(state, element), legs_list, mirrors_before))
            continue
        if isinstance(element, PlacedObstruction):
            if is_mirror_hole(state, element) or fold_path.is_mirror_shadow(state, element):
                continue
            reach_mm = obstructions.drawn_reach_mm(state, element)
            made = obstruction_object(element, reach_mm)
        elif isinstance(element, PlacedAperture):
            made = aperture_object(element, open_diameters_mm[index])
        else:
            made = lens_object(element)
        objects.append(in_space(made, legs_list, mirrors_before))
        mirrors_before += fold_path.folds_path(element)  # a cube that turns the light (#592)

    colours = field_colours(state)
    image_reach_mm = 0.0  # how far from the axis the rays meet the image plane
    bundles = trace_ray_bundles(state, RAY_RINGS)
    for field_index, paths in enumerate(bundles):
        end_radius = np.hypot(paths.x[-1], paths.y[-1])  # NaN for a blocked ray
        image_reach_mm = max(image_reach_mm, *end_radius[np.isfinite(end_radius)], 0.0)
        objects.append(
            SceneObject(
                name=field_name(field_index),
                kind=RAYS,
                colour=colours[field_index],
                lines=ray_lines(rays_in_space(state, legs_list, paths)),
            )
        )

    if show_cube_ways:
        objects += cube_way_objects(state, legs_list, bundles)

    # A source plane lying on the first lens (the default for beams) would only hide it.
    source_on_first_lens = bool(state.focusing_elements) and state.source_z == state.first_lens_z()
    source_leg = sum(fold.z < state.source_z for fold in fold_path.folds(state))
    if state.has_finite_object or not source_on_first_lens:
        source = _plane_object(
            source_caption(state), palette.SOURCE, state.source_z, plane_radius_mm
        )
        objects.append(in_space(source, legs_list, source_leg))
    # The image plane widens to hold the rays, unless they spread far beyond the lenses (as
    # from a diverging system), when a huge disc would hide everything else.
    image_radius_mm = max(plane_radius_mm, min(1.1 * image_reach_mm, 3.0 * plane_radius_mm))
    image = _plane_object(
        "image", palette.IMAGE, state.image_z, image_radius_mm, image_shape(state)
    )
    objects.append(in_space(image, legs_list, last_leg))
    if state.detector is not None:
        objects.append(
            in_space(
                detector_object(state.detector, state.image_z, image_shape(state)),
                legs_list,
                last_leg,
            )
        )

    part = part_of(state.detector)
    if part is not None:
        objects.append(in_space(housing_object(part, state.image_z), legs_list, last_leg))

    # The axis bends at the axis point of each mirror.
    axis_end_z = max(state.image_z, state.last_back_z())
    axis_z = [AXIS_START_Z, *(fold.z for fold in fold_path.folds(state)), axis_end_z]
    axis_legs = np.minimum(np.arange(len(axis_z)), last_leg)  # a mirror's point is on both legs
    axis_line = np.column_stack(
        fold_path.to_space(legs_list, 0.0, 0.0, np.array(axis_z), leg=axis_legs)
    )
    objects.append(
        SceneObject(name="optical axis", kind=AXIS, colour=palette.AXIS_LINE, lines=(axis_line,))
    )
    return Scene(tuple(objects))


def scene_to_dict(scene: Scene) -> dict:
    """The scene as JSON-ready data, in the format the module docstring describes."""

    def flat(array: np.ndarray) -> list:
        # "+ 0.0" turns a rounded -0.0 into 0.0, which is shorter and tidier.
        return (np.round(array, DECIMALS) + 0.0).ravel().tolist()

    return {
        "format": SCENE_FORMAT,
        "version": SCENE_VERSION,
        "units": "mm",
        "objects": [
            {
                "name": item.name,
                "kind": item.kind,
                "colour": item.colour,
                "opacity": item.opacity,
                "meshes": [
                    {"vertices": flat(mesh.vertices), "faces": mesh.faces.ravel().tolist()}
                    for mesh in item.meshes
                ],
                "lines": [flat(line) for line in item.lines],
            }
            for item in scene.objects
        ],
    }
