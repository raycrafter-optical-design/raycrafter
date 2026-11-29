"""The bench as 3D geometry, shared by the app's 3D view and the HTML report (#52, #51).

``build_scene`` turns an ``OpticalState`` into a list of ``SceneObject``: one for each lens,
aperture and mount,
one for each field's rays, the source and image planes, and the optical axis. Each object is
nothing but triangle meshes and polylines with a colour, so a viewer only has to draw those
and knows no optics. It has no Qt code.

Coordinates are the bench's, in mm: z along the optical axis (the way the light goes), y up
in the side view and x towards the viewer's side of it, a right-handed system. Each viewer
turns these into its own idea of "up".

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

``kind`` is "lens", "aperture", "mount", "detector", "rays", "plane" or "axis"; ``opacity``
is that of the meshes (lines are drawn solid); a face is three vertex numbers, counted from 0
within its mesh. Change SCENE_VERSION if this layout changes in a way an older viewer cannot
read.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from raycrafter import palette
from raycrafter.core.analysis import RayPaths, trace_fast, trace_ray_bundles
from raycrafter.core.field_colours import field_colours
from raycrafter.core.mount_state import Mount, MountShape, mount_front_z, wall_sections
from raycrafter.core.plot_geometry import (
    aperture_blade_mm,
    aperture_radius_mm,
    detector_outline,
    field_name,
    source_caption,
)
from raycrafter.core.prescription import glass_elements, surface_sag
from raycrafter.core.state import (
    AXIS_START_Z,
    Detector,
    OpticalState,
    PlacedAperture,
    PlacedLens,
)

SCENE_FORMAT = "raycrafter-scene"
SCENE_VERSION = 1

LENS = "lens"
RAYS = "rays"
PLANE = "plane"
AXIS = "axis"
APERTURE = "aperture"
DETECTOR = "detector"
MOUNT = "mount"

AROUND_STEPS = 64  # a circle about the axis is drawn as this many straight pieces
RADIAL_STEPS = 12  # rings of triangles from the middle of a lens surface to its rim
RAY_RINGS = 3  # each field shows its central ray and this many rings of rays about it
LENS_OPACITY = 0.18  # surfaces overlap on screen, so a lens looks several times as dense
PLANE_OPACITY = 0.12
APERTURE_OPACITY = 0.35
DETECTOR_OPACITY = 0.5
MOUNT_OPACITY = 0.16  # a mount surrounds lenses and rays, so it is faint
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
        LENS, APERTURE, MOUNT, DETECTOR, RAYS, PLANE or AXIS.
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
    angles = np.linspace(0.0, 2.0 * np.pi, AROUND_STEPS, endpoint=False)
    # One ring of AROUND_STEPS vertices for each point of the profile. A point on the axis
    # gives a ring of coincident vertices, which draws as the middle of a fan.
    x = np.outer(profile_radius, np.cos(angles))
    y = np.outer(profile_radius, np.sin(angles))
    z = np.repeat(profile_z[:, np.newaxis], AROUND_STEPS, axis=1)
    vertices = np.stack([x, y, z], axis=-1).reshape(-1, 3)

    numbers = np.arange(vertices.shape[0]).reshape(profile_radius.size, AROUND_STEPS)
    next_around = np.roll(numbers, -1, axis=1)
    faces = []
    for ring in range(profile_radius.size - 1):
        here, here_next = numbers[ring], next_around[ring]
        there, there_next = numbers[ring + 1], next_around[ring + 1]
        # The quadrilateral between two rings as two triangles; on the axis one of the two
        # has no area and is left out.
        if profile_radius[ring] > 0.0:
            faces.append(np.column_stack([here, here_next, there_next]))
        if profile_radius[ring + 1] > 0.0:
            faces.append(np.column_stack([here, there_next, there]))
    return Mesh(vertices, np.concatenate(faces))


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

    Each solid is bounded by its two surfaces, out to the clear aperture, and the cylinder
    joining their rims. The cemented face of a doublet therefore belongs to both solids.
    """
    radii = np.linspace(0.0, lens.semi_aperture, RADIAL_STEPS + 1)
    surfaces = lens.surfaces_in_use()
    meshes = []
    for element in glass_elements(surfaces):
        front_z = lens.z + element.front_z + surface_sag(element.front_radius, radii)
        back_z = lens.z + element.back_z + surface_sag(element.back_radius, radii)
        # The three parts are meshed separately, so the rims stay sharp when shaded.
        parts = [
            _revolve(radii, front_z),
            _revolve(np.full(2, lens.semi_aperture), np.array([front_z[-1], back_z[-1]])),
            _revolve(radii[::-1], back_z[::-1]),
        ]
        meshes.append(join_meshes(parts))
    return meshes


def join_meshes(meshes: list[Mesh]) -> Mesh:
    """Several meshes as one."""
    offsets = np.cumsum([0] + [len(mesh.vertices) for mesh in meshes[:-1]])
    return Mesh(
        np.concatenate([mesh.vertices for mesh in meshes]),
        np.concatenate([mesh.faces + offset for mesh, offset in zip(meshes, offsets)]),
    )


def lens_object(lens: PlacedLens) -> SceneObject:
    """One lens: its glass elements and the rim of every surface.

    A paraxial (ideal thin) lens has no thickness: it is drawn as a flat disc.
    """
    colour = palette.LENS if lens.assembly_id is None else palette.ASSEMBLY
    if lens.is_paraxial:
        meshes = [disc(lens.semi_aperture, lens.z)]
        rim_zs = [lens.z]
    else:
        meshes = element_meshes(lens)
        rim_zs = []
        vertex_z = lens.z
        for surface in lens.surfaces_in_use():
            rim_sag = surface_sag(surface.radius, np.array(lens.semi_aperture))
            rim_zs.append(vertex_z + float(rim_sag))
            vertex_z += surface.thickness_after
    return SceneObject(
        name=lens.part_number,
        kind=LENS,
        colour=colour,
        opacity=LENS_OPACITY,
        meshes=tuple(meshes),
        lines=tuple(circle(lens.semi_aperture, rim_z) for rim_z in rim_zs),
    )


def aperture_object(aperture: PlacedAperture, open_diameter_mm: float) -> SceneObject:
    """An aperture: a flat ring around its opening, paler while it is open."""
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


def mount_object(mount: Mount, front_z: float) -> SceneObject:
    """A mount's simple shape: for each stretch of one opening, the wall between that opening
    and the round or square outside. A STEP file's own shape is not drawn."""
    angles = np.linspace(0.0, 2.0 * np.pi, AROUND_STEPS, endpoint=False)
    outer = np.full(angles.size, 0.5 * mount.outer_size_mm)
    if mount.shape == MountShape.SQUARE:
        # The distance to the side of the square in each direction.
        outer /= np.maximum(np.abs(np.cos(angles)), np.abs(np.sin(angles)))

    def loop(radii: np.ndarray, z_mm: float) -> np.ndarray:
        return np.column_stack(
            [radii * np.cos(angles), radii * np.sin(angles), np.full(angles.size, z_mm)]
        )

    meshes = []
    lines = []
    for section in wall_sections(mount):
        inner = np.full(angles.size, 0.5 * section.inner_diameter_mm)
        start, end = front_z + section.start_mm, front_z + section.end_mm
        # Round the cross-section of the wall: front face, outside, back face, opening.
        corners = [(inner, start), (outer, start), (outer, end), (inner, end), (inner, start)]
        meshes += [
            _band(loop(*first), loop(*second)) for first, second in zip(corners, corners[1:])
        ]
        for z_mm in (start, end):
            rim = loop(outer, z_mm)
            lines.append(np.vstack([rim, rim[:1]]))
    for bore in mount.bores:
        if bore.length_mm == 0:
            lines.append(circle(0.5 * bore.diameter_mm, front_z + bore.offset_mm))
    return SceneObject(
        name=mount.name,
        kind=MOUNT,
        colour=palette.MOUNT,
        opacity=MOUNT_OPACITY,
        meshes=(join_meshes(meshes),),
        lines=tuple(lines),
    )


def _band(first: np.ndarray, second: np.ndarray) -> Mesh:
    """The surface between two closed loops with the same number of points."""
    count = len(first)
    here = np.arange(count)
    next_around = np.roll(here, -1)
    faces = np.concatenate(
        [
            np.column_stack([here, next_around, next_around + count]),
            np.column_stack([here, next_around + count, here + count]),
        ]
    )
    return Mesh(np.vstack([first, second]), faces)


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


def detector_object(detector: Detector, z_mm: float) -> SceneObject:
    """The detector's active area: a flat plate, round or rectangular, in the image plane."""
    outline_x, outline_y = detector_outline(detector, AROUND_STEPS + 1)
    outline = np.column_stack([outline_x, outline_y, np.full(outline_x.size, z_mm)])
    # A fan of triangles from the middle to each side of the outline.
    vertices = np.vstack([[0.0, 0.0, z_mm], outline[:-1]])
    corner_count = len(outline) - 1
    faces = np.array(
        [[0, 1 + (index + 1) % corner_count, 1 + index] for index in range(corner_count)]
    )
    return SceneObject(
        name="detector",
        kind=DETECTOR,
        colour=palette.DETECTOR,
        opacity=DETECTOR_OPACITY,
        meshes=(Mesh(vertices, faces),),
        lines=(outline,),
    )


def _plane_object(name: str, colour: str, z_mm: float, radius_mm: float) -> SceneObject:
    """The source or image plane, as a faint disc with a rim."""
    return SceneObject(
        name=name,
        kind=PLANE,
        colour=colour,
        opacity=PLANE_OPACITY,
        meshes=(disc(radius_mm, z_mm),),
        lines=(circle(radius_mm, z_mm),),
    )


# ------------------------------------------------------------------------- the scene


def build_scene(state: OpticalState) -> Scene:
    """Trace the bench and return everything the 3D views draw. The state is not changed."""
    lens_radius_mm = max(
        (lens.semi_aperture for lens in state.lenses), default=MINIMUM_PLANE_RADIUS_MM
    )
    plane_radius_mm = max(lens_radius_mm, MINIMUM_PLANE_RADIUS_MM)
    open_diameters_mm = trace_fast(state).aperture_open_diameters_mm
    objects = [
        aperture_object(element, open_diameters_mm[index])
        if isinstance(element, PlacedAperture)
        else lens_object(element)
        for index, element in enumerate(state.elements)
    ]

    objects += [mount_object(mount, mount_front_z(mount, state.elements)) for mount in state.mounts]

    colours = field_colours(state)
    image_reach_mm = 0.0  # how far from the axis the rays meet the image plane
    for field_index, (light, paths) in enumerate(
        zip(state.fields, trace_ray_bundles(state, RAY_RINGS))
    ):
        end_radius = np.hypot(paths.x[-1], paths.y[-1])  # NaN for a blocked ray
        image_reach_mm = max(image_reach_mm, *end_radius[np.isfinite(end_radius)], 0.0)
        objects.append(
            SceneObject(
                name=field_name(field_index),
                kind=RAYS,
                colour=colours[field_index],
                lines=ray_lines(paths),
            )
        )

    # A source plane lying on the first lens (the default for beams) would only hide it.
    source_on_first_lens = bool(state.lenses) and state.source_z == state.first_lens_z()
    if state.has_finite_object or not source_on_first_lens:
        objects.append(
            _plane_object(source_caption(state), palette.SOURCE, state.source_z, plane_radius_mm)
        )
    # The image plane widens to hold the rays, unless they spread far beyond the lenses (as
    # from a diverging system), when a huge disc would hide everything else.
    image_radius_mm = max(plane_radius_mm, min(1.1 * image_reach_mm, 3.0 * plane_radius_mm))
    objects.append(_plane_object("image", palette.IMAGE, state.image_z, image_radius_mm))
    if state.detector is not None:
        objects.append(detector_object(state.detector, state.image_z))

    axis_end_z = max(state.image_z, state.last_back_z())
    axis_line = np.array([[0.0, 0.0, AXIS_START_Z], [0.0, 0.0, axis_end_z]])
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
